"""MSPARK_STEP_TAIL=1: the sampled verify selects first and transforms after.

The logit scale, softcap and a positive temperature keep the order of the logits, so
the top-k is taken on the raw lm_head output and only the k selected values are
scaled, softcapped and divided, with the same arithmetic the dense kernels use. The
acceptance test then runs on the two sparse lists (target top-k, selector q) instead
of dense vocabulary-wide rows; the residual walk keeps the 4096-wide tiles of
``reject_sampling._split_*`` so its sums match them bit for bit whenever no tile holds
more than two support tokens.
"""

import functools
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.sampling.topk import radix_topk

STEP_TAIL = os.environ.get("MSPARK_STEP_TAIL", "0") == "1"

# reject_sampling.chain_speculative_sampling_triton's block_v
_BLOCK_V = 4096

# step_topk.cuh's limits; its vector loads are 32 B (sm_100 and newer).
_TOPK_MAX_K = 64
_TOPK_MAX_SPLIT = 16
_TOPK_VEC_BYTES = 32
_TOPK_MAX_ROWS = 65535
_topk_arrivals = {}


@functools.cache
def _jit_step_topk(dtype: torch.dtype, k: int):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(dtype, k)
    return load_jit(
        "mspark_step_topk",
        *args,
        cuda_files=[os.path.join(os.path.dirname(__file__), "step_topk.cuh")],
        cuda_wrappers=[("run", f"step_topk::StepTopK<{args}>::run")],
    )


def can_topk_once(scores: torch.Tensor, k: int) -> bool:
    vec = _TOPK_VEC_BYTES // scores.element_size()
    return (
        scores.is_cuda
        and scores.dtype in (torch.float32, torch.bfloat16)
        and scores.ndim == 2
        and 0 < k <= _TOPK_MAX_K
        and scores.shape[0] <= _TOPK_MAX_ROWS
        and scores.shape[1] >= k
        and scores.shape[1] % vec == 0
        and scores.stride(1) == 1
        and scores.stride(0) % vec == 0
        and scores.data_ptr() % _TOPK_VEC_BYTES == 0
    )


def prepare_topk(device) -> torch.Tensor:
    """The kernel's zeroed arrival counters. Call once before any graph capture: a capture would
    record the zeroing in one graph, and another graph replayed first would read garbage."""
    device = torch.device(device)
    if device not in _topk_arrivals:
        assert not torch.cuda.is_current_stream_capturing(), "prepare_topk before graph capture"
        _topk_arrivals[device] = torch.zeros(_TOPK_MAX_ROWS, dtype=torch.int32, device=device)
    return _topk_arrivals[device]


def topk_once(scores: torch.Tensor, k: int, num_split: int = 0):
    """radix_topk(scores, k) (sorted, int64 ids) reading each row once. A tie at the k-th
    place keeps the smaller id, and equal values inside the list are in ascending id
    order; NaN ranks below -inf. The row count is part of the captured launch."""
    rows = scores.shape[0]
    # Calls on one device follow each other on its forward stream; the last CTA of each row
    # puts the row's counter back to zero.
    arrivals = prepare_topk(scores.device)
    values = torch.empty((rows, k), dtype=scores.dtype, device=scores.device)
    ids = torch.empty((rows, k), dtype=torch.int64, device=scores.device)
    keys = torch.empty(rows * _TOPK_MAX_SPLIT * k, dtype=torch.int64, device=scores.device)
    # num_split 0: the kernel's launcher picks it (one resident wave).
    _jit_step_topk(scores.dtype, int(k)).run(
        scores, values, ids, keys, arrivals, int(num_split)
    )
    return values, ids


def select_topk(scores: torch.Tensor, k: int):
    """topk_once where its kernel applies, else radix_topk."""
    if can_topk_once(scores, k):
        return topk_once(scores, k)
    return radix_topk(scores, k)


@triton.jit
def _tail_logits_kernel(
    raw_ptr,
    temp_ptr,
    top_k_ptr,
    out_ptr,
    scale,
    softcap,
    rows_per_request,
    K: tl.constexpr,
    KP: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, KP)
    x = tl.load(raw_ptr + row * K + offs, mask=offs < K, other=0.0)
    if HAS_SCALE:
        x = x * scale
    if HAS_SOFTCAP:
        # softcap_inplace_logits_kernel's three steps
        x = x / softcap
        x = libdevice.tanh(x)
        x = x * softcap
    req = row // rows_per_request
    x = tl.math.div_rn(x, tl.load(temp_ptr + req))
    x = tl.where(offs < tl.load(top_k_ptr + req), x, float("-inf"))
    tl.store(out_ptr + row * K + offs, x, mask=offs < K)


@triton.jit
def _tail_expsum_kernel(
    raw_ptr,
    max_ptr,
    temp_ptr,
    out_ptr,
    scale,
    softcap,
    vocab,
    rows_per_request,
    BLOCK: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
):
    """sum(exp(x - max)) of the transformed row: _adjust_top_p_for_top_k's full_sum."""
    row = tl.program_id(0)
    t = tl.load(temp_ptr + row // rows_per_request)
    m = tl.load(max_ptr + row)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for v0 in range(0, vocab, BLOCK):
        offs = v0 + tl.arange(0, BLOCK)
        x = tl.load(raw_ptr + row.to(tl.int64) * vocab + offs, mask=offs < vocab)
        if HAS_SCALE:
            x = x * scale
        if HAS_SOFTCAP:
            x = x / softcap
            x = libdevice.tanh(x)
            x = x * softcap
        x = tl.math.div_rn(x, t)
        acc += tl.where(offs < vocab, tl.exp(x - m), 0.0)
    tl.store(out_ptr + row, tl.sum(acc))


@triton.jit
def _sparse_chain_accept_kernel(
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    Candidates,
    RetriveIndex,
    UniformSamples,
    UniformSamplesFinal,
    PVal,
    PIdx,
    QVal,
    QIdx,
    NUM_SLOTS: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    KQ: tl.constexpr,
    KQP: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_TILES: tl.constexpr,
):
    """speculative_sampling_classic_kernel's chain walk and final sampling, with p and
    q read from their sparse lists (an id missing from a list has probability 0)."""
    pid = tl.program_id(0)
    kp = tl.arange(0, KP)
    kq = tl.arange(0, KQP)
    p_base = pid * NUM_SLOTS
    q_base = pid * (NUM_SLOTS - 1)

    last = tl.load(RetriveIndex + p_base)
    tl.store(AcceptIndex + p_base, last.to(tl.int32))
    num_accept = 0
    walking = 1
    for step in tl.static_range(1, NUM_SLOTS):
        if walking == 1:
            draft_token = tl.load(Candidates + p_base + step)
            prow = p_base + num_accept
            qrow = q_base + num_accept
            p_ids = tl.load(PIdx + prow * K + kp, mask=kp < K, other=-1)
            p_val = tl.load(PVal + prow * K + kp, mask=kp < K, other=0.0)
            q_ids = tl.load(QIdx + qrow * KQ + kq, mask=kq < KQ, other=-1)
            q_val = tl.load(QVal + qrow * KQ + kq, mask=kq < KQ, other=0.0)
            p = tl.sum(tl.where(p_ids == draft_token, p_val, 0.0))
            q = tl.sum(tl.where(q_ids == draft_token, q_val.to(tl.float32), 0.0))
            coin = tl.load(UniformSamples + q_base + step - 1)
            if (q > 0.0) & (q <= 1.0) & (coin * q < p):
                num_accept += 1
                tl.store(Predicts + last, draft_token.to(tl.int32))
                last = tl.load(RetriveIndex + p_base + step)
                tl.store(AcceptIndex + p_base + num_accept, last.to(tl.int32))
            else:
                walking = 0
    tl.store(AcceptTokenNum + pid, num_accept)

    prow = p_base + num_accept
    p_ids = tl.load(PIdx + prow * K + kp, mask=kp < K, other=VOCAB_SIZE)
    val = tl.load(PVal + prow * K + kp, mask=kp < K, other=0.0)
    if num_accept < NUM_SLOTS - 1:
        qrow = q_base + num_accept
        q_ids = tl.load(QIdx + qrow * KQ + kq, mask=kq < KQ, other=-1)
        q_val = tl.load(QVal + qrow * KQ + kq, mask=kq < KQ, other=0.0)
        q = tl.sum(
            tl.where(
                p_ids[:, None] == q_ids[None, :], q_val.to(tl.float32)[None, :], 0.0
            ),
            axis=1,
        )
        q = tl.where((q >= 0.0) & (q <= 1.0), q, 0.0)
        diff = val - q
        val = tl.where(diff > 0.0, diff, 0.0)

    # Tile sums added in tile order from 0.0 (the normalizer), and the running sum in
    # front of each support token's tile, as the split passes accumulate them.
    tile = p_ids // BLOCK_V
    in_front = tl.zeros([KP], dtype=tl.float32)
    norm_sum = 0.0
    for t in tl.static_range(NUM_TILES):
        in_front = tl.where(tile == t, norm_sum, in_front)
        norm_sum += tl.sum(tl.where(tile == t, val, 0.0))
    # tl.cumsum within the tile, at this token
    in_tile = tl.sum(
        tl.where(
            (tile[None, :] == tile[:, None]) & (p_ids[None, :] <= p_ids[:, None]),
            val[None, :],
            0.0,
        ),
        axis=1,
    )
    target_u = tl.load(UniformSamplesFinal + pid) * norm_sum
    hit = ((in_front + in_tile) > target_u) & (kp < K)
    final_token = tl.min(tl.where(hit, p_ids, VOCAB_SIZE - 1))
    tl.store(Predicts + last, final_token.to(tl.int32))


def tail_transform(raw, *, logit_scale, softcap):
    """In place over a dense row block: the logits processor's scale, then softcap."""
    from sglang.kernels.ops.activation.softcap import softcap_inplace_logits
    from sglang.srt.layers.logits_processor import apply_logit_scale

    apply_logit_scale(raw, logit_scale)
    if softcap:
        softcap_inplace_logits(raw, softcap)
    return raw


def sparse_target_probs(
    raw_logits, *, sampling_info, rows_per_request, max_top_k, logit_scale, softcap
):
    """(probs, ids) [rows, max_top_k]: the nonzero entries of
    build_speculative_verify_target_probs' dense rows, sorted by descending logit."""
    from sglang.srt.speculative.dflash_utils import _dflash_top_p_renorm_prob

    rows, vocab = raw_logits.shape
    raw_vals, ids = select_topk(raw_logits, max_top_k)
    raw_vals = raw_vals.contiguous()
    temps = sampling_info.temperatures.reshape(-1).to(torch.float32).contiguous()
    top_ks = sampling_info.top_ks.reshape(-1).to(torch.int64).clamp(1, vocab)
    scaled = torch.empty_like(raw_vals)
    has_scale = logit_scale is not None and logit_scale != 1.0
    consts = dict(HAS_SCALE=has_scale, HAS_SOFTCAP=bool(softcap))
    args = (float(logit_scale) if has_scale else 1.0, float(softcap or 1.0))
    _tail_logits_kernel[(rows,)](
        raw_vals,
        temps,
        top_ks,
        scaled,
        *args,
        rows_per_request,
        K=max_top_k,
        KP=triton.next_power_of_2(max_top_k),
        **consts,
    )
    probs = torch.softmax(scaled, dim=-1)
    if sampling_info.facts.need_top_p:
        max_logits = scaled.amax(dim=-1, keepdim=True)
        topk_sum = (scaled - max_logits).exp().sum(dim=-1, keepdim=True)
        full_sum = torch.empty_like(topk_sum)
        _tail_expsum_kernel[(rows,)](
            raw_logits,
            max_logits,
            temps,
            full_sum,
            *args,
            vocab,
            rows_per_request,
            BLOCK=4096,
            **consts,
        )
        top_ps = torch.repeat_interleave(sampling_info.top_ps, rows_per_request, dim=0)
        adjusted = torch.clamp(top_ps.view(-1, 1) * (full_sum / topk_sum), max=1.0)
        probs = _dflash_top_p_renorm_prob(probs, adjusted.squeeze(-1))
    return probs, ids


def sparse_chain_accept(
    *,
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrive_index,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    target_ids,
    draft_probs,
    draft_ids,
    vocab_size,
):
    """chain_speculative_sampling_triton's outputs (non-block verification) from
    target_probs/ids [bs * slots, K] and draft_probs/ids [bs, slots - 1, KQ]."""
    bs, num_slots = candidates.shape
    k = target_probs.shape[-1]
    kq = draft_probs.shape[-1]
    _sparse_chain_accept_kernel[(bs,)](
        predicts,
        accept_index,
        accept_token_num,
        candidates.contiguous(),
        retrive_index.contiguous(),
        uniform_samples.contiguous(),
        uniform_samples_for_final_sampling,
        target_probs.contiguous(),
        target_ids.contiguous(),
        draft_probs.contiguous(),
        draft_ids.contiguous(),
        NUM_SLOTS=num_slots,
        K=k,
        KP=triton.next_power_of_2(k),
        KQ=kq,
        KQP=triton.next_power_of_2(kq),
        VOCAB_SIZE=vocab_size,
        BLOCK_V=_BLOCK_V,
        NUM_TILES=triton.cdiv(vocab_size, _BLOCK_V),
        num_warps=4,
    )


def accept_sampling_sparse(
    *,
    candidates,
    raw_logits,
    candidate_ids,
    q_rows,
    sampling_info,
    max_top_k,
    logit_scale,
    softcap,
    cutoff_verify_lens=None,
):
    """dspark_accept.accept_sampling on raw logits and the selector's sparse q."""
    from sglang.kernels.ops.speculative.dspark.dspark_accept import CapCorrectLen
    from sglang.srt.speculative.dflash_utils import _get_or_create_chain_verify_buffers

    bs, block = candidates.shape
    device = candidates.device
    probs, ids = sparse_target_probs(
        raw_logits,
        sampling_info=sampling_info,
        rows_per_request=block,
        max_top_k=max_top_k,
        logit_scale=logit_scale,
        softcap=softcap,
    )
    retrieve_index, _, _, predicts, accept_index, accept_token_num = (
        _get_or_create_chain_verify_buffers(
            bs=bs, draft_token_num=block, device=device
        )
    )
    # Drawn in the stock order: the chain coins, then the final coin.
    uniform_samples = torch.rand((bs, block - 1), dtype=torch.float32, device=device)
    uniform_final = torch.rand((bs,), dtype=torch.float32, device=device)
    sparse_chain_accept(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrive_index=retrieve_index,
        uniform_samples=uniform_samples,
        uniform_samples_for_final_sampling=uniform_final,
        target_probs=probs,
        target_ids=ids,
        draft_probs=q_rows,
        draft_ids=candidate_ids,
        vocab_size=int(raw_logits.shape[-1]),
    )
    correct_len = accept_token_num
    if cutoff_verify_lens is not None:
        correct_len, cap_trim_lens = CapCorrectLen.execute(
            correct_len=correct_len, verify_lens=cutoff_verify_lens
        )
    else:
        cap_trim_lens = torch.zeros_like(correct_len)
    row_ids = torch.arange(bs, dtype=torch.long, device=device)
    accept_pos = accept_index[row_ids, correct_len.to(torch.long)].to(torch.long)
    bonus = predicts[accept_pos].to(torch.int64)
    return correct_len, bonus, cap_trim_lens
