from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_dflash_mamba_commit_kernel(
    prefix_lens,
    commit_lens,
    last_steps,
    track_steps,
    prefix_stride: tl.constexpr,
    commit_stride: tl.constexpr,
    batch_size: tl.constexpr,
    track_interval: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    valid = row < batch_size
    commit = tl.load(commit_lens + row * commit_stride, valid, 0).to(tl.int64)
    tl.store(last_steps + row, commit - 1, valid)
    if HAS_TRACK:
        prefix = tl.load(prefix_lens + row * prefix_stride, valid, 0).to(tl.int64)
        post = prefix + commit
        crossed = prefix // track_interval != post // track_interval
        step = tl.maximum(post // track_interval * track_interval - prefix - 1, 0)
        step = tl.where(crossed & (step < commit), step, -1)
        tl.store(track_steps + row, step, valid)


def _prepare_dflash_mamba_commit(
    prefix_lens: torch.Tensor,
    commit_lens: torch.Tensor,
    last_steps_out: torch.Tensor,
    track_steps_out: torch.Tensor,
    track_interval: int,
    has_track: bool,
) -> None:
    bs = commit_lens.numel()
    if bs:
        _prepare_dflash_mamba_commit_kernel[(1,)](
            prefix_lens,
            commit_lens,
            last_steps_out,
            track_steps_out,
            prefix_lens.stride(0),
            commit_lens.stride(0),
            bs,
            track_interval,
            has_track,
            triton.next_power_of_2(bs),
            num_warps=1,
        )


@triton.jit
def _dflash_accept_bonus_contig_kernel(
    candidates_ptr,
    target_top1_ptr,
    accept_lens_out_ptr,
    commit_lens_out_ptr,
    bonus_ids_out_ptr,
    out_tokens_ptr,
    prefix_lens_ptr,
    new_seq_lens_out_ptr,
    candidates_row_stride,
    target_row_stride,
    accept_stride,
    commit_stride,
    bonus_stride,
    out_tokens_row_stride,
    prefix_lens_stride,
    new_seq_lens_stride,
    block_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    row_mask = cols < block_size
    draft_mask = cols < (block_size - 1)

    candidate_row_ptr = candidates_ptr + row * candidates_row_stride
    target_row_ptr = target_top1_ptr + row * target_row_stride
    candidate_tail = tl.load(candidate_row_ptr + cols + 1, mask=draft_mask, other=0)

    accept_len = tl.full((), 0, tl.int32)
    prefix_live = tl.full((), 1, tl.int32)
    for col in range(BLOCK_SIZE - 1):
        in_range = col < (block_size - 1)
        candidate_id = tl.load(candidate_row_ptr + (col + 1), mask=in_range, other=0)
        target_id = tl.load(target_row_ptr + col, mask=in_range, other=0)
        match_i32 = (candidate_id == target_id).to(tl.int32)
        keep = in_range & (prefix_live != 0) & (match_i32 != 0)
        accept_len += keep.to(tl.int32)
        prefix_live = tl.where(in_range, prefix_live & match_i32, prefix_live)

    commit_len = accept_len + 1
    bonus_id = tl.load(target_row_ptr + accept_len.to(tl.int64))
    new_seq_len = tl.load(prefix_lens_ptr + row * prefix_lens_stride) + commit_len

    tl.store(accept_lens_out_ptr + row * accept_stride, accept_len)
    tl.store(commit_lens_out_ptr + row * commit_stride, commit_len)
    tl.store(bonus_ids_out_ptr + row * bonus_stride, bonus_id)
    tl.store(new_seq_lens_out_ptr + row * new_seq_lens_stride, new_seq_len)

    out_val = tl.where(draft_mask, candidate_tail, 0)
    out_val = tl.where(cols == accept_len, bonus_id, out_val)
    tl.store(
        out_tokens_ptr + row * out_tokens_row_stride + cols, out_val, mask=row_mask
    )


def _pick_num_warps(block_size: int) -> int:
    if block_size <= 16:
        return 1
    if block_size <= 32:
        return 2
    if block_size <= 64:
        return 4
    return 8


def _is_row_major_contiguous_2d(x: torch.Tensor) -> bool:
    return x.ndim == 2 and x.is_contiguous()


def _compute_dflash_accept_bonus_triton_unchecked(
    candidates: torch.Tensor,
    target_top1: torch.Tensor,
    accept_lens_out: torch.Tensor,
    commit_lens_out: torch.Tensor,
    bonus_ids_out: torch.Tensor,
    out_tokens_out: torch.Tensor,
    prefix_lens: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
) -> None:
    batch_size, block_size = candidates.shape
    if batch_size == 0:
        return

    if not _is_row_major_contiguous_2d(candidates):
        raise ValueError("DFLASH Triton accept_bonus requires contiguous candidates.")
    if not _is_row_major_contiguous_2d(target_top1):
        raise ValueError("DFLASH Triton accept_bonus requires contiguous target_top1.")
    if not _is_row_major_contiguous_2d(out_tokens_out):
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous out_tokens_out."
        )
    if not accept_lens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous accept_lens_out."
        )
    if not commit_lens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous commit_lens_out."
        )
    if not bonus_ids_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous bonus_ids_out."
        )
    if prefix_lens.ndim != 1:
        raise ValueError("DFLASH Triton accept_bonus requires 1D prefix_lens.")
    if not new_seq_lens_out.is_contiguous():
        raise ValueError(
            "DFLASH Triton accept_bonus requires contiguous new_seq_lens_out."
        )

    block = triton.next_power_of_2(block_size)
    num_warps = _pick_num_warps(block)
    _dflash_accept_bonus_contig_kernel[(batch_size,)](
        candidates,
        target_top1,
        accept_lens_out,
        commit_lens_out,
        bonus_ids_out,
        out_tokens_out,
        prefix_lens,
        new_seq_lens_out,
        candidates.stride(0),
        target_top1.stride(0),
        accept_lens_out.stride(0),
        commit_lens_out.stride(0),
        bonus_ids_out.stride(0),
        out_tokens_out.stride(0),
        prefix_lens.stride(0),
        new_seq_lens_out.stride(0),
        block_size,
        BLOCK_SIZE=block,
        num_warps=num_warps,
    )


@triton.jit
def _prepare_dflash_draft_block_contig_kernel(
    bonus_tokens_ptr,
    prefix_lens_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    block_ids_out_ptr,
    positions_out_ptr,
    cache_loc_out_ptr,
    bonus_tokens_stride,
    prefix_lens_stride,
    req_pool_indices_stride,
    req_to_token_row_stride,
    block_ids_row_stride,
    positions_row_stride,
    cache_loc_row_stride,
    req_to_token_width,
    block_size,
    mask_token_id,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    row_mask = cols < block_size

    prefix_len = tl.load(prefix_lens_ptr + row * prefix_lens_stride)
    req_idx = tl.load(req_pool_indices_ptr + row * req_pool_indices_stride)
    bonus_token = tl.load(bonus_tokens_ptr + row * bonus_tokens_stride)

    logical_pos = prefix_len.to(tl.int64) + cols
    valid = row_mask & (logical_pos < req_to_token_width)
    req_row_ptr = req_to_token_ptr + req_idx * req_to_token_row_stride
    slot_ids = tl.load(req_row_ptr + logical_pos, mask=valid, other=0)

    block_ids = tl.full((BLOCK_SIZE,), mask_token_id, tl.int64)
    block_ids = tl.where(cols == 0, bonus_token.to(tl.int64), block_ids)
    tl.store(
        block_ids_out_ptr + row * block_ids_row_stride + cols, block_ids, mask=row_mask
    )
    tl.store(
        positions_out_ptr + row * positions_row_stride + cols,
        logical_pos,
        mask=row_mask,
    )
    tl.store(
        cache_loc_out_ptr + row * cache_loc_row_stride + cols,
        slot_ids.to(tl.int64),
        mask=row_mask,
    )


def _prepare_dflash_draft_block_unchecked(
    bonus_tokens: torch.Tensor,
    prefix_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    block_ids_out: torch.Tensor,
    positions_out: torch.Tensor,
    cache_loc_out: torch.Tensor,
    mask_token_id: int,
) -> None:
    batch_size = int(bonus_tokens.numel())
    if batch_size == 0:
        return

    if req_to_token.ndim != 2 or req_to_token.stride(1) != 1:
        raise ValueError("DFLASH Triton prepare_block requires row-major req_to_token.")
    if not _is_row_major_contiguous_2d(block_ids_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous block_ids_out."
        )
    if not _is_row_major_contiguous_2d(positions_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous positions_out."
        )
    if not _is_row_major_contiguous_2d(cache_loc_out):
        raise ValueError(
            "DFLASH Triton prepare_block requires contiguous cache_loc_out."
        )

    block_size = int(block_ids_out.shape[1])
    block = triton.next_power_of_2(block_size)
    num_warps = _pick_num_warps(block)
    _prepare_dflash_draft_block_contig_kernel[(batch_size,)](
        bonus_tokens,
        prefix_lens,
        req_pool_indices,
        req_to_token,
        block_ids_out,
        positions_out,
        cache_loc_out,
        bonus_tokens.stride(0),
        prefix_lens.stride(0),
        req_pool_indices.stride(0),
        req_to_token.stride(0),
        block_ids_out.stride(0),
        positions_out.stride(0),
        cache_loc_out.stride(0),
        int(req_to_token.shape[1]),
        block_size,
        int(mask_token_id),
        BLOCK_SIZE=block,
        num_warps=num_warps,
    )


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    uniforms_ptr,
    temperatures_ptr,
    greedy_ptr,
    tokens_ptr,
    q_ptr,
    slots: tl.constexpr,
    top_k: tl.constexpr,
):
    """One program per request: a slot's K scores stay in registers and the walk is a
    loop, so the slot-to-slot dependency costs nothing instead of one kernel each."""
    row = tl.program_id(0)
    offsets = tl.arange(0, top_k)
    temperature = tl.load(temperatures_ptr + row)
    greedy = tl.load(greedy_ptr + row) != 0
    previous = 0
    for slot in range(slots):
        base = (row * slots + slot) * top_k
        scores = tl.load(scores_ptr + (base + previous) * top_k + offsets).to(
            tl.float32
        )
        if greedy:
            # Same pick as torch.argmax: the first NaN if any, else the first max.
            is_nan = scores != scores
            best = tl.max(tl.where(is_nan, -float("inf"), scores), axis=0)
            has_nan = tl.max(is_nan.to(tl.int32), axis=0) > 0
            hit = tl.where(has_nan, is_nan, scores == best)
            index = tl.min(tl.where(hit, offsets, top_k), axis=0)
            probabilities = tl.where(offsets == index, 1.0, 0.0)
        else:
            scaled = scores / temperature
            exponentials = tl.exp(scaled - tl.max(scaled, axis=0))
            probabilities = exponentials / tl.sum(exponentials, axis=0)
            uniform = tl.load(uniforms_ptr + row * slots + slot)
            index = tl.sum(
                tl.where(uniform >= tl.cumsum(probabilities, axis=0), 1, 0), axis=0
            )
            index = tl.minimum(index, top_k - 1)
        tl.store(q_ptr + base + offsets, probabilities)
        tl.store(tokens_ptr + row * slots + slot, tl.load(candidate_ptr + base + index))
        previous = index


def selector_walk_triton(
    *,
    candidate_ids,
    scores,
    uniforms,
    temperatures,
    greedy_mask,
):
    batch, slots, top_k = candidate_ids.shape
    tokens = torch.empty((batch, slots), dtype=torch.int64, device=scores.device)
    q_rows = torch.empty(
        (batch, slots, top_k), dtype=torch.float32, device=scores.device
    )
    _selector_walk_kernel[(batch,)](
        scores.contiguous(),
        candidate_ids.contiguous(),
        uniforms.contiguous(),
        temperatures.contiguous(),
        greedy_mask.contiguous(),
        tokens,
        q_rows,
        slots=slots,
        top_k=top_k,
        num_warps=1,
    )
    return tokens, q_rows


@triton.jit
def _fused_correct_drafts_and_bonus_kernel(
    candidates_ptr,
    target_predict_ptr,
    num_correct_drafts_ptr,
    bonus_tokens_ptr,
    block_size,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    in_row = offs < block_size - 1
    drafts = tl.load(candidates_ptr + b * block_size + 1 + offs, mask=in_row, other=-1)
    targets = tl.load(target_predict_ptr + b * block_size + offs, mask=in_row, other=-2)
    eq = (drafts == targets) & in_row
    # Leading-match count = index of the first mismatch lane; lanes past the
    # row and all-match rows both resolve to block_size - 1 via the min.
    num_correct = tl.min(tl.where(eq, BLOCK, offs), 0)
    bonus_token = tl.load(target_predict_ptr + b * block_size + num_correct)
    tl.store(num_correct_drafts_ptr + b, num_correct.to(tl.int32))
    tl.store(bonus_tokens_ptr + b, bonus_token.to(tl.int64))


def compute_dflash_correct_drafts_and_bonus(
    *,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute DFlash accept lengths and bonus tokens (greedy verify rule).

    Args:
        candidates: Token ids proposed by the DFlash draft, including the current token.
            Shape: [bs, block_size]. candidates[:, 0] is the current token.
        target_predict: Token ids predicted by the target model for each position in the block.
            Shape: [bs, block_size]. target_predict[:, t] corresponds to argmax at position t.

    Returns:
        correct_len: int32 tensor [bs], number of accepted *draft* tokens (excluding current token and bonus token).
        bonus: int64 tensor [bs], the target-predicted token at index correct_len (the "bonus" token to append).

    Notes:
        Matches the reference implementation rule:
          accept while candidates[:, 1:] == target_predict[:, :-1] consecutively.
    """
    if candidates.ndim != 2:
        raise ValueError(f"candidates must be 2D, got shape={tuple(candidates.shape)}")
    if target_predict.shape != candidates.shape:
        raise ValueError(
            "target_predict must have the same shape as candidates. "
            f"candidates.shape={tuple(candidates.shape)}, target_predict.shape={tuple(target_predict.shape)}"
        )

    bs, block_size = candidates.shape
    if bs <= 0:
        raise ValueError(f"batch size must be positive, got {bs}.")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}.")

    if candidates.is_cuda:
        num_correct_drafts = torch.empty(
            bs, dtype=torch.int32, device=candidates.device
        )
        bonus_tokens = torch.empty(bs, dtype=torch.int64, device=candidates.device)
        _fused_correct_drafts_and_bonus_kernel[(bs,)](
            candidates.contiguous(),
            target_predict.contiguous(),
            num_correct_drafts,
            bonus_tokens,
            block_size,
            BLOCK=triton.next_power_of_2(max(block_size - 1, 1)),
        )
        return num_correct_drafts, bonus_tokens

    matches = candidates[:, 1:] == target_predict[:, :-1]
    correct_len = matches.to(torch.int32).cumprod(dim=1).sum(dim=1)
    bonus = target_predict[torch.arange(bs, device=target_predict.device), correct_len]
    return correct_len.to(torch.int32), bonus.to(torch.int64)


@triton.jit
def _dflash_grouped_conv_kernel(
    hidden_ptr,
    delta_ptr,
    base_ptr,
    out_ptr,
    hidden_size,
    hidden_row_stride,
    delta_row_stride,
    delta_tap_stride,
    base_tap_stride,
    out_row_stride,
    block_size,
    TAPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < hidden_size
    groups = cols // GROUP_SIZE
    position = row % block_size
    delta_row = delta_ptr + row * delta_row_stride + groups

    # Same fp32 expression as the compiled reference, rounded once at the store.
    x = tl.load(hidden_ptr + row * hidden_row_stride + cols, mask=mask)
    coef = tl.load(base_ptr + cols, mask=mask).to(tl.float32) + tl.load(
        delta_row, mask=mask
    ).to(tl.float32)
    out = coef * x.to(tl.float32)
    for tap in tl.static_range(1, TAPS):
        coef = tl.load(base_ptr + tap * base_tap_stride + cols, mask=mask).to(
            tl.float32
        ) + tl.load(delta_row + tap * delta_tap_stride, mask=mask).to(tl.float32)
        shifted = tl.load(
            hidden_ptr + (row - tap) * hidden_row_stride + cols,
            mask=mask & (position >= tap),
            other=0.0,
        )
        out = out + coef * shifted.to(tl.float32)
    tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)


def dflash_grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    """Grouped dynamic depthwise conv of DFlashGroupedConv: hidden_states
    [tokens, hidden], delta [tokens, taps, hidden // group_size], base [taps,
    hidden]. Bit-exact with the torch.compile reference in models/dflash.py."""
    num_tokens, hidden_size = hidden_states.shape
    assert hidden_states.stride(1) == 1 and delta.stride(2) == 1
    assert base.stride(1) == 1 and delta.shape[1] == taps
    out = torch.empty_like(hidden_states)
    if num_tokens == 0:
        return out
    BLOCK = 1024
    grid = (num_tokens, triton.cdiv(hidden_size, BLOCK))
    _dflash_grouped_conv_kernel[grid](
        hidden_states,
        delta,
        base,
        out,
        hidden_size,
        hidden_states.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        out.stride(0),
        block_size,
        TAPS=taps,
        GROUP_SIZE=group_size,
        BLOCK=BLOCK,
        # GB300 sweep over 6..2304 tokens: 4 warps below a few hundred
        # tokens, 2 warps above (5-10% faster from 384 tokens).
        num_warps=4 if num_tokens < 256 else 2,
    )
    return out


# --- Domino transformer corrector (sgl-project/sglang#52165,
# python/sglang/kernels/ops/speculative/domino_corrector.py at 9d3f772692; kept
# in this module so the rollout's kernels ship without a new file) ---
#
# Steps of the Domino transformer corrector's rollout, one launch each.
#
# The corrector advances a draft block slot by slot with two streams per request
# (``sglang.srt.speculative.domino_corrector``). Each slot attends twice per block,
# to the slots before it and to a window of committed target context, and ends by
# drawing its token from a candidate pool. Each is a small problem per request,
# where the cost of the generic route is its launches.
#
# Coverage: CUDA. The attention steps take BF16 or FP32 activations and a
# power-of-two head dimension; products and the softmax accumulate in FP32 and the
# result is rounded once on store. The draw takes FP32 scores over at most
# ``DRAW_MAX_POOL`` candidates.

# Arbitrary: any finite value below every real score keeps the running maximum finite.
_MASKED = tl.constexpr(-1e30)
_NEG_INF = tl.constexpr(float("-inf"))
# The smallest positive normal FP32: a zero draw would divide by zero.
_TINY = tl.constexpr(1.1754943508222875e-38)
# One program holds a request's whole pool in registers.
DRAW_MAX_POOL = 8192


@triton.jit
def _history_attention_kernel(
    QKV,
    HISTORY,
    OUT,
    slot,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
):
    pid = tl.program_id(0)
    head = pid % HEADS
    stream = (pid // HEADS) % 2
    request = pid // (2 * HEADS)
    dim = tl.arange(0, HEAD_DIM)
    # [request, stream, 3 * WIDTH]: the query, then each head's key and value.
    token_row = QKV + request * 6 * WIDTH
    query = tl.load(token_row + stream * 3 * WIDTH + head * HEAD_DIM + dim)
    # Only the token stream (0) contributes keys and values, to both streams.
    current = token_row + WIDTH + head * 2 * HEAD_DIM
    key = tl.load(current + dim)
    value = tl.load(current + HEAD_DIM + dim)
    # [request, head, slot, 2 * HEAD_DIM]. The other stream reads this slot from
    # QKV above, never from HISTORY, so the store races with no load.
    past = HISTORY + (request * HEADS + head) * SLOTS * 2 * HEAD_DIM
    append = (dim < HEAD_DIM) & (stream == 0)
    tl.store(past + slot * 2 * HEAD_DIM + dim, key, mask=append)
    tl.store(past + slot * 2 * HEAD_DIM + HEAD_DIM + dim, value, mask=append)

    query = query.to(tl.float32)
    index = tl.arange(0, BLOCK_SLOTS)
    seen = index < slot
    rows = past + index[:, None] * 2 * HEAD_DIM + dim[None, :]
    keys = tl.load(rows, mask=seen[:, None], other=0.0).to(tl.float32)
    values = tl.load(rows + HEAD_DIM, mask=seen[:, None], other=0.0).to(tl.float32)
    scores = tl.where(seen, tl.sum(keys * query[None, :], axis=1), _MASKED)
    score = tl.sum(key.to(tl.float32) * query, axis=0)
    top = tl.maximum(tl.max(scores, axis=0), score)
    weights = tl.where(seen, tl.exp(scores - top), 0.0)
    weight = tl.exp(score - top)
    attended = tl.sum(weights[:, None] * values, axis=0) + weight * value.to(tl.float32)
    attended = attended / (tl.sum(weights, axis=0) + weight)
    tl.store(OUT + (request * 2 + stream) * WIDTH + head * HEAD_DIM + dim, attended)


@triton.jit
def _context_attention_kernel(
    QUERY,
    CONTEXT,
    VALID,
    COS,
    SIN,
    OUT,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    WINDOW: tl.constexpr,
    LAYERS: tl.constexpr,
    LAYER: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    head = pid % HEADS
    row = pid // HEADS
    request = row // 2
    dim = tl.arange(0, HALF)
    query = QUERY + row * WIDTH + head * 2 * HALF
    query_left = tl.load(query + dim).to(tl.float32)
    query_right = tl.load(query + HALF + dim).to(tl.float32)
    # [request, window, layer, 2 * WIDTH]: each window row's key, then its value.
    stride = LAYERS * 2 * WIDTH
    keys = CONTEXT + request * WINDOW * stride + LAYER * 2 * WIDTH + head * 2 * HALF

    top = tl.full([], _MASKED, tl.float32)
    total = tl.zeros([], tl.float32)
    left = tl.zeros([HALF], tl.float32)
    right = tl.zeros([HALF], tl.float32)
    for start in range(0, WINDOW, TILE):
        index = start + tl.arange(0, TILE)
        inside = index < WINDOW
        valid = inside & (
            tl.load(VALID + request * WINDOW + index, mask=inside, other=0) != 0
        )
        rows = keys + index[:, None] * stride + dim[None, :]
        take = inside[:, None]
        key_left = tl.load(rows, mask=take, other=0.0).to(tl.float32)
        key_right = tl.load(rows + HALF, mask=take, other=0.0).to(tl.float32)
        # The rotation of a window row, by its offset from the block.
        table = index[:, None] * HALF + dim[None, :]
        cos = tl.load(COS + table, mask=take, other=0.0)
        sin = tl.load(SIN + table, mask=take, other=0.0)
        scores = tl.sum(
            query_left[None, :] * (key_left * cos - key_right * sin)
            + query_right[None, :] * (key_right * cos + key_left * sin),
            axis=1,
        )
        scores = tl.where(valid, scores, _MASKED)
        new_top = tl.maximum(top, tl.max(scores, axis=0))
        carry = tl.exp(top - new_top)
        weights = tl.where(valid, tl.exp(scores - new_top), 0.0)[:, None]
        value_left = tl.load(rows + WIDTH, mask=take, other=0.0).to(tl.float32)
        value_right = tl.load(rows + WIDTH + HALF, mask=take, other=0.0).to(tl.float32)
        left = left * carry + tl.sum(weights * value_left, axis=0)
        right = right * carry + tl.sum(weights * value_right, axis=0)
        total = total * carry + tl.sum(weights)
        top = new_top
    # A request with no valid window row attends to nothing.
    scale = tl.where(total > 0.0, 1.0 / total, 0.0)
    out = OUT + row * WIDTH + head * 2 * HALF
    tl.store(out + dim, left * scale)
    tl.store(out + HALF + dim, right * scale)


@triton.jit
def _draw_kernel(
    SCORES,
    NOISE,
    TEMPERATURES,
    GREEDY,
    CANDIDATES,
    TOKENS,
    Q,
    POOL: tl.constexpr,
    BLOCK_POOL: tl.constexpr,
):
    request = tl.program_id(0)
    index = tl.arange(0, BLOCK_POOL)
    inside = index < POOL
    row = request * POOL + index
    scores = tl.load(SCORES + row, mask=inside, other=_NEG_INF)
    greedy = tl.load(GREEDY + request) != 0
    top = tl.argmax(scores, axis=0, tie_break_left=True)
    scaled = scores / tl.load(TEMPERATURES + request)
    weights = tl.exp(scaled - tl.max(scaled, axis=0))
    q = weights / tl.sum(weights, axis=0)
    # Exponential race: argmax(q / E), E ~ Exp(1), is an exact draw from q.
    noise = tl.maximum(tl.load(NOISE + row, mask=inside, other=1.0), _TINY)
    drawn = tl.argmax(q / noise, axis=0, tie_break_left=True)
    choice = tl.where(greedy, top, drawn)
    tl.store(TOKENS + request, tl.load(CANDIDATES + request * POOL + choice))
    point_mass = tl.where(index == top, 1.0, 0.0)
    tl.store(Q + row, tl.where(greedy, point_mass, q), mask=inside)


def _check(x: torch.Tensor, *, width: int, heads: int) -> int:
    assert x.is_cuda and x.is_contiguous()
    assert x.dtype in (torch.bfloat16, torch.float32)
    head_dim = width // heads
    assert head_dim * heads == width, (width, heads)
    assert head_dim >= 2 and head_dim & (head_dim - 1) == 0, head_dim
    return head_dim


def corrector_history_attention(
    qkv: torch.Tensor, history: torch.Tensor, slot: int, *, heads: int
) -> torch.Tensor:
    """Attend a slot's two streams to the slots up to it, and record the slot.

    ``qkv`` is [batch, 2 streams, 3 * width]: a stream's query, then each head's
    key and value. ``history`` is [batch, heads, slots, 2 * head_dim], a slot's key
    then its value: slot ``slot`` is written from the token stream (0) and the
    slots before it are read. Returns softmax(query . key) @ value over slots
    ``0 .. slot``, [batch, 2, width]. The query carries the attention scale.
    """
    bs, streams, triple = qkv.shape
    width = triple // 3
    head_dim = _check(qkv, width=width, heads=heads)
    slots = history.shape[2]
    assert streams == 2 and triple == 3 * width and 0 <= slot < slots
    assert history.shape == (bs, heads, slots, 2 * head_dim)
    assert history.dtype == qkv.dtype and history.is_contiguous()
    out = qkv.new_empty((bs, 2, width))
    if bs:
        _history_attention_kernel[(bs * 2 * heads,)](
            qkv,
            history,
            out,
            slot,
            WIDTH=width,
            HEADS=heads,
            HEAD_DIM=head_dim,
            SLOTS=slots,
            BLOCK_SLOTS=triton.next_power_of_2(slots),
            num_warps=1,
        )
    return out


def corrector_context_attention(
    query: torch.Tensor,
    context: torch.Tensor,
    valid: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    layer: int,
    heads: int,
) -> torch.Tensor:
    """Attend a slot's two streams to a window of projected target context.

    ``query`` is [batch, 2 streams, width] and carries the attention scale.
    ``context`` is [batch, window, layers, 2 * width], a window row's key then its
    value for each layer; ``valid`` [batch, window] (uint8) marks the rows a request
    has. ``cos`` / ``sin`` are [window, head_dim / 2] FP32: the rotation applied to
    a row's key, pairing dimension ``d`` with ``d + head_dim / 2``. Returns
    softmax(query . rotated key) @ value over the valid rows, [batch, 2, width],
    and zeros for a request with none.
    """
    bs, streams, width = query.shape
    head_dim = _check(query, width=width, heads=heads)
    half = head_dim // 2
    window, layers = context.shape[1], context.shape[2]
    assert streams == 2 and context.shape == (bs, window, layers, 2 * width)
    assert context.dtype == query.dtype and context.is_contiguous()
    assert valid.shape == (bs, window) and valid.dtype == torch.uint8
    assert cos.shape == sin.shape == (window, half)
    assert cos.dtype == sin.dtype == torch.float32
    assert cos.is_contiguous() and sin.is_contiguous() and valid.is_contiguous()
    out = torch.empty_like(query)
    if bs:
        _context_attention_kernel[(bs * 2 * heads,)](
            query,
            context,
            valid,
            cos,
            sin,
            out,
            WIDTH=width,
            HEADS=heads,
            HALF=half,
            WINDOW=window,
            LAYERS=layers,
            LAYER=layer,
            # Measured on B300 at window 256: one 256-row pass at 4 warps takes
            # 3.9 us, 32-row tiles 10.3 us; re-tune when the kernel changes.
            TILE=min(256, triton.next_power_of_2(window)),
            num_warps=4,
        )
    return out


def corrector_draw(
    scores: torch.Tensor,
    noise: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    candidate_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw each request's token from q = softmax(scores / T) over its candidates.

    ``scores`` and ``noise`` are [batch, K] FP32, ``noise`` holding Exp(1) draws;
    ``temperatures`` [batch] FP32 is positive; ``greedy_mask`` [batch] is uint8;
    ``candidate_ids`` [batch, K] is int64. A sampled row takes
    argmax(q / noise) and a greedy row argmax(scores), the first on a tie.
    Returns the tokens, [batch] int64, and each row's q, [batch, K] FP32: the
    point mass on its token for a greedy row.
    """
    bs, pool = scores.shape
    assert scores.is_cuda and 0 < pool <= DRAW_MAX_POOL
    assert scores.dtype == noise.dtype == temperatures.dtype == torch.float32
    assert greedy_mask.dtype == torch.uint8 and candidate_ids.dtype == torch.int64
    assert noise.shape == candidate_ids.shape == (bs, pool)
    assert temperatures.shape == greedy_mask.shape == (bs,)
    for tensor in (scores, noise, temperatures, greedy_mask, candidate_ids):
        assert tensor.is_contiguous()
    tokens = candidate_ids.new_empty((bs,))
    q = torch.empty_like(scores)
    if bs:
        _draw_kernel[(bs,)](
            scores,
            noise,
            temperatures,
            greedy_mask,
            candidate_ids,
            tokens,
            q,
            POOL=pool,
            BLOCK_POOL=triton.next_power_of_2(pool),
            num_warps=8,
        )
    return tokens, q


# --- Batched corrector rollout ---
#
# The rollout above takes about a dozen launches per corrector layer and slot,
# each a small problem per request. These kernels run one phase of a slot for
# every request of the batch: per layer, (1) the self norm, qkv projection and
# history attention, (2) the self output, (3) the cross norm and query and the
# context attention, (4) the cross output, (5) the MLP norm and SiLU(gate) * up,
# (6) the down projection; then the output head's correction and its scores and
# draw. Each projection is split over column blocks so no program reads more
# than 32 KB of weights; with PDL a kernel reads them before it waits on the
# previous launch. Fourteen launches per slot at two layers.
#
# Same math and rounding points as ``TransformerCorrector.propose``: products
# round to the activation dtype where its matmuls do, norms and softmaxes keep
# FP32 statistics, the output head runs in FP32 and the draw is
# ``corrector_draw``'s. Only the order of FP32 sums differs, and each residual
# update rounds once, as the exact sum would.
#
# Rows are a request's two streams, [batch, 2, width] row-major; a program owns
# ``BLOCK_M`` rows, so both streams of a request sit in one program.


@triton.jit
def _rollout_streams(
    STREAMS,
    TABLE,
    HIDDEN_QUERY,
    token,
    request,
    stream,
    rows,
    live,
    cols,
    slot,
    WIDTH: tl.constexpr,
    SLOTS: tl.constexpr,
    FIRST: tl.constexpr,
):
    """A program's rows of the residual streams, columns ``cols``. On a slot's
    first layer they are the slot's inputs: the previous token's row of the
    token table, plus the draft hidden state's projection on stream 1."""
    if FIRST:
        tokens = tl.load(TABLE + token[:, None] * WIDTH + cols[None, :], mask=live[:, None], other=0.0)
        query = tl.load(
            HIDDEN_QUERY + (request[:, None] * SLOTS + slot) * WIDTH + cols[None, :],
            mask=(live & (stream == 1))[:, None],
            other=0.0,
        )
        x = (tokens.to(tl.float32) + query.to(tl.float32)).to(STREAMS.dtype.element_ty)
    else:
        x = tl.load(STREAMS + rows[:, None] * WIDTH + cols[None, :], mask=live[:, None], other=0.0)
    return x


@triton.jit(do_not_specialize=["prev_stride", "slot", "num_rows"])
def _rollout_self_attention_kernel(
    STREAMS,
    TABLE,
    PREV,
    prev_stride,
    HIDDEN_QUERY,
    NORM,
    QKV,
    HISTORY,
    ATTN,
    slot,
    num_rows,
    FIRST: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EPS: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    group = tl.program_id(0)
    head = tl.program_id(1)
    rows = group * BLOCK_M + tl.arange(0, BLOCK_M)
    live = rows < num_rows
    request = rows // 2
    stream = rows % 2
    cols = tl.arange(0, WIDTH)
    if FIRST:
        token = tl.load(PREV + request * prev_stride, mask=live, other=0)
    else:
        token = request
    x = _rollout_streams(
        STREAMS, TABLE, HIDDEN_QUERY, token, request, stream, rows, live, cols, slot,
        WIDTH, SLOTS, FIRST,
    )
    if FIRST:
        # Head 0 records the slot's inputs as the residual streams.
        tl.store(
            STREAMS + rows[:, None] * WIDTH + cols[None, :],
            x,
            mask=(live & (head == 0))[:, None],
        )
    x = x.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / WIDTH + EPS)

    # This head's query, key and value columns: [width, 3 * width] input-major,
    # the queries, then each head's key and value.
    dim = tl.arange(0, HEAD_DIM)
    query = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    key = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    value = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    for k in range(0, WIDTH, BLOCK_K):
        kk = k + tl.arange(0, BLOCK_K)
        chunk = _rollout_streams(
            STREAMS, TABLE, HIDDEN_QUERY, token, request, stream, rows, live, kk, slot,
            WIDTH, SLOTS, FIRST,
        ).to(tl.float32)
        weight = tl.load(NORM + kk).to(tl.float32)
        normed = ((chunk * inv_rms[:, None]) * weight[None, :]).to(QKV.dtype.element_ty)
        columns = QKV + kk[:, None] * (3 * WIDTH) + dim[None, :]
        query = tl.dot(normed, tl.load(columns + head * HEAD_DIM), query)
        own = columns + WIDTH + head * 2 * HEAD_DIM
        key = tl.dot(normed, tl.load(own), key)
        value = tl.dot(normed, tl.load(own + HEAD_DIM), value)

    # [batch, heads, slots, 2 * head_dim]: the token stream's (0) key and value
    # are this slot's history entry, read by both streams of the request.
    past = HISTORY + (request * HEADS + head) * (SLOTS * 2 * HEAD_DIM)
    entry = past[:, None] + slot * 2 * HEAD_DIM + dim[None, :]
    writes = (live & (stream == 0))[:, None]
    tl.store(entry, key.to(HISTORY.dtype.element_ty), mask=writes)
    tl.store(entry + HEAD_DIM, value.to(HISTORY.dtype.element_ty), mask=writes)
    # Stream 1 reads the entry stream 0's threads of this program just stored.
    tl.debug_barrier()

    query = query.to(QKV.dtype.element_ty).to(tl.float32)
    index = tl.arange(0, BLOCK_SLOTS)
    seen = index <= slot
    history = past[:, None, None] + index[None, :, None] * (2 * HEAD_DIM) + dim[None, None, :]
    reads = live[:, None, None] & seen[None, :, None]
    keys = tl.load(history, mask=reads, other=0.0).to(tl.float32)
    scores = tl.sum(keys * query[:, None, :], axis=2)
    scores = tl.where(seen[None, :], scores, _MASKED)
    top = tl.max(scores, axis=1)
    weights = tl.where(seen[None, :], tl.exp(scores - top[:, None]), 0.0)
    values = tl.load(history + HEAD_DIM, mask=reads, other=0.0).to(tl.float32)
    attended = tl.sum(weights[:, :, None] * values, axis=1) / tl.sum(weights, axis=1)[:, None]
    tl.store(
        ATTN + rows[:, None] * WIDTH + head * HEAD_DIM + dim[None, :],
        attended.to(ATTN.dtype.element_ty),
        mask=live[:, None],
    )


@triton.jit(do_not_specialize=["num_rows"])
def _rollout_linear_residual_kernel(
    INPUT,
    RESIDUAL,
    WEIGHT,
    OUT,
    num_rows,
    IN_DIM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """``out[:, n] = residual[:, n] + input @ weight[:, n]`` for ``BLOCK_N``
    columns ``n``, rounded once as ``addmm_`` rounds. The weight block,
    [IN_DIM, BLOCK_N], is read before the wait on the previous launch."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    live = rows < num_rows
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, IN_DIM)
    weight = tl.load(WEIGHT + k[:, None] * OUT_DIM + n[None, :])
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    a = tl.load(INPUT + rows[:, None] * IN_DIM + k[None, :], mask=live[:, None], other=0.0)
    acc = tl.dot(a, weight)
    residual = tl.load(
        RESIDUAL + rows[:, None] * OUT_DIM + n[None, :], mask=live[:, None], other=0.0
    )
    tl.store(
        OUT + rows[:, None] * OUT_DIM + n[None, :],
        (acc + residual.to(tl.float32)).to(OUT.dtype.element_ty),
        mask=live[:, None],
    )


@triton.jit
def _rollout_query_half(normed, weight):
    """One stream's half of a head's query from its normed row [width] and the
    weight block [width, half], rounded to the activation dtype as ``matmul``
    rounds it."""
    query = tl.sum(normed.to(tl.float32)[:, None] * weight.to(tl.float32), axis=0)
    return query.to(weight.dtype).to(tl.float32)


@triton.jit
def _rollout_window_attention(
    query_left,
    query_right,
    rotated_left,
    rotated_right,
    value_left,
    value_right,
    valid,
    OUT,
    HALF: tl.constexpr,
):
    """``_context_attention_kernel``'s single-pass softmax for one query."""
    scores = tl.sum(
        query_left[None, :] * rotated_left + query_right[None, :] * rotated_right, axis=1
    )
    scores = tl.where(valid, scores, _MASKED)
    top = tl.maximum(tl.max(scores, axis=0), _MASKED)
    weights = tl.where(valid, tl.exp(scores - top), 0.0)[:, None]
    total = tl.sum(weights)
    # A request with no valid window row attends to nothing.
    scale = tl.where(total > 0.0, 1.0 / total, 0.0)
    dim = tl.arange(0, HALF)
    tl.store(OUT + dim, tl.sum(weights * value_left, axis=0) * scale)
    tl.store(OUT + HALF + dim, tl.sum(weights * value_right, axis=0) * scale)


@triton.jit
def _rollout_cross_context_kernel(
    STREAMS,
    NORM,
    CROSS_QUERY,
    CONTEXT,
    VALID,
    COS,
    SIN,
    OUT,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    WINDOW: tl.constexpr,
    LAYERS: tl.constexpr,
    LAYER: tl.constexpr,
    BLOCK_WINDOW: tl.constexpr,
    EPS: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """For one request and head: the cross norm of both streams, the head's
    cross query, and ``corrector_context_attention``. The query weights and the
    rotation tables are read before the wait on the previous launch."""
    request = tl.program_id(0)
    head = tl.program_id(1)
    k = tl.arange(0, WIDTH)
    dim = tl.arange(0, HALF)
    columns = CROSS_QUERY + k[:, None] * WIDTH + head * 2 * HALF + dim[None, :]
    weight_left = tl.load(columns)
    weight_right = tl.load(columns + HALF)
    norm = tl.load(NORM + k).to(tl.float32)
    index = tl.arange(0, BLOCK_WINDOW)
    inside = index < WINDOW
    take = inside[:, None]
    table = index[:, None] * HALF + dim[None, :]
    cos = tl.load(COS + table, mask=take, other=0.0)
    sin = tl.load(SIN + table, mask=take, other=0.0)
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    valid = inside & (tl.load(VALID + request * WINDOW + index, mask=inside, other=0) != 0)
    stride = LAYERS * 2 * WIDTH
    rows = CONTEXT + request * WINDOW * stride + LAYER * 2 * WIDTH + head * 2 * HALF
    rows = rows + index[:, None] * stride + dim[None, :]
    key_left = tl.load(rows, mask=take, other=0.0).to(tl.float32)
    key_right = tl.load(rows + HALF, mask=take, other=0.0).to(tl.float32)
    rotated_left = key_left * cos - key_right * sin
    rotated_right = key_right * cos + key_left * sin
    value_left = tl.load(rows + WIDTH, mask=take, other=0.0).to(tl.float32)
    value_right = tl.load(rows + WIDTH + HALF, mask=take, other=0.0).to(tl.float32)
    for stream in tl.static_range(2):
        x = tl.load(STREAMS + (request * 2 + stream) * WIDTH + k).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
        normed = ((x * inv_rms) * norm).to(weight_left.dtype)
        _rollout_window_attention(
            _rollout_query_half(normed, weight_left),
            _rollout_query_half(normed, weight_right),
            rotated_left,
            rotated_right,
            value_left,
            value_right,
            valid,
            OUT + (request * 2 + stream) * WIDTH + head * 2 * HALF,
            HALF,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _rollout_mlp_up_kernel(
    STREAMS,
    NORM,
    GATE_UP,
    HIDDEN,
    num_rows,
    WIDTH: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPS: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """The MLP norm and ``BLOCK_N`` columns of SiLU(gate) * up; the gate and up
    blocks are read before the wait on the previous launch."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    live = rows < num_rows
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, WIDTH)
    columns = GATE_UP + k[:, None] * (2 * INTER) + n[None, :]
    gate_weight = tl.load(columns)
    up_weight = tl.load(columns + INTER)
    norm = tl.load(NORM + k).to(tl.float32)
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(STREAMS + rows[:, None] * WIDTH + k[None, :], mask=live[:, None], other=0.0)
    x = x.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / WIDTH + EPS)
    normed = ((x * inv_rms[:, None]) * norm[None, :]).to(GATE_UP.dtype.element_ty)
    # gate_up rounds to the activation dtype; silu_and_mul then works in FP32.
    gate = tl.dot(normed, gate_weight).to(GATE_UP.dtype.element_ty).to(tl.float32)
    up = tl.dot(normed, up_weight).to(GATE_UP.dtype.element_ty).to(tl.float32)
    hidden = gate / (1.0 + tl.exp(-gate)) * up
    tl.store(
        HIDDEN + rows[:, None] * INTER + n[None, :],
        hidden.to(HIDDEN.dtype.element_ty),
        mask=live[:, None],
    )


@triton.jit(do_not_specialize=["slot", "head_stride"])
def _rollout_correction_kernel(
    STREAMS,
    NORM,
    HIDDEN_PART,
    HEAD_WEIGHT,
    head_stride,
    CORRECTION,
    slot,
    WIDTH: tl.constexpr,
    EMB: tl.constexpr,
    STATE_OFFSET: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    EPS: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """``BLOCK_E`` entries of a request's FP32 correction, SiLU(hidden_part +
    RMSNorm(streams[:, 1]) @ head_weight[:, hidden:].T)."""
    request = tl.program_id(0)
    out = tl.program_id(1) * BLOCK_E + tl.arange(0, BLOCK_E)
    k = tl.arange(0, WIDTH)
    weight = tl.load(HEAD_WEIGHT + out[:, None] * head_stride + STATE_OFFSET + k[None, :])
    norm = tl.load(NORM + k).to(tl.float32)
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(STREAMS + (request * 2 + 1) * WIDTH + k).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    state = (x * inv_rms) * norm
    pre = tl.load(HIDDEN_PART + (request * SLOTS + slot) * EMB + out)
    pre = pre + tl.sum(weight.to(tl.float32) * state[None, :], axis=1)
    tl.store(CORRECTION + request * EMB + out, pre / (1.0 + tl.exp(-pre)))


@triton.jit
def _rollout_draw(
    SCORES,
    NOISE,
    TEMPERATURES,
    GREEDY,
    CANDIDATES,
    PICK,
    Q_ROW,
    request,
    POOL: tl.constexpr,
    BLOCK_POOL: tl.constexpr,
    SAMPLED: tl.constexpr,
):
    """``_draw_kernel``'s draw for one request; the scores come from other
    programs of the launch, so they are read past L1."""
    index = tl.arange(0, BLOCK_POOL)
    inside = index < POOL
    row = request * POOL + index
    scores = tl.load(SCORES + row, mask=inside, other=_NEG_INF, cache_modifier=".cg")
    top = tl.argmax(scores, axis=0, tie_break_left=True)
    if SAMPLED:
        greedy = tl.load(GREEDY + request) != 0
        scaled = scores / tl.load(TEMPERATURES + request)
        weights = tl.exp(scaled - tl.max(scaled, axis=0))
        q = weights / tl.sum(weights, axis=0)
        # Exponential race: argmax(q / E), E ~ Exp(1), is an exact draw from q.
        noise = tl.maximum(tl.load(NOISE + row, mask=inside, other=1.0), _TINY)
        drawn = tl.argmax(q / noise, axis=0, tie_break_left=True)
        choice = tl.where(greedy, top, drawn)
        point_mass = tl.where(index == top, 1.0, 0.0)
        tl.store(Q_ROW + index, tl.where(greedy, point_mass, q), mask=inside)
    else:
        choice = top
    tl.store(PICK, tl.load(CANDIDATES + request * POOL + choice))


@triton.jit(do_not_specialize=["slot", "head_stride"])
def _rollout_head_kernel(
    STREAMS,
    NORM,
    HIDDEN_PART,
    HEAD_WEIGHT,
    head_stride,
    OUT_WEIGHT,
    CANDIDATES,
    UNARY,
    NOISE,
    TEMPERATURES,
    GREEDY,
    SCORES,
    COUNTS,
    PICKS,
    Q,
    CORRECTION,
    slot,
    WIDTH: tl.constexpr,
    EMB: tl.constexpr,
    STATE_OFFSET: tl.constexpr,
    SLOTS: tl.constexpr,
    CORRECTED: tl.constexpr,
    POOL: tl.constexpr,
    BLOCK_POOL: tl.constexpr,
    CHUNKS: tl.constexpr,
    SPAN: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLED: tl.constexpr,
    EPS: tl.constexpr,
    PRECOMPUTED: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    """The FP32 output head of a corrected slot over ``POOL / CHUNKS`` of a
    request's candidates, then, in the request's last program to finish, the draw.

    ``HEAD_WEIGHT`` is ``embed_proj[0].weight``, [EMB, hidden + width]: the state
    part starts at column ``STATE_OFFSET``. ``OUT_WEIGHT`` is ``embed_proj[2]``'s,
    [vocab, EMB]. Both are read in their own dtype and widened exactly to FP32. With
    ``PRECOMPUTED`` the correction is ``_rollout_correction_kernel``'s, read
    from ``CORRECTION`` [batch, EMB].
    """
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    request = tl.program_id(0)
    part = tl.program_id(1)
    corrected_slot = slot - (SLOTS - CORRECTED)
    out = tl.arange(0, EMB)
    if PRECOMPUTED:
        correction = tl.load(CORRECTION + request * EMB + out)
    else:
        state_row = STREAMS + (request * 2 + 1) * WIDTH
        cols = tl.arange(0, WIDTH)
        x = tl.load(state_row + cols).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
        acc = tl.zeros((EMB,), dtype=tl.float32)
        for k in range(0, WIDTH, BLOCK_K):
            kk = k + tl.arange(0, BLOCK_K)
            state = (tl.load(state_row + kk).to(tl.float32) * inv_rms) * tl.load(NORM + kk).to(
                tl.float32
            )
            weight = tl.load(HEAD_WEIGHT + out[:, None] * head_stride + STATE_OFFSET + kk[None, :])
            acc += tl.sum(weight.to(tl.float32) * state[None, :], axis=1)
        pre = tl.load(HIDDEN_PART + (request * SLOTS + slot) * EMB + out) + acc
        correction = pre / (1.0 + tl.exp(-pre))

    base = request * POOL + part * SPAN
    unary = UNARY + (request * CORRECTED + corrected_slot) * POOL + part * SPAN
    for c in range(0, SPAN, BLOCK_C):
        index = c + tl.arange(0, BLOCK_C)
        ids = tl.load(CANDIDATES + base + index)
        rows = tl.load(OUT_WEIGHT + ids[:, None] * EMB + out[None, :]).to(tl.float32)
        scores = tl.load(unary + index).to(tl.float32) + tl.sum(rows * correction[None, :], axis=1)
        tl.store(SCORES + base + index, scores)

    # Every thread's scores are stored before the count is released.
    tl.debug_barrier()
    pick = PICKS + request * SLOTS + slot
    q_row = Q + (request * CORRECTED + corrected_slot) * POOL
    if CHUNKS == 1:
        _rollout_draw(SCORES, NOISE, TEMPERATURES, GREEDY, CANDIDATES, pick, q_row, request,
                      POOL, BLOCK_POOL, SAMPLED)
    else:
        arrived = tl.atomic_add(COUNTS + request, 1, sem="acq_rel", scope="gpu")
        if arrived == CHUNKS - 1:
            _rollout_draw(SCORES, NOISE, TEMPERATURES, GREEDY, CANDIDATES, pick, q_row, request,
                          POOL, BLOCK_POOL, SAMPLED)
            tl.atomic_xchg(COUNTS + request, 0, sem="relaxed", scope="gpu")


def _rollout_rows(bs: int, block_m: int) -> int:
    return triton.cdiv(2 * bs, block_m)


def _rollout_launch(pdl: bool) -> dict:
    """Launch options: with ``pdl`` a kernel may start while the previous one
    finishes; every batched kernel waits for it (gdc_wait) before it reads an
    activation or writes anything."""
    return {"USE_GDC": pdl, "launch_pdl": True} if pdl else {"USE_GDC": False}


def corrector_rollout_self_attention(
    *,
    streams: torch.Tensor,
    token_table: torch.Tensor,
    previous: torch.Tensor | None,
    hidden_query: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    qkv: torch.Tensor,
    history: torch.Tensor,
    attn: torch.Tensor,
    slot: int,
    heads: int,
    block_m: int = 16,
    block_k: int = 64,
    pdl: bool = False,
) -> None:
    """One slot's self norm, query/key/value and history attention for a batch.

    ``streams`` [batch, 2, width] holds the residual streams, or, when
    ``previous`` [batch] (any stride) gives each request's last token, receives
    the slot's inputs: ``token_table[previous]`` on stream 0, plus
    ``hidden_query[:, slot]`` ([batch, slots, width]) on stream 1. ``qkv`` is the
    slot's [width, 3 * width] plan matrix; ``history`` [batch, heads, slots,
    2 * head_dim] gets the slot's token-stream key and value; ``attn``
    [batch, 2, width] the attended values.
    """
    bs, _, width = streams.shape
    head_dim = width // heads
    slots = history.shape[2]
    first = previous is not None
    _rollout_self_attention_kernel[(_rollout_rows(bs, block_m), heads)](
        streams,
        token_table,
        previous if first else streams,
        previous.stride(0) if first else 0,
        hidden_query,
        norm_weight,
        qkv,
        history,
        attn,
        slot,
        2 * bs,
        FIRST=first,
        WIDTH=width,
        HEADS=heads,
        HEAD_DIM=head_dim,
        SLOTS=slots,
        BLOCK_SLOTS=triton.next_power_of_2(slots),
        BLOCK_M=block_m,
        BLOCK_K=min(block_k, width),
        EPS=eps,
        num_warps=4,
        **_rollout_launch(pdl),
    )


def corrector_rollout_linear_residual(
    *,
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    block_m: int = 16,
    block_n: int = 64,
    pdl: bool = False,
) -> None:
    """``out = residual + input @ weight``: [batch, 2, out_dim] from [batch, 2,
    in_dim] and the input-major [in_dim, out_dim] weight, ``block_n`` columns
    per program."""
    bs, _, out_dim = out.shape
    in_dim = input.shape[-1]
    block_n = min(block_n, out_dim)
    _rollout_linear_residual_kernel[(_rollout_rows(bs, block_m), out_dim // block_n)](
        input,
        residual,
        weight,
        out,
        2 * bs,
        IN_DIM=in_dim,
        OUT_DIM=out_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4 if in_dim * block_n <= 256 * 64 else 8,
        **_rollout_launch(pdl),
    )


def corrector_rollout_cross_context(
    *,
    streams: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    cross_query: torch.Tensor,
    context: torch.Tensor,
    valid: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
    layer: int,
    heads: int,
    pdl: bool = False,
    num_warps: int = 8,
) -> None:
    """The cross query of ``streams``' cross norm and slot's ``cross_query``
    [width, width], then ``corrector_context_attention`` into ``out``; one
    program per request and head."""
    bs, _, width = streams.shape
    window, layers = context.shape[1], context.shape[2]
    _rollout_cross_context_kernel[(bs, heads)](
        streams,
        norm_weight,
        cross_query,
        context,
        valid,
        cos,
        sin,
        out,
        WIDTH=width,
        HEADS=heads,
        HALF=width // heads // 2,
        WINDOW=window,
        LAYERS=layers,
        LAYER=layer,
        BLOCK_WINDOW=triton.next_power_of_2(window),
        EPS=eps,
        num_warps=num_warps,
        **_rollout_launch(pdl),
    )


def corrector_rollout_mlp_up(
    *,
    streams: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    gate_up: torch.Tensor,
    hidden: torch.Tensor,
    block_m: int = 16,
    block_n: int = 32,
    pdl: bool = False,
) -> None:
    """``hidden`` [batch, 2, inter] = SiLU(gate) * up of ``streams``' MLP norm
    times ``gate_up`` [width, 2 * inter]."""
    bs, _, width = streams.shape
    inter = hidden.shape[-1]
    _rollout_mlp_up_kernel[(_rollout_rows(bs, block_m), inter // block_n)](
        streams,
        norm_weight,
        gate_up,
        hidden,
        2 * bs,
        WIDTH=width,
        INTER=inter,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        EPS=eps,
        num_warps=4,
        **_rollout_launch(pdl),
    )


def corrector_rollout_correction(
    *,
    streams: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hidden_part: torch.Tensor,
    head_weight: torch.Tensor,
    correction: torch.Tensor,
    slot: int,
    block_e: int = 32,
    pdl: bool = False,
) -> None:
    """``correction`` [batch, emb] FP32 = SiLU(hidden_part[:, slot] +
    RMSNorm(streams[:, 1]) @ head_weight[:, hidden:].T)."""
    bs, _, width = streams.shape
    slots, emb = hidden_part.shape[1], hidden_part.shape[2]
    _rollout_correction_kernel[(bs, emb // block_e)](
        streams,
        norm_weight,
        hidden_part,
        head_weight,
        head_weight.stride(0),
        correction,
        slot,
        WIDTH=width,
        EMB=emb,
        STATE_OFFSET=head_weight.shape[1] - width,
        SLOTS=slots,
        BLOCK_E=block_e,
        EPS=eps,
        num_warps=4,
        **_rollout_launch(pdl),
    )


def corrector_rollout_head(
    *,
    streams: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hidden_part: torch.Tensor,
    head_weight: torch.Tensor,
    out_weight: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_scores: torch.Tensor,
    noise: torch.Tensor | None,
    temperatures: torch.Tensor | None,
    greedy_mask: torch.Tensor | None,
    scores: torch.Tensor,
    counts: torch.Tensor,
    picks: torch.Tensor,
    q: torch.Tensor | None,
    slot: int,
    chunks: int,
    block_c: int = 32,
    block_k: int = 32,
    correction: torch.Tensor | None = None,
    pdl: bool = False,
) -> None:
    """A corrected slot's output head and draw for a batch.

    The correction is SiLU(hidden_part[:, slot] + RMSNorm(streams[:, 1]) @
    head_weight[:, hidden:].T), or ``correction`` [batch, emb] when given; a
    request's scores over its pool ``candidate_ids`` [batch, K] are
    ``unary_scores`` [batch, corrected, K] at the slot plus
    ``out_weight[candidate_ids] @ correction``. The pick goes to ``picks``
    [batch, slots]; with ``noise`` [batch, K] it is drawn as ``corrector_draw``
    draws and q goes to ``q`` [batch, corrected, K]. ``counts`` [batch] int32
    must be zero; the launch leaves it zero.
    """
    bs, slots = picks.shape
    emb = hidden_part.shape[-1]
    pool = candidate_ids.shape[1]
    width = streams.shape[-1]
    sampled = noise is not None
    assert pool % chunks == 0 and (pool // chunks) % block_c == 0
    _rollout_head_kernel[(bs, chunks)](
        streams,
        norm_weight,
        hidden_part,
        head_weight,
        head_weight.stride(0),
        out_weight,
        candidate_ids,
        unary_scores,
        noise if sampled else scores,
        temperatures if sampled else scores,
        greedy_mask if sampled else counts,
        scores,
        counts,
        picks,
        q if sampled else scores,
        scores if correction is None else correction,
        slot,
        WIDTH=width,
        EMB=emb,
        STATE_OFFSET=head_weight.shape[1] - width,
        SLOTS=slots,
        CORRECTED=unary_scores.shape[1],
        POOL=pool,
        BLOCK_POOL=triton.next_power_of_2(pool),
        CHUNKS=chunks,
        SPAN=pool // chunks,
        BLOCK_C=block_c,
        BLOCK_K=min(block_k, width),
        SAMPLED=sampled,
        EPS=eps,
        PRECOMPUTED=correction is not None,
        num_warps=8,
        **_rollout_launch(pdl),
    )


# ---------------------------------------------------------------------------
# Domino candidate pool from vocab-sharded head logits, one all-gather.
#
# The pool is the ``pool`` ids with the highest max-over-slots logit. Each rank
# selects its shard's top ``k`` (shard select), packs every selected id with its
# per-slot logits into one int16 payload [batch, 2 + corrected, k] (lanes 0-1
# the id, then each corrected slot's BF16 logit bits), and the ranks gather the
# payloads; every rank then selects the pool from the gathered candidates
# (merge). Both selections keep torch.topk(sorted=False)'s CUDA order: entries
# above the k-th largest value in input order, then entries equal to it in
# input order until k are taken (aten/src/ATen/native/cuda/TensorTopK.cu,
# gatherTopK). Values compare as radix keys (TopKTypeConfig<BFloat16>), so
# every NaN ranks above +inf and -0.0 below +0.0, as there. The max over slots
# is taken on the keys too: a max tied between -0.0 and +0.0 is +0.0 here,
# where torch's amax may return either zero.
#
# A program owns one request's row and keeps its keys in registers: the k-th
# key is found bit by bit (16 counting passes), and one prefix sum over
# (above, equal) flags packed in one int32 gives each selected entry its slot.
# ---------------------------------------------------------------------------


@triton.jit
def _pool_radix_key(bits):
    """Order-preserving key of BF16 bit patterns (int16 in, int32 out)."""
    u = bits.to(tl.int32) & 0xFFFF
    key = tl.where(u >= 0x8000, u ^ 0xFFFF, u ^ 0x8000)
    return tl.where((u & 0x7FFF) > 0x7F80, 0xFFFF, key)


@triton.jit
def _pool_select(key, k):
    """Which entries the top ``k`` of ``key`` takes (keys < 0 never) and each
    one's output slot: those above the k-th key, then those equal to it."""
    thr = tl.full([], 0, tl.int32)
    for i in tl.static_range(16):
        cand = thr | (1 << (15 - i))
        count = tl.sum((key >= cand).to(tl.int32), axis=0)
        thr = tl.where(count >= k, cand, thr)
    above = key > thr
    equal = key == thr
    # Fewer than 32768 entries: the equal count shifted 16 bits stays below the
    # int32 sign bit (at 32768 it wraps and a slot goes negative).
    flags = above.to(tl.int32) + (equal.to(tl.int32) << 16)
    incl = tl.cumsum(flags, axis=0)
    seen_above = incl & 0xFFFF
    seen_equal = incl >> 16
    num_above = tl.sum(above.to(tl.int32), axis=0)
    take = above | (equal & (seen_equal <= k - num_above))
    slot = tl.where(above, seen_above, num_above + seen_equal) - 1
    return take, slot


@triton.jit(do_not_specialize=["vocab_start"])
def _pool_shard_select_kernel(
    logits,
    batch_stride,
    slot_stride,
    packed,
    first_slot,
    num_org,
    vocab_start,
    shard,
    CORRECTED: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    org = offs < num_org
    base = logits + row.to(tl.int64) * batch_stride + first_slot * slot_stride
    key = tl.full([BLOCK], -1, tl.int32)
    for j in tl.static_range(CORRECTED):
        bits = tl.load(base + j * slot_stride + offs, mask=org, other=0)
        key = tl.maximum(key, _pool_radix_key(bits))
    # Shard padding scores -inf (key 0x7F), as the reference fills it.
    key = tl.where(org, key, tl.where(offs < shard, 0x7F, -1))
    take, slot = _pool_select(key, K)
    out = packed + row.to(tl.int64) * ((2 + CORRECTED) * K) + slot
    ids = vocab_start + offs
    tl.store(out, (ids & 0xFFFF).to(tl.int16), mask=take)
    tl.store(out + K, (ids >> 16).to(tl.int16), mask=take)
    for j in tl.static_range(CORRECTED):
        # Padding carries -inf (0xFF80) so the merge scores it as here.
        bits = tl.load(base + j * slot_stride + offs, mask=take & org, other=-128)
        tl.store(out + (2 + j) * K, bits, mask=take)


@triton.jit(do_not_specialize=["bs"])
def _pool_merge_kernel(
    gathered,
    ids_out,
    scores_out,
    bs,
    CORRECTED: tl.constexpr,
    K_LOCAL: tl.constexpr,
    COUNT: tl.constexpr,
    POOL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lanes = 2 + CORRECTED
    offs = tl.arange(0, BLOCK)
    valid = offs < COUNT
    rank = offs // K_LOCAL
    entry = (
        rank.to(tl.int64) * bs * (lanes * K_LOCAL)
        + row * (lanes * K_LOCAL)
        + (offs - rank * K_LOCAL)
    )
    src = gathered + entry
    key = tl.full([BLOCK], -1, tl.int32)
    for j in tl.static_range(CORRECTED):
        bits = tl.load(src + (2 + j) * K_LOCAL, mask=valid, other=0)
        key = tl.maximum(key, _pool_radix_key(bits))
    key = tl.where(valid, key, -1)
    take, slot = _pool_select(key, POOL)
    lo = tl.load(src, mask=take, other=0).to(tl.int32) & 0xFFFF
    hi = tl.load(src + K_LOCAL, mask=take, other=0).to(tl.int32)
    tl.store(ids_out + row.to(tl.int64) * POOL + slot, (lo | (hi << 16)).to(tl.int64), mask=take)
    for j in tl.static_range(CORRECTED):
        bits = tl.load(src + (2 + j) * K_LOCAL, mask=take, other=0)
        # The reference sums each base logit with zeros from the other ranks,
        # which turns -0.0 into +0.0.
        bits = tl.where(bits == -32768, 0, bits).to(tl.int16)
        tl.store(scores_out + (row.to(tl.int64) * CORRECTED + j) * POOL + slot, bits, mask=take)


def _pool_warps(block: int) -> int:
    return max(4, min(32, block // 1024))


def domino_pool_shard_select(
    logits: torch.Tensor,
    *,
    first_slot: int,
    num_org: int,
    vocab_start: int,
    k: int,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Pack a shard's top ``k`` candidates for the pool gather.

    ``logits`` [batch, slots, shard] BF16 contiguous are the head's logits over
    this rank's vocab shard; slots from ``first_slot`` on are scored by their
    max, ids at or beyond ``num_org`` score -inf. Returns int16 [batch,
    2 + corrected, k]: the selected global ids (``vocab_start`` + column) as
    low and high halves, then each corrected slot's logit bits, in
    torch.topk(sorted=False)'s CUDA order.
    """
    bs, slots, shard = logits.shape
    corrected = slots - first_slot
    assert logits.dtype == torch.bfloat16 and logits.is_contiguous()
    assert 0 < k <= shard < 32768 and corrected > 0
    block = triton.next_power_of_2(shard)
    packed = torch.empty((bs, 2 + corrected, k), dtype=torch.int16, device=logits.device)
    if bs == 0:
        return packed
    bits = logits.view(torch.int16)
    _pool_shard_select_kernel[(bs,)](
        bits,
        bits.stride(0),
        bits.stride(1),
        packed,
        first_slot,
        num_org,
        vocab_start,
        shard,
        CORRECTED=corrected,
        K=k,
        BLOCK=block,
        num_warps=num_warps or _pool_warps(block),
    )
    return packed


def domino_pool_merge(
    gathered: torch.Tensor, *, pool: int, num_warps: int | None = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The pool from every rank's ``domino_pool_shard_select`` payload.

    ``gathered`` int16 [ranks, batch, 2 + corrected, k] is the all-gather of the
    payloads. Returns the pool's ids int64 [batch, pool] and their logits BF16
    [batch, corrected, pool], in torch.topk(sorted=False)'s CUDA order over the
    candidates in rank-major order.
    """
    ranks, bs, lanes, k_local = gathered.shape
    corrected = lanes - 2
    count = ranks * k_local
    assert gathered.dtype == torch.int16 and gathered.is_contiguous()
    assert 0 < pool <= count < 32768 and corrected > 0
    block = triton.next_power_of_2(count)
    ids = torch.empty((bs, pool), dtype=torch.int64, device=gathered.device)
    scores = torch.empty((bs, corrected, pool), dtype=torch.bfloat16, device=gathered.device)
    if bs == 0:
        return ids, scores
    _pool_merge_kernel[(bs,)](
        gathered,
        ids,
        scores.view(torch.int16),
        bs,
        CORRECTED=corrected,
        K_LOCAL=k_local,
        COUNT=count,
        POOL=pool,
        BLOCK=block,
        num_warps=num_warps or _pool_warps(block),
    )
    return ids, scores

