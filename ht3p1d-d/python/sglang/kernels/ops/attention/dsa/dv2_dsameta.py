"""dv2_dsameta.py v0.2 (dv2 DV2R233.22, 12-04 PST, Claude Code; VR200 internal; RIG ONLY). v0.2 = v0.1 (DV2R233.21, kernel
unchanged byte for byte) + dv2_tv_meta_ref_mismatch, an independent torch reference check used by DROPWIDE_TV's CHECK mode.

Page-stride form of sglang's _fused_dsa_target_verify_metadata_kernel (r33 f26eef81
python/sglang/kernels/ops/attention/dsa/metadata.py) for the case page_table_1 is None
(no wide page_size=1 table) and physical_page_size > 1.

Stock walks every token column of each row's live prefix (512-wide blocks), loads
req_to_token for all of them and stores only every physical_page_size-th one into
real_page_table. This form loads only the page-start entries (token p * P for page p)
and stores the same values to the same addresses:

  stock writes real_page_table[r, p] = req_to_token[req(r), p * P] // P for every page p with
  p * P < endw, endw = min(ceil512(min(kv_len, max_seqlen_k)), max_seqlen_k), kv_len = seq + next_n;
  this form writes exactly that set (npages = cdiv(endw, P)), so the outputs are byte-identical.

pid 0 (scalar metadata: cache_seqlens, cu_seqlens_k, seqlens_expanded, dsa_cache_seqlens,
dsa_cu_seqlens_k, optional paged_mqa_ctx_lens_2d) is copied verbatim from stock.
No cross-CTA or cross-GPU synchronization (plain loads and stores; one writer per output word).
"""
from typing import Optional

import torch
import triton
import triton.language as tl

STOCK_BLOCK_N = 512  # stock's column block; defines endw (the written prefix)
_REF_BN = 512  # the reference check's own copy (independent of STOCK_BLOCK_N, so a plant on one is caught by the other)
_REF_CHUNK_WORDS = 1 << 20  # reference gather chunk: ~10 MB transient (full req_to_token rows were 4 MiB each, 3 GiB at 768 rows)


@triton.jit(do_not_specialize=["real_page_table_stride_0", "max_seqlen_k"])
def _dv2_tv_meta_pagestride_kernel(
    seq_lens,
    req_pool_indices,
    req_to_token,
    cache_seqlens,
    cu_seqlens_k,
    seqlens_expanded,
    dsa_cache_seqlens,
    dsa_cu_seqlens_k,
    real_page_table,
    paged_mqa_ctx_lens_2d,
    seq_lens_stride: tl.constexpr,
    req_pool_indices_stride: tl.constexpr,
    req_to_token_stride_0: tl.constexpr,
    req_to_token_stride_1: tl.constexpr,
    real_page_table_stride_0,
    real_page_table_stride_1: tl.constexpr,
    paged_mqa_ctx_lens_stride_0: tl.constexpr,
    paged_mqa_ctx_lens_stride_1: tl.constexpr,
    bs: tl.constexpr,
    max_seqlen_k,
    splits: tl.constexpr,
    dsa_index_topk: tl.constexpr,
    physical_page_size: tl.constexpr,
    next_n: tl.constexpr,
    HAS_PAGED_MQA_CTX_LENS: tl.constexpr,
    BLOCK_BS: tl.constexpr,
    BLOCK_EXPANDED: tl.constexpr,
    BLOCK_P: tl.constexpr,
    STOCK_BN: tl.constexpr,
):
    pid = tl.program_id(0)
    expanded_size: tl.constexpr = bs * next_n

    if pid == 0:  # verbatim from stock
        offs_b = tl.arange(0, BLOCK_BS)
        mask_b = offs_b < bs
        seq = tl.load(seq_lens + offs_b * seq_lens_stride, mask=mask_b, other=0)
        cache_seq = seq.to(tl.int32) + next_n
        cu = tl.cumsum(cache_seq, 0)

        tl.store(cache_seqlens + offs_b, cache_seq, mask=mask_b)
        tl.store(cu_seqlens_k, tl.full((), 0, tl.int32))
        tl.store(cu_seqlens_k + 1 + offs_b, cu, mask=mask_b)

        offs_e = tl.arange(0, BLOCK_EXPANDED)
        mask_e = offs_e < expanded_size
        req_row = offs_e // next_n
        draft_off = offs_e - req_row * next_n
        base_seq = tl.load(
            seq_lens + req_row * seq_lens_stride,
            mask=mask_e,
            other=0,
        ).to(tl.int32)
        expanded_seq = base_seq + draft_off + 1
        expanded_seq = tl.where(mask_e, expanded_seq, 0)
        dsa_seq = tl.minimum(expanded_seq, dsa_index_topk)
        dsa_cu = tl.cumsum(dsa_seq, 0)

        tl.store(seqlens_expanded + offs_e, expanded_seq, mask=mask_e)
        tl.store(dsa_cache_seqlens + offs_e, dsa_seq, mask=mask_e)
        tl.store(dsa_cu_seqlens_k, tl.full((), 0, tl.int32))
        tl.store(dsa_cu_seqlens_k + 1 + offs_e, dsa_cu, mask=mask_e)

        if HAS_PAGED_MQA_CTX_LENS:
            tl.store(
                paged_mqa_ctx_lens_2d
                + req_row * paged_mqa_ctx_lens_stride_0
                + draft_off * paged_mqa_ctx_lens_stride_1,
                base_seq + next_n,
                mask=mask_e,
            )
        return

    page_pid = pid - 1
    out_row = page_pid // splits
    split = page_pid - out_row * splits
    req_row = out_row // next_n
    live = out_row < expanded_size
    req_idx = tl.load(req_pool_indices + req_row * req_pool_indices_stride, mask=live, other=0)
    kv_len = tl.load(seq_lens + req_row * seq_lens_stride, mask=live, other=0).to(tl.int32) + next_n
    # stock's written prefix: whole STOCK_BN blocks that start below min(kv_len, max_seqlen_k), clipped to max_seqlen_k
    lim = tl.minimum(kv_len, max_seqlen_k)
    endw = tl.minimum(tl.cdiv(lim, STOCK_BN) * STOCK_BN, max_seqlen_k)
    endw = tl.where(live, endw, 0)
    npages = tl.cdiv(endw, physical_page_size)
    for pstart in range(split * BLOCK_P, npages, splits * BLOCK_P):
        offs_p = pstart + tl.arange(0, BLOCK_P)
        m = offs_p < npages
        tok = offs_p * physical_page_size
        vals = tl.load(
            req_to_token + req_idx * req_to_token_stride_0 + tok * req_to_token_stride_1,
            mask=m,
            other=0,
        ).to(tl.int32)
        tl.store(
            real_page_table
            + out_row.to(tl.int64) * real_page_table_stride_0
            + offs_p * real_page_table_stride_1,
            vals // physical_page_size,
            mask=m,
        )


def dv2_tv_meta_pagestride(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    seqlens_expanded: torch.Tensor,
    dsa_cache_seqlens: torch.Tensor,
    dsa_cu_seqlens_k: torch.Tensor,
    real_page_table: torch.Tensor,
    bs: int,
    max_seqlen_k: int,
    dsa_index_topk: int,
    physical_page_size: int,
    next_n: int,
    paged_mqa_ctx_lens_2d: Optional[torch.Tensor] = None,
    splits: int = 4,
    block_p: int = 128,
) -> None:
    """Same outputs as fused_dsa_target_verify_metadata(..., page_table_1=None, ...); page_size > 1 only."""
    if bs == 0:
        cu_seqlens_k[:1].zero_()
        dsa_cu_seqlens_k[:1].zero_()
        return
    assert next_n > 0 and physical_page_size > 1 and real_page_table is not None and splits >= 1
    has_ctx = paged_mqa_ctx_lens_2d is not None
    if has_ctx:
        assert paged_mqa_ctx_lens_2d.dtype == torch.int32 and paged_mqa_ctx_lens_2d.dim() == 2
        assert paged_mqa_ctx_lens_2d.size(0) == bs and paged_mqa_ctx_lens_2d.size(1) == next_n
    else:
        paged_mqa_ctx_lens_2d = real_page_table
    expanded_size = bs * next_n
    grid = (1 + expanded_size * splits,)
    _dv2_tv_meta_pagestride_kernel[grid](
        seq_lens,
        req_pool_indices,
        req_to_token,
        cache_seqlens,
        cu_seqlens_k,
        seqlens_expanded,
        dsa_cache_seqlens,
        dsa_cu_seqlens_k,
        real_page_table,
        paged_mqa_ctx_lens_2d,
        seq_lens.stride(0),
        req_pool_indices.stride(0),
        req_to_token.stride(0),
        req_to_token.stride(1),
        real_page_table.stride(0),
        real_page_table.stride(1),
        paged_mqa_ctx_lens_2d.stride(0) if has_ctx else 0,
        paged_mqa_ctx_lens_2d.stride(1) if has_ctx else 0,
        bs,
        max_seqlen_k,
        splits,
        dsa_index_topk,
        physical_page_size,
        next_n,
        has_ctx,
        BLOCK_BS=triton.next_power_of_2(bs),
        BLOCK_EXPANDED=triton.next_power_of_2(expanded_size),
        BLOCK_P=block_p,
        STOCK_BN=STOCK_BLOCK_N,
    )


def dv2_tv_meta_ref_mismatch(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    seqlens_expanded: torch.Tensor,
    dsa_cache_seqlens: torch.Tensor,
    dsa_cu_seqlens_k: torch.Tensor,
    real_page_table: torch.Tensor,
    bs: int,
    max_seqlen_k: int,
    dsa_index_topk: int,
    physical_page_size: int,
    next_n: int,
    paged_mqa_ctx_lens_2d: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Adds the count of output words that differ from an independent torch reference of the stock target-verify
    metadata (the definition in the module doc) into `out` (int64 [1] on the device; new if None) and returns it.
    No host sync and no data-dependent shapes: page columns run to the host bound cdiv(max_seqlen_k, P), gathered in
    row chunks of at most _REF_CHUNK_WORDS words. Never call it inside CUDA-graph capture."""
    if out is None:
        out = torch.zeros(1, dtype=torch.int64, device=seq_lens.device)
    if bs == 0:
        out += (cu_seqlens_k[:1] != 0).sum() + (dsa_cu_seqlens_k[:1] != 0).sum()
        return out
    dev = seq_lens.device
    P = physical_page_size
    s32 = seq_lens[:bs].to(torch.int32)
    cache = s32 + next_n
    bad = (cache_seqlens[:bs] != cache).sum()
    cu = torch.zeros(bs + 1, dtype=torch.int32, device=dev)
    cu[1:] = torch.cumsum(cache, 0).to(torch.int32)
    bad = bad + (cu_seqlens_k[: bs + 1] != cu).sum()
    e = torch.arange(bs * next_n, device=dev)
    q = e // next_n
    ex = (s32[q] + (e - q * next_n) + 1).to(torch.int32)
    bad = bad + (seqlens_expanded[: bs * next_n] != ex).sum()
    dsa = torch.clamp(ex, max=dsa_index_topk)
    bad = bad + (dsa_cache_seqlens[: bs * next_n] != dsa).sum()
    dcu = torch.zeros(bs * next_n + 1, dtype=torch.int32, device=dev)
    dcu[1:] = torch.cumsum(dsa, 0).to(torch.int32)
    bad = bad + (dsa_cu_seqlens_k[: bs * next_n + 1] != dcu).sum()
    if paged_mqa_ctx_lens_2d is not None:
        bad = bad + (paged_mqa_ctx_lens_2d[:bs, :next_n] != cache.unsqueeze(1)).sum()
    lim = torch.clamp(cache[q], max=max_seqlen_k)
    endw = torch.clamp(((lim + _REF_BN - 1) // _REF_BN) * _REF_BN, max=max_seqlen_k)
    npg = (endw + P - 1) // P
    nb = min((max_seqlen_k + P - 1) // P, real_page_table.shape[1])
    bad = bad + (npg > nb).sum()  # a row needing pages past the table counts as a mismatch
    if nb > 0:
        cols = torch.arange(nb, device=dev)
        tok = torch.clamp(cols * P, max=req_to_token.shape[1] - 1).unsqueeze(0)
        req = req_pool_indices[:bs].long()[q].unsqueeze(1)
        rows = bs * next_n
        step = max(1, _REF_CHUNK_WORDS // nb)
        for r0 in range(0, rows, step):
            r1 = min(rows, r0 + step)
            want = req_to_token[req[r0:r1], tok].to(torch.int32) // P  # [r1-r0, nb], never the full row width
            live = cols.unsqueeze(0) < npg[r0:r1].unsqueeze(1)
            bad = bad + ((real_page_table[r0:r1, :nb] != want) & live).sum()
    out += bad
    return out
