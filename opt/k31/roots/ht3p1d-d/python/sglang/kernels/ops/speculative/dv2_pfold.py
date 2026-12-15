# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""dv2 PFOLD v0.2 kernels (DESIGN_DTAIL P2 + P3 packed scan; DV2R335.3, 12-06 PST, Claude Code; VR200 internal; RIG ONLY; used only with
SGLANG_DV2_PFOLD=1 next to SGLANG_DV2_DPOOL=2 and SGLANG_K31_CTOPK_SPLIT=1).

DPOOL2's pooled branch at U = 0 (the served draft) runs: pass 1 (corrector_topk's split: high, low, scatter on the [bs, V] pool
scores) -> dpool_pack -> the all-gather -> dpool_unpack -> pass 2 (the split again on the unpacked [bs, tp * K] BF16 scores). PFOLD
drops the pack and the unpack kernels:
- pfold_pack_topk: pass 1 with the split's own high and low kernels (domino_corrector, unchanged) and a scatter that stores each kept
  key's packed word, (score bits << 16) | (position & 0xFFFF), the word dpool_pack makes, straight into the [bs, U + K] int32 send
  row at the slot the served scatter gives the key.
- pfold_topk_gathered: pass 2's three kernels read each key's score bits from the gathered [tp * bs, U + K] int32 rows in place.
  Logical index o of row b is word U + (o % K) of rank (o // K)'s row b, the (row, rank, k) order dpool_unpack writes, so the keys,
  the histograms and the index-ordered scatter are the ones the served pass 2 computes on the unpacked row.
Same keys, same split, same order: the send words and the pass-2 positions equal the served ones bit for bit (unit: dv2 kit pfold1).
Launches meet only at stream order, as the served split: no memory synchronization.
v0.2 (P3, Tier 0 p3s 20261206-133912-dv2-p3s-9da8: -0.34 / -0.16 us a call at batch 24, output equal): each scatter runs one
block-wide scan of (greater) + (equal << 16) instead of two; _split_chunk refuses chunks over 2**15 keys, so the low half-word
never carries into the high one and both exclusive counts come out exact.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative import domino_corrector as _dc
from sglang.kernels.ops.speculative.domino_corrector import _ctopk_sum_hist, _topk_key


@triton.jit
def _pf_scatter_pack_kernel(
    BITS,
    row_stride,
    HIGH,
    LOW,
    SEND,
    W,
    K: tl.constexpr,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
    U: tl.constexpr,
):
    # _ctopk_scatter_kernel with dpool_pack's word as its only store.
    row = tl.program_id(0)
    split = tl.program_id(1)
    start = split * CHUNK
    index = tl.arange(0, CHUNK)
    bits = tl.load(BITS + row * row_stride + start + index)
    key = _topk_key(bits)
    bins = tl.arange(0, 256)
    high_chunks, high = _ctopk_sum_hist(HIGH, row, S, S_PAD)
    kth_high = tl.max(tl.where(tl.cumsum(high, 0, reverse=True) >= K, bins, -1), 0)
    above = tl.sum(tl.where(bins > kth_high, high, 0), 0)
    low_chunks, low = _ctopk_sum_hist(LOW, row, S, S_PAD)
    kth_low = tl.max(tl.where(tl.cumsum(low, 0, reverse=True) >= K - above, bins, -1), 0)
    kth = kth_high * 256 + kth_low
    chunk_greater = tl.sum(tl.where(bins[None, :] > kth_high, high_chunks, 0), 1) + tl.sum(
        tl.where(bins[None, :] > kth_low, low_chunks, 0), 1
    )
    chunk_equal = tl.sum(tl.where(bins[None, :] == kth_low, low_chunks, 0), 1)
    earlier = tl.arange(0, S_PAD) < split  # pass 1
    next_greater = tl.sum(tl.where(earlier, chunk_greater, 0), 0)
    next_equal = tl.sum(chunk_greater, 0) + tl.sum(tl.where(earlier, chunk_equal, 0), 0)
    is_greater = (key > kth).to(tl.int32)
    is_equal = (key == kth).to(tl.int32)
    both = is_greater + (is_equal << 16)
    scan = tl.cumsum(both, 0) - both  # exclusive: greater count low, equal count high (pass 1)
    at_greater = next_greater + (scan & 0xFFFF)
    at_equal = next_equal + (scan >> 16)
    at = tl.where(is_greater != 0, at_greater, at_equal)
    keep_equal = (is_equal != 0) & (at_equal < K)
    keep = (is_greater != 0) | keep_equal
    # dpool_pack's word: high 16 bits = the BF16 score bits, low 16 bits = the local position.
    word = ((bits.to(tl.int32) & 0xFFFF) << 16) | ((start + index) & 0xFFFF)
    tl.store(SEND + row.to(tl.int64) * W + U + at, word, mask=keep)


@triton.jit
def _pf_gathered_bits(G, row, start, BS, W, LK: tl.constexpr, U: tl.constexpr, CHUNK: tl.constexpr):
    # Score bits (0..0xFFFF, int32) of logical keys start .. start + CHUNK of row `row` of the unpacked [bs, tp * LK] scores.
    o = start + tl.arange(0, CHUNK)
    r = o // LK
    k = o - r * LK
    v = tl.load(G + (r.to(tl.int64) * BS + row) * W + U + k)
    return (v >> 16) & 0xFFFF


@triton.jit
def _pf_high_g_kernel(G, BS, W, HIGH, LK: tl.constexpr, U: tl.constexpr, S: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    split = tl.program_id(1)
    key = _topk_key(_pf_gathered_bits(G, row, split * CHUNK, BS, W, LK, U, CHUNK))
    bins = tl.arange(0, 256)
    tl.store(HIGH + (row * S + split) * 256 + bins, tl.histogram(key >> 8, 256))


@triton.jit
def _pf_low_g_kernel(
    G,
    BS,
    W,
    HIGH,
    LOW,
    LK: tl.constexpr,
    U: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    key = _topk_key(_pf_gathered_bits(G, row, split * CHUNK, BS, W, LK, U, CHUNK))
    high_chunks, high = _ctopk_sum_hist(HIGH, row, S, S_PAD)
    bins = tl.arange(0, 256)
    kth_high = tl.max(tl.where(tl.cumsum(high, 0, reverse=True) >= K, bins, -1), 0)
    low_bins = tl.arange(0, 512)
    low = tl.histogram(tl.where(key >> 8 == kth_high, key & 255, 256), 512)
    tl.store(LOW + (row * S + split) * 256 + low_bins, low, mask=low_bins < 256)


@triton.jit
def _pf_scatter_g_kernel(
    G,
    BS,
    W,
    HIGH,
    LOW,
    VALUES,
    IDS,
    LK: tl.constexpr,
    U: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
    STORE_VALUES: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    start = split * CHUNK
    index = tl.arange(0, CHUNK)
    bits = _pf_gathered_bits(G, row, start, BS, W, LK, U, CHUNK)
    key = _topk_key(bits)
    bins = tl.arange(0, 256)
    high_chunks, high = _ctopk_sum_hist(HIGH, row, S, S_PAD)
    kth_high = tl.max(tl.where(tl.cumsum(high, 0, reverse=True) >= K, bins, -1), 0)
    above = tl.sum(tl.where(bins > kth_high, high, 0), 0)
    low_chunks, low = _ctopk_sum_hist(LOW, row, S, S_PAD)
    kth_low = tl.max(tl.where(tl.cumsum(low, 0, reverse=True) >= K - above, bins, -1), 0)
    kth = kth_high * 256 + kth_low
    chunk_greater = tl.sum(tl.where(bins[None, :] > kth_high, high_chunks, 0), 1) + tl.sum(
        tl.where(bins[None, :] > kth_low, low_chunks, 0), 1
    )
    chunk_equal = tl.sum(tl.where(bins[None, :] == kth_low, low_chunks, 0), 1)
    earlier = tl.arange(0, S_PAD) < split  # pass 2
    next_greater = tl.sum(tl.where(earlier, chunk_greater, 0), 0)
    next_equal = tl.sum(chunk_greater, 0) + tl.sum(tl.where(earlier, chunk_equal, 0), 0)
    is_greater = (key > kth).to(tl.int32)
    is_equal = (key == kth).to(tl.int32)
    both = is_greater + (is_equal << 16)
    scan = tl.cumsum(both, 0) - both  # exclusive: greater count low, equal count high (pass 2)
    at_greater = next_greater + (scan & 0xFFFF)
    at_equal = next_equal + (scan >> 16)
    at = tl.where(is_greater != 0, at_greater, at_equal)
    keep_equal = (is_equal != 0) & (at_equal < K)
    keep = (is_greater != 0) | keep_equal
    if STORE_VALUES:
        tl.store(VALUES + row * K + at, bits.to(tl.int16), mask=keep)
    tl.store(IDS + row * K + at, (start + index).to(tl.int64), mask=keep)


def _split_chunk(n: int, k: int) -> int:
    """corrector_topk's split chunk for rows of n keys and top k, or 0 where corrector_topk would not run the split."""
    if not _dc._K31_CTOPK_SPLIT or n <= 0 or n % _dc.TOPK_CHUNK or not 0 < k <= n:
        return 0
    chunk = _dc._ctopk_chunk(n)
    return chunk if chunk <= 1 << 15 else 0  # v0.2: the packed scan's half-word bound


def decline_reason(num_unary: int, local_vocab: int, local_k: int, tp: int, pool: int) -> str:
    """'' when PFOLD applies to DPOOL2's call with these sizes, else why not (DPOOL2 then runs as before)."""
    if num_unary != 0:
        return "unary %d (the fold packs no unary slot)" % num_unary
    if not _dc._K31_CTOPK_SPLIT:
        return "SGLANG_K31_CTOPK_SPLIT off"
    if local_vocab > 1 << 16:
        return "local vocab %d > 65536" % local_vocab
    if not _split_chunk(local_vocab, local_k):
        return "pass 1 n %d k %d: no CTOPK split" % (local_vocab, local_k)
    if not _split_chunk(tp * local_k, pool):
        return "pass 2 n %d k %d: no CTOPK split" % (tp * local_k, pool)
    return ""


def _warps(chunk: int) -> int:
    return max(4, min(8, chunk // 512))  # _corrector_topk_split's choice


def pfold_pack_topk(scores: torch.Tensor, k: int, *, num_unary: int = 0) -> torch.Tensor:
    """dpool_pack(<no unary>, *corrector_topk(scores, k)) in three launches: the [bs, k] int32 send rows."""
    bs, n = scores.shape
    chunk = _split_chunk(n, k)
    if not (chunk and num_unary == 0 and scores.is_cuda and scores.dtype == torch.bfloat16 and scores.stride(1) == 1
            and n <= 1 << 16):
        raise ValueError("pfold_pack_topk: %s %s stride %s n %d k %d U %d (the caller checks decline_reason first)"
                         % (tuple(scores.shape), scores.dtype, tuple(scores.stride()), n, k, num_unary))
    w = num_unary + k
    send = torch.empty((bs, w), dtype=torch.int32, device=scores.device)
    if bs:
        splits = n // chunk
        hist = torch.empty((2, bs, splits, 256), dtype=torch.int32, device=scores.device)
        bits = scores.view(torch.int16)
        grid = (bs, splits)
        warps = _warps(chunk)
        s_pad = triton.next_power_of_2(splits)
        _dc._ctopk_high_kernel[grid](bits, scores.stride(0), hist[0], S=splits, CHUNK=chunk, num_warps=warps)
        _dc._ctopk_low_kernel[grid](
            bits, scores.stride(0), hist[0], hist[1], K=k, S=splits, S_PAD=s_pad, CHUNK=chunk, num_warps=warps
        )
        _pf_scatter_pack_kernel[grid](
            bits, scores.stride(0), hist[0], hist[1], send, w, K=k, S=splits, S_PAD=s_pad, CHUNK=chunk, U=num_unary,
            num_warps=warps,
        )
    return send


def pfold_topk_gathered(gathered: torch.Tensor, *, batch_size: int, tp: int, num_unary: int, local_k: int, k: int,
                        store_values: bool = False):
    """corrector_topk(dpool_unpack(gathered, ...)[0], k) without the unpack: (values or None, int64 ids), [bs, k] each."""
    n = tp * local_k
    w = num_unary + local_k
    chunk = _split_chunk(n, k)
    if not (chunk and gathered.is_cuda and gathered.dtype == torch.int32 and gathered.is_contiguous()
            and tuple(gathered.shape) == (tp * batch_size, w)):
        raise ValueError("pfold_topk_gathered: %s %s bs %d tp %d U %d K %d k %d (the caller checks decline_reason first)"
                         % (tuple(gathered.shape), gathered.dtype, batch_size, tp, num_unary, local_k, k))
    dev = gathered.device
    ids = torch.empty((batch_size, k), dtype=torch.int64, device=dev)
    values = torch.empty((batch_size, k), dtype=torch.bfloat16, device=dev) if store_values else None
    if batch_size:
        splits = n // chunk
        hist = torch.empty((2, batch_size, splits, 256), dtype=torch.int32, device=dev)
        grid = (batch_size, splits)
        warps = _warps(chunk)
        s_pad = triton.next_power_of_2(splits)
        _pf_high_g_kernel[grid](gathered, batch_size, w, hist[0], LK=local_k, U=num_unary, S=splits, CHUNK=chunk,
                                num_warps=warps)
        _pf_low_g_kernel[grid](gathered, batch_size, w, hist[0], hist[1], LK=local_k, U=num_unary, K=k, S=splits,
                               S_PAD=s_pad, CHUNK=chunk, num_warps=warps)
        _pf_scatter_g_kernel[grid](
            gathered, batch_size, w, hist[0], hist[1], values.view(torch.int16) if store_values else ids, ids,
            LK=local_k, U=num_unary, K=k, S=splits, S_PAD=s_pad, CHUNK=chunk, STORE_VALUES=bool(store_values),
            num_warps=warps,
        )
    return values, ids
