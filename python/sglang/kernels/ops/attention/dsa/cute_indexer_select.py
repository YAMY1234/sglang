# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Exact selection for the experimental CuTe prefill indexer.

This file is the Triton selection part of the CuTe scorer / Triton selector
route. It implements the histogram -> compact-key threshold -> boundary
recovery organization of weizha's specialized-prefill vLLM indexer, without
borrowing that implementation or changing the scorer's FP32 numerics.

``compact`` stores the *unsigned* high 16 bits of order-preserving FP32 keys
in an int16 tensor. As in the served kernel, the scorer preserves signed zero,
complements negative FP32 bit patterns and flips the sign bit of nonnegative
ones. ``histogram``
counts ``ordered16 >> 5`` in 2,048 bins per row. Only the valid row window is
stored: ``row_base`` is its int64 offset in compact and ``row_len`` its length.
All returned indices are relative to that window.

The bounded boundary buffer is never silently accepted on overflow. Inspect
``overflow`` or run a device-side fallback on flagged rows before consuming
the output. ``finish_boundary`` leaves flagged rows incomplete for the caller's
fallback. There is deliberately no device-to-host synchronization here.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl


class CompactSelection(NamedTuple):
    out: torch.Tensor
    boundary_idx: torch.Tensor
    boundary_count: torch.Tensor
    above_count: torch.Tensor
    threshold16: torch.Tensor
    overflow: torch.Tensor
    coarse_threshold: torch.Tensor
    coarse_above: torch.Tensor


@triton.jit
def _threshold_kernel(Hist, RowLen, CoarseThreshold, CoarseAbove, K: tl.constexpr):
    row = tl.program_id(0)
    bins = tl.arange(0, 2048)
    hist = tl.load(Hist + row.to(tl.int64) * 2048 + bins)
    inclusive_suffix = tl.sum(hist, 0) - tl.cumsum(hist, 0) + hist
    threshold = tl.max(tl.where(inclusive_suffix >= K, bins, -1), 0)
    above = tl.sum(tl.where(bins > threshold, hist, 0), 0)
    short = tl.load(RowLen + row) <= K
    tl.store(CoarseThreshold + row, tl.where(short, -1, threshold))
    tl.store(CoarseAbove + row, tl.where(short, 0, above))


@triton.jit
def _candidate_kernel(
    Compact,
    RowLen,
    RowBase,
    CoarseThreshold,
    CoarseAbove,
    Out,
    BoundaryIdx,
    BoundaryCount,
    AboveCount,
    Threshold16,
    Overflow,
    K: tl.constexpr,
    BOUNDARY_CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    OUTPUT_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(RowLen + row)
    base = tl.load(RowBase + row)
    out_base = row.to(tl.int64) * K
    boundary_base = row.to(tl.int64) * BOUNDARY_CAP
    slots = tl.arange(0, OUTPUT_BLOCK)
    tl.store(Out + out_base + slots, -1, slots < K)

    if length <= K:
        tl.store(Out + out_base + slots, slots, slots < length)
        tl.store(BoundaryCount + row, 0)
        tl.store(AboveCount + row, length)
        tl.store(Threshold16 + row, -1)
        tl.store(Overflow + row, 0)
    else:
        coarse = tl.load(CoarseThreshold + row)
        coarse_above = tl.load(CoarseAbove + row)
        offs = tl.arange(0, BLOCK)
        fine_bins = tl.arange(0, 32)
        fine_hist = tl.full((32,), 0, tl.int32)

        # Out-of-range histogram inputs are ignored. -1 excludes keys outside
        # the boundary coarse bin, including the masked row tail.
        for start in range(0, tl.cdiv(length, BLOCK)):
            pos = start * BLOCK + offs
            key = tl.load(Compact + base + pos, pos < length, other=0).to(tl.uint16).to(tl.int32)
            selected = (pos < length) & ((key >> 5) == coarse)
            fine_hist += tl.histogram(tl.where(selected, key & 31, -1), 32)

        fine_suffix = tl.sum(fine_hist, 0) - tl.cumsum(fine_hist, 0) + fine_hist
        needed = K - coarse_above
        fine_threshold = tl.max(tl.where(fine_suffix >= needed, fine_bins, -1), 0)
        threshold = coarse * 32 + fine_threshold
        tl.store(Threshold16 + row, threshold)

        above_cursor = tl.full((), 0, tl.int32)
        boundary_cursor = tl.full((), 0, tl.int32)
        for start in range(0, tl.cdiv(length, BLOCK)):
            pos = start * BLOCK + offs
            key = tl.load(Compact + base + pos, pos < length, other=0).to(tl.uint16).to(tl.int32)
            interior = (pos < length) & (key > threshold)
            boundary = (pos < length) & (key == threshold)
            above_slot = above_cursor + tl.cumsum(interior.to(tl.int32), 0) - 1
            boundary_slot = boundary_cursor + tl.cumsum(boundary.to(tl.int32), 0) - 1
            tl.store(Out + out_base + above_slot, pos, interior & (above_slot < K))
            tl.store(
                BoundaryIdx + boundary_base + boundary_slot,
                pos,
                boundary & (boundary_slot < BOUNDARY_CAP),
            )
            above_cursor += tl.sum(interior.to(tl.int32), 0)
            boundary_cursor += tl.sum(boundary.to(tl.int32), 0)

        tl.store(AboveCount + row, above_cursor)
        tl.store(BoundaryCount + row, boundary_cursor)
        # Bit 0: boundary capacity exceeded. Bit 1: an inconsistent histogram
        # or compact input did not bracket the k-th key; output is incomplete.
        bad_threshold = (above_cursor >= K) | (above_cursor + boundary_cursor < K)
        flags = (boundary_cursor > BOUNDARY_CAP).to(tl.int32) | (bad_threshold.to(tl.int32) << 1)
        tl.store(Overflow + row, flags)


@triton.jit
def _finish_block(
    Ordered32,
    BoundaryIdx,
    Out,
    row,
    count,
    above,
    K: tl.constexpr,
    BOUNDARY_CAP: tl.constexpr,
    SORT_BLOCK: tl.constexpr,
):
    slot = tl.arange(0, SORT_BLOCK)
    offset = row.to(tl.int64) * BOUNDARY_CAP + slot
    valid = slot < count
    idx = tl.load(BoundaryIdx + offset, valid, other=0).to(tl.uint32)
    score = tl.load(Ordered32 + offset, valid, other=0).to(tl.uint32)
    # Unsigned descending order: FP32 score first, smaller window index second.
    pair = (score.to(tl.uint64) << 32) | (0xFFFFFFFF - idx).to(tl.uint64)
    pair = tl.where(valid, pair, tl.full((SORT_BLOCK,), 0, tl.uint64))
    pair = tl.sort(pair, descending=True)
    selected_idx = (0xFFFFFFFF - (pair & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    tl.store(Out + row.to(tl.int64) * K + above + slot, selected_idx, (slot < count) & (slot < K - above))


@triton.jit
def _finish_kernel(
    Ordered32,
    BoundaryIdx,
    BoundaryCount,
    AboveCount,
    Overflow,
    Out,
    K: tl.constexpr,
    BOUNDARY_CAP: tl.constexpr,
    MAX_SORT: tl.constexpr,
):
    row = tl.program_id(0)
    count = tl.load(BoundaryCount + row)
    above = tl.load(AboveCount + row)
    flags = tl.load(Overflow + row)
    if (count > 0) & (flags == 0):
        # Most high16 bins are narrow. Keep their sort small without a host
        # readback; the larger branches also cover exact-score plateaus.
        if count <= 32:
            _finish_block(Ordered32, BoundaryIdx, Out, row, count, above, K, BOUNDARY_CAP, 32)
        elif count <= 128:
            _finish_block(Ordered32, BoundaryIdx, Out, row, count, above, K, BOUNDARY_CAP, 128)
        elif count <= 512:
            _finish_block(Ordered32, BoundaryIdx, Out, row, count, above, K, BOUNDARY_CAP, 512)
        else:
            _finish_block(Ordered32, BoundaryIdx, Out, row, count, above, K, BOUNDARY_CAP, MAX_SORT)


def make_selection_workspace(
    rows: int,
    device: torch.device,
    *,
    topk: int = 2048,
    boundary_cap: int = 4096,
) -> CompactSelection:
    """Allocate reusable device scratch; no tensor is initialized on the host."""
    if topk < 1 or boundary_cap < 1:
        raise ValueError("topk and boundary_cap must be positive")
    alloc = lambda shape: torch.empty(shape, dtype=torch.int32, device=device)
    return CompactSelection(
        out=alloc((rows, topk)),
        boundary_idx=alloc((rows, boundary_cap)),
        boundary_count=alloc((rows,)),
        above_count=alloc((rows,)),
        threshold16=alloc((rows,)),
        overflow=alloc((rows,)),
        coarse_threshold=alloc((rows,)),
        coarse_above=alloc((rows,)),
    )


def select_compact(
    compact: torch.Tensor,
    histogram: torch.Tensor,
    row_len: torch.Tensor,
    row_base: torch.Tensor,
    *,
    topk: int = 2048,
    boundary_cap: int = 4096,
    workspace: Optional[CompactSelection] = None,
    scan_block: int = 1024,
) -> CompactSelection:
    """Select definite winners and candidates requiring full-FP32 rescoring.

    ``boundary_count`` is the true count, including on overflow. Only the first
    ``min(boundary_count, boundary_cap)`` entries of ``boundary_idx`` are valid;
    its unused tail is unspecified. ``out`` initially contains definite winners
    followed by -1 padding. Short rows contain 0..length-1 and -1 padding.

    Caller preconditions: compact is contiguous int16; histogram is contiguous
    int32 [rows, 2048]; row_len is contiguous int32 [rows]; row_base is contiguous
    int64 [rows]. Metadata and compact must describe precisely the same valid
    keys, with no NaN scores, and all tensors must be on the same CUDA device.
    ``workspace`` can be reused across eager or CUDA-graph calls of this shape.
    """
    rows = row_len.numel()
    if compact.dtype != torch.int16 or not compact.is_contiguous():
        raise ValueError("compact must be contiguous int16 storage")
    if histogram.dtype != torch.int32 or histogram.shape != (rows, 2048) or not histogram.is_contiguous():
        raise ValueError("histogram must be contiguous int32 [rows, 2048]")
    if row_len.dtype != torch.int32 or row_base.dtype != torch.int64:
        raise ValueError("row_len and row_base must have dtype int32 and int64")
    if not row_len.is_contiguous() or not row_base.is_contiguous() or row_base.numel() != rows:
        raise ValueError("row_len and row_base must be contiguous with equal lengths")
    if scan_block < 32 or scan_block & (scan_block - 1):
        raise ValueError("scan_block must be a power of two >= 32")
    if workspace is None:
        workspace = make_selection_workspace(rows, compact.device, topk=topk, boundary_cap=boundary_cap)
    elif workspace.out.shape != (rows, topk) or workspace.boundary_idx.shape != (rows, boundary_cap):
        raise ValueError("workspace shape does not match rows, topk and boundary_cap")
    if rows == 0:
        return workspace
    _threshold_kernel[(rows,)](
        histogram, row_len, workspace.coarse_threshold, workspace.coarse_above, K=topk, num_warps=4
    )
    _candidate_kernel[(rows,)](
        compact,
        row_len,
        row_base,
        workspace.coarse_threshold,
        workspace.coarse_above,
        workspace.out,
        workspace.boundary_idx,
        workspace.boundary_count,
        workspace.above_count,
        workspace.threshold16,
        workspace.overflow,
        K=topk,
        BOUNDARY_CAP=boundary_cap,
        BLOCK=scan_block,
        OUTPUT_BLOCK=triton.next_power_of_2(topk),
        num_warps=4,
    )
    return workspace


def finish_boundary(selection: CompactSelection, ordered32: torch.Tensor) -> torch.Tensor:
    """Fill the remaining winners from exactly rescored boundary candidates.

    ``ordered32`` is contiguous int32 or uint32 [rows, boundary_cap], with the
    scorer's full order-preserving FP32 bits for each valid boundary_idx entry.
    It must preserve signed zero exactly as the served kernel and compact keys
    do. Keys are compared as unsigned bits, with smaller indices winning exact
    key ties. Overflow
    rows are untouched and MUST be completed by the caller's fallback.
    """
    if ordered32.dtype not in (torch.int32, torch.uint32) or not ordered32.is_contiguous():
        raise ValueError("ordered32 must be contiguous int32 or uint32")
    if ordered32.shape != selection.boundary_idx.shape:
        raise ValueError("ordered32 must have the boundary_idx shape")
    rows, boundary_cap = selection.boundary_idx.shape
    if rows:
        _finish_kernel[(rows,)](
            ordered32,
            selection.boundary_idx,
            selection.boundary_count,
            selection.above_count,
            selection.overflow,
            selection.out,
            K=selection.out.shape[1],
            BOUNDARY_CAP=boundary_cap,
            MAX_SORT=triton.next_power_of_2(boundary_cap),
            num_warps=4,
        )
    return selection.out
