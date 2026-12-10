# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Experimental row-persistent dense streaming with original scalar classification.

Vector prefetch, per-thread hit masks, warp prefix reservations, and packed
``position << 5 | low5`` candidates adapt PrefillMark in weizha's record
specialized_prefill/indexer.py (SHA256 99f1d10dacf740195b062e8fcfcba8bcc9530bb36fc75a94f37b3128e4a095a7).
Unlike that BF16 route, input uint16 keys here are already order-preserving
served FP32 high bits, including distinct signed zeros. No numeric conversion
or score approximation occurs in this module. Each CTA scans all chunks of
one row, amortizing CTA setup and row metadata without changing hit tests.

Output sets match the compact-key contract. Atomic reservations leave output
order unspecified. Coarse-buffer overflow is explicit flag bit 2 (value 4);
existing boundary-capacity/bracketing flags retain bits 0/1. The caller must
run the served overflow fallback before using any flagged row.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass import Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

if __package__:
    from sglang.kernels.ops.attention.dsa.cute_indexer_select import CompactSelection, _threshold_kernel, make_selection_workspace
    from sglang.kernels.ops.attention.dsa.cutedsl_prefill_indexer import asm
else:
    from cute_indexer_select import CompactSelection, _threshold_kernel, make_selection_workspace
    from cutedsl_prefill_indexer import asm


@asm()
def _ldg_v4(address):
    return (
        "ld.global.nc.L1::no_allocate.v4.u32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}", (Int64(address),), (Uint32,) * 4,
    )


@asm(Uint32, pure=True)
def _popc(value):
    return "popc.b32 $0, $1;", "=r,r", (Uint32(value),)


@asm(Uint32, pure=True)
def _max_u16x2(a, b):
    return "max.u16x2 $0, $1, $2;", "=r,r,r", (Uint32(a), Uint32(b))


@asm(Uint32)
def _atomic_add(address, value):
    return "atom.global.add.u32 $0, [$1], $2;", "=r,l,r,~{memory}", (Int64(address), Uint32(value))


@cute.jit
def _reserve_warp(count, address, lane):
    """One global reservation per nonempty warp; no CTA synchronization."""
    inclusive = count
    for i in cutlass.range_constexpr(5):
        prior = cute.arch.shuffle_sync_up(inclusive, offset=1 << i, mask_and_clamp=0)
        if lane >= Int32(1 << i):
            inclusive += prior
    base = Uint32(0)
    if lane == 31 and inclusive != Uint32(0):
        base = _atomic_add(address, inclusive)
    return cute.arch.shuffle_sync(base, 31) + inclusive - count


class CoarseStream:
    def __init__(self, topk: int, coarse_cap: int, chunks: int, threads: int, loads: int):
        self.topk = topk
        self.coarse_cap = coarse_cap
        self.chunks = chunks
        self.threads = threads
        self.loads = loads

    @cute.jit
    def __call__(self, compact, row_base, row_len, coarse, out, above_count, candidates, counts, stream):
        self.kernel(compact, row_base, row_len, coarse, out, above_count, candidates, counts).launch(
            grid=(row_len.shape[0], 1, 1), block=(self.threads, 1, 1), stream=stream,
        )

    @cute.kernel
    def kernel(self, compact, row_base, row_len, coarse, out, above_count, candidates, counts):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = tid % 32
        length = row_len[row]
        if length > self.topk:
            element_base = row_base[row]
            address = compact.iterator.toint() + element_base * Int64(2)
            low = Uint32(coarse[row]) << Uint32(5)
            high = low + Uint32(32)
            chunks = (length + self.threads * self.loads * 8 - 1) // (self.threads * self.loads * 8)
            for chunk in cutlass.range(chunks, unroll=1):
                first_vector = chunk * (self.threads * self.loads)
                batch = []
                # All vector loads are issued before score classification, as in
                # PrefillMark. Unaligned row starts and exact tails use scalar
                # loads, so no padding or row-base alignment is required.
                for load in cutlass.range_constexpr(self.loads):
                    pos = (first_vector + load * self.threads + tid) * 8
                    words = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                    if pos + 7 < length and (element_base & Int64(7)) == Int64(0):
                        words = _ldg_v4(address + Int64(pos) * 2)
                    else:
                        tail = []
                        for word in cutlass.range_constexpr(4):
                            lo, hi = Uint32(0), Uint32(0)
                            if pos + 2 * word < length:
                                lo = Uint32(compact[element_base + Int64(pos + 2 * word)]) & Uint32(0xFFFF)
                            if pos + 2 * word + 1 < length:
                                hi = Uint32(compact[element_base + Int64(pos + 2 * word + 1)]) & Uint32(0xFFFF)
                            tail.append(lo | (hi << Uint32(16)))
                        words = (tail[0], tail[1], tail[2], tail[3])
                    batch.append(words)

                above_masks, coarse_masks = [], []
                n_above, n_coarse = Uint32(0), Uint32(0)
                for load in cutlass.range_constexpr(self.loads):
                    pos = (first_vector + load * self.threads + tid) * 8
                    words = batch[load]
                    maximum = _max_u16x2(_max_u16x2(words[0], words[1]), _max_u16x2(words[2], words[3]))
                    maximum = cutlass.max(maximum & Uint32(0xFFFF), maximum >> Uint32(16))
                    am, cm = Uint32(0), Uint32(0)
                    if maximum >= low and pos < length:
                        for element in cutlass.range_constexpr(8):
                            key = (words[element // 2] >> Uint32(16 * (element % 2))) & Uint32(0xFFFF)
                            if pos + element < length:
                                if key >= high:
                                    am = am | Uint32(1 << element)
                                elif key >= low:
                                    cm = cm | Uint32(1 << element)
                    above_masks.append(am)
                    coarse_masks.append(cm)
                    n_above += _popc(am)
                    n_coarse += _popc(cm)

                # One reservation per category for all prefetched vectors of a
                # warp. Bit iteration emits only selected positions.
                above_slot = _reserve_warp(n_above, above_count.iterator.toint() + Int64(row) * 4, lane)
                coarse_slot = _reserve_warp(n_coarse, counts.iterator.toint() + Int64(row) * 4, lane)
                for load in cutlass.range_constexpr(self.loads):
                    pos = (first_vector + load * self.threads + tid) * 8
                    am, cm = above_masks[load], coarse_masks[load]
                    while am != Uint32(0):
                        bit = _popc((am & (Uint32(0) - am)) - Uint32(1))
                        if above_slot < Uint32(self.topk):
                            out[row, Int32(above_slot)] = pos + Int32(bit)
                        above_slot += Uint32(1)
                        am = am & (am - Uint32(1))
                    while cm != Uint32(0):
                        bit = _popc((cm & (Uint32(0) - cm)) - Uint32(1))
                        if coarse_slot < Uint32(self.coarse_cap):
                            # The key's low digit can be loaded from the compact
                            # vector already in registers. Avoid dynamic tuple
                            # indexing in DSL lowering by selecting its word.
                            word = batch[load][0]
                            if bit >= Uint32(2):
                                word = batch[load][1]
                            if bit >= Uint32(4):
                                word = batch[load][2]
                            if bit >= Uint32(6):
                                word = batch[load][3]
                            digit = (word >> ((bit & Uint32(1)) * Uint32(16))) & Uint32(31)
                            packed = (Uint32(pos + Int32(bit)) << Uint32(5)) | digit
                            candidates[row, Int32(coarse_slot)] = Int32(packed)
                        coarse_slot += Uint32(1)
                        cm = cm & (cm - Uint32(1))


@triton.jit
def _initialize_fast(Lengths, Out, AboveCount, BoundaryCount, Threshold, Overflow, CoarseCount,
                     K: tl.constexpr, OUTPUT_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    length = tl.load(Lengths + row)
    slots = tl.arange(0, OUTPUT_BLOCK)
    short = length <= K
    values = tl.where(short & (slots < length), slots, -1)
    tl.store(Out + row.to(tl.int64) * K + slots, values, slots < K)
    tl.store(AboveCount + row, tl.where(short, length, 0))
    tl.store(BoundaryCount + row, 0)
    tl.store(Threshold + row, -1)
    tl.store(Overflow + row, 0)
    tl.store(CoarseCount + row, 0)


@triton.jit
def _fine_candidates(Candidates, CoarseCount, Lengths, CoarseThreshold, ExpectedAbove,
                     Out, AboveCount, BoundaryIdx, BoundaryCount, Threshold, Overflow,
                     K: tl.constexpr, COARSE_CAP: tl.constexpr, BOUNDARY_CAP: tl.constexpr,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(Lengths + row) > K:
        count = tl.load(CoarseCount + row)
        coarse_above = tl.load(AboveCount + row)
        expected = tl.load(ExpectedAbove + row)
        flags = ((coarse_above != expected) | (coarse_above >= K)).to(tl.int32) << 1
        flags |= (count > COARSE_CAP).to(tl.int32) << 2
        if flags == 0:
            offs = tl.arange(0, BLOCK)
            bins = tl.arange(0, 32)
            hist = tl.full((32,), 0, tl.int32)
            base = row.to(tl.int64) * COARSE_CAP
            for tile in range(tl.cdiv(count, BLOCK)):
                slot = tile * BLOCK + offs
                packed = tl.load(Candidates + base + slot, slot < count, other=0).to(tl.uint32)
                hist += tl.histogram(tl.where(slot < count, (packed & 31).to(tl.int32), -1), 32)
            suffix = tl.sum(hist, 0) - tl.cumsum(hist, 0) + hist
            needed = K - coarse_above
            digit = tl.max(tl.where(suffix >= needed, bins, -1), 0)
            fine_above = tl.sum(tl.where(bins > digit, hist, 0), 0)
            boundary_count = tl.sum(tl.where(bins == digit, hist, 0), 0)
            above_count = coarse_above + fine_above
            flags |= (boundary_count > BOUNDARY_CAP).to(tl.int32)
            flags |= ((digit < 0) | (above_count >= K) | (above_count + boundary_count < K)).to(tl.int32) << 1
            tl.store(Threshold + row, tl.load(CoarseThreshold + row) * 32 + digit)
            tl.store(AboveCount + row, above_count)
            tl.store(BoundaryCount + row, boundary_count)
            above_cursor = coarse_above
            boundary_cursor = tl.full((), 0, tl.int32)
            for tile in range(tl.cdiv(count, BLOCK)):
                slot = tile * BLOCK + offs
                packed = tl.load(Candidates + base + slot, slot < count, other=0).to(tl.uint32)
                key_digit = (packed & 31).to(tl.int32)
                index = (packed >> 5).to(tl.int32)
                inside = (slot < count) & (key_digit > digit)
                boundary = (slot < count) & (key_digit == digit)
                above_slot = above_cursor + tl.cumsum(inside.to(tl.int32), 0) - 1
                boundary_slot = boundary_cursor + tl.cumsum(boundary.to(tl.int32), 0) - 1
                tl.store(Out + row.to(tl.int64) * K + above_slot, index, inside & (above_slot < K))
                tl.store(BoundaryIdx + row.to(tl.int64) * BOUNDARY_CAP + boundary_slot,
                         index, boundary & (boundary_slot < BOUNDARY_CAP))
                above_cursor += tl.sum(inside.to(tl.int32), 0)
                boundary_cursor += tl.sum(boundary.to(tl.int32), 0)
        tl.store(Overflow + row, flags)


def _fake(shape, dtype):
    stride = (shape[1], 1) if len(shape) == 2 else (1,)
    return make_fake_tensor(dtype, shape, stride, assumed_align=16)


@functools.cache
def _compiled_stream(topk, coarse_cap, chunks, threads, loads):
    rows = cute.sym_int()
    args = (
        _fake((cute.sym_int(),), cutlass.Int16), _fake((rows,), Int64),
        _fake((rows,), Int32), _fake((rows,), Int32), _fake((rows, topk), Int32),
        _fake((rows,), Int32), _fake((rows, coarse_cap), Int32), _fake((rows,), Int32),
        make_fake_stream(),
    )
    return cute.compile(CoarseStream(topk, coarse_cap, chunks, threads, loads), *args, options="--enable-tvm-ffi")


@dataclass
class FastSelectionWorkspace:
    selection: CompactSelection
    coarse_candidates: torch.Tensor
    coarse_count: torch.Tensor
    max_row_len: int
    threads: int
    loads: int


def make_fast_selection_workspace(rows: int, max_row_len: int, device: torch.device, *,
                                  topk: int = 2048, coarse_cap: int = 8192,
                                  boundary_cap: int = 4096, threads: int = 256,
                                  loads: int = 8) -> FastSelectionWorkspace:
    if max_row_len < 0 or max_row_len >= 1 << 27:
        raise ValueError("max_row_len must fit the packed 27-bit relative index")
    if threads not in (128, 256, 512) or loads < 1 or coarse_cap < 1:
        raise ValueError("threads must be 128/256/512; loads and coarse_cap must be positive")
    return FastSelectionWorkspace(
        make_selection_workspace(rows, device, topk=topk, boundary_cap=boundary_cap),
        torch.empty((rows, coarse_cap), device=device, dtype=torch.int32),
        torch.empty((rows,), device=device, dtype=torch.int32),
        max_row_len, threads, loads,
    )


def select_compact_fast(compact: torch.Tensor, histogram: torch.Tensor,
                        row_len: torch.Tensor, row_base: torch.Tensor, *,
                        workspace: FastSelectionWorkspace) -> CompactSelection:
    """Return existing CompactSelection fields after one dense compact scan.

    Caller supplies the same input layout as select_compact. max_row_len at
    workspace creation must bound every row_len; it controls launch geometry
    without reading lengths back to the host. row_base need not be aligned or
    padded. The coarse candidate prefix min(coarse_count, coarse_cap) is valid;
    unused entries are unspecified. True coarse_count is kept on overflow.
    An overflowing coarse row has threshold16=-1 and boundary_count=0, and is
    explicitly flagged with bit 2 for the served fallback.
    """
    ws, state = workspace, workspace.selection
    rows, topk = state.out.shape
    cap = ws.coarse_candidates.shape[1]
    if compact.dtype != torch.int16 or not compact.is_contiguous():
        raise ValueError("compact must be contiguous int16")
    if histogram.shape != (rows, 2048) or histogram.dtype != torch.int32 or not histogram.is_contiguous():
        raise ValueError("histogram must be contiguous int32 [rows,2048]")
    if row_len.shape != (rows,) or row_base.shape != (rows,) or row_len.dtype != torch.int32 or row_base.dtype != torch.int64:
        raise ValueError("row_len/row_base must be int32/int64 [rows]")
    if not rows:
        return state
    _threshold_kernel[(rows,)](histogram, row_len, state.coarse_threshold, state.coarse_above, K=topk, num_warps=4)
    _initialize_fast[(rows,)](row_len, state.out, state.above_count, state.boundary_count,
                            state.threshold16, state.overflow, ws.coarse_count,
                            K=topk, OUTPUT_BLOCK=triton.next_power_of_2(topk), num_warps=4)
    chunks = max(1, triton.cdiv(ws.max_row_len, ws.threads * ws.loads * 8))
    _compiled_stream(topk, cap, chunks, ws.threads, ws.loads)(
        compact, row_base, row_len, state.coarse_threshold, state.out, state.above_count,
        ws.coarse_candidates, ws.coarse_count, torch.cuda.current_stream(compact.device).cuda_stream,
    )
    _fine_candidates[(rows,)](
        ws.coarse_candidates, ws.coarse_count, row_len, state.coarse_threshold, state.coarse_above,
        state.out, state.above_count, state.boundary_idx, state.boundary_count, state.threshold16,
        state.overflow, K=topk, COARSE_CAP=cap, BOUNDARY_CAP=state.boundary_idx.shape[1],
        BLOCK=1024, num_warps=4,
    )
    return state
