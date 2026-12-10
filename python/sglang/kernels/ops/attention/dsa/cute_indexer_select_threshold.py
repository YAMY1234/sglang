# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Exact packed selector with a row-uniform threshold-sign specialization.

Based on cute_indexer_select_packedcmp.py; its joined masks, sparse emission,
fine selection, overflow and workspace contract are unchanged. Threshold
halfwords are equal, aligned to 32, and share a known high bit. Masked lower
threshold and masked upper+1 are hoisted once per row. A uniform branch
chooses AND for high-bit thresholds or OR for low-bit thresholds outside
the unrolled classification loop. Guarded subtraction cannot borrow between
halfwords, including coarse bins 1023 and 2047. No numeric format changes.

Pipeline attribution: record vLLM PrefillMark, indexer.py SHA256
99f1d10dacf740195b062e8fcfcba8bcc9530bb36fc75a94f37b3128e4a095a7,
through the existing fast/masked/packedcmp selector modules. New threshold
comparison identity is documented and exhaustively checked in the task's
selector_threshold_probe.py. NVIDIA PTX bitwise/subtract semantics:
https://docs.nvidia.com/cuda/archive/12.8.2/parallel-thread-execution/index.html
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
import triton
from cutlass import Int32, Int64, Uint32, Uint64
from cutlass.cute.runtime import make_fake_stream

if __package__:
    from .cute_indexer_select_fast import (
        CompactSelection, FastSelectionWorkspace, _fake, _fine_candidates,
        _initialize_fast, _ldg_v4, _popc, _reserve_warp,
        _threshold_kernel, make_fast_selection_workspace,
    )
    from .cutedsl_prefill_indexer import asm
else:
    from cute_indexer_select_fast import (
        CompactSelection, FastSelectionWorkspace, _fake, _fine_candidates,
        _initialize_fast, _ldg_v4, _popc, _reserve_warp,
        _threshold_kernel, make_fast_selection_workspace,
    )
    from cutedsl_prefill_indexer import asm


@asm(Uint32, pure=True)
def _popc64(value):
    return "popc.b64 $0, $1;", "=r,l", (Uint64(value),)


@asm(Uint32, pure=True)
def _ctz32(value):
    return ("{ .reg .b32 rev; brev.b32 rev, $1; "
            "bfind.u32 $0, rev; sub.u32 $0, 31, $0; }"), "=r,r", (Uint32(value),)


@asm(Uint32, pure=True)
def _ctz64(value):
    return ("{ .reg .b64 rev; brev.b64 rev, $1; "
            "bfind.u64 $0, rev; sub.u32 $0, 63, $0; }"), "=r,l", (Uint64(value),)


@asm(pure=True)
def _classify_u16x2(word, low_mask, upper_plus, positive: bool):
    """Two-bit above/coarse masks; positive is compile-time specialization.

    For H=0x80008000, t=(word|H)-masked_threshold has no cross-half
    borrow. Threshold high bit one requires t & word; high bit zero
    requires t | word. upper_plus replicates (upper & 0x7fff)+1,
    whose halfwords may equal 0x8000; subtraction is still nonnegative.
    Observe only H bits. LUT 0x80 is a&b&c; 0xa8 is (a|b)&c.
    """
    lut = "0x80" if positive else "0xa8"
    return ("{ .reg .b32 guarded, ge, gt, tmp, s; "
            "or.b32 guarded, $2, 0x80008000; "
            "sub.u32 ge, guarded, $3; sub.u32 gt, guarded, $4; "
            "lop3.b32 ge, ge, $2, 0x80008000, " + lut + "; "
            "lop3.b32 gt, gt, $2, 0x80008000, " + lut + "; "
            "xor.b32 ge, ge, gt; "
            "shr.u32 tmp, gt, 15; shr.u32 s, gt, 30; "
            "or.b32 tmp, tmp, s; and.b32 $0, tmp, 3; "
            "shr.u32 tmp, ge, 15; shr.u32 s, ge, 30; "
            "or.b32 tmp, tmp, s; and.b32 $1, tmp, 3; }"), \
            "=r,=r,r,r,r", (Uint32(word), Uint32(low_mask), Uint32(upper_plus)), (Uint32, Uint32)


class CoarseStream:
    def __init__(self, topk: int, coarse_cap: int, chunks: int, threads: int, loads: int):
        if not 1 <= loads <= 8:
            raise ValueError("joined hit masks support one through eight vector loads")
        self.topk, self.coarse_cap, self.chunks = topk, coarse_cap, chunks
        self.threads, self.loads = threads, loads

    @cute.jit
    def classify_batch(self, batch, length, first_vector, tid, low_mask, upper_plus,
                       positive: cutlass.Constexpr):
        if cutlass.const_expr(self.loads <= 4):
            above_mask, coarse_mask = Uint32(0), Uint32(0)
        else:
            above_mask, coarse_mask = Uint64(0), Uint64(0)
        for load in cutlass.range_constexpr(self.loads):
            pos = (first_vector + load * self.threads + tid) * 8
            words = batch[load]
            am, cm = Uint32(0), Uint32(0)
            for word in cutlass.range_constexpr(4):
                a2, c2 = _classify_u16x2(words[word], low_mask, upper_plus, positive)
                am = am | (a2 << Uint32(2 * word))
                cm = cm | (c2 << Uint32(2 * word))
            valid_count = cutlass.min(cutlass.max(length - pos, Int32(0)), Int32(8))
            valid_mask = (Uint32(1) << Uint32(valid_count)) - Uint32(1)
            am, cm = am & valid_mask, cm & valid_mask
            if cutlass.const_expr(self.loads <= 4):
                above_mask = above_mask | (am << Uint32(8 * load))
                coarse_mask = coarse_mask | (cm << Uint32(8 * load))
            else:
                above_mask = above_mask | (Uint64(am) << Uint64(8 * load))
                coarse_mask = coarse_mask | (Uint64(cm) << Uint64(8 * load))

        return above_mask, coarse_mask

    @cute.jit
    def __call__(self, compact, row_base, row_len, coarse, out, above_count, candidates, counts, stream):
        self.kernel(compact, row_base, row_len, coarse, out, above_count, candidates, counts).launch(
            grid=(row_len.shape[0], self.chunks, 1), block=(self.threads, 1, 1), stream=stream,
        )

    @cute.kernel
    def kernel(self, compact, row_base, row_len, coarse, out, above_count, candidates, counts):
        tid, _, _ = cute.arch.thread_idx()
        row, chunk, _ = cute.arch.block_idx()
        lane = tid % 32
        length = row_len[row]
        first_vector = chunk * (self.threads * self.loads)
        if length > self.topk and first_vector * 8 < length:
            element_base = row_base[row]
            address = compact.iterator.toint() + element_base * Int64(2)
            low = Uint32(coarse[row]) << Uint32(5)
            low_mask = (low & Uint32(0x7FFF)) * Uint32(0x00010001)
            upper_plus = low_mask + Uint32(0x00200020)
            batch = []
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

            if cutlass.const_expr(self.loads <= 4):
                above_mask, coarse_mask = Uint32(0), Uint32(0)
            else:
                above_mask, coarse_mask = Uint64(0), Uint64(0)
            if low >= Uint32(0x8000):
                above_mask, coarse_mask = self.classify_batch(
                    batch, length, first_vector, tid, low_mask, upper_plus, True)
            else:
                above_mask, coarse_mask = self.classify_batch(
                    batch, length, first_vector, tid, low_mask, upper_plus, False)

            if cutlass.const_expr(self.loads <= 4):
                n_above, n_coarse = _popc(above_mask), _popc(coarse_mask)
            else:
                n_above, n_coarse = _popc64(above_mask), _popc64(coarse_mask)
            above_slot = _reserve_warp(n_above, above_count.iterator.toint() + Int64(row) * 4, lane)
            coarse_slot = _reserve_warp(n_coarse, counts.iterator.toint() + Int64(row) * 4, lane)
            thread_first = (first_vector + tid) * 8
            # Unlike the baseline, these loops do not restart for every
            # vector. Unselected vectors have no emission control flow.
            while above_mask != 0:
                if cutlass.const_expr(self.loads <= 4):
                    bit = _ctz32(above_mask)
                    above_mask = above_mask & (above_mask - Uint32(1))
                else:
                    bit = _ctz64(above_mask)
                    above_mask = above_mask & (above_mask - Uint64(1))
                index = thread_first + Int32(bit >> Uint32(3)) * (8 * self.threads) + Int32(bit & Uint32(7))
                if above_slot < Uint32(self.topk):
                    out[row, Int32(above_slot)] = index
                above_slot += Uint32(1)
            while coarse_mask != 0:
                if cutlass.const_expr(self.loads <= 4):
                    bit = _ctz32(coarse_mask)
                    coarse_mask = coarse_mask & (coarse_mask - Uint32(1))
                else:
                    bit = _ctz64(coarse_mask)
                    coarse_mask = coarse_mask & (coarse_mask - Uint64(1))
                index = thread_first + Int32(bit >> Uint32(3)) * (8 * self.threads) + Int32(bit & Uint32(7))
                if coarse_slot < Uint32(self.coarse_cap):
                    digit = Uint32(compact[element_base + Int64(index)]) & Uint32(31)
                    candidates[row, Int32(coarse_slot)] = Int32((Uint32(index) << Uint32(5)) | digit)
                coarse_slot += Uint32(1)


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


def select_compact_fast(compact: torch.Tensor, histogram: torch.Tensor,
                        row_len: torch.Tensor, row_base: torch.Tensor, *,
                        workspace: FastSelectionWorkspace) -> CompactSelection:
    """Same exact compact-selection contract and workspace as the baseline."""
    ws, state = workspace, workspace.selection
    rows, topk = state.out.shape
    cap = ws.coarse_candidates.shape[1]
    if not 1 <= ws.loads <= 8:
        raise ValueError("joined hit masks support one through eight vector loads")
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
