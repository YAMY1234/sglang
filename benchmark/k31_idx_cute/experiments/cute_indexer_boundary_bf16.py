# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Boundary and overflow recovery for the optional BF16-head indexer.

NUMERICS CHANGED: needs accuracy run. BF16 ReLU, weights, four FMA chains,
and (s0+s2)+(s1+s3) follow record IndexerScore.reduce_half/combine2 in
specialized_prefill/indexer.py, SHA256
99f1d10dacf740195b062e8fcfcba8bcc9530bb36fc75a94f37b3128e4a095a7.
FP8 Q/K retain four dependent K32 dot updates; final K scaling stays FP32.
Triton MMA lowering must be checked against the CuTe scorer on the target GPU.

Overflow recovery scans compact keys and performs two radix passes plus an
emit pass over the boundary bin using this same BF16 score. It never invokes
the served FP32 selector. This rare path is deliberately simple and can be
expensive for very large tied bins. Output remains window-relative.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _head_value(accum, head: tl.constexpr):
    index = tl.full((1, 32), head, tl.int32)
    return tl.reshape(tl.gather(accum, index, axis=0), (32,))


@triton.jit
def _bf16_fma(value, weight, acc):
    # Duplicating the scalar into both lanes reuses the exact packed PTX
    # instructions used by the scorer, without depending on scalar BF16 ops.
    return tl.inline_asm_elementwise(
        "{ .reg .b32 x,w,a,r,v; "
        "cvt.rn.relu.bf16x2.f32 x,$1,$1; cvt.rn.bf16x2.f32 w,$2,$2; "
        "cvt.rn.bf16x2.f32 a,$3,$3; fma.rn.bf16x2 r,x,w,a; "
        "shl.b32 v,r,16; mov.b32 $0,v; }",
        constraints="=f,f,f,f", args=[value, weight, acc],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _bf16_finish(a, b, c, d, scale):
    return tl.inline_asm_elementwise(
        "{ .reg .b32 a,b,c,d,x,y,r,v; .reg .f32 f; "
        "cvt.rn.bf16x2.f32 a,$1,$1; cvt.rn.bf16x2.f32 b,$2,$2; "
        "cvt.rn.bf16x2.f32 c,$3,$3; cvt.rn.bf16x2.f32 d,$4,$4; "
        "add.rn.bf16x2 x,a,c; add.rn.bf16x2 y,b,d; add.rn.bf16x2 r,x,y; "
        "shl.b32 v,r,16; mov.b32 f,v; mul.rn.f32 $0,f,$5; }",
        constraints="=f,f,f,f,f,f", args=[a, b, c, d, scale],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _score_block(q0, q1, q2, q3, Keys, Scales, Weights, row64, key, valid):
    dims = tl.arange(0, 32)
    base = Keys + key[None, :] * 128 + dims[:, None]
    k0 = tl.load(base, valid[None, :], other=0.0)
    k1 = tl.load(base + 32, valid[None, :], other=0.0)
    k2 = tl.load(base + 64, valid[None, :], other=0.0)
    k3 = tl.load(base + 96, valid[None, :], other=0.0)
    accum = tl.full((32, 32), 0, tl.float32)
    accum = tl.dot(q0, k0, accum, out_dtype=tl.float32, max_num_imprecise_acc=32)
    accum = tl.dot(q1, k1, accum, out_dtype=tl.float32, max_num_imprecise_acc=32)
    accum = tl.dot(q2, k2, accum, out_dtype=tl.float32, max_num_imprecise_acc=32)
    accum = tl.dot(q3, k3, accum, out_dtype=tl.float32, max_num_imprecise_acc=32)
    a = tl.full((32,), 0, tl.float32)
    b = tl.full((32,), 0, tl.float32)
    c = tl.full((32,), 0, tl.float32)
    d = tl.full((32,), 0, tl.float32)
    for h in tl.static_range(0, 32, 4):
        a = _bf16_fma(_head_value(accum, h), tl.load(Weights + row64 * 32 + h), a)
        b = _bf16_fma(_head_value(accum, h + 1), tl.load(Weights + row64 * 32 + h + 1), b)
        c = _bf16_fma(_head_value(accum, h + 2), tl.load(Weights + row64 * 32 + h + 2), c)
        d = _bf16_fma(_head_value(accum, h + 3), tl.load(Weights + row64 * 32 + h + 3), d)
    scale = tl.load(Scales + key, valid, other=0.0)
    score = _bf16_finish(a, b, c, d, scale)
    bits = score.to(tl.uint32, bitcast=True)
    return tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)


@triton.jit
def _boundary_kernel(Q, Keys, Scales, Weights, Starts, BoundaryIdx, BoundaryCount,
                     Overflow, Ordered32, CAP: tl.constexpr, HAS_OVERFLOW: tl.constexpr):
    row = tl.program_id(0)
    count = tl.load(BoundaryCount + row)
    flags = tl.full((), 0, tl.int32)
    if HAS_OVERFLOW:
        flags = tl.load(Overflow + row)
    if (count > 0) & (count <= CAP) & (flags == 0):
        row64 = row.to(tl.int64)
        start = tl.load(Starts + row).to(tl.int64)
        head = tl.arange(0, 32)
        dim = tl.arange(0, 32)
        qb = Q + row64 * 4096 + head[:, None] * 128 + dim[None, :]
        q0, q1 = tl.load(qb), tl.load(qb + 32)
        q2, q3 = tl.load(qb + 64), tl.load(qb + 96)
        lane = tl.arange(0, 32)
        for block in range(tl.cdiv(count, 32)):
            slot = block * 32 + lane
            valid = slot < count
            rel = tl.load(BoundaryIdx + row64 * CAP + slot, valid, other=0)
            value = _score_block(q0, q1, q2, q3, Keys, Scales, Weights,
                                 row64, start + rel.to(tl.int64), valid)
            tl.store(Ordered32 + row64 * CAP + slot, value, valid)


@triton.jit
def _repair_kernel(Q, Keys, Scales, Weights, Starts, Compact, Histogram, RowLen,
                   RowBase, Overflow, Out, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(Overflow + row) != 0:
        row64 = row.to(tl.int64)
        length = tl.load(RowLen + row)
        slots = tl.arange(0, K)
        tl.store(Out + row64 * K + slots, -1)
        if length <= K:
            tl.store(Out + row64 * K + slots, slots, slots < length)
        else:
            bins = tl.arange(0, 2048)
            hist = tl.load(Histogram + row64 * 2048 + bins)
            suffix = tl.sum(hist, 0) - tl.cumsum(hist, 0) + hist
            coarse = tl.max(tl.where(suffix >= K, bins, -1), 0)
            above_coarse = tl.sum(tl.where(bins > coarse, hist, 0), 0)
            base = tl.load(RowBase + row)
            offset = tl.arange(0, BLOCK)
            fine_hist = tl.full((32,), 0, tl.int32)
            for block in range(tl.cdiv(length, BLOCK)):
                rel = block * BLOCK + offset
                v = tl.load(Compact + base + rel, rel < length, other=0).to(tl.uint16).to(tl.int32)
                eligible = (rel < length) & ((v >> 5) == coarse)
                fine_hist += tl.histogram(tl.where(eligible, v & 31, -1), 32)
            fine_bins = tl.arange(0, 32)
            suffix_fine = tl.sum(fine_hist, 0) - tl.cumsum(fine_hist, 0) + fine_hist
            fine = tl.max(tl.where(suffix_fine >= K - above_coarse, fine_bins, -1), 0)
            threshold16 = coarse * 32 + fine
            above16 = above_coarse + tl.sum(tl.where(fine_bins > fine, fine_hist, 0), 0)
            needed = K - above16
            above32 = above16
            head = tl.arange(0, 32)
            dim = tl.arange(0, 32)
            qb = Q + row64 * 4096 + head[:, None] * 128 + dim[None, :]
            q0, q1 = tl.load(qb), tl.load(qb + 32)
            q2, q3 = tl.load(qb + 64), tl.load(qb + 96)
            start = tl.load(Starts + row).to(tl.int64)
            lane = tl.arange(0, 32)
            digits = tl.arange(0, 256)
            hi = tl.full((), 0, tl.int32)
            low = tl.full((), 0, tl.int32)
            for phase in tl.static_range(2):
                digit_hist = tl.full((256,), 0, tl.int32)
                for block in range(tl.cdiv(length, 32)):
                    rel = block * 32 + lane
                    compact = tl.load(Compact + base + rel, rel < length, other=0).to(tl.uint16).to(tl.int32)
                    boundary = (rel < length) & (compact == threshold16)
                    if tl.sum(boundary.to(tl.int32), 0) > 0:
                        score = _score_block(q0, q1, q2, q3, Keys, Scales, Weights,
                                             row64, start + rel.to(tl.int64), boundary)
                        if phase == 0:
                            digit = ((score >> 8) & 255).to(tl.int32)
                            eligible = boundary
                        else:
                            digit = (score & 255).to(tl.int32)
                            eligible = boundary & (((score >> 8) & 255) == hi)
                        digit_hist += tl.histogram(tl.where(eligible, digit, -1), 256)
                suffix_digit = tl.sum(digit_hist, 0) - tl.cumsum(digit_hist, 0) + digit_hist
                chosen = tl.max(tl.where(suffix_digit >= needed, digits, -1), 0)
                above = tl.sum(tl.where(digits > chosen, digit_hist, 0), 0)
                needed -= above
                above32 += above
                if phase == 0:
                    hi = chosen
                else:
                    low = chosen
            threshold32 = (threshold16.to(tl.uint32) << 16) | (hi.to(tl.uint32) << 8) | low.to(tl.uint32)
            emitted = tl.full((), 0, tl.int32)
            tied = tl.full((), 0, tl.int32)
            for block in range(tl.cdiv(length, 32)):
                rel = block * 32 + lane
                compact = tl.load(Compact + base + rel, rel < length, other=0).to(tl.uint16).to(tl.int32)
                boundary = (rel < length) & (compact == threshold16)
                score = tl.full((32,), 0, tl.uint32)
                if tl.sum(boundary.to(tl.int32), 0) > 0:
                    score = _score_block(q0, q1, q2, q3, Keys, Scales, Weights,
                                         row64, start + rel.to(tl.int64), boundary)
                greater = ((rel < length) & (compact > threshold16)) | (boundary & (score > threshold32))
                equal = boundary & (score == threshold32)
                destination = emitted + tl.cumsum(greater.to(tl.int32), 0) - 1
                tl.store(Out + row64 * K + destination, rel, greater & (destination < K))
                tie_slot = tied + tl.cumsum(equal.to(tl.int32), 0) - 1
                tl.store(Out + row64 * K + above32 + tie_slot, rel, equal & (tie_slot < K - above32))
                emitted += tl.sum(greater.to(tl.int32), 0)
                tied += tl.sum(equal.to(tl.int32), 0)


def rescore_boundary(q: torch.Tensor, keys: torch.Tensor, scales: torch.Tensor,
                     weights: torch.Tensor, starts: torch.Tensor,
                     boundary_idx: torch.Tensor, boundary_count: torch.Tensor,
                     *, out_ordered32: Optional[torch.Tensor] = None,
                     overflow: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Rescore boundary members using BF16 head math, never served FP32 math."""
    rows, cap = boundary_idx.shape
    if q.shape != (rows, 32, 128) or keys.ndim != 2 or keys.shape[1] != 128:
        raise ValueError("expected q[rows,32,128] and keys[num_keys,128]")
    if q.dtype != torch.float8_e4m3fn or keys.dtype != q.dtype:
        raise ValueError("q and keys must be float8_e4m3fn")
    if weights.shape != (rows, 32) or scales.shape != (keys.shape[0],):
        raise ValueError("weight or scale shape does not match inputs")
    if weights.dtype != torch.float32 or scales.dtype != torch.float32:
        raise ValueError("weights and scales must be float32")
    if cap < 1 or starts.shape != (rows,) or boundary_count.shape != (rows,):
        raise ValueError("invalid boundary metadata")
    if any(t.dtype != torch.int32 for t in (starts, boundary_idx, boundary_count)):
        raise ValueError("boundary metadata must be int32")
    if out_ordered32 is None:
        out_ordered32 = torch.empty_like(boundary_idx)
    if out_ordered32.shape != boundary_idx.shape or out_ordered32.dtype not in (torch.int32, torch.uint32):
        raise ValueError("out_ordered32 must match boundary storage")
    tensors = (q, keys, scales, weights, starts, boundary_idx, boundary_count, out_ordered32)
    if overflow is not None:
        if overflow.shape != (rows,) or overflow.dtype != torch.int32:
            raise ValueError("overflow must be int32[rows]")
        tensors += (overflow,)
    if any(not t.is_contiguous() or t.device != q.device for t in tensors):
        raise ValueError("all inputs must be contiguous on one CUDA device")
    if rows:
        _boundary_kernel[(rows,)](
            q, keys, scales, weights, starts, boundary_idx, boundary_count,
            overflow if overflow is not None else boundary_count, out_ordered32,
            CAP=cap, HAS_OVERFLOW=overflow is not None, num_warps=4,
            num_stages=1, enable_fp_fusion=False,
        )
    return out_ordered32


def repair_overflow(q, keys, scales, weights, starts, compact, histogram,
                    row_len, row_base, overflow, out):
    """Complete flagged relative-index rows with the same BF16 score and ties."""
    if out.shape[1] != 2048:
        raise ValueError("the optional BF16 repair currently supports topk=2048")
    if out.shape[0]:
        _repair_kernel[(out.shape[0],)](
            q, keys, scales, weights, starts, compact, histogram, row_len,
            row_base, overflow, out, K=2048, BLOCK=1024, num_warps=4,
            num_stages=1, enable_fp_fusion=False,
        )
    return out
