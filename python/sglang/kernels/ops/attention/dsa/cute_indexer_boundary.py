# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Boundary rescoring for the experimental CuTe prefill indexer.

The target arithmetic is ``dg_reduce`` in
``kernels/jit/csrc/dsa/fused_indexer_topk.cuh``: four sequential K32 FP8
updates, four interleaved FP32 head FMA chains, then the per-key scale.
Triton's dot lowering is not guaranteed to have the served tcgen05
accumulation order. This helper requires a GPU exactness check before it can
be called an exact replacement. The FP32 epilogue uses explicit rounded PTX.

One CTA owns a row and loops over only its valid 32-candidate blocks. This
avoids launching boundary_cap / 32 mostly empty CTAs for every query row.
Overflow rows are left untouched for the caller's fallback.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _head_value(accum, head: tl.constexpr):
    # Gather one head without reducing with zero-filled lanes: preserve its
    # FP32 bits, including signed zero, before the served epilogue.
    index = tl.full((1, 32), head, tl.int32)
    return tl.reshape(tl.gather(accum, index, axis=0), (32,))


@triton.jit
def _twice_relu_fma(value, weight, acc):
    return tl.inline_asm_elementwise(
        "{ .reg .f32 t; abs.f32 t, $1; add.rn.f32 t, $1, t; "
        "fma.rn.f32 $0, t, $2, $3; }",
        constraints="=f,f,f,f",
        args=[value, weight, acc],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _finish_score(s00, s01, s10, s11, scale):
    return tl.inline_asm_elementwise(
        "{ .reg .f32 x, y; add.rn.f32 x, $1, $3; "
        "add.rn.f32 y, $2, $4; add.rn.f32 x, x, y; "
        "mul.rn.f32 x, x, 0f3f000000; mul.rn.f32 $0, x, $5; }",
        constraints="=f,f,f,f,f,f",
        args=[s00, s01, s10, s11, scale],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _boundary_rescore_kernel(
    Q,
    Keys,
    Scales,
    Weights,
    Starts,
    BoundaryIdx,
    BoundaryCount,
    Overflow,
    Ordered32,
    BOUNDARY_CAP: tl.constexpr,
    HAS_OVERFLOW: tl.constexpr,
):
    row = tl.program_id(0)
    count = tl.load(BoundaryCount + row)
    flags = tl.full((), 0, tl.int32)
    if HAS_OVERFLOW:
        flags = tl.load(Overflow + row)

    # The true boundary count may exceed the storage capacity. Never rescore
    # only a truncated boundary and allow it to masquerade as an exact set.
    if (count > 0) & (count <= BOUNDARY_CAP) & (flags == 0):
        row64 = row.to(tl.int64)
        start = tl.load(Starts + row).to(tl.int64)
        heads = tl.arange(0, 32)
        dims = tl.arange(0, 32)
        qbase = Q + row64 * (32 * 128) + heads[:, None] * 128
        q0 = tl.load(qbase + dims[None, :])
        q1 = tl.load(qbase + 32 + dims[None, :])
        q2 = tl.load(qbase + 64 + dims[None, :])
        q3 = tl.load(qbase + 96 + dims[None, :])
        lanes = tl.arange(0, 32)
        boundary_base = row64 * BOUNDARY_CAP

        # The dynamic upper bound skips every block whose first slot >= count.
        for block in range(tl.cdiv(count, 32)):
            slot = block * 32 + lanes
            valid = slot < count
            rel = tl.load(BoundaryIdx + boundary_base + slot, valid, other=0)
            key = start + rel.to(tl.int64)
            kbase = Keys + key[None, :] * 128 + dims[:, None]
            k0 = tl.load(kbase, valid[None, :], other=0.0)
            k1 = tl.load(kbase + 32, valid[None, :], other=0.0)
            k2 = tl.load(kbase + 64, valid[None, :], other=0.0)
            k3 = tl.load(kbase + 96, valid[None, :], other=0.0)

            # NVIDIA's FP8 tl.dot lower bound is K32, not K64. Keep four
            # dependent updates; do not replace these by independent dots plus
            # an FP32 sum or by one K128 dot. Their native lowering still needs
            # to be compared with served tcgen05 on each target architecture.
            accum = tl.full((32, 32), 0, tl.float32)
            accum = tl.dot(q0, k0, accum, out_dtype=tl.float32, max_num_imprecise_acc=32)
            accum = tl.dot(q1, k1, accum, out_dtype=tl.float32, max_num_imprecise_acc=32)
            accum = tl.dot(q2, k2, accum, out_dtype=tl.float32, max_num_imprecise_acc=32)
            accum = tl.dot(q3, k3, accum, out_dtype=tl.float32, max_num_imprecise_acc=32)

            s00 = tl.full((32,), 0, tl.float32)
            s01 = tl.full((32,), 0, tl.float32)
            s10 = tl.full((32,), 0, tl.float32)
            s11 = tl.full((32,), 0, tl.float32)
            for head in tl.static_range(0, 32, 4):
                w0 = tl.load(Weights + row64 * 32 + head)
                w1 = tl.load(Weights + row64 * 32 + head + 1)
                w2 = tl.load(Weights + row64 * 32 + head + 2)
                w3 = tl.load(Weights + row64 * 32 + head + 3)
                s00 = _twice_relu_fma(_head_value(accum, head), w0, s00)
                s01 = _twice_relu_fma(_head_value(accum, head + 1), w1, s01)
                s10 = _twice_relu_fma(_head_value(accum, head + 2), w2, s10)
                s11 = _twice_relu_fma(_head_value(accum, head + 3), w3, s11)

            scale = tl.load(Scales + key, valid, other=0)
            value = _finish_score(s00, s01, s10, s11, scale)
            bits = value.to(tl.uint32, bitcast=True)
            ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
            tl.store(Ordered32 + boundary_base + slot, ordered, valid)


def rescore_boundary(
    q: torch.Tensor,
    keys: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    boundary_idx: torch.Tensor,
    boundary_count: torch.Tensor,
    *,
    out_ordered32: Optional[torch.Tensor] = None,
    overflow: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return full order-preserving FP32 score bits for boundary candidates.

    Inputs are contiguous CUDA tensors on one device: q [T,32,128] and keys
    [N,128] E4M3 FP8; scales [N] and weights [T,32] FP32; starts [T],
    boundary_count [T], and boundary_idx [T,cap] int32. Q scales are already
    folded into weights. boundary_idx is relative to starts, not a physical
    page-table slot. Every valid candidate must identify a valid key.

    Optional overflow [T] int32 skips any flagged row. Rows with counts > cap
    are always skipped, even without overflow. Unused slots and skipped rows
    remain unspecified and must not be consumed. The caller owns fallback.
    Signed zero is preserved by the served ordered-bit transformation.

    out_ordered32 may be uint32 or int32 storage, as accepted by
    cute_indexer_select.finish_boundary. No host/device synchronization occurs.
    """
    rows, cap = boundary_idx.shape
    if q.shape != (rows, 32, 128) or keys.ndim != 2 or keys.shape[1] != 128:
        raise ValueError("q must be [rows,32,128] and keys must be [keys,128]")
    if q.dtype != torch.float8_e4m3fn or keys.dtype != torch.float8_e4m3fn:
        raise ValueError("q and keys must have dtype float8_e4m3fn")
    if weights.shape != (rows, 32) or scales.shape != (keys.shape[0],):
        raise ValueError("weights must be [rows,32] and scales must be [keys]")
    if weights.dtype != torch.float32 or scales.dtype != torch.float32:
        raise ValueError("weights and scales must have dtype float32")
    if starts.shape != (rows,) or boundary_count.shape != (rows,) or cap < 1:
        raise ValueError("starts and boundary_count must be [rows], with cap > 0")
    if any(t.dtype != torch.int32 for t in (starts, boundary_idx, boundary_count)):
        raise ValueError("starts, boundary_idx and boundary_count must have dtype int32")
    if overflow is not None and (overflow.shape != (rows,) or overflow.dtype != torch.int32):
        raise ValueError("overflow must be int32 [rows]")
    if out_ordered32 is None:
        out_ordered32 = torch.empty((rows, cap), device=q.device, dtype=torch.uint32)
    elif out_ordered32.shape != (rows, cap) or out_ordered32.dtype not in (torch.int32, torch.uint32):
        raise ValueError("out_ordered32 must be int32 or uint32 [rows,cap]")
    tensors = (q, keys, scales, weights, starts, boundary_idx, boundary_count, out_ordered32)
    if overflow is not None:
        tensors += (overflow,)
    if any(not t.is_contiguous() for t in tensors):
        raise ValueError("boundary rescore tensors must be contiguous")
    if rows:
        _boundary_rescore_kernel[(rows,)](
            q,
            keys,
            scales,
            weights,
            starts,
            boundary_idx,
            boundary_count,
            overflow if overflow is not None else boundary_count,
            out_ordered32,
            BOUNDARY_CAP=cap,
            HAS_OVERFLOW=overflow is not None,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return out_ordered32
