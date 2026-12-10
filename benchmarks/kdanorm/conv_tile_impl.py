"""Experimental token-parallel width-four prefill convolution.

The four products and SiLU keep the served AK operation order. Each CTA covers
a token/channel tile, exposing independent tokens instead of a serial loop.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.mamba.causal_conv1d_triton import _silu_ex2ftz


@triton.jit
def _conv_tile(
    X, W, S, IDX, HAS, CU, Y,
    TOTAL: tl.constexpr, C: tl.constexpr, SPLIT: tl.constexpr,
    XS: tl.constexpr, SS: tl.constexpr, SC: tl.constexpr, ST: tl.constexpr,
    BT: tl.constexpr, BC: tl.constexpr,
):
    seq, block_t, block_c = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    begin = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    length = end - begin
    if block_t * BT >= length:
        return
    row = block_t * BT + tl.arange(0, BT)
    col = block_c * BC + tl.arange(0, BC)
    slot = tl.load(IDX + seq).to(tl.int64)
    if slot < 0:
        return
    initial = tl.load(HAS + seq)
    w0 = tl.load(W + col * 4 + 0, col < C, 0).to(tl.float32)
    w1 = tl.load(W + col * 4 + 1, col < C, 0).to(tl.float32)
    w2 = tl.load(W + col * 4 + 2, col < C, 0).to(tl.float32)
    w3 = tl.load(W + col * 4 + 3, col < C, 0).to(tl.float32)
    base = X + (begin.to(tl.int64) + row[:, None]) * XS + col[None, :]
    valid = (row[:, None] < length) & (col[None, :] < C)
    x0 = tl.load(base - 3 * XS, valid & (row[:, None] >= 3), 0).to(tl.float32)
    x1 = tl.load(base - 2 * XS, valid & (row[:, None] >= 2), 0).to(tl.float32)
    x2 = tl.load(base - XS, valid & (row[:, None] >= 1), 0).to(tl.float32)
    x3 = tl.load(base, valid, 0).to(tl.float32)
    if block_t == 0:
        state = S + slot * SS + col[None, :] * SC
        z0 = tl.load(state + row[:, None] * ST,
                     valid & (row[:, None] < 3) & initial, 0).to(tl.float32)
        z1 = tl.load(state + (row[:, None] + 1) * ST,
                     valid & (row[:, None] < 2) & initial, 0).to(tl.float32)
        z2 = tl.load(state + (row[:, None] + 2) * ST,
                     valid & (row[:, None] < 1) & initial, 0).to(tl.float32)
        x0 = tl.where(row[:, None] < 3, z0, x0)
        x1 = tl.where(row[:, None] < 2, z1, x1)
        x2 = tl.where(row[:, None] < 1, z2, x2)
    acc = tl.full((BT, BC), 0, tl.float32)
    acc += x0 * w0[None, :]
    acc += x1 * w1[None, :]
    acc += x2 * w2[None, :]
    acc += x3 * w3[None, :]
    value = _silu_ex2ftz(acc)
    dst = ((col // SPLIT).to(tl.int64)[None, :] * TOTAL * SPLIT
           + (begin.to(tl.int64) + row[:, None]) * SPLIT
           + (col % SPLIT)[None, :])
    tl.store(Y + dst, value, valid)
    # The eligible path has length>=3. Only the first token tile updates state,
    # after consuming the prefix; every channel belongs to exactly one CTA.
    if block_t == 0:
        # Several token rows consume the same initial state in different warps.
        # Finish all reads before any warp replaces that channel's state tail.
        tl.debug_barrier()
        tail = tl.load(X + (end.to(tl.int64) - 3 + row[:, None]) * XS + col[None, :],
                       (row[:, None] < 3) & (col[None, :] < C), 0)
        tl.store(S + slot * SS + row[:, None] * ST + col[None, :] * SC, tail,
                 (row[:, None] < 3) & (col[None, :] < C))


def conv_tile(x, weight, states, indices, has_initial, starts, lengths,
              split, *, bt=16, bc=256, warps=4):
    """x is [channels,tokens], output [planes,tokens,split], state in-place."""
    channels, tokens = x.shape
    out = torch.empty((channels // split, tokens, split), device=x.device, dtype=x.dtype)
    _conv_tile[(len(lengths), triton.cdiv(max(lengths), bt), triton.cdiv(channels, bc))](
        x, weight, states, indices, has_initial, starts, out,
        tokens, channels, split, x.stride(1), states.stride(0), states.stride(1),
        states.stride(2), bt, bc, num_warps=warps, enable_fp_fusion=True)
    return out
