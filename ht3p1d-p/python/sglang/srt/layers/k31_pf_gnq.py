# SPDX-License-Identifier: Apache-2.0
# k31_pf_gnq.py v0.2 (prefill-k PFKG263.7, 12-04 PST; Claude Code; VR200 internal; RIG ONLY until its K-BOOT passes).
# v0.2 = v0.1 (6b27c05f) with the sum of squares in the served kernel's order (see 'Order' below) + a test-only rstd hook.
"""K31PF_GNQ: the KDA output gated RMSNorm (o_norm, sigmoid gate) and o_proj's
MXFP8 input quantize in one pass.

Served pair (HT P, prof339 PP1): layer_norm_gated_fwd_kernel writes o_norm's
bf16 output (118 us at 16,384 tokens x 96 heads), then o_proj quantizes it with
flashinfer_mxfp8_quantize (63 us). This kernel computes o_norm's fp32 value with
the served kernel's code (fused_norm_gate.layer_norm_gated_fwd_kernel, RMS form,
weight, no bias, no residual; same BT / BD / num_warps, so the same per-row
reduction), rounds it to bf16 exactly as that kernel's store does, and
quantizes the bf16 value with mxfp8_swizzled_triton's E8M0 rule and 128x4 scale
layout. So (q, s) are flashinfer_mxfp8_quantize(o_norm(x, g)) byte for byte, and
o_proj takes them as Mxfp8SwizzledInput (no input cast kernel, no bf16 o).

Rows: x is [T * H, D] with row r = token * H + head (D = 128 = 4 MXFP8 groups);
o_proj's input is the same bytes viewed as [T, H * D], so the payload offset is
r * D + d and the scale of (token, head * 4 + j) sits at the swizzled offset.
Order (v0.2): the served kernel's TTGIR (gnqd 20261204-141313, image a42079a8 Triton 3.9.0) reduces each 128-column row as
sizePerThread [1, 8] x threadsPerWarp [2, 16]: a sum of 8 contiguous squares inside a thread, then a 16-lane tree (xor 8, 4, 2, 1).
In v0.1 the fp8 q store's 16-byte layout ([1, 16] x [4, 8]) reached the reduction, so 16 squares a thread + an 8-lane tree: rstd off
by 1-2 ulp in about 9.5 % of rows, q bytes off in about 1e-7 of elements. v0.2 writes that order out: tl.sum over [BT, 16, 8] (8 contiguous
columns, in-thread), then four sums over size-2 axes (xor 8, 4, 2, 1); a size-2 sum is one add, so the result does not depend on the
layout the compiler picks (gnqd: bitwise q / scales vs the served pair on 5 cases of 4,097-16,384 tokens x 96 heads).
No PDL here (launched in stream order; no memory-sync code).
MUT is a test hook (0 = the kernel; 1-5 = mutants for the unit only; 5 = v0.1's single tl.sum). RSTD_OUT (test only) also stores rstd.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
    _E4M3,
    _mx_e8m0_from_amax,
    _mx_scale_offsets,
    _scale_numel,
)

GNQ_VERSION = "v0.2"


@triton.jit
def _gnq_kernel(
    x,
    g,
    w,
    q_ptr,
    s_ptr,
    rstd_ptr,
    eps,
    T,
    H,
    n_col_blocks,
    stride_g_tok,
    stride_g_head,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    G_STRIDED: tl.constexpr,
    G_HEADS: tl.constexpr,
    MUT: tl.constexpr,
    RSTD_OUT: tl.constexpr = False,
):
    i_t = tl.program_id(0)

    o_d = tl.arange(0, BD)
    m_d = o_d < D

    # --- the served layer_norm_gated_fwd_kernel's arithmetic (IS_RMS_NORM, HAS_WEIGHT, sigmoid) ---
    p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
    b_xbar = tl.where(m_d[None, :], b_x, 0.0)
    if MUT == 5:
        b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
    else:
        # the served order: 8 contiguous squares in a thread, then a 16-lane tree xor 8, 4, 2, 1 (D == BD == 128)
        b_p = tl.sum(tl.reshape(b_xbar * b_xbar, [BT, 16, 8]), axis=2)
        b_p = tl.sum(tl.reshape(b_p, [BT, 2, 8]), axis=1)
        b_p = tl.sum(tl.reshape(b_p, [BT, 2, 4]), axis=1)
        b_p = tl.sum(tl.reshape(b_p, [BT, 2, 2]), axis=1)
        b_var = tl.sum(b_p, axis=1) / D
    b_rstd = 1 / tl.sqrt(b_var + eps)

    b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
    b_x_hat = b_x * b_rstd[:, None]
    b_y = b_x_hat * b_w[None, :]

    if G_STRIDED:
        o_r = i_t * BT + tl.arange(0, BT)
        m_r = o_r < T
        g_off = (o_r // G_HEADS).to(tl.int64) * stride_g_tok + (
            o_r % G_HEADS
        ) * stride_g_head
        b_g = tl.load(
            g + g_off[:, None] + o_d[None, :],
            mask=m_r[:, None] & m_d[None, :],
            other=0.0,
        ).to(tl.float32)
    else:
        p_g = tl.make_block_ptr(g, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
        b_g = tl.load(p_g, boundary_check=(0, 1)).to(tl.float32)
    if MUT == 4:
        b_y = b_y * b_g * tl.sigmoid(b_g)
    else:
        b_y = b_y * tl.sigmoid(b_g)

    # --- the bf16 value the served kernel stores, quantized as flashinfer_mxfp8_quantize does ---
    if MUT == 2:
        b_v = b_y
    else:
        b_v = b_y.to(tl.bfloat16).to(tl.float32)
    v3 = tl.reshape(b_v, [BT, BD // 32, 32])
    amax = tl.max(tl.abs(v3), axis=2)
    sbyte, inv = _mx_e8m0_from_amax(amax)
    qv = tl.reshape(v3 * inv[:, :, None], [BT, BD])

    r = i_t * BT + tl.arange(0, BT)
    rmask = r < T
    if RSTD_OUT:
        tl.store(rstd_ptr + r, b_rstd, mask=rmask)
    tl.store(
        q_ptr + r[:, None].to(tl.int64) * D + o_d[None, :],
        qv.to(tl.float8e4nv),
        mask=rmask[:, None] & m_d[None, :],
    )
    tok = r // H
    if MUT == 3:
        hh = (r + 1) % H
    else:
        hh = r % H
    c = hh[:, None] * (BD // 32) + tl.arange(0, BD // 32)[None, :]
    if MUT == 1:
        soff = tok[:, None].to(tl.int64) * (n_col_blocks * 4) + c
    else:
        soff = _mx_scale_offsets(tok[:, None].to(tl.int64), c, n_col_blocks)
    tl.store(s_ptr + soff, sbyte.to(tl.uint8), mask=rmask[:, None])


def _served_bt(rows: int, d: int, dtype: torch.dtype) -> int:
    """BT the served layer_norm_gated_fwd picks for RMS + sigmoid at D <= 512."""
    from sglang.kernels.jit.utils import get_jit_cuda_arch, is_arch_support_pdl

    bt = 32
    if 8 <= rows <= 256 and is_arch_support_pdl() and (d, dtype) == (128, torch.bfloat16):
        arch = get_jit_cuda_arch()
        if (arch.major, arch.minor) == (10, 3):
            bt = 8
    return bt


def gnq_covered(x: torch.Tensor, g: torch.Tensor, weight, activation: str) -> bool:
    return (
        activation == "sigmoid"
        and weight is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and g.dtype == torch.bfloat16
        and x.dim() >= 2
        and x.shape[-1] == 128
        and g.shape[-1] == 128
        and x.shape[-2] == g.shape[-2]
        and x.numel() == g.numel()
        and not torch.compiler.is_compiling()
    )


def gnq(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    mut: int = 0,
    rstd_out: torch.Tensor | None = None,
):
    """x [..., H, 128] bf16 (KDA o), g [..., H, 128] bf16 (o_norm gate; contiguous
    or the column-slice view the served op passes as strides), weight [128]. rstd_out (test only): fp32 [rows] that also gets rstd.
    Returns (q [T, H * 128] e4m3, s swizzled E8M0 bytes) or None where the served
    kernel would use a different row block (then the caller runs the served pair)."""
    H, D = x.shape[-2], x.shape[-1]
    x2 = x.reshape(-1, D)
    rows = x2.shape[0]
    if _served_bt(rows, D, x2.dtype) != 32:
        return None
    tokens = rows // H
    # The gate exactly as LayerNormGatedFunction.forward passes it.
    g_strided = None
    if (
        not g.is_contiguous()
        and g.dim() >= 3
        and g.shape[-1] == D
        and g.shape[-1] <= 512
        and g.stride(-1) == 1
        and g.stride(-2) == g.shape[-1]
        and all(n == 1 for n in g.shape[:-3])
    ):
        g_strided = (g.shape[-2], g.stride(-3), g.stride(-2))
    else:
        g = g.reshape(-1, D).contiguous()
    k = H * D
    q = torch.empty(tokens, k, dtype=_E4M3, device=x.device)
    s = torch.empty(_scale_numel(tokens, k), dtype=torch.uint8, device=x.device)
    n_col_blocks = triton.cdiv(k // 32, 4)
    if tokens % 128:
        # rows padded to 128 hold zero scale bytes, as flashinfer writes them
        s[(tokens // 128) * n_col_blocks * 512 :].zero_()
    if rows == 0:
        return q, s
    with torch.get_device_module().device(x.device):
        _gnq_kernel[(triton.cdiv(rows, 32),)](
            x2,
            g,
            weight,
            q,
            s,
            rstd_out if rstd_out is not None else s,
            eps,
            rows,
            H,
            n_col_blocks,
            g_strided[1] if g_strided is not None else 0,
            g_strided[2] if g_strided is not None else 0,
            D=D,
            BT=32,
            BD=D,
            G_STRIDED=g_strided is not None,
            G_HEADS=g_strided[0] if g_strided is not None else 1,
            MUT=mut,
            RSTD_OUT=rstd_out is not None,
            num_warps=4,
        )
    return q, s


__all__ = ["GNQ_VERSION", "gnq", "gnq_covered"]
