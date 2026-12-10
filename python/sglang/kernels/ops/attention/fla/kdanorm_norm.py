# Adapted from the served fused_norm_gate.py RMSNorm/MXFP8 kernel.
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
"""Prefill KDA gated norm with direct token/head addressing and no rstd store.

The arithmetic and intermediate BF16 rounding match the served AK kernel.
The inference caller consumes only quantized values and scales, so its rstd
allocation/store can be omitted. Enabled only through the default-off
SGLANG_R1210_KDANORM_NORM switch in fused_norm_gate.py.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl


def covered(x: torch.Tensor, g: torch.Tensor, weight: torch.Tensor) -> bool:
    if not (
        x.is_cuda
        and x.dtype == g.dtype == weight.dtype == torch.bfloat16
        and x.device == g.device == weight.device
        and x.ndim >= 3
        and x.shape[-2:] == (96, 128)
        and x.is_contiguous()
        and x.numel() >= 512 * 96 * 128
        and x.numel() <= 65535 * 96 * 128
        and g.numel() == x.numel()
        and weight.numel() == 128
        and weight.is_contiguous()
    ):
        return False
    if g.is_contiguous():
        return True
    return (
        g.ndim >= 3
        and g.shape[-2:] == (96, 128)
        and g.stride(-1) == 1
        and g.stride(-2) == 128
        and g.stride(-3) == 4 * 96 * 128
        and all(n == 1 for n in g.shape[:-3])
    )


@triton.jit
def _norm_kernel(
    x, g, w, q, sf, eps,
    TOKENS: tl.constexpr, D: tl.constexpr, HEADS: tl.constexpr,
    BT: tl.constexpr, STRIDE_G_TOK: tl.constexpr, USE_GDC: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    tok = tl.program_id(1)
    h0 = tl.program_id(0) * BT
    h = h0 + tl.arange(0, BT)
    d = tl.arange(0, D)
    row = tok.to(tl.int64) * HEADS + h
    px = tl.make_block_ptr(
        x, (TOKENS * HEADS, D), (D, 1), (tok * HEADS + h0, 0), (BT, D), (1, 0)
    )
    bx = tl.load(px).to(tl.float32)
    bw = tl.load(w + d[None, :]).to(tl.float32)
    bg = tl.load(
        g + tok.to(tl.int64) * STRIDE_G_TOK + h[:, None] * D + d[None, :]
    ).to(tl.float32)
    var = tl.sum(bx * bx, axis=1) / D
    inv = 1 / tl.sqrt(var + eps)
    normalized = bx * inv[:, None]
    y = normalized * bw
    exp_gate = tl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;", "=f,f", [bg * -1.4426950408889634],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    y = y * (1 / (1 + exp_gate))
    y3 = tl.reshape(y.to(tl.bfloat16).to(tl.float32), (BT, D // 32, 32))
    nm = tl.max(tl.abs(y3), axis=2) * (1.0 / 448.0)
    bits = nm.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 255
    man = bits & 0x7FFFFF
    e = exp + tl.where(man != 0, 1, 0)
    e = tl.where((exp == 0) & (man <= 0x400000), exp, e)
    e = tl.where(nm <= 0.0, 0, tl.minimum(e, 254))
    scale_inv = tl.where(e == 0, 0, tl.maximum(254 - e, 0) << 23).to(
        tl.float32, bitcast=True
    )
    q3 = tl.maximum(tl.minimum(y3 * scale_inv[:, :, None], 448.0), -448.0)
    d8 = (d // 8) * 8 + d % 8
    tl.store(
        q + row[:, None] * D + d8[None, :],
        tl.reshape(q3.to(tl.float8e4nv), (BT, D)),
    )
    cols = HEADS * D // 32
    col = h[:, None] * (D // 32) + tl.arange(0, D // 32)[None, :]
    scale_offset = (
        col % 4 + (col // 4) * 512 + (tok % 32) * 16
        + ((tok % 128) // 32) * 4
        + (tok // 128).to(tl.int64) * 128 * cols
    )
    tl.store(sf + scale_offset, e.to(tl.uint8))
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


def rms_norm_sigmoid_gated_mxfp8(x, g, weight, eps):
    """Run the covered 96-head,128-wide prefill shape; caller checks covered()."""
    heads, dim = 96, 128
    tokens = x.numel() // (heads * dim)
    cols = heads * dim // 32
    gate_stride = heads * dim if g.is_contiguous() else g.stride(-3)
    q = torch.empty((tokens, heads * dim), dtype=torch.float8_e4m3fn, device=x.device)
    alloc = torch.zeros if tokens % 128 else torch.empty
    sf = alloc((((tokens + 127) // 128 * 128) * cols,), dtype=torch.uint8, device=x.device)
    use_pdl = is_arch_support_pdl()
    _norm_kernel[(heads // 32, tokens)](
        x, g, weight, q, sf, eps,
        TOKENS=tokens, D=dim, HEADS=heads, BT=32,
        STRIDE_G_TOK=gate_stride, USE_GDC=use_pdl,
        num_warps=4, **({"launch_pdl": True} if use_pdl else {}),
    )
    return q, sf
