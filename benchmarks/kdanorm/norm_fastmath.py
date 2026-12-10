"""Experimental gated-RMSNorm reciprocal variants; arithmetic may change.

The reference is the served AK kernel. All variants omit its unused rstd store
and use the token/head-block address decomposition from norm_candidates.py.
The exact control keeps sqrt/div math; other cases explicitly opt into PTX
approximate reciprocal and/or reciprocal-square-root instructions. No serving
path is modified by this experimental module.
"""

from __future__ import annotations

import triton
import triton.language as tl

from kda_cases import make_norm


@triton.jit
def _fast_norm_kernel(
    x, g, w, q, sf, eps,
    TOKENS: tl.constexpr, D: tl.constexpr, HEADS: tl.constexpr,
    BT: tl.constexpr, STRIDE_G_TOK: tl.constexpr, USE_GDC: tl.constexpr,
    APPROX_SIGMOID: tl.constexpr, APPROX_RSQRT: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
    tok = tl.program_id(1)
    h0 = tl.program_id(0) * BT
    h = h0 + tl.arange(0, BT)
    d = tl.arange(0, D)
    row = tok.to(tl.int64) * HEADS + h
    px = tl.make_block_ptr(x, (TOKENS * HEADS, D), (D, 1),
                           (tok * HEADS + h0, 0), (BT, D), (1, 0))
    bx = tl.load(px).to(tl.float32)
    bw = tl.load(w + d[None, :]).to(tl.float32)
    bg = tl.load(g + tok.to(tl.int64) * STRIDE_G_TOK + h[:, None] * D + d[None, :]).to(tl.float32)
    var = tl.sum(bx * bx, axis=1) / D
    if APPROX_RSQRT:
        inv = tl.inline_asm_elementwise(
            "rsqrt.approx.ftz.f32 $0, $1;", "=f,f", [var + eps],
            dtype=tl.float32, is_pure=True, pack=1,
        )
    else:
        inv = 1 / tl.sqrt(var + eps)
    normalized = bx * inv[:, None]
    y = normalized * bw
    exp_gate = tl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;", "=f,f", [bg * -1.4426950408889634],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    if APPROX_SIGMOID:
        sigmoid = tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;", "=f,f", [1 + exp_gate],
            dtype=tl.float32, is_pure=True, pack=1,
        )
    else:
        sigmoid = 1 / (1 + exp_gate)
    y = y * sigmoid
    # Keep the intermediate BF16 rounding and quantizer unchanged.
    y3 = tl.reshape(y.to(tl.bfloat16).to(tl.float32), (BT, D // 32, 32))
    nm = tl.max(tl.abs(y3), axis=2) * (1.0 / 448.0)
    bits = nm.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 255
    man = bits & 0x7FFFFF
    e = exp + tl.where(man != 0, 1, 0)
    e = tl.where((exp == 0) & (man <= 0x400000), exp, e)
    e = tl.where(nm <= 0.0, 0, tl.minimum(e, 254))
    scale_inv = tl.where(e == 0, 0, tl.maximum(254 - e, 0) << 23).to(tl.float32, bitcast=True)
    q3 = tl.maximum(tl.minimum(y3 * scale_inv[:, :, None], 448.0), -448.0)
    d8 = (d // 8) * 8 + d % 8
    tl.store(q + row[:, None] * D + d8[None, :], tl.reshape(q3.to(tl.float8e4nv), (BT, D)))
    cols = HEADS * D // 32
    col = h[:, None] * (D // 32) + tl.arange(0, D // 32)[None, :]
    scale_offset = col % 4 + (col // 4) * 512 + (tok % 32) * 16 + ((tok % 128) // 32) * 4 + (tok // 128).to(tl.int64) * 128 * cols
    tl.store(sf + scale_offset, e.to(tl.uint8))
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


def make_cases(torch, device):
    from sglang.kernels.jit.utils import is_arch_support_pdl

    base = make_norm(torch, device)
    inputs = base["inputs"]
    x, gate, weight, eps = (inputs[k] for k in ("x", "gate", "weight", "eps"))
    heads, dim = x.shape[-2:]
    x2d = x.reshape(-1, dim)
    rows = x2d.shape[0]
    tokens, cols = rows // heads, heads * dim // 32
    use_pdl = is_arch_support_pdl()
    reference = None

    def check(fn):
        nonlocal reference
        if reference is None:
            reference = base["fn"]()
        ref_q, ref_sf = reference
        q, sf = fn()
        torch.cuda.synchronize()
        q_mismatch = int((q.view(torch.uint8) != ref_q.view(torch.uint8)).sum().item())
        sf_mismatch = int((sf != ref_sf).sum().item())
        result = dict(q_mismatch=q_mismatch, scale_mismatch=sf_mismatch,
                      q_elements=q.numel(), scale_elements=sf.numel(),
                      numerics="byte identical on tested inputs" if q_mismatch == sf_mismatch == 0 else "numerics changed",
                      max_abs=0.0, max_rel=0.0, rel_denominator_floor=1e-8)
        if not (q_mismatch or sf_mismatch):
            return result
        col = torch.arange(cols, device=device, dtype=torch.int64)[None, :]
        max_abs, max_rel = 0.0, 0.0
        for start in range(0, tokens, 256):
            end = min(start + 256, tokens)
            tok = torch.arange(start, end, device=device, dtype=torch.int64)[:, None]
            offsets = col % 4 + (col // 4) * 512 + (tok % 32) * 16 + ((tok % 128) // 32) * 4 + (tok // 128) * 128 * cols
            ref_scale = torch.exp2(ref_sf[offsets].float() - 127)
            scale = torch.exp2(sf[offsets].float() - 127)
            a = ref_q[start:end].float().reshape(end - start, cols, 32) * ref_scale[..., None]
            b = q[start:end].float().reshape(end - start, cols, 32) * scale[..., None]
            delta = (a - b).abs()
            max_abs = max(max_abs, float(delta.max().item()))
            max_rel = max(max_rel, float((delta / a.abs().clamp_min(1e-8)).max().item()))
        result.update(max_abs=max_abs, max_rel=max_rel)
        return result

    yield base
    for name, approx_sigmoid, approx_rsqrt in (
        ("exact_no_rstd", False, False),
        ("sigmoid_rcp", True, False),
        ("norm_rsqrt", False, True),
        ("rcp_rsqrt", True, True),
    ):
        try:
            q = torch.empty((tokens, heads * dim), dtype=torch.float8_e4m3fn, device=device)
            sf = torch.empty((tokens * cols,), dtype=torch.uint8, device=device)

            def run(q=q, sf=sf, approx_sigmoid=approx_sigmoid, approx_rsqrt=approx_rsqrt):
                _fast_norm_kernel[(heads // 32, tokens)](
                    x2d, gate, weight, q, sf, eps,
                    TOKENS=tokens, D=dim, HEADS=heads, BT=32,
                    STRIDE_G_TOK=gate.stride(-3), USE_GDC=use_pdl,
                    APPROX_SIGMOID=approx_sigmoid, APPROX_RSQRT=approx_rsqrt,
                    num_warps=4, **({"launch_pdl": True} if use_pdl else {}),
                )
                return q, sf

            byte_count = base["bytes"] - rows * 4
            case = {k: v for k, v in base.items() if k not in ("fn", "inputs")}
            case.update(name=f"kda_norm_fast_{name}", fn=run, bytes=byte_count,
                        sol_ms=byte_count / 14.4e9, check=lambda run=run: check(run),
                        note=f"BT32/4-warps token grid, no dead rstd store; "
                             f"approx_sigmoid_rcp={approx_sigmoid}, approx_norm_rsqrt={approx_rsqrt}; "
                             "numerics potentially changed; report full quant+scale byte check "
                             "and dequant max errors, not an assumed exact-math contract")
            yield case
        except Exception as exc:
            yield dict(name=f"kda_norm_fast_{name}", fn=None,
                       error=f"{type(exc).__name__}: {exc}")
