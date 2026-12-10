"""Exact FP32 sigmoid lookup experiment for the served BF16-gated norm.

The 65536-entry table is initialized once on the GPU using the served
-log2(e), ex2.approx.ftz and div.full sequence. Gate values index it by their
raw BF16 bits. Table values stay FP32; the existing BF16 round after the
complete norm/weight/gate product is retained. No serving code is modified.
"""

from __future__ import annotations

import os

import triton
import triton.language as tl

from kda_cases import make_norm
from norm_candidates import _token_norm_kernel


@triton.jit
def _init_sigmoid_lut(table, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gate = index.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    exp_gate = tl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;", "=f,f", [gate * -1.4426950408889634],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    sigmoid = 1 / (1 + exp_gate)
    tl.store(table + index, sigmoid)


@triton.jit
def _token_norm_lut_kernel(
    x, g, w, q, sf, sigmoid_lut,
    eps, TOKENS: tl.constexpr,
    D: tl.constexpr, HEADS: tl.constexpr,
    BT: tl.constexpr, STRIDE_G_TOK: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    # From norm_candidates._token_norm_kernel (served arithmetic at63be424223).
    # The only arithmetic replacement is the FP32 sigmoid lookup.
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
    gate_bits = tl.load(
        g + tok.to(tl.int64) * STRIDE_G_TOK + h[:, None] * D + d[None, :]
    ).to(tl.uint16, bitcast=True).to(tl.int32)
    sigmoid = tl.load(sigmoid_lut + gate_bits, cache_modifier=".ca")
    var = tl.sum(bx * bx, axis=1) / D
    inv = 1 / tl.sqrt(var + eps)
    normalized = bx * inv[:, None]
    y = normalized * bw
    y = y * sigmoid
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

    if os.environ.get("SGLANG_R1210_KDANORM_NORM", "0") != "0":
        raise ValueError("use original served norm for the LUT reference: NORM=0")
    baseline = make_norm(torch, device)
    args = baseline["inputs"]
    x, gate, weight, eps = (args[k] for k in ("x", "gate", "weight", "eps"))
    heads, dim = x.shape[-2:]
    x2d = x.reshape(-1, dim)
    rows = x2d.shape[0]
    tokens, cols = rows // heads, heads * dim // 32
    use_pdl = is_arch_support_pdl()
    pdl = dict(launch_pdl=True) if use_pdl else {}
    reference = None
    yield baseline

    def error_report(run):
        nonlocal reference
        if reference is None:
            reference = baseline["fn"]()
        ref_q, ref_sf = reference
        q, sf = run()
        torch.cuda.synchronize()
        q_mismatch = int((q.view(torch.uint8) != ref_q.view(torch.uint8)).sum().item())
        sf_mismatch = int((sf != ref_sf).sum().item())
        result = dict(q_mismatch=q_mismatch, scale_mismatch=sf_mismatch,
                      q_elements=q.numel(), scale_elements=sf.numel(),
                      numerics="byte identical" if q_mismatch == sf_mismatch == 0 else "numerics changed",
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
            diff = (a - b).abs()
            max_abs = max(max_abs, float(diff.max().item()))
            max_rel = max(max_rel, float((diff / a.abs().clamp_min(1e-8)).max().item()))
        result.update(max_abs=max_abs, max_rel=max_rel)
        return result

    table = torch.empty((65536,), dtype=torch.float32, device=device)
    _init_sigmoid_lut[(64,)](table, BLOCK=1024)

    for lookup in (False, True):
        q = torch.empty((tokens, heads * dim), dtype=torch.float8_e4m3fn, device=device)
        sf = torch.empty((tokens * cols,), dtype=torch.uint8, device=device)
        rstd = torch.empty((rows,), dtype=torch.float32, device=device)

        def run(q=q, sf=sf, rstd=rstd, lookup=lookup):
            if lookup:
                _token_norm_lut_kernel[(heads // 32, tokens)](
                    x2d, gate, weight, q, sf, table, eps,
                    TOKENS=tokens, D=dim, HEADS=heads, BT=32,
                    STRIDE_G_TOK=gate.stride(-3), USE_GDC=use_pdl,
                    num_warps=4, **pdl,
                )
            else:
                _token_norm_kernel[(heads // 32, tokens)](
                    x2d, gate, weight, q, sf, rstd, eps,
                    TOKENS=tokens, D=dim, HEADS=heads, BT=32,
                    STRIDE_G_TOK=gate.stride(-3), USE_GDC=use_pdl,
                    STORE_RSTD=False, num_warps=4, **pdl,
                )
            return q, sf

        case = {k: v for k, v in baseline.items() if k not in ("fn", "inputs")}
        byte_count = baseline["bytes"] - rows * 4
        case.update(
            name="kda_norm_fp32_sigmoid_lut" if lookup else "kda_norm_token_bt32_w4_no_rstd_control",
            fn=run, bytes=byte_count, sol_ms=byte_count / 14.4e9,
            note=("FP32 sigmoid lookup by raw BF16 gate bits; table initialized once on GPU "
                  "with served ex2.approx.ftz+div.full, setup excluded; BT32/w4 token grid; "
                  "same BF16 product rounding and MXFP8 scale math; PDL preserved; "
                  "interface byte model excludes cache-served LUT gathers; actual HBM traffic not measured"
                  if lookup else "paired BT32/w4 token-grid no-rstd control with served sigmoid arithmetic"),
            check=lambda run=run: error_report(run),
        )
        if lookup:
            case.update(lut_allocated_bytes=65536 * 4,
                        lut_logical_read_bytes=tokens * heads * dim * 4,
                        lut_setup_in_timing=False, gate_distribution="seeded BF16 randn, not captured model gates")
        yield case
