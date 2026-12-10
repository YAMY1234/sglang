"""Launch tuning of served AK gated-RMSNorm/MXFP8, without arithmetic changes.

Every candidate directly launches the served Triton function with a different
row tile / warp count. Triton may choose a different reduction order, therefore
each shape checks quant bytes and swizzled scale bytes against the served call.
"""

from __future__ import annotations

import triton
import triton.language as tl

from kda_cases import make_norm


@triton.jit
def _token_norm_kernel(
    x, g, w, q, sf, rstd,
    eps, TOKENS: tl.constexpr,
    D: tl.constexpr, HEADS: tl.constexpr,
    BT: tl.constexpr, STRIDE_G_TOK: tl.constexpr,
    USE_GDC: tl.constexpr, STORE_RSTD: tl.constexpr,
):
    """A token/head-block grid makes strided gate and scale addresses direct.

    Arithmetic below is copied from served fused_norm_gate.py at63be424223;
    only address decomposition and the dead rstd store option differ.
    """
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
    inv = 1 / tl.sqrt(var + eps)
    if STORE_RSTD:
        tl.store(rstd + row, inv)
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
    from sglang.kernels.ops.attention.fla.fused_norm_gate import (
        rms_norm_sigmoid_gated_mxfp8_fwd_kernel,
    )

    baseline = make_norm(torch, device)
    args = baseline["inputs"]
    x, gate, weight, eps = (args[k] for k in ("x", "gate", "weight", "eps"))
    heads, dim = x.shape[-2:]
    x2d = x.reshape(-1, dim)
    rows = x2d.shape[0]
    tokens, cols = rows // heads, heads * dim // 32
    use_pdl = is_arch_support_pdl()
    pdl = dict(USE_GDC=True, launch_pdl=True) if use_pdl else {}
    reference = None

    def get_reference():
        nonlocal reference
        if reference is None:
            reference = baseline["fn"]()
        return reference

    yield baseline

    def error_report(candidate_fn):
        ref_q, ref_sf = get_reference()
        q, sf = candidate_fn()
        torch.cuda.synchronize()
        q_mismatch = int((q.view(torch.uint8) != ref_q.view(torch.uint8)).sum().item())
        sf_mismatch = int((sf != ref_sf).sum().item())
        result = dict(q_mismatch=q_mismatch, scale_mismatch=sf_mismatch,
                      q_elements=q.numel(), scale_elements=sf.numel(),
                      numerics="byte identical" if q_mismatch == sf_mismatch == 0 else "numerics changed",
                      max_abs=0.0, max_rel=0.0, rel_denominator_floor=1e-8)
        if not (q_mismatch or sf_mismatch):
            return result
        # Decode only small token slabs so correctness does not retain several
        # full FP32 [T,12288] copies through the later graph timing.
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

    def candidate(bt, warps):
        q = torch.empty((tokens, heads * dim), dtype=torch.float8_e4m3fn, device=device)
        sf = torch.empty((tokens * cols,), dtype=torch.uint8, device=device)
        rstd = torch.empty((rows,), dtype=torch.float32, device=device)

        def run():
            rms_norm_sigmoid_gated_mxfp8_fwd_kernel[((rows + bt - 1) // bt,)](
                x=x2d, g=gate, w=weight, q=q, sf=sf, rstd=rstd,
                eps=eps, T=rows, PADDED_COLS=cols, D=dim, BT=bt, BD=dim,
                ROW_GROUP=heads, G_STRIDED=True, G_HEADS=heads,
                stride_g_tok=gate.stride(-3), stride_g_head=gate.stride(-2),
                num_warps=warps, **pdl,
            )
            return q, sf

        case = {k: v for k, v in baseline.items() if k not in ("fn", "inputs")}
        case.update(name=f"kda_norm_bt{bt}_w{warps}", fn=run,
                    note=f"Launch-only candidate BT={bt}, warps={warps}; identical served AK kernel source, "
                         "ex2.approx.ftz, div.full, BF16 intermediate round, MXFP8 scale math and PDL; "
                         "check records actual quant+scale equality",
                    check=lambda: error_report(run))
        return case

    for bt in (16, 32, 64, 128):
        for warps in (4, 8):
            try:
                yield candidate(bt, warps)
            except Exception as exc:
                yield dict(name=f"kda_norm_bt{bt}_w{warps}", fn=None,
                           error=f"{type(exc).__name__}: {exc}")

    def token_candidate(bt, warps, store_rstd):
        assert heads % bt == 0
        q = torch.empty((tokens, heads * dim), dtype=torch.float8_e4m3fn, device=device)
        sf = torch.empty((tokens * cols,), dtype=torch.uint8, device=device)
        rstd = torch.empty((rows,), dtype=torch.float32, device=device)

        def run():
            _token_norm_kernel[(heads // bt, tokens)](
                x2d, gate, weight, q, sf, rstd, eps,
                TOKENS=tokens, D=dim, HEADS=heads, BT=bt,
                STRIDE_G_TOK=gate.stride(-3), USE_GDC=use_pdl,
                STORE_RSTD=store_rstd, num_warps=warps,
                **({"launch_pdl": True} if use_pdl else {}),
            )
            return q, sf

        case = {k: v for k, v in baseline.items() if k not in ("fn", "inputs")}
        suffix = "" if store_rstd else "_no_rstd"
        byte_count = baseline["bytes"] - (0 if store_rstd else rows * 4)
        case.update(name=f"kda_norm_token_bt{bt}_w{warps}{suffix}", fn=run,
                    bytes=byte_count, sol_ms=byte_count / 14.4e9,
                    note="Token/head-block grid removes dynamic divide/modulo96 from gate "
                         "and scale addresses; same served arithmetic copied from63be424223; "
                         + ("keeps rstd store" if store_rstd else "omits unused inference rstd store"),
                    check=lambda: error_report(run))
        return case

    for bt, warps, store in ((16, 4, True), (32, 4, True), (32, 8, True), (32, 4, False)):
        try:
            yield token_candidate(bt, warps, store)
        except Exception as exc:
            yield dict(name=f"kda_norm_token_bt{bt}_w{warps}", fn=None,
                       error=f"{type(exc).__name__}: {exc}")
