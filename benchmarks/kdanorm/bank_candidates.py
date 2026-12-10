"""Paired local attention-residual bank fusions; no model weights required.

Run timings with ``bench.py --modules bank_candidates`` (defaults T=16384,
nbank=2), or run this file for the one-process AttnResidual served-path smoke.
Set KDANORM_BANK_TOKENS / KDANORM_BANK_DEPTH for alternate timing shapes.
Kernel source ported from SGLang 6ed9d88c4c (original 6174152a1f29).
Only add-only is wired into serving, behind SGLANG_R1210_KDANORM_BANKQ=1;
MXFP8-only and add+MXFP8 are measured as explicit low-level candidates.
"""

from __future__ import annotations

import argparse
import json
import os
from types import SimpleNamespace

H = 7168
EPS = 1e-5


def _inputs(torch, device, tokens, depth):
    dtype = torch.bfloat16
    prefix = torch.randn((tokens, H), dtype=dtype, device=device)
    addend = torch.randn_like(prefix)
    bank = torch.randn((tokens, depth + 1, H), dtype=dtype, device=device)
    cw = (torch.randn(H, device=device) / H**0.5).to(dtype)
    ow = (1 + 0.1 * torch.randn(H, device=device)).to(dtype)
    # Include zero, cancellation and tiny BF16 values in the rounded prefix.
    prefix[0, :8] = torch.tensor(
        [0, 1, -1, 1.00390625, 2**-126, -2**-126, 2**-133, -2**-133],
        device=device, dtype=dtype,
    )
    addend[0, :8] = torch.tensor(
        [0, -1, 1, 2**-8, -2**-126, 2**-126, 2**-133, -2**-133],
        device=device, dtype=dtype,
    )
    return prefix, addend, bank, cw, ow


def _errors(torch, got, reference):
    equal = torch.equal(got.view(torch.uint8), reference.view(torch.uint8))
    if equal:
        return dict(bytes_equal=True, max_abs=0.0, max_rel=0.0)
    g, r = got.float(), reference.float()
    error = (g - r).abs()
    return dict(bytes_equal=False, max_abs=error.max().item(),
                max_rel=(error / r.abs().clamp_min(1e-6)).max().item(),
                relative_denominator="max(abs(reference),1e-6)")


def _mx_errors(torch, got, reference):
    q = _errors(torch, got[0], reference[0])
    scale = _errors(torch, got[1], reference[1])
    result = dict(data=q, scales=scale)
    if q["bytes_equal"] and scale["bytes_equal"]:
        result["decoded"] = dict(max_abs=0.0, max_rel=0.0)
        return result

    def decode(pair):
        q, scales = pair
        tokens, hidden = q.shape
        groups = hidden // 32
        row = torch.arange(tokens, device=q.device, dtype=torch.int64)[:, None]
        col = torch.arange(groups, device=q.device, dtype=torch.int64)[None, :]
        offset = ((row // 128) * (128 * groups) + (col // 4) * 512
                  + (row % 32) * 16 + ((row % 128) // 32) * 4 + col % 4)
        exponent = scales[offset].to(torch.int32) - 127
        return torch.ldexp(q.float().reshape(tokens, groups, 32), exponent[:, :, None])

    result["decoded"] = _errors(torch, decode(got), decode(reference))
    return result


def smoke_served_path(torch, device="cuda", tokens=16384, depth=2, write=True):
    """Exercise the same AttnResidual.forward pending-add path the model uses.

    Both switch states run under a temporary wrapper counter. The inactive
    snapshot slot is initialized too, so the entire bank can be byte-compared
    even when ``write=False``; no uninitialized memory enters the comparison.
    """
    import sglang.srt.layers.attn_residual as residual_module

    prefix, addend, bank, cw, ow = _inputs(torch, device, tokens, depth)
    score_proj = SimpleNamespace(weight=cw.unsqueeze(0))
    score_norm = SimpleNamespace(weight=torch.ones_like(cw), variance_epsilon=EPS)
    out_norm = SimpleNamespace(weight=ow, variance_epsilon=EPS)
    # No-weight smoke needs no distributed process group or runtime context.
    def state():
        result = residual_module.AttnResidual(
            prefix, depth + 1, block_residual=bank[:, :depth].contiguous()
        )
        result.block_residual.copy_(bank)
        return result

    served, fused = state(), state()
    enabled_before = residual_module._R1210_KDANORM_BANKQ
    calls = [0]
    from sglang.kernels.ops.attention import attn_res as kernel_module
    original_ext = kernel_module.attn_res_fused_tma_ext

    def counted_ext(*args, **kwargs):
        calls[0] += 1
        return original_ext(*args, **kwargs)

    try:
        kernel_module.attn_res_fused_tma_ext = counted_ext
        residual_module._R1210_KDANORM_BANKQ = False
        before = calls[0]
        reference = served.forward(addend, prefix, score_proj, score_norm, out_norm, write=write)
        off_calls = calls[0] - before
        residual_module._R1210_KDANORM_BANKQ = True
        before = calls[0]
        got = fused.forward(addend, prefix, score_proj, score_norm, out_norm, write=write)
        on_calls = calls[0] - before
    finally:
        residual_module._R1210_KDANORM_BANKQ = enabled_before
        kernel_module.attn_res_fused_tma_ext = original_ext
    torch.cuda.synchronize()
    expected_depth = depth + int(write)
    result = dict(
        kind="served_path_smoke", tokens=tokens, bank_depth=depth,
        write_prefix=write, expected_bank_depth=expected_depth,
        switch="SGLANG_R1210_KDANORM_BANKQ", enabled_at_import=enabled_before,
        off_optimized_calls=off_calls, on_optimized_calls=on_calls,
        ext_calls=calls[0], norm=_errors(torch, got[0], reference[0]),
        prefix=_errors(torch, got[1], reference[1]),
        bank=_errors(torch, fused.block_residual, served.block_residual),
        full_bank_compared=True,
        count_equal=fused.num_valid_blocks == served.num_valid_blocks == expected_depth,
    )
    result["passed"] = (
        off_calls == 0 and on_calls == 1 and result["count_equal"]
        and all(result[k]["bytes_equal"] for k in ("norm", "prefix", "bank"))
    )
    return result


def run_smoke(torch, device="cuda", emit=None):
    """Boundary matrix through the served AttnResidual class in one process.

    Depth eight is the model's last bank depth, so its read is tested without
    creating a ninth snapshot. Depths one/two test both snapshot policies.
    T=129 covers a ragged token count; T=16384 is the formal forward shape.
    """
    records = []
    fixtures = [(tokens, depth, write)
                for tokens in (129, 16384)
                for depth in (1, 2, 8)
                for write in ((False,) if depth == 8 else (False, True))]
    for index, (tokens, depth, write) in enumerate(fixtures):
        seed = 121040 + index
        torch.manual_seed(seed)
        record = smoke_served_path(torch, device, tokens, depth, write)
        record.update(seed=seed, fixture=f"t{tokens}_depth{depth}_{'write' if write else 'read'}")
        records.append(record)
        if emit is not None:
            emit(record)
    return records


def make_cases(torch, device):
    from sglang.kernels.ops.attention.attn_res import (
        attn_res_fused_tma, attn_res_fused_tma_ext,
    )
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    tokens = int(os.environ.get("KDANORM_BANK_TOKENS", "16384"))
    depth = int(os.environ.get("KDANORM_BANK_DEPTH", "2"))
    prefix, addend, bank, cw, ow = _inputs(torch, device, tokens, depth)
    write = os.environ.get("KDANORM_BANK_WRITE", "0") == "1"
    if not write:
        bank = bank[:, :depth].contiguous()  # exact PP stage bank capacity
    vec_bytes = tokens * H * 2
    quant_bytes = tokens * H * (1 + 1 / 32)
    bank_bytes = vec_bytes * (depth + int(write))

    def quant(x):
        return flashinfer_mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)

    def build(mode):
        add = mode != "mx"
        mx = mode != "add"
        # All timed output buffers except the quantizer's result are reused.
        ref_out = torch.empty_like(prefix)
        sum_out = torch.empty_like(prefix) if add else None
        ext_out = torch.empty_like(prefix) if add else None
        bank_ref, bank_ext = bank.clone(), bank.clone()

        def served():
            head = prefix + addend if add else prefix
            attn_res_fused_tma(head, bank_ref, cw, ow, ref_out, depth, EPS, write_prefix=write)
            return head, ref_out, quant(ref_out) if mx else None

        def fused():
            q = attn_res_fused_tma_ext(
                prefix, bank_ext, cw, ow, depth, EPS,
                addend=addend if add else None, sum_out=sum_out, out=ext_out,
                mxfp8=mx, write_prefix=write,
            )
            return sum_out if add else prefix, ext_out, q

        def check():
            reference, got = served(), fused()
            torch.cuda.synchronize()
            result = dict(mode=mode, prefix=_errors(torch, got[0], reference[0]),
                          bank=_errors(torch, bank_ext, bank_ref))
            if add:
                result["norm"] = _errors(torch, got[1], reference[1])
            if mx:
                result["mxfp8"] = _mx_errors(torch, got[2], reference[2])
            exact = result["prefix"]["bytes_equal"] and result["bank"]["bytes_equal"]
            if add:
                exact = exact and result["norm"]["bytes_equal"]
            if mx:
                exact = exact and result["mxfp8"]["data"]["bytes_equal"] and result["mxfp8"]["scales"]["bytes_equal"]
            result["all_bytes_equal"] = exact
            assert exact, result
            return result

        # Baseline: optional add (two reads+store), bank+prefix read, norm store,
        # optional quant norm reread+q/scales write. Ext reuses the summed row.
        baseline_bytes = bank_bytes + 2 * vec_bytes + (3 * vec_bytes if add else 0)
        if mx:
            baseline_bytes += vec_bytes + quant_bytes
        fused_bytes = bank_bytes + vec_bytes + (3 * vec_bytes if add else 0)
        if mx:
            fused_bytes += quant_bytes
        count = 11 if add else 9
        for arm, fn, byte_count in (("served", served, baseline_bytes), ("fused", fused, fused_bytes)):
            yield dict(name=f"bank_{mode}_{arm}", fn=fn, bytes=int(byte_count),
                       layers_stage=count, sol_ms=byte_count / (14.4 * 1e9),
                       shape=[tokens, H, depth],
                       note=f"{mode}, write_prefix={write}; paired same operands; "
                            "add-only serving switch SGLANG_R1210_KDANORM_BANKQ; "
                            "quant modes low-level only; full-model counts vary by boundary.",
                       **({"check": check} if arm == "fused" else {}))

    for mode in ("add", "mx", "add_mx"):
        yield from build(mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=16384)
    parser.add_argument("--bank-depth", type=int, default=2)
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--matrix", action="store_true",
                        help="run T=129/16384, depth=1/2/8, read/write boundary matrix")
    args = parser.parse_args()
    import torch
    torch.manual_seed(1210)
    torch.set_num_threads(4)
    if args.matrix:
        records = run_smoke(torch, emit=lambda record: print(json.dumps(record), flush=True))
    else:
        record = smoke_served_path(torch, tokens=args.tokens, depth=args.bank_depth,
                                   write=not args.no_write)
        print(json.dumps(record), flush=True)
        records = [record]
    passed = all(record["passed"] for record in records)
    print(json.dumps(dict(kind="done", passed=passed, checks=len(records))), flush=True)
    raise SystemExit(0 if passed else 1)
