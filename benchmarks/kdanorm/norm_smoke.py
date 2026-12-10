"""One-process smoke through the served gated-norm entry point, switch off/on.

This tests rms_norm_sigmoid_gated_mxfp8 used by the K31PF_NORMQ model helper;
it does not instantiate the full model. A temporary symbol wrapper counts
actual optimized launches without adding production counters or synchronization.
"""

from __future__ import annotations

import json
import os


def run_smoke(torch, device="cuda", emit=None):
    from sglang.kernels.ops.attention.fla import fused_norm_gate, kdanorm_norm

    env_name = "SGLANG_R1210_KDANORM_NORM"
    previous = os.environ.get(env_name)
    original = kdanorm_norm.rms_norm_sigmoid_gated_mxfp8
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    kdanorm_norm.rms_norm_sigmoid_gated_mxfp8 = counted
    records = []
    fixtures = [
        ("formal_strided", 16384, 96, True, True),
        ("threshold_contiguous", 512, 96, False, True),
        ("padded_eligible", 513, 96, True, True),
        ("small_padded_fallback_strided", 129, 96, True, False),
        ("small_padded_fallback_contiguous", 129, 96, False, False),
        ("other_heads_fallback", 512, 32, False, False),
    ]
    try:
        for i, (name, tokens, heads, strided, expect_optimized) in enumerate(fixtures):
            seed = 121030 + i
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            dim, width = 128, heads * 128
            x = torch.randn((1, tokens, heads, dim), dtype=torch.bfloat16,
                            device=device, generator=gen)
            if strided:
                qkvg = torch.randn((tokens, 4 * width), dtype=torch.bfloat16,
                                  device=device, generator=gen)
                gate = qkvg[:, 3 * width:].view(tokens, heads, dim)
            else:
                gate = torch.randn((tokens, heads, dim), dtype=torch.bfloat16,
                                   device=device, generator=gen)
            weight = torch.randn((dim,), dtype=torch.bfloat16, device=device, generator=gen)
            os.environ[env_name] = "0"
            before = calls
            ref_q, ref_sf = fused_norm_gate.rms_norm_sigmoid_gated_mxfp8(x, gate, weight, 1e-5)
            off_calls = calls - before
            os.environ[env_name] = "1"
            before = calls
            q, sf = fused_norm_gate.rms_norm_sigmoid_gated_mxfp8(x, gate, weight, 1e-5)
            on_calls = calls - before
            torch.cuda.synchronize()
            q_mismatch = int((q.view(torch.uint8) != ref_q.view(torch.uint8)).sum().item())
            sf_mismatch = int((sf != ref_sf).sum().item())
            shape_equal = q.shape == ref_q.shape and sf.shape == ref_sf.shape
            dispatch_ok = off_calls == 0 and on_calls == int(expect_optimized)
            record = dict(fixture=name, seed=seed, tokens=tokens, heads=heads, dim=dim,
                          gate_stride=list(gate.stride()), q_shape=list(q.shape),
                          sf_shape=list(sf.shape), expected_optimized=expect_optimized,
                          off_optimized_calls=off_calls, on_optimized_calls=on_calls,
                          q_mismatch=q_mismatch, scale_mismatch=sf_mismatch,
                          scale_padding_compared=True, shape_equal=shape_equal,
                          passed=shape_equal and dispatch_ok and q_mismatch == sf_mismatch == 0)
            records.append(record)
            if emit is not None:
                emit(record)
    finally:
        kdanorm_norm.rms_norm_sigmoid_gated_mxfp8 = original
        if previous is None:
            os.environ.pop(env_name, None)
        else:
            os.environ[env_name] = previous
    return records


def main():
    import torch
    torch.set_num_threads(4)
    print(json.dumps(dict(kind="environment", gpu=torch.cuda.get_device_name(),
                          cc=torch.cuda.get_device_capability(), claim=os.environ.get("GPOOL_CLAIM"),
                          entrypoint="sglang.kernels.ops.attention.fla.fused_norm_gate.rms_norm_sigmoid_gated_mxfp8",
                          switch="SGLANG_R1210_KDANORM_NORM")), flush=True)
    records = run_smoke(torch, emit=lambda r: print(json.dumps(dict(kind="norm_smoke", **r)), flush=True))
    passed = all(record["passed"] for record in records)
    print(json.dumps(dict(kind="done", passed=passed, checks=len(records))), flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
