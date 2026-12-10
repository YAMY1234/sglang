"""Final production-switch conv/norm/SiTU/core and capacity-correct bank pairs.

Run ``bench.py --modules final_candidates --reps 3``. Conv, norm and SiTU invoke
the actual served entry points with their default-off switches set for each
arm. The harness captures CUDA graphs after each arm is selected, so later
environment changes cannot alter the timed launches. Core uses eager events
through actual extend; FlashInfer's uncached resolver reaches the budget-keyed
compile cache on every call. No resolver or candidate callable is substituted.

Bank uses bank_candidates' exact low-level pair, with capacity two for the
formal non-writing stage bank. Quant bank modes remain experimental and are
not enabled by the add-only serving switch.
"""

from __future__ import annotations

import os


def _switched(fn, name, value):
    def run():
        previous = os.environ.get(name)
        os.environ[name] = value
        try:
            return fn()
        finally:
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous
    return run


def _errors(torch, got, reference):
    equal = torch.equal(got.view(torch.uint8), reference.view(torch.uint8))
    if equal:
        return dict(bytes_equal=True, max_abs=0.0, max_rel=0.0)
    # Chunk to avoid retaining multi-GB FP32 copies of formal outputs.
    a, b = got.reshape(-1), reference.reshape(-1)
    abs_max = rel_max = 0.0
    mismatch = 0
    for lo in range(0, a.numel(), 1 << 20):
        x, y = a[lo:lo + (1 << 20)].float(), b[lo:lo + (1 << 20)].float()
        delta = (x - y).abs()
        abs_max = max(abs_max, delta.max().item())
        rel_max = max(rel_max, (delta / y.abs().clamp_min(1e-6)).max().item())
        mismatch += int((x != y).sum().item())
    return dict(bytes_equal=False, max_abs=abs_max, max_rel=rel_max,
                relative_denominator_floor=1e-6, mismatched_values=mismatch)


def _pair(torch, base, *, family, switch):
    served = _switched(base["fn"], switch, "0")
    optimized = _switched(base["fn"], switch, "1")

    def check():
        saved = base["inputs"]["states"].clone() if family == "core" else None
        try:
            if saved is not None:
                base["reset"]()
            reference = served()
            if family in ("conv", "core"):
                # Conv's timing fixture starts at its raw input tail; core
                # arms reset outside timing. Smoke covers arbitrary state.
                state_reference = base["inputs"]["states"].clone().contiguous()
            if saved is not None:
                base["reset"]()
            got = optimized()
            torch.cuda.synchronize()
            if family in ("norm", "situ"):
                result = dict(data=_errors(torch, got[0], reference[0]),
                              scales=_errors(torch, got[1], reference[1]))
            else:
                result = dict(output=_errors(torch, got, reference),
                              state=_errors(torch, base["inputs"]["states"].contiguous(),
                                            state_reference))
        finally:
            if saved is not None:
                base["inputs"]["states"].copy_(saved)
        exact = all(value["bytes_equal"] for value in result.values())
        result.update(all_bytes_equal=exact, switch=switch, actual_serving_entrypoint=True)
        assert exact, result
        return result

    for arm, fn in (("served", served), ("optimized", optimized)):
        case = dict(base)
        case.update(name=f"final_{family}_{arm}", fn=fn,
                    switch=switch, switch_value=int(arm == "optimized"),
                    note=base["note"] + "; actual serving switch off/on; " +
                    ("eager events, budget-keyed compile cache selected per call"
                     if family == "core" else "graph captures the selected arm"))
        if arm == "optimized":
            case["check"] = check
            if family == "norm":
                # The optimized norm omits the served kernel's unused FP32
                # rstd output, one value per token and head.
                inputs = base["inputs"]
                heads = inputs["x"].shape[-2]
                tokens = inputs["x"].numel() // (heads * inputs["x"].shape[-1])
                case["bytes"] -= tokens * heads * 4
                case["sol_ms"] = case["bytes"] / (14.4 * 1e9)
                case["note"] += "; unused FP32 rstd store removed from byte/SOL count"
        yield case


def make_cases(torch, device):
    from kda_cases import make_conv, make_core, make_norm
    from bank_candidates import make_cases as bank_cases
    from small_cases import make_cases as small_cases

    yield from _pair(torch, make_conv(torch, device), family="conv",
                     switch="SGLANG_R1210_KDANORM_CONV")
    yield from _pair(torch, make_norm(torch, device), family="norm",
                     switch="SGLANG_R1210_KDANORM_NORM")
    # The first small-case factory is the served SiTU fixture. Do not allocate
    # or compile the unrelated census cases for this final comparison.
    situ = next(small_cases(torch, device))
    if situ["name"] != "shared_situ_mxfp8" or "error" in situ:
        raise RuntimeError(f"unexpected SiTU fixture: {situ}")
    yield from _pair(torch, situ, family="situ",
                     switch="SGLANG_R1210_KDANORM_SITU")
    yield from _pair(torch, make_core(torch, device), family="core",
                     switch="SGLANG_R1210_KDANORM_CORE")
    for case in bank_cases(torch, device):
        case = dict(case)
        case["name"] = "final_" + case["name"]
        yield case
