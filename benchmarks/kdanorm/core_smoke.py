"""One-process register-switch smoke through FlashInferKDAPrefillKernel.extend.

Use the served FI_SM107/SEED_CU_SEQLENS environment. Repeated formal-shape
extends begin from the same nonzero FP32 state in each arm. The actual
FlashInfer resolver is counted, never replaced with a candidate callable.
The served FlashInfer resolver is an uncached adapter to compile(). The
vendored cache remains live so A/B/A proves separate, reusable budget keys.
An additional one-sequence fixture exercises the unmodified decomp route
with the engine switch off/on, including nonzero state and repeated extends.
"""

from __future__ import annotations

import importlib
import json
import os


def _errors(torch, reference, got):
    equal = torch.equal(reference.view(torch.uint8), got.view(torch.uint8))
    if equal:
        return dict(bytes_equal=True, max_abs=0.0, max_rel=0.0)
    a, b = reference.reshape(-1), got.reshape(-1)
    abs_max = rel_max = 0.0
    unequal = nonfinite = 0
    for lo in range(0, a.numel(), 1 << 20):
        x, y = a[lo:lo + (1 << 20)].float(), b[lo:lo + (1 << 20)].float()
        delta = (x - y).abs()
        abs_max = max(abs_max, delta.max().item())
        rel_max = max(rel_max, (delta / x.abs().clamp_min(1e-8)).max().item())
        unequal += int((x != y).sum().item())
        nonfinite += int((~torch.isfinite(y)).sum().item())
    return dict(bytes_equal=False, max_abs=abs_max, max_rel=rel_max,
                relative_denominator_floor=1e-8, unequal=unequal, nonfinite=nonfinite)


def _decomp_fallback(torch, module, original_resolver, resolutions, device, emit):
    from sglang.srt.layers.attention.linear.kernels.kda_flashinfer_prefill import (
        FlashInferKDAPrefillKernel,
    )

    # H96 is the served head count and one sequence routes to decomp on VR200.
    # H32 also covers this fallback when the smoke runs on a smaller GPU.
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    heads, tokens, dim = (96 if sms >= 192 else 32), 256, 128
    generator = torch.Generator(device=device).manual_seed(121052)

    def rand(shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    q, k, v, gate = [rand((1, tokens, heads, dim)) for _ in range(4)]
    beta = rand((1, tokens, heads))
    a_log = torch.zeros(heads, device=device, dtype=torch.float32)
    dt_bias = torch.zeros(heads * dim, device=device, dtype=torch.float32)
    initial = rand((3, heads, dim, dim), torch.float32) * 0.05
    states = initial.clone()
    indices = torch.tensor([1], device=device, dtype=torch.int32)
    starts = torch.tensor([0, tokens], device=device, dtype=torch.int32)
    starts64 = starts.to(torch.int64)
    backend = FlashInferKDAPrefillKernel()
    backend.seed_query_start_loc(starts64, [tokens])
    original_route = module._route_for_workspace
    routes = []

    def counted_route(num_sequences, actual_heads, actual_device, mode):
        route = original_route(num_sequences, actual_heads, actual_device, mode)
        if num_sequences == 1 and actual_heads == heads:
            routes.append(route)
        return route

    references, records = [], []
    try:
        module._route_for_workspace = counted_route
        for phase, flag, budget in (("decomp_served", "0", (160, 136)),
                                    ("decomp_switch_on", "1", (144, 168))):
            os.environ["SGLANG_R1210_KDANORM_CORE"] = flag
            states.copy_(initial)
            before, route_before = len(resolutions), len(routes)
            if emit is not None:
                emit(dict(kind="core_smoke_phase", phase=phase, expected_route="decomp"))
            checks = []
            for repeat in range(2):
                output = backend.extend(
                    q, k, v, gate, beta, ssm_states=states,
                    cache_indices=indices, query_start_loc=starts,
                    query_start_loc_i64=starts64, A_log=a_log, dt_bias=dt_bias,
                    lower_bound=-5.0,
                )
                torch.cuda.synchronize()
                if flag == "0":
                    references.append((output.clone(), states.clone()))
                    checks.append(dict(repeat=repeat, reference=True))
                else:
                    checks.append(dict(repeat=repeat,
                                       output=_errors(torch, references[repeat][0], output),
                                       state=_errors(torch, references[repeat][1], states)))
            actual_routes = routes[route_before:]
            used = resolutions[before:]
            actual_budgets = sorted(set(item[1] for item in used))
            untouched = torch.equal(states[[0, 2]], initial[[0, 2]])
            passed = (actual_routes and set(actual_routes) == {"decomp"}
                      and len(used) >= 2 and actual_budgets == [budget]
                      and module.KDA_CG1_REGS == 136 and untouched)
            if flag == "1":
                passed = passed and all(c["output"]["bytes_equal"] and c["state"]["bytes_equal"] for c in checks)
            record = dict(phase=phase, passed=bool(passed), tokens=tokens, heads=heads,
                          expected_route="decomp", actual_routes=actual_routes,
                          engine_budget=budget, actual_engine_budgets=actual_budgets,
                          chain_compute_registers=module.KDA_CG1_REGS,
                          resolver_calls=len(used), repeated_extends=2,
                          nonzero_initial_state=True, untouched_slots_equal=untouched,
                          checks=checks)
            records.append(record)
            if emit is not None:
                emit(dict(kind="core_smoke", **record))
    finally:
        module._route_for_workspace = original_route
    return records


def run_smoke(torch, device="cuda", emit=None):
    from kda_cases import make_core

    env_name = "SGLANG_R1210_KDANORM_CORE"
    previous = os.environ.get(env_name)
    os.environ[env_name] = "0"
    base = make_core(torch, device)  # real backend initializes the vendored module
    inputs = base["inputs"]
    module = importlib.import_module("flashinfer.kda_kernels.kda_chunked_bt16")
    if "flashinfer_kda_v074" not in module.__file__:
        raise RuntimeError(f"vendored KDA module not loaded: {module.__file__}")
    from flashinfer import kda_prefill_cute
    original_resolver = kda_prefill_cute._get_compiled_cute_dsl_kda
    resolutions = []

    def counted_resolver(**kwargs):
        compiled = original_resolver(**kwargs)
        resolutions.append((id(compiled), tuple(compiled.register_budget)))
        return compiled

    states = inputs["states"]
    saved = states.clone()
    generator = torch.Generator(device=device).manual_seed(121051)
    initial = torch.randn(states.shape, dtype=torch.float32, device=device,
                          generator=generator) * 0.05
    untouched = torch.tensor([0, 2], dtype=torch.int64, device=device)
    references = []
    records = []
    identities = {}
    try:
        kda_prefill_cute._get_compiled_cute_dsl_kda = counted_resolver
        for phase, flag, budget in (("served", "0", (160, 136)),
                                    ("optimized", "1", (144, 168)),
                                    ("served_again", "0", (160, 136))):
            os.environ[env_name] = flag
            states.copy_(initial)
            if emit is not None:
                emit(dict(kind="core_smoke_phase", phase=phase, expected_budget=budget))
            before = len(resolutions)
            checks = []
            for repeat in range(2):
                output = base["fn"]()  # actual served extend, same seeded cu_seqlens
                torch.cuda.synchronize()
                if phase == "served":
                    references.append((output.clone(), states.clone()))
                    checks.append(dict(repeat=repeat, reference=True))
                else:
                    out_error = _errors(torch, references[repeat][0], output)
                    state_error = _errors(torch, references[repeat][1], states)
                    checks.append(dict(repeat=repeat, output=out_error, state=state_error))
            used = resolutions[before:]
            actual = sorted(set(item[1] for item in used))
            ids = set(item[0] for item in used)
            identities[phase] = ids
            unchanged = torch.equal(states[untouched], initial[untouched])
            passed = len(used) >= 2 and actual == [budget] and len(ids) == 1 and unchanged
            if phase != "served":
                passed = passed and all(c["output"]["bytes_equal"] and c["state"]["bytes_equal"] for c in checks)
            record = dict(phase=phase, passed=passed, expected_budget=budget,
                          actual_budgets=actual, resolver_calls=len(used),
                          compiled_identities=sorted(ids), repeated_extends=2,
                          nonzero_initial_state=True, untouched_slots_equal=unchanged,
                          checks=checks)
            records.append(record)
            if emit is not None:
                emit(dict(kind="core_smoke", **record))
        cache_ok = (identities["served"] == identities["served_again"]
                    and identities["served"].isdisjoint(identities["optimized"]))
        cache_record = dict(phase="cache_isolation", passed=cache_ok,
                            resolver_has_cache_clear=hasattr(original_resolver, "cache_clear"),
                            same_budget_reused=identities["served"] == identities["served_again"],
                            different_budgets_distinct=identities["served"].isdisjoint(identities["optimized"]),
                            vendored_cache=module._compile_cached.cache_info()._asdict())
        records.append(cache_record)
        if emit is not None:
            emit(dict(kind="core_smoke", **cache_record))
        records.extend(_decomp_fallback(
            torch, module, original_resolver, resolutions, device, emit))
    finally:
        states.copy_(saved)
        kda_prefill_cute._get_compiled_cute_dsl_kda = original_resolver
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
                          switch="SGLANG_R1210_KDANORM_CORE",
                          entrypoint="FlashInferKDAPrefillKernel.extend",
                          shape="T16384=2x8192,H96,D128,stateFP32,indices1/3")), flush=True)
    records = run_smoke(torch, emit=lambda r: print(json.dumps(r), flush=True))
    passed = all(record["passed"] for record in records)
    print(json.dumps(dict(kind="done", passed=passed, checks=len(records))), flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
