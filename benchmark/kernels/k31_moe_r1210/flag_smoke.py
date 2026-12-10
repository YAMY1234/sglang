#!/usr/bin/env python3
"""Actual K31PF_F3HO=1 startup and same-process dispatch smoke (no timings).

Run only after the separate Rubin benchmark establishes a useful candidate:
  python3 flag_smoke.py --served-tactics-json /results/served-table.json \
    --capture-dir /path/to/capture-ids --out /results/flag-smoke.jsonl

Startup enables the existing environment flag before importing A4W4. The
first eligible public run must engage the runner and log 'on:'. Subsequent
baseline calls temporarily clear only the installed _f3ho runner after its
pending initialization has been consumed; enabled calls restore that same
runner. Both arms enter the unchanged public a4w4.run function. This is not
an independent process started with the environment flag off.
"""

import argparse
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--served-tactics-json", type=Path)
    p.add_argument("--capture-dir", type=Path)
    p.add_argument("--cases", default="uniform,skewed,cap:L1,cap:L46,cap:L92")
    p.add_argument("--tokens", type=int, default=16384)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--skew-alpha", type=float, default=0.85)
    p.add_argument("--isolate-fc2", action="store_true", help="after normal smoke, compare each of 16 weighted BF16 route contributions separately")
    return p.parse_args()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def as_tuple(value):
    return tuple(as_tuple(v) for v in value) if isinstance(value, list) else value


def main():
    args = parse_args()
    cases = args.cases.split(",")
    max_tokens = args.max_tokens or args.tokens
    if not 12288 <= args.tokens <= max_tokens <= 16384:
        raise ValueError("tokens and max-tokens must be in the existing 12288..16384 eligibility range")
    if args.reps < 3:
        raise ValueError("at least three A/A and A/B comparisons are required")
    if any(c.startswith("cap:") for c in cases) and args.capture_dir is None:
        raise ValueError("captured cases require --capture-dir")
    if os.environ.get("K31PF_A4W4_DIELOC", "") not in ("", "0"):
        raise ValueError("K31PF_A4W4_DIELOC must be unset or 0")
    # Explicit behavior of this script; must precede every SGLang import.
    os.environ["K31PF_F3HO"] = "1"
    os.environ["SGLANG_K31_PREFILL_MOE_A4W4"] = "1"
    os.environ["SGLANG_K31_PREFILL_MOE_CUTE_FC1"] = "1"

    import pynvml as nv
    import torch
    from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_permuted_tokens
    from flashinfer.fused_moe.cute_dsl.tuner import _extract_tactic_params
    from flashinfer.fused_moe.utils import map_to_hybrid_bucket
    from sglang.srt.layers.moe.moe_runner import cutedsl_a4w4_prefill as a4w4

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log = args.out.open("a", buffering=1)

    def emit(**row):
        line = json.dumps(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **row), default=str)
        print(line, flush=True)
        log.write(line + "\n")

    startup_messages = []

    class StartupLog(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if "K31PF_F3HO" in message:
                startup_messages.append(message)
                emit(part="runtime_log", level=record.levelname, message=message)

    handler = StartupLog()
    a4w4.logger.setLevel(logging.INFO)
    a4w4.logger.addHandler(handler)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    prop = torch.cuda.get_device_properties(device)
    nv.nvmlInit()
    uuid = str(prop.uuid).replace("GPU-", "")
    nvh = None
    for index in range(nv.nvmlDeviceGetCount()):
        handle = nv.nvmlDeviceGetHandleByIndex(index)
        value = nv.nvmlDeviceGetUUID(handle)
        value = value.decode() if isinstance(value, bytes) else value
        if value.replace("GPU-", "") == uuid:
            nvh = handle
            break
    if nvh is None:
        raise RuntimeError("No NVML handle matches the CUDA UUID")

    def hardware():
        return dict(clock_mhz=nv.nvmlDeviceGetClockInfo(nvh, nv.NVML_CLOCK_SM),
                    power_w=nv.nvmlDeviceGetPowerUsage(nvh) / 1000,
                    power_limit_w=nv.nvmlDeviceGetPowerManagementLimit(nvh) / 1000)

    emit(part="env", args=vars(args), host=os.uname().nodename, gpu=prop.name,
         uuid=str(prop.uuid), sm_count=prop.multi_processor_count,
         claim=os.environ.get("GPOOL_CLAIM"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"),
         torch=torch.__version__, cuda=torch.version.cuda, **hardware(),
         env={k: v for k, v in os.environ.items() if k.startswith(("K31PF_", "SGLANG_K31_PREFILL_MOE"))},
         files={str(Path(__file__).resolve()): sha256(__file__), a4w4.__file__: sha256(a4w4.__file__)},
         baseline_method="after real flag engagement: save _f3ho, set it to None for baseline, restore for candidate; _f3ho_pending stays 0; env stays 1",
         boundary="prepared routing IDs/weights -> token NVFP4 quant + sort + FC1/activation/quant + FC2/combine; router and latent projections excluded",
         measurement="correctness smoke only; no timing or full-duty claim")
    if a4w4._F3HO != 12288 or a4w4._f3ho is not None or a4w4._f3ho_pending:
        raise RuntimeError("A4W4 did not import in the expected fresh K31PF_F3HO=1 state")

    E, H, I, K = 896, 3584, 3072, 16
    gen = torch.Generator(device=device).manual_seed(args.seed)
    rb = lambda shape, lo=0, hi=256: torch.randint(lo, hi, shape, device=device, dtype=torch.uint8, generator=gen)
    w13, s13 = rb((E, 2 * I, H // 2)), rb((E, 2 * I, H // 32), 118, 128)
    w2, s2 = rb((E, H, I // 2)), rb((E, H, I // 32), 118, 128)
    weights = a4w4.prepare_weights(w13, s13, w2, s2, beta=4.0, lbeta=25.0)
    del w13, s13, w2, s2
    torch.cuda.empty_cache()
    emit(part="weights", source="same generator/order as bench.py: random E2M1 nibbles, UE8M0 scales uniform [118,128)",
         seed=args.seed, beta=4.0, lbeta=25.0,
         shape=dict(experts=E, hidden=H, intermediate=I, top_k=K))

    if args.served_tactics_json:
        raw = json.loads(args.served_tactics_json.read_text())
        if raw.get("base_arm", "served") != "served" or int(raw["max_tokens"]) < max_tokens:
            raise ValueError("replayed table must be a served table covering max-tokens")
        table_max = int(raw["max_tokens"])
        a4w4._table = a4w4._TacticTable(max_tokens=table_max,
                                      tactics={int(k): as_tuple(v) for k, v in raw["tactics"].items()})
        a4w4._tuned_max_tokens = table_max
        a4w4._get_workspace(weights, K)
        # Same post-tuning deferred initialization assignment as ensure_tuned;
        # do not call _f3ho_engage or build a runner directly.
        a4w4._f3ho_pending = max_tokens
        emit(part="table_replay", file=str(args.served_tactics_json), sha256=sha256(args.served_tactics_json),
             pending_method="replay table/workspace then assign _f3ho_pending=max_tokens, matching ensure_tuned epilogue")
    else:
        a4w4.ensure_tuned(weights, top_k=K, max_tokens=max_tokens)
        emit(part="table_autotuned", pending_method="actual ensure_tuned")
    table = a4w4._table
    if not table or any(map_to_hybrid_bucket(T, table.max_tokens) not in table.tactics
                        for T in (args.tokens, max_tokens)):
        raise RuntimeError("served tactic table must cover both smoke and startup selfcheck shapes")
    if a4w4._f3ho_pending != max_tokens:
        raise RuntimeError("startup did not leave the expected deferred F3ho initialization")
    emit(part="table", max_tokens=table.max_tokens, tactics=table.tactics,
         pending=a4w4._f3ho_pending)

    def inputs(case):
        T = args.tokens
        g = torch.Generator(device=device).manual_seed(args.seed + T)
        x = torch.randn(T, H, device=device, dtype=torch.bfloat16, generator=g)
        source = "synthetic"
        if case.startswith("cap:"):
            prefix = args.capture_dir / f"moe-{case.split(':', 1)[1]}-T16384"
            id_file = Path(str(prefix) + ".topk_ids.bin")
            ids = torch.frombuffer(bytearray(id_file.read_bytes()), dtype=torch.int32).reshape(-1, K)
            source_rows = ids.shape[0]
            ids = ids.repeat((T + source_rows - 1) // source_rows, 1)[:T].contiguous().to(device)
            weight_file = Path(str(prefix) + ".topk_weights.bin")
            if weight_file.exists():
                route_w = torch.frombuffer(bytearray(weight_file.read_bytes()), dtype=torch.float32).reshape(-1, K)
                route_w = route_w.repeat((T + source_rows - 1) // source_rows, 1)[:T].contiguous().to(device)
            else:
                route_w = torch.full((T, K), 1.0 / K, device=device, dtype=torch.float32)
            source = dict(ids=str(id_file), ids_sha256=sha256(id_file), source_rows=source_rows,
                          expansion="repeat then prefix" if T > source_rows else "prefix",
                          weights=str(weight_file) if weight_file.exists() else "uniform 1/16",
                          weights_sha256=sha256(weight_file) if weight_file.exists() else None)
        elif case == "uniform":
            ids = torch.rand(T, E, device=device, generator=g).topk(K, dim=1).indices.to(torch.int32)
            route_w = torch.rand(T, K, device=device, dtype=torch.float32, generator=g) + 0.1
            route_w /= route_w.sum(dim=1, keepdim=True)
        elif case == "skewed":
            probs = torch.arange(1, E + 1, device=device, dtype=torch.float32).pow(-args.skew_alpha)
            ids = torch.multinomial(probs.expand(T, E), K, replacement=False, generator=g).to(torch.int32)
            route_w = torch.rand(T, K, device=device, dtype=torch.float32, generator=g) + 0.1
            route_w /= route_w.sum(dim=1, keepdim=True)
            source = f"synthetic distinct weighted sampling, rank^-{args.skew_alpha}"
        else:
            raise ValueError(f"Unknown case {case}")
        counts = torch.bincount(ids.flatten().long(), minlength=E)
        emit(part="input", case=case, tokens=T, input_seed=args.seed + T, source=source,
             touched=int((counts > 0).sum()), max_rows=int(counts.max()), counts=counts.cpu().tolist(),
             distinct_per_token=bool((ids.sort(dim=1).values.diff(dim=1) != 0).all()))
        return x, ids, route_w

    first = inputs(cases[0])
    startup_out = torch.empty(args.tokens, H, device=device, dtype=torch.bfloat16)
    a4w4.run(weights, *first, output=startup_out)
    torch.cuda.synchronize()
    runner = a4w4._f3ho
    if (runner is None or a4w4._f3ho_pending or a4w4._F3HO_STATE["declined"] is not None
            or a4w4._F3HO_STATE["calls"] != 1 or not bool(torch.isfinite(startup_out).all())
            or not any("K31PF_F3HO=1 on:" in message for message in startup_messages)):
        emit(part="startup_failed", state=dict(a4w4._F3HO_STATE), pending=a4w4._f3ho_pending,
             has_runner=runner is not None, messages=startup_messages)
        raise RuntimeError("actual flag startup did not engage successfully; no fallback is accepted")
    emit(part="startup_engaged", state=dict(a4w4._F3HO_STATE), pending=a4w4._f3ho_pending,
         first_case=cases[0], first_output_finite=bool(torch.isfinite(startup_out).all()))
    del startup_out
    adapter_path = Path(__file__).with_name("f3ho_arm.py")
    spec = importlib.util.spec_from_file_location("k31_flag_smoke_f3ho", adapter_path)
    adapter_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter_module)
    from sglang.srt.layers.moe.k31_vendor import f3ho
    adapter = adapter_module.F3hoArm(weights, runner, a4w4, f3ho, a4w4._workspace)
    description = adapter.describe()
    description["integration"] = "actual K31PF_F3HO=1 startup; both arms call a4w4.run; baseline temporarily clears installed _f3ho"
    emit(part="runner", adapter_file=str(adapter_path), adapter_sha256=sha256(adapter_path), **description)

    def served_snapshot():
        tile = _extract_tactic_params(table.tactics[map_to_hybrid_bucket(args.tokens, table.max_tokens)])["tile_size"]
        perm = get_max_num_permuted_tokens(args.tokens, K, E, tile)
        ws, cols = a4w4._workspace, a4w4._fc1_sf_cols(I)
        e2p = ws.expanded_to_permuted[:args.tokens * K].long().clone()
        if int(e2p.min()) < 0 or int(e2p.max()) >= perm:
            raise RuntimeError("served FC1 map outside allocated rows")
        data = ws.fc1[:perm * I // 2].view(perm, I // 2)
        sf = ws.fc1_sf[:perm * cols].view(perm // 128, cols // 4, 32, 4, 4)
        sf = sf.permute(0, 3, 2, 1, 4).reshape(perm, cols)
        return dict(e2p=e2p, data=data[e2p].clone(), sf=sf[e2p].clone())

    def run_and_snapshot(enabled, values, out, snapshot=True):
        if a4w4._f3ho_pending or a4w4._F3HO_STATE["declined"] is not None:
            raise RuntimeError("baseline toggle requires initialization already consumed and no decline")
        a4w4._f3ho = runner if enabled else None
        if snapshot:
            if enabled:
                adapter.fill_sentinel()
            else:
                a4w4._workspace.fc1.fill_(0x5A)
                a4w4._workspace.fc1_sf.fill_(0x5A)
        before = a4w4._F3HO_STATE["calls"]
        a4w4.run(weights, *values, output=out)
        torch.cuda.synchronize()
        if a4w4._F3HO_STATE["calls"] != before + int(enabled):
            raise RuntimeError("actual public run dispatch counter did not match requested arm")
        if not snapshot:
            return None
        return adapter.fc1_snapshot(args.tokens) if enabled else served_snapshot()

    def output_error(out, ref, *, strict_bits=False):
        delta = (out.float() - ref.float()).abs()
        return dict(finite=bool(torch.isfinite(out).all()), ref_finite=bool(torch.isfinite(ref).all()),
                    bitwise=bool(torch.equal(out.view(torch.int16), ref.view(torch.int16))) if strict_bits else bool(torch.equal(out, ref)),
                    max_abs=float(delta.max()),
                    max_rel=float((delta / ref.float().abs().clamp_min(1e-6)).max()),
                    max_rel_denom="abs(ref).clamp_min(1e-6)",
                    rel_l2=float(delta.norm() / ref.float().norm().clamp_min(1e-6)),
                    max_token_rel_l2=float((delta.norm(dim=1) / ref.float().norm(dim=1).clamp_min(1e-6)).max()))

    def compare(out, ref, fc1, ref_fc1):
        mismatch = fc1["data"] != ref_fc1["data"]
        scale_mismatch = fc1["sf"] != ref_fc1["sf"]
        sentinel_rows = int((fc1["data"] == 0x5A).all(dim=1).sum())
        return dict(**output_error(out, ref),
                    fc1_packed_bitwise=not bool(mismatch.any() or scale_mismatch.any()) and sentinel_rows == 0,
                    fc1_value_bytes_diff=int(mismatch.sum()), fc1_scale_bytes_diff=int(scale_mismatch.sum()),
                    fc1_value_rows_diff=int(mismatch.any(dim=1).sum()),
                    fc1_scale_rows_diff=int(scale_mismatch.any(dim=1).sum()), fc1_sentinel_rows=sentinel_rows,
                    fc1_valid_routes=fc1["data"].shape[0],
                    fc1_sort_maps_equal=bool(torch.equal(fc1["e2p"], ref_fc1["e2p"])))

    results = []
    try:
        jobs = [(cases[0], first)] + [(case, inputs(case)) for case in cases[1:]]
        for rep in range(args.reps):
            for case, values in (jobs if rep % 2 == 0 else list(reversed(jobs))):
                ref = torch.empty(args.tokens, H, device=device, dtype=torch.bfloat16)
                ref_fc1 = run_and_snapshot(False, values, ref)
                out = torch.empty_like(ref)
                for enabled in ((False, True) if rep % 2 == 0 else (True, False)):
                    fc1 = run_and_snapshot(enabled, values, out)
                    result = dict(rep=rep, case=case, tokens=args.tokens,
                                  arm="flag_on" if enabled else "runtime_off", comparison="A/B" if enabled else "A/A",
                                  **compare(out, ref, fc1, ref_fc1))
                    results.append(result)
                    emit(part="smoke", **result, **hardware(), runtime_calls=a4w4._F3HO_STATE["calls"])
                    del fc1
                del ref, ref_fc1, out
        checks_passed = all(r["finite"] and r["ref_finite"] and r["fc1_packed_bitwise"] for r in results)
        emit(part="summary", records=len(results), reps=args.reps, cases=cases,
             dispatch_finite_fc1_checks_passed=checks_passed,
             errors={kind: {metric: max(r[metric] for r in results if r["comparison"] == kind)
                            for metric in ("max_abs", "max_rel", "rel_l2", "max_token_rel_l2")}
                     for kind in ("A/A", "A/B")},
             final_output_criterion="report repeated A/A and A/B errors for noise-envelope adjudication; no extra tolerance substituted")
        if args.isolate_fc2:
            emit(part="fc2_isolation_method", columns=K, reps=args.reps,
                 method="all route IDs retained; keep original weight in one top-k column and zero the other 15; unchanged public a4w4.run",
                 observable="weighted BF16 contribution plus zero additions; raw FP32 MMA accumulator is not observed",
                 bitwise_comparison="int16 views of BF16 outputs, including signed-zero bits",
                 precedent="kern-moe3/bench/fc2r/kp_fc2r.py det routing, extended from column0 to all16 columns",
                 acceptance="report strict bitwise failures separately; isolation findings do not change the normal smoke exit criterion")
            isolated = []
            for rep in range(args.reps):
                for case, values in (jobs if rep % 2 == 0 else list(reversed(jobs))):
                    x, ids, route_w = values
                    one_column = torch.zeros_like(route_w)
                    ref = torch.empty(args.tokens, H, device=device, dtype=torch.bfloat16)
                    out = torch.empty_like(ref)
                    for column in (range(K) if rep % 2 == 0 else reversed(range(K))):
                        one_column.zero_()
                        one_column[:, column] = route_w[:, column]
                        selected = (x, ids, one_column)
                        run_and_snapshot(False, selected, ref, snapshot=False)
                        for enabled in ((False, True) if rep % 2 == 0 else (True, False)):
                            run_and_snapshot(enabled, selected, out, snapshot=False)
                            result = dict(rep=rep, case=case, column=column, tokens=args.tokens,
                                          arm="flag_on" if enabled else "runtime_off",
                                          comparison="A/B" if enabled else "A/A", **output_error(out, ref, strict_bits=True))
                            result["strict_bitwise_failure"] = not result["bitwise"]
                            isolated.append(result)
                            emit(part="fc2_isolated", **result, runtime_calls=a4w4._F3HO_STATE["calls"])
                    del ref, out, one_column
            emit(part="fc2_isolation_summary", records=len(isolated), cases=cases, columns=K, reps=args.reps,
                 all_finite=all(r["finite"] and r["ref_finite"] for r in isolated),
                 all_bitwise=all(r["bitwise"] for r in isolated),
                 strict_bitwise_failure_count=sum(r["strict_bitwise_failure"] for r in isolated),
                 strict_bitwise_failure_report=[{k: r[k] for k in ("rep", "case", "column", "comparison", "max_abs", "max_rel")}
                                                for r in isolated if r["strict_bitwise_failure"]],
                 errors={kind: {metric: max(r[metric] for r in isolated if r["comparison"] == kind)
                                for metric in ("max_abs", "max_rel", "rel_l2", "max_token_rel_l2")}
                         for kind in ("A/A", "A/B")},
                 raw_fp32_accumulator_checked=False,
                 interpretation="observes each weighted BF16 contribution with zero additions; does not claim raw FP32 MMA equality or substitute for full-combine error reporting")
    finally:
        # The owned runner is no longer usable after its side stream is closed.
        a4w4._f3ho = None
        adapter.close()
        a4w4.logger.removeHandler(handler)
    emit(part="done", no_gpu_timings=True, checks_passed=checks_passed)
    log.close()
    nv.nvmlShutdown()
    if not checks_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
