#!/usr/bin/env python3
"""One-GPU K3.1 routed-expert bench of cutedsl_a4w4_prefill.run.

Example (inside the served container, with the worktree on PYTHONPATH):
  python3 bench.py --out /results/time.jsonl --tokens 8192,16384,32768
  ncu --profile-from-start off --cache-control none --clock-control none ... \
    python3 bench.py --mode profile --tokens 16384 --cases uniform --out /results/profile.jsonl

The full-duty CUDA-event/NVML window is adapted from moe4/bench/km4.py.
Captured routes can be supplied using kern-prefill/m3-real/capture-ids.
No full-model weights or GPU compile artifacts are written by this script.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import threading
import time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("time", "profile", "smoke"), default="time")
    p.add_argument("--out", required=True, help="JSONL result file")
    p.add_argument("--tokens", default="8192,16384,32768")
    p.add_argument("--cases", default="uniform,skewed", help="uniform,skewed,cap:L1,cap:L46,cap:L92")
    p.add_argument("--capture-dir", type=Path)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--warm", type=float, default=2.0)
    p.add_argument("--win", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--skew-alpha", type=float, default=0.85)
    p.add_argument("--max-tokens", type=int, help="tune at this max; default max(--tokens)")
    p.add_argument("--tactics-json", type=Path, help="optional bucket->tactic mapping for an override arm")
    p.add_argument("--tactic-index", type=int, help="index in installed tuner.ALL_RUBIN_MOE_TACTICS; adds tacticN arm")
    p.add_argument("--skip-tune", action="store_true", help="requires --tactic-index; measure only the explicit tactic")
    p.add_argument("--served-tactics-json", type=Path, help="replay a saved served table instead of autotuning")
    p.add_argument("--table-out", type=Path, help="save the base tactic table for a separate profiler process")
    p.add_argument("--arms", help="served or served,override; default includes override when supplied")
    p.add_argument("--variants", default="served", help="comma-separated variants.py set_variant names")
    p.add_argument("--backends", default="served", help="served,trtllm,cutlass,dieloc,bucket")
    p.add_argument("--autotune-backends", action="store_true")
    return p.parse_args()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    args = parse_args()
    tokens = [int(v) for v in args.tokens.split(",")]
    cases = args.cases.split(",")
    if min(tokens) <= 0 or args.win <= 0 or args.warm < 0:
        raise ValueError("tokens/window must be positive and warm must be nonnegative")
    if args.mode == "time" and args.reps < 3:
        raise ValueError("time mode requires at least three repetitions")
    if any(c.startswith("cap:") for c in cases) and args.capture_dir is None:
        raise ValueError("captured cases require --capture-dir")
    max_tokens = args.max_tokens or max(tokens)
    if max_tokens < max(tokens):
        raise ValueError("--max-tokens cannot be below a measured token count")
    if args.skip_tune and args.tactic_index is None:
        raise ValueError("--skip-tune requires --tactic-index")

    # The requested baseline is the ordinary served A4W4 path. Refuse a conflicting
    # inherited configuration instead of silently measuring a different runner.
    for key in ("K31PF_F3HO", "K31PF_A4W4_DIELOC"):
        if os.environ.get(key, "") not in ("", "0"):
            raise ValueError(f"{key} must be unset or 0 for this baseline")
    os.environ.setdefault("SGLANG_K31_PREFILL_MOE_A4W4", "1")
    os.environ.setdefault("SGLANG_K31_PREFILL_MOE_CUTE_FC1", "1")

    import msgspec
    import pynvml as nv
    import torch
    from sglang.srt.layers.moe.moe_runner import cutedsl_a4w4_prefill as a4w4

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    log = open(args.out, "a", buffering=1)

    def emit(**kw):
        line = json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **kw}, default=str)
        print(line, flush=True)
        log.write(line + "\n")

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    prop = torch.cuda.get_device_properties(device)
    nv.nvmlInit()
    uuid = str(prop.uuid).replace("GPU-", "")
    nvh, nvi = None, None
    for i in range(nv.nvmlDeviceGetCount()):
        handle = nv.nvmlDeviceGetHandleByIndex(i)
        value = nv.nvmlDeviceGetUUID(handle)
        value = value.decode() if isinstance(value, bytes) else value
        if uuid == value.replace("GPU-", ""):
            nvh, nvi = handle, i
            break
    if nvh is None:
        raise RuntimeError(f"No NVML handle matches CUDA UUID {prop.uuid}")

    def reasons():
        return nv.nvmlDeviceGetCurrentClocksThrottleReasons(nvh)

    power_limit = nv.nvmlDeviceGetPowerManagementLimit(nvh) / 1000
    emit(part="env", args=vars(args), host=os.uname().nodename, gpu=prop.name,
         uuid=str(prop.uuid), nvml_index=nvi, sm_count=prop.multi_processor_count,
         claim=os.environ.get("GPOOL_CLAIM"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"),
         torch=torch.__version__, cuda=torch.version.cuda, power_limit_w=power_limit,
         env={k: v for k, v in os.environ.items() if k.startswith(("K31PF_", "SGLANG_K31_PREFILL_MOE"))},
         files={str(Path(__file__).resolve()): sha256(__file__), a4w4.__file__: sha256(a4w4.__file__)})

    E, H, I, K = 896, 3584, 3072, 16
    gen = torch.Generator(device=device).manual_seed(args.seed)
    rb = lambda shape, lo=0, hi=256: torch.randint(lo, hi, shape, device=device, dtype=torch.uint8, generator=gen)
    t0 = time.monotonic()
    w13 = rb((E, 2 * I, H // 2))
    s13 = rb((E, 2 * I, H // 32), 118, 128)
    w2 = rb((E, H, I // 2))
    s2 = rb((E, H, I // 32), 118, 128)
    weights = a4w4.prepare_weights(w13, s13, w2, s2, beta=4.0, lbeta=25.0)
    import importlib
    backend_names = args.backends.split(",")
    backend_modules, backend_weights = {}, {}
    for name in backend_names:
        if name != "served":
            mod = importlib.import_module(name + "_arm")
            emit(part="backend_prepare", backend=name, file=mod.__file__, sha256=sha256(mod.__file__))
            backend_modules[name] = mod
            prepared = mod.prepare_raw(w13, s13, w2, s2, weights)
            backend_weights[name] = weights if prepared is None else prepared
            emit(part="backend_prepared", backend=name)
    del w13, s13, w2, s2
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    emit(part="weights", source="synthetic E2M1 nibbles; UE8M0 scales uniform [118,128)",
         seed=args.seed, beta=4.0, lbeta=25.0, load_s=time.monotonic() - t0,
         shape=dict(experts=E, hidden=H, intermediate=I, top_k=K),
         tensors={n: dict(shape=list(getattr(weights, n).shape), dtype=str(getattr(weights, n).dtype),
                          bytes=getattr(weights, n).nbytes)
                  for n in ("w13", "w13_sf", "w2", "w2_sf", "w1_alpha", "w2_alpha")})

    emit(part="tune_start", max_tokens=max_tokens, skipped=args.skip_tune or bool(args.served_tactics_json))
    t0 = time.monotonic()
    def as_tuple(value):
        return tuple(as_tuple(v) for v in value) if isinstance(value, list) else value

    explicit_tactic = None
    if args.tactic_index is not None:
        from flashinfer.fused_moe.cute_dsl.tuner import ALL_RUBIN_MOE_TACTICS
        explicit_tactic = ALL_RUBIN_MOE_TACTICS[args.tactic_index]
        emit(part="explicit_tactic", index=args.tactic_index, tactic=explicit_tactic,
             tactic_count=len(ALL_RUBIN_MOE_TACTICS))
    if args.served_tactics_json:
        if args.skip_tune:
            raise ValueError("--served-tactics-json and --skip-tune are mutually exclusive")
        raw = json.loads(args.served_tactics_json.read_text())
        if raw.get("base_arm", "served") != "served":
            raise ValueError("--served-tactics-json must come from a served baseline, not an explicit forced tactic")
        table_max = int(raw["max_tokens"])
        if table_max < max(tokens):
            raise ValueError("saved served table max_tokens is below measured tokens")
        a4w4._table = a4w4._TacticTable(max_tokens=table_max,
                                      tactics={int(k): as_tuple(v) for k, v in raw["tactics"].items()})
        a4w4._tuned_max_tokens = table_max
        a4w4._get_workspace(weights, K)
        base_name = "served"
        emit(part="table_replay", file=str(args.served_tactics_json), sha256=sha256(args.served_tactics_json))
    elif args.skip_tune:
        from flashinfer.fused_moe.utils import map_to_hybrid_bucket
        keys = {map_to_hybrid_bucket(T, max_tokens) for T in tokens}
        base_name = f"tactic{args.tactic_index}"
        a4w4._table = a4w4._TacticTable(max_tokens=max_tokens, tactics={k: explicit_tactic for k in keys})
        a4w4._tuned_max_tokens = max_tokens
        a4w4._get_workspace(weights, K)
    else:
        a4w4.ensure_tuned(weights, top_k=K, max_tokens=max_tokens)
        torch.cuda.synchronize()
        base_name = "served"
    if a4w4._table is None or not a4w4._table.tactics:
        raise RuntimeError("No tactic table was initialized")
    base_table = a4w4._table
    for name, mod in backend_modules.items():
        if hasattr(mod, "setup"):
            emit(part="backend_setup", backend=name, result=mod.setup(backend_weights[name]))
    if args.table_out:
        args.table_out.parent.mkdir(parents=True, exist_ok=True)
        args.table_out.write_text(json.dumps(dict(max_tokens=base_table.max_tokens,
                                                tactics=base_table.tactics, base_arm=base_name,
                                                source_module=a4w4.__file__, module_sha256=sha256(a4w4.__file__)), indent=2) + "\n")
        emit(part="table_saved", file=str(args.table_out), sha256=sha256(args.table_out))
    tables = {base_name: base_table}
    if explicit_tactic is not None and not args.skip_tune:
        tables[f"tactic{args.tactic_index}"] = msgspec.structs.replace(
            base_table, tactics={k: explicit_tactic for k in base_table.tactics})

    if args.tactics_json:
        raw = json.loads(args.tactics_json.read_text())
        raw = raw.get("tactics", raw)
        tactics = {**base_table.tactics, **{int(k): as_tuple(v) for k, v in raw.items()}}
        tables["override"] = msgspec.structs.replace(base_table, tactics=tactics)
    if len(tables) > 1:
        # The largest tile across all arms must fit the shared workspace.
        all_tactics = {i: t for i, t in enumerate(t for table in tables.values() for t in table.tactics.values())}
        a4w4._workspace = None
        a4w4._table = msgspec.structs.replace(base_table, tactics=all_tactics)
        a4w4._get_workspace(weights, K)
        a4w4._table = base_table
    arms = args.arms.split(",") if args.arms else list(tables)
    if any(a not in tables for a in arms):
        raise ValueError(f"arms must be among {list(tables)}")
    emit(part="tuned", tune_s=time.monotonic() - t0,
         tables={name: dict(max_tokens=t.max_tokens, tactics=t.tactics) for name, t in tables.items()},
         workspace_bytes=sum(getattr(a4w4._workspace, f).nbytes for f in a4w4._Workspace.__struct_fields__))
    variant_names = args.variants.split(",")
    set_variant = lambda name: None
    variant_path = Path(__file__).with_name("variants.py")
    if variant_path.exists():
        spec = importlib.util.spec_from_file_location("k31_moe_r1210_variants", variant_path)
        variant_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(variant_module)
        set_variant = variant_module.set_variant
        set_variant("served")
        emit(part="variants", names=variant_names, file=str(variant_path), sha256=sha256(variant_path))
    elif variant_names != ["served"]:
        raise ValueError("non-served variants require variants.py beside bench.py")
    run_arms = [(a, v, a if v == "served" else (v if a == "served" else f"{a}:{v}"))
                for a in arms for v in variant_names]
    if args.backends != "served":
        run_arms = [(base_name, "served", name) for name in backend_names]
        # Bracket every one-candidate timing cell by served A/B/A windows.
        if args.mode == "time" and backend_names[0] == "served" and len(backend_names) > 1:
            run_arms.append(run_arms[0])

    def inputs(case, T):
        g = torch.Generator(device=device).manual_seed(args.seed + T)
        x = torch.randn(T, H, device=device, dtype=torch.bfloat16, generator=g)
        source = "synthetic"
        if case.startswith("cap:"):
            layer = case.split(":", 1)[1]
            prefix = args.capture_dir / f"moe-{layer}-T16384"
            id_file = Path(str(prefix) + ".topk_ids.bin")
            ids = torch.frombuffer(bytearray(id_file.read_bytes()), dtype=torch.int32).reshape(-1, K)
            source_rows = ids.shape[0]
            # A 32K case repeats the exact 16K capture; label this expansion explicitly.
            repeats = (T + source_rows - 1) // source_rows
            ids = ids.repeat(repeats, 1)[:T].contiguous().to(device)
            weight_file = Path(str(prefix) + ".topk_weights.bin")
            if weight_file.exists():
                route_w = torch.frombuffer(bytearray(weight_file.read_bytes()), dtype=torch.float32).reshape(-1, K)
                route_w = route_w.repeat(repeats, 1)[:T].contiguous().to(device)
            else:
                route_w = torch.full((T, K), 1.0 / K, device=device, dtype=torch.float32)
            source = dict(ids=str(id_file), ids_sha256=sha256(id_file), source_rows=source_rows,
                          expansion="repeat then prefix" if T > source_rows else "prefix",
                          weights=str(weight_file) if weight_file.exists() else "uniform 1/16")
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
        emit(part="input", case=case, tokens=T, source=source, input_seed=args.seed + T,
             touched=int((counts > 0).sum()), min_rows=int(counts.min()), max_rows=int(counts.max()),
             mean_rows=float(counts.float().mean()), counts=counts.cpu().tolist(),
             distinct_per_token=bool((ids.sort(dim=1).values.diff(dim=1) != 0).all()),
             routing_weight_sum_min=float(route_w.sum(dim=1).min()),
             routing_weight_sum_max=float(route_w.sum(dim=1).max()))
        return x, ids, route_w

    class Poll(threading.Thread):
        def __init__(self):
            super().__init__(daemon=True)
            self.rows = []
            self.on = True

        def run(self):
            while self.on:
                self.rows.append((time.time(), nv.nvmlDeviceGetTotalEnergyConsumption(nvh),
                                  nv.nvmlDeviceGetClockInfo(nvh, nv.NVML_CLOCK_SM),
                                  nv.nvmlDeviceGetPowerUsage(nvh), reasons()))
                time.sleep(0.01)

        def stop(self):
            self.on = False
            self.join()
            return self.rows

    def window(fn):
        inflight = []

        def step(events=None):
            begin = torch.cuda.Event(enable_timing=True) if events is not None else None
            if begin is not None:
                begin.record()
            fn()
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            if events is not None:
                events.append((begin, end))
            inflight.append(end)
            if len(inflight) > 2:
                inflight.pop(0).synchronize()

        tw = time.monotonic()
        while time.monotonic() - tw < args.warm:
            step()
        poll = Poll()
        poll.start()
        events = []
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        t0, e0 = time.time(), nv.nvmlDeviceGetTotalEnergyConsumption(nvh)
        while time.time() - t0 < args.win:
            step(events)
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        torch.cuda.synchronize()
        t1, e1 = time.time(), nv.nvmlDeviceGetTotalEnergyConsumption(nvh)
        rows = [r for r in poll.stop() if t0 <= r[0] <= t1]
        per = sorted(a.elapsed_time(b) for a, b in events)
        clocks = sorted(r[2] for r in rows)
        power = sorted(r[3] / 1000 for r in rows)
        points, last = [], None
        for row in rows:
            if last is not None and row[1] != last:
                points.append(row[:2])
            last = row[1]
        slope = None
        if len(points) >= 5:
            mt, me = statistics.mean(p[0] for p in points), statistics.mean(p[1] for p in points)
            slope = sum((t - mt) * (e - me) for t, e in points) / sum((t - mt) ** 2 for t, _ in points) / 1000
        unit = start.elapsed_time(end) / len(per)
        return dict(calls=len(per), win_s=t1 - t0, unit_ms=unit,
                    event_ms_median=statistics.median(per), event_ms_min=per[0], event_ms_max=per[-1],
                    event_ms_p10=per[len(per) // 10], event_ms_p90=per[9 * len(per) // 10],
                    event_ms_mean=statistics.mean(per), clock_mhz_median=statistics.median(clocks),
                    clock_mhz_p10=clocks[len(clocks) // 10], clock_mhz_p90=clocks[9 * len(clocks) // 10],
                    power_w_median=statistics.median(power), power_w_regression=slope,
                    energy_j_per_call=(e1 - e0) / 1000 / len(per),
                    cap_share=sum(bool(r[4] & 0x4) for r in rows) / len(rows),
                    throttle_reasons=sorted({hex(r[4]) for r in rows}), polls=len(rows))

    def error(out, ref):
        delta = (out.float() - ref.float()).abs()
        abs_ref = ref.float().abs()
        rel = delta / abs_ref.clamp_min(1e-6)
        row_rel = delta.norm(dim=1) / ref.float().norm(dim=1).clamp_min(1e-6)
        return dict(bitwise=bool(torch.equal(out, ref)), finite=bool(torch.isfinite(out).all()),
                    ref_finite=bool(torch.isfinite(ref).all()),
                    max_abs=float(delta.max()), max_rel=float(rel.max()),
                    max_rel_denom="abs(ref).clamp_min(1e-6)", max_token_rel_l2=float(row_rel.max()),
                    rel_l2=float(delta.norm() / ref.float().norm().clamp_min(1e-6)))

    def fill_fc1_sentinel():
        a4w4._workspace.fc1.fill_(0x5A)
        a4w4._workspace.fc1_sf.fill_(0x5A)

    def fc1_snapshot(T):
        """Packed values/scales in expanded (token, top-k) order, excluding pads.

        Reuses the validated layout from kern-prefill/m3-real/bin/kp_m2.py
        fc1_snapshot and kern-moe3/bench/quad/km3q.py unswz. A scale byte's
        offset is mT*Kt*512 + kT*512 + (r%32)*16 + ((r//32)%4)*4 + c%4.
        """
        from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_permuted_tokens
        from flashinfer.fused_moe.cute_dsl.tuner import _extract_tactic_params
        from flashinfer.fused_moe.utils import map_to_hybrid_bucket
        table = a4w4._table
        tactic = table.tactics[map_to_hybrid_bucket(T, table.max_tokens)]
        tile = _extract_tactic_params(tactic)["tile_size"]
        perm = get_max_num_permuted_tokens(T, K, E, tile)
        cols = a4w4._fc1_sf_cols(I)
        ws = a4w4._workspace
        e2p = ws.expanded_to_permuted[: T * K].long().clone()
        if int(e2p.min()) < 0 or int(e2p.max()) >= perm:
            raise RuntimeError("FC1 expanded-to-permuted map is outside its buffer")
        data = ws.fc1[: perm * I // 2].view(perm, I // 2)
        sf = ws.fc1_sf[: perm * cols].view(perm // 128, cols // 4, 32, 4, 4)
        sf = sf.permute(0, 3, 2, 1, 4).reshape(perm, cols)
        return dict(e2p=e2p, data=data[e2p].clone(), sf=sf[e2p].clone(),
                    padded_rows=int(ws.total_padded.item()))

    def compare_fc1(out, ref):
        values_diff = out["data"] != ref["data"]
        scales_diff = out["sf"] != ref["sf"]
        n_values = int(values_diff.sum())
        n_scales = int(scales_diff.sum())
        sentinel_rows = int((out["data"] == 0x5A).all(dim=1).sum())
        return dict(fc1_packed_bitwise=n_values == 0 and n_scales == 0 and sentinel_rows == 0,
                    fc1_value_bytes_diff=n_values, fc1_scale_bytes_diff=n_scales,
                    fc1_value_rows_diff=int(values_diff.any(dim=1).sum()),
                    fc1_scale_rows_diff=int(scales_diff.any(dim=1).sum()),
                    fc1_sentinel_rows=sentinel_rows, fc1_valid_routes=out["data"].shape[0],
                    fc1_sort_maps_equal=bool(torch.equal(out["e2p"], ref["e2p"])),
                    fc1_padded_rows=[ref["padded_rows"], out["padded_rows"]])

    # Inputs live across repetitions; arms and cases alternate order each pass.
    jobs = []
    for T in tokens:
        for case in cases:
            x, ids, route_w = inputs(case, T)
            out = torch.empty(T, H, device=device, dtype=torch.bfloat16)
            jobs.append((T, case, x, ids, route_w, out))
    measurements = []
    if args.autotune_backends:
        from flashinfer.autotuner import autotune
        T, case, x, ids, route_w, out = jobs[0]
        for name, mod in backend_modules.items():
            if name in ("dieloc", "bucket"):
                continue
            emit(part="backend_tune_start", backend=name, case=case)
            cache_path = Path(str(args.out) + f".{name}.tactics.json")
            with autotune(tune_mode=True, cache=str(cache_path), tuning_buckets=(T,)):
                mod.run(backend_weights[name], x, ids, route_w, output=out)
            torch.cuda.synchronize()
            emit(part="backend_tune_done", backend=name, case=case,
                 cache_file=str(cache_path),
                 cache_sha256=sha256(cache_path) if cache_path.exists() else None)
    passes = args.reps if args.mode in ("time", "smoke") else 1
    for rep in range(passes):
        ordered_jobs = jobs if rep % 2 == 0 else list(reversed(jobs))
        ordered_arms = run_arms if rep % 2 == 0 else list(reversed(run_arms))
        for T, case, x, ids, route_w, out in ordered_jobs:
            if args.mode == "smoke":
                a4w4._table = base_table
                set_variant("served")
                ref = torch.empty_like(out)
                fill_fc1_sentinel()
                a4w4.run(weights, x, ids, route_w, output=ref)
                torch.cuda.synchronize()
                ref_fc1 = fc1_snapshot(T)
            for tactic_arm, variant, arm in ordered_arms:
                a4w4._table = tables[tactic_arm]
                set_variant(variant)

                def fn():
                    if arm in backend_modules:
                        return backend_modules[arm].run(backend_weights[arm], x, ids, route_w, output=out)
                    return a4w4.run(weights, x, ids, route_w, output=out)

                if args.mode == "smoke":
                    fill_fc1_sentinel()
                    if arm in backend_modules and hasattr(backend_modules[arm], "fill_fc1_sentinel"):
                        backend_modules[arm].fill_fc1_sentinel()
                fn()
                torch.cuda.synchronize()
                if args.mode == "time":
                    emit(part="window_start", rep=rep, arm=arm, variant=variant, tactic_arm=tactic_arm, case=case, tokens=T)
                    result = window(fn)
                    measurements.append(dict(rep=rep, arm=arm, case=case, tokens=T, **result))
                    emit(part="window", **measurements[-1])
                elif args.mode == "profile":
                    tw = time.monotonic()
                    while time.monotonic() - tw < args.warm:
                        fn()
                        torch.cuda.synchronize()
                    emit(part="profile_start", arm=arm, case=case, tokens=T,
                         clock_mhz=nv.nvmlDeviceGetClockInfo(nvh, nv.NVML_CLOCK_SM),
                         power_w=nv.nvmlDeviceGetPowerUsage(nvh) / 1000)
                    torch.cuda.nvtx.range_push(f"moe:{arm}:{case}:T{T}")
                    torch.cuda.cudart().cudaProfilerStart()
                    fn()
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
                    torch.cuda.nvtx.range_pop()
                    emit(part="profile_done", arm=arm, case=case, tokens=T,
                         note="profiled call; profiler durations are not timing measurements")
                else:
                    if arm in backend_modules:
                        mod = backend_modules[arm]
                        if hasattr(mod, "fc1_snapshot"):
                            fc1_check = compare_fc1(mod.fc1_snapshot(backend_weights[arm], ids), ref_fc1)
                        else:
                            fc1_check = dict(fc1_packed_bitwise=None, fc1_check="backend does not expose packed intermediate")
                    else:
                        fc1_check = compare_fc1(fc1_snapshot(T), ref_fc1)
                    emit(part="smoke", arm=arm, case=case, tokens=T,
                         rep=rep,
                         reference=f"{base_name} same-process call", **error(out, ref),
                         **fc1_check)
    if args.mode == "time":
        for rep in range(args.reps):
            for T, case, x, ids, route_w, out in jobs:
                a4w4._table = base_table
                ref = torch.empty_like(out)
                a4w4.run(weights, x, ids, route_w, output=ref)
                torch.cuda.synchronize()
                ref_fc1 = fc1_snapshot(T)
                for _, _, arm in dict.fromkeys(run_arms):
                    fill_fc1_sentinel()
                    if arm in backend_modules:
                        mod = backend_modules[arm]
                        if hasattr(mod, "fill_fc1_sentinel"):
                            mod.fill_fc1_sentinel()
                        mod.run(backend_weights[arm], x, ids, route_w, output=out)
                        torch.cuda.synchronize()
                        if hasattr(mod, "fc1_snapshot"):
                            fc1_check = compare_fc1(mod.fc1_snapshot(backend_weights[arm], ids), ref_fc1)
                        else:
                            fc1_check = dict(fc1_packed_bitwise=None, fc1_check="backend does not expose packed intermediate")
                    else:
                        a4w4.run(weights, x, ids, route_w, output=out)
                        torch.cuda.synchronize()
                        fc1_check = compare_fc1(fc1_snapshot(T), ref_fc1)
                    emit(part="post_smoke", arm=arm, case=case, tokens=T, rep=rep,
                         **error(out, ref), **fc1_check)
                del ref, ref_fc1
    for T in tokens:
        for case in cases:
            for _, _, arm in dict.fromkeys(run_arms):
                values = [r["unit_ms"] for r in measurements if (r["tokens"], r["case"], r["arm"]) == (T, case, arm)]
                if values:
                    emit(part="summary", tokens=T, case=case, arm=arm, reps=len(values),
                         layer_ms_median=statistics.median(values), layer_ms_min=min(values),
                         layer_ms_max=max(values), layer_ms_spread=max(values) - min(values),
                         us_per_token=statistics.median(values) * 1000 / T,
                         pp_stage_11_layers_ms_estimate=11 * statistics.median(values),
                         pp_stage_12_layers_ms_estimate=12 * statistics.median(values))
    emit(part="done", mode=args.mode)
    log.close()
    nv.nvmlShutdown()


if __name__ == "__main__":
    main()
