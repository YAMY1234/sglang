#!/usr/bin/env python3
"""L1 synchronized eager host-plus-GPU diagnostic, not a full-duty benchmark.

Run only in the serving image on an allocated Rubin GPU. Five calls per arm per
repetition include Python dispatch and completion synchronization. Input/cache
preparation and compilation are excluded; fresh-call arms reuse the same plan.
"""

import argparse
import hashlib
import importlib
from pathlib import Path
import statistics
import sys
import time


ITERATIONS = 5
LABEL = "eager host-plus-GPU diagnostic; not full-duty kernel timing"


def source(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang-python", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="JSONL evidence")
    parser.add_argument("--cluster", default="rhea")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1209)
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("--reps must be at least 3")
    python_root = args.sglang_python.resolve()
    tree = python_root.parent
    sys.path.insert(0, str(python_root))
    sys.path.insert(0, str(tree / "benchmark/indexer_vport"))

    import torch
    import bench_common
    import bench_vport
    from bench_common import Call, ClockSampler, Reporter, SHAPES, device_meta
    from bench_vport import synthetic

    adapter = importlib.import_module("sglang.kernels.ops.attention.dsa.indexer_vport")
    record = importlib.import_module("sglang.kernels.ops.attention.dsa._indexer_vport.indexer")
    record_fp8 = importlib.import_module("sglang.kernels.ops.attention.dsa._indexer_vport.indexer_fp8")
    fast_plan = importlib.import_module("sglang.kernels.ops.attention.dsa._indexer_vport.plan")
    served = importlib.import_module("sglang.kernels.ops.attention.dsa.fused_indexer_topk")
    for module in (adapter, record, record_fp8, fast_plan, served):
        Path(module.__file__).resolve().relative_to(python_root)
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) != (10, 7):
        raise RuntimeError("This diagnostic requires Rubin SM107")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)

    report = Reporter(args.out)
    sources = {name: source(module.__file__) for name, module in (
        ("adapter", adapter), ("record", record), ("record_fp8", record_fp8),
        ("fast_plan", fast_plan), ("served", served),
        ("bench_common", bench_common), ("bench_vport", bench_vport),
    )}
    sources["diagnostic"] = source(__file__)
    sources["served_cuh"] = source(python_root / "sglang/kernels/jit/csrc/dsa/fused_indexer_topk.cuh")
    report.emit("meta", label=LABEL, cluster=args.cluster, **device_meta(torch),
                reps=args.reps, iterations_per_arm=ITERATIONS, seed=args.seed,
                source=sources, served_selection={"select2": True, "sample_stride": 16, "rank": 192},
                timing="perf_counter; synchronize immediately before and after every call; no CUDA graphs",
                exclusions=["input generation", "page-store materialization", "compilation", "served projection/quantization"],
                fresh_call="construct from prepared attributes, run total(), reuse VPortPlan; no prepare_bench inside timing",
                plan_construction="complete VPortPlan with publish and recovery SelectivePlans; no score/select",
                clock_note="sampled asynchronously; a short arm may contain zero clock samples")
    measurements = []
    try:
        segs = SHAPES["L1"]
        inp, info = synthetic(torch, "L1", segs, "random", args.seed)
        v1 = adapter.prepare_bench(inp, segs=segs, mode="vport1")
        # Both modes share one authoritative page store and geometry. Preparation
        # is outside all warmup/timed regions; no whole-input copy occurs below.
        v2 = adapter.VPort2Call(v1.plan, inp["q"], inp["w32"], v1.k, v1.scale,
                               v1.rb, v1.pt, v1.key_pt)
        served_call = Call(torch, served, inp, "fused_indexer_topk", served=True)

        def fresh_v1():
            call = adapter.VPortCall(v1.plan, v1.q_bf16, v1.w_raw, v1.weight_scale,
                                     v1.k, v1.scale, v1.rb, v1.pt, v1.page_size,
                                     paged=v1.paged, key_page_table=v1.key_pt)
            return call.total()

        def fresh_v2():
            call = adapter.VPort2Call(v2.plan, v2.q, v2.w32, v2.k, v2.scale,
                                      v2.rb, v2.pt, v2.key_pt)
            return call.total()

        def fresh_plan():
            return adapter.VPortPlan(v1.plan.seq_lens, v1.plan.extend_lens, v1.q_bf16.device)

        candidate_arms = [
            ("v1_cached_total", v1.total), ("v1_fresh_call_total", fresh_v1),
            ("v2_cached_total", v2.total), ("v2_fresh_call_total", fresh_v2),
            ("plan_construction", fresh_plan),
        ]
        report.emit("shape", **info, seq_lens=v1.plan.seq_lens,
                    extend_lens=v1.plan.extend_lens, recovery_groups=len(v1.plan.recs),
                    selective_plan_class=f"{type(v1.plan.sp).__module__}.{type(v1.plan.sp).__name__}",
                    v1_raw_weight_dtype=str(v1.w_raw.dtype), v2_weight_dtype=str(v2.w32.dtype))
        for name, fn in [("served", served_call)] + candidate_arms:
            for _ in range(ITERATIONS):
                result = fn()
                torch.cuda.synchronize()
                del result
            report.emit("warmed", arm=name, calls=ITERATIONS)

        with ClockSampler(torch) as sampler:
            experiment_start = time.monotonic()
            for rep in range(args.reps):
                # Served brackets every repetition; reverse candidate order on
                # alternating repetitions to expose order/clock drift.
                middle = candidate_arms if rep % 2 == 0 else list(reversed(candidate_arms))
                arms = [("served_before", served_call)] + middle + [("served_after", served_call)]
                for arm, fn in arms:
                    start = time.monotonic()
                    times = []
                    for _ in range(ITERATIONS):
                        torch.cuda.synchronize()
                        before = time.perf_counter()
                        result = fn()
                        torch.cuda.synchronize()
                        times.append((time.perf_counter() - before) * 1000)
                        del result
                    end = time.monotonic()
                    row = dict(rep=rep, arm=arm, wall_ms=statistics.mean(times),
                               iteration_median_ms=statistics.median(times),
                               iteration_min_ms=min(times), iteration_max_ms=max(times),
                               iteration_ms=times, **sampler.between(start, end))
                    measurements.append(row)
                    report.emit("timing", label=LABEL, **row)
            experiment_end = time.monotonic()
        for arm in dict.fromkeys(row["arm"] for row in measurements):
            values = [row["wall_ms"] for row in measurements if row["arm"] == arm]
            report.emit("summary", arm=arm, reps=len(values), iterations_per_rep=ITERATIONS,
                        median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values),
                        spread_ms=max(values) - min(values), rep_mean_ms=values, label=LABEL)
        report.emit("done", status="DONE", label=LABEL,
                    experiment_clock=sampler.between(experiment_start, experiment_end))
    except Exception as exc:
        report.emit("error", status="FAILED", error=repr(exc), label=LABEL)
        raise
    finally:
        report.close()


if __name__ == "__main__":
    main()
