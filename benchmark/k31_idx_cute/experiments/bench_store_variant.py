"""Exact selected-set check, then interleaved scorer timings for store variants.

Run remotely beside bench.py and scorer_store_variant.py. No profiling is used.
"""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import statistics
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", default="L1")
    parser.add_argument("--policies", default="cute,default,cs,cg")
    parser.add_argument("--seconds", type=float, default=1)
    parser.add_argument("--warm", type=float, default=0.5)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    policies = args.policies.split(",")
    if any(policy not in ("cute", "default", "cs", "cg") for policy in policies):
        parser.error("policies must be drawn from cute,default,cs,cg")
    if args.reps < 3:
        parser.error("at least three repetitions are required")
    os.environ["IDX_CUTE_BQ"] = "8"
    os.environ["IDX_CUTE_REGS"] = "0"
    os.environ["IDX_HIST_AGG"] = "0"
    os.environ["IDX_PACKED"] = "0"
    import torch
    import bench
    try:
        import pynvml as nv
        nv.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(0).uuid).replace("GPU-", "")
        bench.nvh = next(h for h in (nv.nvmlDeviceGetHandleByIndex(i)
                         for i in range(nv.nvmlDeviceGetCount()))
                         if uuid in str(nv.nvmlDeviceGetUUID(h)))
        bench.nv = nv
    except Exception:
        bench.nv, bench.nvh = None, None
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    source = Path(__file__).with_name("scorer_store_variant.py")
    modules = {}
    for policy in policies:
        os.environ["IDX_SCORE_STORE_POLICY"] = policy
        name = "idx_cute_store_" + policy
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules[policy] = module
    fixture = bench.Fixture(bench.SHAPES[args.shape])
    starts, ends = fixture.ks.tolist(), fixture.ke.tolist()
    baseline_plan = fixture.plan
    shared = {field: getattr(baseline_plan, field) for field in (
        "items", "n_items", "row_base", "row_len", "starts", "logits", "hist")}
    plans = {"baseline": baseline_plan}
    for policy, module in modules.items():
        plan = module.ScorePlan(starts, ends, "cuda", packed=False)
        for field, tensor in shared.items():
            setattr(plan, field, tensor)
        plans["hoist_" + policy] = plan
    bench.emit(part="store_env", shape=args.shape, segs=bench.SHAPES[args.shape],
               gpu=torch.cuda.get_device_name(), sms=sms, pairs=fixture.pairs, rows=fixture.T,
               claim=os.environ.get("GPOOL_CLAIM"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"),
               telemetry=bench.telemetry(), settings=vars(args),
               variant_source=str(source), variant_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               packed=False, hist_agg=0, bq=8)
    reference = fixture.baseline().sort(1).values
    graphs, reads, correctness = {}, {}, {}
    for arm, plan in plans.items():
        fixture.plan = plan
        output = fixture.candidate()
        bad = (output.sort(1).values != reference).any(1)
        count = int(bad.sum())
        correctness[arm] = dict(mismatch_rows=count, rows=fixture.T,
                                mismatch_row_sample=torch.where(bad)[0][:16].tolist(),
                                overflow_rows=int((fixture.sel.overflow != 0).sum()))
        bench.emit(part="store_check", arm=arm, shape=args.shape, **correctness[arm])
        if count:
            # Preserve useful failure details and do not time an inexact arm.
            bench.emit(part="store_skipped", arm=arm, reason="selected sets differ from served")
            continue
        if not args.check_only:
            graphs[arm] = bench.capture(fixture.scorer)
            reads[arm] = []
    if args.check_only:
        return
    for rep in range(args.reps):
        order = list(graphs) if rep % 2 == 0 else list(reversed(graphs))
        for arm in order:
            graph, repeat = graphs[arm]
            bench.time_graph(graph, repeat, args.warm)
            result = bench.time_graph(graph, repeat, args.seconds)
            result["cycles_per_pair_sm"] = result["ms"] * result["clock_mhz"] * 1000 * sms / fixture.pairs
            reads[arm].append(result)
            bench.emit(part="store_read", arm=arm, shape=args.shape, rep=rep, **result)
    bench.emit(part="store_summary", shape=args.shape, pairs=fixture.pairs,
               correctness=correctness,
               arms={arm: dict(median_ms=statistics.median(x["ms"] for x in values),
                               min_ms=min(x["ms"] for x in values),
                               max_ms=max(x["ms"] for x in values),
                               median_cycles=statistics.median(x["cycles_per_pair_sm"] for x in values),
                               clock_mhz=statistics.median(x["clock_mhz"] for x in values),
                               reps=len(values)) for arm, values in reads.items()})


if __name__ == "__main__":
    main()
