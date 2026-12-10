"""Compare exact scalar rotated epilogue with main and hoisted-store baselines."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import statistics
import sys


def load(name, filename):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", default="L1")
    parser.add_argument("--policy", choices=("cute", "default", "cs", "cg"), default="cs")
    parser.add_argument("--edge-shapes", default="small,short")
    parser.add_argument("--seconds", type=float, default=1)
    parser.add_argument("--warm", type=float, default=0.5)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("at least three repetitions are required")
    os.environ["IDX_CUTE_BQ"] = "8"
    os.environ["IDX_CUTE_REGS"] = "0"
    os.environ["IDX_HIST_AGG"] = "0"
    os.environ["IDX_PACKED"] = "0"
    os.environ["IDX_SCORE_STORE_POLICY"] = args.policy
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
    hoisted = load("idx_cute_rot_compare_store", "scorer_store_variant.py")
    rotated = load("idx_cute_rot_compare_rot", "scorer_rot_variant.py")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    bench.emit(part="rot_env", gpu=torch.cuda.get_device_name(), sms=sms,
               claim=os.environ.get("GPOOL_CLAIM"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"),
               telemetry=bench.telemetry(), settings=vars(args),
               sources={name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                        for name, module in (("hoisted", hoisted), ("rotated", rotated))})
    # Keep the fixture and every plan alive for the entire lifetime of its
    # captured graph; graph addresses must never outlive their tensor owners.
    fixture, plans, graphs = None, {}, {}
    shapes = list(dict.fromkeys(x for x in args.edge_shapes.split(",")
                              if x and x != args.shape)) + [args.shape]
    all_checks = {}
    for shape in shapes:
        fixture = bench.Fixture(bench.SHAPES[shape])
        starts, ends = fixture.ks.tolist(), fixture.ke.tolist()
        base = fixture.plan
        shared = {field: getattr(base, field) for field in (
            "items", "n_items", "row_base", "row_len", "starts", "logits", "hist")}
        plans = {"baseline": base}
        for arm, module in (("hoist_" + args.policy, hoisted), ("rot_" + args.policy, rotated)):
            plan = module.ScorePlan(starts, ends, "cuda", packed=False)
            for field, tensor in shared.items():
                setattr(plan, field, tensor)
            plans[arm] = plan
        reference = fixture.baseline().sort(1).values
        checks = {}
        for arm, plan in plans.items():
            fixture.plan = plan
            output = fixture.candidate()
            bad = (output.sort(1).values != reference).any(1)
            count = int(bad.sum())
            checks[arm] = dict(mismatch_rows=count, rows=fixture.T,
                               mismatch_row_sample=torch.where(bad)[0][:16].tolist(),
                               overflow_rows=int((fixture.sel.overflow != 0).sum()))
            bench.emit(part="rot_check", shape=shape, arm=arm, **checks[arm])
        all_checks[shape] = checks
        if any(check["mismatch_rows"] for check in checks.values()):
            bench.emit(part="rot_aborted", shape=shape, reason="selected sets differ from served")
            raise SystemExit(1)
        if shape == args.shape and not args.check_only:
            for arm, plan in plans.items():
                fixture.plan = plan
                graphs[arm] = bench.capture(fixture.scorer)
    if args.check_only:
        return
    reads = {arm: [] for arm in graphs}
    for rep in range(args.reps):
        order = list(graphs) if rep % 2 == 0 else list(reversed(graphs))
        for arm in order:
            graph, repeat = graphs[arm]
            bench.time_graph(graph, repeat, args.warm)
            result = bench.time_graph(graph, repeat, args.seconds)
            result["cycles_per_pair_sm"] = result["ms"] * result["clock_mhz"] * 1000 * sms / fixture.pairs
            reads[arm].append(result)
            bench.emit(part="rot_read", shape=args.shape, arm=arm, rep=rep, **result)
    bench.emit(part="rot_summary", shape=args.shape, pairs=fixture.pairs, checks=all_checks,
               arms={arm: dict(median_ms=statistics.median(x["ms"] for x in values),
                               min_ms=min(x["ms"] for x in values),
                               max_ms=max(x["ms"] for x in values),
                               median_cycles=statistics.median(x["cycles_per_pair_sm"] for x in values),
                               clock_mhz=statistics.median(x["clock_mhz"] for x in values),
                               reps=len(values)) for arm, values in reads.items()})


if __name__ == "__main__":
    main()
