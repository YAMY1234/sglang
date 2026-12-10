"""Quarter-safe TMEM mappings: exact scores/sets, then interleaved scorer timings.

Run on the existing task GPU claim. Small/short compare full FP32 bit patterns,
compact scores, histograms and served top-2048 sets. All graph owners stay alive.
--dump-dir saves PTX/CUBIN/SASS on the cluster only and reports actual resources.
"""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import statistics
import sys
import shutil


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
    parser.add_argument("--edge-shapes", default="small,short")
    parser.add_argument("--arms", default="baseline,hoist_cs,qmajor_x32,fourlane16,fourlane24")
    parser.add_argument("--kind", choices=("random", "meanheavy", "ties"), default="random")
    parser.add_argument("--seconds", type=float, default=1)
    parser.add_argument("--warm", type=float, default=0.5)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--dump-dir", type=Path)
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("at least three repetitions are required")
    os.environ.update(IDX_CUTE_BQ="8", IDX_CUTE_REGS="0", IDX_HIST_AGG="0",
                      IDX_PACKED="0", IDX_SCORE_STORE_POLICY="cs")
    os.environ.setdefault("IDX_FAST", "1")
    if args.dump_dir is not None:
        args.dump_dir.mkdir(parents=True, exist_ok=True)
        (args.dump_dir / "dsl").mkdir(exist_ok=True)
        os.environ.update(CUTE_DSL_KEEP_CUBIN="1", CUTE_DSL_KEEP_PTX="1",
                          CUTE_DSL_DUMP_DIR=str(args.dump_dir / "dsl"))
    import torch
    import cutlass.cute as cute
    original_compile = cute.compile

    def retaining_compile(*pos, **kwargs):
        if pos and type(pos[0]).__name__ == "IndexerScore":
            options = kwargs.get("options", "")
            if "--keep-cubin" not in options:
                kwargs["options"] = options + " --keep-cubin"
        return original_compile(*pos, **kwargs)

    cute.compile = retaining_compile
    import bench
    from resource_probe import resource_attributes, instruction_counts, save_artifacts, run_dump
    import cuda.bindings.driver as driver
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
    selected = args.arms.split(",")
    valid = ("baseline", "hoist_cs", "qmajor_x32", "fourlane16", "fourlane24")
    if any(arm not in valid for arm in selected):
        parser.error("unknown arm; choose from " + ",".join(valid))
    modules = {"baseline": sys.modules[bench.ScorePlan.__module__]}
    if "hoist_cs" in selected:
        modules["hoist_cs"] = load("idx_chain_store", "scorer_store_variant.py")
    if "qmajor_x32" in selected:
        modules["qmajor_x32"] = load("idx_chain_qmajor", "scorer_qmajor_variant.py")
    for warps in (16, 24):
        if f"fourlane{warps}" in selected:
            os.environ["IDX_CHAIN_EPI_WARPS"] = str(warps)
            os.environ["IDX_CHAIN_MAX_REGS"] = "0" if warps == 16 else "72"
            modules[f"fourlane{warps}"] = load(f"idx_chain_fourlane_{warps}", "scorer_fourlane_variant.py")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    bench.emit(part="fourlane_env", gpu=torch.cuda.get_device_name(), sms=sms,
               claim=os.environ.get("GPOOL_CLAIM"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"),
               telemetry=bench.telemetry(),
               settings={**vars(args), "dump_dir": str(args.dump_dir) if args.dump_dir else None},
               sources={arm: dict(path=module.__file__, sha256=hashlib.sha256(
                   Path(module.__file__).read_bytes()).hexdigest(),
                   threads=module.THREADS, epi_warps=getattr(module, "EPI_WARPS", 16),
                   max_regs=getattr(module, "MAX_REGS", 0)) for arm, module in modules.items()})
    shapes = list(dict.fromkeys(x for x in args.edge_shapes.split(",")
                              if x and x != args.shape)) + [args.shape]
    all_checks, dumped = {}, set()
    fixture, plans, graphs = None, {}, {}
    for shape in shapes:
        fixture = bench.Fixture(bench.SHAPES[shape], args.kind)
        starts, ends = fixture.ks.tolist(), fixture.ke.tolist()
        reference_plan = fixture.plan
        shared = {field: getattr(reference_plan, field) for field in (
            "items", "n_items", "row_base", "row_len", "starts", "logits", "hist")}
        plans = {}
        for arm in selected:
            plan = reference_plan if arm == "baseline" else modules[arm].ScorePlan(starts, ends, "cuda", packed=False)
            for field, tensor in shared.items():
                setattr(plan, field, tensor)
            plans[arm] = plan
        debug = fixture.pairs < 10_000_000
        reference_plan.score(fixture.q, fixture.k, fixture.s, fixture.w, debug=debug)
        reference_keys = reference_plan.logits.clone()
        reference_hist = reference_plan.hist.clone()
        reference_full = reference_plan.full.view(torch.int32).clone() if debug else None
        reference_sets = fixture.baseline().sort(1).values
        checks = {}
        for arm, plan in plans.items():
            fixture.plan = plan
            plan.logits.fill_(-12345)
            plan.hist.fill_(-12345)
            output = fixture.candidate()
            bad = (output.sort(1).values != reference_sets).any(1)
            result = dict(rows=fixture.T, mismatch_rows=int(bad.sum()),
                          mismatch_row_sample=torch.where(bad)[0][:16].tolist(),
                          compact_mismatch_elements=int((plan.logits != reference_keys).sum()),
                          histogram_mismatch_elements=int((plan.hist != reference_hist).sum()),
                          overflow_rows=int((fixture.sel.overflow != 0).sum()))
            if debug:
                plan.score(fixture.q, fixture.k, fixture.s, fixture.w, debug=True)
                bits = plan.full.view(torch.int32)
                bad_bits = bits != reference_full
                result["full_score_mismatch_elements"] = int(bad_bits.sum())
                samples = torch.where(bad_bits)[0][:8]
                result["full_score_mismatch_sample"] = [dict(position=int(pos),
                    expected_bits=int(reference_full[pos]), actual_bits=int(bits[pos])) for pos in samples]
            checks[arm] = result
            bench.emit(part="fourlane_check", shape=shape, segments=bench.SHAPES[shape],
                       pairs=fixture.pairs, arm=arm, **result)
            if any(value for key, value in result.items() if "mismatch" in key and not isinstance(value, list)):
                bench.emit(part="fourlane_aborted", shape=shape, arm=arm,
                           reason="selected sets, compact scores, histogram or FP32 bits differ")
                raise SystemExit(1)
            if arm not in dumped:
                compiled = modules[arm]._compiled(sms, False, False)
                cubin = compiled.artifacts.CUBIN
                cubin = Path(cubin).read_bytes() if isinstance(cubin, str) else bytes(cubin)
                reports = dict(kernels=resource_attributes(cubin, driver))
                if args.dump_dir is not None:
                    files, diagnostic = save_artifacts(compiled, args.dump_dir, arm)
                    reports.update(files=[str(path) for path in files], diagnostic=diagnostic)
                    for path in files:
                        if path.suffix == ".cubin" and shutil.which("cuobjdump"):
                            sass = path.with_suffix(".sass")
                            reports["sass_dump"] = run_dump([shutil.which("cuobjdump"), "--dump-sass", str(path)], sass)
                            reports["static_instructions"] = instruction_counts(sass.read_text(), "sass")
                bench.emit(part="fourlane_resources", arm=arm, **reports)
                dumped.add(arm)
        all_checks[shape] = checks
        del reference_keys, reference_hist, reference_full, reference_sets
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
            bench.emit(part="fourlane_read", shape=args.shape, pairs=fixture.pairs, arm=arm, rep=rep, **result)
    bench.emit(part="fourlane_summary", shape=args.shape, pairs=fixture.pairs, checks=all_checks,
               arms={arm: dict(median_ms=statistics.median(x["ms"] for x in values),
                               min_ms=min(x["ms"] for x in values),
                               max_ms=max(x["ms"] for x in values),
                               median_cycles=statistics.median(x["cycles_per_pair_sm"] for x in values),
                               clock_mhz=statistics.median(x["clock_mhz"] for x in values),
                               reps=len(values)) for arm, values in reads.items()})


if __name__ == "__main__":
    main()
