"""Check max/doubled-weight and integer-bit-ReLU variants, then time them.

Run under the task's GPU claim beside bench.py, scorer_store_variant.py and
scorer_relu_variant.py. Checks compare exact selected sets, compact keys,
histograms, and small/short full FP32 bits. Finite FP8 Q/K are required.
Optional weight stress modes exercise exact subnormals or item fallback.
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
    parser.add_argument("--shapes", default="small,short,L1")
    parser.add_argument("--scope", choices=("scorer", "pipeline", "both"), default="both")
    parser.add_argument("--kind", choices=("random", "meanheavy", "ties"), default="random")
    parser.add_argument("--weights", choices=("normal", "subnormal", "mixed_extreme"), default="normal")
    parser.add_argument("--seconds", type=float, default=1)
    parser.add_argument("--warm", type=float, default=0.5)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--dump-dir", type=Path, help="optional cluster-only PTX/CUBIN/SASS output")
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("at least three interleaved timing repetitions are required")
    os.environ["IDX_CUTE_BQ"] = "8"
    os.environ["IDX_CUTE_REGS"] = "0"
    os.environ["IDX_HIST_AGG"] = "0"
    os.environ["IDX_PACKED"] = "0"
    os.environ["IDX_SCORE_STORE_POLICY"] = "cs"
    os.environ.setdefault("IDX_FAST", "1")
    if args.dump_dir is not None:
        args.dump_dir.mkdir(parents=True, exist_ok=True)
        (args.dump_dir / "dsl").mkdir(exist_ok=True)
        os.environ.update(CUTE_DSL_KEEP_CUBIN="1", CUTE_DSL_KEEP_PTX="1",
                          CUTE_DSL_DUMP_DIR=str(args.dump_dir / "dsl"))
    import torch
    if args.dump_dir is not None:
        import cutlass.cute as cute
        import cuda.bindings.driver as driver
        from resource_probe import instruction_counts, resource_attributes, run_dump, save_artifacts
        original_compile = cute.compile

        def retaining_compile(*pos, **kwargs):
            if pos and type(pos[0]).__name__ == "IndexerScore":
                options = kwargs.get("options", "")
                if "--keep-cubin" not in options:
                    kwargs["options"] = options + " --keep-cubin"
            return original_compile(*pos, **kwargs)

        cute.compile = retaining_compile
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
    modules = {"hoist_cs": load("idx_cute_relu_compare_cs", "scorer_store_variant.py")}
    for mode in ("max", "bits"):
        os.environ["IDX_SCORE_RELU_IMPL"] = mode
        modules[mode + "_double"] = load("idx_cute_relu_" + mode, "scorer_relu_variant.py")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    bench.emit(part="relu_env", gpu=torch.cuda.get_device_name(), sms=sms,
               claim=os.environ.get("GPOOL_CLAIM"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"),
               telemetry=bench.telemetry(), settings={**vars(args), "dump_dir": str(args.dump_dir) if args.dump_dir else None},
               variant_env={key: value for key, value in os.environ.items() if key.startswith("IDX_")},
               sources={name: dict(path=module.__file__, relu_impl=getattr(module, "RELU_IMPL", "original"), sha256=hashlib.sha256(
                   Path(module.__file__).read_bytes()).hexdigest()) for name, module in modules.items()})
    dumped = set()
    for shape in args.shapes.split(","):
        if shape not in bench.SHAPES:
            parser.error("unknown shape " + shape)
        fixture = bench.Fixture(bench.SHAPES[shape], args.kind)
        if args.weights == "subnormal":
            bits = (torch.arange(fixture.T * 32, device="cuda", dtype=torch.int32) % 0x007FFFFE) + 1
            bits = torch.where((bits & 1) != 0, bits | -0x80000000, bits)
            fixture.w.copy_(bits.view(torch.float32).reshape_as(fixture.w))
        elif args.weights == "mixed_extreme":
            # These finite weights exceed FLT_MAX/2, so one unsafe row forces
            # original arithmetic for its complete BQ8 item. Other items
            # continue through the transformed path.
            fixture.w[0, 0] = torch.finfo(torch.float32).max
            if fixture.T > 8:
                fixture.w[8, 1] = -torch.finfo(torch.float32).max
        starts, ends = fixture.ks.tolist(), fixture.ke.tolist()
        shared = {field: getattr(fixture.plan, field) for field in (
            "items", "n_items", "row_base", "row_len", "starts", "logits", "hist")}
        plans = {}
        for arm, module in modules.items():
            plan = module.ScorePlan(starts, ends, "cuda", packed=False)
            for field, value in shared.items():
                setattr(plan, field, value)
            plans[arm] = plan
        debug = fixture.pairs < 10_000_000
        reference_plan = plans["hoist_cs"]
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
                result["full_score_mismatch_elements"] = int((plan.full.view(torch.int32) != reference_full).sum())
            checks[arm] = result
            bench.emit(part="relu_check", shape=shape, segments=bench.SHAPES[shape],
                       pairs=fixture.pairs, arm=arm, **result)
            if any(value for key, value in result.items() if "mismatch" in key and not isinstance(value, list)):
                bench.emit(part="relu_aborted", shape=shape, arm=arm,
                           reason="selected sets, compact keys, histogram or debug scores differ")
                if result["mismatch_rows"]:
                    bench.emit(part="relu_mismatch_diagnostics", shape=shape, arm=arm, **fixture.check())
                raise SystemExit(1)
            if args.dump_dir is not None and arm not in dumped:
                compiled = modules[arm]._compiled(sms, False, False)
                files, diagnostic = save_artifacts(compiled, args.dump_dir, arm)
                reports = []
                for path in files:
                    if path.suffix == ".cubin":
                        report = dict(cubin=str(path), kernels=resource_attributes(path.read_bytes(), driver))
                        executable = shutil.which("cuobjdump")
                        if executable:
                            sass = path.with_suffix(".sass")
                            report["sass_dump"] = run_dump([executable, "--dump-sass", str(path)], sass)
                            report["static_instructions"] = instruction_counts(sass.read_text(), "sass")
                        reports.append(report)
                bench.emit(part="relu_resources", arm=arm, reports=reports, diagnostic=diagnostic,
                           note="static disassembly only; both safe and fallback branches are present")
                dumped.add(arm)
        del reference_keys, reference_hist, reference_full, reference_sets
        if args.check_only:
            del plans, shared, fixture
            torch.cuda.empty_cache()
            continue
        graphs = {}
        # Keep every plan and the fixture alive while their graphs retain
        # pointers. Sharing output buffers is safe because replay is serial.
        for arm, plan in plans.items():
            fixture.plan = plan
            if args.scope in ("scorer", "both"):
                graphs[arm + "/scorer"] = bench.capture(fixture.scorer)
            if args.scope in ("pipeline", "both"):
                graphs[arm + "/pipeline"] = bench.capture(fixture.candidate)
        if args.scope in ("pipeline", "both"):
            graphs["served/pipeline"] = bench.capture(fixture.baseline)
        reads = {arm: [] for arm in graphs}
        for rep in range(args.reps):
            order = list(graphs) if rep % 2 == 0 else list(reversed(graphs))
            for arm in order:
                graph, repeat = graphs[arm]
                bench.time_graph(graph, repeat, args.warm)
                result = bench.time_graph(graph, repeat, args.seconds)
                result["cycles_per_pair_sm"] = result["ms"] * result["clock_mhz"] * 1000 * sms / fixture.pairs
                reads[arm].append(result)
                bench.emit(part="relu_read", shape=shape, pairs=fixture.pairs, arm=arm, rep=rep, **result)
        bench.emit(part="relu_summary", shape=shape, pairs=fixture.pairs, checks=checks,
                   arms={arm: dict(median_ms=statistics.median(x["ms"] for x in values),
                                   min_ms=min(x["ms"] for x in values),
                                   max_ms=max(x["ms"] for x in values),
                                   median_cycles=statistics.median(x["cycles_per_pair_sm"] for x in values),
                                   clock_mhz=statistics.median(x["clock_mhz"] for x in values),
                                   reps=len(values)) for arm, values in reads.items()})
        del graphs, plans, shared, fixture
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
