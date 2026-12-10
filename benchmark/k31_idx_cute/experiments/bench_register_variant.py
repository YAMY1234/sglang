"""Cluster-only compiler-register-cap sweep against the BQ8 main scorer.

Run beside bench.py, resource_probe.py, and selector_geometry.py:
  python bench_register_variant.py --shape L1 --reps 3

Every plan and compiled graph remains live through the complete sweep. Checks
compare complete selected sets against served before and after timing. Three
or more same-GPU interleaved repetitions report score-only and whole-pipeline
latency. No other GPU task or profiler should overlap this process.
"""

import argparse
import importlib
import importlib.util
import os
import inspect
import re
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selector_geometry import source_metadata, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", default="L1")
    parser.add_argument("--kind", default="random")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=0.6)
    parser.add_argument("--warm", type=float, default=0.2)
    parser.add_argument("--graph-repeats", type=int, default=10)
    parser.add_argument("--selector-threads", type=int, choices=(128, 256, 512), default=128)
    parser.add_argument("--selector-loads", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--module", type=Path,
                        default=Path(__file__).with_name("scorer_register_variant.py"))
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("at least three repetitions are required")
    os.environ.update(IDX_FAST="1", IDX_HIST_AGG="0", IDX_PACKED="0",
                      IDX_CUTE_BQ="8", IDX_CUTE_REGS="0",
                      CUTE_DSL_KEEP_CUBIN="1", CUTE_DSL_KEEP_PTX="1")
    with tempfile.TemporaryDirectory(prefix="idx-cute-scorer-occupancy-") as dump:
        os.environ["CUTE_DSL_DUMP_DIR"] = dump
        import torch
        import cutlass.cute as cute
        import cuda.bindings.driver as driver
        import bench
        import cute_indexer_select_fast as selector
        from resource_probe import resource_attributes

        if args.shape not in bench.SHAPES:
            parser.error("unknown shape: " + args.shape)
        original_compile = cute.compile

        def retaining_compile(*pos, **kwargs):
            if pos and type(pos[0]).__name__ == "IndexerScore":
                options = kwargs.get("options", "")
                if "--keep-cubin" not in options:
                    kwargs["options"] = options + " --keep-cubin"
            return original_compile(*pos, **kwargs)

        cute.compile = retaining_compile
        try:
            import pynvml as nv
            nv.nvmlInit()
            uuid = str(torch.cuda.get_device_properties(0).uuid).replace("GPU-", "")
            handle = next(h for h in (nv.nvmlDeviceGetHandleByIndex(i)
                          for i in range(nv.nvmlDeviceGetCount()))
                          if uuid in str(nv.nvmlDeviceGetUUID(h)))
            bench.nv, bench.nvh = nv, handle
        except Exception as exc:
            bench.nv, bench.nvh = None, None
            bench.emit(part="telemetry_setup", error=str(exc))

        props = torch.cuda.get_device_properties(0)
        torch.cuda.reset_peak_memory_stats()
        fixture = bench.Fixture(bench.SHAPES[args.shape], args.kind)
        fixture.fast_ws.threads, fixture.fast_ws.loads = args.selector_threads, args.selector_loads
        reference = fixture.baseline().sort(1).values
        starts, ends = fixture.ks.tolist(), fixture.ke.tolist()
        baseline_label = "bq8_kv4_q2_c1"
        main_module = importlib.import_module(fixture.plan.__class__.__module__)
        # Retain ALL plans/modules/functions/graphs; captured pointers must
        # never outlive an old fixture.plan that Python has garbage-collected.
        plans = {baseline_label: fixture.plan}
        modules = {baseline_label: main_module}
        configs = {baseline_label: dict(bq=8, kv=4, q=2, cta_mult=1, max_regs=0, min_blocks=0, epi_regs=0, exclusive=True)}
        for label, bq, kv_stages, q_stages, cta_mult, max_regs, min_blocks, epi_regs, exclusive in (
            ("bq4_c2_cap96_exclusive", 4, 2, 1, 2, 96, 2, 0, True),
            ("bq4_c2_cap96_nonexclusive", 4, 2, 1, 2, 96, 2, 0, False),
            ("bq2_c4_cap80_nonexclusive", 2, 1, 1, 4, 80, 4, 0, False),
        ):
            os.environ.update(IDX_OCC_BQ=str(bq), IDX_OCC_KV_STAGES=str(kv_stages),
                              IDX_OCC_Q_STAGES=str(q_stages), IDX_OCC_CTA_MULT=str(cta_mult),
                              IDX_OCC_MAX_REGS=str(max_regs), IDX_OCC_MIN_BLOCKS=str(min_blocks),
                              IDX_OCC_EPI_REGS=str(epi_regs), IDX_OCC_EXCLUSIVE=str(int(exclusive)))
            name = "idx_cute_register_" + label
            spec = importlib.util.spec_from_file_location(name, args.module.resolve())
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            modules[label] = module
            plans[label] = module.ScorePlan(starts, ends, "cuda", packed=False)
            configs[label] = dict(bq=bq, kv=kv_stages, q=q_stages, cta_mult=cta_mult,
                                  max_regs=max_regs, min_blocks=min_blocks, epi_regs=epi_regs, exclusive=exclusive)

        allocation_ranges = []
        for label, plan in plans.items():
            for field in ("items", "n_items", "row_base", "row_len", "starts", "logits", "hist"):
                tensor = getattr(plan, field)
                begin = tensor.data_ptr()
                size = tensor.numel() * tensor.element_size()
                if size:
                    allocation_ranges.append((begin, begin + size, label + "." + field))
        allocation_ranges.sort()
        for previous, current in zip(allocation_ranges, allocation_ranges[1:]):
            if previous[1] > current[0]:
                raise RuntimeError(f"live plan allocations overlap: {previous[2]} and {current[2]}")

        def memory():
            free, total = torch.cuda.mem_get_info()
            return dict(allocated_bytes=torch.cuda.memory_allocated(),
                        reserved_bytes=torch.cuda.memory_reserved(),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        free_bytes=free, total_bytes=total,
                        live_plans=len(plans),
                        live_compact_bytes=sum(p.logits.numel() * 2 for p in plans.values()))

        def check(fn):
            fn()
            bench.map_relative_indices(fixture.sel.out, fixture.rb, fixture.pt, 64, fixture.mapped)
            differs = (fixture.mapped.sort(1).values != reference).any(1)
            bad = torch.where(differs)[0]
            return dict(rows=fixture.T, mismatch_rows=int(bad.numel()),
                        first_bad_rows=bad[:16].tolist(),
                        overflow_rows=int((fixture.sel.overflow != 0).sum()),
                        max_boundary_count=int(fixture.sel.boundary_count.max()))

        settings = {**vars(args), "module": str(args.module.resolve())}
        bench.emit(part="register_variant_env", shape=args.shape,
                   segments=bench.SHAPES[args.shape], rows=fixture.T, pairs=fixture.pairs,
                   gpu=props.name, sms=props.multi_processor_count,
                   claim=os.environ.get("GPOOL_CLAIM"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   settings=settings, configs=configs,
                   allocation_check=dict(nonoverlapping=True, buffers=len(allocation_ranges),
                                         bytes=sum(end - begin for begin, end, _ in allocation_ranges)),
                   sources=dict(main=source_metadata(main_module),
                                register_variant=source_metadata(modules["bq4_c2_cap96_nonexclusive"])),
                   telemetry=bench.telemetry(), memory=memory(),
                   note="All variant allocations are complete before compilation/timing; no GPU overlap is created.")

        from cutlass.experimental import primitives as nvvm
        primitive_sources = {}
        for name in ("tcgen05_alloc", "tcgen05_dealloc", "tcgen05_relinquish_alloc_permit"):
            try:
                fn = getattr(nvvm, name)
                primitive_sources[name] = dict(path=inspect.getfile(fn), source=inspect.getsource(fn)[:12000])
            except Exception as exc:
                primitive_sources[name] = dict(error=str(exc))
        bench.emit(part="register_primitive_sources", sources=primitive_sources)
        graphs, reads, functions, resources, checks = {}, {}, {}, {}, {}
        unsupported = {}
        for label, plan in plans.items():
            module, config = modules[label], configs[label]
            ctas = config["cta_mult"] * props.multi_processor_count
            try:
                compiled = module._compiled(ctas, False, False)
            except Exception as exc:
                if label == baseline_label:
                    raise
                # Every cap/bounds combination is experimental. Keep other
                # supported arms when one compiler configuration rejects.
                unsupported[label] = repr(exc)
                bench.emit(part="register_variant_compile_rejected", variant=label,
                           config=config, error=repr(exc), memory=memory())
                continue

            def score(plan=plan):
                return plan.score(fixture.q, fixture.k, fixture.s, fixture.w)

            def whole(plan=plan, score=score):
                score()
                selector.select_compact_fast(plan.logits, plan.hist, plan.row_len, plan.row_base,
                                             workspace=fixture.fast_ws)
                fixture.recover()
                fixture.finish()
                fixture.repair()

            functions[label] = dict(score=score, whole=whole)
            checks[label] = check(whole)
            if checks[label]["mismatch_rows"]:
                unsupported[label] = "selected sets differ from served"
                bench.emit(part="register_variant_inexact", variant=label, correctness=checks[label])
                continue
            resource = {}
            try:
                cubin = compiled.artifacts.CUBIN
                cubin = Path(cubin).read_bytes() if isinstance(cubin, str) else bytes(cubin)
                resource = dict(cubin_bytes=len(cubin), kernels=resource_attributes(cubin, driver))
            except Exception as exc:
                resource["resource_error"] = str(exc)
            # CUBIN static shared size alone excludes dynamic launch storage.
            # Keep DSL launch metadata separately so actual launch allocation
            # can be inspected; payload estimates below omit padding/metadata.
            try:
                ptx = getattr(compiled.artifacts, "PTX", None)
                if ptx is not None:
                    ptx = ptx if isinstance(ptx, str) else bytes(ptx).decode()
                    resource["ptx_launch_and_alloc"] = [line.strip() for line in ptx.splitlines()
                        if any(x in line for x in (".minnctapersm", ".maxntid", ".reqntid", ".maxnreg", "tcgen05.alloc", "setmaxnreg"))][:24]
            except Exception as exc:
                resource["ptx_inspect_error"] = str(exc)
            resource["dsl_kernel_info"] = repr(getattr(compiled, "kernel_info", None))[:12000]
            resource["shared_payload_bytes_excluding_metadata_alignment"] = (
                config["kv"] * 128 * 128 + config["q"] * config["bq"] * 32 * 128
                + config["bq"] * 2048 * 4)
            resource["tmem_columns_per_cta"] = 2 * config["bq"] * 32
            resource["threads_per_cta"] = 32 * (config["bq"] * 2 + 2)
            resource["requested_grid_ctas"] = ctas
            resource["requested_ctas_per_sm_grid_ratio"] = config["cta_mult"]
            resource["requested_cta_share_payload_bytes_excluding_metadata_alignment"] = (
                config["cta_mult"] * resource["shared_payload_bytes_excluding_metadata_alignment"])
            for kernel in resource.get("kernels", []):
                if "num_regs" in kernel:
                    kernel["registers_per_cta_before_allocation_rounding"] = (
                        kernel["num_regs"] * resource["threads_per_cta"])
                    kernel["requested_cta_share_registers_before_allocation_rounding"] = (
                        config["cta_mult"] * kernel["registers_per_cta_before_allocation_rounding"])
            resource["residency_note"] = (
                "Grid/SM ratio is requested work availability, not measured residency; "
                "register rounding, shared metadata/alignment, TMEM, and hardware limits still apply.")
            resources[label] = resource
            graphs[label] = {arm: bench.capture(fn, args.graph_repeats)
                             for arm, fn in functions[label].items()}
            reads[label] = {arm: [] for arm in functions[label]}
            bench.emit(part="register_variant_prepared", variant=label,
                       config=config, correctness=checks[label], resources=resource, memory=memory())

        alternatives = [label for label in graphs if label != baseline_label]
        for rep in range(args.reps):
            middle = alternatives if rep % 2 == 0 else list(reversed(alternatives))
            for position, label in enumerate([baseline_label, *middle, baseline_label]):
                arms = list(graphs[label])
                if (rep + position) % 2:
                    arms.reverse()
                for arm in arms:
                    graph, repeats = graphs[label][arm]
                    bench.time_graph(graph, repeats, args.warm)
                    result = bench.time_graph(graph, repeats, args.seconds)
                    result["cycles_per_pair_sm"] = (
                        result["ms"] * result["clock_mhz"] * 1000
                        * props.multi_processor_count / fixture.pairs)
                    reads[label][arm].append(result)
                    bench.emit(part="register_variant_read", shape=args.shape, variant=label,
                               arm=arm, rep=rep, position=position, **result)
        for label in graphs:
            bench.emit(part="register_variant_summary", shape=args.shape, variant=label,
                       raw={arm: summary(values) for arm, values in reads[label].items()},
                       correctness_before=checks[label],
                       correctness_after=check(functions[label]["whole"]),
                       config=configs[label], resources=resources[label], memory=memory())
        torch.cuda.synchronize()
        bench.emit(part="register_variant_done", live_plans=len(plans),
                   supported_variants=list(graphs), compile_rejected=unsupported, memory=memory())


if __name__ == "__main__":
    main()
