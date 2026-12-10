"""Cluster-only A/B of original versus row-persistent dense selection.

Run beside bench.py, selector_geometry.py, and resource_probe.py:
  python selector_persistent.py --shape L1 --geometries 128x8,128x4,256x8 --reps 3

Static scorer inputs, complete recovered-set checks against served, interleaved
A/B/A timings, and compiler resource attributes. No profiler is attached.
"""

import argparse
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selector_geometry import paired_dense, source_metadata, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", default="L1")
    parser.add_argument("--kind", default="random")
    parser.add_argument("--geometries", default="128x8,128x4,256x8")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=0.4)
    parser.add_argument("--warm", type=float, default=0.15)
    parser.add_argument("--graph-repeats", type=int, default=10)
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("at least three repetitions are required")
    geometries = []
    for value in args.geometries.split(","):
        try:
            threads, loads = map(int, value.lower().split("x"))
        except ValueError:
            parser.error("geometries must be comma-separated THREADSxLOADS")
        if threads not in (128, 256, 512) or loads not in (1, 2, 4, 8):
            parser.error("threads must be 128/256/512; loads must be 1/2/4/8")
        if (threads, loads) not in geometries:
            geometries.append((threads, loads))
    os.environ.update(IDX_FAST="1", IDX_HIST_AGG="0", IDX_PACKED="0",
                      IDX_CUTE_BQ="8", IDX_CUTE_REGS="0",
                      CUTE_DSL_KEEP_CUBIN="1", CUTE_DSL_KEEP_PTX="1")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    with tempfile.TemporaryDirectory(prefix="idx-cute-selector-persistent-") as dump:
        os.environ["CUTE_DSL_DUMP_DIR"] = dump
        import torch
        import triton
        import cutlass.cute as cute
        import cuda.bindings.driver as driver
        import bench
        import cute_indexer_select_fast as original
        import cute_indexer_select_persistent as masked
        from resource_probe import resource_attributes

        if args.shape not in bench.SHAPES:
            parser.error("unknown shape: " + args.shape)
        original_compile = cute.compile

        def retaining_compile(*pos, **kwargs):
            if pos and isinstance(pos[0], (original.CoarseStream, masked.CoarseStream)):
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
        fixture.scorer()
        reference = fixture.baseline().sort(1).values
        ws, state = fixture.fast_ws, fixture.sel
        rows, topk = state.out.shape
        cap = ws.coarse_candidates.shape[1]

        def memory():
            return dict(allocated_bytes=torch.cuda.memory_allocated(),
                        reserved_bytes=torch.cuda.memory_reserved(),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved())

        def initialize():
            original._initialize_fast[(rows,)](
                fixture.plan.row_len, state.out, state.above_count, state.boundary_count,
                state.threshold16, state.overflow, ws.coarse_count,
                K=topk, OUTPUT_BLOCK=triton.next_power_of_2(topk), num_warps=4)

        def check(fn):
            fn()
            bench.map_relative_indices(state.out, fixture.rb, fixture.pt, 64, fixture.mapped)
            differs = (fixture.mapped.sort(1).values != reference).any(1)
            bad = torch.where(differs)[0]
            return dict(rows=rows, mismatch_rows=int(bad.numel()),
                        first_bad_rows=bad[:16].tolist(),
                        overflow_rows=int((state.overflow != 0).sum()),
                        max_coarse_count=int(ws.coarse_count.max()),
                        max_boundary_count=int(state.boundary_count.max()))

        bench.emit(part="selector_persistent_env", shape=args.shape,
                   segments=bench.SHAPES[args.shape], rows=rows, pairs=fixture.pairs,
                   gpu=props.name, sms=props.multi_processor_count,
                   claim=os.environ.get("GPOOL_CLAIM"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   settings=vars(args),
                   scorer=dict(bq=8, packed=False, hist_agg=0),
                   sources=dict(original=source_metadata(original), persistent=source_metadata(masked)),
                   telemetry=bench.telemetry(), memory=memory())

        graphs, reads, resources, checks, exact_fns = {}, {}, {}, {}, {}
        configurations = [((threads, loads), variant, module)
                          for threads, loads in geometries
                          for variant, module in (("original", original), ("persistent", masked))]
        for (threads, loads), variant, module in configurations:
            geometry = f"{threads}x{loads}"
            label = geometry + "/" + variant
            ws.threads, ws.loads = threads, loads
            chunks = max(1, triton.cdiv(ws.max_row_len, threads * loads * 8))
            kernel = module._compiled_stream(topk, cap, chunks, threads, loads)

            def compact(module=module):
                return module.select_compact_fast(
                    fixture.plan.logits, fixture.plan.hist, fixture.plan.row_len,
                    fixture.plan.row_base, workspace=ws)

            def exact(compact=compact):
                compact()
                fixture.recover()
                fixture.finish()
                fixture.repair()

            def dense(kernel=kernel):
                kernel(fixture.plan.logits, fixture.plan.row_base, fixture.plan.row_len,
                       state.coarse_threshold, state.out, state.above_count,
                       ws.coarse_candidates, ws.coarse_count,
                       torch.cuda.current_stream(fixture.plan.logits.device).cuda_stream)

            def init_dense(dense=dense):
                initialize()
                dense()

            exact_fns[label] = exact
            checks[label] = check(exact)
            resource = {}
            try:
                cubin = kernel.artifacts.CUBIN
                cubin = Path(cubin).read_bytes() if isinstance(cubin, str) else bytes(cubin)
                resource = dict(cubin_bytes=len(cubin), kernels=resource_attributes(cubin, driver))
            except Exception as exc:
                resource["resource_error"] = str(exc)
            resources[label] = resource
            arms = dict(init=initialize, init_dense=init_dense,
                        compact_selector=compact, exact_selection=exact)
            graphs[label] = {name: bench.capture(fn, args.graph_repeats) for name, fn in arms.items()}
            reads[label] = {name: [] for name in arms}
            bench.emit(part="selector_persistent_prepared", variant=variant,
                       geometry=geometry, logical_chunks_per_row=chunks,
                       grid_ctas=rows if variant == "persistent" else rows * chunks,
                       correctness=checks[label], resources=resource, memory=memory())

        for rep in range(args.reps):
            geometry_order = geometries if rep % 2 == 0 else list(reversed(geometries))
            variants = ("original", "persistent", "original") if rep % 2 == 0 else ("persistent", "original", "persistent")
            order = [f"{threads}x{loads}/{variant}"
                     for threads, loads in geometry_order for variant in variants]
            for position, label in enumerate(order):
                arms = list(graphs[label])
                if (rep + position) % 2:
                    arms.reverse()
                for name in arms:
                    graph, repeats = graphs[label][name]
                    bench.time_graph(graph, repeats, args.warm)
                    result = bench.time_graph(graph, repeats, args.seconds)
                    result["cycles_per_pair_sm"] = (
                        result["ms"] * result["clock_mhz"] * 1000
                        * props.multi_processor_count / fixture.pairs)
                    reads[label][name].append(result)
                    geometry, variant = label.split("/")
                    bench.emit(part="selector_persistent_read", shape=args.shape,
                               variant=variant, geometry=geometry,
                               arm=name, rep=rep, position=position, **result)
        for (threads, loads), variant, module in configurations:
            geometry = f"{threads}x{loads}"
            label = geometry + "/" + variant
            ws.threads, ws.loads = threads, loads
            bench.emit(part="selector_persistent_summary", shape=args.shape,
                       variant=variant, geometry=geometry,
                       raw={name: summary(values) for name, values in reads[label].items()},
                       dense=paired_dense(reads[label], fixture.pairs),
                       correctness_before=checks[label], correctness_after=check(exact_fns[label]),
                       resources=resources[label], memory=memory())


if __name__ == "__main__":
    main()
