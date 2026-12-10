"""Cluster-only dense selector geometry sweep with exact-set verification.

Run beside bench.py and resource_probe.py:
  python selector_geometry.py --shape L1 --reps 3

Uses one static scalar/HIST_AGG=0 scorer output and shared workspace buffers.
Every geometry verifies the complete select/rescore/finish/fallback result
against served. Timed dense streaming includes counter initialization, with
its separately timed cost subtracted. Geometries are interleaved, bracketed
by the 256x8 baseline, and CUBIN resource attributes are inspected before
timings. No profiler is attached. Compilation happens only on the cluster.
"""

import argparse
import hashlib
import os
from pathlib import Path
import statistics
import sys
import tempfile


def summary(reads):
    times = [r["ms"] for r in reads]
    return dict(median_ms=statistics.median(times), min_ms=min(times),
                max_ms=max(times), spread_ms=max(times) - min(times), reps=len(times),
                clock_mhz=statistics.median(r["clock_mhz"] for r in reads),
                clock_min=min(r["clock_min"] for r in reads),
                clock_max=max(r["clock_max"] for r in reads))


def paired_dense(reads, pairs):
    derived = []
    for combined, reset in zip(reads["init_dense"], reads["init"]):
        derived.append(dict(ms=combined["ms"] - reset["ms"],
                            clock_mhz=combined["clock_mhz"],
                            clock_min=min(combined["clock_min"], reset["clock_min"]),
                            clock_max=max(combined["clock_max"], reset["clock_max"]),
                            combined_ms=combined["ms"], reset_ms=reset["ms"]))
    result = dict(method="paired read subtraction: init_dense - init",
                  reads=derived, **summary(derived))
    if result["median_ms"] > 0:
        result["effective_valid_compact_read_TB_s"] = 2 * pairs / result["median_ms"] / 1e9
    return result


def source_metadata(module):
    path = Path(module.__file__).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", default="L1")
    parser.add_argument("--kind", default="random")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=0.35)
    parser.add_argument("--warm", type=float, default=0.15)
    parser.add_argument("--graph-repeats", type=int, default=10)
    parser.add_argument("--geometries", default="256x8,128x1,128x2,128x4,128x8,256x1,256x2,256x4,512x1,512x2,512x4,512x8")
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("at least three repetitions are required")
    geometries = [(256, 8)]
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
    # Retained resources live on the node, are queried before timing, and are
    # removed when this process exits. No ncu/nsys or instruction tracing.
    with tempfile.TemporaryDirectory(prefix="idx-cute-selector-geometry-") as artifact_dir:
        os.environ["CUTE_DSL_DUMP_DIR"] = artifact_dir
        import torch
        import triton
        import cutlass.cute as cute
        import cuda.bindings.driver as driver
        import bench
        import cute_indexer_select_fast as fast
        from resource_probe import resource_attributes

        if args.shape not in bench.SHAPES:
            parser.error("unknown shape: " + args.shape)
        original_compile = cute.compile

        def retaining_compile(*pos, **kwargs):
            if pos and isinstance(pos[0], fast.CoarseStream):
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
        torch.cuda.synchronize()
        ws, state = fixture.fast_ws, fixture.sel
        rows, topk = state.out.shape
        cap = ws.coarse_candidates.shape[1]
        workspace_bytes = sum(x.numel() * x.element_size() for x in state)
        workspace_bytes += ws.coarse_candidates.numel() * ws.coarse_candidates.element_size()
        workspace_bytes += ws.coarse_count.numel() * ws.coarse_count.element_size()

        def memory():
            free, total = torch.cuda.mem_get_info()
            return dict(allocated_bytes=torch.cuda.memory_allocated(),
                        reserved_bytes=torch.cuda.memory_reserved(),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        free_bytes=free, total_bytes=total)

        bench.emit(part="selector_geometry_env", shape=args.shape,
                   segments=bench.SHAPES[args.shape], rows=rows, pairs=fixture.pairs,
                   gpu=props.name, sms=props.multi_processor_count,
                   claim=os.environ.get("GPOOL_CLAIM"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   settings=vars(args), scorer=dict(bq=8, packed=False, hist_agg=0),
                   compact_allocated_bytes=fixture.plan.logits.numel() * 2,
                   compact_valid_bytes=fixture.pairs * 2, workspace_bytes=workspace_bytes,
                   coarse_cap=cap, boundary_cap=state.boundary_idx.shape[1],
                   sources=dict(selector=source_metadata(fast), bench=source_metadata(bench)),
                   telemetry=bench.telemetry(), memory=memory(),
                   note="All geometries share buffers; scorer runs once outside all timings.")

        def initialize():
            fast._initialize_fast[(rows,)](
                fixture.plan.row_len, state.out, state.above_count, state.boundary_count,
                state.threshold16, state.overflow, ws.coarse_count,
                K=topk, OUTPUT_BLOCK=triton.next_power_of_2(topk), num_warps=4)

        def correctness():
            fixture.select()
            fixture.recover()
            fixture.finish()
            fixture.repair()
            bench.map_relative_indices(state.out, fixture.rb, fixture.pt, 64, fixture.mapped)
            differs = (fixture.mapped.sort(1).values != reference).any(1)
            bad = torch.where(differs)[0]
            return dict(rows=rows, mismatch_rows=int(bad.numel()),
                        first_bad_rows=bad[:16].tolist(),
                        overflow_rows=int((state.overflow != 0).sum()),
                        max_coarse_count=int(ws.coarse_count.max()),
                        max_boundary_count=int(state.boundary_count.max()))

        graphs, all_reads, checks, resource_rows = {}, {}, {}, {}
        for threads, loads in geometries:
            label = f"{threads}x{loads}"
            ws.threads, ws.loads = threads, loads
            chunks = max(1, triton.cdiv(ws.max_row_len, threads * loads * 8))
            kernel = fast._compiled_stream(topk, cap, chunks, threads, loads)
            check = correctness()
            checks[label] = check
            resource = {}
            try:
                cubin = kernel.artifacts.CUBIN
                if isinstance(cubin, str):
                    cubin = Path(cubin).read_bytes()
                else:
                    cubin = bytes(cubin)
                resource = dict(cubin_bytes=len(cubin),
                                cubin_sha256=hashlib.sha256(cubin).hexdigest(),
                                kernels=resource_attributes(cubin, driver))
            except Exception as exc:
                resource["resource_error"] = str(exc)
            resource_rows[label] = resource

            def dense(kernel=kernel):
                kernel(fixture.plan.logits, fixture.plan.row_base, fixture.plan.row_len,
                       state.coarse_threshold, state.out, state.above_count,
                       ws.coarse_candidates, ws.coarse_count,
                       torch.cuda.current_stream(fixture.plan.logits.device).cuda_stream)

            def init_dense(dense=dense):
                initialize()
                dense()

            def whole_selection():
                fixture.select()
                fixture.recover()
                fixture.finish()
                fixture.repair()

            # Captured CUDA graphs hold the concrete compiled geometry even
            # after ws.threads/loads change for the next configuration.
            arms = dict(init=initialize, init_dense=init_dense,
                        compact_selector=fixture.select, exact_selection=whole_selection)
            graphs[label] = {name: bench.capture(fn, args.graph_repeats)
                             for name, fn in arms.items()}
            all_reads[label] = {name: [] for name in arms}
            bench.emit(part="selector_geometry_prepared", geometry=label, threads=threads,
                       loads=loads, chunks_per_row=chunks,
                       vector_bytes=16, keys_per_thread=loads * 8,
                       correctness=check, resources=resource, memory=memory())

        baseline = "256x8"
        other_labels = [f"{threads}x{loads}" for threads, loads in geometries[1:]]
        for rep in range(args.reps):
            middle = other_labels if rep % 2 == 0 else list(reversed(other_labels))
            order = [baseline, *middle, baseline] if middle else [baseline]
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
                    all_reads[label][name].append(result)
                    bench.emit(part="selector_geometry_read", shape=args.shape,
                               geometry=label, arm=name, rep=rep, position=position, **result)

        for threads, loads in geometries:
            label = f"{threads}x{loads}"
            ws.threads, ws.loads = threads, loads
            postcheck = correctness()
            reads = all_reads[label]
            bench.emit(part="selector_geometry_summary", shape=args.shape, geometry=label,
                       raw={name: summary(values) for name, values in reads.items()},
                       dense=paired_dense(reads, fixture.pairs),
                       correctness_before=checks[label], correctness_after=postcheck,
                       resources=resource_rows[label], memory=memory())
        bench.emit(part="selector_geometry_done", shape=args.shape,
                   geometries=len(geometries), memory=memory())


if __name__ == "__main__":
    main()
