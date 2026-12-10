"""Cluster-only FP32 head-epilogue ALU diagnostic, not an indexer/SOL result.

  python epilogue_microbench.py --reps 3 --threads 256 512 --iterations 1024 \
      --out /cluster/task/epilogue-microbench

Each thread loads 32 scores and 32 signed weights once, then carries four
accumulators across repeated served-order head reductions. Every iteration
toggles the score signs using the iteration parity, adding 32 integer XORs per
logical pair to prevent loop-invariant FP32 additions. Scalar executes 32
abs/add/FMA steps; adjacent-packed executes 16 FP32x2 steps with the same
four scalar components. Retained PTX/SASS must confirm addition placement.
This is a diagnostic including extra integer work, not an ideal ALU roof,
complete-indexer timing, or measured operator speed of light.
"""

import argparse
import collections
import contextlib
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time


def emit(**row):
    print(json.dumps(dict(t=time.time(), **row), sort_keys=True), flush=True)


def checked(result):
    status, *values = result
    if int(status):
        raise RuntimeError(str(status))
    return values[0] if len(values) == 1 else values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--threads", nargs="+", type=int, choices=(128, 256, 512), default=(256, 512))
    parser.add_argument("--iterations", type=int, default=1024)
    parser.add_argument("--ctas-per-sm", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=0.5)
    parser.add_argument("--warm", type=float, default=0.2)
    parser.add_argument("--graph-repeats", type=int, default=10)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.reps < 3 or args.iterations < 1 or args.ctas_per_sm < 1:
        parser.error("reps must be at least three; iterations and ctas-per-sm must be positive")
    if args.seconds <= 0 or args.warm <= 0 or args.graph_repeats < 1:
        parser.error("seconds, warm, and graph-repeats must be positive")
    os.environ["CUTE_DSL_KEEP_CUBIN"] = "1"
    os.environ["CUTE_DSL_KEEP_PTX"] = "1"
    directory = contextlib.nullcontext(str(args.out.resolve())) if args.out else tempfile.TemporaryDirectory(prefix="idx-cute-epilogue-")
    with directory as output_name:
        output = Path(output_name)
        output.mkdir(parents=True, exist_ok=True)
        (output / "dsl").mkdir(exist_ok=True)
        os.environ["CUTE_DSL_DUMP_DIR"] = str(output / "dsl")
        import torch
        import cutlass
        import cutlass.cute as cute
        import cuda.bindings.driver as driver
        from cutlass import Float32, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cutlass_dsl import dsl_user_op
        from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

        def asm(result):
            def decorate(fn):
                @dsl_user_op
                @wraps(fn)
                def op(*operands, loc=None, ip=None):
                    code, constraints = fn()
                    types = result if isinstance(result, tuple) else (result,)
                    ty = llvm.StructType.get_literal([t.mlir_type for t in types]) if len(types) > 1 else types[0].mlir_type
                    value = llvm.inline_asm(
                        ty, [x.ir_value(loc=loc, ip=ip) for x in operands],
                        code, constraints, has_side_effects=True, is_align_stack=False,
                        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
                    if len(types) > 1:
                        return tuple(t(llvm.extractvalue(t.mlir_type, value, [i], loc=loc, ip=ip)) for i, t in enumerate(types))
                    return types[0](value)
                return op
            return decorate

        @asm(Float32)
        def scalar_step():
            return ("{ .reg .b32 bits; .reg .f32 value, rel; "
                    "mov.b32 bits, $1; xor.b32 bits, bits, $4; mov.b32 value, bits; "
                    "abs.f32 rel, value; add.rn.f32 rel, value, rel; "
                    "fma.rn.f32 $0, rel, $2, $3; }"), \
                    "=f,f,f,f,r,~{memory}"

        @asm((Float32, Float32))
        def packed_step():
            return ("{ .reg .b32 bits0, bits1; .reg .f32 v0, v1, r0, r1; "
                    ".reg .b64 v, rel, w, a; "
                    "mov.b32 bits0, $2; mov.b32 bits1, $3; "
                    "xor.b32 bits0, bits0, $8; xor.b32 bits1, bits1, $8; "
                    "mov.b32 v0, bits0; mov.b32 v1, bits1; "
                    "abs.f32 r0, v0; abs.f32 r1, v1; "
                    "mov.b64 v, {v0,v1}; mov.b64 rel, {r0,r1}; "
                    "add.rn.f32x2 rel, v, rel; "
                    "mov.b64 w, {$4,$5}; mov.b64 a, {$6,$7}; "
                    "fma.rn.f32x2 a, rel, w, a; mov.b64 {$0,$1}, a; }"), \
                    "=f,=f,f,f,f,f,f,f,r,~{memory}"

        class Epilogue:
            def __init__(self, packed, threads, ctas, iterations):
                self.packed, self.threads, self.ctas, self.iterations = packed, threads, ctas, iterations

            @cute.jit
            def __call__(self, scores, weights, sums, stream):
                self.kernel(scores, weights, sums).launch(
                    grid=(self.ctas, 1, 1), block=(self.threads, 1, 1), stream=stream)

            @cute.kernel
            def kernel(self, scores, weights, sums):
                tid, _, _ = cute.arch.thread_idx()
                bid, _, _ = cute.arch.block_idx()
                row = bid * self.threads + tid
                values = [scores[row, h] for h in range(32)]
                w = [weights[row, h] for h in range(32)]
                acc = [Float32(0) for _ in range(4)]
                for iteration in cutlass.range(self.iterations, unroll=1):
                    flip = (Uint32(iteration) & Uint32(1)) << Uint32(31)
                    if cutlass.const_expr(self.packed):
                        for h in cutlass.range_constexpr(0, 32, 2):
                            a, b = packed_step(values[h], values[h + 1], w[h], w[h + 1],
                                               acc[h % 4], acc[h % 4 + 1], flip)
                            acc[h % 4], acc[h % 4 + 1] = a, b
                    else:
                        for h in cutlass.range_constexpr(32):
                            acc[h % 4] = scalar_step(values[h], w[h], acc[h % 4], flip)
                for c in cutlass.range_constexpr(4):
                    sums[row, c] = acc[c]

        props = torch.cuda.get_device_properties(0)
        sms = props.multi_processor_count
        ctas = args.ctas_per_sm * sms
        thread_counts = list(dict.fromkeys(args.threads))
        maximum_rows = ctas * max(thread_counts)
        torch.manual_seed(1210)
        scores = torch.randn((maximum_rows, 32), device="cuda", dtype=torch.float32) * 12.0
        weights = torch.randn_like(scores) * 0.1
        nv, handle = None, None
        try:
            import pynvml as nv
            nv.nvmlInit()
            uuid = str(props.uuid).replace("GPU-", "")
            handle = next(h for h in (nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount()))
                          if uuid in str(nv.nvmlDeviceGetUUID(h)))
        except Exception as exc:
            nv, handle = None, None
            emit(part="telemetry_error", error=repr(exc))

        def telemetry():
            if nv is None:
                return dict(clock_mhz=0, power_w=0, power_cap_w=0, clock_reason=0)
            return dict(clock_mhz=nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
                        power_w=nv.nvmlDeviceGetPowerUsage(handle) / 1000,
                        power_cap_w=nv.nvmlDeviceGetPowerManagementLimit(handle) / 1000,
                        clock_reason=nv.nvmlDeviceGetCurrentClocksEventReasons(handle))

        def fake(shape):
            return make_fake_tensor(Float32, shape, (shape[1], 1), assumed_align=16)

        def capture(fn):
            fn()
            fn()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(args.graph_repeats):
                    fn()
            return graph

        def measure(graph, seconds):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            total, launches, reads = 0.0, 0, []
            until = time.monotonic() + seconds
            while time.monotonic() < until:
                begin.record()
                for _ in range(5):
                    graph.replay()
                end.record()
                end.synchronize()
                total += begin.elapsed_time(end)
                launches += 5 * args.graph_repeats
                reads.append(telemetry())
            return dict(ms=total / launches, launches=launches,
                        clock_mhz=statistics.median(r["clock_mhz"] for r in reads),
                        clock_min=min(r["clock_mhz"] for r in reads),
                        clock_max=max(r["clock_mhz"] for r in reads),
                        power_w=statistics.median(r["power_w"] for r in reads),
                        power_cap_w=reads[-1]["power_cap_w"],
                        clock_reasons=sorted({r["clock_reason"] for r in reads}))

        def resource_info(compiled, label):
            info = {}
            try:
                blob = compiled.artifacts.CUBIN
                blob = Path(blob).read_bytes() if isinstance(blob, str) else bytes(blob)
                cubin = output / (label + ".cubin")
                cubin.write_bytes(blob)
                info["cubin_sha256"] = hashlib.sha256(blob).hexdigest()
                library = checked(driver.cuLibraryLoadData(blob, None, None, 0, None, None, 0))
                try:
                    count = checked(driver.cuLibraryGetKernelCount(library))
                    kernels = checked(driver.cuLibraryEnumerateKernels(count, library))
                    info["kernels"] = []
                    for kernel in kernels:
                        fn = checked(driver.cuKernelGetFunction(kernel))
                        row = {}
                        for field in ("NUM_REGS", "LOCAL_SIZE_BYTES", "SHARED_SIZE_BYTES", "MAX_THREADS_PER_BLOCK"):
                            attribute = getattr(driver.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + field)
                            row[field.lower()] = int(checked(driver.cuFuncGetAttribute(attribute, fn)))
                        info["kernels"].append(row)
                finally:
                    checked(driver.cuLibraryUnload(library))
                ptx = compiled.artifacts.PTX
                ptx = ptx if isinstance(ptx, str) else bytes(ptx).decode(errors="replace")
                ptx = ptx.rstrip("\x00")
                (output / (label + ".ptx")).write_text(ptx)
                ptx_ops = re.findall(r"(?<![\w.])(?:abs|add|fma|ld|st)\.[a-zA-Z0-9_.]+(?=\s)", ptx)
                info["ptx_static_instruction_counts"] = dict(collections.Counter(ptx_ops))
                if shutil.which("cuobjdump"):
                    result = subprocess.run(["cuobjdump", "--dump-sass", str(cubin)],
                                            text=True, capture_output=True, check=False)
                    (output / (label + ".sass")).write_text(result.stdout)
                    (output / (label + ".sass.err")).write_text(result.stderr)
                    ops = re.findall(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?[A-Z]+\d+\s+)?([A-Z][A-Z0-9_.]*)\b",
                                     result.stdout, flags=re.MULTILINE)
                    info["sass_static_instruction_counts"] = dict(collections.Counter(ops))
                    info["cuobjdump_returncode"] = result.returncode
            except Exception as exc:
                info["resource_error"] = repr(exc)
            return info

        settings = {**vars(args), "out": str(args.out.resolve()) if args.out else None}
        emit(part="epilogue_diagnostic_env", classification="ALU diagnostic with integer overhead, not ideal ALU roof or complete indexer/SOL",
             gpu=props.name, sms=sms, claim=os.environ.get("GPOOL_CLAIM"),
             cvd=os.environ.get("CUDA_VISIBLE_DEVICES"), settings=settings,
             ctas=ctas, input_bytes=scores.numel() * 8, telemetry=telemetry(),
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             per_pair="32 abs + 32 FP32 additions + 32 FP32 FMAs + 32 integer XORs; four carried scalar accumulators",
             additional_overhead="one shared loop parity mask per thread/iteration, plus loop control and amortized input/output memory",
             hoisting_control="iteration-dependent sign XOR inside side-effecting asm; retained SASS requires placement inspection",
             supersedes="Initial fixed-sign diagnostic hoisted FADD outside the loop and is invalid for a full epilogue roof claim")
        compiled_objects, graphs, functions, outputs, resources, timing = {}, {}, {}, {}, {}, {}
        checks = {}
        for threads in thread_counts:
            rows = ctas * threads
            score_view, weight_view = scores[:rows], weights[:rows]
            for packed in (False, True):
                label = f"t{threads}_" + ("packed" if packed else "scalar")
                result = torch.empty((rows, 4), device="cuda", dtype=torch.float32)
                symbolic = cute.sym_int()
                compiled = cute.compile(Epilogue(packed, threads, ctas, args.iterations),
                                        fake((symbolic, 32)), fake((symbolic, 32)), fake((symbolic, 4)),
                                        make_fake_stream(), options="--enable-tvm-ffi --keep-cubin")
                def run(compiled=compiled, result=result, score_view=score_view, weight_view=weight_view):
                    compiled(score_view, weight_view, result, torch.cuda.current_stream().cuda_stream)
                run()
                torch.cuda.synchronize()
                compiled_objects[label], functions[label], outputs[label] = compiled, run, result
                resources[label] = resource_info(compiled, label)
                graphs[label], timing[label] = capture(run), []
                emit(part="epilogue_diagnostic_prepared", variant=label, resources=resources[label],
                     logical_pairs=rows * args.iterations, threads_total=rows,
                     checksum=float(result.double().sum()), finite=bool(torch.isfinite(result).all()))
            a, b = outputs[f"t{threads}_scalar"], outputs[f"t{threads}_packed"]
            mismatch = int((a.view(torch.int32) != b.view(torch.int32)).any(1).sum())
            checks[threads] = dict(rows=rows, bitwise_mismatch_rows=mismatch,
                                  maximum_absolute_difference=float((a - b).abs().max()))
            emit(part="epilogue_diagnostic_check", threads=threads, **checks[threads])

        for rep in range(args.reps):
            geometry_order = thread_counts if rep % 2 == 0 else list(reversed(thread_counts))
            arm_order = ("scalar", "packed", "scalar") if rep % 2 == 0 else ("packed", "scalar", "packed")
            for threads in geometry_order:
                for position, arm in enumerate(arm_order):
                    label = f"t{threads}_{arm}"
                    graph = graphs[label]
                    measure(graph, args.warm)
                    result = measure(graph, args.seconds)
                    pairs = ctas * threads * args.iterations
                    result.update(ns_per_loop_iteration_device=result["ms"] * 1e6 / args.iterations,
                                  ns_per_pair=result["ms"] * 1e6 / pairs,
                                  cycles_per_pair_sm=result["ms"] * result["clock_mhz"] * 1000 * sms / pairs)
                    timing[label].append(result)
                    emit(part="epilogue_diagnostic_read", variant=label, rep=rep, position=position, **result)
        for label, reads in timing.items():
            fields = ("ms", "ns_per_loop_iteration_device", "ns_per_pair", "cycles_per_pair_sm", "clock_mhz", "power_w")
            medians = {field: statistics.median(r[field] for r in reads) for field in fields}
            emit(part="epilogue_diagnostic_summary", variant=label, classification="diagnostic only",
                 medians=medians, min_ms=min(r["ms"] for r in reads), max_ms=max(r["ms"] for r in reads),
                 spread_ms=max(r["ms"] for r in reads) - min(r["ms"] for r in reads), reps=len(reads),
                 resources=resources[label], checksum=float(outputs[label].double().sum()))
        torch.cuda.synchronize()
        emit(part="epilogue_diagnostic_done", checks=checks,
             artifact_directory=str(output) if args.out else None,
             limitation="Iteration-dependent signs add 32 integer XORs per pair. Inspect SASS for hoisting. No MMA, histograms, compact writes, or selection; not an ideal ALU roof.")


if __name__ == "__main__":
    main()
