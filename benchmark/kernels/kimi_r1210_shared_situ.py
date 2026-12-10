#!/usr/bin/env python3
"""Standalone served shared gate_up -> SiTUQ versus vLLM fused MXFP8 GEMM.

Loads unmodified, Apache-2.0 vLLM overlay sources from --kernel-dir through an
isolated package shim (no import of vllm). Default kernel: SharedSituGemm's
non-die DEFAULT_TACTIC. Checkpoint config supplies both SiTU coefficients;
checkpoint shared weights use the served ModelOpt MXFP8 conversion. Synthetic
BF16 normal activations are quantized by the served FlashInfer activation path.

Timing includes gate_up GEMM and SiTU+MXFP8 quantization, excludes shared down.
Numerics additionally run the exact served shared-down MXFP8 GEMM. This fusion
delta overlaps sh_gu and SiTUQ and must not be added to a sh_gu-only delta.
The vLLM epilogue rounds GEMM accumulators and SiTU results to BF16, but its
exp2/rcp SiTU formula may differ from served tanhf/sigmoid_fast; byte identity is
measured, never assumed. No runtime model or activation kernels are modified.
"""
import argparse
import datetime
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback
import types


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--kernel-dir", required=True, help="vLLM specialized_prefill/sm107_gemm directory")
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--m", type=int, default=16384)
    p.add_argument("--tactics", default="default", help="default,cluster2x1,cluster2x2; each runs in its own subprocess")
    p.add_argument("--rotations", type=int, default=2)
    p.add_argument("--seconds", type=float, default=0.2)
    p.add_argument("--warmup-seconds", type=float, default=2.0)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--case-timeout", type=float, default=420)
    p.add_argument("--physical-gpu", default=os.environ.get("GPOOL_GPUS", os.environ.get("CUDA_VISIBLE_DEVICES", "0")).split(",")[0])
    p.add_argument("--rtol", type=float, default=0.01)
    p.add_argument("--atol", type=float, default=0.01)
    p.add_argument("--worker", default="", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.seconds < 0.2 or args.warmup_seconds < 2 or args.rounds < 3 or args.rotations < 2:
        p.error("require seconds>=0.2, warmup-seconds>=2, rounds>=3, rotations>=2")
    if args.m <= 0 or args.m % 128:
        p.error("this bounded benchmark requires M divisible by 128")
    if set(args.tactics.split(",")) - {"default", "cluster2x1", "cluster2x2"}:
        p.error("unknown tactic")
    return args


def emit(args, **row):
    row.update(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), unix_s=time.time())
    line = json.dumps(row, allow_nan=False)
    with open(args.out, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def main(args):
    sampler = None
    with open(args.out + ".smi.csv", "a") as smi, open(args.out + ".smi.err", "a") as err:
        try:
            sampler = subprocess.Popen([
                "nvidia-smi", "-i", args.physical_gpu,
                "--query-gpu=timestamp,index,uuid,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits", "-lms", "200",
            ], stdout=smi, stderr=err)
            emit(args, kind="sampler", physical_gpu=args.physical_gpu, path=args.out + ".smi.csv")
        except OSError as exc:
            emit(args, kind="sampler_error", error=repr(exc))
        try:
            for tactic in args.tactics.split(","):
                emit(args, kind="case_start", shape="sh_gu_situ", backend=tactic)
                cmd = [sys.executable, "-B", os.path.abspath(__file__)] + sys.argv[1:] + ["--worker", tactic]
                try:
                    result = subprocess.run(cmd, timeout=args.case_timeout, check=False)
                    if result.returncode:
                        emit(args, kind="case_error", shape="sh_gu_situ", backend=tactic, returncode=result.returncode)
                except subprocess.TimeoutExpired:
                    emit(args, kind="case_timeout", shape="sh_gu_situ", backend=tactic, timeout_s=args.case_timeout)
            emit(args, kind="done")
        finally:
            if sampler is not None:
                sampler.terminate()
                sampler.wait(timeout=10)


def worker(args):
    import torch
    from flashinfer import block_scale_interleave, mxfp8_quantize
    from safetensors import safe_open
    from sglang.kernels.ops.activation.kimi_k3_situ_and_mul import situ_and_mul_mxfp8
    from sglang.srt.layers.quantization.fp8_utils import mxfp8_quantize_modelopt
    from kimi_r1210_gemm_tactics import linear_scale_bytes

    torch.manual_seed(1210)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.preferred_blas_library("cublas")
    kernel_dir = Path(args.kernel_dir).resolve()
    # Relative imports are resolved inside this package without loading vLLM's
    # engine/configuration. The non-die tactic never imports vLLM die utilities.
    package = types.ModuleType("r1210_vendor_sm107")
    package.__path__ = [str(kernel_dir)]
    sys.modules[package.__name__] = package
    vendor = importlib.import_module(package.__name__ + ".shared_situ_gemm")
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(kernel_dir.glob("*.py"))}
    config_path = Path(args.model_dir) / "config.json"
    config_all = json.loads(config_path.read_text())
    config = config_all.get("text_config", config_all)
    beta = config["activation_situ_beta"]
    linear_beta = config["activation_situ_linear_beta"]
    hidden = config["hidden_size"]
    intermediate = config["moe_intermediate_size"] * config["num_shared_experts"]
    M, N, K = args.m, 2 * intermediate, hidden
    tactic = list(vendor.DEFAULT_TACTIC)
    if args.worker != "default":
        tactic[1] = {"cluster2x1": (2, 1), "cluster2x2": (2, 2)}[args.worker]
    tactic = tuple(tactic)
    emit(args, kind="environment", shape="sh_gu_situ", backend=args.worker,
         torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
         capability=torch.cuda.get_device_capability(), host=os.uname().nodename,
         cvd=os.environ.get("CUDA_VISIBLE_DEVICES"), physical_gpu=args.physical_gpu,
         harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         served_commit="63be424223", vendor_source="weizha dh-43e3b7ef61 specialized_prefill/sm107_gemm; Apache-2.0",
         vendor_directory=str(kernel_dir), vendor_sha256=source_hashes,
         config_source=str(config_path), config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
         activation_situ_beta=beta, activation_situ_linear_beta=linear_beta, tactic=tactic,
         operands="checkpoint weights, synthetic BF16 randn activations, seed1210",
         timing="gate_up GEMM + SiTU + MXFP8 quantization; shared_down only for unmeasured numerics",
         BF16_rounding="FP32 GEMM accumulators -> BF16 -> SiTU FP32 -> BF16 -> MXFP8",
         activation_math="served tanhf/sigmoid_fast versus vLLM exp2/rcp; require measured numerics")

    index = json.loads((Path(args.model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    weight_sources = []

    def weight(suffix):
        key = f"language_model.model.layers.{args.layer}.block_sparse_moe.shared_experts.{suffix}_proj.weight"
        filename = Path(args.model_dir) / index[key]
        with safe_open(filename, framework="pt", device="cuda") as handle:
            value = handle.get_tensor(key)
        weight_sources.append(dict(key=key, file=str(filename), checkpoint_dtype=str(value.dtype), shape=list(value.shape)))
        if value.dtype != torch.bfloat16:
            raise ValueError(f"Expected served BF16 checkpoint weight {key}, got {value.dtype}")
        return value

    def mx_weight(value):
        q, scales = mxfp8_quantize_modelopt(value)
        return q, block_scale_interleave(scales.contiguous()).contiguous()

    def mx_input(value):
        try:
            from flashinfer import SfLayout
            return mxfp8_quantize(value, is_sf_swizzled_layout=True, alignment=32,
                                 backend="cute-dsl", sf_swizzle_layout=SfLayout.layout_128x4)
        except ImportError:
            return mxfp8_quantize(value, is_sf_swizzled_layout=True, alignment=32, backend="cute-dsl")

    raw_weight = torch.cat([weight("gate"), weight("up")], 0)
    if raw_weight.shape != (N, K):
        raise ValueError(f"Config/weight shape disagreement: {raw_weight.shape}, expected {(N, K)}")
    wq, ws = mx_weight(raw_weight)
    del raw_weight
    operands, fused, buffers = [], [], []
    for i in range(args.rotations):
        x, xs = mx_input(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"))
        w, s = wq.clone(), ws.clone()
        interleaved_w, interleaved_s = w.clone(), s.clone()
        vendor.interleave_gate_up_rows(interleaved_w, interleaved_s)
        operands.append((x, w, xs, s))
        fused.append(vendor.SharedSituGemm(interleaved_w, interleaved_s, beta, linear_beta, tactic=tactic))
        buffers.append(types.SimpleNamespace(
            data=torch.empty((M, intermediate), dtype=torch.float8_e4m3fn, device="cuda"),
            scale=torch.empty((M * intermediate // 32,), dtype=torch.uint8, device="cuda"), k=intermediate))
    del wq, ws
    down_w, down_s = mx_weight(weight("down"))
    E8 = torch.float8_e8m0fnu

    def served(i):
        x, w, xs, s = operands[i]
        gate_up = torch._scaled_mm(x, w.t(), scale_a=xs.view(E8), scale_b=s.view(E8), out_dtype=torch.bfloat16)
        return situ_and_mul_mxfp8(gate_up, beta, linear_beta)

    def alternative(i):
        x, _, xs, _ = operands[i]
        fused[i](x, xs, buffers[i])
        return buffers[i].data, buffers[i].scale

    def down(q, sf):
        return torch._scaled_mm(q, down_w.t(), scale_a=sf.view(E8), scale_b=down_s.view(E8), out_dtype=torch.bfloat16)

    def float_metrics(ref, output):
        bitwise, finite, maximum, mismatches, se, sr = True, True, 0.0, 0, 0.0, 0.0
        for start in range(0, ref.shape[0], 128):
            a, b = ref[start:start+128], output[start:start+128]
            bitwise &= bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))
            af, bf = a.float(), b.float()
            d = (af - bf).abs()
            finite &= bool(torch.isfinite(af).all() and torch.isfinite(bf).all())
            maximum = max(maximum, d.max().item())
            mismatches += int((d > args.atol + args.rtol * af.abs()).sum().item())
            se += d.square().sum().item()
            sr += af.square().sum().item()
        rel = math.sqrt(se / max(sr, 1e-30))
        return dict(bitwise=bitwise, finite=finite, max_abs=maximum if math.isfinite(maximum) else None,
                    relative_l2=rel if math.isfinite(rel) else None, mismatches_at_tolerance=mismatches,
                    rtol=args.rtol, atol=args.atol, elements=ref.numel(), passed=finite and mismatches == 0)

    def dequant(q, sf):
        scales = linear_scale_bytes(sf, M, intermediate).view(E8).float()
        return q.float().view(M, intermediate // 32, 32).mul_(scales[:, :, None]).view(M, intermediate)

    reference = tuple(t.clone() for t in served(0))
    candidate = alternative(0)
    payload_diff = int((reference[0].view(torch.uint8) != candidate[0].view(torch.uint8)).sum().item())
    scale_diff = int((reference[1].view(torch.uint8).flatten() != candidate[1].view(torch.uint8).flatten()).sum().item())
    ref_deq, alt_deq = dequant(*reference), dequant(*candidate)
    activation_check = float_metrics(ref_deq, alt_deq)
    del ref_deq, alt_deq
    ref_down, alt_down = down(*reference), down(*candidate)
    downstream_check = float_metrics(ref_down, alt_down)
    del ref_down, alt_down, reference
    check = dict(bitwise=payload_diff == 0 and scale_diff == 0,
                 payload_mismatches=payload_diff, scale_mismatches=scale_diff,
                 dequantized_activation=activation_check, shared_down_output=downstream_check,
                 passed=activation_check["passed"] and downstream_check["passed"],
                 scope="full M16384 synthetic activation, real shared weights; no full layer acceptance")
    emit(args, kind="numerics", shape="sh_gu_situ", backend=args.worker, numerics=check)

    def graph_of(fn):
        for i in range(args.rotations):
            fn(i)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for i in range(args.rotations):
            fn(i)
        end.record()
        end.synchronize()
        cycle_ms = max(start.elapsed_time(end), 0.001)
        calls = args.rotations * max(1, min(64, math.ceil(2.0 / cycle_ms)))
        graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(args.rotations):
                fn(i)
            stream.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                for i in range(calls):
                    fn(i % args.rotations)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        return graph, calls

    def block(graph, calls, seconds):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        replays = max(1, math.ceil(seconds * 1000 / max(start.elapsed_time(end), 0.001) * 1.05))
        while True:
            unix_start = time.time()
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            ms, unix_end = start.elapsed_time(end), time.time()
            if ms >= seconds * 1000:
                break
            replays = math.ceil(replays * seconds * 1000 / max(ms, 0.001) * 1.05)
        return dict(ms=ms/(replays*calls), block_ms=ms, replays=replays,
                    calls_per_replay=calls, calls=replays*calls, unix_start=unix_start, unix_end=unix_end,
                    gpu_duty_fraction=ms/(1000*(unix_end-unix_start)))

    ga, na = graph_of(served)
    gb, nb = graph_of(alternative)
    warmup = dict(served=block(ga, na, args.warmup_seconds), alternative=block(gb, nb, args.warmup_seconds))
    rounds = []
    for rep in range(args.rounds):
        a0 = block(ga, na, args.seconds)
        b = block(gb, nb, args.seconds)
        a1 = block(ga, na, args.seconds)
        rounds.append(dict(round=rep, served_before=a0, alternative=b, served_after=a1,
                           paired_delta_ms=(a0["ms"] + a1["ms"])/2 - b["ms"]))
    a = [(r["served_before"]["ms"]+r["served_after"]["ms"])/2 for r in rounds]
    b = [r["alternative"]["ms"] for r in rounds]
    d = [r["paired_delta_ms"] for r in rounds]
    active_operand_bytes = sum(v.numel()*v.element_size() for row in operands for v in row)
    emit(args, kind="gemm", shape="sh_gu_situ", backend=args.worker, M=M, N=N, K=K, pp1_calls=12,
         served_ms=statistics.median(a), served_range_ms=[min(a), max(a)],
         best_ms=statistics.median(b), alternative_range_ms=[min(b), max(b)],
         paired_delta_ms=statistics.median(d), paired_delta_range_ms=[min(d), max(d)],
         estimated_pp1_delta_ms=12*statistics.median(d), raw_rounds=rounds, warmup=warmup,
         numerics=check, weight_sources=weight_sources, tactic=tactic,
         measurement_scope="shared gate_up GEMM + SiTUQ; excludes shared_down",
         overlapping_classes=["sh_gu", "SiTUQ"],
         cache=dict(policy="rotate X and prepared checkpoint W; output graph reuse; no artificial flush",
                    rotations=args.rotations, rotated_operand_bytes_per_arm=active_operand_bytes,
                    exceeds_132MB=active_operand_bytes > 132e6,
                    note="capacity rotation does not guarantee every individual load misses L2"))


if __name__ == "__main__":
    args = parse_args()
    try:
        worker(args) if args.worker else main(args)
    except Exception as exc:
        emit(args, kind="error", shape="sh_gu_situ", backend=args.worker,
             error=repr(exc), traceback=traceback.format_exc())
        raise
