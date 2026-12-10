#!/usr/bin/env python3
"""PP1 dense-GEMM microbenchmarks for served overlay 63be424223.

Adapted from kern-prefill/s2-gemm/analysis/gemm_sweep.py. Activations are synthetic;
--model-dir loads actual checkpoint weights and applies served ModelOpt casting.
Without --model-dir weights are synthetic too. GEMM-only timing excludes
activation quantization and consumers except explicitly measured layout copies.
Every alternative is measured A/B/A on identical rotating operands, >=3 rounds.
CUDA graphs contain only the measured GEMMs: no sleeps or keepalive workload.

Example:
  python kimi_r1210_gemm.py out.jsonl --only kda_qkvg,kda_fa --backends served,fi_cudnn
  python kimi_r1210_gemm.py out.jsonl --only cat_kda_fab --backends concat
Each shape/backend runs in its own subprocess; --case-timeout bounds optional
backend initialization, compilation and measurement together. Output is JSONL.
"""
import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback

# (operand dtype, physical N, K, calls in PP1, logical N).
# PP1 contains nine KDA, three DSA and twelve MoE/shared blocks. The first
# non-MoE MLP is outside this stage. Router and latent_down are separate at M16384.
SHAPES = {
    "kda_qkvg": ("mx", 49152, 7168, 9, 49152),
    "kda_fa": ("mx", 128, 7168, 9, 128),
    "kda_b": ("mx", 128, 7168, 9, 96),
    "kda_o": ("mx", 7168, 12288, 9, 7168),
    "sh_gu": ("mx", 12288, 7168, 12, 12288),
    "sh_dn": ("mx", 7168, 6144, 12, 7168),
    "kda_fb": ("bf", 12288, 128, 9, 12288),
    "router": ("bf32", 896, 7168, 12, 896),
    "lat_dn": ("bf", 3584, 7168, 12, 3584),
    "lat_up": ("bf", 7168, 3584, 12, 7168),
    "dsa_qkva": ("bf", 2112, 7168, 3, 2112),
    "dsa_qb": ("bf", 18432, 1536, 3, 18432),
    "idx_wq": ("bf", 4096, 1536, 3, 4096),
    "idx_wk": ("bf", 128, 7168, 3, 128),
    "idx_w": ("bf", 32, 7168, 3, 32),
    "dsa_gate": ("bf", 12288, 7168, 3, 12288),
    "dsa_o": ("bf", 7168, 12288, 3, 7168),
    "qabs": ("bmm", 512, 128, 3, 512),
    "wuv": ("bmm", 128, 512, 3, 128),
}
CONCAT = {
    "cat_kda_fab": ["kda_fa", "kda_b"],
    "cat_kda_in": ["kda_qkvg", "kda_fa", "kda_b"],
    "cat_dsa_small": ["dsa_qkva", "idx_wk", "idx_w"],
    "cat_dsa_qb_idxwq": ["dsa_qb", "idx_wq"],
    "cat_dsa_all": ["dsa_qkva", "idx_wk", "idx_w", "dsa_gate"],
}


# Exact PP1 pins borrowed from weizha dh-43e3b7ef61
# specialized_prefill/gemm_tactics.py:PINS, cuBLASLt minor 13.8.
VLLM_PINS = {('bf16', 7168, 12288): '0000023a000000420000000100000023000000000000000000050000000000020001fef0000000010000000e0000000e00000044000e000e0000000000000000', ('bf16', 3584, 7168): '000001b3000000420000000100000023000000000000000000030000000000010001fef0000000010000000e0000000e00000044000e000e0000000000000000'}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--m", type=int, default=16384)
    p.add_argument("--only", default="")
    p.add_argument("--model-dir", default="", help="HF checkpoint; real layer12/15 weights, synthetic activations")
    p.add_argument("--kda-layer", type=int, default=12)
    p.add_argument("--dsa-layer", type=int, default=15)
    p.add_argument("--backends", default="served,lt,dg,fi_cudnn,fi_cute-dsl,fi_cutlass,splitk2,splitk4,concat")
    p.add_argument("--seconds", type=float, default=0.2, help="minimum real GPU seconds per timed arm")
    p.add_argument("--warmup-seconds", type=float, default=2.0)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--rotation-mb", type=float, default=192.0)
    p.add_argument("--max-rotations", type=int, default=8)
    p.add_argument("--case-timeout", type=float, default=180.0)
    p.add_argument("--scan-limit", type=int, default=16, help="maximum explicit candidates screened per case (1..256)")
    p.add_argument("--scan-heuristics", type=int, default=16, help="cuBLASLt heuristic seeds requested (1..32)")
    p.add_argument("--scan-vary", action="store_true", help="also enumerate LT cluster/raster mutations")
    p.add_argument("--scan-fi-backends", default="cute-dsl,cutlass,cudnn", help="round-robin explicit FlashInfer tactic sources")
    p.add_argument("--scan-seconds", type=float, default=0.03, help="GPU seconds per screening repeat; not final A/B/A timing")
    p.add_argument("--scan-warmup-seconds", type=float, default=2.0, help="real GEMM GPU seconds before each candidate screen (>=2)")
    p.add_argument("--scan-topk", type=int, default=1, help="number of passing screen leaders to confirm with full A/B/A")
    p.add_argument("--lt-pins", default="", help="JSON mapping shape names to cuBLASLt descriptor hex for confirmation")
    p.add_argument("--physical-gpu", default=os.environ.get("GPOOL_GPUS", os.environ.get("CUDA_VISIBLE_DEVICES", "0")).split(",")[0])
    p.add_argument("--rtol", type=float, default=0.01)
    p.add_argument("--atol", type=float, default=0.01)
    p.add_argument("--worker", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-backend", default="", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.seconds < 0.2 or args.warmup_seconds < 2 or args.rounds < 3:
        p.error("require seconds >= 0.2, warmup-seconds >= 2, rounds >= 3")
    if args.rotation_mb <= 132 or args.max_rotations < 2:
        p.error("require rotation-mb > 132 and max-rotations >= 2")
    if not 1 <= args.scan_limit <= 256 or not 1 <= args.scan_heuristics <= 32:
        p.error("require scan-limit in 1..256 and scan-heuristics in 1..32")
    if args.scan_seconds < 0.01:
        p.error("require scan-seconds >= 0.01")
    if args.scan_warmup_seconds < 2:
        p.error("require scan-warmup-seconds >= 2")
    if not 1 <= args.scan_topk <= args.scan_limit:
        p.error("require scan-topk in 1..scan-limit")
    return args


def emit(args, **row):
    row.update(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), unix_s=time.time())
    text = json.dumps(row, allow_nan=False)
    with open(args.out, "a") as f:
        f.write(text + "\n")
    print(text, flush=True)


def selected_backends(shape, requested):
    if shape in CONCAT:
        return [x for x in requested if x in ("concat", "concat_view")]
    kind = SHAPES[shape][0]
    allowed = {"served"}
    if kind == "mx":
        allowed.update({"fi_cudnn", "fi_cute-dsl", "fi_cutlass", "dg_mx", "lt_scan", "lt_workspace", "lt_pin", "fi_scan"})
    elif kind in ("bf", "bf32"):
        allowed.update({"lt", "dg", "lt_workspace", "lt_pin"})
        if kind == "bf":
            allowed.add("lt_scan")
        allowed.update({"splitk2", "splitk4", "splitk8"})
    else:
        allowed.update({"lt", "outT" if shape == "qabs" else "outC",
                        "outT_pack" if shape == "qabs" else "outC_pack"})
    return [x for x in requested if x in allowed]


def main(args):
    names = args.only.split(",") if args.only else list(SHAPES) + list(CONCAT)
    unknown = set(names) - SHAPES.keys() - CONCAT.keys()
    if unknown:
        raise ValueError(f"Unknown shapes: {sorted(unknown)}")
    sampler = None
    handles = []
    try:
        for suffix in (".smi.csv", ".smi.err"):
            handles.append(open(args.out + suffix, "a"))
        sampler = subprocess.Popen([
            "nvidia-smi", "-i", args.physical_gpu,
            "--query-gpu=timestamp,index,uuid,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits", "-lms", "200",
        ], stdout=handles[0], stderr=handles[1])
        emit(args, kind="sampler", physical_gpu=args.physical_gpu, path=args.out + ".smi.csv")
    except OSError as exc:
        emit(args, kind="sampler_error", error=repr(exc))
    try:
        for name in names:
            for backend in selected_backends(name, args.backends.split(",")):
                emit(args, kind="case_start", shape=name, backend=backend)
                cmd = [sys.executable, "-B", os.path.abspath(__file__)] + sys.argv[1:] + ["--worker", name, "--worker-backend", backend]
                try:
                    result = subprocess.run(cmd, timeout=args.case_timeout, check=False)
                    if result.returncode:
                        emit(args, kind="case_error", shape=name, backend=backend, returncode=result.returncode)
                except subprocess.TimeoutExpired:
                    # subprocess.run kills and waits for this exact owned PID.
                    emit(args, kind="case_timeout", shape=name, backend=backend, timeout_s=args.case_timeout)
        emit(args, kind="done")
    finally:
        if sampler is not None:
            sampler.terminate()
            sampler.wait(timeout=10)
        for f in handles:
            f.close()


def worker(args):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(1210)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.preferred_blas_library("cublas")
    M = args.m
    device = "cuda"
    E8 = torch.float8_e8m0fnu
    emit(args, kind="environment", shape=args.worker, backend=args.worker_backend,
         torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
         capability=torch.cuda.get_device_capability(), host=os.uname().nodename,
         cvd=os.environ.get("CUDA_VISIBLE_DEVICES"), physical_gpu=args.physical_gpu,
         served_commit="63be424223", seed=1210,
         harness_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), operands="checkpoint weights, synthetic activations" if args.model_dir else "synthetic, served layout/quantization",
         timing="CUDA graph; A/B/A; real-GEMM warmup; no sleeps", output_check="synthetic activations with checkpoint weights" if args.model_dir else "synthetic operands only")

    weight_index = None
    weight_sources = []
    if args.model_dir:
        with open(os.path.join(args.model_dir, "model.safetensors.index.json")) as f:
            weight_index = json.load(f)["weight_map"]

    def checkpoint_tensor(key):
        from safetensors import safe_open
        filename = os.path.join(args.model_dir, weight_index[key])
        with safe_open(filename, framework="pt", device="cuda") as f:
            value = f.get_tensor(key)
        weight_sources.append(dict(key=key, file=filename, checkpoint_dtype=str(value.dtype), shape=list(value.shape)))
        if value.dtype not in (torch.bfloat16, torch.float32, torch.float16):
            raise ValueError(f"Expected dense BF16/FP32 source for {key}; got {value.dtype}, refusing unscaled cast")
        return value.to(torch.bfloat16)

    def load_weight(name):
        layer = args.dsa_layer if name.startswith(("dsa_", "idx_")) or name in ("qabs", "wuv") else args.kda_layer
        prefix = f"language_model.model.layers.{layer}."
        attn = prefix + "self_attn."
        mlp = prefix + "block_sparse_moe."
        names = {
            "kda_qkvg": [attn + x + "_proj.weight" for x in ("q", "k", "v", "g")],
            "kda_fa": [attn + "f_a_proj.weight"],
            "kda_b": [attn + "b_proj.weight"],
            "kda_fb": [attn + "f_b_proj.weight"],
            "kda_o": [attn + "o_proj.weight"],
            "sh_gu": [mlp + "shared_experts." + x + "_proj.weight" for x in ("gate", "up")],
            "sh_dn": [mlp + "shared_experts.down_proj.weight"],
            "router": [mlp + "gate.weight"],
            "lat_dn": [mlp + "routed_expert_down_proj.weight"],
            "lat_up": [mlp + "routed_expert_up_proj.weight"],
            "dsa_qkva": [attn + "q_a_proj.weight", attn + "kv_a_proj_with_mqa.weight"],
            "dsa_qb": [attn + "q_b_proj.weight"],
            "idx_wq": [attn + "indexer.wq_b.weight"],
            "idx_wk": [attn + "indexer.wk.weight"],
            "idx_w": [attn + "indexer.weights_proj.weight"],
            "dsa_gate": [attn + "g_proj.weight"],
            "dsa_o": [attn + "o_proj.weight"],
            "qabs": [attn + "kv_b_proj.weight"],
            "wuv": [attn + "kv_b_proj.weight"],
        }
        tensors = [checkpoint_tensor(k) for k in names[name]]
        value = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)
        if name in ("qabs", "wuv"):
            wk, wv = value.unflatten(0, (-1, 256)).split([128, 128], dim=1)
            return wk.transpose(1, 2).contiguous().transpose(1, 2) if name == "qabs" else wv.contiguous().transpose(1, 2)
        _, N, K, _, logical_n = SHAPES[name]
        if tuple(value.shape) != (logical_n, K):
            raise ValueError(f"Checkpoint shape mismatch for {name}: {tuple(value.shape)} vs {(logical_n, K)}")
        if N != logical_n:
            value = F.pad(value, (0, 0, 0, N - logical_n))
        return value.contiguous()

    def mx_activation(x):
        from flashinfer import mxfp8_quantize
        try:
            from flashinfer import SfLayout
            return mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32, backend="cute-dsl", sf_swizzle_layout=SfLayout.layout_128x4)
        except ImportError:
            return mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32, backend="cute-dsl")

    def mx_weight(x, logical_n):
        # Exact code/rounding of fp8_utils.mxfp8_quantize_modelopt at 63be424223.
        # Importing the served function also verifies that the mounted overlay
        # has the expected load-time conversion, rather than activation mxq.
        from sglang.srt.layers.quantization.fp8_utils import mxfp8_quantize_modelopt
        from flashinfer import block_scale_interleave
        q, scale = mxfp8_quantize_modelopt(x[:logical_n])
        if logical_n < x.shape[0]:
            qpad = torch.zeros(x.shape, device=device, dtype=torch.uint8)
            qpad[:logical_n] = q.view(torch.uint8)
            spad = torch.zeros((x.shape[0], scale.shape[1]), device=device, dtype=torch.uint8)
            spad[:logical_n] = scale
            q, scale = qpad.view(torch.float8_e4m3fn), spad
        return q, block_scale_interleave(scale.contiguous()).contiguous()

    def random_bf(shape, weight=False):
        x = torch.randn(shape, device=device, dtype=torch.bfloat16)
        if weight:
            x.mul_(0.02)
        return x

    def make_operands(kind, N, K, logical_n=None, nrot=None, raw_weight=None):
        qbytes = 1 + 1 / 32 if kind == "mx" else 2
        operand_bytes = (M * K + N * K) * qbytes
        if nrot is None:
            nrot = max(2, min(args.max_rotations, math.ceil(args.rotation_mb * 1e6 / operand_bytes)))
        operands = []
        for _ in range(nrot):
            x = random_bf((M, K))
            w = raw_weight.clone() if raw_weight is not None else random_bf((N, K), True)
            if kind == "mx":
                xq, xs = mx_activation(x)
                wq, ws = mx_weight(w, N if logical_n is None else logical_n)
                operands.append((xq, wq, xs, ws))
            else:
                operands.append((x, w, None, None))
        cache = dict(policy="rotate both X and W; output reused by graph allocator; no artificial flush",
                     rotations=nrot, active_operand_bytes_per_rotation=operand_bytes,
                     rotated_operand_bytes=operand_bytes * nrot,
                     exceeds_132MB=operand_bytes * nrot > 132e6,
                     note="capacity rotation is not a guarantee of every individual load missing L2")
        return operands, cache

    @contextlib.contextmanager
    def blas(backend):
        torch.backends.cuda.preferred_blas_library("cublaslt" if backend == "lt" else "cublas")
        try:
            yield
        finally:
            torch.backends.cuda.preferred_blas_library("cublas")

    def call_linear(kind, operands, backend):
        out_dtype = torch.float32 if kind == "bf32" else torch.bfloat16
        if backend == "lt_pin":
            if kind == "bf32":
                from kimi_r1210_lt_workspace import WORKSPACE_BYTES, make_call, module
                extra = {"out_dtype": torch.float32}
            else:
                from kimi_r1210_lt import make_call, module
                WORKSPACE_BYTES = 0
                extra = {}
            if not args.lt_pins:
                raise ValueError("lt_pin requires --lt-pins")
            with open(args.lt_pins) as handle:
                descriptor = json.load(handle)[args.worker]
            calls = [make_call(x, w, descriptor, sx=xs, sw=ws, **extra)
                     for x, w, xs, ws in operands]
            def call(i):
                return calls[i]()
            call.metadata = dict(descriptor_hex=descriptor, cublaslt_version=module().lt_version(),
                                 source="explicit confirmation pin", info=calls[0].info)
            if kind == "bf32":
                call.metadata.update(workspace_limit_bytes=WORKSPACE_BYTES,
                                     workspace_required_bytes=calls[0].info[-1],
                                     output_dtype="float32")
            return call
        if backend == "dg_mx":
            from kimi_r1210_gemm_tactics import make_deepgemm_mxfp8
            calls = [make_deepgemm_mxfp8(x, w, xs, ws) for x, w, xs, ws in operands]
            def call(i):
                return calls[i]()
            call.metadata = dict(source="served DeepGEMM scale pack and fp8_fp4_gemm_nt recipe", **calls[0].metadata)
            return call
        if backend.startswith("fi_"):
            from flashinfer import mm_mxfp8
            def call(i):
                x, w, xs, ws = operands[i]
                wt_scale = ws.t() if ws.ndim == 2 else ws
                return mm_mxfp8(x, w.t(), xs, wt_scale, out_dtype=out_dtype, use_8x4_sf_layout=False, backend=backend[3:])
            return call
        if backend == "dg":
            import deep_gemm
            def call(i):
                x, w, _, _ = operands[i]
                y = torch.empty((M, w.shape[0]), device=device, dtype=out_dtype)
                deep_gemm.bf16_gemm_nt(x, w, y)
                return y
            return call
        if backend.startswith("splitk"):
            split = int(backend[6:])
            def call(i):
                x, w, _, _ = operands[i]
                K, N = x.shape[1], w.shape[0]
                xp = x.view(M, split, K // split).transpose(0, 1)
                wp = w.view(N, split, K // split).permute(1, 2, 0)
                return torch.bmm(xp, wp, out_dtype=torch.float32).sum(0).to(out_dtype)
            return call
        def call(i):
            x, w, xs, ws = operands[i]
            if kind == "mx":
                return torch._scaled_mm(x, w.t(), scale_a=xs.view(E8), scale_b=ws.view(E8), out_dtype=out_dtype)
            if kind == "bf32":
                return torch.mm(x, w.t(), out_dtype=torch.float32)
            return F.linear(x, w)
        return call

    def clone_output(value):
        if isinstance(value, (list, tuple)):
            return [clone_output(x) for x in value]
        return value.clone()

    def passed_numerics(value):
        if isinstance(value, list):
            return all(passed_numerics(x) for x in value)
        return value["passed"]

    def numerics(ref, output):
        if isinstance(ref, (list, tuple)):
            return [numerics(r, y) for r, y in zip(ref, output)]
        if ref.shape != output.shape or ref.dtype != output.dtype:
            return dict(passed=False, ref_shape=list(ref.shape), output_shape=list(output.shape), ref_dtype=str(ref.dtype), output_dtype=str(output.dtype))
        # Chunk wide outputs to bound FP32 temporaries (qkvg output is >1 GB).
        bitwise = True
        finite = True
        max_abs = max_rel = sq_error = sq_ref = 0.0
        mismatches = 0
        for start in range(0, ref.shape[0], 128):
            r, y = ref[start:start + 128], output[start:start + 128]
            bitwise &= bool(torch.equal(r.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)))
            rf, yf = r.float(), y.float()
            diff = (rf - yf).abs()
            finite &= bool(torch.isfinite(rf).all() and torch.isfinite(yf).all())
            max_abs = max(max_abs, diff.max().item())
            max_rel = max(max_rel, (diff / rf.abs().clamp_min(1e-6)).max().item())
            mismatches += (diff > args.atol + args.rtol * rf.abs()).sum().item()
            sq_error += diff.square().sum().item()
            sq_ref += rf.square().sum().item()
        relative_l2 = math.sqrt(sq_error / max(sq_ref, 1e-30))
        return dict(bitwise=bitwise, finite=finite,
                    max_abs=max_abs if math.isfinite(max_abs) else None,
                    max_rel_floor_1e6=max_rel if math.isfinite(max_rel) else None,
                    relative_l2=relative_l2 if math.isfinite(relative_l2) else None,
                    mismatches_at_tolerance=mismatches, rtol=args.rtol, atol=args.atol,
                    passed=finite and mismatches == 0, dtype=str(ref.dtype), elements=ref.numel())

    def graph_of(fn, nrot, backend):
        with blas(backend):
            for i in range(nrot):
                fn(i)
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for i in range(nrot):
                fn(i)
            end.record()
            end.synchronize()
            one_ms = start.elapsed_time(end) / nrot
            # >=2 ms of actual GEMMs per replay keeps enqueue overhead small.
            calls = nrot * max(1, min(128 // nrot, math.ceil(2.0 / max(one_ms * nrot, 1e-3))))
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                # Initialize stream-local BLAS handles before capture.
                for i in range(nrot):
                    fn(i)
                stream.synchronize()
                with torch.cuda.graph(graph, stream=stream):
                    for j in range(calls):
                        fn(j % nrot)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        return graph, calls

    def graph_block(graph, calls, minimum_s):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        estimate = max(start.elapsed_time(end), 0.001)
        replays = max(1, math.ceil(minimum_s * 1000.0 / estimate * 1.05))
        # Adapt after clocks settle, keeping each accepted block >= minimum_s.
        while True:
            wall_start = time.time()
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            elapsed_ms = start.elapsed_time(end)
            wall_end = time.time()
            if elapsed_ms >= minimum_s * 1000:
                break
            replays = math.ceil(replays * minimum_s * 1000 / max(elapsed_ms, 0.001) * 1.05)
        return dict(ms=elapsed_ms / (replays * calls), block_ms=elapsed_ms,
                    replays=replays, calls_per_replay=calls, calls=replays * calls,
                    unix_start=wall_start, unix_end=wall_end,
                    gpu_duty_fraction=elapsed_ms / (1000 * (wall_end - wall_start)))

    def measure(base, alt, nrot, backend, metadata):
        with blas("served"):
            ref = clone_output(base(0))
        with blas(backend):
            other = alt(0)
        check = numerics(ref, other)
        del ref, other
        emit(args, kind="numerics", shape=args.worker, backend=backend, numerics=check)
        ga, na = graph_of(base, nrot, "served")
        gb, nb = (ga, na) if backend == "served" else graph_of(alt, nrot, backend)
        warm = {"served": graph_block(ga, na, args.warmup_seconds)}
        if backend != "served":
            warm[backend] = graph_block(gb, nb, args.warmup_seconds)
        samples, deltas = [], []
        for r in range(args.rounds):
            a0 = graph_block(ga, na, args.seconds)
            if backend == "served":
                samples.append(dict(round=r, served=a0))
            else:
                b = graph_block(gb, nb, args.seconds)
                a1 = graph_block(ga, na, args.seconds)
                delta = (a0["ms"] + a1["ms"]) / 2 - b["ms"]
                deltas.append(delta)
                samples.append(dict(round=r, served_before=a0, alternative=b, served_after=a1, paired_delta_ms=delta))
        served = [x["served"]["ms"] for x in samples] if backend == "served" else [(x["served_before"]["ms"] + x["served_after"]["ms"]) / 2 for x in samples]
        alternatives = served if backend == "served" else [x["alternative"]["ms"] for x in samples]
        emit(args, kind="gemm", shape=args.worker, backend=backend, M=M,
             served_ms=statistics.median(served), served_range_ms=[min(served), max(served)],
             best_ms=statistics.median(alternatives), alternative_range_ms=[min(alternatives), max(alternatives)],
             paired_delta_ms=statistics.median(deltas) if deltas else 0,
             paired_delta_range_ms=[min(deltas), max(deltas)] if deltas else [0, 0],
             estimated_pp1_delta_ms=statistics.median(deltas) * metadata["pp1_calls"] if deltas else 0,
             warmup=warm, raw_rounds=samples, numerics=check, weight_sources=weight_sources,
             alternative_metadata=getattr(alt, "metadata", {}), **metadata)

    def scan_alternatives(kind, operands, backend, base):
        """Screen bounded explicit candidates, then return one for full A/B/A.

        Screening is selection evidence only: each candidate first runs real
        GEMMs for >=2s, then short repeats. Up to scan_topk passing leaders are
        rebuilt and each gets measure()'s >=2s warmup and >=3 full A/B/A rounds.
        """
        specs = []
        source = None
        if backend in ("lt_scan", "lt_workspace"):
            workspace_mode = backend == "lt_workspace"
            if workspace_mode:
                from kimi_r1210_lt_workspace import WORKSPACE_BYTES, make_call, module
            else:
                from kimi_r1210_lt import make_call, module
                WORKSPACE_BYTES = 0
            x0, w0, _, _ = operands[0]
            lt = module()
            if workspace_mode:
                descriptors = lt.lt_candidates(w0.shape[0], w0.shape[1], M, kind == "mx",
                                                kind == "bf32", WORKSPACE_BYTES,
                                                args.scan_heuristics, args.scan_vary)
            else:
                descriptors = lt.lt_candidates(w0.shape[0], w0.shape[1], M,
                                                kind == "mx", args.scan_heuristics, args.scan_vary)
            source = ("weizha dh-43e3b7ef61 specialized_prefill/gemm_tactics.py; "
                      "r1210 32MiB workspace, split-K/cluster/raster enumeration" if workspace_mode else
                      "weizha dh-43e3b7ef61 specialized_prefill/gemm_tactics.py; r1210 zero-workspace heuristic enumeration")
            library_version = lt.lt_version()
            pin = VLLM_PINS.get(("bf16", w0.shape[0], w0.shape[1])) if kind == "bf" else None
            # Pins go first so they are tested even at a small bounded budget.
            origins = {}
            if pin is not None:
                if library_version // 100 == 1308:
                    origins[pin] = "vllm_record_pin"
                else:
                    emit(args, kind="scan_pin_skipped", shape=args.worker, backend=backend,
                         library_version=library_version, required_minor=1308)
            for descriptor in descriptors:
                origins.setdefault(descriptor, "heuristic_or_cluster_raster_mutation")
            for index, (descriptor, origin) in enumerate(list(origins.items())[:args.scan_limit]):
                metadata = dict(candidate_index=index, descriptor_hex=descriptor,
                                backend="cublaslt", heuristic_seeds=args.scan_heuristics,
                                vary_cluster_raster=args.scan_vary, origin=origin,
                                cublaslt_version=library_version,
                                workspace_limit_bytes=WORKSPACE_BYTES,
                                output_dtype="float32" if kind == "bf32" else "bfloat16")
                def build(descriptor=descriptor, metadata=metadata):
                    extra = {"out_dtype": torch.float32 if kind == "bf32" else torch.bfloat16} if workspace_mode else {}
                    calls = [make_call(x, w, descriptor, sx=xs, sw=ws, **extra)
                             for x, w, xs, ws in operands]
                    fields = ("algo_id", "tile_id", "stages_id", "split_k", "cluster_shape_id")
                    if workspace_mode:
                        fields += ("cta_swizzle", "workspace_required_bytes")
                    info = dict(zip(fields, calls[0].info))
                    def call(i):
                        return calls[i]()
                    call.metadata = dict(source=source, **metadata, **info)
                    return call
                specs.append((metadata, build))
        else:
            from kimi_r1210_gemm_tactics import get_flashinfer_tactic_candidates
            source = "installed FlashInfer gemm_base explicit runner/tactic API"
            collections = []
            for fi_backend in args.scan_fi_backends.split(","):
                try:
                    groups = [get_flashinfer_tactic_candidates(x, w, xs, ws, backend=fi_backend)
                              for x, w, xs, ws in operands]
                    if not groups or not groups[0]:
                        raise RuntimeError("No feasible explicit tactics")
                    if any(len(group) != len(groups[0]) for group in groups):
                        raise RuntimeError("Tactic list changed across same-shaped rotations")
                    collections.append((fi_backend, groups))
                except Exception as exc:
                    emit(args, kind="scan_backend_error", shape=args.worker, backend=backend,
                         candidate_backend=fi_backend, error=repr(exc))
            # Round-robin avoids consuming the budget entirely in the first
            # backend while leaving the other installed backends unexamined.
            for candidate_index in range(max((len(groups[0]) for _, groups in collections), default=0)):
                for fi_backend, groups in collections:
                    if candidate_index >= len(groups[0]):
                        continue
                    metadata = dict(candidate_index=candidate_index, **groups[0][candidate_index].metadata)
                    def build(groups=groups, index=candidate_index, metadata=metadata):
                        calls = [group[index] for group in groups]
                        def call(i):
                            return calls[i]()
                        call.metadata = dict(source=source, **metadata)
                        return call
                    specs.append((metadata, build))
                    if len(specs) >= args.scan_limit:
                        break
                if len(specs) >= args.scan_limit:
                    break
        emit(args, kind="scan_start", shape=args.worker, backend=backend, candidate_count=len(specs),
             scan_limit=args.scan_limit, source=source, screen_reps=max(3, args.rounds),
             screen_min_seconds=args.scan_seconds,
             screen_warmup_min_seconds=args.scan_warmup_seconds, confirm_topk=args.scan_topk,
             timing_scope="candidate selection, not final gain")
        if not specs:
            raise RuntimeError(f"{backend}: no available candidates")
        # Clone before any candidate can overwrite a reusable output buffer.
        reference = clone_output(base(0))
        graph, calls = graph_of(base, len(operands), "served")
        graph_block(graph, calls, args.warmup_seconds)
        del graph
        records = []
        eligible_candidates = []
        for index, (metadata, builder) in enumerate(specs):
            call = graph = None
            try:
                call = builder()
                output = call(0)
                check = numerics(reference, output)
                del output
                graph, calls = graph_of(call, len(operands), backend)
                screen_warmup = graph_block(graph, calls, args.scan_warmup_seconds)
                samples = [graph_block(graph, calls, args.scan_seconds)
                           for _ in range(max(3, args.rounds))]
                median = statistics.median(sample["ms"] for sample in samples)
                row = dict(index=index, candidate=getattr(call, "metadata", metadata),
                           screen_ms=median,
                           screen_range_ms=[min(sample["ms"] for sample in samples),
                                            max(sample["ms"] for sample in samples)],
                           screen_warmup=screen_warmup,
                           screen_warmup_min_seconds=args.scan_warmup_seconds,
                           raw_screen_rounds=samples, numerics=check,
                           eligible=passed_numerics(check))
                if row["eligible"]:
                    eligible_candidates.append((median, index, builder, row["candidate"]))
            except Exception as exc:
                row = dict(index=index, candidate=metadata, error=repr(exc), eligible=False)
            finally:
                # Release each captured LT candidate's output buffers before
                # building the next. FlashInfer runners share their outputs.
                del graph, call
            records.append(row)
            emit(args, kind="scan_candidate", shape=args.worker, backend=backend, **row)
        del reference
        if not eligible_candidates:
            raise RuntimeError(f"{backend}: no candidate passed output tolerance")
        leaders = sorted(eligible_candidates, key=lambda item: (item[0], item[1]))[:args.scan_topk]
        confirmations = []
        for rank, (_, index, builder, candidate) in enumerate(leaders, 1):
            emit(args, kind="scan_selected", shape=args.worker, backend=backend,
                 screen_rank=rank, confirm_count=len(leaders), index=index, candidate=candidate)
            confirmations.append((builder, dict(source=source, selected_index=index,
                                  selected_candidate=candidate, screen_rank=rank,
                                  confirm_count=len(leaders), screen_all=records,
                                  screen_warmup_min_seconds=args.scan_warmup_seconds,
                                  screen_timing_is_final=False)))
        return confirmations

    name, backend = args.worker, args.worker_backend
    if name in CONCAT:
        parts = CONCAT[name]
        specs = [SHAPES[p] for p in parts]
        kind, K = specs[0][0], specs[0][2]
        if any(spec[2] != K for spec in specs):
            raise ValueError("Concatenated projections must share the same input K")
        # Mixed BF16/FP32 output fusion computes FP32 then casts BF16 parts;
        # cast traffic is included and every slice is compared to its own base.
        concat_kind = "bf32" if any(s[0] == "bf32" for s in specs) else kind
        widths = [s[1] for s in specs]
        total = sum(widths)
        real_parts = [load_weight(p) for p in parts] if args.model_dir else None
        real_full = torch.cat(real_parts, dim=0) if real_parts is not None else None
        full, cache = make_operands(concat_kind, total, K, raw_weight=real_full)
        separate = [[] for _ in specs]
        for i, (x, w, xs, ws) in enumerate(full):
            if kind == "mx":
                # Need pre-quantization data to make padded beta exactly match.
                raw = real_full.clone() if real_full is not None else random_bf((total, K), True)
                wparts, qparts, scaleparts = [], [], []
                offset = 0
                for spec, width in zip(specs, widths):
                    part = raw[offset:offset + width].clone()
                    if spec[4] < width:
                        part[spec[4]:] = 0
                    q, sf = mx_weight(part, spec[4])
                    wparts.append(part)
                    qparts.append(q)
                    scaleparts.append(sf)
                    offset += width
                fused_q, fused_sf = mx_weight(torch.cat(wparts), total)
                full[i] = (x, fused_q, xs, fused_sf)
                for j in range(len(parts)):
                    separate[j].append((x, qparts[j], xs, scaleparts[j]))
            else:
                offset = 0
                for j, width in enumerate(widths):
                    separate[j].append((x, w[offset:offset + width].contiguous(), None, None))
                    offset += width
        fns = [call_linear(spec[0], ops, "served") for spec, ops in zip(specs, separate)]
        fused = call_linear(concat_kind, full, "served")
        def base(i):
            return [fn(i) for fn in fns]
        def alt(i):
            y = fused(i)
            chunks = y.split(widths, dim=-1)
            outputs = [part.to(torch.float32 if spec[0] == "bf32" else torch.bfloat16)
                       for part, spec in zip(chunks, specs)]
            # Baseline linears return dense output matrices. Include packing
            # copies unless explicitly measuring the changed-stride lower bound.
            return [part.contiguous() for part in outputs] if backend == "concat" else outputs
        measure(base, alt, len(full), backend, dict(dtype=concat_kind, N=total, K=K, pp1_calls=specs[0][3], parts=parts, cache=cache,
                output_packing_included=backend == "concat",
                output_row_strides=widths if backend == "concat" else [total] * len(widths),
                fusion_includes=("single GEMM, required dtype casts and dense output copies"
                                 if backend == "concat" else
                                 "single GEMM and casts; changed output strides require consumer validation")))
    elif SHAPES[name][0] == "bmm":
        _, N, K, count, _ = SHAPES[name]
        H = 96
        operands = []
        real_weight = load_weight(name) if args.model_dir else None
        for _ in range(2):
            if name == "qabs":
                x = random_bf((M, H, 192))[..., :128].transpose(0, 1)
                w = real_weight.clone(memory_format=torch.preserve_format) if real_weight is not None else random_bf((H, 512, 128), True).transpose(1, 2)
            else:
                x = random_bf((M, 128, 512))[:, :H, :].transpose(0, 1)
                w = real_weight.clone(memory_format=torch.preserve_format) if real_weight is not None else random_bf((H, 128, 512), True).transpose(1, 2)
            operands.append((x, w))
        outputs = [torch.empty((M, H, N), device=device, dtype=torch.bfloat16) for _ in operands]
        def out_strided(i):
            x, w = operands[i]
            return torch.bmm(x, w, out=outputs[i].transpose(0, 1))
        def out_contiguous(i):
            x, w = operands[i]
            return torch.bmm(x, w)
        base = out_contiguous if name == "qabs" else out_strided
        if backend in ("outT", "outC"):
            alt = out_strided if name == "qabs" else out_contiguous
        elif backend == "outT_pack":
            def alt(i):
                return out_strided(i).contiguous()
        elif backend == "outC_pack":
            def alt(i):
                return out_contiguous(i).transpose(0, 1).contiguous().transpose(0, 1)
        else:
            alt = base
        operand_bytes = 2 * (M * H * K + H * K * N)
        measure(base, alt, 2, backend, dict(dtype="bf", N=N, K=K, batch=H, pp1_calls=count,
                flops=2 * M * N * K * H, cold_io_bytes=operand_bytes + 2 * M * H * N,
                cache=dict(policy="two rotated strided activations and weights; no artificial flush", rotations=2,
                           rotated_operand_bytes=2 * operand_bytes, exceeds_132MB=2 * operand_bytes > 132e6),
                input_strides=list(operands[0][0].stride()), weight_strides=list(operands[0][1].stride()),
                backing_heads=128 if name == "wuv" else H,
                output_packing_included=backend in ("outT_pack", "outC_pack"),
                layout_note=("alternative output layout consumer conversion excluded" if backend in ("outT", "outC") else
                             "alternative GEMM plus copy restoring served output strides" if backend in ("outT_pack", "outC_pack") else
                             "served strided views")))
    else:
        kind, N, K, count, logical_n = SHAPES[name]
        real_weight = load_weight(name) if args.model_dir else None
        operands, cache = make_operands(kind, N, K, logical_n, raw_weight=real_weight)
        output_bytes = M * N * (4 if kind == "bf32" else 2)
        base = call_linear(kind, operands, "served")
        if backend in ("lt_scan", "lt_workspace", "fi_scan"):
            confirmations = scan_alternatives(kind, operands, backend, base)
        else:
            confirmations = [(lambda: call_linear(kind, operands, backend), None)]
        for builder, scan in confirmations:
            # Build one leader at a time to bound output/workspace memory.
            alternative = builder()
            measure(base, alternative, len(operands), backend,
                    dict(scan=scan, dtype=kind, output_dtype="float32" if kind == "bf32" else "bfloat16", N=N, logical_N=logical_n, K=K,
                         pp1_calls=count, flops=2 * M * N * K,
                         cold_io_bytes=(M * K + N * K) * (1 + 1 / 32 if kind == "mx" else 2) + output_bytes,
                         cache=cache, epilogue="none; beta padding remains physical and output is logically sliced"))
            del alternative


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.worker:
        try:
            worker(arguments)
        except Exception as exc:
            emit(arguments, kind="error", shape=arguments.worker, backend=arguments.worker_backend,
                 error=repr(exc), traceback=traceback.format_exc())
            sys.exit(1)
    else:
        main(arguments)
