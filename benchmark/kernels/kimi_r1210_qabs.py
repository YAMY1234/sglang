#!/usr/bin/env python3
"""Standalone actual Kimi no-RoPE TRTLLM q_prebuilt projection chain.

KimiK3MLAAttention passes skip_rope=True, so rotary_emb is None and the served
DSA backend uses q_prebuilt: BF16 bmm -> concat_and_cast_q_fp8_heads into a
persistent [M,128,576] FP8 buffer. Padded heads are zeroed once at allocation.
The candidate is the existing absorbed_bmm_concat_cast_q_fp8 writing the same
layout directly. The 64 q_pe columns are unrotated in BOTH arms. KV is unchanged
and excluded. No attention kernel, indexer or model dispatch is modified.
Every output byte, including the persistent zero head padding, is checked.

Run on one claimed GPU inside the served image, with the worktree on PYTHONPATH:
  python kimi_r1210_qabs.py out.jsonl --model-dir /weights --layers 15
Only checkpoint weights are real; q_lora activations are synthetic.
Results are projection-chain estimates, not full-layer accuracy.
"""
import argparse
import datetime
import hashlib
import inspect
import json
import math
import os
import statistics
import subprocess
import time
import traceback


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--layers", default="15")
    parser.add_argument("--m", type=int, default=16384)
    parser.add_argument("--rotations", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=0.2)
    parser.add_argument("--warmup-seconds", type=float, default=2.0)
    parser.add_argument("--configs", default="128x128,128x64,64x128")
    parser.add_argument("--seed", type=int, default=1210)
    parser.add_argument("--physical-gpu", default=os.environ.get("GPOOL_GPUS", os.environ.get("CUDA_VISIBLE_DEVICES", "0")).split(",")[0])
    args = parser.parse_args()
    if args.m <= 0 or args.rotations < 2 or args.rounds < 3 or args.seconds < 0.2 or args.warmup_seconds < 2:
        parser.error("require M>0, rotations>=2, rounds>=3, seconds>=0.2, warmup>=2")
    return args


def emit(args, **row):
    row.update(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), unix_s=time.time())
    line = json.dumps(row, allow_nan=False)
    with open(args.out, "a") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def run(args):
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from sglang.kernels.ops.attention import mla_qk_prep

    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.preferred_blas_library("cublas")
    M, H, K, N, R, PAD = args.m, 96, 128, 512, 64, 128
    bf, fp8, device = torch.bfloat16, torch.float8_e4m3fn, "cuda"
    with open(os.path.join(args.model_dir, "model.safetensors.index.json")) as handle:
        index = json.load(handle)["weight_map"]

    def source(function):
        path = inspect.getfile(inspect.unwrap(function))
        with open(path, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        return dict(path=path, sha256=digest, signature=str(inspect.signature(function)))

    emit(args, kind="environment", gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
         torch=torch.__version__, cuda=torch.version.cuda, host=os.uname().nodename,
         cvd=os.environ.get("CUDA_VISIBLE_DEVICES"), physical_gpu=args.physical_gpu,
         base_commit="63be424223", harness_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
         M=M, heads=H, kv_rank=N, nope=K, rope=R,
         seed=args.seed, triton_default_fp_fusion=os.environ.get("TRITON_DEFAULT_FP_FUSION", "unset"),
         fixture="checkpoint q_b and kv_b; synthetic q_lora activations; Kimi skip_rope=True",
         source={"fused_absorb": source(mla_qk_prep.absorbed_bmm_concat_cast_q_fp8),
                 "served_concat_cast": source(mla_qk_prep.concat_and_cast_q_fp8_heads)},
         scope="actual Kimi no-RoPE q_prebuilt: qabs+FP8 concat into persistent zero-padded Q; KV unchanged and excluded",
         served_path="kimi_k3.py skip_rope=True; forward_mla.py BF16 bmm; dsa_backend.py _trtllm_q_fp8",
         supersedes="qabs2 tested a non-Kimi RoPE/fallback-padding chain and is excluded from served performance claims")

    def load_weight(key):
        path = os.path.join(args.model_dir, index[key])
        with safe_open(path, framework="pt", device="cuda") as handle:
            value = handle.get_tensor(key)
        if value.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"Refusing unscaled cast of {key}: {value.dtype}")
        metadata = dict(key=key, file=path, shape=list(value.shape), checkpoint_dtype=str(value.dtype))
        return value.to(bf), metadata

    def clone_outputs(outputs):
        return tuple(value.clone() for value in outputs)

    def compare(reference, actual):
        result = []
        for label, ref, out in zip(("Q_padded",), reference, actual):
            if ref.shape != out.shape or ref.dtype != out.dtype:
                result.append(dict(output=label, bitwise=False, error="shape or dtype mismatch",
                                   ref_shape=list(ref.shape), out_shape=list(out.shape),
                                   ref_dtype=str(ref.dtype), out_dtype=str(out.dtype)))
                continue
            different = 0
            max_abs = 0.0
            finite = True
            sq_error = sq_ref = 0.0
            for begin in range(0, ref.shape[0], 128):
                a, b = ref[begin:begin + 128].contiguous(), out[begin:begin + 128].contiguous()
                different += int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
                af, bf_ = a.float(), b.float()
                finite &= bool(torch.isfinite(af).all() and torch.isfinite(bf_).all())
                delta = (af - bf_).abs()
                max_abs = max(max_abs, float(delta.max()))
                sq_error += float(delta.square().sum())
                sq_ref += float(af.square().sum())
            result.append(dict(output=label, bitwise=different == 0, differing_bytes=different,
                               total_bytes=ref.numel(), finite=finite,
                               max_abs=max_abs if math.isfinite(max_abs) else None,
                               relative_l2=math.sqrt(sq_error / max(sq_ref, 1e-30)) if math.isfinite(sq_error) else None))
        return result

    def make_graph(fn):
        for i in range(args.rotations):
            fn(i)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for i in range(args.rotations):
            fn(i)
        end.record()
        end.synchronize()
        one_ms = start.elapsed_time(end) / args.rotations
        calls = args.rotations * max(1, math.ceil(2.0 / max(one_ms * args.rotations, 1e-3)))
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

    def block(graph, calls, minimum_s):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        replays = max(1, math.ceil(minimum_s * 1050 / max(start.elapsed_time(end), 0.001)))
        while True:
            wall_start = time.time()
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            end.synchronize()
            elapsed = start.elapsed_time(end)
            wall_end = time.time()
            if elapsed >= minimum_s * 1000:
                break
            replays = math.ceil(replays * minimum_s * 1050 / max(elapsed, 0.001))
        return dict(ms=elapsed / (replays * calls), block_ms=elapsed, calls=replays * calls,
                    calls_per_replay=calls, replays=replays, unix_start=wall_start,
                    unix_end=wall_end, gpu_duty_fraction=elapsed / ((wall_end - wall_start) * 1000))

    for layer in map(int, args.layers.split(",")):
        prefix = f"language_model.model.layers.{layer}.self_attn."
        kvb, kv_meta = load_weight(prefix + "kv_b_proj.weight")
        qb, qb_meta = load_weight(prefix + "q_b_proj.weight")
        wk, _ = kvb.unflatten(0, (-1, K + K)).split((K, K), dim=1)
        wk = wk.transpose(1, 2).contiguous().transpose(1, 2)
        if tuple(wk.shape) != (H, K, N) or tuple(qb.shape) != (H * (K + R), 1536):
            raise ValueError("Checkpoint does not match served PP1 absorbed-Q shape")
        operands = []
        for rotation in range(args.rotations):
            q_lora = torch.randn((M, 1536), device=device, dtype=bf)
            q = F.linear(q_lora, qb).view(M, H, K + R)
            operands.append((q[..., :K], q[..., K:], wk.clone(memory_format=torch.preserve_format)))
        del q_lora, q, qb, kvb, wk
        # Mirrors _trtllm_q_fp8: zero padding once, then overwrite active heads.
        served_q = [torch.zeros((M, PAD, N + R), dtype=fp8, device=device)
                    for _ in operands]
        candidate_q = [torch.zeros_like(value) for value in served_q]
        first = operands[0]
        operand_bytes = sum(t.numel() * t.element_size() for t in first)
        emit(args, kind="fixture", layer=layer, weights=[kv_meta, qb_meta], rotations=args.rotations,
             strides={name: list(value.stride()) for name, value in zip(("q_nope", "q_pe_unrotated", "w_kc"), first)},
             shapes={name: list(value.shape) for name, value in zip(("q_nope", "q_pe_unrotated", "w_kc"), first)},
             output_shape=[M, PAD, N + R], padded_heads_initialized_once=True,
             rotated_logical_operand_bytes=operand_bytes * args.rotations,
             cache_note="rotates activations and checkpoint weight copies; no artificial flush; not a guarantee every load misses L2")

        def served(i):
            qn, qr, weight = operands[i]
            absorbed = torch.bmm(qn.transpose(0, 1), weight).transpose(0, 1)
            return (mla_qk_prep.concat_and_cast_q_fp8_heads(served_q[i], absorbed, qr),)

        ga, na = make_graph(served)
        for config in args.configs.split(","):
            bm, bn = map(int, config.split("x"))
            def candidate(i):
                qn, qr, weight = operands[i]
                q8 = candidate_q[i]
                mla_qk_prep.absorbed_bmm_concat_cast_q_fp8(q8, qn, weight, qr, H, block_m=bm, block_n=bn)
                return (q8,)

            try:
                checks = []
                for rotation in range(args.rotations):
                    reference = clone_outputs(served(rotation))
                    actual = candidate(rotation)
                    checks.append(dict(rotation=rotation, outputs=compare(reference, actual)))
                    del reference, actual
                all_exact = all(part["bitwise"] and part.get("finite", False) for row in checks for part in row["outputs"])
                emit(args, kind="numerics", layer=layer, config=config, bitwise=all_exact, checks=checks)
                gb, nb = make_graph(candidate)
                warmup = dict(served=block(ga, na, args.warmup_seconds), alternative=block(gb, nb, args.warmup_seconds))
                samples, deltas, served_ms, alternative_ms = [], [], [], []
                for repeat in range(args.rounds):
                    a0, b, a1 = block(ga, na, args.seconds), block(gb, nb, args.seconds), block(ga, na, args.seconds)
                    baseline = (a0["ms"] + a1["ms"]) / 2
                    delta = baseline - b["ms"]
                    served_ms.append(baseline)
                    alternative_ms.append(b["ms"])
                    deltas.append(delta)
                    samples.append(dict(round=repeat, served_before=a0, alternative=b, served_after=a1, paired_delta_ms=delta))
                emit(args, kind="qabs_chain", layer=layer, config=config, bitwise=all_exact, checks=checks,
                     served_ms=statistics.median(served_ms), served_range_ms=[min(served_ms), max(served_ms)],
                     alternative_ms=statistics.median(alternative_ms), alternative_range_ms=[min(alternative_ms), max(alternative_ms)],
                     paired_delta_ms=statistics.median(deltas), paired_delta_range_ms=[min(deltas), max(deltas)],
                     estimated_pp1_delta_ms=3 * statistics.median(deltas), pp1_calls=3,
                     stage_estimate_note="three identical-shape DSA chains; one-layer checkpoint sample, not measured stage effect",
                     warmup=warmup, raw_rounds=samples)
                del gb
            except Exception as exc:
                emit(args, kind="candidate_error", layer=layer, config=config, error=repr(exc), traceback=traceback.format_exc())
        del ga, operands, served_q, candidate_q
    emit(args, kind="done")


def main():
    args = arguments()
    sampler = None
    with open(args.out + ".smi.csv", "a") as stdout, open(args.out + ".smi.err", "a") as stderr:
        try:
            sampler = subprocess.Popen([
                "nvidia-smi", "-i", args.physical_gpu,
                "--query-gpu=timestamp,index,uuid,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits", "-lms", "200",
            ], stdout=stdout, stderr=stderr)
            run(args)
        except Exception as exc:
            emit(args, kind="error", error=repr(exc), traceback=traceback.format_exc())
            raise
        finally:
            if sampler is not None:
                sampler.terminate()
                sampler.wait(timeout=10)


if __name__ == "__main__":
    main()
