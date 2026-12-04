"""Kernel microbenchmarks for Qwen3.8-27B (Qwen3_5ForConditionalGeneration) on one H100, at the model's shapes.

Runs inside the SGLang image (see modal_kernels.py); this module imports only the stdlib at top level so the
local entrypoint can import it for `summarize`.

Sections (each runs in its own subprocess so a sticky CUDA error cannot take the others down):
  gemm  bf16 cuBLAS (F.linear, what UnquantizedLinearMethod runs on H100) vs SGLang's block-FP8 W8A8 path
        (whatever dispatch_w8a8_block_fp8_linear returns; on H100 = DeepGEMM incl. per-token-group activation
        quant), plus quant-only / GEMM-only / Triton / opt-in Hopper GEMV variants, for every projection shape and
        M in M_LIST; whole-model roll-up per forward.
  gdn   GDN chunked prefill: FlashInfer (SGLang's SM90 default with an fp32 state pool) and the Triton FLA kernel
        (what SGLang runs when the pool is bf16), fp32 vs bf16 state; Triton packed decode update, fp32 vs bf16.
  attn  FA3 (SGLang's default backend on H100) paged extend (8k query chunk vs 0-32k prefix) and decode,
        bf16 and fp8_e4m3 KV.
  mem   HBM copy bandwidth; copying Mamba state slots (what the prefix cache does to checkpoint GDN states).

    python3 -m kernel_bench --out /tmp/k.json [--sections gemm,gdn,attn,mem] [--quick]
    python3 -m kernel_bench --section gemm --out /tmp/g.json     # one section, in this process
    python3 -m kernel_bench --check                              # no GPU: imports + signatures of every entry point
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import traceback

# Compile only the DeepGEMM kernels for the M we run. With the default (1), the first call per (N, K) compiles
# every M in 1..16384 ("typically 10-20 mins"). Must be set before sglang is imported.
os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")
os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")  # what gdn_flashinfer.py sets before importing

# ---------------------------------------------------------------------------------------------------------------
# Model shapes (Qwen3.8-27B text config; checked against sglang/srt/models/qwen3_5.py)
# ---------------------------------------------------------------------------------------------------------------
HIDDEN, INTER, VOCAB = 5120, 17408, 248320
N_LAYERS, N_GDN, N_ATTN = 64, 48, 16
GDN_HK, GDN_HV, GDN_DK, GDN_DV, CONV_K = 16, 48, 128, 128, 4
KEY_DIM, VALUE_DIM = GDN_HK * GDN_DK, GDN_HV * GDN_DV  # 2048, 6144
CONV_DIM = 2 * KEY_DIM + VALUE_DIM  # 10240 (q, k, v after the conv; z bypasses it)
ATTN_HQ, ATTN_HKV, ATTN_D = 24, 4, 256
GDN_STATE_ELEMS = GDN_HV * GDN_DV * GDN_DK  # per layer per slot: [HV, V, K]

# name, N (out features), K (in features), instances per forward, FP8 in Qwen/Qwen3.8-27B-FP8
GEMM_SHAPES = [
    ("gdn.in_proj_qkvz", 2 * KEY_DIM + 2 * VALUE_DIM, HIDDEN, N_GDN, True),  # 16384 = q,k (2048 each) + v,z (6144 each)
    ("gdn.in_proj_ba", 2 * GDN_HV, HIDDEN, N_GDN, False),  # 96; in_proj_a/b are in modules_to_not_convert -> bf16
    ("gdn.out_proj", HIDDEN, VALUE_DIM, N_GDN, True),
    ("attn.qkv_proj", 2 * ATTN_HQ * ATTN_D + 2 * ATTN_HKV * ATTN_D, HIDDEN, N_ATTN, True),  # 14336 = q + gate + k + v
    ("attn.o_proj", HIDDEN, ATTN_HQ * ATTN_D, N_ATTN, True),
    ("mlp.gate_up_proj", 2 * INTER, HIDDEN, N_LAYERS, True),
    ("mlp.down_proj", HIDDEN, INTER, N_LAYERS, True),
    ("lm_head", VOCAB, HIDDEN, 1, False),  # bf16 in the FP8 checkpoint too; runs on #sequences rows, not #tokens
]
M_LIST = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
M_LIST_QUICK = [1, 8, 64, 512, 2048, 8192]
LM_HEAD_MAX_M = 1024
BLOCK = [128, 128]

GDN_PREFILL_T = [2048, 8192, 16384]
GDN_DECODE_B = [1, 8, 16, 32, 64]
GDN_CKPT_EVERY = 64  # mamba_cache_chunk_size() = max(FLA chunk 64, page_size 1): FlashInfer checkpoint grid when tracking
ATTN_EXTEND_Q = 8192  # chunked_prefill_size
ATTN_EXTEND_PREFIX = [0, 8192, 16384, 32768]
ATTN_DECODE_CTX = [2048, 20480, 40960]
ATTN_DECODE_B = [1, 8, 16, 32]
COPY_GB = [1, 2, 4]
SECTIONS = ["gemm", "gdn", "attn", "mem"]
SECTION_TIMEOUT_S = 2400


# ---------------------------------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------------------------------
class Bench:
    """CUDA-event timing: warmup, then per iteration [L2 flush] -> GPU spin -> start event -> fn -> end event.

    The spin (torch.cuda._sleep) keeps the GPU busy while the CPU enqueues fn, so host launch overhead (Python
    wrappers, JIT-cache lookups) is not inside the timed window, as under CUDA-graph replay. Median of >= `iters`
    iterations; slow cases (> max_total_ms / iters each) get fewer, never below min_iters.
    """

    def __init__(self, flush_mb: int = 256, spin_us: float = 1000.0):
        import torch

        self.torch = torch
        self.flush_buf = torch.empty(flush_mb << 20, dtype=torch.uint8, device="cuda")
        self.cycles_per_us = self._calibrate()
        self.spin_cycles = int(spin_us * self.cycles_per_us)

    def _calibrate(self) -> float:
        torch = self.torch
        torch.cuda._sleep(1000)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        cycles = 2_000_000
        s.record()
        torch.cuda._sleep(cycles)
        e.record()
        torch.cuda.synchronize()
        return cycles / max(s.elapsed_time(e) * 1e3, 1e-3)

    def time(self, fn, iters: int = 20, warmup: int = 3, flush: bool = True, min_iters: int = 5,
             max_total_ms: float = 6000.0) -> dict:
        torch = self.torch
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        probe_ms = (time.perf_counter() - t0) * 1e3
        n = iters if probe_ms * iters <= max_total_ms else max(min_iters, int(max_total_ms / max(probe_ms, 1e-3)))
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
        for i in range(n):
            if flush:
                self.flush_buf.zero_()
            torch.cuda._sleep(self.spin_cycles)
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        ts = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
        return {"ms": statistics.median(ts), "min_ms": ts[0], "max_ms": ts[-1], "n": n,
                "wall1_ms": probe_ms}  # one un-spun call incl. host overhead + sync, for launch-bound diagnosis


class Recorder:
    """Collects records/errors for one section and rewrites the JSON after every case (partial results survive)."""

    def __init__(self, path: str, section: str):
        self.path, self.section = path, section
        self.data = {"section": section, "info": {}, "records": [], "errors": [], "started": time.strftime("%H:%M:%S")}
        self.aborted = False

    def flush(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.data, fh)
        os.replace(tmp, self.path)

    def add(self, rec: dict):
        self.data["records"].append(rec)
        self.flush()

    def err(self, case: dict, e: BaseException):
        tb = traceback.format_exc().strip().splitlines()
        self.data["errors"].append({**case, "error": repr(e)[:1500], "tb": tb[-8:]})
        print(f"[{self.section}] ERROR {case}: {e!r}"[:600], flush=True)
        self.flush()
        self._check_context()

    def _check_context(self):
        try:  # a sticky CUDA error makes everything after it fail too; stop the section instead
            import torch

            torch.cuda.synchronize()
        except Exception as e2:
            self.aborted = True
            self.data["errors"].append({"case": "cuda_context", "error": "aborting section: " + repr(e2)[:500]})
            self.flush()

    def case(self, meta: dict, thunk):
        """Run thunk() -> dict of results, record {**meta, **results}; on exception record the error."""
        if self.aborted:
            return None
        try:
            res = thunk()
            rec = {**meta, **res}
            self.add(rec)
            print(f"[{self.section}] " + " ".join(f"{k}={_fmt(v)}" for k, v in rec.items()), flush=True)
            return rec
        except Exception as e:
            self.err(meta, e)
            return None


def _fmt(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def _callable_name(fn) -> str:
    f = getattr(fn, "func", fn)  # functools.partial
    kw = getattr(fn, "keywords", None)
    name = f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', getattr(f, '__name__', repr(f)))}"
    return name + (f" {kw}" if kw else "")


# ---------------------------------------------------------------------------------------------------------------
# a. GEMM
# ---------------------------------------------------------------------------------------------------------------
def section_gemm(rec: Recorder, bench: Bench, quick: bool):
    import torch
    import torch.nn.functional as F

    dev, bf16, fp8 = "cuda", torch.bfloat16, torch.float8_e4m3fn
    info = rec.data["info"]
    ms_list = M_LIST_QUICK if quick else M_LIST
    info["m_list"] = ms_list
    info["shapes"] = [dict(name=n, N=N, K=K, count=c, fp8=f) for n, N, K, c, f in GEMM_SHAPES]

    fns = {}

    def _imp(key, thunk):
        try:
            fns[key] = thunk()
        except Exception as e:
            rec.err({"case": f"import:{key}"}, e)

    def _dispatch():
        from sglang.srt.layers.quantization.fp8_utils import dispatch_w8a8_block_fp8_linear

        # The FP8 checkpoint has no scale_fmt -> Fp8LinearMethod passes act_scale_ue8m0=False.
        return dispatch_w8a8_block_fp8_linear(weight_block_size=BLOCK, act_scale_ue8m0=False)

    _imp("fp8_sglang", _dispatch)
    if "fp8_sglang" in fns:
        info["fp8_dispatch"] = _callable_name(fns["fp8_sglang"])
    try:
        from sglang.srt.layers import deep_gemm_wrapper as dgw
        from sglang.srt.layers.deep_gemm_wrapper import compile_utils as dgc

        info["deep_gemm"] = {k: getattr(dgw, k, None) for k in
                             ("ENABLE_JIT_DEEPGEMM", "DEEPGEMM_BLACKWELL", "DEEPGEMM_SCALE_UE8M0",
                              "DEEPGEMM_NEED_TMA_ALIGNED_SCALES")}
        info["deep_gemm"]["precompile_all_m"] = getattr(dgc, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", None)
        info["deep_gemm"]["jit_cache_dir"] = os.environ.get("DG_JIT_CACHE_DIR")
        info["deep_gemm"]["use_nvrtc"] = os.environ.get("DG_JIT_USE_NVRTC")
    except Exception as e:
        rec.err({"case": "import:deep_gemm_wrapper"}, e)

    def _quant():
        from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8

        return sglang_per_token_group_quant_fp8

    def _dg():
        from sglang.kernels.ops.gemm.fp8_kernel import w8a8_block_fp8_matmul_deepgemm

        return w8a8_block_fp8_matmul_deepgemm

    def _triton():
        from sglang.srt.layers.quantization.fp8_utils import triton_w8a8_block_fp8_linear

        return triton_w8a8_block_fp8_linear

    def _gemv():
        from sglang.kernels.ops.gemm.hopper_fp8_block_gemv import hopper_fp8_block_gemv, use_hopper_fp8_block_gemv

        return hopper_fp8_block_gemv, use_hopper_fp8_block_gemv

    _imp("quant", _quant)
    _imp("deepgemm", _dg)
    _imp("triton", _triton)
    _imp("gemv", _gemv)
    quant = fns.get("quant")

    def dg_quant(x):  # exactly the activation quant deepgemm_w8a8_block_fp8_linear_with_fallback does on SM90
        return quant(x, BLOCK[1], column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=False)

    torch.manual_seed(0)
    for name, N, K, count, is_fp8 in GEMM_SHAPES:
        if rec.aborted:
            break
        m_here = [m for m in ms_list if name != "lm_head" or m <= LM_HEAD_MAX_M]
        max_m = max(m_here)
        try:
            w = (torch.randn(N, K, device=dev, dtype=bf16) * 0.02)
            x_all = torch.randn(max_m, K, device=dev, dtype=bf16)
            wq = ws = None
            if is_fp8:
                wq = torch.randn(N, K, device=dev, dtype=bf16).to(fp8)
                ws = torch.rand(math.ceil(N / BLOCK[0]), math.ceil(K / BLOCK[1]), device=dev, dtype=torch.float32)
                ws = ws * 1e-3 + 1e-4
        except Exception as e:
            rec.err({"case": "alloc", "shape": name}, e)
            continue
        w_bytes_bf16 = N * K * 2
        w_bytes_fp8 = N * K + (ws.numel() * 4 if ws is not None else 0)
        for M in m_here:
            if rec.aborted:
                break
            x = x_all[:M]
            flops = 2.0 * M * N * K
            meta = dict(shape=name, N=N, K=K, M=M)

            def out(t, wbytes):
                return {**t, "tflops": flops / (t["ms"] * 1e9), "weight_GBps": wbytes / (t["ms"] * 1e6)}

            rec.case({**meta, "variant": "bf16"}, lambda: out(bench.time(lambda: F.linear(x, w)), w_bytes_bf16))
            if not is_fp8:
                continue
            if "fp8_sglang" in fns:  # what Fp8LinearMethod.apply calls (bf16 in, bf16 out, quant inside)
                f = fns["fp8_sglang"]
                rec.case({**meta, "variant": "fp8_sglang"}, lambda: out(bench.time(
                    lambda: f(input=x, weight=wq, block_size=BLOCK, weight_scale=ws, input_scale=None, bias=None)),
                    w_bytes_fp8))
            if quant is not None:
                act_bytes = M * K * 2 + M * K + M * (K // BLOCK[1]) * 4  # read bf16, write fp8 + fp32 scales
                rec.case({**meta, "variant": "act_quant"}, lambda: (lambda t: {
                    **t, "act_GBps_rw": act_bytes / (t["ms"] * 1e6)})(bench.time(lambda: dg_quant(x))))
                if "deepgemm" in fns:
                    dg = fns["deepgemm"]

                    def _gemm_only():
                        xq, xs = dg_quant(x)
                        return out(bench.time(lambda: dg(xq, wq, xs, ws, BLOCK, output_dtype=bf16)), w_bytes_fp8)

                    rec.case({**meta, "variant": "fp8_gemm_only"}, _gemm_only)
            if "triton" in fns:  # the Triton w8a8_block_fp8_matmul path (incl. its own row-major quant), reference
                tri = fns["triton"]
                rec.case({**meta, "variant": "fp8_triton"},
                         lambda: out(bench.time(lambda: tri(x, wq, BLOCK, ws)), w_bytes_fp8))
            if "gemv" in fns and quant is not None:  # opt-in SGLANG_ENABLE_FP8_BLOCK_GEMV, only where SGLang uses it
                gemv, use_gemv = fns["gemv"]
                try:
                    ok = bool(use_gemv(M, N, K, BLOCK))
                except Exception as e:
                    ok = False
                    rec.err({**meta, "variant": "fp8_gemv", "case": "use_hopper_fp8_block_gemv"}, e)
                if ok:
                    def _gemv_call():
                        xq, xs = quant(x, BLOCK[1])  # row-major fp32 scales, as the gemv path quantizes
                        return gemv(xq, xs, wq, ws)

                    rec.case({**meta, "variant": "fp8_gemv"}, lambda: out(bench.time(_gemv_call), w_bytes_fp8))
        del w, x_all, wq, ws
        torch.cuda.empty_cache()
    rec.data["info"]["rollup"] = gemm_rollup(rec.data["records"])
    rec.flush()


def gemm_rollup(records: list) -> list:
    """Whole-model linear-layer time per forward, per M (decode batch or prefill chunk tokens).

    bf16: every layer F.linear. fp8: layers that are FP8 in the checkpoint on SGLang's FP8 path (quant + GEMM),
    in_proj_ba on bf16. lm_head is reported separately (it runs on the number of sequences, not tokens)."""
    t = {}
    for r in records:
        if "ms" in r and "variant" in r:
            t[(r["shape"], r["M"], r["variant"])] = r["ms"]
    out = []
    ms_all = sorted({r["M"] for r in records if "M" in r})
    for M in ms_all:
        row = {"M": M}
        tot = {"bf16_ms": 0.0, "fp8_ms": 0.0, "fp8_gemm_only_ms": 0.0, "act_quant_ms": 0.0, "fp8_best_ms": 0.0}
        missing = []
        for name, N, K, count, is_fp8 in GEMM_SHAPES:
            if name == "lm_head":
                continue
            b = t.get((name, M, "bf16"))
            if b is None:
                missing.append(f"{name}:bf16")
                continue
            tot["bf16_ms"] += count * b
            if not is_fp8:
                for k in ("fp8_ms", "fp8_gemm_only_ms", "fp8_best_ms"):
                    tot[k] += count * b
                continue
            f = t.get((name, M, "fp8_sglang"))
            g = t.get((name, M, "fp8_gemm_only"))
            q = t.get((name, M, "act_quant"))
            v = t.get((name, M, "fp8_gemv"))
            if f is None:
                missing.append(f"{name}:fp8_sglang")
            else:
                tot["fp8_ms"] += count * f
                tot["fp8_best_ms"] += count * min(f, v if v is not None else f)
            if g is not None:
                tot["fp8_gemm_only_ms"] += count * g
            if q is not None:
                tot["act_quant_ms"] += count * q
        row.update(tot)
        row["speedup_fp8"] = tot["bf16_ms"] / tot["fp8_ms"] if tot["fp8_ms"] > 0 and not missing else None
        row["speedup_fp8_best"] = tot["bf16_ms"] / tot["fp8_best_ms"] if tot["fp8_best_ms"] > 0 and not missing else None
        row["lm_head_bf16_ms"] = t.get(("lm_head", M, "bf16"))
        row["missing"] = missing
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------------------------
# b. GDN
# ---------------------------------------------------------------------------------------------------------------
def section_gdn(rec: Recorder, bench: Bench, quick: bool):
    import torch
    import torch.nn.functional as F

    dev, bf16, f32 = "cuda", torch.bfloat16, torch.float32
    info = rec.data["info"]
    state_bytes = {f32: GDN_STATE_ELEMS * 4, bf16: GDN_STATE_ELEMS * 2}
    info["state_MB_per_layer_slot"] = {"float32": state_bytes[f32] / 1e6, "bfloat16": state_bytes[bf16] / 1e6}
    info["selection"] = _gdn_backend_selection()

    fi_chunk = tri_chunk = prep = packed_decode = None
    try:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi_chunk
        import flashinfer

        info["flashinfer"] = flashinfer.__version__
    except Exception as e:
        rec.err({"case": "import:flashinfer.gdn_prefill"}, e)
    try:
        from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule as tri_chunk
    except Exception as e:
        rec.err({"case": "import:fla.chunk"}, e)
    try:
        from sglang.kernels.ops.attention.fla.l2norm import gdn_prefill_qkv_prepare_fwd as prep
    except Exception as e:
        rec.err({"case": "import:fla.l2norm"}, e)
    try:
        from sglang.kernels.ops.attention.fla.fused_recurrent import (
            fused_recurrent_gated_delta_rule_packed_decode as packed_decode,
        )
    except Exception as e:
        rec.err({"case": "import:fla.fused_recurrent"}, e)

    torch.manual_seed(0)
    # ---- prefill: one sequence of T tokens (cu_seqlens=[0, T]) ----
    for T in ([2048, 8192] if quick else GDN_PREFILL_T):
        if rec.aborted:
            break
        try:
            q = torch.randn(T, GDN_HK, GDN_DK, device=dev, dtype=bf16)
            k = torch.randn(T, GDN_HK, GDN_DK, device=dev, dtype=bf16)
            v = torch.randn(T, GDN_HV, GDN_DV, device=dev, dtype=bf16)
            qn = F.normalize(q.float(), dim=-1).to(bf16)  # what gdn_prefill_qkv_prepare_fwd hands FlashInfer
            kn = F.normalize(k.float(), dim=-1).to(bf16)
            g = -F.softplus(torch.randn(T, GDN_HV, device=dev, dtype=f32)) * 0.5  # log decay (fused_gdn_gating: fp32)
            beta = torch.sigmoid(torch.randn(T, GDN_HV, device=dev, dtype=f32))
            alpha = torch.exp(g)
            cu64 = torch.tensor([0, T], device=dev, dtype=torch.int64)
            cu32 = torch.tensor([0, T], device=dev, dtype=torch.int32)  # query_start_loc is int32 in SGLang
        except Exception as e:
            rec.err({"case": "alloc", "T": T}, e)
            continue
        base = dict(kind="prefill", T=T)

        def pf(t):
            return {**t, "Mtok_per_s": T / (t["ms"] * 1e3), "model_ms_48_layers": t["ms"] * N_GDN}

        if fi_chunk is not None:
            for sd in (f32, bf16):  # SGLang on SM90 always runs this kernel on an fp32 state (it casts a bf16 pool)
                for ckpt in ((0, GDN_CKPT_EVERY) if sd is f32 else (0,)):
                    def _fi(sd=sd, ckpt=ckpt):
                        init = (torch.randn(1, GDN_HV, GDN_DV, GDN_DK, device=dev, dtype=f32) * 0.01).to(sd)
                        kw = dict(state_checkpoints=None, checkpoint_cu_starts=None, checkpoint_every_n_tokens=0)
                        if ckpt:
                            kw = dict(state_checkpoints=init.new_empty((T // ckpt, *init.shape[1:])),
                                      checkpoint_cu_starts=torch.tensor([0, T // ckpt], device=dev, dtype=torch.int64),
                                      checkpoint_every_n_tokens=ckpt)

                        def call():  # FlashInferGDNKernel._run_prefill
                            return fi_chunk(q=qn, k=kn, v=v, g=alpha, beta=beta, scale=None, initial_state=init,
                                            output_final_state=True, cu_seqlens=cu64, use_qk_l2norm_in_kernel=False,
                                            output=None, output_state=torch.empty_like(init), use_cp="auto", **kw)

                        r = pf(bench.time(call))
                        if ckpt:
                            r["ckpt_write_MB_per_layer"] = (T // ckpt) * GDN_STATE_ELEMS * init.element_size() / 1e6
                        return r

                    rec.case({**base, "impl": "flashinfer", "state_dtype": str(sd).split(".")[-1], "ckpt_every": ckpt},
                             _fi)
            if prep is not None:
                def _fi_ext():  # + the prep FlashInferGDNKernel.extend does (l2norm q/k, exp(g), fp32 beta)
                    init = torch.randn(1, GDN_HV, GDN_DV, GDN_DK, device=dev, dtype=f32) * 0.01

                    def call():
                        q_fi, k_fi, v_fi = prep(q, k, v)
                        return fi_chunk(q=q_fi, k=k_fi, v=v_fi, g=torch.exp(g.to(f32)), beta=beta.to(f32), scale=None,
                                        initial_state=init, output_final_state=True, cu_seqlens=cu64,
                                        use_qk_l2norm_in_kernel=False, output=None,
                                        output_state=torch.empty_like(init), state_checkpoints=None,
                                        checkpoint_cu_starts=None, checkpoint_every_n_tokens=0, use_cp="auto")

                    return pf(bench.time(call))

                rec.case({**base, "impl": "flashinfer+prep", "state_dtype": "float32", "ckpt_every": 0}, _fi_ext)
        if tri_chunk is not None:
            q4, k4, v4 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            g4, b4 = g.unsqueeze(0), beta.unsqueeze(0)
            for sd in (f32, bf16):
                def _tri(sd=sd):
                    pool = (torch.randn(4, GDN_HV, GDN_DV, GDN_DK, device=dev, dtype=f32) * 0.01).to(sd)
                    idx = torch.tensor([1], device=dev, dtype=torch.int32)

                    def call():  # TritonGDNKernel.extend: l2norm in kernel, state read from / written to the pool
                        return tri_chunk(q=q4, k=k4, v=v4, g=g4, beta=b4, initial_state=pool,
                                         initial_state_indices=idx, cu_seqlens=cu32, head_first=False,
                                         use_qk_l2norm_in_kernel=True, inplace_update=True)

                    return pf(bench.time(call))

                rec.case({**base, "impl": "triton", "state_dtype": str(sd).split(".")[-1], "ckpt_every": 0}, _tri)
        del q, k, v, qn, kn, g, beta, alpha
        torch.cuda.empty_cache()

    # ---- decode: Triton packed recurrent update (TritonGDNKernel.packed_decode), state slots from a pool ----
    if packed_decode is not None:
        bmax = max(GDN_DECODE_B)
        n_slots = 2 * bmax + 1
        for sd in (f32, bf16):
            if rec.aborted:
                break
            try:
                pool = (torch.randn(n_slots, GDN_HV, GDN_DV, GDN_DK, device=dev, dtype=f32) * 0.01).to(sd)
            except Exception as e:
                rec.err({"case": "alloc_pool", "state_dtype": str(sd)}, e)
                continue
            A_log = torch.log(torch.empty(GDN_HV, device=dev, dtype=f32).uniform_(1, 16))
            dt_bias = torch.ones(GDN_HV, device=dev, dtype=bf16)
            for B in GDN_DECODE_B:
                def _dec(B=B, sd=sd):
                    mixed = torch.randn(B, CONV_DIM, device=dev, dtype=bf16)
                    a = torch.randn(B, GDN_HV, device=dev, dtype=bf16)
                    b = torch.randn(B, GDN_HV, device=dev, dtype=bf16)
                    out = torch.empty(B, 1, GDN_HV, GDN_DV, device=dev, dtype=bf16)
                    idx = (torch.randperm(n_slots - 1, device=dev)[:B] + 1).to(torch.int32)

                    def call():
                        return packed_decode(mixed_qkv=mixed, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
                                             scale=GDN_DK ** -0.5, initial_state=pool, out=out,
                                             ssm_state_indices=idx, use_qk_l2norm_in_kernel=True)

                    t = bench.time(call)
                    moved = B * GDN_STATE_ELEMS * pool.element_size() * 2  # read + write each state
                    return {**t, "state_MB_rw": moved / 1e6, "state_GBps": moved / (t["ms"] * 1e6),
                            "model_ms_48_layers": t["ms"] * N_GDN}

                rec.case({"kind": "decode", "impl": "triton_packed", "B": B, "state_dtype": str(sd).split(".")[-1]},
                         _dec)
            del pool
            torch.cuda.empty_cache()


def _gdn_backend_selection() -> dict:
    """What SGLang's own selector picks on this GPU for chunked_prefill_size=8192, fp32 vs bf16 state pool."""
    out = {}
    try:
        import torch
        from sglang.srt.layers.attention.linear.selection import (
            LinearAttnFamily,
            LinearAttnLaunch,
            LinearAttnModelFacts,
            LinearAttnPlatformFacts,
            select_linear_attn_backends,
        )

        launch = LinearAttnLaunch(backend="triton", decode_backend=None, prefill_backend=None, verify_backend=None,
                                  deterministic_inference=False, chunked_prefill_size=8192, dynamic_chunking=False,
                                  two_batch_overlap=False, full_prefill_cuda_graph=False)
        plat = LinearAttnPlatformFacts.probe()
        for sd in (torch.float32, torch.bfloat16):
            model = LinearAttnModelFacts(family=LinearAttnFamily.GDN, linear_key_head_dim=GDN_DK,
                                         linear_value_head_dim=GDN_DV, state_dtype=sd)
            b = select_linear_attn_backends(launch=launch, model=model, platform=plat)
            out[str(sd).split(".")[-1]] = {"decode": b.decode.value, "prefill": b.prefill.value,
                                           "verify": b.verify.value}
    except Exception as e:
        out["error"] = repr(e)[:500]
    return out


# ---------------------------------------------------------------------------------------------------------------
# c. Full attention (FA3)
# ---------------------------------------------------------------------------------------------------------------
def section_attn(rec: Recorder, bench: Bench, quick: bool):
    import torch

    dev, bf16, fp8 = "cuda", torch.bfloat16, torch.float8_e4m3fn
    info = rec.data["info"]
    info["backend_default"] = "fa3 (server log: 'Attention backend not specified. Use fa3 backend by default.')"
    try:
        from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_with_kvcache
    except Exception as e:
        rec.err({"case": "import:flash_attention_v3"}, e)
        return
    try:
        from sglang.kernels.ops.attention.flash_attention_v3 import _load_fa3_kernels

        kern = _load_fa3_kernels()["flash_attn_with_kvcache"]
        info["fa3_impl"] = f"{getattr(kern, '__module__', '?')}.{getattr(kern, '__name__', '?')}"
    except Exception as e:
        rec.err({"case": "fa3_impl"}, e)
    scale = ATTN_D ** -0.5
    tok_bytes = {bf16: ATTN_HKV * ATTN_D * 2, fp8: ATTN_HKV * ATTN_D}  # one K (or V) row of one token

    prefixes = [0, 32768] if quick else ATTN_EXTEND_PREFIX
    ctxs = [2048, 40960] if quick else ATTN_DECODE_CTX
    max_tokens = max(max(prefixes) + ATTN_EXTEND_Q, max(ctxs) * max(ATTN_DECODE_B))
    torch.manual_seed(0)
    for kv in (bf16, fp8):
        if rec.aborted:
            break
        kvname = "bf16" if kv is bf16 else "fp8_e4m3"
        try:
            # paged view with page_size=1, as FlashAttentionBackend.get_paged_mha_kv_cache hands FA3
            k_cache = torch.randn(max_tokens, 1, ATTN_HKV, ATTN_D, device=dev, dtype=bf16).to(kv)
            v_cache = torch.randn(max_tokens, 1, ATTN_HKV, ATTN_D, device=dev, dtype=bf16).to(kv)
        except Exception as e:
            rec.err({"case": "alloc_kv", "kv_dtype": kvname}, e)
            continue

        def fp8_kw(nseq):
            if kv is bf16:
                return {}
            one = torch.ones(1, device=dev, dtype=torch.float32)  # layer.k_scale / v_scale expanded per request
            return dict(k_descale=one.expand(nseq, ATTN_HKV), v_descale=one.expand(nseq, ATTN_HKV))

        # ---- extend: one request, 8192 new tokens after `P` cached ones (causal) ----
        Tq = ATTN_EXTEND_Q
        for P in prefixes:
            def _ext(P=P):
                L = P + Tq
                q = torch.randn(Tq, ATTN_HQ, ATTN_D, device=dev, dtype=bf16).to(kv)  # FA3 path quantizes q too
                page_table = torch.arange(L, device=dev, dtype=torch.int32).view(1, L)
                cache_seqlens = torch.tensor([L], device=dev, dtype=torch.int32)
                cu_q = torch.tensor([0, Tq], device=dev, dtype=torch.int32)
                cu_k = torch.tensor([0, L], device=dev, dtype=torch.int32)
                kw = fp8_kw(1)

                def call():
                    return flash_attn_with_kvcache(q=q, k_cache=k_cache, v_cache=v_cache, page_table=page_table,
                                                   cache_seqlens=cache_seqlens, cu_seqlens_q=cu_q,
                                                   cu_seqlens_k_new=cu_k, max_seqlen_q=Tq, softmax_scale=scale,
                                                   causal=True, window_size=(-1, -1), softcap=0.0,
                                                   return_softmax_lse=False, num_splits=0, **kw)

                t = bench.time(call)
                flops = 4.0 * ATTN_HQ * ATTN_D * Tq * (P + (Tq + 1) / 2)
                return {**t, "tflops": flops / (t["ms"] * 1e9), "model_ms_16_layers": t["ms"] * N_ATTN}

            rec.case({"kind": "extend", "q_len": Tq, "prefix": P, "kv_dtype": kvname}, _ext)

        # ---- decode: B requests x 1 query token, ctx cached tokens each ----
        for ctx in ctxs:
            for B in ATTN_DECODE_B:
                for pages in (("contig", "shuffled") if (ctx == 20480 and kv is bf16) else ("contig",)):
                    def _dec(ctx=ctx, B=B, pages=pages):
                        n = B * ctx
                        ids = torch.arange(n, device=dev, dtype=torch.int32)
                        if pages == "shuffled":  # a fragmented pool: token slots scattered over the whole cache
                            ids = torch.randperm(max_tokens, device=dev)[:n].to(torch.int32)
                        page_table = ids.view(B, ctx)
                        cache_seqlens = torch.full((B,), ctx, device=dev, dtype=torch.int32)
                        cu_q = torch.arange(B + 1, device=dev, dtype=torch.int32)
                        cu_k = torch.arange(0, (B + 1) * ctx, ctx, device=dev, dtype=torch.int32)
                        q = torch.randn(B, ATTN_HQ, ATTN_D, device=dev, dtype=bf16).to(kv)
                        kw = fp8_kw(B)

                        def call():
                            return flash_attn_with_kvcache(q=q, k_cache=k_cache, v_cache=v_cache,
                                                           page_table=page_table, cache_seqlens=cache_seqlens,
                                                           cu_seqlens_q=cu_q, cu_seqlens_k_new=cu_k, max_seqlen_q=1,
                                                           softmax_scale=scale, causal=True, window_size=(-1, -1),
                                                           softcap=0.0, return_softmax_lse=False, num_splits=0, **kw)

                        t = bench.time(call)
                        kv_bytes = 2 * n * tok_bytes[kv]
                        return {**t, "kv_MB": kv_bytes / 1e6, "kv_GBps": kv_bytes / (t["ms"] * 1e6),
                                "model_ms_16_layers": t["ms"] * N_ATTN}

                    rec.case({"kind": "decode", "ctx": ctx, "B": B, "kv_dtype": kvname, "pages": pages}, _dec)
        del k_cache, v_cache
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------------
# d. Memory
# ---------------------------------------------------------------------------------------------------------------
def section_mem(rec: Recorder, bench: Bench, quick: bool):
    import torch

    dev = "cuda"
    for gb in COPY_GB:
        def _copy(gb=gb):
            n = gb << 30
            src = torch.ones(n, device=dev, dtype=torch.uint8)
            dst = torch.empty_like(src)
            t = bench.time(lambda: dst.copy_(src), flush=False)
            del src, dst
            torch.cuda.empty_cache()
            return {**t, "GBps_read_plus_write": 2 * n / (t["ms"] * 1e6), "GiBps_copied": n / 2 ** 30 / (t["ms"] / 1e3)}

        rec.case({"kind": "hbm_copy", "size_GiB": gb}, _copy)

    # Mamba state pool as MambaPool lays it out: temporal [layers, slots, HV, V, K], conv [layers, slots, conv_dim, K-1]
    n_slots = 10
    for sd in (torch.float32, torch.bfloat16):
        if rec.aborted:
            break
        name = str(sd).split(".")[-1]
        try:
            temporal = torch.zeros(N_GDN, n_slots, GDN_HV, GDN_DV, GDN_DK, device=dev, dtype=sd)
            conv = torch.zeros(N_GDN, n_slots, CONV_DIM, CONV_K - 1, device=dev, dtype=torch.bfloat16)
        except Exception as e:
            rec.err({"case": "alloc_pool", "state_dtype": name}, e)
            continue
        slot_bytes = N_GDN * GDN_STATE_ELEMS * temporal.element_size()
        conv_bytes = N_GDN * CONV_DIM * (CONV_K - 1) * 2
        rec.data["info"][f"slot_MB_{name}"] = {"temporal": slot_bytes / 1e6, "conv": conv_bytes / 1e6}
        for n in (1, 4):
            src = torch.arange(1, 1 + n, device=dev, dtype=torch.int64)
            dst = torch.arange(1 + n, 1 + 2 * n, device=dev, dtype=torch.int64)
            moved = 2 * n * slot_bytes

            def _idx():  # MambaPool._copy_temporal_slots: temporal[:, dst] = temporal[:, src]
                temporal[:, dst] = temporal[:, src]

            def _slices():  # strided copy of the same bytes, no gather temporary
                for i in range(n):
                    temporal[:, 1 + n + i].copy_(temporal[:, 1 + i])

            def _conv():
                conv[:, dst] = conv[:, src]

            for method, fn, mv in (("sglang_index", _idx, moved), ("slice_copy", _slices, moved),
                                   ("conv_index", _conv, 2 * n * conv_bytes)):
                rec.case({"kind": "mamba_slot_copy", "state_dtype": name, "n_slots": n, "method": method},
                         lambda fn=fn, mv=mv: (lambda t: {**t, "MB_rw": mv / 1e6, "GBps": mv / (t["ms"] * 1e6)})(
                             bench.time(fn)))
        del temporal, conv
        torch.cuda.empty_cache()


SECTION_FNS = {"gemm": section_gemm, "gdn": section_gdn, "attn": section_attn, "mem": section_mem}


# ---------------------------------------------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------------------------------------------
def run_section(section: str, out_path: str, quick: bool) -> dict:
    import torch

    rec = Recorder(out_path, section)
    rec.data["device"] = torch.cuda.get_device_name()
    bench = Bench()
    rec.data["info"]["cycles_per_us"] = bench.cycles_per_us
    t0 = time.time()
    try:
        SECTION_FNS[section](rec, bench, quick)
    except Exception as e:
        rec.err({"case": f"section:{section}"}, e)
    rec.data["elapsed_s"] = time.time() - t0
    rec.flush()
    return rec.data


def _meta() -> dict:
    m = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "env": {k: v for k, v in os.environ.items()
                                                            if k.startswith(("SGLANG_", "DG_", "FLASHINFER_"))}}
    q = "name,memory.total,driver_version,clocks.max.sm,clocks.max.mem,power.limit,clocks.sm,temperature.gpu"
    try:
        m["nvidia_smi"] = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv"], capture_output=True,
                                         text=True, timeout=60).stdout.strip()
    except Exception as e:
        m["nvidia_smi"] = repr(e)
    import importlib.metadata as md

    vers = {}  # from package metadata: importing sgl_kernel / deep_gemm here could create a CUDA context
    for dist in ("torch", "triton", "sglang", "flashinfer-python", "sgl-deep-gemm", "sglang-kernel", "sgl-fa3"):
        try:
            vers[dist] = md.version(dist)
        except Exception as e:
            vers[dist] = f"? {e!r}"[:120]
    try:
        import torch

        vers["cuda"] = torch.version.cuda
    except Exception:
        pass
    m["versions"] = vers
    return m


def run_all(out_path: str, sections: list, quick: bool) -> dict:
    result = {"meta": _meta(), "quick": quick, "sections": {}}
    here = os.path.dirname(os.path.abspath(__file__))
    for s in sections:
        tmp = f"/tmp/kernel_bench_{s}.json"
        if os.path.exists(tmp):
            os.remove(tmp)
        cmd = [sys.executable, "-m", "kernel_bench", "--section", s, "--out", tmp] + (["--quick"] if quick else [])
        t0 = time.time()
        print(f"=== section {s}: {' '.join(cmd)}", flush=True)
        log_lines, rc = [], None
        try:
            p = subprocess.Popen(cmd, cwd=here, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

            def pump():  # stream to the Modal log, keep a tail for the JSON
                for line in p.stdout:
                    print(line, end="", flush=True)
                    log_lines.append(line)

            th = threading.Thread(target=pump, daemon=True)
            th.start()
            try:
                rc = p.wait(timeout=SECTION_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                p.kill()
                rc = p.wait()
                log_lines.append(f"killed after {SECTION_TIMEOUT_S}s\n")
            th.join(timeout=30)
        except Exception as e:
            log_lines.append(f"driver error: {e!r}\n")
        data = {}
        if os.path.exists(tmp):
            with open(tmp) as fh:
                data = json.load(fh)
        data["returncode"] = rc
        data["wall_s"] = time.time() - t0
        data["log_tail"] = "".join(log_lines)[-4000:]
        result["sections"][s] = data
        with open(out_path, "w") as fh:
            json.dump(result, fh)
    return result


# ---------------------------------------------------------------------------------------------------------------
# Summary (pure Python; used by the local entrypoint)
# ---------------------------------------------------------------------------------------------------------------
def _recs(result, section):
    return result.get("sections", {}).get(section, {}).get("records", [])


def _f(v, w=8, p=3):
    return f"{v:>{w}.{p}f}" if isinstance(v, (int, float)) else f"{'-':>{w}}"


def summarize(result: dict) -> str:
    L = []
    meta = result.get("meta", {})
    L.append(f"GPU: {meta.get('nvidia_smi', '?').splitlines()[-1] if meta.get('nvidia_smi') else '?'}")
    L.append(f"versions: {meta.get('versions')}")
    for s, d in result.get("sections", {}).items():
        L.append(f"[{s}] records={len(d.get('records', []))} errors={len(d.get('errors', []))} "
                 f"rc={d.get('returncode')} wall={d.get('wall_s', 0):.0f}s")
        for e in d.get("errors", [])[:6]:
            L.append(f"    ERR {({k: v for k, v in e.items() if k not in ('tb', 'error')})}: {e.get('error', '')[:200]}")

    g = result.get("sections", {}).get("gemm", {})
    if g.get("records"):
        info = g.get("info", {})
        L.append("")
        L.append(f"== GEMM  fp8 dispatch: {info.get('fp8_dispatch')}  deep_gemm: {info.get('deep_gemm')}")
        roll = info.get("rollup") or gemm_rollup(g["records"])
        L.append("   whole-model linear layers per forward (48 GDN + 16 attn + 64 MLP; lm_head separate), ms")
        L.append(f"   {'M':>6} {'bf16':>9} {'fp8':>9} {'x':>6} {'fp8best':>9} {'x':>6} {'quant':>8} {'gemmonly':>9} "
                 f"{'lm_head':>8}")
        for r in roll:
            L.append(f"   {r['M']:>6} {_f(r['bf16_ms'], 9)} {_f(r['fp8_ms'], 9)} {_f(r.get('speedup_fp8'), 6, 2)} "
                     f"{_f(r['fp8_best_ms'], 9)} {_f(r.get('speedup_fp8_best'), 6, 2)} {_f(r['act_quant_ms'], 8)} "
                     f"{_f(r['fp8_gemm_only_ms'], 9)} {_f(r.get('lm_head_bf16_ms'))}"
                     + (f"  missing={r['missing']}" if r.get("missing") else ""))
        t = {(r["shape"], r["M"], r["variant"]): r for r in g["records"] if "ms" in r}
        for M in (1, 8, 64, 1024, 8192):
            rows = [(n, N, K) for n, N, K, _, _ in GEMM_SHAPES if (n, M, "bf16") in t]
            if not rows:
                continue
            L.append(f"   M={M}: shape  bf16 ms (TFLOPS, wGB/s) | fp8_sglang ms (TFLOPS, wGB/s) | quant ms | "
                     f"gemm-only ms | triton ms | gemv ms")
            for n, N, K in rows:
                b = t[(n, M, "bf16")]
                f = t.get((n, M, "fp8_sglang"))
                parts = [f"     {n:<17} {b['ms']:.4f} ({b['tflops']:.0f}, {b['weight_GBps']:.0f})"]
                parts.append(f"{f['ms']:.4f} ({f['tflops']:.0f}, {f['weight_GBps']:.0f})" if f else "-")
                for v in ("act_quant", "fp8_gemm_only", "fp8_triton", "fp8_gemv"):
                    r = t.get((n, M, v))
                    parts.append(f"{r['ms']:.4f}" if r else "-")
                L.append(" | ".join(parts))

    d = result.get("sections", {}).get("gdn", {})
    if d.get("records"):
        L.append("")
        L.append(f"== GDN  selector (chunk 8192): {d.get('info', {}).get('selection')}")
        for r in d["records"]:
            if r.get("kind") == "prefill":
                L.append(f"   prefill T={r['T']:>5} {r['impl']:<16} state={r['state_dtype']:<8} ckpt={r['ckpt_every']:>2} "
                         f"{r['ms']:8.3f} ms/layer  {r['Mtok_per_s']:6.2f} Mtok/s  x48={r['model_ms_48_layers']:7.1f} ms")
        for r in d["records"]:
            if r.get("kind") == "decode":
                L.append(f"   decode  B={r['B']:>3} state={r['state_dtype']:<8} {r['ms'] * 1e3:8.1f} us/layer  "
                         f"{r['state_GBps']:7.0f} GB/s  x48={r['model_ms_48_layers']:6.2f} ms")

    a = result.get("sections", {}).get("attn", {})
    if a.get("records"):
        L.append("")
        L.append(f"== Attention  {a.get('info', {}).get('fa3_impl')}")
        for r in a["records"]:
            if r.get("kind") == "extend":
                L.append(f"   extend q={r['q_len']} prefix={r['prefix']:>5} kv={r['kv_dtype']:<8} {r['ms']:8.3f} ms/layer "
                         f"{r['tflops']:6.0f} TFLOPS  x16={r['model_ms_16_layers']:7.1f} ms")
        for r in a["records"]:
            if r.get("kind") == "decode":
                L.append(f"   decode ctx={r['ctx']:>5} B={r['B']:>2} kv={r['kv_dtype']:<8} {r['pages']:<8} "
                         f"{r['ms'] * 1e3:8.1f} us/layer {r['kv_GBps']:6.0f} GB/s  x16={r['model_ms_16_layers']:6.2f} ms")

    m = result.get("sections", {}).get("mem", {})
    if m.get("records"):
        L.append("")
        L.append("== Memory")
        for r in m["records"]:
            if r.get("kind") == "hbm_copy":
                L.append(f"   copy {r['size_GiB']} GiB: {r['ms']:.3f} ms  {r['GBps_read_plus_write']:.0f} GB/s (read+write)")
            elif r.get("kind") == "mamba_slot_copy":
                L.append(f"   slot copy {r['state_dtype']:<8} n={r['n_slots']} {r['method']:<12} {r['ms']:.3f} ms "
                         f"({r['MB_rw']:.0f} MB r+w, {r['GBps']:.0f} GB/s)")

    L += _composition(result)
    return "\n".join(L)


def _composition(result) -> list:
    """Back-of-envelope per-forward composition from the pieces (no norms/activations/conv/sampling)."""
    L = []
    g = {(r["shape"], r["M"], r["variant"]): r["ms"] for r in _recs(result, "gemm") if "ms" in r}
    roll = {r["M"]: r for r in gemm_rollup(_recs(result, "gemm"))} if g else {}
    gd = _recs(result, "gdn")
    at = _recs(result, "attn")

    def pick(recs, **kw):
        for r in recs:
            if all(r.get(k) == v for k, v in kw.items()) and "ms" in r:
                return r["ms"]
        return None

    if 8192 in roll:
        fi = pick(gd, kind="prefill", T=8192, impl="flashinfer+prep", state_dtype="float32") or pick(
            gd, kind="prefill", T=8192, impl="flashinfer", state_dtype="float32", ckpt_every=0)
        ext = pick(at, kind="extend", prefix=0, kv_dtype="bf16")
        if fi is not None and ext is not None:
            r = roll[8192]
            L.append("")
            L.append("== Composition (sum of measured kernels; excludes norms, activations, conv, rope, sampling)")
            L.append(f"   8192-token chunk, no prefix: GEMM bf16 {r['bf16_ms']:.1f} / fp8 {r['fp8_ms']:.1f} ms, "
                     f"full attn {16 * ext:.1f} ms, GDN core {48 * fi:.1f} ms")
    if 1 in roll:
        dec = pick(gd, kind="decode", B=1, state_dtype="float32")
        att = pick(at, kind="decode", ctx=20480, B=1, kv_dtype="bf16", pages="contig")
        lm = roll[1].get("lm_head_bf16_ms")
        if dec is not None and att is not None and lm is not None:
            r = roll[1]
            if not L:
                L += ["", "== Composition (sum of measured kernels; excludes norms, activations, conv, rope, sampling)"]
            L.append(f"   decode bs=1 ctx 20k: GEMM bf16 {r['bf16_ms']:.2f} / fp8 {r['fp8_ms']:.2f} ms + lm_head "
                     f"{lm:.2f} ms + attn {16 * att:.2f} ms + GDN {48 * dec:.2f} ms")
    return L


# ---------------------------------------------------------------------------------------------------------------
# CPU-only check: every import and entry point this file calls, and the keyword arguments it passes
# ---------------------------------------------------------------------------------------------------------------
ENTRY_POINTS = [
    # module, attribute, keyword names passed (None: attribute/class, only existence checked)
    ("torch.cuda", "_sleep", None),
    ("torch", "float8_e4m3fn", None),
    ("sglang.srt.layers.quantization.fp8_utils", "dispatch_w8a8_block_fp8_linear",
     ["weight_block_size", "act_scale_ue8m0"]),
    ("sglang.srt.layers.quantization.fp8_utils", "deepgemm_w8a8_block_fp8_linear_with_fallback",
     ["input", "weight", "block_size", "weight_scale", "input_scale", "bias"]),
    ("sglang.srt.layers.quantization.fp8_utils", "triton_w8a8_block_fp8_linear",
     ["input", "weight", "block_size", "weight_scale"]),
    ("sglang.kernels.ops.quantization.fp8_kernel", "sglang_per_token_group_quant_fp8",
     ["x", "group_size", "column_major_scales", "scale_tma_aligned", "scale_ue8m0"]),
    ("sglang.kernels.ops.gemm.fp8_kernel", "w8a8_block_fp8_matmul_deepgemm",
     ["A", "B", "As", "Bs", "block_size", "output_dtype"]),
    ("sglang.kernels.ops.gemm.hopper_fp8_block_gemv", "hopper_fp8_block_gemv", ["xq", "xs", "wq", "ws"]),
    ("sglang.kernels.ops.gemm.hopper_fp8_block_gemv", "use_hopper_fp8_block_gemv", ["m", "n", "k", "block_size"]),
    ("sglang.srt.layers.deep_gemm_wrapper", "ENABLE_JIT_DEEPGEMM", None),
    ("sglang.srt.layers.deep_gemm_wrapper.compile_utils", "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", None),
    ("flashinfer.gdn_prefill", "chunk_gated_delta_rule",
     ["q", "k", "v", "g", "beta", "scale", "initial_state", "output_final_state", "cu_seqlens",
      "use_qk_l2norm_in_kernel", "output", "output_state", "state_checkpoints", "checkpoint_cu_starts",
      "checkpoint_every_n_tokens", "use_cp"]),
    ("sglang.kernels.ops.attention.fla.chunk", "chunk_gated_delta_rule",
     ["q", "k", "v", "g", "beta", "initial_state", "initial_state_indices", "cu_seqlens", "head_first",
      "use_qk_l2norm_in_kernel", "inplace_update"]),
    ("sglang.kernels.ops.attention.fla.l2norm", "gdn_prefill_qkv_prepare_fwd", ["q", "k", "v"]),
    ("sglang.kernels.ops.attention.fla.fused_recurrent", "fused_recurrent_gated_delta_rule_packed_decode",
     ["mixed_qkv", "a", "b", "A_log", "dt_bias", "scale", "initial_state", "out", "ssm_state_indices",
      "use_qk_l2norm_in_kernel"]),
    ("sglang.kernels.ops.attention.flash_attention_v3", "flash_attn_with_kvcache",
     ["q", "k_cache", "v_cache", "page_table", "cache_seqlens", "cu_seqlens_q", "cu_seqlens_k_new", "max_seqlen_q",
      "softmax_scale", "causal", "window_size", "softcap", "return_softmax_lse", "num_splits", "k_descale",
      "v_descale"]),
    ("sglang.kernels.ops.attention.flash_attention_v3", "_load_fa3_kernels", []),
    ("sglang.srt.layers.attention.linear.selection", "select_linear_attn_backends", ["launch", "model", "platform"]),
    ("sglang.srt.layers.attention.linear.selection", "LinearAttnLaunch",
     ["backend", "decode_backend", "prefill_backend", "verify_backend", "deterministic_inference",
      "chunked_prefill_size", "dynamic_chunking", "two_batch_overlap", "full_prefill_cuda_graph"]),
    ("sglang.srt.layers.attention.linear.selection", "LinearAttnModelFacts",
     ["family", "linear_key_head_dim", "linear_value_head_dim", "state_dtype"]),
    ("sglang.srt.layers.attention.linear.selection", "LinearAttnPlatformFacts", None),
    ("sglang.srt.layers.attention.linear.selection", "LinearAttnFamily", None),
]


def _ast_params(module: str, attr: str):
    """Parameter names of `def attr` (or class fields) in module's source, without importing it."""
    import ast
    import importlib.util

    spec = importlib.util.find_spec(module)
    if spec is None or not spec.origin or not spec.origin.endswith(".py"):
        return None, f"no source for {module}"
    tree = ast.parse(open(spec.origin).read())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == attr:
            a = node.args
            names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
            return names + (["**"] if a.kwarg else []), spec.origin
        if isinstance(node, ast.ClassDef) and node.name == attr:
            return [n.target.id for n in node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)], spec.origin
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == attr for t in targets):
                return [], spec.origin
    return None, f"{attr} not found in {spec.origin}"


def check() -> bool:
    import importlib
    import inspect

    ok = True
    print("versions:", _meta()["versions"])
    for module, attr, kws in ENTRY_POINTS:
        how, params, note = "import", None, ""
        try:
            mod = importlib.import_module(module)
            obj = getattr(mod, attr)
            if kws is not None:
                try:
                    sig = inspect.signature(obj)
                    params = list(sig.parameters)
                    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                        params.append("**")
                except (TypeError, ValueError):  # msgspec structs etc.
                    params = list(getattr(obj, "__struct_fields__", None) or getattr(obj, "__annotations__", {}))
        except Exception as e:
            how, note = "ast", f"(import failed without GPU: {e!r})"[:160]
            params, where = _ast_params(module, attr)
            if params is None:
                print(f"MISSING  {module}.{attr}: {where} {note}")
                ok = False
                continue
        if kws:
            bad = [k for k in kws if k not in params and "**" not in params]
            if bad:
                print(f"BADKW    {module}.{attr} [{how}] does not take {bad}; params={params}")
                ok = False
                continue
        print(f"OK       {module}.{attr} [{how}] {note}")
    print("CHECK", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/kernel_bench.json")
    ap.add_argument("--section", choices=SECTIONS, help="run one section in this process")
    ap.add_argument("--sections", default=",".join(SECTIONS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        sys.exit(0 if check() else 1)
    if args.section:
        run_section(args.section, args.out, args.quick)
    else:
        res = run_all(args.out, [s for s in args.sections.split(",") if s], args.quick)
        print(summarize(res))


if __name__ == "__main__":
    main()
