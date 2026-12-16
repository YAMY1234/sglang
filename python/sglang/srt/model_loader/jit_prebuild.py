"""Background JIT builds during weight load (SGLANG_JIT_PREBUILD=1, default off).

Model construction and post-load processing build several source-only JIT modules one after another on the main
thread (HC extend boundary, HC boundary-ks, per-token FP8 quant, K39 die-local placement, PLE codec), and the HiCache
host pools and the first warmup step build more after graph capture (compressed-KV encoder and decoder, Mamba state
copies, speculative tree), just before the server registers. With this on,
load_model starts them all in worker threads right away, so they overlap each other and the weight placement. Each
build is the same compile into the same per-boot cache as before; nothing persists across boots. A main-path call that
arrives while its build is still running waits on the builder's file lock and loads the result. The HC readiness
checks at construction instead count on the running build (defer) and finish() verifies it before any forward.

SGLANG_JIT_PREBUILD_FI_MOE=1 (independent of the switch above) also starts FlashInfer's `moe_utils` build (moe_sort of
the CuTe prefill MoE paths, ~210 s of nvcc on Rubin) at load_model start. It outlasts load_model, so finish() does not
wait for it: the first moe_sort call blocks on FlashInfer's file lock until it is done and then loads the same .so.
SGLANG_JIT_PREBUILD_FI_MOE=report builds nothing and only logs, once the main path has built it, the module's sha256 and
its slowest ninja steps (the control arm of an A/B).

Two more first-use compiles sit in the target-verify graph capture (decode / agg roles, not a PD prefill):
- SGLANG_JIT_PREBUILD_FMHA=1: FlashInfer's trtllm-gen FMHA module (nvcc, ~38 s), the same way as moe_utils: the getter
  runs on a daemon thread and the first verify call finds it built (or waits on FlashInfer's file lock).
- SGLANG_JIT_PREBUILD_TILELANG=1: the TileLang QSA verify scorer (grouped v7, one kernel per CTA level, ~20 s each of
  GIL-bound lowering). One child process per kernel, with no GPU visible and the parent's arch and cache dir, compiles it
  into this boot's TileLang disk cache; the main path's first call then loads it from there. Same source, target and
  pass configs as the main path, so the same cache key; nothing persists beyond the boot's own cache dir.
SGLANG_JIT_PREBUILD_CAPTURE=1: tvm-ffi modules that prefill-graph capture builds on first use (Q38 fused routing, its
K39 split, HC combine gate / norm-gate, Q38 prefill routing), on daemon threads from load_model start. load_jit holds a
file lock per build dir, so a main-path call that comes first waits for the build and loads it.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Dict, Hashable

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_JIT_PREBUILD", "0") == "1"
DIGEST = os.environ.get("SGLANG_BOOT_WEIGHT_DIGEST", "0") == "1"
FI_MOE = os.environ.get("SGLANG_JIT_PREBUILD_FI_MOE", "0")  # "1" build early, "report" log only
FMHA = os.environ.get("SGLANG_JIT_PREBUILD_FMHA", "0") == "1"
TILELANG = os.environ.get("SGLANG_JIT_PREBUILD_TILELANG", "0") == "1"
CAPTURE = os.environ.get("SGLANG_JIT_PREBUILD_CAPTURE", "0") == "1"

_futures: Dict[Hashable, Future] = {}
_long: Dict[str, Future] = {}
_deferred: set = set()
_t0 = 0.0


def _name(key: Hashable) -> str:
    return key[0] if isinstance(key, tuple) else str(key)


def _jobs(model_config, server_args) -> Dict[Hashable, Callable[[], object]]:
    """The builds this configuration's main path would run, keyed as defer() callers name them."""
    jobs: Dict[Hashable, Callable[[], object]] = {}
    cfg = model_config.hf_text_config
    hc, hidden = getattr(cfg, "hc_count", None), getattr(cfg, "hidden_size", None)
    if hc and hidden:
        from sglang.srt.layers import hyperconnection as hcm

        if (
            hcm._HC_EXT
            and torch.cuda.get_device_capability()[0] >= 10
            and hidden % 512 == 0
            and (hc * hidden) % 2048 == 0
            and hc <= 8
        ):
            from sglang.kernels.ops.elementwise import hc_combine_extend

            jobs[("hc_combine_extend", hc, hidden, torch.bfloat16)] = (
                lambda: hc_combine_extend._jit_module(hc, hidden, torch.bfloat16)
            )
        if hcm._KS_BOUNDARY_MAX_ROWS > hcm._HC_MACRO_MAX_ROWS and getattr(cfg, "hc_lowrank", None) == 320:
            from sglang.kernels.ops.gemm import hc_boundary_ks

            jobs["hc_boundary_ks"] = hc_boundary_ks._jit_module
    from sglang.srt.layers.quantization import q38_fp8d

    if q38_fp8d.ENABLED:
        from sglang.kernels.ops.quantization import per_token_quant_fp8

        jobs["per_token_quant_fp8"] = lambda: per_token_quant_fp8._jit_per_token_quant_fp8_module(torch.bfloat16)
    from sglang.srt.layers.moe.moe_runner import k39_die_local

    if k39_die_local.ENABLED:
        jobs["k39_die_local"] = k39_die_local._module
    from sglang.srt.models import qwen4_exp_ple_codec

    if qwen4_exp_ple_codec.ENABLED:
        from sglang.kernels.ops.embeddings import qwen4_ple_codec

        jobs["qwen4_ple_codec"] = qwen4_ple_codec._module
    if server_args.enable_hierarchical_cache:
        from sglang.srt.mem_cache import hicache_compress

        if hicache_compress.KV_ENABLED:  # CompressedMHATokenToKVPoolHost._warm_up
            from sglang.kernels.ops.kvcache import hicache_compress_encode, hicache_compress_load

            jobs["hicache_compress_encode"] = hicache_compress_encode._jit_module
            jobs["hicache_compress_load"] = hicache_compress_load._module
        from sglang.srt.configs.hybrid_arch import mambaish_config

        if mambaish_config(model_config) and server_args.hicache_mem_layout == "page_first":
            from sglang.kernels.ops.mamba import transfer_mamba

            # MambaPoolHost._warm_up_split_copies, then the stock kernel for a direction without a quota
            quotas = transfer_mamba.mamba_split_block_quotas()
            if any(q is not None for q in quotas):
                jobs["transfer_mamba_split"] = transfer_mamba._jit_transfer_mamba_split_module
            if any(q is None for q in quotas):
                jobs["transfer_mamba"] = transfer_mamba._jit_transfer_mamba_module
    if server_args.speculative_algorithm is not None and server_args.disaggregation_mode != "prefill":
        from sglang.kernels.ops.speculative import tree

        jobs["speculative_tree"] = tree._jit_tree_module  # the first verify step
    return jobs


def _fi_moe_wanted() -> bool:
    """Whether this process's prefill MoE path calls FlashInfer's moe_sort (the CuTe-DSL prefill runners)."""
    if FI_MOE not in ("1", "report") or torch.cuda.get_device_capability()[0] < 10:
        return False
    from sglang.srt.layers.moe.moe_runner import nvfp4_cute_prefill, nvfp4_cute_prefill_trtllm

    return nvfp4_cute_prefill.ENABLED or nvfp4_cute_prefill_trtllm.ENABLED


def _fi_moe_report(t_start: float, built_here: bool) -> None:
    """Log the moe_utils .so sha256 and the slowest ninja steps of its build (same values whoever built it)."""
    import hashlib

    from flashinfer.jit import env as fi_env

    build_dir = fi_env.FLASHINFER_JIT_DIR / "moe_utils"
    so = build_dir / "moe_utils.so"
    steps = []
    try:
        for line in (build_dir / ".ninja_log").read_text().splitlines():
            f = line.split("\t")
            if len(f) >= 4 and f[0].isdigit():
                steps.append(((int(f[1]) - int(f[0])) / 1000.0, os.path.basename(f[3])))
    except OSError:
        pass
    steps.sort(reverse=True)
    logger.info(
        "JIT_PREBUILD_FI_MOE: moe_utils %s, ready %.1f s after load_model start; so sha256=%s; ninja steps %d, "
        "slowest: %s",
        "built in the background" if built_here else "built by the main path",
        time.perf_counter() - t_start,
        hashlib.sha256(so.read_bytes()).hexdigest()[:16] if so.exists() else "missing",
        len(steps),
        ", ".join(f"{n} {d:.1f}s" for d, n in steps[:4]),
    )


def _fi_moe_build(device_index: int) -> float:
    torch.cuda.set_device(device_index)
    from flashinfer.fused_moe.cute_dsl import moe_utils as fi_moe_utils

    fi_moe_utils._get_moe_utils_module()  # what the first moe_sort call runs; holds FlashInfer's lock while building
    _fi_moe_report(_t0, True)
    return time.perf_counter() - _t0


def _fi_moe_watch(device_index: int) -> float:
    """report mode: wait (polling every 2 s, no GPU work) for the main path's build, then log it."""
    from flashinfer.jit import env as fi_env

    so = fi_env.FLASHINFER_JIT_DIR / "moe_utils" / "moe_utils.so"
    size = -1
    while time.perf_counter() - _t0 < 1800:
        time.sleep(2.0)
        now = so.stat().st_size if so.exists() else -1
        if now > 0 and now == size:  # the link step has finished writing it
            _fi_moe_report(_t0, False)
            break
        size = now
    return time.perf_counter() - _t0


def _fi_fmha_build(device_index: int) -> float:
    import hashlib

    torch.cuda.set_device(device_index)
    from flashinfer.decode import get_trtllm_gen_fmha_module
    from flashinfer.jit import env as fi_env

    get_trtllm_gen_fmha_module()  # functools.cache: the first decode / verify call reuses the loaded op
    so = fi_env.FLASHINFER_JIT_DIR / "fmha_gen" / "fmha_gen.so"
    logger.info(
        "JIT_PREBUILD_FMHA: trtllm-gen fmha ready %.1f s after load_model start; so sha256=%s",
        time.perf_counter() - _t0,
        hashlib.sha256(so.read_bytes()).hexdigest()[:16] if so.exists() else "missing",
    )
    return time.perf_counter() - _t0


def _capture_jobs(model_config) -> Dict[str, Callable[[], object]]:
    """Module builders prefill-graph capture calls first (b3j-j sampler: ~38 s of main-thread ninja builds)."""
    jobs: Dict[str, Callable[[], object]] = {}
    if os.environ.get("SGLANG_ENABLE_Q38_FUSED_ROUTING", "0") == "1":
        from sglang.kernels.ops.moe import q38_fused_routing as fr

        def routing():
            fr.available()  # base kernel, and the wide one (probed) when SGLANG_Q38_ROUTING_WIDE_MIN_ROWS is set
            fr._jit_module_k39(False)
            if fr._WIDE_MIN_ROWS and int(fr._jit_module_wide().cluster_ctas()) == 16:
                fr._jit_module_k39(True)

        jobs["q38_fused_routing"] = routing
    if getattr(model_config.hf_text_config, "hc_count", None):
        from sglang.kernels.ops.elementwise import hc_combine_decode as hcd

        jobs["hc_combine_decode"] = hcd._jit_module
        jobs["hc_combine_decode_norm_gate"] = hcd._jit_norm_gate_module
    from sglang.srt.layers.moe.moe_runner import nvfp4_cute_prefill, nvfp4_cute_prefill_trtllm

    if nvfp4_cute_prefill.ENABLED or nvfp4_cute_prefill_trtllm.ENABLED:  # their routing (CuTe prefill MoE)
        from sglang.kernels.ops.moe import q38_prefill_routing

        jobs["q38_prefill_routing"] = q38_prefill_routing._jit_module
    return jobs


def _tl_variants(model_config, server_args, device_index: int) -> list:
    """kwargs of the TileLang QSA verify scorer kernels the target-verify capture compiles on first use: the grouped v7
    kernel of mqa.tilelang_qsa_mqa_decode, one per CTA level reached by 1..16 requests (the gates mirror qsa_indexer's
    grouped scoring and mqa's branch order; a kernel the main path never asks for only costs the child's CPU)."""
    cfg = model_config.hf_text_config
    if (
        server_args.speculative_algorithm is None
        or server_args.disaggregation_mode == "prefill"
        or not getattr(cfg, "indexer_n_heads", None)
    ):
        return []
    from sglang.srt.layers.attention.qsa import mqa, qsa_indexer
    from sglang.srt.mem_cache.qsa_kv_pool import resolve_qsa_indexer_dtype
    from sglang.srt.utils import is_sm100_supported, is_sm103

    width = int(server_args.speculative_num_draft_tokens or 1)
    if not (
        mqa.HAS_TILELANG
        and 1 < width <= 4
        and qsa_indexer._qsa_grouped_tp_ok()
        and is_sm100_supported()
        and qsa_indexer._qsa_env_flag("SGLANG_QSA_GROUPED_SCORE")
        and not qsa_indexer._L38_DENSE16
        and not mqa._QSA_VERIFY_SCORE_ROWS4
        and not (width == 4 and is_sm103())
    ):
        return []
    ratio = int(cfg.indexer_compress_ratio)
    block_topk = int(cfg.indexer_budget) // ratio
    fp8 = resolve_qsa_indexer_dtype(server_args.qsa_indexer_dtype) == torch.float8_e4m3fn
    scoring = torch.float8_e4m3fn if fp8 else torch.bfloat16
    heads = 8 * max(1, -(-int(cfg.indexer_n_heads) // 8))  # q zero-padded to 8 heads, as the kernel call pads it
    common = dict(
        heads=heads,
        head_dim=int(cfg.indexer_head_dim),
        page_size=server_args.page_size // ratio,
        min_scored_len=block_topk if block_topk == 512 and not qsa_indexer.is_batch_invariant_mode_enabled() else 0,
        dtype=mqa._TILELANG_DTYPES[scoring],
    )
    device = torch.device("cuda", device_index)
    out = {}
    lo, hi = qsa_indexer._QSA_GROUPED_SCORE_MIN_REQUESTS, qsa_indexer._QSA_GROUPED_SCORE_MAX_REQUESTS
    for bs in getattr(server_args, "cuda_graph_bs_decode", None) or range(1, hi + 1):
        rows = bs * width
        if not lo <= bs <= hi or mqa._grouped4_verify_applies(
            rows=rows, rows_per_group=width, query_heads=int(cfg.indexer_n_heads), kernel_heads=heads,
            head_dim=common["head_dim"], page_size=common["page_size"], scoring_dtype=scoring, device=device,
        ):
            continue
        if width == 4 and fp8 and mqa._QSA_K21_VSCORE and 0 < mqa._L57_K21_MIN_REQUESTS <= bs:
            continue
        v2 = mqa._v2_config(rows, width, device)
        if v2 is not None and v2["ver"] == 7:
            out[v2["C"]] = dict(common, rows_per_group=v2["W"], ctas_per_group=v2["C"])
    return [("_tilelang_qsa_mqa_decode_grouped_v7_kernel", kw) for _, kw in sorted(out.items())]


# The child: no GPU, the parent's arch for TileLang's target auto-detection, the parent's cache dir (via env).
_TL_CHILD = """
import json, sys, time
t0 = time.perf_counter()
fn, kw, arch = json.loads(sys.argv[1])
import tilelang.cuda.target as tgt
tgt._detect_torch_cuda_arch = lambda: arch
from sglang.srt.layers.attention.qsa import mqa
t1 = time.perf_counter()
getattr(mqa, fn)(**kw)
print("Q38_TL_CHILD import %.1f s compile %.1f s" % (t1 - t0, time.perf_counter() - t1), flush=True)
"""


def _tl_start(model_config, server_args, device_index: int) -> None:
    import hashlib
    import json
    import subprocess
    import sys
    import tempfile

    variants = _tl_variants(model_config, server_args, device_index)
    if not variants:
        return
    from tilelang import env as tl_env
    from tilelang.cuda.target import _detect_torch_cuda_arch

    arch = _detect_torch_cuda_arch()
    cache_dir = str(tl_env.TILELANG_CACHE_DIR)
    os.makedirs(cache_dir, exist_ok=True)
    tag = hashlib.sha256(json.dumps([variants, arch]).encode()).hexdigest()[:16]
    try:  # one spawner per container: ranks sharing this boot's cache dir skip
        os.close(os.open(os.path.join(cache_dir, f".q38-tl-prebuild-{tag}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        logger.info("JIT_PREBUILD_TILELANG: another rank prebuilds %d kernels into %s", len(variants), cache_dir)
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TILELANG_CACHE_DIR=cache_dir,
               TILELANG_TMP_DIR=str(tl_env.TILELANG_TMP_DIR))
    procs = []
    for fn, kw in variants:
        out = tempfile.TemporaryFile()
        cmd = [sys.executable, "-c", _TL_CHILD, json.dumps([fn, kw, arch])]
        procs.append((kw, subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT), out))
    _long["tilelang"] = _daemon(_tl_wait, procs)
    logger.info(
        "JIT_PREBUILD_TILELANG: compiling %d QSA verify scorer kernels (%s) in child processes, arch %s, cache %s",
        len(procs), ", ".join(f"C={kw['ctas_per_group']}" for kw, _, _ in procs), arch, cache_dir,
    )


def _tl_wait(procs) -> float:
    failed = 0
    for kw, p, out in procs:
        rc = p.wait()
        out.seek(0)
        lines = out.read().decode(errors="replace").splitlines()
        done = [l for l in lines if l.startswith("Q38_TL_CHILD")]
        if rc or not done:
            failed += 1
            logger.warning("JIT_PREBUILD_TILELANG: C=%s rc %s (the main path compiles it itself): %s",
                           kw["ctas_per_group"], rc, " | ".join(lines[-6:]))
        else:
            logger.info("JIT_PREBUILD_TILELANG: C=%s %s", kw["ctas_per_group"], done[-1][13:])
    logger.info("JIT_PREBUILD_TILELANG: %d of %d ready %.1f s after load_model start",
                len(procs) - failed, len(procs), time.perf_counter() - _t0)
    if failed:
        raise RuntimeError(f"{failed} TileLang prebuild children failed")
    return time.perf_counter() - _t0


def _daemon(fn: Callable[..., float], *args) -> Future:
    """Run fn on a daemon thread (never holds up process exit) and expose it as a Future."""
    import threading

    fut: Future = Future()

    def body():
        try:
            fut.set_result(fn(*args))
        except BaseException as e:  # noqa: B036 - reported by finish() / the log, the main path then builds as before
            logger.warning("JIT_PREBUILD: %s failed (%s); the main path builds it itself", fn.__name__, e)
            fut.set_exception(e)

    threading.Thread(target=body, name="jit-prebuild-long", daemon=True).start()
    return fut


def _run(fn: Callable[[], object], device_index: int) -> float:
    torch.cuda.set_device(device_index)  # the current device is per thread
    fn()
    return time.perf_counter() - _t0


def start(model_config, server_args, device_index: int) -> None:
    """Start the builds (target model only, once per process)."""
    global _t0
    if not (ENABLED or FMHA or TILELANG or CAPTURE or FI_MOE in ("1", "report")) or _t0:
        return
    _t0 = time.perf_counter()
    if _fi_moe_wanted():
        _long["fi_moe_utils"] = _daemon(_fi_moe_build if FI_MOE == "1" else _fi_moe_watch, device_index)
        logger.info("JIT_PREBUILD_FI_MOE: %s", "building moe_utils in the background" if FI_MOE == "1" else "report only")
    if FMHA and server_args.disaggregation_mode != "prefill" and torch.cuda.get_device_capability()[0] >= 10:
        _long["fi_fmha"] = _daemon(_fi_fmha_build, device_index)
        logger.info("JIT_PREBUILD_FMHA: building the trtllm-gen fmha module in the background")
    if TILELANG:
        try:
            _tl_start(model_config, server_args, device_index)
        except Exception as e:  # the main path compiles on first use as before
            logger.warning("JIT_PREBUILD_TILELANG: not started (%s)", e)
    if CAPTURE:
        cap = _capture_jobs(model_config)
        for key, fn in cap.items():
            _long[key] = _daemon(_run, fn, device_index)
        logger.info("JIT_PREBUILD_CAPTURE: building %s in the background", ", ".join(cap) or "nothing")
    jobs = _jobs(model_config, server_args) if ENABLED else {}
    if not jobs:
        return
    pool = ThreadPoolExecutor(max_workers=len(jobs), thread_name_prefix="jit-prebuild")
    for key, fn in jobs.items():
        _futures[key] = pool.submit(_run, fn, device_index)
    pool.shutdown(wait=False)
    logger.info("JIT_PREBUILD: building %s in the background", ", ".join(_name(k) for k in jobs))


def defer(key: Hashable) -> bool:
    """True when a background build of `key` is running or has succeeded: the caller may count on the module and
    finish() raises if the build fails. False when there is none (or it failed): the caller builds as before."""
    fut = _futures.get(key)
    if fut is None or (fut.done() and fut.exception() is not None):
        return False
    _deferred.add(key)
    return True


def finish() -> None:
    """Wait for every build (end of load_model, before any forward) and log when each was ready."""
    for key, fut in _long.items():
        state = "running" if not fut.done() else ("failed: %s" % fut.exception() if fut.exception() else "done")
        logger.info("JIT_PREBUILD_LONG: %s %s at load_model end (%.1f s after start); not awaited", key, state,
                    time.perf_counter() - _t0)
    if not _futures:
        return
    t = time.perf_counter()
    ready = []
    for key, fut in _futures.items():
        err = fut.exception()
        if err is None:
            ready.append(f"{_name(key)} {fut.result():.1f}s")
        elif key in _deferred:
            raise RuntimeError(f"JIT prebuild of {_name(key)} failed after the model counted on it") from err
        else:
            logger.warning("JIT_PREBUILD: %s failed (%s); the main path builds it itself", _name(key), err)
    logger.info(
        "JIT_PREBUILD: ready after start: %s; load_model end is %.1f s after start and waited %.1f s",
        ", ".join(ready), t - _t0, time.perf_counter() - t,
    )
    _futures.clear()
    _deferred.clear()


def log_weight_digest(model: torch.nn.Module) -> None:
    """SGLANG_BOOT_WEIGHT_DIGEST=1 (validation boots): a position-weighted int32 checksum of every GPU parameter and
    buffer, folded per group (routed experts / the rest), so two boots can be compared for bit-identical weights."""
    import hashlib

    t = time.perf_counter()
    chunk = 1 << 24
    groups = {"experts": hashlib.sha256(), "other": hashlib.sha256()}
    count = nbytes = 0
    weights = None
    named = list(model.named_parameters()) + list(model.named_buffers())
    for name, x in named:
        if not x.is_cuda or x.numel() == 0:
            continue
        b = x.detach().contiguous().view(-1).view(torch.uint8)
        if weights is None:
            weights = torch.arange(1, chunk + 1, device=b.device, dtype=torch.int64) % 1000003
        total = _checksum(b, weights)
        groups["experts" if ".experts." in name else "other"].update(f"{name}:{total};".encode())
        count += 1
        nbytes += b.numel()
    del weights
    torch.cuda.empty_cache()
    logger.info(
        "WEIGHT_DIGEST experts=%s other=%s tensors=%d bytes=%.2f GB in %.1f s",
        groups["experts"].hexdigest()[:16], groups["other"].hexdigest()[:16], count, nbytes / 1e9,
        time.perf_counter() - t,
    )


def _checksum(b: torch.Tensor, weights: torch.Tensor) -> int:
    """Position-weighted sum of the int32 words of a flat uint8 tensor (wraps in int64), plus its tail bytes."""
    if b.storage_offset() % 4:
        b = b.clone()
    words = b[: b.numel() // 4 * 4].view(torch.int32)
    total = int(b[words.numel() * 4 :].to(torch.int64).sum())
    for i in range(0, words.numel(), weights.numel()):
        c = words[i : i + weights.numel()]
        total += int((c.to(torch.int64) * weights[: c.numel()]).sum())
    return total

