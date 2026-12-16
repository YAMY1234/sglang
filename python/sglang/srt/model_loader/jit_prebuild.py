"""Background JIT builds during weight load (SGLANG_JIT_PREBUILD=1, default off).

Model construction and post-load processing build several source-only JIT modules one after another on the main
thread (HC extend boundary, HC boundary-ks, per-token FP8 quant, K39 die-local placement, PLE codec), and the HiCache
host pools and the first warmup step build more after graph capture (compressed-KV encoder and decoder, Mamba state
copies, speculative tree), just before the server registers. With this on,
load_model starts them all in worker threads right away, so they overlap each other and the weight placement. Each
build is the same compile into the same per-boot cache as before; nothing persists across boots. A main-path call that
arrives while its build is still running waits on the builder's file lock and loads the result. The HC readiness
checks at construction instead count on the running build (defer) and finish() verifies it before any forward.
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

_futures: Dict[Hashable, Future] = {}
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


def _run(fn: Callable[[], object], device_index: int) -> float:
    torch.cuda.set_device(device_index)  # the current device is per thread
    fn()
    return time.perf_counter() - _t0


def start(model_config, server_args, device_index: int) -> None:
    """Start the builds (target model only, once per process)."""
    global _t0
    if not ENABLED or _t0:
        return
    _t0 = time.perf_counter()
    jobs = _jobs(model_config, server_args)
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

