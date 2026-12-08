"""PD-decode NVFP4 MLA KV in TensorRT-LLM's row (SGLANG_DSA_D_NVFP4_TRTROW=1).

The gate, the unsupported-mode check, and the dedup-gather buffers shared by every
DSA backend of the process (target verify, draft extend, draft decode): their graphs
and eager forwards replay in order on one stream, so one set serves them all.
"""

from __future__ import annotations

import logging
import threading
import time

import torch

from sglang.srt.environ import envs

MLA_HEAD_DIM = 576
# One compact FP8 row plus its ulist slot.
SCRATCH_ROW_BYTES = MLA_HEAD_DIM + 4

logger = logging.getLogger(__name__)

_graph_buffers: dict = {}
_eager_buffers: dict = {}
# (forward mode, op) pairs seen while a CUDA graph was being captured.
_captured: set = set()
# device -> int64 [4] dedup counters (unique rows, valid picks, union launches, requests),
# one per process, captured into every graph; a host thread logs them.
_stats: dict = {}
STATS_PERIOD_S = 60


def enabled() -> bool:
    return envs.SGLANG_DSA_D_NVFP4_TRTROW.get()


def unsupported_modes(kv_cache_dtype_str: str) -> list[str]:
    """Modes the TRT-row decode pool does not handle; empty when the setup is supported."""
    from sglang.srt.runtime_context import get_disagg, get_exec, get_memory, get_parallel

    exec_config = get_exec()
    memory = get_memory()
    parallel = get_parallel()
    return [
        option
        for bad, option in (
            (get_disagg().disaggregation_mode != "decode", "a role other than PD decode"),
            (exec_config.kernel.dsa_decode_backend != "trtllm", "--dsa-decode-backend != trtllm"),
            (kv_cache_dtype_str not in ("fp8_e4m3", "fp8_e4m3fn"), "--kv-cache-dtype != fp8_e4m3"),
            (exec_config.kernel.enable_fp4_indexer, "--enable-fp4-indexer"),
            (memory.enable_hisparse, "--enable-hisparse"),
            (memory.enable_hierarchical_cache, "--enable-hierarchical-cache"),
            (memory.enable_unified_memory, "--enable-unified-memory"),
            (memory.enable_unified_cache_external_linker, "--enable-unified-cache-external-linker"),
            (parallel.attn_dcp_size > 1, "--dcp-size > 1"),
            (parallel.attn_cp_size > 1, "--attn-cp-size > 1"),
            (parallel.enable_dsa_cache_layer_split, "--enable-dsa-cache-layer-split"),
            (parallel.enable_kv_cache_sharding, "--enable-kv-cache-sharding"),
            (exec_config.overlap.enable_two_batch_overlap, "--enable-two-batch-overlap"),
        )
        if bad
    ]


def scratch_rows(query_rows: int, topk: int, page_size: int) -> int:
    # Every pick may be unique; attention reads the scratch in whole pages.
    return -(-query_rows * topk // page_size) * page_size


def buffer_bytes(query_rows: int, topk: int, page_size: int) -> int:
    """FP8 scratch + ulist, the remap block table, and the two parity counters."""
    return (
        scratch_rows(query_rows, topk, page_size) * SCRATCH_ROW_BYTES
        + query_rows * topk * 4
        + 2 * 4
    )


def graph_query_rows() -> int:
    """Largest number of attention query rows one captured forward carries."""
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import (
        get_exec,
        get_schedule,
        max_speculative_num_draft_tokens,
    )

    decode_config = get_exec().graph.cuda_graph_config.decode
    if decode_config.backend == Backend.DISABLED:
        return 0
    max_bs = max(list(decode_config.bs or ()), default=int(decode_config.max_bs or 0))
    max_running_requests = get_schedule().max_running_requests
    if max_running_requests is not None:
        max_bs = min(max_bs, int(max_running_requests))
    return max_bs * max(int(max_speculative_num_draft_tokens() or 0), 1)


def graph_reservation_gb(topk: int, page_size: int) -> float:
    rows = graph_query_rows()
    if not enabled() or rows <= 0:
        return 0.0
    return buffer_bytes(rows, topk, page_size) / (1 << 30)


def _alloc(device, query_rows: int, topk: int, page_size: int):
    rows = scratch_rows(query_rows, topk, page_size)
    return (
        torch.empty((rows, MLA_HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
        torch.empty(rows, dtype=torch.int32, device=device),
        torch.empty((query_rows, topk), dtype=torch.int32, device=device),
        torch.zeros(2, dtype=torch.int32, device=device),
    )


def stats(device) -> torch.Tensor:
    current = _stats.get(device)
    if current is None:
        current = _stats[device] = torch.zeros(4, dtype=torch.int64, device=device)
        threading.Thread(
            target=_log_union_stats, args=(current,), name="d-nvfp4-union-f", daemon=True
        ).start()
    return current


def _log_union_stats(device_stats: torch.Tensor) -> None:
    """Every STATS_PERIOD_S: read the counters on a private stream (never the compute
    stream) and log the union fraction f = unique rows / valid picks of that window."""
    torch.cuda.set_device(device_stats.device)
    side = torch.cuda.Stream(device=device_stats.device)
    event = torch.cuda.Event()
    host = torch.zeros(4, dtype=torch.int64, pin_memory=True)
    previous = [0, 0, 0, 0]
    while True:
        time.sleep(STATS_PERIOD_S)
        with torch.cuda.stream(side):
            host.copy_(device_stats, non_blocking=True)
            event.record(side)
        event.synchronize()
        current = host.tolist()
        delta = [c - p for c, p in zip(current, previous)]
        previous = current
        if delta[1] == 0:
            continue
        logger.info(
            "D_NVFP4_UNION_F window_s=%d f=%.4f unique=%d valid=%d launches=%d reqs=%d cum_f=%.4f",
            STATS_PERIOD_S,
            delta[0] / delta[1],
            *delta,
            current[0] / current[1],
        )


def reserve_graph_buffers(device, query_rows: int, topk: int, page_size: int) -> None:
    stats(device)
    current = _graph_buffers.get(device)
    if current is None:
        bufs = _graph_buffers[device] = _alloc(device, query_rows, topk, page_size)
        logger.info(
            "D_NVFP4_GRAPH_BUFFERS bytes=%d scratch_rows=%d max_query_rows=%d topk=%d",
            sum(t.numel() * t.element_size() for t in bufs),
            bufs[0].shape[0],
            query_rows,
            topk,
        )
    elif current[2].shape[0] < query_rows:
        # Graphs captured earlier keep pointers into the current buffers.
        raise RuntimeError(
            "TRT-row gather graph buffers cannot grow after the first backend "
            f"reserved them ({current[2].shape[0]} < {query_rows} query rows)"
        )


def note_capture(forward_mode, op: str) -> None:
    """Boot proof: every graph-captured forward mode runs the TRT-row writer before the dedup."""
    if not torch.cuda.is_current_stream_capturing():
        return
    mode = forward_mode.name.lower()
    if op == "dedup":
        assert (mode, "writer") in _captured, (
            f"CUDA graph capture of {mode} reached the TRT-row dedup without the writer"
        )
        if (mode, "dedup") not in _captured:
            logger.info("D_NVFP4_GRAPH_CAPTURED mode=%s writer=1 dedup=1", mode)
    _captured.add((mode, op))


def buffers(device, query_rows: int, topk: int, page_size: int):
    """(scratch [rows, 576] fp8, ulist [rows], remap [query_rows, topk], counters [2], stats [4])."""
    bufs = _graph_buffers.get(device)
    if bufs is None or bufs[2].shape[0] < query_rows:
        assert not torch.cuda.is_current_stream_capturing()
        bufs = _eager_buffers.get(device)
        if bufs is None or bufs[2].shape[0] < query_rows:
            bufs = _eager_buffers[device] = _alloc(device, query_rows, topk, page_size)
    return bufs[0], bufs[1], bufs[2][:query_rows], bufs[3], stats(device)
