from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import os
import weakref
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import torch
from einops import rearrange

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.ops.attention.dsa.fp8_fused_writer_hip import (
    aiter_fused_fp8_qk_write,
    aiter_fused_fp8_writer_available,
    fused_fp8_writer_geometry_supported,
    prepare_aiter_rope_caches,
)
from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import (
    can_use_dsa_fused_store,
    fused_store_index_k_cache,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, is_fp8_fnuz
from sglang.srt.compilation.compilation_config import register_split_op
from sglang.srt.configs.model_config import is_kimi_k31
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
    dcp_all_visible,
    dcp_fused_gather_rows,
    dcp_fused_gather_supported,
    dcp_gather_request_rows,
    dcp_global_topk,
    dcp_row_gather_plan,
    dcp_topk_prepare_step,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import BaseIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_npu_indexer import DSANPUIndexerMixin
from sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph import (
    GRAPH_WEIGHTS_PROJ_LORA_ERROR,
    _is_in_piecewise_or_breakable_cuda_graph,
    bcg_dsa_indexer_prefill_split,
    pcg_dsa_indexer_prefill_split,
)
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.srt.layers.attention.dsa.utils import (
    aiter_can_use_preshuffle_paged_mqa,
    gfx950_fused_indexer_runtime_ok,
    gfx950_model_shape_supported,
    hadamard_preserved,
    is_dsa_enable_prefill_cp,
    is_graph_dsa_split_op_surface,
    resolve_fp8_mqa_logits_fn,
    resolve_fp8_paged_mqa_logits_fn,
    resolve_num_sms,
    resolve_paged_mqa_logits_metadata_fn,
)
from sglang.srt.layers.attention.graph_variants import DSA_DENSE
from sglang.srt.layers.attention.mqa_logits_utils import (
    MQA_LOGITS_BYTES_PER_ELEM,
    MQA_LOGITS_MAX_BYTES_ROCM,
    MQA_LOGITS_ROW_ALIGN_ELEMS,
    MQA_LOGITS_STATIC_SKIP_ELEMS,
    MQA_LOGITS_TOTAL_MEM_FRACTION,
    mqa_logits_budget_bytes,
    mqa_logits_free_mem_fraction,
    mqa_logits_should_chunk,
    mqa_logits_static_budget_bytes,
)
from sglang.srt.layers.layernorm import LayerNorm, RMSNorm
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import (
    get_device,
    get_exec,
    get_parallel,
    get_platform,
)
from sglang.srt.state_capturer.indexer_topk import (
    maybe_capture_indexer_topk,
)
from sglang.srt.utils import (
    add_prefix,
    ceil_align,
    get_bool_env_var,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_npu,
    is_xpu,
    print_info_once,
)
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)
_FUSED_FP8_WRITER_LOGGED = False

_is_cuda = is_cuda()
_is_hip = is_hip()

# Every per-call decline in _gfx950_fused_decode falls through to the standard
# path, which is silent by construction. Without a trace, a config that turns
# the feature off -- rows past the row cap is the easy one to hit -- looks
# identical to one where it is on, and an A/B measures two identical arms.
_FUSED_DECLINE_LOGGED: set = set()


def _decline_fused(reason: str) -> None:
    """Log the first occurrence of each distinct decline reason, then stay quiet."""
    if reason not in _FUSED_DECLINE_LOGGED:
        _FUSED_DECLINE_LOGGED.add(reason)
        logger.info("gfx950 fused DSA indexer declined this call: %s", reason)


_is_npu = is_npu()
_is_xpu = is_xpu()

if not _is_npu:
    from sglang.kernels.ops.attention.dsa import (
        aiter_paged_mqa_logits,
        cutedsl_paged_mqa_logits,
        deepgemm_paged_mqa_logits_native,
        deepgemm_paged_mqa_logits_split,
    )
else:
    aiter_paged_mqa_logits = None
    cutedsl_paged_mqa_logits = None
    deepgemm_paged_mqa_logits_native = None
    deepgemm_paged_mqa_logits_split = None

if _is_cuda:
    from sglang.kernels.ops.attention.dsa import paged_mqa_logits_1blk, pick_dsl_expand
else:
    paged_mqa_logits_1blk = None
    pick_dsl_expand = None

# K31_IDXK4 (default off): MXFP4 index-K cache rows, MXFP4 index query and MXFP4 index logits
# (package sglang/kernels/ops/attention/dsa/k31ht_idxmx). Unset / '0': only the light format module is imported.
from sglang.kernels.ops.kvcache import k31_idxk4_fmt as _k31_idxk4_fmt  # K31_IDXK4
if _k31_idxk4_fmt.ENABLED:
    from sglang.kernels.ops.attention.dsa.k31ht_idxmx import idxmx as _k31ht_idxmx
else:
    _k31ht_idxmx = None
# K31PF_FSTK_MX (default off): the fused indexer top-k on the MXFP4 index operands above (one index-K format on P and D). Needs
# K31_IDXK4=1. Checked here so a bad value fails at import instead of inside the fused top-k precompile's fallback.
_k31pf_fstk_mx_word = os.environ.get("K31PF_FSTK_MX", "")
if _k31pf_fstk_mx_word not in ("", "0", "1"):
    raise ValueError(f"K31PF_FSTK_MX={_k31pf_fstk_mx_word!r}: use 0 or 1")
_K31PF_FSTK_MX = _k31pf_fstk_mx_word == "1"
if _K31PF_FSTK_MX and _k31ht_idxmx is None:
    raise ValueError("K31PF_FSTK_MX=1 needs K31_IDXK4=1 (the MXFP4 index-K format) on this server")
# K31PF_FSTK_BF16R (default off; needs K31PF_FSTK_MX=1): the MX fused scorer reduces the heads in BF16 (DeepGEMM's BF16 path, the
# precision vLLM runs). Checked here so a bad value fails at import; the sampled FSTK check then compares with DeepGEMM's BF16 logits.
_k31pf_fstk_bf16r_word = os.environ.get("K31PF_FSTK_BF16R", "")
if _k31pf_fstk_bf16r_word not in ("", "0", "1"):
    raise ValueError(f"K31PF_FSTK_BF16R={_k31pf_fstk_bf16r_word!r}: use 0 or 1")
_K31PF_FSTK_BF16R = _k31pf_fstk_bf16r_word == "1"
if _K31PF_FSTK_BF16R and not _K31PF_FSTK_MX:
    raise ValueError("K31PF_FSTK_BF16R=1 needs K31PF_FSTK_MX=1 on this server")


def _k31pf_bf16r_check_logits(*args, **kwargs):
    from sglang.kernels.ops.attention.dsa.fused_indexer_topk import bf16r_reference_logits

    return bf16r_reference_logits(*args, **kwargs)


_k31pf_bf16r_u_logged = False
_K31_IDXMX_GRAPH_LOGGED = False  # K31_IDXK4: the prefill graph split op's MXFP4 query line, once a process


def _k31pf_bf16r_unfused_logits(*args, **kwargs):
    """BF16R-U: the unfused MX index logits under K31PF_FSTK_BF16R, in the fused scorer's precision (DeepGEMM's BF16 head
    reduction, as FP32 values on DeepGEMM's aligned row stride)."""
    global _k31pf_bf16r_u_logged
    if not _k31pf_bf16r_u_logged:
        _k31pf_bf16r_u_logged = True
        logger.info("K31PF_FSTK_BF16R ENGAGED site=unfused (DeepGEMM BF16 head reduction on the ragged MX index logits)")
    return _k31pf_bf16r_check_logits(*args, **kwargs)


def _k31pf_ragged_logits_fn(layer_id):
    """K31_IDXK4 ragged (unfused) index logits. BF16R-U: under K31PF_FSTK_BF16R the fused path reduces the heads in BF16, so the
    unfused path must too; otherwise a long row's top-k depends on whether short batch-mates pull its forward under the fused
    path's MIN_MEAN_KEYS gate."""
    if _K31PF_FSTK_BF16R:
        return _k31pf_bf16r_unfused_logits
    return _k31ht_idxmx.ragged_fn(layer_id)


def _k31pf_logits_cols(num_cols: int) -> int:
    """Budget columns of the unfused logits: under K31PF_FSTK_BF16R the BF16 output and its FP32 copy are alive together."""
    return (3 * num_cols + 1) // 2 if _K31PF_FSTK_BF16R else num_cols


_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
_is_fp8_fnuz = is_fp8_fnuz()
_is_gfx95_supported = is_gfx95_supported()
_is_gfx1250_supported = is_gfx1250_supported()
# Whether the aiter preshuffle paged-MQA path (page_size=64 + Preshuffle=True +
# KVBlockSize=64) can be used. Falls back to the legacy page_size=1 / KVBlockSize=1
# path when the gluon kernel is unavailable (Triton<3.5 and no AOT bundle).
_use_aiter_preshuffle = aiter_can_use_preshuffle_paged_mqa()
if _use_aiter and not _use_aiter_preshuffle:
    logger.warning(
        "ROCm DSA indexer: aiter preshuffle paged-MQA path is unavailable "
        "(needs Triton>=3.5.0 or AITER_ENABLE_AOT_GLUON_PA_MQA_LOGITS=1); "
        "falling back to legacy page_size=1 / KVBlockSize=1 path."
    )
if _is_cuda:
    try:
        import deep_gemm
    except ImportError as e:
        deep_gemm = e

if _is_xpu:
    from sgl_kernel import fp8_mqa_logits as sgl_fp8_mqa_logits
    from sgl_kernel import fp8_paged_mqa_logits as sgl_fp8_paged_mqa_logits

if _use_aiter:
    from aiter.ops.cache import indexer_k_quant_and_cache

from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.interleave import is_interleave_extend
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.dcp.layout import dsa_shards_index_k, get_dcp_lens
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner import get_is_capture_mode

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool


DUAL_STREAM_TOKEN_THRESHOLD = 1024 if _is_cuda else 0
# decode rows up to which the merged [wk | weights_proj] GEMM uses tiny_gemm
# (cuBLAS beyond: same at 32 rows, faster at 48+ on B300)
_MERGED_K_GATE_MAX_M = 16
# Kimi-K3.1 prefill extends with at least this many rows split the indexer
# (logits and top-k) across the attention-TP ranks and all-gather the top-k
_INDEXER_TP_SPLIT_MIN_ROWS = 1024


# Opt-in (default off): size the chunked prefill MQA logits by each chunk's own
# longest KV window instead of the batch's whole flattened KV. DeepGEMM's
# compressed layout (max_seqlen_k > 0) stores logits[i, j] = score of
# kv[ks'[i] + j]; with ks' = ks & ~3 the top-k reads the same window at
# row_starts = ks & 3, so its problem (window, head mask, offsets) is unchanged.
_PER_WINDOW_LOGITS_ENV = "SGLANG_K31_DSA_PER_WINDOW_LOGITS"
# Report the per-window chunking every this many planned extends (per process).
_PER_WINDOW_LOG_EVERY = 512
# Check the host widths against the device ks/ke on this many first plans.
_PER_WINDOW_VERIFY_PLANS = 4


@functools.lru_cache(maxsize=1)
def _fused_topk_precompile() -> bool:
    """Builds the fused indexer top-k at model load; any failure keeps the unfused path."""
    try:
        from sglang.kernels.ops.attention.dsa import fused_indexer_topk as _fstk
        from sglang.kernels.ops.attention.dsa.fused_indexer_topk import _jit_module

        # The module the served call loads (its words pick it), so the first P forward compiles nothing.
        _jit_module(serving=True, k64=_fstk.K31PF_K64, mx=_K31PF_FSTK_MX, bf16r=_K31PF_FSTK_BF16R, lstore=_fstk.K31PF_LSTORE,
                    sel2t=_fstk.K31PF_SEL2T and _fstk.K31PF_SEL2, sfw=_fstk.K31PF_SFW, ring3=_fstk.K31PF_RING3, mxk128=_fstk.K31PF_MXK128,
                    mdiet=_fstk.K31PF_MDIET, sel2h=_fstk.K31PF_SEL2H and _fstk.K31PF_SEL2, taur4=_fstk.K31PF_TAUR4,
                    tsplit=_fstk.K31PF_TSPLIT, mr3=_fstk.K31PF_MR3, w3=_fstk.K31PF_W3,
                    sel2f=_fstk.K31PF_SEL2F and _fstk.K31PF_SEL2T and _fstk.K31PF_SEL2, taunv=_fstk.K31PF_TAUNV,
                    sel2w=_fstk.K31PF_SEL2W and _fstk.K31PF_SEL2T and _fstk.K31PF_SEL2,
                    sel2p=_fstk.K31PF_SEL2P and _fstk.K31PF_SEL2 and _fstk.K31PF_BF16R,
                    mcv=_fstk.K31PF_MCV,
                    # K31PF_FSTK_LDP (0041): pass the word only when it is on, so the call is unchanged without it.
                    **({"ldp": True} if getattr(_fstk, "K31PF_LDP", False) else {}),
                    # K31PF_FSTK_RSPLIT (0042b): the same, so the RSPLIT variant (suffix 93) is the one built at load.
                    **({"rsplit": True} if getattr(_fstk, "K31PF_RSPLIT", False) else {}),
                    # K31PF_FSTK_LDPL (0041c): the same, so the LDP-LEAN variant (suffix 97) is the one built at load.
                    **({"ldpl": True} if getattr(_fstk, "K31PF_LDPL", False) else {}))
        return True
    except Exception:
        if _K31PF_FSTK_MX:  # the word asks for the MXFP4 fused path: a failed build fails the boot (no silent fallback)
            raise
        logger.warning(
            "SGLANG_DSA_FUSED_INDEXER_TOPK: build failed, using the unfused path",
            exc_info=True,
        )
        return False


_FUSED_TOPK_STATS = None
_FUSED_TOPK_SCRATCH: Dict[int, Any] = {}
_K31_P_TOPK_SCRATCH_DEFAULT_POOL = (
    os.environ.get("SGLANG_K31_P_TOPK_SCRATCH_DEFAULT_POOL", "1") == "1"
)


class _FusedTopkScratch:
    """The fused path's workspace, allocated once per device on the first call at the unfused
    path's logits budget and never reallocated: per-call scratch of varying size fragmented
    the caching allocator next to the KV pool."""

    def __init__(self, device: torch.device, budget: int):
        # Created inside a forward but kept for the process: take it from the default stream's
        # pool, so it does not sit mid-segment in the forward stream's per-batch pool.
        stream = torch.cuda.default_stream(device) if _K31_P_TOPK_SCRATCH_DEFAULT_POOL else None
        with torch.cuda.stream(stream):
            self.workspace = torch.empty(budget, device=device, dtype=torch.uint8)
        logger.info(
            "SGLANG_DSA_FUSED_INDEXER_TOPK: %.0f MiB workspace on %s", budget / 2**20, device
        )

    @staticmethod
    def get(device: torch.device, budget: int) -> "_FusedTopkScratch":
        idx = device.index
        if idx not in _FUSED_TOPK_SCRATCH:
            _FUSED_TOPK_SCRATCH[idx] = _FusedTopkScratch(device, budget)
        return _FUSED_TOPK_SCRATCH[idx]


class _IndexerTopkTimer:
    """Debug: GPU time of the prefill top-k (scores + selection) from CUDA events, read
    once they complete (no host sync), logged every ``interval`` calls."""

    def __init__(self, interval: int):
        self.interval = interval
        self.pending = []
        # calls, rows, ms, keys (row x key pairs scored); then the same four for fused-path calls
        self.window = [0, 0, 0.0, 0, 0, 0, 0.0, 0]
        self.total = [0, 0, 0.0, 0, 0, 0, 0.0, 0]

    def start(self) -> torch.cuda.Event:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def stop(
        self, start: torch.cuda.Event, rows: int, keys: int = 0, fused: bool = False
    ) -> None:
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.pending.append((start, end, rows, keys, fused))
        while self.pending and self.pending[0][1].query():
            s, e, n, k, f = self.pending.pop(0)
            ms = s.elapsed_time(e)
            for acc in (self.window, self.total):
                acc[0] += 1
                acc[1] += n
                acc[2] += ms
                acc[3] += k
                if f:
                    acc[4] += 1
                    acc[5] += n
                    acc[6] += ms
                    acc[7] += k
            if self.window[0] >= self.interval:
                c, r, t, k, fc, fr, ft, fk = self.window
                logger.info(
                    "IDXT window calls=%d rows=%d ms=%.3f ms_per_call=%.4f "
                    "total calls=%d rows=%d ms=%.1f "
                    "keys=%d ps_per_row_key=%.3f "
                    "fused calls=%d rows=%d keys=%d ms=%.3f ps_per_row_key=%.3f",
                    c, r, t, t / c, *self.total[:3],
                    k, t * 1e9 / k if k else 0.0, fc, fr, fk, ft,
                    ft * 1e9 / fk if fk else 0.0,
                )
                self.window = [0, 0, 0.0, 0, 0, 0, 0.0, 0]


_INDEXER_TOPK_TIMER: Any = False


def _indexer_topk_timer() -> Optional[_IndexerTopkTimer]:
    global _INDEXER_TOPK_TIMER
    if _INDEXER_TOPK_TIMER is False:
        interval = envs.SGLANG_DSA_INDEXER_TOPK_TIMING_INTERVAL.get()
        _INDEXER_TOPK_TIMER = _IndexerTopkTimer(interval) if interval > 0 else None
    return _INDEXER_TOPK_TIMER


def _fused_topk_stats():
    global _FUSED_TOPK_STATS
    if _FUSED_TOPK_STATS is None:
        from sglang.kernels.ops.attention.dsa.fused_indexer_topk import (
            FusedTopKStats,
        )

        _FUSED_TOPK_STATS = FusedTopKStats(
            envs.SGLANG_DSA_FUSED_INDEXER_TOPK_LOG_INTERVAL.get(),
            envs.SGLANG_DSA_FUSED_INDEXER_TOPK_CHECK_INTERVAL.get(),
        )
    return _FUSED_TOPK_STATS


@functools.lru_cache(maxsize=1)
def _per_window_logits_requested() -> bool:
    on = os.environ.get(_PER_WINDOW_LOGITS_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if on:
        logger.info(
            "%s=1: chunked prefill MQA logits are sized by each chunk's longest "
            "KV window (DeepGEMM compressed logits)",
            _PER_WINDOW_LOGITS_ENV,
        )
    return on


@functools.lru_cache(maxsize=1)
def _compressed_mqa_logits_fn():
    """deep_gemm.fp8_mqa_logits if it takes max_seqlen_k (the compressed layout),
    else None: the torch fallback and older DeepGEMM keep the full-width path."""
    fn = resolve_fp8_mqa_logits_fn()
    try:
        import deep_gemm
    except ImportError:
        return None
    if fn is not getattr(deep_gemm, "fp8_mqa_logits", None):
        return None
    try:
        has_arg = "max_seqlen_k" in inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pybind builtins: the arg names are in the doc
        has_arg = "max_seqlen_k" in (getattr(fn, "__doc__", None) or "")
    if not has_arg:
        logger.warning(
            "%s=1 ignored: deep_gemm.fp8_mqa_logits has no max_seqlen_k",
            _PER_WINDOW_LOGITS_ENV,
        )
        return None
    return fn


@functools.lru_cache(maxsize=None)
def _per_window_fallback_once(reason: str) -> None:
    logger.info(
        "%s=1: full-width MQA logits kept (%s); logged once per reason",
        _PER_WINDOW_LOGITS_ENV,
        reason,
    )


class _PerWindowPlan(NamedTuple):
    # (start, end, width) per chunk, in absolute rows; width = max over the rows
    # of (ke - (ks & ~3)), the compressed logits' max_seqlen_k
    chunks: Tuple[Tuple[int, int, int], ...]
    ks_aligned: torch.Tensor  # rows [row_lo, row_hi): ks & ~3, int32, device
    row_rem: torch.Tensor  # rows [row_lo, row_hi): ks & 3, int32, device
    old_chunks: int  # full-width chunks the default path would run


if _is_cuda or _is_hip:
    # Plain-torch graph helpers: usable wherever the split-op surface is.
    from sglang.srt.layers.attention.dsa.head_gate import (
        logits_head_gate_graph,
        scale_head_gate_graph,
    )

if _is_cuda:
    from sglang.kernels.ops.attention.dsa.indexer_k import (
        fused_k_indexer_norm_rope,
        fused_k_indexer_norm_rope_store,
    )
    from sglang.kernels.ops.attention.dsa.indexer_q import (
        fused_q_indexer_rope_first_quant,
    )

    @register_custom_op(mutates_args=["topk_indices"])
    @register_split_op()
    def broadcast_indexer_topk_from_rank0_(topk_indices: torch.Tensor) -> None:
        _broadcast_indexer_topk_from_rank0_impl(topk_indices)


def _broadcast_indexer_topk_from_rank0_impl(topk_indices: torch.Tensor) -> None:
    group = get_parallel().attn_tp_group
    if group.world_size == 1:
        return

    # PyNCCL is the faster path under capture, but it is not a precondition:
    # a split attn-TP group is built without one (parallel_state.py), and the
    # process-group broadcast captures and replays correctly.
    if (
        topk_indices.device.type == "cuda"
        and torch.cuda.is_current_stream_capturing()
        and group.pynccl_comm is not None
    ):
        with group.pynccl_comm.change_state(enable=True):
            group.pynccl_comm.broadcast(topk_indices, src=0)
    else:
        group.broadcast(topk_indices, src=0)


def _broadcast_indexer_topk_from_rank0(
    topk_indices: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    # Sync only the finalized indexer output. Internal topk_transform calls can
    # be chunked differently across ranks, which would make collectives diverge.
    if topk_indices is None or not envs.SGLANG_DSA_TOPK_BROADCAST.get():
        return topk_indices

    if is_in_tc_piecewise_cuda_graph():
        broadcast_indexer_topk_from_rank0_(topk_indices)
    else:
        _broadcast_indexer_topk_from_rank0_impl(topk_indices)
    return topk_indices


def _make_eager_idle_topk_result(
    x: torch.Tensor, index_topk: int, return_indices: bool
) -> Optional[torch.Tensor]:
    if not return_indices:
        return None
    return torch.full(
        (x.shape[0], index_topk),
        -1,
        dtype=torch.int32,
        device=x.device,
    )


def _index_k_write_targets(pool, layer_id: int, loc: torch.Tensor):
    """(index-K buffer, token slots, selected token rows or None) to write."""
    shard_pool = get_kv_shard_pool(pool)
    if shard_pool is None:
        return ((pool.get_index_k_with_scale_buffer(layer_id=layer_id), loc, None),)
    return shard_pool.index_key_cache.write_targets(layer_id, loc)


def _index_k_dcp() -> Tuple[int, int]:
    """(size, rank) of the DCP group Kimi-K3.1 shards index-K over by token, or
    (1, 0): other models keep index-K replicated under DCP."""
    if not dsa_shards_index_k():
        return 1, 0
    parallel = get_parallel()
    return parallel.attn_dcp_size, parallel.attn_dcp_rank


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    if _is_hip:
        from fast_hadamard_transform import hadamard_transform
    elif _is_xpu:
        from sgl_kernel import hadamard_transform
    else:
        from sglang.kernels.ops.quantization.hadamard import hadamard_transform

    hidden_size = x.size(-1)
    assert (hidden_size & (hidden_size - 1)) == 0, (
        "Hidden size must be a power of 2 for Hadamard transform."
    )
    return hadamard_transform(x, scale=hidden_size**-0.5)


class Indexer(DSANPUIndexerMixin, BaseFusedOp):
    _MQA_LOGITS_BYTES_PER_ELEM = MQA_LOGITS_BYTES_PER_ELEM
    _MQA_LOGITS_STATIC_SKIP_ELEMS = MQA_LOGITS_STATIC_SKIP_ELEMS
    _MQA_LOGITS_TOTAL_MEM_FRACTION = MQA_LOGITS_TOTAL_MEM_FRACTION
    _MQA_LOGITS_MAX_BYTES_ROCM = MQA_LOGITS_MAX_BYTES_ROCM
    # One measured budget per device for the process lifetime.
    _mqa_logits_budget_bytes: Dict[int, int] = {}
    # Per-window logits: one plan per device, reused by every layer of a forward
    # (keyed by the forward's attention metadata, held weakly).
    _per_window_plan_cache: Dict[int, Tuple[Any, Tuple[int, ...], _PerWindowPlan]] = {}
    _per_window_stats: Dict[str, int] = {"plans": 0, "old": 0, "new": 0, "disabled": 0}

    @staticmethod
    def _mqa_logits_free_mem_fraction() -> float:
        return mqa_logits_free_mem_fraction()

    def __init__(
        self,
        hidden_size: int,
        index_n_heads: int,
        index_head_dim: int,
        rope_head_dim: int,
        index_topk: int,
        q_lora_rank: int,
        max_position_embeddings: int,
        rope_theta: float,
        layer_id: int,
        scale_fmt: Optional[str],
        block_size: int = 128,
        rope_scaling: Optional[Dict[str, Any]] = None,
        is_neox_style: bool = True,
        prefix: str = "",
        quant_config: Optional[QuantizationConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
        config=None,
    ):
        super().__init__()
        index_rope_dim = getattr(config, "index_rope_dim", None)
        if index_rope_dim is not None:
            rope_head_dim = index_rope_dim
        self.skip_rope = rope_head_dim == 0
        self.apply_hadamard = getattr(config, "index_apply_hadamard", True)
        self.bf16_head_gate = not self.apply_hadamard
        k_norm_eps = getattr(config, "index_k_norm_eps", None)
        self.hidden_size = hidden_size
        self.n_heads = index_n_heads
        self.head_dim = index_head_dim
        self.rope_head_dim = rope_head_dim
        self.index_topk = index_topk
        self.q_lora_rank = q_lora_rank
        self.layer_id = layer_id
        self.is_neox_style = is_neox_style
        self.block_size = block_size
        self.scale_fmt = scale_fmt
        self.use_dsa_indexer_fusion = (
            _is_cuda
            and not envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.get()
            and not is_neox_style
            and not self.skip_rope
        )
        index_k_uses_rmsnorm = (
            config is not None
            and getattr(config, "index_k_norm_type", "layer") == "rms"
        )
        aiter_fused_fp8_requested = (
            _is_hip
            and _use_aiter
            and not envs.SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER.get()
        )
        self.use_aiter_fused_fp8_writer = (
            aiter_fused_fp8_requested
            and not self.skip_rope
            and not index_k_uses_rmsnorm
            and fused_fp8_writer_geometry_supported(
                self.head_dim, self.rope_head_dim, self.block_size
            )
            and aiter_fused_fp8_writer_available()
        )
        self.alt_stream = alt_stream
        self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        if _is_cuda:
            self.sm_count = resolve_num_sms()
            self.half_device_sm_count = ceil_align(self.sm_count // 2, 8)
            pp_size = get_parallel().pp_size
            self.logits_with_pp_recv = (
                pp_size > 1 and not get_parallel().pp_group.is_last_rank
            )
        else:
            self.logits_with_pp_recv = False

        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )

        if self.use_dsa_indexer_fusion:
            self.wk_weights_proj = ReplicatedLinear(
                self.hidden_size,
                self.head_dim + self.n_heads,
                bias=False,
                params_dtype=torch.bfloat16,
                prefix=add_prefix("wk_weights_proj", prefix),
            )
        else:
            self.wk = ReplicatedLinear(
                self.hidden_size,
                self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("wk", prefix),
            )
            self.weights_proj = ReplicatedLinear(
                self.hidden_size,
                self.n_heads,
                bias=False,
                params_dtype=torch.bfloat16,
                prefix=add_prefix("weights_proj", prefix),
            )
        k_norm_eps_kwargs = {} if k_norm_eps is None else {"eps": k_norm_eps}
        if index_k_uses_rmsnorm:
            self.k_norm = RMSNorm(self.head_dim, **k_norm_eps_kwargs)
        else:
            self.k_norm = LayerNorm(
                self.head_dim,
                dtype=(
                    torch.float32
                    if self.use_aiter_fused_fp8_writer
                    else (torch.bfloat16 if _use_aiter else torch.float32)
                ),
                **k_norm_eps_kwargs,
            )
        self.rotary_emb = (
            None
            if self.skip_rope
            else get_rope_wrapper(
                rope_head_dim,
                rotary_dim=rope_head_dim,
                max_position=max_position_embeddings,
                base=rope_theta,  # type: ignore
                rope_scaling=rope_scaling,
                is_neox_style=is_neox_style,
                device=get_device().device,
            )
        )
        if self.use_aiter_fused_fp8_writer and not (
            hasattr(self.rotary_emb, "cos_cache")
            and hasattr(self.rotary_emb, "sin_cache")
        ):
            self.use_aiter_fused_fp8_writer = False
            self.k_norm = LayerNorm(self.head_dim, dtype=torch.bfloat16)
        if (
            aiter_fused_fp8_requested
            and not self.use_aiter_fused_fp8_writer
            and envs.SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER.is_set()
        ):
            logger.warning(
                "SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER=0 but unsupported; "
                "using the legacy ROCm indexer writer"
            )
        elif self.use_aiter_fused_fp8_writer:
            self._fused_fp8_rope_cache_key = None
            self._fused_fp8_cos_cache = None
            self._fused_fp8_sin_cache = None
        self.softmax_scale = self.head_dim**-0.5
        # [wk | weights_proj] rows for the merged GEMM, see prepare_merged_k_gate
        self._wk_gate_weight: Optional[torch.Tensor] = None
        self.num_init_tokens = self.num_local_tokens = 0
        self.tp_split_min_rows: Optional[int] = None
        if config is not None and is_kimi_k31(config):
            self.tp_split_min_rows = _INDEXER_TP_SPLIT_MIN_ROWS
        if config is not None:
            self.num_init_tokens = getattr(config, "index_init_tokens", 0)
            self.num_local_tokens = getattr(config, "index_local_tokens", 0)
        if dsa_shards_index_k() and (self.num_init_tokens or self.num_local_tokens):
            raise ValueError(
                "DSA with --dcp-size > 1 does not support index_init_tokens / "
                "index_local_tokens."
            )
        self._fused_topk_ready = (
            _is_cuda
            and envs.SGLANG_DSA_FUSED_INDEXER_TOPK.get()
            and _fused_topk_precompile()
        )

        self.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.resolve(
            get_exec().kernel.dsa_paged_mqa_logits_backend
        )

        # gfx950 fused decode indexer. All three conditions below must hold; the
        # runtime half is dsa/utils.gfx950_fused_indexer_runtime_ok.
        gfx950_shape_ok = gfx950_model_shape_supported(
            head_dim=self.head_dim,
            rope_head_dim=self.rope_head_dim,
            n_heads=self.n_heads,
            index_topk=self.index_topk,
            q_lora_rank=self.q_lora_rank,
            hidden_size=self.hidden_size,
            quant_block=self.block_size,
            scale_fmt=self.scale_fmt,
            is_neox_style=is_neox_style,
            k_norm=self.k_norm,
            num_init_tokens=self.num_init_tokens,
            num_local_tokens=self.num_local_tokens,
        )
        # Node 2 takes bf16 head weights, so weights_proj must be bf16. wq_b and
        # wk must be both bf16 (merged into the fused GEMV) or both block-FP8
        # (their own GEMMs run); Gfx950FusedIndexer._constants and run() handle
        # no mix of the two. Resolve every module defensively:
        # use_dsa_indexer_fusion builds wk_weights_proj and leaves wk/weights_proj
        # undefined, and a quantised checkpoint may name its parameter something
        # other than `weight`, so neither the modules nor their `.weight` can be
        # assumed to exist.
        wk_w = getattr(getattr(self, "wk", None), "weight", None)
        wp_w = getattr(getattr(self, "weights_proj", None), "weight", None)
        wq_b_w = getattr(getattr(self, "wq_b", None), "weight", None)
        gfx950_weights_ok = (
            wk_w is not None
            and wp_w is not None
            and wq_b_w is not None
            and wp_w.dtype == torch.bfloat16
            and wk_w.dtype == wq_b_w.dtype
            and wk_w.dtype in (torch.bfloat16, fp8_dtype)
        )
        if gfx950_shape_ok and not gfx950_weights_ok:
            logger.info(
                "gfx950 fused DSA indexer disabled: needs bf16 weights_proj and "
                "wk/wq_b both bf16 or both fp8, got wk=%s weights_proj=%s wq_b=%s",
                getattr(wk_w, "dtype", None),
                getattr(wp_w, "dtype", None),
                getattr(wq_b_w, "dtype", None),
            )
        # Order matters: gfx950_fused_indexer_runtime_ok() ends by JIT-building
        # four HIP extensions, so it goes last. Evaluated first it would compile
        # them on every gfx950 server -- minutes, serialised across TP ranks on
        # torch's build lock -- for models the shape gate then rejects anyway.
        self.use_gfx950_fused_indexer = (
            not self.use_dsa_indexer_fusion
            and gfx950_shape_ok
            and gfx950_weights_ok
            and gfx950_fused_indexer_runtime_ok()
        )
        self._gfx950_fused = None
        if (
            # Only when asked for by name: unset, this path is a default.
            get_exec().kernel.enable_dsa_fused_indexer is True
            and not self.use_gfx950_fused_indexer
        ):
            logger.info(
                "gfx950 fused DSA indexer not used on this layer: "
                "dsa_indexer_fusion=%s shape_supported=%s weights_supported=%s",
                self.use_dsa_indexer_fusion,
                gfx950_shape_ok,
                gfx950_weights_ok,
            )
        if self.use_gfx950_fused_indexer:
            # The fused kernels write Hadamard-rotated index-K, and prefill must
            # write the same format; the AITER fused FP8 writer skips the rotation.
            self.use_aiter_fused_fp8_writer = False
            self.k_norm = LayerNorm(self.head_dim, dtype=torch.bfloat16)
            # Off rather than fatal: without the fused path both phases share a format.
            self.use_gfx950_fused_indexer = hadamard_preserved(self)
        if self.use_gfx950_fused_indexer:
            from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
                Gfx950FusedIndexer,
                prealloc_workspace,
            )

            self._gfx950_fused = Gfx950FusedIndexer(self)
            self._derived_weight_cache_error = (
                "Online weight updates are not supported while the gfx950 fused "
                "DSA indexer is enabled: it keeps one-time copies of k_norm (and "
                "of [wk ; weights_proj] on bf16 checkpoints). Restart with "
                "--no-enable-dsa-fused-indexer to allow online updates."
            )

            # Take the workspace here, while weights load, so calculate_pool_sizes still
            # sees the real free memory. Deferring it left the pools sized against memory
            # that was about to be taken.
            _PAGE_SLACK = 4  # pages of headroom over the derived width
            max_ctx = getattr(config, "max_position_embeddings", 0) or 0
            extra = 4
            try:
                from sglang.srt.runtime_context import get_spec

                if get_spec().speculative_num_draft_tokens is not None:
                    extra += int(get_spec().speculative_num_draft_tokens)
            except Exception:  # spec config not available: the +4 still applies
                pass
            if max_ctx:
                pages = -(-(max_ctx + extra) // 64) + _PAGE_SLACK
                max_ctx = pages * 64
            if max_ctx:
                prealloc_workspace(
                    device=torch.device("cuda", torch.cuda.current_device()),
                    max_cols=max_ctx,
                    fp8_dtype=fp8_dtype,
                )

        # After the gfx950 fused indexer's gate, which may turn the writer off.
        global _FUSED_FP8_WRITER_LOGGED
        if self.use_aiter_fused_fp8_writer and not _FUSED_FP8_WRITER_LOGGED:
            logger.info("Enabled AITER fused FP8 DSA indexer writer")
            _FUSED_FP8_WRITER_LOGGED = True

    @contextlib.contextmanager
    def _with_real_sm_count(self):
        # When pipeline parallelism is enabled, each PP rank initiates a recv operation after the _pp_launch_batch
        # request to receive the PP proxy tensor or output from the previous stage, occupying one SM resource.
        # Model execution runs in parallel with the recv operation, so the SMs available to the indexer must be reduced
        # by 1. Currently, the last rank starts the send result + recv request only after waiting for execution results.
        if self.logits_with_pp_recv:
            pp_recv_sm_count = 1
            with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                self.sm_count - pp_recv_sm_count
            ):
                yield
        else:
            yield

    @property
    def _indexer_cos_sin_cache(self) -> torch.Tensor:
        return self.rotary_emb.cos_sin_cache

    def prepare_merged_k_gate(self) -> None:
        # Post-load, before graph capture: the bf16-head-gate decode reads x once
        # through [wk | weights_proj], whose weights become views of it.
        if not (
            _is_cuda
            and self.bf16_head_gate
            and self.skip_rope
            and not self.use_dsa_indexer_fusion
            and self.wk.weight.dtype == torch.bfloat16
            and self.weights_proj.weight.dtype == torch.bfloat16
        ):
            return
        from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm

        n, k = self.head_dim + self.n_heads, self.wk.weight.shape[1]
        if not can_use_tiny_gemm(n, k, max_m=_MERGED_K_GATE_MAX_M):
            return
        merged = torch.cat([self.wk.weight.data, self.weights_proj.weight.data])
        self.wk.weight.data = merged[: self.head_dim]
        self.weights_proj.weight.data = merged[self.head_dim :]
        self._wk_gate_weight = merged

    def _k31_idxmx_graph_query(
        self, query: torch.Tensor, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ):
        """K31_IDXK4 in the prefill graph split op (PCG/BCG): the MXFP4 index query and head gates that the eager prefill path
        makes in forward_cuda (the same head-gate input, then _k31ht_idxmx.quantize_query). The split op's own FP8 query
        (act_quant or the FP8 head-gate kernel) is not a K31_IDXK4 operand: the MXFP4 ragged logits and the fused scorer read
        q.q4 / q.sf. Returns None when K31_IDXK4 is off, so the split op is unchanged then."""
        global _K31_IDXMX_GRAPH_LOGGED
        if _k31ht_idxmx is None:
            return None
        # The head-gate input exactly as forward_cuda builds x_for_gate for its K31_IDXK4 branch.
        if _use_aiter and _is_gfx95_supported and isinstance(x, tuple) and len(x) == 3:
            x_for_gate = x
        elif isinstance(x, tuple):
            assert len(x) in (
                2,
                3,
            ), "For tuple input, only (x, x_s) or (x, x_s, y) formats are accepted"
            x_q, x_s = x[0], x[1]
            if (
                x_s is not None
                and x_q.dim() == 2
                and x_s.dim() == 2
                and x_q.shape[0] == x_s.shape[0]
            ):
                m, n = x_q.shape
                ng = x_s.shape[1]
                if ng > 0 and n % ng == 0:
                    group = n // ng
                    x_for_gate = (
                        x_q.to(torch.float32)
                        .view(m, ng, group)
                        .mul_(x_s.to(torch.float32).unsqueeze(-1))
                        .view(m, n)
                        .to(torch.bfloat16)
                    )
                else:
                    x_for_gate = x_q.to(torch.bfloat16)
            else:
                x_for_gate = x_q.to(torch.bfloat16)
        else:
            x_for_gate = x
        if not _K31_IDXMX_GRAPH_LOGGED:
            _K31_IDXMX_GRAPH_LOGGED = True
            logger.info(
                "K31_IDXK4 prefill graph split op: MXFP4 index query + head gates "
                "(the eager prefill path's quantize_query), rows %d",
                query.shape[0],
            )
        return _k31ht_idxmx.quantize_query(
            query.contiguous(),
            self._weights_proj_bf16_in_fp32_out(x_for_gate),
            self.softmax_scale,
            id(self),
        )

    def _weights_proj_bf16_in_fp32_out(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ) -> torch.Tensor:
        # aiter (ROCm gfx95): extract the passthrough bf16 tensor from the
        # 3-tuple (fp8, scale, bf16) produced by fused_rms_fp8_group_quant,
        # avoiding an expensive FP8-to-bf16 dequantization.
        if _use_aiter and _is_gfx95_supported and isinstance(x, tuple) and len(x) == 3:
            x = x[2]
        if _is_cuda:
            if self.bf16_head_gate:
                return torch.mm(x, self.weights_proj.weight.t())
            return torch.mm(x, self.weights_proj.weight.t(), out_dtype=torch.float32)

        weights, _ = self.weights_proj(x)
        if _is_hip:
            # Return bf16; multiplying with q_scale promotes back to fp32.
            return weights
        return weights.float()

    def _project_and_scale_head_gates(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ):
        if self.bf16_head_gate:
            return self._bf16_head_gate(x)
        return self._project_and_scale_head_gates_fp32(x)

    def _get_logits_head_gate(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]], q_scale: torch.Tensor
    ):
        if self.bf16_head_gate:
            return self._bf16_head_gate(x).unsqueeze(-1) * q_scale * self.softmax_scale
        return self._get_logits_head_gate_fp32(x, q_scale)

    def _bf16_head_gate(self, x: torch.Tensor) -> torch.Tensor:
        # Eager: torch.compile may drop the intermediate bf16 rounding.
        weights = self._weights_proj_bf16_in_fp32_out(x)
        assert weights.dtype == torch.bfloat16
        return (weights * self.n_heads**-0.5).float()

    @torch.compile(dynamic=True)
    def _project_and_scale_head_gates_fp32(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ):
        weights = self._weights_proj_bf16_in_fp32_out(x)
        weights = weights * self.n_heads**-0.5
        return weights

    @torch.compile(dynamic=True)
    def _get_logits_head_gate_fp32(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]], q_scale: torch.Tensor
    ):
        weights = self._weights_proj_bf16_in_fp32_out(x)
        weights = weights * self.n_heads**-0.5
        weights = weights.unsqueeze(-1) * q_scale * self.softmax_scale
        return weights

    @torch.compile(dynamic=True)
    def _apply_q_scale_and_softmax_scale(
        self, weights: torch.Tensor, q_scale: torch.Tensor
    ):
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    @torch.compile(dynamic=True)
    def _scale_head_gates(self, weights_raw: torch.Tensor, q_scale: torch.Tensor):
        weights = weights_raw * self.n_heads**-0.5
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    def _fused_k_weights(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._split_k_weights(self._k_gate_gemm(x))

    def _k_gate_gemm(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_dsa_indexer_fusion:
            return self.wk_weights_proj(x)[0]
        from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

        if x.shape[0] <= _MERGED_K_GATE_MAX_M:
            return tiny_gemm_bf16(x, self._wk_gate_weight, max_m=_MERGED_K_GATE_MAX_M)
        return torch.mm(x, self._wk_gate_weight.t())

    def _split_k_weights(self, kw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # [key | head gate] output of a merged wk / weights_proj GEMM
        return kw.split([self.head_dim, self.n_heads], dim=-1)

    def _aiter_fused_fp8_active(self, forward_batch: ForwardBatch) -> bool:
        if not self.use_aiter_fused_fp8_writer:
            return False
        if is_cp_active(forward_batch) or forward_batch.attn_cp_metadata is not None:
            return False
        # Layer-split needs a no-write fused mode for non-owners; fall back.
        return not hasattr(get_token_to_kv_pool(), "_is_layer_owned")

    def _aiter_fused_fp8_rope_caches(
        self, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (str(device), dtype)
        if self._fused_fp8_rope_cache_key != key:
            self._fused_fp8_cos_cache, self._fused_fp8_sin_cache = (
                prepare_aiter_rope_caches(
                    self.rotary_emb.cos_cache,
                    self.rotary_emb.sin_cache,
                    device=device,
                    dtype=dtype,
                )
            )
            self._fused_fp8_rope_cache_key = key
        return self._fused_fp8_cos_cache, self._fused_fp8_sin_cache

    def _aiter_fused_fp8_prepare_and_store(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        *,
        num_tokens: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        query, _ = self.wq_b(q_lora)
        query = query.view(-1, self.n_heads, self.head_dim)
        key, _ = self.wk(x)
        weights_raw = self._weights_proj_bf16_in_fp32_out(x)

        out_cache_loc = forward_batch.out_cache_loc
        if num_tokens is not None:
            query = query[:num_tokens]
            key = key[:num_tokens]
            weights_raw = weights_raw[:num_tokens]
            positions = positions[:num_tokens]
            out_cache_loc = out_cache_loc[:num_tokens]
        if out_cache_loc.dtype != torch.int64:
            out_cache_loc = out_cache_loc.to(torch.int64)
        if not out_cache_loc.is_contiguous():
            out_cache_loc = out_cache_loc.contiguous()

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        kv_cache = (
            pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            .view(-1, pool.index_page_size, self.head_dim + 4)
            .view(fp8_dtype)
        )

        q_fp8 = torch.empty_like(query, dtype=fp8_dtype)
        weights = torch.empty_like(weights_raw, dtype=torch.float32)
        cos_cache, sin_cache = self._aiter_fused_fp8_rope_caches(
            query.device, query.dtype
        )
        aiter_fused_fp8_qk_write(
            query,
            q_fp8,
            weights_raw,
            weights,
            key,
            kv_cache,
            out_cache_loc,
            self.k_norm.weight,
            self.k_norm.bias,
            positions,
            cos_cache,
            sin_cache,
            self.k_norm.variance_epsilon,
            self.block_size,
            self.scale_fmt,
            self.softmax_scale * self.n_heads**-0.5,
            preshuffle=_use_aiter_preshuffle,
            is_neox=self.is_neox_style,
            # Padded graph rows still need Q/gate; only K write is skipped.
            compute_all_q_rope=True,
        )
        return q_fp8, weights.unsqueeze(-1)

    def _maybe_rotate(self, x: torch.Tensor) -> torch.Tensor:
        # CUDA and HIP fused writers omit Hadamard; skip it on fallbacks too so
        # the index-K cache matches the fused path that decode reads back.
        if (
            self.use_dsa_indexer_fusion
            or self.use_aiter_fused_fp8_writer
            or not self.apply_hadamard
        ):
            return x
        return rotate_activation(x)

    def _gfx950_fused_decode(
        self,
        x,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        metadata: Optional[BaseIndexerMetadata],
        in_graph: bool,
    ) -> Optional[torch.Tensor]:
        """Per-call half of the gate plus the four launches. Returns the (rows,
        index_topk) physical-slot tensor, or None to mean this call is not served
        here -- forward_cuda then continues into the standard path unchanged."""
        from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
            CACHE_TOK_STRIDE,
            MAX_ROWS,
            PAGE_SIZE,
        )
        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            LayerSplitDSATokenToKVPool,
        )

        if metadata is None or in_graph:
            return None
        # draft-extend-v2 rows are an extend chunk, not one query per row.
        if not (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ):
            return None
        # These kernels emit physical page_size=1 slots, which is what the caller
        # wants only while the fused top-k transform is in play. When the topk is
        # forced unfused -- SGLANG_DSA_FUSE_TOPK=0, hisparse on decode, or a PD
        # seed without local-slot remap -- the attention backend transforms the
        # indexer's output itself and therefore expects logical positions, so
        # handing it slots would index the page table with slot ids and corrupt
        # the gather with no error anywhere.
        if metadata.force_unfused_topk:
            _decline_fused("the top-k transform is forced unfused")
            return None
        # CP gathers K outside the kernel, which this path writes itself.
        if forward_batch.attn_cp_metadata is not None:
            _decline_fused("context parallelism gathers K outside the kernel")
            return None
        # bf16 hidden states, or the (fp8, scale, bf16) tuple of the gfx95 fused
        # RMSNorm + quant; run() hands each GEMM the form it takes.
        x_bf16 = x[2] if isinstance(x, tuple) and len(x) == 3 else x
        if not isinstance(x_bf16, torch.Tensor) or x_bf16.dtype != torch.bfloat16:
            _decline_fused("hidden states carry no bf16 copy")
            return None
        # LoRA owns base+delta; the weights this path consumes are base only --
        # wk/weights_proj pre-merged into one bf16 tensor and wq_b taken straight
        # from the module. All three are LoRA-targetable (lora/utils.py maps
        # indexer.wq_b alongside indexer.wk and indexer.weights_proj), so an
        # adapter on any of them has to fall through to the standard path.
        if any(
            getattr(getattr(self, name, None), "set_lora", False)
            for name in ("weights_proj", "wk", "wq_b")
        ):
            _decline_fused("a LoRA adapter owns wk / weights_proj / wq_b")
            return None

        pool = get_token_to_kv_pool()
        if pool.index_page_size != PAGE_SIZE:
            _decline_fused(f"pool page_size is {pool.index_page_size}, not {PAGE_SIZE}")
            return None
        # DSA cache layer split: the standard path stores index-K per layer, and the
        # fused path addresses the same buffer directly.
        if isinstance(pool, LayerSplitDSATokenToKVPool):
            # Ordering, not ownership, is what rules this out. The read buffer is
            # materialised before state.run() writes this step's K, and for a
            # split pool materialising it *is* the owner broadcast (invalidate()
            # clears remote_layer_id, so get_broadcastable_buffer copies straight
            # away). The current token would therefore be missing from the very
            # logits that rank it. The standard path stores first and reads
            # after; matching that here means splitting run() in two, so decline
            # instead -- this combination is untested for this path anyway.
            _decline_fused("the DSA cache layer-split pool needs store-then-read")
            return None

        rows = x_bf16.shape[0]
        if not (1 <= rows <= MAX_ROWS):
            _decline_fused(f"row count is outside [1, {MAX_ROWS}]")
            return None
        # Per-token lengths; decode aliases this to the per-request tensor.
        seqlens = metadata.get_seqlens_expanded()
        page_table_64 = metadata.get_page_table_64()
        if seqlens.shape[0] != rows:
            return None
        if page_table_64 is None or page_table_64.shape[0] == 0:
            return None
        if not page_table_64.is_contiguous() or page_table_64.dtype != torch.int32:
            return None
        out_cache_loc = forward_batch.out_cache_loc
        if (
            out_cache_loc.dtype != torch.int64
            or positions.dtype != torch.int64
            or out_cache_loc.shape[0] < rows
            or positions.shape[0] < rows
            or not out_cache_loc.is_contiguous()
            or not positions.is_contiguous()
        ):
            return None

        state = self._gfx950_fused
        if not state.ensure_workspace(
            device=x_bf16.device,
            max_cols=page_table_64.shape[1] * PAGE_SIZE,
            fp8_dtype=fp8_dtype,
        ):
            return None

        # Draft rows share their request's table; broadcast into the
        # preallocated buffer, since no allocation is legal under capture.
        n_pt, blocks = page_table_64.shape
        if n_pt < rows:
            if rows % n_pt or rows * blocks > state.workspace.page_table.numel():
                return None
            dst = state.workspace.page_table[: rows * blocks].view(rows, blocks)
            dst.view(n_pt, rows // n_pt, blocks).copy_(page_table_64.unsqueeze(1))
            page_table_64 = dst
        else:
            page_table_64 = page_table_64[:rows]

        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        # The owned/read buffer split the standard path uses.
        kv_write = pool.get_index_k_with_scale_buffer(layer_id=layer_id).view(fp8_dtype)
        kv_read = self._get_index_k_read_buffer(pool, layer_id).view(fp8_dtype)
        return state.run(
            x=x,
            q_lora=q_lora,
            positions=positions[:rows],
            out_cache_loc=out_cache_loc[:rows],
            kv_cache=kv_write.view(-1, PAGE_SIZE, CACHE_TOK_STRIDE),
            kv_cache_read=kv_read,
            seqlens_int32=seqlens,
            row_ends_int32=seqlens,
            page_table_64=page_table_64,
            rows=rows,
        )

    def _should_skip_logits_computation(self, forward_batch: ForwardBatch) -> bool:
        # topk_transform selects every valid page slot when kv_len <= index_topk;
        # logits are unnecessary in that case.
        fb = forward_batch

        # Prefill/extend.
        if fb.forward_mode.is_extend_without_speculative():
            if fb.seq_lens_cpu is None or fb.seq_lens_cpu.numel() == 0:
                return False
            return int(fb.seq_lens_cpu.max().item()) <= self.index_topk

        # Decode/idle.
        if fb.forward_mode.is_decode_or_idle():
            if get_is_capture_mode():
                # Graph replay freezes this branch; use the capture variant,
                # not capture-time sequence lengths.
                from sglang.srt.model_executor.runner_utils.capture_mode import (
                    get_capture_attention_variant,
                )

                # No variant means the full indexer path for any context length.
                return get_capture_attention_variant() == DSA_DENSE
            # Eager k-only decode skip is validated on ROCm only.
            if not _is_hip:
                return False
            if fb.seq_lens_cpu is not None and fb.seq_lens_cpu.numel() > 0:
                max_kv_len = int(fb.seq_lens_cpu.max().item())
            elif fb.seq_lens is not None and fb.seq_lens.numel() > 0:
                max_kv_len = int(fb.seq_lens.max().item())
            else:
                return False
            return max_kv_len <= self.index_topk

        return False

    def _get_q_k_bf16(
        self,
        q_lora: torch.Tensor,
        x: torch.Tensor,
        positions: torch.Tensor,
        enable_dual_stream: bool,
        forward_batch: ForwardBatch,
    ):
        # fused_rms_fp8_group_quant with output_unquantized_inp1=True produces a
        # (fp8, scale, bf16) 3-tuple; extract the bf16 for the unquantized wk layer.
        if isinstance(x, tuple):
            if len(x) >= 3:
                x = x[2]
            else:
                raise ValueError(
                    f"_get_q_k_bf16 received a {len(x)}-tuple; expected a plain tensor "
                    "or a 3-tuple (fp8, scale, bf16) from fused_rms_fp8_group_quant."
                )
        weights_raw = None
        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)

            with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                self.half_device_sm_count
            ):
                query, _ = self.wq_b(q_lora)
                query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
                q_rope, _ = torch.split(
                    query,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )
            with torch.cuda.stream(self.alt_stream):
                if self.use_dsa_indexer_fusion:
                    key, weights_raw = self._fused_k_weights(x)
                else:
                    key, _ = self.wk(x)
                key = self.k_norm(key)

                k_rope, _ = torch.split(
                    key,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )

            current_stream.wait_stream(self.alt_stream)
        else:
            query, _ = self.wq_b(q_lora)
            query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
            q_rope, _ = torch.split(
                query, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )
            if self.use_dsa_indexer_fusion:
                key, weights_raw = self._fused_k_weights(x)
            else:
                key, _ = self.wk(x)
            key = self.k_norm(key)
            k_rope, _ = torch.split(
                key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )

        if not self.skip_rope:
            q_rope, k_rope = self.rotary_emb(positions, q_rope, k_rope)

            self._update_rope_guarded(query[..., : self.rope_head_dim], q_rope)
            self._update_rope_guarded(key[..., : self.rope_head_dim], k_rope)

        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            query = self._maybe_rotate(query)

            with torch.cuda.stream(self.alt_stream):
                key = self._maybe_rotate(key)
            current_stream.wait_stream(self.alt_stream)
        elif self.alt_stream is not None and is_cp_active(forward_batch):
            key = self._maybe_rotate(key)
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            query = self._maybe_rotate(query)

            # Gather the full key on alt_stream so the CP all-gather overlaps
            # with the query rotate above on the current stream.
            with torch.cuda.stream(self.alt_stream):
                key = get_cp_strategy().materialize_full_indexer_k_cache(
                    key, forward_batch
                )
            current_stream.wait_stream(self.alt_stream)
            return query, key, weights_raw
        else:
            query = self._maybe_rotate(query)
            key = self._maybe_rotate(key)

        # allgather+rerrange
        if is_cp_active(forward_batch):
            key = get_cp_strategy().materialize_full_indexer_k_cache(key, forward_batch)
        return query, key, weights_raw

    def _get_k_bf16(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        *,
        apply_hadamard: bool = True,
    ):
        # fused_rms_fp8_group_quant with output_unquantized_inp1=True produces a
        # (fp8, scale, bf16) 3-tuple; extract the bf16 for the unquantized wk layer.
        if isinstance(x, tuple):
            if len(x) >= 3:
                x = x[2]
            else:
                raise ValueError(
                    f"_get_k_bf16 received a {len(x)}-tuple; expected a plain tensor "
                    "or a 3-tuple (fp8, scale, bf16) from fused_rms_fp8_group_quant."
                )
        # Non-fusion path only; self.wk does not exist when fusion is on.
        key, _ = self.wk(x)
        key = self.k_norm(key)
        if not self.skip_rope:
            k_rope, _ = torch.split(
                key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )

            # Rotary may update both inputs in place, so the K-only path must
            # not alias its dummy query with the key.
            if _is_cuda or _is_hip or _is_xpu:
                dummy_q_rope = torch.empty_like(k_rope)
            else:
                dummy_q_rope = k_rope
            _, k_rope = self.rotary_emb(positions, dummy_q_rope, k_rope)
            self._update_rope_guarded(key[..., : self.rope_head_dim], k_rope)
        if apply_hadamard and self.apply_hadamard:
            key = rotate_activation(key)

        return key

    def _fused_k_prepare_and_store(
        self,
        key_raw: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc
        if _k31ht_idxmx is not None and not self.skip_rope:  # K31_IDXK4
            _k31ht_idxmx.refuse("the RoPE index-K store")
        if self.skip_rope:
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=self.k_norm(key_raw),
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )
            return
        pool = get_token_to_kv_pool()
        page_size = pool.index_page_size
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
            return
        if (
            not _is_fp8_fnuz
            and out_cache_loc is not None
            # under DCP the store goes through _store_index_k_cache's owner rule
            and not dsa_shards_index_k()
            and can_use_dsa_fused_store(torch.bfloat16, out_cache_loc.dtype, page_size)
        ):
            for buf, loc, rows in _index_k_write_targets(pool, layer_id, out_cache_loc):
                fused_k_indexer_norm_rope_store(
                    key_raw if rows is None else key_raw.index_select(0, rows),
                    buf,
                    loc,
                    self.k_norm.weight,
                    self.k_norm.bias,
                    self.k_norm.variance_epsilon,
                    self._indexer_cos_sin_cache,
                    positions if rows is None else positions.index_select(0, rows),
                    page_size,
                )
            return

        # Fallback: separate K kernel + store kernel.
        key = fused_k_indexer_norm_rope(
            key_raw,
            self.k_norm.weight,
            self.k_norm.bias,
            self.k_norm.variance_epsilon,
            self._indexer_cos_sin_cache,
            positions,
        )
        self._store_index_k_cache(
            forward_batch=forward_batch,
            layer_id=layer_id,
            key=key,
            act_quant=act_quant,
            out_cache_loc=out_cache_loc,
        )

    def _fused_q_prepare_and_store(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        *,
        num_tokens: Optional[int] = None,
        enable_dual_stream: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # num_tokens (graph split-op contract) slices q/k/positions/out_cache_loc
        # to the unpadded count; the returned q_fp8/weights are sliced to match.
        out_cache_loc = forward_batch.out_cache_loc
        if num_tokens is not None:
            positions = positions[:num_tokens]
            out_cache_loc = out_cache_loc[:num_tokens]

        if self.alt_stream is None or not enable_dual_stream:
            key, weights_raw = self._fused_k_weights(x)
            if num_tokens is not None:
                key = key[:num_tokens]
                weights_raw = weights_raw[:num_tokens]
            self._fused_k_prepare_and_store(
                key,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
            )
            q = self.wq_b(q_lora)[0].view(-1, self.n_heads, self.head_dim)
            if num_tokens is not None:
                q = q[:num_tokens]
            return self._fused_q_quant(q, weights_raw, positions)

        # Two overlap stages: wq_b GEMM (alt) || wk_weights_proj GEMM (current),
        # then fused Q kernel (current) || fused K kernel + cache store (alt).
        # wait_stream calls are ordered by issue position so each side waits only
        # on the GEMMs it consumes, not on the other side's fused kernel.
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)

        key, weights_raw = self._fused_k_weights(x)
        if num_tokens is not None:
            key = key[:num_tokens]
            weights_raw = weights_raw[:num_tokens]

        # Issued after the main GEMM so the join stays on the main lane at graph replay.
        with torch.cuda.stream(self.alt_stream):
            q = self.wq_b(q_lora)[0].view(-1, self.n_heads, self.head_dim)
            if num_tokens is not None:
                q = q[:num_tokens]

        current_stream.wait_stream(self.alt_stream)
        self.alt_stream.wait_stream(current_stream)
        q_fp8, weights = self._fused_q_quant(q, weights_raw, positions)
        with torch.cuda.stream(self.alt_stream):
            self._fused_k_prepare_and_store(
                key,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
            )

        current_stream.wait_stream(self.alt_stream)
        return q_fp8, weights

    def _fused_q_quant(
        self, q: torch.Tensor, weights_raw: torch.Tensor, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if _k31ht_idxmx is not None:  # K31_IDXK4: MXFP4 index query, head gates without a q scale
            if not self.skip_rope:
                _k31ht_idxmx.refuse("the RoPE indexer query")
            return _k31ht_idxmx.quantize_query(q.contiguous(), weights_raw, self.softmax_scale, id(self))
        if self.skip_rope:
            return indexer_q_quant_head_gate(
                q.contiguous(), weights_raw, self.softmax_scale, self.scale_fmt
            )
        return fused_q_indexer_rope_first_quant(
            q.contiguous(),
            weights_raw,
            self.softmax_scale * self.n_heads**-0.5,
            self._indexer_cos_sin_cache,
            positions,
        )

    @staticmethod
    def _update_rope_guarded(dst: torch.Tensor, src: torch.Tensor) -> None:
        # On AMD with in-place RoPE kernels, self-aliasing can occur;
        # skip write-back when src/dst tensors point to a single memory.
        # data_ptr() is not comparable inside torch.compile, so skip the guard there.
        if not torch.compiler.is_compiling() and src.data_ptr() == dst.data_ptr():
            return
        dst.copy_(src)

    @staticmethod
    def _get_index_k_read_buffer(pool, layer_id: int) -> torch.Tensor:
        # Read path: prefer the owner-broadcast scratch buffer under DSA cache
        # layer split; fall back to the owned buffer for plain pools. Stores go
        # through get_index_k_with_scale_buffer() (owned buffer) instead.
        if hasattr(pool, "get_broadcastable_index_k_with_scale_buffer"):
            return pool.get_broadcastable_index_k_with_scale_buffer(layer_id)
        return pool.get_index_k_with_scale_buffer(layer_id=layer_id)

    @staticmethod
    def _pad_heads_for_deep_gemm(q_fp8, weights):
        """Pad q and weights to 32 heads when num_heads < 32,
        so that block_q = 128/num_heads doesn't exceed seq_len_alignment(4)."""
        num_heads = q_fp8.shape[1]
        if num_heads >= 32:
            return q_fp8, weights, num_heads
        target_heads = 32
        q_fp8 = torch.nn.functional.pad(q_fp8, (0, 0, 0, target_heads - num_heads))
        weights = torch.nn.functional.pad(weights, (0, target_heads - num_heads))
        return q_fp8, weights, num_heads

    def _mask_init_and_local_tokens(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        row_starts: Optional[torch.Tensor] = None,
    ):
        if self.num_init_tokens == 0 and self.num_local_tokens == 0:
            return logits
        if row_starts is None:
            row_starts = lengths.new_zeros(lengths.shape[0])
        num_init_tokens = self.num_init_tokens
        num_local_tokens = self.num_local_tokens
        if num_init_tokens > 0:
            init_idxs = (
                torch.arange(
                    num_init_tokens, dtype=lengths.dtype, device=lengths.device
                )[None, :]
                + row_starts[:, None]
            )
            init_idxs.clamp_max_(logits.shape[-1] - 1)
            logits.scatter_(dim=1, index=init_idxs, value=float("inf"))
        if num_local_tokens > 0:
            local_idxs = (
                lengths[:, None]
                - 1
                + row_starts[:, None]
                - torch.arange(
                    num_local_tokens, dtype=lengths.dtype, device=lengths.device
                )[None, :]
            )
            local_idxs.clamp_min_(0)
            logits.scatter_(dim=1, index=local_idxs, value=float("inf"))
        return logits

    def _get_topk_paged(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        page_size = get_token_to_kv_pool().index_page_size
        # NOTE(dark): blocksize = 64 is hardcoded in deep_gemm
        if _is_hip:
            if _use_aiter_preshuffle:
                assert page_size % 16 == 0, (
                    f"HIP preshuffle requires page_size to be a multiple of 16, got {page_size}"
                )
            else:
                assert page_size == 1, (
                    f"HIP legacy DSA path requires page_size == 1, got {page_size}"
                )
        elif _is_xpu:
            assert page_size in (
                64,
                128,
            ), f"XPU DSA only supports page_size 64 or 128, got {page_size}"
        else:
            assert page_size == 64, "only support page size 64"
        # NOTE(dark): this support extend/decode/decode+graph
        if _is_hip and not _use_aiter_preshuffle:
            block_tables = metadata.get_page_table_1()
        else:
            block_tables = metadata.get_page_table_64()

        max_seq_len = block_tables.shape[1] * page_size
        kv_cache_fp8 = self._get_index_k_read_buffer(get_token_to_kv_pool(), layer_id)

        blocksize = page_size
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            seqlens_32 = metadata.get_seqlens_expanded()
        else:
            seqlens_32 = metadata.get_seqlens_int32()
        # Reuse pre-computed schedule metadata if available (from init_forward_metadata),
        # otherwise fall back to computing it here.
        schedule_metadata = getattr(metadata, "paged_mqa_schedule_metadata", None)
        assert len(q_fp8.shape) == 3
        # attn_tp_size > 1 or MAX_LEN padding mode can leave padding in the
        # hidden states; q_offset is the real (unpadded) q length.
        q_offset = sum(metadata.get_dsa_extend_len_cpu())

        B = metadata.get_seqlens_int32().shape[0]
        next_n = q_offset // B if B > 0 else 0
        dcp_size, _ = _index_k_dcp()
        assert (
            dcp_size == 1
            or forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ), "DSA DCP runs the paged top-k in decode and target verify only"
        use_cute_dsl = (
            self.paged_mqa_logits_backend.is_cutedsl()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and dcp_size == 1
        )
        dsl_expand_factor, dsl_atom = 1, 1
        if (
            use_cute_dsl
            and forward_batch.forward_mode.is_target_verify()
            and next_n >= 2
        ):
            assert pick_dsl_expand is not None, "CuTe DSL paged MQA is CUDA-only."
            dsl_expand_factor, dsl_atom = pick_dsl_expand(
                next_n,
                batch_size=B,
                max_ctx=max_seq_len,
                num_sms=self.sm_count,
                kernel_atoms=(1, 2, 3, 4),
                num_heads=self.n_heads,
            )
        ctx_2d = getattr(metadata, "paged_mqa_ctx_lens_2d", None)
        # DCP verify rows carry their own local lengths ([B, next_n]). DG-native
        # bounds a request's keys by its last row's length and masks no row, and
        # the DCP top-k bounds each row by its own length, so the request's
        # draft rows share one index-K read (SM100 only: SM90 caps next_n at 2).
        use_dg_native = (
            not use_cute_dsl
            and _is_cuda
            and (dcp_size == 1 or get_platform().is_sm100)
            and forward_batch.forward_mode.is_target_verify()
            and next_n >= 2
            and ctx_2d is not None
            and ctx_2d.shape == (B, next_n)
        )

        if use_dg_native:
            seqlens_32_2d = ctx_2d
        elif ctx_2d is not None:
            if ctx_2d.size(1) == 1:
                seqlens_32_2d = ctx_2d
            else:
                seqlens_32_2d = ctx_2d.reshape(-1).contiguous().view(-1, 1)
        elif seqlens_32.dim() == 2:
            if seqlens_32.size(1) == 1:
                seqlens_32_2d = seqlens_32.contiguous()
            else:
                seqlens_32_2d = seqlens_32.reshape(-1).contiguous().view(-1, 1)
        else:
            seqlens_32_2d = seqlens_32.contiguous().view(-1, 1)
        if dcp_size > 1:  # the step's setup of the pushed top-k merge (LPT row map), before the logits
            dcp_topk_prepare_step(seqlens_32_2d.view(-1)[:q_offset], self.layer_id)
        if _is_cuda:
            if schedule_metadata is None:
                schedule_metadata = resolve_paged_mqa_logits_metadata_fn()(
                    seqlens_32_2d, blocksize, self.sm_count
                )

        assert len(kv_cache_fp8.shape) == 2
        block_kv = page_size
        num_heads_kv = 1
        head_dim_with_sf = 132 if _k31ht_idxmx is None else 68  # K31_IDXK4: MXFP4 rows (64 B e2m1 + 4 B ue8m0)
        kv_cache_fp8 = kv_cache_fp8.view(
            kv_cache_fp8.shape[0], block_kv, num_heads_kv, head_dim_with_sf
        )
        assert len(weights.shape) == 3
        weights = weights.squeeze(2)
        _k31_pmf = None  # K31_IDXK4: MXFP4 operands (WQ-MX when eligible, else stock DeepGEMM FP4); None = the served resolver
        if _k31ht_idxmx is not None:
            if self.paged_mqa_logits_backend.is_aiter() or _is_xpu:
                _k31ht_idxmx.refuse("the aiter / XPU paged logits")
            _k31_pmf = _k31ht_idxmx.paged_fn(dcp_size, use_cute_dsl, layer_id)

        # Full batches need the newer DeepGEMM scheduler. Keep chunking as the
        # default for older libraries and for layouts outside the tested bound
        # (DeepGEMM 0.2.3 on GB300: up to 1024 requests x 8 query rows, logits
        # bitwise equal to the chunked path).
        def _chunked_fp8_paged_mqa_logits(
            q: torch.Tensor,
            kv_cache: torch.Tensor,
            w: torch.Tensor,
            context_lens: torch.Tensor,
            block_table: torch.Tensor,
            mqa_schedule_metadata: torch.Tensor,
            max_len: int,
            clean_logits: bool = False,
        ) -> torch.Tensor:
            batch_size, chunk_next_n = q.shape[:2]
            if batch_size == 0:
                return torch.empty((0, max_len), dtype=torch.float32, device=q.device)
            if batch_size <= self.sm_count or (
                envs.SGLANG_DSA_FULL_BATCH_MQA.get()
                and dcp_size > 1
                and chunk_next_n <= 8
                and batch_size <= 1024
                and torch.cuda.get_device_capability(q.device)[0] == 10
            ):
                return (_k31_pmf or resolve_fp8_paged_mqa_logits_fn())(
                    q,
                    kv_cache,
                    w,
                    context_lens,
                    block_table,
                    mqa_schedule_metadata,
                    max_len,
                    clean_logits=clean_logits,
                )
            logits_chunks = []
            for start in range(0, batch_size, self.sm_count):
                end = min(start + self.sm_count, batch_size)
                chunk_context_lens = context_lens[start:end]
                chunk_schedule_metadata = resolve_paged_mqa_logits_metadata_fn()(
                    chunk_context_lens, blocksize, self.sm_count
                )
                logits_chunks.append(
                    (_k31_pmf or resolve_fp8_paged_mqa_logits_fn())(
                        q[start:end],
                        kv_cache,
                        w[start * chunk_next_n : end * chunk_next_n],
                        chunk_context_lens,
                        block_table[start:end],
                        chunk_schedule_metadata,
                        max_len,
                        clean_logits=clean_logits,
                    )
                )
            return torch.cat(logits_chunks, dim=0)

        if self.paged_mqa_logits_backend.is_aiter():
            logits = aiter_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                seqlens_32,
                block_tables,
                max_seq_len,
                preshuffle=_use_aiter_preshuffle,
                kv_block_size=block_kv,
            )
        elif _is_xpu:
            logits = sgl_fp8_paged_mqa_logits(
                q_fp8[:q_offset],
                kv_cache_fp8,
                weights[:q_offset],
                seqlens_32_2d,
                block_tables,
                None,
                max_seq_len,
                clean_logits=False,
            )
        elif use_cute_dsl:
            logits = cutedsl_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                metadata.get_seqlens_int32(),
                block_tables,
                schedule_metadata,
                max_seq_len,
                q_offset=q_offset,
                B=B,
                next_n=next_n,
                is_target_verify=forward_batch.forward_mode.is_target_verify(),
                dsl_expand_factor=dsl_expand_factor,
                dsl_atom=dsl_atom,
                blocksize=blocksize,
                sm_count=self.sm_count,
                get_paged_mqa_logits_metadata_fn=resolve_paged_mqa_logits_metadata_fn(),
            )
        elif use_dg_native:
            mqa_fn = _chunked_fp8_paged_mqa_logits
            if (
                _k31ht_idxmx is None  # K31_IDXK4: the 1blk kernel is FP8-only
                and envs.SGLANG_K31_DSA_PAGED_MQA_ONEBLOCK.get()
                and paged_mqa_logits_1blk.supports(next_n, *q_fp8.shape[1:])
            ):
                mqa_fn = paged_mqa_logits_1blk.fp8_paged_mqa_logits_1blk
            logits = deepgemm_paged_mqa_logits_native(
                mqa_fn,
                q_fp8,
                kv_cache_fp8,
                weights,
                seqlens_32_2d,
                block_tables,
                schedule_metadata,
                max_seq_len,
                q_offset=q_offset,
                B=B,
                next_n=next_n,
            )
        else:
            logits = deepgemm_paged_mqa_logits_split(
                _chunked_fp8_paged_mqa_logits,
                q_fp8,
                kv_cache_fp8,
                weights,
                seqlens_32_2d,
                block_tables,
                schedule_metadata,
                max_seq_len,
                q_offset=q_offset,
            )

        if dcp_size > 1:
            # block_tables and seqlens_32_2d are this rank's: the page ids of
            # its index-K shard and its share of each sequence.
            topk_result = dcp_global_topk(
                logits[:q_offset],
                seqlens_32_2d.view(-1)[:q_offset],
                seqlens_32.view(-1)[:q_offset],
                block_tables,
                self.index_topk,
                page_size,
                metadata.attn_metadata.topk_v2_plan,
            )
        else:
            # NOTE(dark): logits should be cleaned in topk_transform
            self._mask_init_and_local_tokens(logits, seqlens_32)
            topk_result = metadata.topk_transform(logits, self.index_topk)
        # Restore possible padding exist in the hidden states.
        if not _is_hip and q_offset < q_fp8.shape[0]:
            pad_len = q_fp8.shape[0] - q_offset
            padding = torch.full(
                (pad_len, topk_result.shape[1]),
                -1,
                dtype=topk_result.dtype,
                device=topk_result.device,
            )
            topk_result = torch.cat([topk_result, padding], dim=0)
        return topk_result

    def _get_mqa_logits_budget_bytes(self, device_index: int) -> int:
        cached_budget = self._mqa_logits_budget_bytes.get(device_index)
        if cached_budget is not None:
            return cached_budget

        # Graph capture cannot sync the host; use the static guard and do not
        # cache it, so the first eager prefill still measures the real budget.
        if get_is_capture_mode():
            return mqa_logits_static_budget_bytes(device_index=device_index)

        budget_bytes = mqa_logits_budget_bytes(
            device_index=device_index, allow_sync=True
        )
        self._mqa_logits_budget_bytes[device_index] = budget_bytes
        return budget_bytes

    def _get_topk_ragged(
        self,
        enable_dual_stream: bool,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        topk_result: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        args = (enable_dual_stream, forward_batch, layer_id, q_fp8, weights, metadata)
        timer = _indexer_topk_timer()
        if (
            timer is None
            or get_is_capture_mode()
            or torch.cuda.is_current_stream_capturing()
        ):
            return self._get_topk_ragged_impl(*args, topk_result)
        start = timer.start()
        self._topk_last_fused = False
        topk_result = self._get_topk_ragged_impl(*args, topk_result)
        # Row p of a request with prefix L = s - e scores L + p + 1 keys (the fused gate's count).
        seq = metadata.get_indexer_seq_len_cpu().tolist()
        ext = forward_batch.extend_seq_lens_cpu
        keys = (
            sum(e * (s - e) + e * (e + 1) // 2 for s, e in zip(seq, ext))
            if len(seq) == len(ext)
            else 0
        )
        timer.stop(
            start, rows=q_fp8.shape[0], keys=keys, fused=self._topk_last_fused
        )
        return topk_result

    def _get_topk_ragged_impl(
        self,
        enable_dual_stream: bool,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        topk_result: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        assert forward_batch.forward_mode.is_extend_without_speculative()

        page_size = get_token_to_kv_pool().index_page_size
        if _is_hip:
            if _use_aiter_preshuffle:
                assert page_size % 16 == 0, (
                    f"HIP preshuffle requires page_size to be a multiple of 16, got {page_size}"
                )
            else:
                assert page_size == 1, (
                    f"HIP legacy DSA path requires page_size == 1, got {page_size}"
                )
        else:
            if _is_xpu:
                assert page_size in (
                    64,
                    128,
                ), f"XPU DSA requires page_size 64 or 128, got {page_size}"
            else:
                assert page_size == 64, "only support page size 64"

        assert len(weights.shape) == 3
        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )
        weights = weights.squeeze(-1)

        if _is_hip and not _use_aiter_preshuffle:
            block_tables = metadata.get_page_table_1()
        else:
            block_tables = metadata.get_logical_page_table()

        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )

        batch_size = len(block_tables)
        token_nums, _, _ = q_fp8.shape
        device = q_fp8.device
        device_index = device.index
        assert device_index is not None, "q_fp8 must be on an indexed CUDA device"

        if topk_result is None:
            topk_result = torch.full(
                (token_nums, self.index_topk), -1, device=device, dtype=torch.int32
            )
        if batch_size == 0:
            return topk_result

        ks, ke = metadata.get_indexer_kvcache_range()

        indexer_seq_lens_cpu = metadata.get_indexer_seq_len_cpu()
        seq_len_sum = torch.sum(indexer_seq_lens_cpu).item()
        max_seq_len = torch.max(indexer_seq_lens_cpu).item()
        if dsa_shards_index_k():
            k_fp8, k_scale = self._dcp_gather_index_k(
                layer_id, metadata, block_tables, indexer_seq_lens_cpu
            )
        else:
            k_fp8, k_scale = get_token_to_kv_pool().get_index_k_scale_buffer(
                layer_id,
                metadata.get_indexer_seq_len(),
                block_tables,
                seq_len_sum,
                max_seq_len,
            )
        if _k31ht_idxmx is not None:  # K31_IDXK4: packed E2M1 rows; the 4 scale bytes stay one 32-bit word a token
            if not _is_cuda or _is_hip or _is_xpu:
                _k31ht_idxmx.refuse("non-CUDA ragged index logits")
            k_fp8 = k_fp8.view(torch.int8)
        elif _is_fp8_fnuz:
            k_fp8 = k_fp8.view(torch.float8_e4m3fnuz)
        else:
            k_fp8 = k_fp8.view(torch.float8_e4m3fn)

        k_scale = k_scale.view(torch.float32).squeeze(-1)
        kv_fp8 = (k_fp8, k_scale)
        _k31_rmf = None  # K31_IDXK4: MXFP4 ragged logits; None = the served resolver
        if _k31ht_idxmx is not None:
            _k31_rmf = _k31pf_ragged_logits_fn(layer_id)  # BF16R-U

        # Check if we need to chunk to avoid OOM
        seq_lens_expanded = metadata.get_seqlens_expanded()
        token_to_batch_idx = metadata.get_token_to_batch_idx()
        q_offset = ks.shape[0]
        k_offset = k_fp8.shape[0]
        # TP row split: this rank computes rows [row_lo, row_hi) only.
        tp_split = self._indexer_tp_split(
            forward_batch=forward_batch, q_offset=q_offset
        )
        row_lo, row_hi = (0, q_offset) if tp_split is None else tp_split[1:3]
        long_rows = (
            self._fused_topk_long_rows(
                indexer_seq_lens_cpu, forward_batch.extend_seq_lens_cpu, q_offset
            )
            if tp_split is None
            and (_k31ht_idxmx is None or _K31PF_FSTK_MX)  # K31_IDXK4: the fused scorer takes MXFP4 only under K31PF_FSTK_MX
            and self._fused_topk_applies(metadata, q_fp8, k_fp8)
            else None
        )
        if long_rows is not None:
            fused = self._get_topk_fused(
                device_index=device_index,
                metadata=metadata,
                q_fp8=q_fp8[:q_offset],
                weights=weights[:q_offset],
                k_fp8=k_fp8,
                k_scale=k_scale,
                ks=ks,
                ke=ke,
                lengths=seq_lens_expanded,
                row_to_batch=token_to_batch_idx,
                topk_result=topk_result,
                long_rows=long_rows,
            )
            if fused is not None:
                self._topk_last_fused = True
                return fused
        need_chunk, logits_budget_bytes = mqa_logits_should_chunk(
            num_rows=row_hi - row_lo,
            num_cols=_k31pf_logits_cols(k_offset),  # BF16R-U: BF16 + FP32 copies under K31PF_FSTK_BF16R
            get_budget_bytes=lambda: self._get_mqa_logits_budget_bytes(device_index),
            rocm=_is_hip,
        )

        if not need_chunk and tp_split is None:
            assert q_fp8[:q_offset].shape[0] != 0
            with self._with_real_sm_count():
                if _is_hip:
                    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

                    kv, scale = kv_fp8
                    # Match the CUDA deep_gemm path (clean_logits=False): the topk
                    # transform masks invalid positions via ks/ke/lengths, so the
                    # -inf pre-fill of the [tokens x seq_len_kv] logits buffer is
                    # redundant and grows quadratically with context length.
                    logits = fp8_mqa_logits(
                        q_fp8[:q_offset],
                        kv,
                        scale,
                        weights[:q_offset],
                        ks,
                        ke,
                        clean_logits=False,
                    )
                elif _is_xpu:
                    logits = sgl_fp8_mqa_logits(
                        q_fp8[:q_offset],
                        kv_fp8,
                        weights[:q_offset],
                        ks,
                        ke,
                        clean_logits=False,
                    )
                else:
                    q_padded, w_padded, _ = self._pad_heads_for_deep_gemm(
                        q_fp8[:q_offset], weights[:q_offset]
                    )
                    logits = (_k31_rmf or resolve_fp8_mqa_logits_fn())(
                        q_padded,
                        kv_fp8,
                        w_padded,
                        ks,
                        ke,
                        clean_logits=False,
                    )
            assert logits.shape[0] == len(seq_lens_expanded)
            assert logits.shape[1] == k_offset

            self._mask_init_and_local_tokens(logits, seq_lens_expanded, ks)
            raw_topk_result = metadata.topk_transform(logits, self.index_topk, ks=ks)
            topk_result[:q_offset] = raw_topk_result
            return topk_result

        bytes_per_row = _k31pf_logits_cols(k_offset) * self._MQA_LOGITS_BYTES_PER_ELEM  # BF16R-U
        max_rows = max(1, int(logits_budget_bytes // max(bytes_per_row, 1)))
        max_rows = min(max_rows, q_offset)

        global_topk_offset = metadata.attn_metadata.topk_indices_offset
        cu_seqlens_q_full = None
        if global_topk_offset is None:
            cu_seqlens_q_full = torch.ones(q_offset, dtype=torch.int32, device=device)

        assert seq_lens_expanded.shape[0] == q_offset, (
            f"seq_lens_expanded length mismatch: {seq_lens_expanded.shape[0]} != {q_offset}"
        )
        if global_topk_offset is not None:
            assert global_topk_offset.shape[0] >= q_offset, (
                f"topk_indices_offset too short: {global_topk_offset.shape[0]} < {q_offset}"
            )

        dst, dst_base = topk_result, 0
        if tp_split is not None:
            if not need_chunk:
                max_rows = row_hi - row_lo
            # Per-row outputs, so the local rows go to a buffer gathered below.
            dst = torch.empty(
                (row_hi - row_lo, self.index_topk), device=device, dtype=torch.int32
            )
            dst_base = row_lo

        start = row_lo
        per_window = (
            self._per_window_plan(
                forward_batch=forward_batch,
                metadata=metadata,
                ks=ks,
                ke=ke,
                q_offset=q_offset,
                k_offset=k_offset,
                row_lo=row_lo,
                row_hi=row_hi,
                budget_bytes=logits_budget_bytes,
                old_rows_per_chunk=max_rows,
            )
            if _k31ht_idxmx is None  # K31_IDXK4: the compressed per-window logits are FP8-only
            and need_chunk
            and global_topk_offset is not None
            and _per_window_logits_requested()
            else None
        )
        if per_window is not None:
            self._topk_ragged_per_window(
                per_window,
                q_fp8=q_fp8,
                weights=weights,
                kv_fp8=kv_fp8,
                ke=ke,
                seq_lens_expanded=seq_lens_expanded,
                global_topk_offset=global_topk_offset,
                metadata=metadata,
                row_lo=row_lo,
                dst=dst,
                dst_base=dst_base,
            )
            start = row_hi  # every row is done; skip the full-width loop
        while start < row_hi:
            end = min(start + max_rows, row_hi)

            with self._with_real_sm_count():
                if _is_hip:
                    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

                    kv, scale = kv_fp8
                    # clean_logits=False: topk transform handles masking (see above)
                    logits_chunk = fp8_mqa_logits(
                        q_fp8[start:end],
                        kv,
                        scale,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                        clean_logits=False,
                    )
                elif _is_xpu:
                    logits_chunk = sgl_fp8_mqa_logits(
                        q_fp8[start:end],
                        kv_fp8,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                        clean_logits=False,
                    )
                else:
                    q_padded, w_padded, _ = self._pad_heads_for_deep_gemm(
                        q_fp8[start:end], weights[start:end]
                    )
                    logits_chunk = (_k31_rmf or resolve_fp8_mqa_logits_fn())(
                        q_padded,
                        kv_fp8,
                        w_padded,
                        ks[start:end],
                        ke[start:end],
                        clean_logits=False,
                    )

            lengths_chunk = seq_lens_expanded[start:end]
            self._mask_init_and_local_tokens(logits_chunk, lengths_chunk, ks[start:end])

            # RAGGED: use global offset; PAGED: construct local cu_seqlens_q per chunk
            if global_topk_offset is not None:
                # RAGGED path
                topk_offset_chunk = global_topk_offset[start:end]
                cu_seqlens_q_chunk = None
                batch_idx_chunk = None
            else:
                # PAGED path: treat each token as a length-1 sequence
                topk_offset_chunk = None
                cu_seqlens_q_chunk = cu_seqlens_q_full[start:end]
                batch_idx_chunk = token_to_batch_idx[start:end]

            raw_topk_chunk = metadata.topk_transform(
                logits_chunk,
                self.index_topk,
                ks=ks[start:end],
                cu_seqlens_q=cu_seqlens_q_chunk,
                ke_offset=lengths_chunk,
                batch_idx_list=batch_idx_chunk,
                topk_indices_offset_override=topk_offset_chunk,
            )
            dst[start - dst_base : end - dst_base] = raw_topk_chunk
            # Release scratch before allocating the next chunk or gathering top-k.
            del logits_chunk
            start = end

        if tp_split is not None:
            # Rank order == row order, so the gather rebuilds rows [0, q_offset).
            group, _, _, sizes = tp_split
            group.all_gatherv(dst, sizes=sizes, output=topk_result[:q_offset])
        return topk_result

    def _fused_topk_applies(
        self, metadata: BaseIndexerMetadata, q_fp8: torch.Tensor, k_fp8: torch.Tensor
    ) -> bool:
        if not self._fused_topk_ready:
            return False
        from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
            DSAIndexerMetadata,
        )
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            TopkTransformMethod,
        )

        # The fused kernel is DeepGEMM's 32-head FP8 scorer; its output contract is
        # the v2 packed PAGED top-k's (an exact set, physical slots).
        return (
            isinstance(metadata, DSAIndexerMetadata)
            and metadata.packed_extend_topk
            and not metadata.force_unfused_topk
            and metadata.topk_transform_method == TopkTransformMethod.PAGED
            and metadata.topk_backend.should_use_topk_v2()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and 0 < self.index_topk <= 2048
            and self.num_init_tokens == 0
            and self.num_local_tokens == 0
            and q_fp8.shape[1:] == (32, 128)
            and (
                k_fp8.dtype == torch.int8 and k_fp8.shape[1] == 64
                if _K31PF_FSTK_MX
                else k_fp8.dtype == torch.float8_e4m3fn
            )
            and not get_is_capture_mode()
            and not torch.cuda.is_current_stream_capturing()
        )

    def _fused_topk_long_rows(
        self, seq_lens_cpu: torch.Tensor, extend_lens: List[int], rows: int
    ) -> Optional[int]:
        """Host-only gate: the fused path's fixed costs (threshold, select, repair launches)
        pay off once the mean row window reaches SGLANG_DSA_FUSED_INDEXER_TOPK_MIN_MEAN_KEYS.
        Returns the rows whose window exceeds the top-k (None: take the unfused path)."""
        seq = seq_lens_cpu.tolist()
        if len(seq) != len(extend_lens) or rows <= 0:
            return None
        # Row p of a request with prefix L = s - e sees L + p + 1 keys.
        min_keys = envs.SGLANG_DSA_FUSED_INDEXER_TOPK_MIN_MEAN_KEYS.get()
        keys = sum(e * (s - e) + e * (e + 1) // 2 for s, e in zip(seq, extend_lens))
        if min_keys > 0 and keys < min_keys * rows:
            _fused_topk_stats().record_gated(rows)
            return None
        k = self.index_topk
        return sum(max(0, e - max(0, k - (s - e))) for s, e in zip(seq, extend_lens))

    def _get_topk_fused(
        self,
        *,
        device_index: int,
        metadata: BaseIndexerMetadata,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        k_fp8: torch.Tensor,
        k_scale: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
        lengths: torch.Tensor,
        row_to_batch: torch.Tensor,
        topk_result: torch.Tensor,
        long_rows: int,
    ) -> Optional[torch.Tensor]:
        """No host sync. None when the call does not fit the workspace (the caller takes the
        unfused path)."""
        from sglang.kernels.ops.attention.dsa.fused_indexer_topk import (
            fused_indexer_topk,
            scratch_bytes_per_row,
            workspace_fixed_bytes,
        )

        attn_metadata = metadata.attn_metadata
        rows, num_kv = q_fp8.shape[0], k_fp8.shape[0]
        lengths = lengths.to(torch.int32)
        row_to_batch = row_to_batch.to(torch.int32)
        weights = weights.float()
        # Row chunks fit the persistent workspace (sized at the unfused path's logits budget).
        budget = self._get_mqa_logits_budget_bytes(device_index)
        scratch = _FusedTopkScratch.get(q_fp8.device, budget)
        room = scratch.workspace.numel() - workspace_fixed_bytes(num_kv)
        chunk = room // scratch_bytes_per_row(num_kv)
        if chunk < 64:
            return None
        stats = _fused_topk_stats()
        dev_stats = stats.device_stats(q_fp8.device)
        chunks = 0
        for r0 in range(0, rows, chunk):
            r1 = min(rows, r0 + chunk)
            q_r = q_fp8[r0:r1]
            fused_indexer_topk(
                q_r.q4 if _K31PF_FSTK_MX else q_r,
                k_fp8,
                k_scale,
                weights[r0:r1],
                ks[r0:r1],
                ke[r0:r1],
                lengths[r0:r1],
                row_to_batch[r0:r1],
                attn_metadata.real_page_table,
                attn_metadata.page_size,
                self.index_topk,
                out=topk_result[r0:r1],
                workspace=scratch.workspace,
                stats=dev_stats,
                serving=True,
                q_sf=q_r.sf if _K31PF_FSTK_MX else None,
            )
            chunks += 1
        if stats.record(rows=rows, long_rows=long_rows, chunks=chunks, budget=budget):
            self._fused_topk_check(
                budget=budget,
                q_fp8=q_fp8,
                weights=weights,
                k_fp8=k_fp8,
                k_scale=k_scale,
                ks=ks,
                ke=ke,
                lengths=lengths,
                row_to_batch=row_to_batch,
                attn_metadata=attn_metadata,
                fused=topk_result[:rows],
                stats=stats,
            )
        return topk_result

    def _fused_topk_check(
        self,
        *,
        budget: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        k_fp8: torch.Tensor,
        k_scale: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
        lengths: torch.Tensor,
        row_to_batch: torch.Tensor,
        attn_metadata,
        fused: torch.Tensor,
        stats,
    ) -> None:
        """Debug (SGLANG_DSA_FUSED_INDEXER_TOPK_CHECK_INTERVAL): compares up to 256
        evenly spaced rows with the stock path; a differing row counts as a tie when
        every index outside the common set scores exactly the k-th score."""
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            _topk_transform_v2_packed,
        )

        rows, num_kv, topk = fused.shape[0], k_fp8.shape[0], self.index_topk
        n = max(1, min(256, rows, budget // (num_kv * MQA_LOGITS_BYTES_PER_ELEM)))
        idx = torch.arange(n, device=fused.device) * rows // n
        # The MXFP4 query object takes slices only: index its two tensors.
        q_idx = type(q_fp8)(q_fp8.q4[idx], q_fp8.sf[idx]) if _K31PF_FSTK_MX else q_fp8[idx]
        q_pad, w_pad, _ = self._pad_heads_for_deep_gemm(q_idx, weights[idx])
        with self._with_real_sm_count():
            logits = (
                _k31pf_bf16r_check_logits
                if _K31PF_FSTK_BF16R
                else (_k31ht_idxmx.ragged_fn() if _K31PF_FSTK_MX else resolve_fp8_mqa_logits_fn())
            )(
                q_pad, (k_fp8, k_scale), w_pad, ks[idx], ke[idx], clean_logits=False
            )
        # The transform masks only columns ahead of each window; window scores stay.
        ref = _topk_transform_v2_packed(
            logits,
            lengths[idx],
            topk,
            attn_metadata,
            row_starts=ks[idx],
            row_to_batch=row_to_batch[idx],
        )
        got = fused[idx]
        differ = (got.sort(1).values != ref.sort(1).values).any(1)
        differ_rows = differ.nonzero().flatten().tolist()
        page_table, page_size = attn_metadata.real_page_table, attn_metadata.page_size
        tie = 0
        for i in differ_rows[:8]:
            r = int(idx[i])
            start, length = int(ks[r]), int(lengths[r])
            scores = logits[i, start : start + length]
            pos = torch.arange(length, device=fused.device)
            slots = (
                page_table[int(row_to_batch[r])][pos // page_size].long() * page_size
                + pos % page_size
            )
            a, b = got[i][got[i] >= 0].long(), ref[i][ref[i] >= 0].long()
            extra = torch.cat([a[~torch.isin(a, b)], b[~torch.isin(b, a)]])
            kth = scores.topk(min(topk, length)).values[-1]
            hit = scores[torch.isin(slots, extra)]
            tie += int(hit.numel() == extra.numel() and bool((hit == kth).all()))
        stats.record_check(
            rows=n,
            differ=len(differ_rows),
            tie_explained=tie,
            tie_checked=min(8, len(differ_rows)),
        )

    @staticmethod
    def _per_window_widths(
        seq_lens_cpu: torch.Tensor, extend_lens: List[int], row_lo: int, row_hi: int
    ) -> np.ndarray:
        """Host-only compressed-logits width of rows [row_lo, row_hi).

        Row r of request b scores kv[ks_b & ~3, ke_r), so its width is
        (ks_b & 3) + prefix_b + pos_r + 1, where ks_b is the request's offset in
        the flattened KV (the exclusive cumsum of seq_lens) and ke_r - ks_b =
        prefix_b + pos_r + 1, as _cal_indexer_k_start_end builds them.
        """
        seq = seq_lens_cpu.to(torch.int64).numpy()
        ext = np.asarray(extend_lens, dtype=np.int64)
        k_start = np.cumsum(seq) - seq
        q_start = np.cumsum(ext) - ext
        row_base = np.repeat(seq - ext + (k_start & 3), ext)
        row_pos = np.arange(int(ext.sum()), dtype=np.int64) - np.repeat(q_start, ext)
        return (row_base + row_pos + 1)[row_lo:row_hi]

    @staticmethod
    def _per_window_chunks(
        width: np.ndarray, row_lo: int, budget_bytes: int
    ) -> List[Tuple[int, int, int]]:
        """(start, end, max width) row chunks for compressed logits: a chunk of n
        rows allocates ceil4(n) x align256(max width) fp32 (DeepGEMM's compressed
        layout) and takes as many rows as fit the budget, at least one."""
        align = MQA_LOGITS_ROW_ALIGN_ELEMS
        elem = MQA_LOGITS_BYTES_PER_ELEM
        chunks = []
        n, s = int(width.shape[0]), 0
        while s < n:
            # n rows cost at least n * row_bytes(width[s]): bounds the scan
            first = -(-int(width[s]) // align) * align * elem
            cap = min(n - s, budget_bytes // max(first, 1) + 1)
            cm = np.maximum.accumulate(width[s : s + cap])
            rows = np.arange(1, cap + 1, dtype=np.int64)
            need = ((rows + 3) // 4 * 4) * ((cm + align - 1) // align * align) * elem
            # need is nondecreasing in rows, so the fitting rows are a prefix
            fit = max(int(np.count_nonzero(need <= budget_bytes)), 1)
            chunks.append((row_lo + s, row_lo + s + fit, int(cm[fit - 1])))
            s += fit
        return chunks

    def _per_window_plan(
        self,
        *,
        forward_batch: ForwardBatch,
        metadata: BaseIndexerMetadata,
        ks: torch.Tensor,
        ke: torch.Tensor,
        q_offset: int,
        k_offset: int,
        row_lo: int,
        row_hi: int,
        budget_bytes: int,
        old_rows_per_chunk: int,
    ) -> Optional[_PerWindowPlan]:
        """The per-window chunk plan, or None to keep the full-width path."""
        if not _is_cuda or self._per_window_stats.get("disabled"):
            return None
        if _compressed_mqa_logits_fn() is None:
            _per_window_fallback_once("deep_gemm.fp8_mqa_logits has no max_seqlen_k")
            return None
        # Tie equivalence is shown for the v2 ragged top-k kernel only.
        topk_backend = getattr(metadata, "topk_backend", None)
        if (
            topk_backend is None
            or not topk_backend.should_use_topk_v2()
            or not envs.SGLANG_DSA_FUSE_TOPK.get()
            or getattr(metadata, "force_unfused_topk", True)
        ):
            _per_window_fallback_once("top-k is not the fused v2 ragged kernel")
            return None
        if self.num_init_tokens or self.num_local_tokens:
            _per_window_fallback_once("index_init_tokens / index_local_tokens set")
            return None
        if self.dsa_enable_prefill_cp or is_cp_active(forward_batch):
            _per_window_fallback_once("prefill context parallelism")
            return None
        # The plan comes from host lengths: never bake it into a graph.
        if get_is_capture_mode() or torch.cuda.is_current_stream_capturing():
            _per_window_fallback_once("CUDA graph capture")
            return None
        seq_lens_cpu = forward_batch.seq_lens_cpu
        extend_lens = forward_batch.extend_seq_lens_cpu
        # The host widths must describe exactly the ks/ke the metadata built.
        if (
            seq_lens_cpu is None
            or extend_lens is None
            or len(extend_lens) != seq_lens_cpu.numel()
            or sum(extend_lens) != q_offset
            or min(extend_lens, default=0) < 0
            or int(seq_lens_cpu.sum()) != k_offset
            or ks.shape[0] != q_offset
        ):
            _per_window_fallback_once("host lengths do not match the indexer rows/cols")
            return None

        device_index = ks.device.index
        key = (row_lo, row_hi, int(budget_bytes), q_offset, k_offset)
        attn_metadata = getattr(metadata, "attn_metadata", None)
        cached = self._per_window_plan_cache.get(device_index)
        if (
            cached is not None
            and attn_metadata is not None
            and cached[0]() is attn_metadata
            and cached[1] == key
        ):
            return cached[2]

        width = self._per_window_widths(seq_lens_cpu, extend_lens, row_lo, row_hi)
        chunks = self._per_window_chunks(width, row_lo, int(budget_bytes))
        ks_rows = ks[row_lo:row_hi]
        plan = _PerWindowPlan(
            chunks=tuple(chunks),
            ks_aligned=torch.bitwise_and(ks_rows, -4),
            row_rem=torch.bitwise_and(ks_rows, 3),
            old_chunks=-(-(row_hi - row_lo) // max(old_rows_per_chunk, 1)),
        )
        stats = self._per_window_stats
        if stats["plans"] < _PER_WINDOW_VERIFY_PLANS:
            # A width below a row's span would let DeepGEMM write past the row:
            # check the host widths against the device ks/ke on the first plans
            # of each process (one sync each), and fall back for good on a miss.
            dev = (ke[row_lo:row_hi] - plan.ks_aligned).cpu().numpy()
            if not np.array_equal(dev.astype(np.int64), width):
                stats["disabled"] = 1
                logger.error(
                    "%s: host widths disagree with the indexer ks/ke; "
                    "per-window logits disabled for this process",
                    _PER_WINDOW_LOGITS_ENV,
                )
                return None
        if attn_metadata is not None:
            try:
                ref = weakref.ref(attn_metadata)
            except TypeError:
                ref = None
            if ref is not None:
                self._per_window_plan_cache[device_index] = (ref, key, plan)

        stats["plans"] += 1
        stats["old"] += plan.old_chunks
        stats["new"] += len(plan.chunks)
        if stats["plans"] == 1 or stats["plans"] % _PER_WINDOW_LOG_EVERY == 0:
            logger.info(
                "DSA indexer per-window logits (%s=1): %d planned extends; "
                "logits calls per layer, summed: full-width %d -> per-window %d "
                "(last: rows %d, cols %d, max width %d, budget %.2f GB)",
                _PER_WINDOW_LOGITS_ENV,
                stats["plans"],
                stats["old"],
                stats["new"],
                row_hi - row_lo,
                k_offset,
                max(c[2] for c in chunks),
                budget_bytes / 1e9,
            )
        return plan

    def _topk_ragged_per_window(
        self,
        plan: _PerWindowPlan,
        *,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        kv_fp8: Tuple[torch.Tensor, torch.Tensor],
        ke: torch.Tensor,
        seq_lens_expanded: torch.Tensor,
        global_topk_offset: torch.Tensor,
        metadata: BaseIndexerMetadata,
        row_lo: int,
        dst: torch.Tensor,
        dst_base: int,
    ) -> None:
        """The RAGGED chunk loop of _get_topk_ragged on compressed logits.

        Same rows, scores, windows and output offsets as the full-width loop;
        only the logits' column origin moves from 0 to ks & ~3 per row.
        """
        fp8_mqa_logits = _compressed_mqa_logits_fn()
        for start, end, width in plan.chunks:
            lo, hi = start - row_lo, end - row_lo
            with self._with_real_sm_count():
                q_padded, w_padded, _ = self._pad_heads_for_deep_gemm(
                    q_fp8[start:end], weights[start:end]
                )
                logits_chunk = fp8_mqa_logits(
                    q_padded,
                    kv_fp8,
                    w_padded,
                    plan.ks_aligned[lo:hi],
                    ke[start:end],
                    clean_logits=False,
                    max_seqlen_k=width,
                )
            lengths_chunk = seq_lens_expanded[start:end]
            rem_chunk = plan.row_rem[lo:hi]
            self._mask_init_and_local_tokens(logits_chunk, lengths_chunk, rem_chunk)
            raw_topk_chunk = metadata.topk_transform(
                logits_chunk,
                self.index_topk,
                ks=rem_chunk,
                cu_seqlens_q=None,
                ke_offset=lengths_chunk,
                batch_idx_list=None,
                topk_indices_offset_override=global_topk_offset[start:end],
            )
            dst[start - dst_base : end - dst_base] = raw_topk_chunk
            # Release scratch before allocating the next chunk or gathering top-k.
            del logits_chunk

    @staticmethod
    def _dcp_gather_index_k(
        layer_id: int,
        metadata: BaseIndexerMetadata,
        block_tables: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Prefill under DCP: every request's index-K from all ranks, in DCP1's
        # get_index_k_scale_buffer layout, so the ragged indexer runs unchanged.
        parallel = get_parallel()
        dcp_size, dcp_rank = parallel.attn_dcp_size, parallel.attn_dcp_rank
        local_lens_cpu = get_dcp_lens(seq_lens_cpu, dcp_size, dcp_rank)
        # block_tables holds this rank's page ids of each request
        k_fp8, k_scale = get_token_to_kv_pool().get_index_k_scale_buffer(
            layer_id,
            get_dcp_lens(metadata.get_indexer_seq_len(), dcp_size, dcp_rank),
            block_tables,
            int(local_lens_cpu.sum()),
            max(int(local_lens_cpu.max()), 1),
        )
        rows = k_fp8.shape[0]
        k_bytes = k_fp8.view(torch.uint8).view(rows, -1)
        s_bytes = k_scale.view(torch.uint8).view(rows, -1)
        if dcp_fused_gather_supported(k_bytes.shape[1], s_bytes.shape[1]):
            plan = dcp_row_gather_plan(seq_lens_cpu, k_bytes.device)
            outputs = [
                k_bytes.new_empty((plan.total, k_bytes.shape[1])),
                s_bytes.new_empty((plan.total, s_bytes.shape[1])),
            ]
            dcp_fused_gather_rows(
                [(k_bytes.contiguous(), None), (s_bytes.contiguous(), None)],
                plan,
                outputs,
            )
            return outputs[0], outputs[1]
        gathered = dcp_gather_request_rows(
            torch.cat([k_bytes, s_bytes], dim=-1), seq_lens_cpu
        )
        k_fp8, k_scale = gathered.split([k_bytes.shape[1], s_bytes.shape[1]], dim=-1)
        return k_fp8.contiguous(), k_scale.contiguous()

    def _indexer_tp_split(
        self, forward_batch: ForwardBatch, q_offset: int
    ) -> Optional[Tuple[Any, int, int, List[int]]]:
        # (attn-TP group, lo, hi, rows per rank), or None for the replicated path.
        # Every input here is identical on all ranks of the group (same batch and
        # mode), so all ranks take the same branch and the all-gather cannot diverge.
        if not _is_cuda or self.tp_split_min_rows is None:
            return None
        if self.dsa_enable_prefill_cp or is_cp_active(forward_batch):
            return None
        if get_is_capture_mode() or torch.cuda.is_current_stream_capturing():
            return None
        group = get_parallel().attn_tp_group
        tp = group.world_size
        min_rows = max(tp, self.tp_split_min_rows)
        if (
            tp <= 1
            or q_offset < min_rows
            # the top-k gather is all_gatherv, which runs on PyNCCL only
            or group.pynccl_comm is None
            or not group.pynccl_comm.available
        ):
            return None
        bounds = self._indexer_tp_split_bounds(
            seq_lens_cpu=forward_batch.seq_lens_cpu,
            extend_lens=forward_batch.extend_seq_lens_cpu,
            q_offset=q_offset,
            tp=tp,
        )
        rank = group.rank_in_group
        print_info_once(
            "DSA indexer: prefill logits/top-k rows split across attn-TP "
            f"(tp={tp}) for extends of at least {min_rows} rows"
        )
        sizes = [hi - lo for lo, hi in zip(bounds[:-1], bounds[1:])]
        return group, bounds[rank], bounds[rank + 1], sizes

    @staticmethod
    def _indexer_tp_split_bounds(
        seq_lens_cpu: torch.Tensor, extend_lens: List[int], q_offset: int, tp: int
    ) -> List[int]:
        # Contiguous row bounds 0 = b_0 < ... < b_tp = q_offset, balanced by each
        # row's KV length (what logits and top-k cost scales with); host-only math.
        seq = seq_lens_cpu.to(torch.int64)
        if (
            len(extend_lens) == seq.numel()
            and sum(extend_lens) == q_offset
            and min(extend_lens) >= 0
        ):
            ext = torch.tensor(extend_lens, dtype=torch.int64)
            row_req_start = torch.repeat_interleave(torch.cumsum(ext, 0) - ext, ext)
            row_pos = torch.arange(q_offset, dtype=torch.int64) - row_req_start
            row_kv = torch.repeat_interleave(seq - ext, ext) + row_pos + 1
            cum = torch.cumsum(row_kv.clamp_(min=1), 0)
            targets = cum[-1] * torch.arange(1, tp, dtype=torch.int64) // tp
            cuts = torch.searchsorted(cum, targets, right=True).tolist()
        else:
            cuts = [q_offset * r // tp for r in range(1, tp)]
        bounds = [0]
        for r, cut in enumerate(cuts, start=1):
            bounds.append(min(max(cut, bounds[-1] + 1), q_offset - (tp - r)))
        bounds.append(q_offset)
        return bounds

    def _forward_cuda_k_only(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        metadata: BaseIndexerMetadata,
        return_indices: bool = True,
        *,
        num_tokens: Optional[int] = None,
        topk_result: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        # Shared by the eager path and the graph DSA split-op dispatch. The two
        # keyword args carry the graph contract and default to the eager behavior:
        #   - num_tokens: slice key/out_cache_loc to the unpadded count (the graph
        #     runs at a static padded shape). None => full (eager) shape.
        #   - topk_result: pre-allocated padded buffer to fill in place (a downstream
        #     captured graph reads it at a fixed address). None => return a fresh,
        #     naturally-sized tensor.
        assert (
            forward_batch.forward_mode.is_extend_without_speculative()
            or forward_batch.forward_mode.is_decode_or_idle()
        )
        x_meta = x[0] if isinstance(x, tuple) else x

        # Fast path: only compute and store k cache, skip all q and weights ops.
        # num_tokens (graph contract) slices to the unpadded count.
        out_cache_loc = None
        if num_tokens is not None:
            assert num_tokens <= forward_batch.out_cache_loc.shape[0]
            out_cache_loc = forward_batch.out_cache_loc[:num_tokens]
        elif not forward_batch.out_cache_loc.is_contiguous():
            forward_batch.out_cache_loc = forward_batch.out_cache_loc.contiguous()

        # Keep K in the same no-Hadamard space as the fused Q/K writer.
        if self._aiter_fused_fp8_active(forward_batch):
            key = self._get_k_bf16(x, positions, apply_hadamard=False)
            if num_tokens is not None:
                key = key[:num_tokens]
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=key,
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )
        elif self.use_dsa_indexer_fusion:
            key_raw, _ = self._fused_k_weights(x)
            if num_tokens is not None:
                assert num_tokens <= key_raw.shape[0]
                key_raw = key_raw[:num_tokens]
                positions = positions[:num_tokens]
            self._fused_k_prepare_and_store(
                key_raw,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
            )
        else:
            key = self._get_k_bf16(x, positions)
            if num_tokens is not None:
                assert num_tokens <= key.shape[0]
                key = key[:num_tokens]
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=key,
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )

        # MHA doesn't need topk_indices
        if not return_indices:
            return None

        # MLA: use dummy logits with topk kernel's fast path to generate indices
        # When length <= 2048, naive_topk_cuda directly generates [0,1,...,length-1,-1,...]
        seq_lens_expanded = metadata.get_seqlens_expanded()
        if dsa_shards_index_k() and (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ):
            # Widened slots of every visible position; verify rows pass their
            # per-row (causal) global lengths.
            raw_topk_result = dcp_all_visible(
                seq_lens_expanded,
                metadata.get_page_table_64(),
                self.index_topk,
                get_token_to_kv_pool().page_size,
            )
        else:
            dummy_logits = torch.zeros(
                seq_lens_expanded.shape[0],
                self.index_topk,
                dtype=torch.float32,
                device=x_meta.device,
            )
            raw_topk_result = metadata.topk_transform(dummy_logits, self.index_topk)
        if topk_result is not None:
            # PCG/BCG: fill the valid prefix of the padded static buffer and
            # leave padded rows at the -1 sentinel.
            topk_result[: raw_topk_result.shape[0]] = raw_topk_result
            return None
        return raw_topk_result

    def _store_index_k_cache(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        key: torch.Tensor,
        *,
        act_quant=None,  # fallback only
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Store DSA indexer K cache for current step.

        Preferred: fused_store_index_k_cache(key, cache, out_cache_loc, page_size)
        Fallback : act_quant(key) + token_to_kv_pool.set_index_k_scale_buffer(...)

        out_cache_loc will default to forward_batch.out_cache_loc if not provided.
        """

        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
            return

        dcp_size, dcp_rank = _index_k_dcp()
        if _k31ht_idxmx is not None:  # K31_IDXK4: MXFP4 index-K rows (the DCP slot mapping of the FP8 store)
            _k31ht_idxmx.store(pool, layer_id, key, out_cache_loc, dcp_size, dcp_rank, _index_k_write_targets)
            return
        if (
            _is_cuda
            and (not _is_fp8_fnuz)
            and can_use_dsa_fused_store(
                key.dtype,
                out_cache_loc.dtype,
                pool.index_page_size,
            )
        ):
            # NOTE: wrapper already normalizes shape/contiguity and asserts dtypes.
            if dcp_size > 1:
                # K3.1 shards index-K by token: the kernel keeps this rank's rows
                buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
                fused_store_index_k_cache(
                    key,
                    buf,
                    out_cache_loc,
                    pool.index_page_size,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_rank,
                )
            else:
                for buf, loc, rows in _index_k_write_targets(
                    pool, layer_id, out_cache_loc
                ):
                    fused_store_index_k_cache(
                        key if rows is None else key.index_select(0, rows),
                        buf,
                        loc,
                        pool.index_page_size,
                    )
            return

        # K3.1 shards index-K like the MLA KV under DCP; only the fused store
        # maps the widened write loc to this rank's row (slot // N) and skips
        # the tokens of other ranks.
        assert dcp_size == 1, "DSA index-K writes under DCP need the CUDA fused store"

        # Fast path: AITER fused quant + cache store
        # When _use_aiter_preshuffle is True we use the new MFMA 16x16 preshuffle
        # layout (page_size>=16). Otherwise we fall back to the legacy row-major
        # layout with page_size=1; the same kv_cache.view works for both cases
        # because page_size is 1 there.
        if _use_aiter:
            page_size = pool.index_page_size
            buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            kv_cache = buf.view(-1, page_size, 132).view(fp8_dtype)
            out_loc = forward_batch.out_cache_loc
            if not out_loc.is_contiguous():
                out_loc = out_loc.contiguous()
            indexer_k_quant_and_cache(
                key,
                kv_cache,
                out_loc,
                self.block_size,
                self.scale_fmt,
                preshuffle=_use_aiter_preshuffle,
            )
            return

        # Fallback: original path
        assert act_quant is not None
        k_fp8, k_scale = act_quant(key, self.block_size, self.scale_fmt)

        if not out_cache_loc.is_contiguous():
            out_cache_loc = out_cache_loc.contiguous()

        pool.set_index_k_scale_buffer(
            layer_id=layer_id,
            loc=out_cache_loc,
            index_k=k_fp8,
            index_k_scale=k_scale,
        )

    def forward_native(self, *args, **kwargs):
        # The indexer has no pure-torch reference path; it only runs on
        # platforms with a dedicated forward below.
        raise NotImplementedError("Indexer has no native (pure-torch) path")

    def forward_xpu(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        return self.forward_cuda(
            x, q_lora, positions, forward_batch, layer_id, return_indices
        )

    @property
    def topk_output_width(self):
        return self.index_topk

    def forward_cuda(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
        use_cuda_graph: bool = True,
    ) -> Optional[torch.Tensor]:
        # A padded eager IDLE rank has no real requests and therefore no valid
        # DSA page-table rows to index. Return invalid rows with the physical DP
        # shape so later MLP/EP collectives still agree across ranks.
        x_meta = x[0] if isinstance(x, tuple) else x
        if (
            _is_cuda
            and forward_batch.forward_mode.is_idle()
            and not get_is_capture_mode()
        ):
            topk_result = _make_eager_idle_topk_result(
                x_meta, self.index_topk, return_indices
            )
            topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
            return maybe_capture_indexer_topk(layer_id, topk_result)

        if _is_hip and not _is_gfx1250_supported:
            from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant
        elif not _is_npu:
            from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        in_piecewise_or_breakable_cuda_graph = (
            use_cuda_graph and _is_in_piecewise_or_breakable_cuda_graph()
        )

        # In piecewise/breakable CUDA graph mode, metadata is fetched inside
        # custom ops via get_tc_piecewise_forward_context() to prevent Dynamo
        # from guarding on forward_metadata identity, which changes each replay
        # when init_forward_metadata creates a new ForwardMetadata object.
        if not in_piecewise_or_breakable_cuda_graph:
            metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
            if metadata is None:
                return None
        else:
            metadata = None

        enable_dual_stream = (
            self.alt_stream is not None
            and get_is_capture_mode()
            and q_lora.shape[0] > 0
            and q_lora.shape[0] <= DUAL_STREAM_TOKEN_THRESHOLD
        )

        # Determine if should skip topk based on sequence length
        # We can only skip the logits computation if cuda graph is not involved
        skip_logits_computation = False
        if not in_piecewise_or_breakable_cuda_graph:
            skip_logits_computation = self._should_skip_logits_computation(
                forward_batch
            )

        # Optimization: fast path when skipping topk computation
        if skip_logits_computation and (not self.dsa_enable_prefill_cp):
            topk_result = self._forward_cuda_k_only(
                x,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                metadata,
                return_indices,
            )
            topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
            return maybe_capture_indexer_topk(layer_id, topk_result)

        # gfx950 fused decode indexer (4 kernels). Returns None -- and touches
        # nothing -- whenever any part of its gate is false, so the standard path
        # below is reached completely unchanged.
        if self.use_gfx950_fused_indexer:
            fused_topk = self._gfx950_fused_decode(
                x,
                q_lora,
                positions,
                forward_batch,
                layer_id,
                metadata,
                in_piecewise_or_breakable_cuda_graph,
            )
            if fused_topk is not None:
                fused_topk = _broadcast_indexer_topk_from_rank0(
                    fused_topk if return_indices else None
                )
                return maybe_capture_indexer_topk(layer_id, fused_topk)

        # When weights_proj is LoRA-wrapped, use an eager module call so the
        # wrapper owns base+delta and no LoRA kernel runs under torch.compile.
        # Fusion folds weights_proj into wk_weights_proj, so weights_proj is
        # absent then; short-circuit before touching it.
        weights_proj_lora = not self.use_dsa_indexer_fusion and getattr(
            self.weights_proj, "set_lora", False
        )

        if (
            self._aiter_fused_fp8_active(forward_batch)
            and not in_piecewise_or_breakable_cuda_graph
            and not weights_proj_lora
        ):
            q_fp8, weights = self._aiter_fused_fp8_prepare_and_store(
                x, q_lora, positions, forward_batch, layer_id
            )
        elif (
            self.use_dsa_indexer_fusion
            and not in_piecewise_or_breakable_cuda_graph
            and forward_batch.attn_cp_metadata is None
        ) or (
            # Kimi-K3.1 NoPE indexer: the post-load [wk | weights_proj] GEMM
            self._wk_gate_weight is not None
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
            and not in_piecewise_or_breakable_cuda_graph
            and not weights_proj_lora
            and isinstance(x, torch.Tensor)
            and not is_cp_active(forward_batch)
        ):
            q_fp8, weights = self._fused_q_prepare_and_store(
                x, q_lora, positions, forward_batch, layer_id, act_quant
            )
        elif is_graph_dsa_split_op_surface(forward_batch) and (
            not self.dsa_enable_prefill_cp
            or (is_in_breakable_cuda_graph() and is_interleave_extend(forward_batch))
        ):
            # Prefill under PCG/BCG (including interleave CP): run the indexer
            # (q/k proj, head gate, k-cache store, topk) as a single eager split op
            # instead of capturing it piecemeal in the graph. The split op is
            # fusion-aware, so this also covers the fused path here.
            if weights_proj_lora:
                raise RuntimeError(GRAPH_WEIGHTS_PROJ_LORA_ERROR)
            if return_indices:
                topk_result = torch.full(
                    (x_meta.shape[0], self.index_topk),
                    -1,
                    device=x_meta.device,
                    dtype=torch.int32,
                )
            else:
                topk_result = torch.empty(
                    (0, self.index_topk), device=x_meta.device, dtype=torch.int32
                )
            graph_dispatch_fn = (
                bcg_dsa_indexer_prefill_split
                if is_in_breakable_cuda_graph()
                else pcg_dsa_indexer_prefill_split
            )
            # ROCm aiter fused RMSNorm+quant hands over (x, x_s[, x_bf16]).
            x_parts = x if isinstance(x, tuple) else (x,)
            graph_dispatch_fn(
                layer_id=layer_id,
                x=x_parts[0],
                q_lora=q_lora,
                positions=positions,
                topk_result=topk_result,
                x_s=x_parts[1] if len(x_parts) > 1 else None,
                x_bf16=x_parts[2] if len(x_parts) > 2 else None,
            )
            result = _broadcast_indexer_topk_from_rank0(
                topk_result if return_indices else None
            )
            return maybe_capture_indexer_topk(layer_id, result)

        elif enable_dual_stream and forward_batch.forward_mode.is_decode_or_idle():
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if not self.use_dsa_indexer_fusion:
                if weights_proj_lora:
                    weights = self.weights_proj(x)[0].float() * self.n_heads**-0.5
                else:
                    weights = self._project_and_scale_head_gates(x)
            query, key, weights_raw = self._get_q_k_bf16(
                q_lora, x, positions, enable_dual_stream, forward_batch=forward_batch
            )
            q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
            with torch.cuda.stream(self.alt_stream):
                self._store_index_k_cache(
                    forward_batch=forward_batch,
                    layer_id=layer_id,
                    key=key,
                    act_quant=act_quant,
                )
            current_stream.wait_stream(self.alt_stream)
            if self.use_dsa_indexer_fusion:
                weights = self._scale_head_gates(weights_raw, q_scale)
            else:
                weights = self._apply_q_scale_and_softmax_scale(weights, q_scale)
        else:
            query, key, weights_raw = self._get_q_k_bf16(
                q_lora,
                x,
                positions,
                enable_dual_stream,
                forward_batch=forward_batch,
            )

            if enable_dual_stream:
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)

                q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
                with torch.cuda.stream(self.alt_stream):
                    self._store_index_k_cache(
                        forward_batch=forward_batch,
                        layer_id=layer_id,
                        key=key,
                        act_quant=act_quant,
                    )
                current_stream.wait_stream(self.alt_stream)
            elif not in_piecewise_or_breakable_cuda_graph:
                if _k31ht_idxmx is None:  # K31_IDXK4: the MXFP4 query is made with the head gates below
                    q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
                self._store_index_k_cache(
                    forward_batch=forward_batch,
                    layer_id=layer_id,
                    key=key,
                    act_quant=act_quant,
                )
            else:
                # Graph paths not handled by the full DSA indexer split op
                # still need q_fp8 for paged topk and q_scale for
                # logits_head_gate_graph. K-cache storage is handled by the
                # full graph split path when prefill requires it.
                q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)

            # aiter (ROCm gfx95): the 3-tuple (fp8, scale, bf16) from
            # fused_rms_fp8_group_quant is passed directly to _get_logits_head_gate,
            # which extracts the bf16 tensor via _weights_proj_bf16_in_fp32_out,
            # completely skipping the FP8 dequantization path below.
            if (
                _use_aiter
                and _is_gfx95_supported
                and isinstance(x, tuple)
                and len(x) == 3
            ):
                x_for_gate = x
            elif isinstance(x, tuple):
                assert len(x) in (
                    2,
                    3,
                ), "For tuple input, only (x, x_s) or (x, x_s, y) formats are accepted"
                x_q, x_s = x[0], x[1]
                if (
                    x_s is not None
                    and x_q.dim() == 2
                    and x_s.dim() == 2
                    and x_q.shape[0] == x_s.shape[0]
                ):
                    m, n = x_q.shape
                    ng = x_s.shape[1]
                    if ng > 0 and n % ng == 0:
                        group = n // ng
                        x_for_gate = (
                            x_q.to(torch.float32)
                            .view(m, ng, group)
                            .mul_(x_s.to(torch.float32).unsqueeze(-1))
                            .view(m, n)
                            .to(torch.bfloat16)
                        )
                    else:
                        x_for_gate = x_q.to(torch.bfloat16)
                else:
                    x_for_gate = x_q.to(torch.bfloat16)
            else:
                x_for_gate = x

            if in_piecewise_or_breakable_cuda_graph:
                if self.use_dsa_indexer_fusion:
                    weights = scale_head_gate_graph(
                        weights_raw,
                        self.n_heads**-0.5,
                        self.softmax_scale,
                        q_scale,
                    )
                else:
                    if weights_proj_lora:
                        raise RuntimeError(GRAPH_WEIGHTS_PROJ_LORA_ERROR)
                    weights = logits_head_gate_graph(
                        x_for_gate,
                        self.weights_proj.weight,
                        self.n_heads**-0.5,
                        self.softmax_scale,
                        q_scale,
                    )
            elif _k31ht_idxmx is not None and not enable_dual_stream:  # K31_IDXK4: MXFP4 index query + head gates (no q scale)
                q_fp8, weights = _k31ht_idxmx.quantize_query(
                    query.contiguous(), self._weights_proj_bf16_in_fp32_out(x_for_gate), self.softmax_scale, id(self)
                )
            elif self.use_dsa_indexer_fusion:
                weights = self._scale_head_gates(weights_raw, q_scale)
            elif weights_proj_lora:
                weights = self.weights_proj(x_for_gate)[0].float() * self.n_heads**-0.5
                weights = self._apply_q_scale_and_softmax_scale(weights, q_scale)
            else:
                weights = self._get_logits_head_gate(x_for_gate, q_scale)

        if _is_cuda or _is_hip or _is_xpu:
            # In piecewise/breakable CUDA graph, any access to seq_lens_cpu
            # creates a Dynamo shape guard. These graph modes never have empty
            # batches.
            if not in_piecewise_or_breakable_cuda_graph:
                if forward_batch.seq_lens.numel() == 0:
                    # this seems b/c max-pad, no worries?
                    # if x.shape[0] != 0:
                    #     print(
                    #         "HACK: seq_lens empty but x not empty, hackily return all-invalid topk_result"
                    #     )
                    topk_result = torch.full(
                        (x_meta.shape[0], self.index_topk),
                        -1,
                        dtype=torch.int,
                        device=x_meta.device,
                    )
                    topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
                    return maybe_capture_indexer_topk(layer_id, topk_result)

            if (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            ):
                topk_result = self._get_topk_paged(
                    forward_batch, layer_id, q_fp8, weights, metadata
                )
            else:
                # In-graph (PCG/BCG) non-CP prefill is handled earlier by the
                # graph DSA split-op dispatch, so only the eager path reaches
                # here.
                assert not in_piecewise_or_breakable_cuda_graph, (
                    "Internal error: in-graph DSA prefill must go through the "
                    "graph DSA split-op dispatch"
                )
                topk_result = self._get_topk_ragged(
                    enable_dual_stream,
                    forward_batch,
                    layer_id,
                    q_fp8,
                    weights,
                    metadata,
                )
        else:
            raise NotImplementedError("DSA indexer only supports CUDA, HIP, and NPU")
        topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
        return maybe_capture_indexer_topk(layer_id, topk_result)
