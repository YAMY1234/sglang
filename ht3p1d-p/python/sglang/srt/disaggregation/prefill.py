"""
Life cycle of a request in the prefill server

1. Bootstrap Queue
    a. Initialize a sender for each request
    b. Use the queue to store requests whose bootstrap (handshake and preallocation) has not finished
    c. Poll senders to check bootstrap state
    d. Once bootstrap is complete, move request to Waiting Queue

2. Waiting Queue
    a. Use PrefillAdder to pop requests
    b. Run forward
    c. Add the request to Inflight Queue

3. Inflight Queue
    a. Poll (non-blocking) the sender of the request
    b. Once the transfer has finished, return the request
"""

from __future__ import annotations

import bisect
import hashlib
import logging
import os
import threading
import time
from array import array
from collections import defaultdict, deque
from itertools import chain
from types import MappingProxyType
from http import HTTPStatus
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.checksum import (
    KvChecksumComputer,
    is_health_check_req,
    page_indices_for_request,
    state_indices_for_request,
)
from sglang.srt.disaggregation.common.conn import CommonKVManager, KVTransferError
from sglang.srt.disaggregation.common.headroom import (
    admission_tokens,
    credit_fits,
    credit_spend,
    release_forecast,
)
from sglang.srt.disaggregation.common.staging_buffer import (
    compute_grid_segments,
    staging_grid_tokens,
)
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.minimax import minimax_index_transfer_pages
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.utils import (
    FAKE_BOOTSTRAP_HOST,
    DisaggregationMode,
    KVClassType,
    MetadataBuffers,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    build_kv_layer_ids,
    build_staging_slot_metadata,
    get_dsa_tail_state_indices,
    get_kv_class,
    get_kv_transfer_buf_infos,
    get_pd_kv_layout,
    get_qsa_pending_state_indices,
    is_aborted,
    is_mla_backend,
    is_unadmitted_reject,
    kv_layout_signature,
    poll_and_all_reduce_attn_cp_tp_group,
    poll_and_all_reduce_prefill_pp,
    pp_sync_window,
    prepare_abort,
    setup_state_kv_args,
)
from sglang.srt.environ import PPEarlySendLinkerLevel, envs
from sglang.srt.managers.io_struct import AbortReq, DecodeHeadroomReq, PPLoadVerdictReq
from sglang.srt.speculative.dflash_draft_ring import get_draft_kv_ring
from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT,
    FINISH_LENGTH,
    NextBatchPlan,
    Req,
    ReqLogprob,
    ScheduleBatch,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.mem_cache.common import (
    checkpoint_kv_cache,
    kv_to_page_indices,
    free_kv_pages,
    free_row_early,
    kv_to_page_num,
    release_kv_cache,
)
from sglang.srt.mem_cache.allocator.forward_safe_free import FreeHold, PostWait
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    HybridReqToTokenPool,
    QuarantinedMamba,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.prefill_budget import park_chunked_prefill_enabled
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.observability.req_time_stats import set_schedule_time_batch
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_GET_NEXT_BATCH,
    SCHEDULER_STAGE_PROCESS_QUEUE,
    SchedulerStageMetricsRecorder,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils import is_npu
from sglang.srt.utils.common import async_d2h

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import GenerationBatchResult, Scheduler
    from sglang.srt.mem_cache.memory_pool import KVCache
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)

# Upper bounds (s) of the park-wait histogram: a parked request's result to decode's
# destinations at this stage.
PARK_WAIT_BOUNDS = (0.05, 0.25, 1.0, 5.0, 30.0)

# SGLANG_PP_PD_FENCE_TRANSFER_READS=1 (PP PD prefill; default off, read once per PP loop): under PP a chunked request's
# middle chunk is sent at the next build (process_prefill_chunk), while the forward that wrote its rows may still be
# queued or running on this stage's forward stream; its index event is recorded on the schedule stream, which never
# waits on that forward, so the transfer worker could read the rows before they are written. With the word on, the PP
# loop stamps every launched request with its forward's end event (_pp_fence_stamp) and every KV transfer segment of the
# request waits on it in the worker before reading (the sender's wait_event, as the early send's).
_PP_FENCE_WORD = "SGLANG_PP_PD_FENCE_TRANSFER_READS"
_PP_FENCE_LOG_EVERY_S = 60.0
# cumulative per process: requests stamped at launch, segments sent with a fence, of those whose forward had not ended at
# enqueue (the reads the fence holds back; middle: the chunks sent at the next build)
_PP_FENCE_STATS = {"stamped_reqs": 0, "fenced_segments": 0, "unready_segments": 0, "unready_middle": 0}


def pp_fence_transfer_reads_enabled() -> bool:
    return os.environ.get(_PP_FENCE_WORD, "").strip().lower() in ("1", "true", "yes", "on")


# Victim-L3 rev13: the eviction tick runs once per launched prefill batch, after the launch
# and before the result wait, so it overlaps the forward.
_K31_L3_WALK = (
    os.environ.get("SGLANG_K31_VICTIM_L3", "0") == "1"
    and os.environ.get("SGLANG_K31_VICTIM_L3_REV", "") == "13"
)

# TP=1 yield between polls of a pending result. An initial heuristic rather
# than a tuned value: long enough that the bootstrap, transfer and cache
# threads reliably win the GIL even when the input socket is empty, and far
# below the duration of any prefill forward, so it adds no visible latency.
PREFILL_INPUT_POLL_INTERVAL_S = 0.0001

_is_npu = is_npu()


def _new_release_stats() -> Dict[str, int]:
    """PP PD prefill frees that waited for PP0 to name them (_pp_pd_release_named)."""
    return {
        "released": 0, "consensus_failed": 0, "named": 0, "lag_sum": 0, "lag_max": 0,
        "own_send_late": 0, "kv_freed": 0, "kv_freed_tokens": 0, "kv_voided": 0, "kv_load_held": 0,
        "kvf_freed": 0, "kvf_unposted": 0, "rowf_freed": 0, "rowf_slots": 0, "rowf_send_held": 0, "rowf_posted_now": 0,
        "stas_freed": 0, "stas_slots": 0, "stas_held": 0,
    }


def should_force_retry(req: Req) -> bool:
    """Test hook to force a request into optimistic prefill retry."""
    retry_prob = envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.get()
    # Force only before/during the first attempt (count is 1 while it runs).
    if retry_prob <= 0 or req.prefill_attempt_count > 1 or req.is_retracted:
        return False

    digest = hashlib.sha256(str(req.rid).encode()).digest()
    return int.from_bytes(digest[:8], "big") < retry_prob * 2**64


# [prefill-k port gyh + clamp (pdep gyhc), 12-07] The block below is copied verbatim from the LOW P root's labelled
# backport (lowp prefill.py 8c379027) of upstream #48458 (5ff6b5a5); the send-path call is in _send_kv_chunk.
# PATCHED (k31-vr200-sglang-1029, labelled): backport of the merged upstream fix
# sgl-project/sglang#48458 (5ff6b5a5), default ON as upstream ships it. A
# non-final KV send stops at the prefix the radix cache protects from
# deduplication (cache_protected_len); the unprotected tail rides with a later
# send. Without it, a sibling's insert of the same prefix can free pages an
# in-flight transfer still reads. Required with the #47680 backport in this
# overlay: a skipped donation leaves cache_protected_len a whole chunk behind.
# SGLANG_K31_CLAMP_NONFINAL_KV_SEND=0 is an explicit off switch only.
CLAMP_NONFINAL_KV_SEND_ENV = "SGLANG_K31_CLAMP_NONFINAL_KV_SEND"
_clamp_nonfinal_kv_send: Optional[bool] = None
_clamp_nonfinal_kv_send_noted = False


def clamp_nonfinal_kv_send_enabled() -> bool:
    """Read the switch once per process (default on); log its state once."""
    global _clamp_nonfinal_kv_send
    if _clamp_nonfinal_kv_send is None:
        _clamp_nonfinal_kv_send = os.environ.get(
            CLAMP_NONFINAL_KV_SEND_ENV, ""
        ).strip().lower() not in ("0", "false", "no", "off")
        if _clamp_nonfinal_kv_send:
            logger.info(
                "K31 clamp-kv-send: on (sgl-project/sglang#48458 backport, default "
                "on: non-final KV sends stop at cache_protected_len)"
            )
        else:
            logger.warning(
                "K31 clamp-kv-send: OFF (%s=0): non-final KV sends may pass "
                "cache_protected_len (sgl-project/sglang#48458 race, widened by "
                "the #47680 donation skip)",
                CLAMP_NONFINAL_KV_SEND_ENV,
            )
    return _clamp_nonfinal_kv_send


def clamp_kv_send_end(
    req: Req,
    cache: BasePrefixCache,
    *,
    last_chunk: bool = False,
    end_idx: Optional[int] = None,
) -> Optional[int]:
    """Keep non-final transfers within the prefix protected from deduplication."""
    if last_chunk or not cache.supports_prefix_sharing() or req.skip_radix_cache_insert:
        return end_idx
    # A checkpoint can stop short of the computed chunk (e.g. at an SWA
    # branch). A later checkpoint may deduplicate and free the unprotected
    # tail. Keep checkpointing for SWA reclamation and send that tail later.
    if end_idx is None:
        end_idx = min(req.extend_end, len(req.origin_input_ids))
    clamped = min(end_idx, req.kv.cache_protected_len)
    global _clamp_nonfinal_kv_send_noted
    if clamped < end_idx and not _clamp_nonfinal_kv_send_noted:
        _clamp_nonfinal_kv_send_noted = True
        logger.info(
            "K31 clamp-kv-send: first clamped send rid=%s end_idx=%d -> %d "
            "(cache_protected_len)",
            req.rid,
            end_idx,
            clamped,
        )
    return clamped


def _uses_write_through_cache(cache: object) -> bool:
    return (
        isinstance(cache, UnifiedRadixCache)
        and cache.cache_controller is not None
        and cache.cache_controller.write_policy == "write_through"
    )


def _transfer_start_layer(*, pool, hf_text_config) -> int:
    # Hybrid pools count all layers in start_layer, but peer KV lists contain only
    # full-attention layers, so translate to a full-attention-relative offset.
    if not isinstance(pool, HybridLinearKVPool):
        return pool.start_layer
    return sum(
        1 for lid in hf_text_config.full_attention_layer_ids if lid < pool.start_layer
    )


def max_bootstrap_input_len(*, capacity: int, page_size: int, shard_size: int) -> int:
    """Bootstrap prompt limit; sharded admission never fits a longer prompt."""
    if shard_size == 1:
        return capacity
    # Strictest path, add_one_req_ignore_eos: page-rounded prompt, one page per
    # shard, 1 new token and 1 spare token must stay below capacity.
    return (capacity - shard_size * page_size - 3) // page_size * page_size


_INFLIGHT_DIAG_REQUESTED = threading.Event()


def request_inflight_diag(signum=None, frame=None) -> None:
    """SGLANG_PD_INFLIGHT_DIAG's SIGUSR2 handler: log at the next inflight pass."""
    _INFLIGHT_DIAG_REQUESTED.set()


def maybe_release_metadata_buffer(
    req: Req, allocator: ReqToMetadataIdxAllocator
) -> None:
    """
    Release the metadata buffer index allocated for a request in prefill disaggregation mode.

    This function safely releases the metadata buffer index if it was allocated.

    Args:
        req: The request object that may have a metadata_buffer_index allocated
        allocator: The ReqToMetadataIdxAllocator instance to free the index
    """
    if req.metadata_buffer_index >= 0:
        allocator.free(req.metadata_buffer_index)
        req.metadata_buffer_index = -1


class PrefillBootstrapQueue:
    """
    Store the requests in bootstrapping
    """

    def __init__(
        self,
        token_to_kv_pool: KVCache,
        draft_token_to_kv_pool: Optional[KVCache],
        req_to_metadata_buffer_idx_allocator: ReqToMetadataIdxAllocator,
        metadata_buffers: MetadataBuffers,
        gpu_id: int,
        bootstrap_port: int,
        max_total_num_tokens: int,
        scheduler: Scheduler,
        scheduler_stage_metrics: SchedulerStageMetricsRecorder,
        transfer_backend: TransferBackend,
    ):
        parallel = get_parallel()
        self.token_to_kv_pool = token_to_kv_pool
        self.draft_token_to_kv_pool = draft_token_to_kv_pool
        self.is_mla_backend = is_mla_backend(token_to_kv_pool)
        self.metadata_buffers = metadata_buffers
        self.req_to_metadata_buffer_idx_allocator = req_to_metadata_buffer_idx_allocator
        self.tp_rank = parallel.tp_rank
        self.pp_rank = parallel.pp_rank
        self.pp_size = parallel.pp_size
        self.gpu_id = gpu_id
        self.bootstrap_port = bootstrap_port
        self.queue: List[Req] = []
        self.scheduler = scheduler
        self.scheduler_stage_metrics = scheduler_stage_metrics
        # Each rank owns a subset of logical KV pages, so capacity widens by N.
        self.max_total_num_tokens = (
            self.scheduler.tp_worker.model_runner.effective_logical_max_total_num_tokens
            * self.scheduler.kv_shard_widening
        )
        self.max_input_len = max_bootstrap_input_len(
            capacity=self.max_total_num_tokens,
            page_size=self.scheduler.token_to_kv_pool_allocator.page_size,
            shard_size=self.scheduler.kv_shard_widening,
        )
        self.transfer_backend = transfer_backend
        self.pp_poll_sync_work_list: List = []
        # SGLANG_PP_PD_READY_AT_ADMIT: admitted requests decode has not bound yet, polled with
        # the queue (PP0's poll, relayed), and those bound by this pass's poll.
        self.admit_unbound: List[Req] = []
        self.just_bound: List[Req] = []
        # SGLANG_PD_DECODE_HEADROOM: admitted requests no relayed decode report counts yet.
        self.admit_inflight: List[Req] = []
        self.park_waits = [0] * (len(PARK_WAIT_BOUNDS) + 1)
        self.park_wait_sum = 0.0
        if envs.SGLANG_DISAGG_STAGING_BUFFER.get():
            if self.is_mla_backend:
                raise RuntimeError(
                    "SGLANG_DISAGG_STAGING_BUFFER is designed for non-MLA models "
                    "(e.g. GQA, MHA). MLA models should not set this flag."
                )
            page_size = self.scheduler.token_to_kv_pool_allocator.page_size
            # Same source as send_kv_chunk's staging grid below, so validation
            # and the grid cannot disagree after a post-publish override.
            chunked_prefill_size = get_schedule().chunked_prefill_size
            cps = chunked_prefill_size or 8192
            # Staging slices each send into a fixed page-aligned grid, so an
            # unbounded (-1) or non-page-aligned chunk size has no valid grid.
            if cps <= 0 or cps % page_size != 0:
                raise RuntimeError(
                    f"SGLANG_DISAGG_STAGING_BUFFER requires a positive "
                    f"chunked_prefill_size that is a multiple of page_size "
                    f"({page_size}); got {chunked_prefill_size}."
                )
            if self.pp_size > 1 and self.transfer_backend != TransferBackend.MOONCAKE:
                raise RuntimeError(
                    "SGLANG_DISAGG_STAGING_BUFFER with pp_size > 1 is only "
                    "supported by Mooncake."
                )
        self.kv_manager = self._init_kv_manager()
        self.kv_checksum_signature = 0
        if get_disagg().disaggregation_enable_kv_checksum:
            kv_args = self.kv_manager.kv_args
            self.kv_checksum_signature = kv_layout_signature(kv_args)
            self.scheduler.kv_checksum_computer = KvChecksumComputer(
                device=torch.device(f"cuda:{get_device().gpu_id}"),
                kv_data_ptrs=kv_args.kv_data_ptrs,
                kv_item_lens=kv_args.kv_item_lens,
                state_data_ptrs=kv_args.state_data_ptrs,
                state_item_lens=kv_args.state_item_lens,
            )
        else:
            self.scheduler.kv_checksum_computer = None

    def _init_kv_manager(self) -> CommonKVManager:
        kv_args_class = get_kv_class(self.transfer_backend, KVClassType.KVARGS)
        kv_args = kv_args_class()
        kv_args.engine_rank = self.tp_rank
        kv_args.pp_rank = self.pp_rank
        kv_args.system_dp_rank = get_parallel().dp_rank
        kv_args.rust_http_port = (
            self.scheduler.rust_server.http_port
            if self.scheduler.rust_server is not None
            else None
        )
        kv_args.kv_cache_dtype_str = (
            self.scheduler.tp_worker.model_runner.kv_cache_dtype_str
        )
        kv_args.kv_layout = get_pd_kv_layout(self.token_to_kv_pool)
        layer_shard_enabled = getattr(
            self.token_to_kv_pool, "layer_shard_enabled", False
        )
        layer_shard_rank = getattr(self.token_to_kv_pool, "layer_shard_rank", None)
        layer_shard_size = getattr(self.token_to_kv_pool, "layer_shard_size", 1)
        transfer_draft_cache = (
            not layer_shard_enabled or layer_shard_rank == layer_shard_size - 1
        )
        kv_args.prefill_start_layer = (
            getattr(
                self.token_to_kv_pool,
                "layer_shard_start",
                self.token_to_kv_pool.start_layer,
            )
            if layer_shard_enabled
            else _transfer_start_layer(
                pool=self.token_to_kv_pool,
                hf_text_config=self.scheduler.model_config.hf_text_config,
            )
        )
        kv_data_ptrs, kv_data_lens, kv_item_lens = get_kv_transfer_buf_infos(
            self.token_to_kv_pool
        )
        kv_args.prefill_end_layer = (
            kv_args.prefill_start_layer + len(kv_data_ptrs)
            if layer_shard_enabled
            else getattr(self.token_to_kv_pool, "end_layer", None)
        )

        draft_kv_pool = (
            self.draft_token_to_kv_pool
            if transfer_draft_cache
            and (not _is_npu or get_parallel().pp_group.is_last_rank)
            else None
        )
        num_draft_entries = 0
        if draft_kv_pool is not None:
            # Draft KV shares target virtual ids. Unified target KV is transferred
            # with physical ids, so it needs a separate draft index vector.
            draft_kv_data_ptrs, draft_kv_data_lens, draft_kv_item_lens = (
                draft_kv_pool.get_contiguous_buf_infos()
            )
            kv_data_ptrs += draft_kv_data_ptrs
            kv_data_lens += draft_kv_data_lens
            kv_item_lens += draft_kv_item_lens
            num_draft_entries = len(draft_kv_data_ptrs)

        dcp_remote_decode_layout = []
        if self.transfer_backend == TransferBackend.ASCEND:
            for pool in (self.token_to_kv_pool, draft_kv_pool):
                get_layout = getattr(pool, "get_dcp_remote_decode_layout", None)
                if get_layout is not None:
                    dcp_remote_decode_layout.extend(get_layout())

        kv_args.kv_data_ptrs = kv_data_ptrs
        kv_args.kv_data_lens = kv_data_lens
        kv_args.kv_item_lens = kv_item_lens
        kv_args.num_draft_entries = num_draft_entries
        kv_args.kv_layer_ids = build_kv_layer_ids(
            token_to_kv_pool=self.token_to_kv_pool,
            draft_token_to_kv_pool=draft_kv_pool,
            num_draft_entries=num_draft_entries,
            num_hidden_layers=self.scheduler.model_config.num_hidden_layers,
        )
        if not self.is_mla_backend:
            kv_args.kv_head_num = self.token_to_kv_pool.head_num
            kv_args.total_kv_head_num = (
                self.scheduler.model_config.get_total_num_kv_heads()
            )
        kv_args.page_size = self.token_to_kv_pool.page_size

        kv_args.aux_data_ptrs, kv_args.aux_data_lens, kv_args.aux_item_lens = (
            self.metadata_buffers.get_buf_infos()
        )
        kv_args.ib_device = get_disagg().disaggregation_ib_device
        kv_args.gpu_id = get_device().gpu_id

        req_to_token_pool = getattr(self.scheduler, "req_to_token_pool", None)
        setup_state_kv_args(
            kv_args,
            self.token_to_kv_pool,
            self.draft_token_to_kv_pool if transfer_draft_cache else None,
            self.scheduler.model_config.num_hidden_layers,
            req_to_token_pool=req_to_token_pool,
        )

        kv_manager_class = get_kv_class(self.transfer_backend, KVClassType.MANAGER)
        kv_manager_kwargs = (
            {"dcp_remote_decode_layout": dcp_remote_decode_layout}
            if self.transfer_backend == TransferBackend.ASCEND
            else {}
        )
        kv_manager = kv_manager_class(
            kv_args,
            DisaggregationMode.PREFILL,
            self.scheduler.server_args,
            self.is_mla_backend,
            **kv_manager_kwargs,
        )
        # Pass KV pool tensor refs to the manager for GPU gather (staging mode)
        if (
            envs.SGLANG_DISAGG_STAGING_BUFFER.get()
            and hasattr(kv_manager, "set_kv_buffer_tensors")
            and not self.is_mla_backend
        ):
            kv_pool = self.token_to_kv_pool
            if hasattr(kv_pool, "full_kv_pool"):
                kv_pool = kv_pool.full_kv_pool
            staging_slots = build_staging_slot_metadata(
                kv_layer_ids=kv_args.kv_layer_ids,
                num_draft_entries=num_draft_entries,
                kv_pool=kv_pool,
                draft_kv_pool=draft_kv_pool,
            )
            if staging_slots is not None:
                k_buffers, v_buffers, slot_layer_ids = staging_slots
                kv_manager.set_kv_buffer_tensors(
                    k_buffers,
                    v_buffers,
                    kv_pool.page_size,
                    slot_layer_ids=slot_layer_ids,
                )
        return kv_manager

    def create_sender(self, req: Req, num_kv_heads: int) -> bool:
        """Create a KV sender for the request without enqueuing it.
        Returns False if the request exceeds KV capacity."""
        if self._check_if_req_exceed_kv_capacity(req):
            return False

        backend = (
            TransferBackend.FAKE
            if req.bootstrap_host == FAKE_BOOTSTRAP_HOST
            else self.transfer_backend
        )
        kv_sender_class = get_kv_class(backend, KVClassType.SENDER)

        req.disagg_kv_sender = kv_sender_class(
            mgr=self.kv_manager,
            bootstrap_addr=f"{req.bootstrap_host}:{self.bootstrap_port}",
            bootstrap_room=req.bootstrap_room,
            req_has_disagg_prefill_dp_rank=req.disagg_prefill_dp_rank is not None,
        )
        if getattr(self.kv_manager, "srcpfx_frames", None) is not None:
            req.disagg_kv_sender.srcpfx_rid = req.rid
        room_rids = getattr(self.kv_manager, "room_rids", None)
        if room_rids is not None and self.kv_manager.transfer_timeout > 0:
            room_rids[req.bootstrap_room] = (
                req.rid
            )  # SGLANG_DISAGGREGATION_TRANSFER_TIMEOUT log
        self._process_req(req)
        req.pending_bootstrap = True
        return True

    def ensure_metadata_buffer(self, req: Req) -> bool:
        if req.metadata_buffer_index >= 0:
            return True

        if self.req_to_metadata_buffer_idx_allocator.available_size() == 0:
            if self.scheduler._pp_ready_at_admit:
                self.scheduler._pp_meta_bootstrap_skips += 1
            return False
        req.metadata_buffer_index = self.req_to_metadata_buffer_idx_allocator.alloc()
        assert req.metadata_buffer_index is not None
        return True

    def finalize_bootstrap(self, req: Req) -> bool:
        """Initialize the sender after bootstrap completes.
        Returns False if no metadata buffer is available (non-terminal)."""
        assert req.pending_bootstrap, "finalize_bootstrap is not idempotent"
        if not self.bind_destinations(req):
            return False
        req.pending_bootstrap = False
        return True

    def bind_destinations(self, req: Req) -> bool:
        """Point this stage's sender at decode's destinations: transport state only,
        which no scheduling, tree or pool decision reads. Idempotent."""
        if getattr(req, "disagg_dst_bound", False):
            return True
        if not self.ensure_metadata_buffer(req):
            return False

        req.time_stats.set_bootstrap_done_time()
        decode_prefix_len = req.disagg_kv_sender.pop_decode_prefix_len()
        req.start_send_idx = decode_prefix_len
        # Base of the staging chunk grid (suffix-relative send coordinates).
        req.disagg_decode_prefix_len = decode_prefix_len
        num_pages = self._num_pages_to_send(req, decode_prefix_len)
        req.disagg_kv_sender.init(num_pages, req.metadata_buffer_index)
        req.disagg_dst_bound = True
        parked_at = getattr(req, "disagg_parked_at", None)
        wait = 0.0
        if parked_at is not None:
            wait = time.perf_counter() - parked_at
            self.park_waits[bisect.bisect_left(PARK_WAIT_BOUNDS, wait)] += 1
            self.park_wait_sum += wait
        charge = getattr(req, "disagg_headroom_charge", None)
        if charge is not None and self.pp_rank == 0:
            admitted_at, seq, arrived, bound = charge
            logger.info(
                "PP PD headroom admission: rid %s room %s decode DP %s need %d tokens, "
                "%s; report seq %s, %s ms old at admission; destinations %.1f ms after "
                "admission, P waited %.1f ms",
                req.rid,
                req.bootstrap_room,
                req.disagg_dst_dp,
                len(req.origin_input_ids),
                "bound grant" if bound else "even share",
                seq,
                "?" if arrived is None else f"{(admitted_at - arrived) * 1000:.1f}",
                (time.monotonic() - admitted_at) * 1000,
                wait * 1000,
            )
        return True

    def _num_pages_to_send(self, req: Req, decode_prefix_len: int) -> int:
        return kv_to_page_num(
            len(req.origin_input_ids) - decode_prefix_len,
            self.scheduler.token_to_kv_pool_allocator.page_size,
        )

    def add(self, req: Req, num_kv_heads: int) -> None:
        # Rejected at intake: `set_finish_with_abort` left the verdict in
        # `to_finish`, which `finished()` does not read, and swapped the prompt
        # for a one-token stub. Bootstrapping it costs a handshake, a metadata
        # buffer and a forward pass before anything unwinds it.
        if is_unadmitted_reject(req):
            self.scheduler.retire_unadmitted_request(req)
            return
        if not self.create_sender(req, num_kv_heads):
            return
        self.queue.append(req)

    def extend(self, reqs: List[Req], num_kv_heads: int) -> None:
        for req in reqs:
            self.add(req, num_kv_heads)

    def _check_if_req_exceed_kv_capacity(self, req: Req) -> bool:
        if len(req.origin_input_ids) > self.max_input_len:
            message = f"Request {req.rid} exceeds the maximum number of tokens: {len(req.origin_input_ids)} > {self.max_input_len}"
            logger.error(message)
            req.time_stats.trace_ctx.abort(abort_info={"reason": message})
            prepare_abort(req, message, status_code=HTTPStatus.BAD_REQUEST)
            self.scheduler.output_streamer.stream_output([req], req.return_logprob)
            return True
        return False

    def _process_req(self, req: Req) -> None:
        """
        Set max_new_tokens = 1, so PrefillAdder memory estimation is accurate
        """
        req.sampling_params.max_new_tokens = 1

    def can_prefill_before_bootstrap(self, req: Req) -> bool:
        """Check eligibility; pause and metadata admission stay in the shared queue."""
        return (
            req.prefill_attempt_count < get_disagg().optimistic_prefill_attempts
            or get_disagg().disaggregation_decode_allocation_policy
            == "prefill_complete"
        ) and not (
            _uses_write_through_cache(self.scheduler.tree_cache)
            and req.swa_branching_seqlen is not None
            and req.swa_branching_seqlen > req.kv.cache_protected_len
        )

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def pop_bootstrapped(self) -> List[Req]:
        """Pop the reqs which have finished bootstrapping."""

        bootstrapped_reqs = []
        indices_to_remove = set()

        # Requests whose last chunk's result came, or that ended, left to the parked path.
        self.admit_unbound = [
            req
            for req in self.admit_unbound
            if req.pending_bootstrap
            and not req.disagg_admit_resulted
            and not is_aborted(req)
        ]
        if len(self.queue) == 0 and not self.admit_unbound:
            return []

        if self.pp_size > 1:
            polls = poll_and_all_reduce_prefill_pp(
                [req.disagg_kv_sender for req in self.queue + self.admit_unbound],
                self.scheduler.attn_cp_cpu_group,
                self.scheduler.attn_tp_cpu_group,
                self.scheduler.pp_group,
                self.pp_rank,
                self.pp_size,
                self.pp_poll_sync_work_list,
                window=pp_sync_window(),
            )
            if self.admit_unbound:
                self._bind_admitted(polls[len(self.queue) :])
                polls = polls[: len(self.queue)]
        else:
            polls = poll_and_all_reduce_attn_cp_tp_group(
                [req.disagg_kv_sender for req in self.queue],
                self.scheduler.attn_cp_cpu_group,
                self.scheduler.attn_tp_cpu_group,
            )

        for i, (req, poll) in enumerate(zip(self.queue, polls)):
            if poll == KVPoll.Failed:
                self.scheduler.handle_bootstrap_failure(req)
                indices_to_remove.add(i)
            elif poll == KVPoll.Bootstrapping:
                if not req.is_retracted and self.can_prefill_before_bootstrap(req):
                    # PP tells decode to allocate only after admission. Until then
                    # an unbound waiter has no sender destination to initialize.
                    if (
                        self.scheduler._pp_ready_at_admit
                        and req.pending_bootstrap
                        and not req.disagg_admit_noted
                        and req.metadata_buffer_index < 0
                    ):
                        self.scheduler._pp_meta_deferred += 1
                    elif not self.ensure_metadata_buffer(req):
                        continue  # no more metadata buffer
                    req.prefill_attempt_count += 1
                    bootstrapped_reqs.append(req)
                    indices_to_remove.add(i)
                    req.time_stats.set_wait_queue_entry_time()
                    req.arrival_processed_tokens = (
                        self.scheduler.processed_tokens_counter
                    )
            elif poll == KVPoll.WaitingForInput:
                if should_force_retry(req):  # skip checking for testing
                    if not self.ensure_metadata_buffer(req):
                        continue  # no more metadata buffer
                    req.prefill_attempt_count += 1
                elif not self.finalize_bootstrap(req):
                    continue
                bootstrapped_reqs.append(req)
                indices_to_remove.add(i)
                req.time_stats.set_wait_queue_entry_time()
                req.arrival_processed_tokens = self.scheduler.processed_tokens_counter
            else:
                raise RuntimeError(
                    f"Unexpected poll state {poll} for req {req.rid} in pop_bootstrapped"
                )

        self.queue = [
            entry for i, entry in enumerate(self.queue) if i not in indices_to_remove
        ]

        return bootstrapped_reqs

    def _bind_admitted(self, polls: List[int]) -> None:
        """Bind the admitted requests whose destinations PP0's relayed poll saw, on every
        stage in the same pass, as `early` binds its bootstrap queue: from here each is an
        `early` request (send at forward end, local release)."""
        unbound = []
        for req, poll in zip(self.admit_unbound, polls):
            if poll == KVPoll.WaitingForInput and self.finalize_bootstrap(req):
                self.just_bound.append(req)
            else:
                unbound.append(req)
        self.admit_unbound = unbound

    def release_memory_occupation(self):
        self.queue.clear()
        if hasattr(self.kv_manager, "deregister_buffer_to_engine"):
            self.kv_manager.deregister_buffer_to_engine()

    def resume_memory_occupation(self):
        if hasattr(self.kv_manager, "register_buffer_to_engine"):
            self.kv_manager.register_buffer_to_engine()


class SchedulerDisaggregationPrefillMixin:
    """
    Mixin for Scheduler to handle disaggregation prefill
    """

    # Rids whose last KV chunk this stage sent when its forward completed
    # (SGLANG_PP_PD_PREFILL_EARLY_SEND). Class-level default for every other loop;
    # event_loop_pp_disagg_prefill replaces it with a set when the flag is on.
    disagg_prefill_early_sent_rids: frozenset = frozenset()
    # Read by _log_pool_at_idle (SGLANG_PP_PD_DEFER_EARLY_SETTLE) also when early send is off.
    disagg_prefill_early_send_stats: MappingProxyType = MappingProxyType({})
    # SGLANG_PP_PD_EARLY_SEND_WHEN_READY (set by event_loop_pp_disagg_prefill).
    _pp_early_send_when_ready: bool = False
    # prefill_complete under PP with the release relay (set by event_loop_pp_disagg_prefill):
    # each stage sends a parked request's KV when decode's destinations reach it.
    _pp_pd_send_on_arrival: bool = False
    # SGLANG_PP_PD_READY_AT_ADMIT (set by event_loop_pp_disagg_prefill): decode allocates at
    # admission; a request bound before its result sends and frees as under early.
    _pp_ready_at_admit: bool = False
    # SGLANG_PP_PD_READY_AT_LAST_LAUNCH with it: readiness at the last chunk's launch.
    _pp_ready_at_last_launch: bool = False
    # SGLANG_PP_PD_SEND_LAUNCHED_ON_ARRIVAL with it (and send on arrival and the PP consensus
    # store; set by event_loop_pp_disagg_prefill): a stage posts a launched last chunk when
    # decode's destinations reach it, not at PP0's relayed binding.
    _pp_pd_launched_on_arrival: bool = False
    # SGLANG_PD_DECODE_HEADROOM with SGLANG_PP_PD_READY_AT_ADMIT (set by
    # event_loop_pp_disagg_prefill): admission skips a decode DP whose relayed credit is spent.
    _pp_headroom_gate: bool = False
    # PP0's first rank under prefill_complete (set by event_loop_pp_disagg_prefill): the
    # KV manager's cancelled_rooms, drained by _pp_pd_cancel_aborts.
    _pp_cancelled_rooms: Optional[deque] = None
    # SGLANG_PD_DECODE_CREDIT_SOL with the gate (set there): PP0 adds to each decode DP's
    # relayed credit its share of the DP's release rate times L, PP0's average time from
    # admission to readiness (the last stage's launch of the last chunk), measured at each
    # result as (pp - 1) / pp of launch-to-result after PP0's own launch
    # (_pp_lead_frac); per minute: (samples, their sum, sum of |L at admission - sample|).
    _pp_credit_sol: bool = False
    _pp_lead_frac: float = 0.0
    _pp_lead_s: Optional[float] = None
    _pp_lead_stats: Tuple[int, float, float] = (0, 0.0, 0.0)
    _decode_forecast: Dict[str, Tuple[int, int]] = {}
    # SGLANG_PP_PD_READY_ON_ROOM with the forecast (set there): PP0 tells decode at admission
    # a request the relayed credit less its forecast (decode's published room) covers.
    _pp_ready_on_room: bool = False
    _decode_credit_forecast: Dict[str, Tuple[int, int]] = {}
    _pp_ready_now_noted: int = 0
    # Per stage, each 60 s: row lives (admission to free, s) of requests freed at the
    # consensus and at a named pass, and the admission counts the line reports as deltas.
    _pp_row_lives: Tuple[List[float], List[float]] = ([], [])
    _pp_row_counts_logged: Tuple[int, int, int] = (0, 0, 0)
    _pp_release_logged_at: float = 0.0
    # Per decode DP ("ip:port" of its first rank): KV tokens and requests it can still
    # take, then the bootstrap room and tokens of each grant only that request may spend
    # (split_decode_headroom), from the last relayed DecodeHeadroomReq; admission spends
    # a DP's credit less its admitted requests no report counts yet. None until the
    # first report.
    _decode_credits: Optional[Dict[str, Tuple[int, ...]]] = None
    # PP0's first rank: sequence sum of the reports it last relayed, and per DP the
    # sequence and arrival time of the report behind each credit (logging only).
    _headroom_seq_sum: int = -1
    _decode_credit_src: Dict[str, Tuple[int, Optional[float]]] = {}
    # Logged with the early-send counts: passes in which the credit closed a decode DP
    # (in all, and per DP; set at the first report), candidates checked before their DP
    # was known, and admitted requests whose result came before decode's destinations.
    _decode_credit_holds: int = 0
    _decode_dp_holds: Optional[Dict[str, int]] = None
    _decode_unkeyed_waits: int = 0
    _pp_admit_parked: int = 0
    _pp_admit_noted: int = 0
    _pp_meta_deferred: int = 0
    _pp_meta_reserved: int = 0
    _pp_meta_skips: int = 0
    _pp_meta_bootstrap_skips: int = 0
    _pp_admit_stats_logged: float = 0.0
    # SGLANG_PP_PD_EARLY_SEND_EXTERNAL_LINKER below LANDED, with an external linker
    # (set by event_loop_pp_disagg_prefill).
    _pp_early_send_hold_loaded: bool = False
    # SGLANG_PP_PD_PREFILL_LOCAL_RELEASE_ROUNDS once event_loop_pp_disagg_prefill accepts it; 0 = off.
    _pp_local_release_rounds: int = 0
    # SGLANG_PP_PD_RELEASE_OWN_SEND once _pp_pd_init_release_own accepts it: PP0 names a bound
    # request once its own send ended; a stage still sending holds its frees behind its send.
    _pp_release_own: bool = False
    # SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT once _pp_pd_init_release_own accepts it (every stage frees a "kv" naming);
    # PP0 votes "kv" while _pp_kv_vote (the GB300 test's live switch turns it off and on).
    _pp_kv_own: bool = False
    _pp_kv_vote: bool = False
    # Admission to KV-page free, seconds, since the last row-life line.
    _pp_kv_lives: Optional[List[float]] = None
    # SGLANG_PP_PD_RELEASE_KV_AT_FORWARD in force: rid -> request whose last chunk this stage launched and whose
    # result it has not processed (the same keys on every stage at a pass), and that naming's admission-to-free lives.
    _pp_kvf: bool = False
    _pp_kvf_open: Optional[Dict[str, Req]] = None
    _pp_kvf_lives: Optional[List[float]] = None
    # SGLANG_PP_PD_RELEASE_ROW_AT_FORWARD in force, and that free's admission-to-free lives.
    _pp_rowf: bool = False
    _pp_rowf_lives: Optional[List[float]] = None
    # SGLANG_PP_PD_RELEASE_STATE_AT_SEND in force, and the admission-to-free lives of the working slots it freed.
    _pp_stas: bool = False
    _pp_stas_lives: Optional[List[float]] = None
    # The PP consensus store the stages report their ended sends in (_pp_pd_publish_ended),
    # with the release relay; None: nothing waits on a stage's sends to be named.
    _pp_se_store: Optional[PPConsensusStore] = None
    # Release relays so far (_pp_pd_relay_prefill_release_polls), the same pass on every stage.
    _pp_release_pass: int = 0
    # SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE on event_loop_pp_disagg_prefill (_wd_init): a failed
    # external load voids its request on every stage at one relayed verdict; it computes again.
    _wd_on: bool = False

    def maybe_prefetch_staging_for_batch(self: Scheduler, batch: ScheduleBatch) -> None:
        """Pre-send STAGING_REQ so decode allocates staging during GPU forward."""
        kv_mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        prefetch = getattr(kv_mgr, "_prefetch_staging_reqs", None)
        if prefetch is None:
            return
        for req in batch.reqs:
            room = getattr(req, "bootstrap_room", None)
            if room is not None and room in kv_mgr.transfer_infos:
                prefetch(room)

    def checkpoint_disagg_prefill(self: Scheduler, req: Req) -> None:
        cache = self.tree_cache
        if req.pending_bootstrap and _uses_write_through_cache(cache):
            cache.advance_unpublished_req(req)
            req.prefix_len = req.extend_end
            return

        if getattr(req, "disagg_settle_deferred", False) and hasattr(
            cache, "defer_device_frees"
        ):
            sink = getattr(req, "disagg_deferred_frees", None) or []
            with cache.defer_device_frees(sink):
                checkpoint_kv_cache(req, cache)
            req.disagg_deferred_frees = sink
            return
        checkpoint_kv_cache(req, cache)

    def release_aborted_prefill_waiting_req(self: Scheduler, req: Req) -> None:
        self.clear_pending_chunk_send(req)
        if self._pp_pd_may_have_sent(req, this_round=False):
            # A voided round's parked state may still be sent from the held main slot:
            # freed once PP0 names it. abort_request already reported it.
            if not isinstance(req.finished_reason, FINISH_ABORT):
                prepare_abort(req, "Aborted by AbortReq.")
            req.finished_output = True
            self._pp_pd_abort_inflight(req)
            self.disagg_prefill_inflight_queue.append(req)
            return
        sender = getattr(req, "disagg_kv_sender", None)
        if sender is not None and hasattr(sender, "abort"):
            sender.abort()
            # Only clear() closes the room's bootstrap record (owner) and status.
            sender.clear()
        maybe_release_metadata_buffer(req, self.req_to_metadata_buffer_idx_allocator)
        if req.kv.holds_kv or req.kv.holds_mamba:
            release_kv_cache(req, self.tree_cache, checkpoint=False)
        self._free_held_mamba(req)
        req.pending_bootstrap = False

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def resolve_waiting_queue_bootstrap(self: Scheduler) -> None:
        """Resolve bootstrap status for waiting prefill requests before admission.

        Covers the window between leaving the bootstrap queue and being admitted
        into a running batch: aborts requests whose decode peer died, and
        finalizes optimistic requests whose bootstrap completed so they skip
        the post-forward bootstrap check.
        """
        candidates = [req for req in self.waiting_queue if not is_aborted(req)]
        if not candidates:
            return
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender for req in candidates],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        failed = set()
        for req, poll in zip(candidates, polls):
            if poll == KVPoll.Failed:
                self.handle_bootstrap_failure(req)
                failed.add(req)
            elif (
                poll == KVPoll.WaitingForInput
                and req.pending_bootstrap
                and not should_force_retry(req)
            ):
                # Optimistic requests reserved a metadata buffer when popped, so
                # finalize cannot fail here; if it ever does, the request stays
                # pending and the post-forward check resolves it.
                self.disagg_prefill_bootstrap_queue.finalize_bootstrap(req)
        if failed:
            self.waiting_queue = [
                req for req in self.waiting_queue if req not in failed
            ]

    def has_bootstrapped_waiting_req(self: Scheduler) -> bool:
        return any(
            not req.pending_bootstrap and not is_aborted(req)
            for req in self.waiting_queue
        )

    @scheduler_stage_method(SCHEDULER_STAGE_GET_NEXT_BATCH)
    def get_next_disagg_prefill_batch_to_run(
        self: Scheduler,
        running_batch: ScheduleBatch,
        last_batch: Optional[ScheduleBatch],
        should_retry_storage_prefetch: bool = True,
    ) -> NextBatchPlan:
        self.process_pending_chunked_abort()
        self._process_hicache_events(
            should_retry_storage_prefetch=should_retry_storage_prefetch
        )

        # HACK (byronhsu): reset the batch_is_full flag because we never enter update_running_batch which resets it
        # Otherwise, it hangs under high concurrency
        running_batch.batch_is_full = False

        self.resolve_waiting_queue_bootstrap()

        # Skip repeated chunk processing while polling a pending batch.
        if last_batch is None or not last_batch.prefill_chunk_processed:
            self.process_prefill_chunk(
                last_batch=last_batch, running_batch=running_batch
            )
            if last_batch is not None:
                last_batch.prefill_chunk_processed = True

        prefill_plan = self.get_new_batch_prefill(running_batch)
        batch = prefill_plan.batch_to_run
        running_batch = prefill_plan.running_batch
        batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)

        if batch:
            set_schedule_time_batch(batch)

        return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

    @torch.no_grad()
    def event_loop_normal_disagg_prefill(self: Scheduler) -> None:
        """A normal scheduler loop for prefill worker in disaggregation mode."""
        while True:
            if self.gracefully_exit:
                break

            # Receive requests
            self.ingest_requests()
            if self._engine_paused:
                self._record_scheduler_state_for_paused_engine()
                continue
            self.waiting_queue.extend(
                self.disagg_prefill_bootstrap_queue.pop_bootstrapped()
            )

            # Get the next batch to run
            plan = self.get_next_disagg_prefill_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            batch = self.ngram_embedding_manager.prepare_for_forward(
                batch, chunked_req=self.chunked_req
            )
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                if self.enable_staging:
                    self.maybe_prefetch_staging_for_batch(batch)
                result = self.run_batch(batch)
                if _K31_L3_WALK:
                    self.tree_cache.k31_l3_walk_tick()
                self.process_batch_result(batch, result)
            else:
                self._sched_idled = True
                self.on_idle()

            self.process_disagg_prefill_inflight_queue()

            # Update last_batch
            self.last_batch = batch

    def _is_continuous_input_polling_enabled(self: Scheduler) -> bool:
        """Check support once on entry to the prefill overlap loop."""
        if not envs.SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING.get():
            return False
        parallel = get_parallel()
        enabled = (
            parallel.attn_dp_size == 1
            and parallel.attn_cp_size == 1
            and self.spec_algorithm.is_none()
            and self.is_generation
            and self.dllm_config is None
        )
        if not enabled:
            logger.warning(
                "Continuous prefill input polling requires attention DP=CP=1 and "
                "non-speculative autoregressive generation; using the regular overlap loop."
            )
        return enabled

    def _war_barrier_is_coarse(self: Scheduler) -> bool:
        # Same condition as Scheduler._apply_war_barrier's whole-forward fallback.
        if not self._war_barrier_enabled:
            return False
        ev = self.model_worker.last_shared_read_runner.shared_read_done_event
        return ev is None or envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get()

    def _yield_gil_if_needed(self: Scheduler) -> None:
        if self.tp_size == 1:
            # No collective parks this thread at TP=1. A bounded sleep lets
            # bootstrap, transfer and cache workers reacquire the GIL.
            time.sleep(PREFILL_INPUT_POLL_INTERVAL_S)

    @torch.no_grad()
    def event_loop_overlap_disagg_prefill(self: Scheduler) -> None:
        """Run intake while pending copies finish, keeping at most two forwards.

        A deferred pause stops preparation until the current result wait finishes.
        Shutdown stops new launches; a wait finishes through the blocking handler.
        After a failed preparation, only new input or bootstrap arrivals retry
        during the wait; other readiness is checked after a result finishes.
        """
        self.enable_continuous_input_polling = (
            self._is_continuous_input_polling_enabled()
        )
        self.result_queue = deque()
        batch_result_completion_status = torch.empty(1, dtype=torch.int32, device="cpu")
        # True when intake repeats while the oldest batch result is unfinished.
        waiting_for_batch_result = False
        # Avoid retrying failed batch preparation after every copy poll.
        skip_batch_creation = False
        # Keep the newer forward's sampling context across unfinished-result passes.
        batch = None
        batch_result = None
        war_barrier_pending = False

        while True:
            if self.gracefully_exit:
                break

            # Stop dispatching at pause requests while waiting for a batch result.
            received_inputs = self.ingest_requests(
                stop_at_pause=waiting_for_batch_result
            )
            if self._engine_paused:
                self._record_scheduler_state_for_paused_engine()
                self._yield_gil_if_needed()
                continue
            bootstrapped_reqs = self.disagg_prefill_bootstrap_queue.pop_bootstrapped()
            self.waiting_queue.extend(bootstrapped_reqs)
            # Resume batch creation on completion, new/ready requests, or an idle step.
            if not waiting_for_batch_result or received_inputs or bootstrapped_reqs:
                skip_batch_creation = False

            # Keep at most two batches in flight.
            if (
                len(self.result_queue) < 2
                and not self.gracefully_exit
                and not self._deferred_input_requests
                and not skip_batch_creation
            ):
                # Get the next batch to run
                plan = self.get_next_disagg_prefill_batch_to_run(
                    running_batch=self.running_batch,
                    last_batch=self.last_batch,
                    # Storage retry deadlines count scheduling steps, not copy polls.
                    should_retry_storage_prefetch=not waiting_for_batch_result,
                )
                self.running_batch = plan.running_batch
                batch = plan.batch_to_run
                batch = self.ngram_embedding_manager.prepare_for_forward(
                    batch, chunked_req=self.chunked_req
                )
                self.cur_batch_for_debug = batch
                # Skip batch creation next round to avoid repeated preparation failures.
                skip_batch_creation = batch is None

                # Launch the current batch
                if batch:
                    if self.enable_staging:
                        self.maybe_prefetch_staging_for_batch(batch)
                    batch_result = self.run_batch(batch)
                    if _K31_L3_WALK:
                        self.tree_cache.k31_l3_walk_tick()
                    if self._war_barrier_is_coarse():
                        # Defer a whole-forward barrier past result processing: it and
                        # the inflight queue mutate no request in this forward (a
                        # continuing chunked one is only read).
                        war_barrier_pending = True
                    else:
                        self._apply_war_barrier()
                    self.result_queue.append((batch.copy(), batch_result))
                else:
                    batch_result = None

            if self.last_batch:
                if self.enable_continuous_input_polling:
                    # Resume intake until the oldest result is ready on all TP ranks.
                    oldest_batch_result = self.result_queue[0][1]
                    if (
                        not self.gracefully_exit
                        and not self.is_disagg_prefill_batch_result_ready(
                            oldest_batch_result, batch_result_completion_status
                        )
                    ):
                        waiting_for_batch_result = True
                        if war_barrier_pending:
                            self._apply_war_barrier()
                            war_barrier_pending = False
                        self._yield_gil_if_needed()
                        continue
                # Process the oldest batch result.
                oldest_batch, oldest_batch_result = self.result_queue.popleft()
                self.process_batch_result(oldest_batch, oldest_batch_result)
            elif batch is None:
                # When the server is idle, do self-check and re-init some states
                self.on_idle()

            self.process_disagg_prefill_inflight_queue()

            if war_barrier_pending:
                self._apply_war_barrier()
                war_barrier_pending = False

            # Run sample of the current batch
            # It depends on the result of the last batch (e.g., grammar), so we run it after the last batch is processed.
            self.launch_batch_sample_if_needed(batch_result, batch)

            # Update last_batch and scheduler status
            self._sched_idled = batch is None
            self.last_batch = batch
            waiting_for_batch_result = False

    def is_disagg_prefill_batch_result_ready(
        self: Scheduler,
        batch_result: GenerationBatchResult,
        batch_result_completion_status: torch.Tensor,
    ) -> bool:
        # 0: sampling/copy has not been submitted, so polling cannot make progress.
        state = 0
        if (
            batch_result.copy_done is not None
            and batch_result.delay_sample_func is None
        ):
            # 1: copy unfinished; 2: copy finished locally.
            state = 2 if batch_result.copy_done.query() else 1
        if self.tp_size > 1:
            batch_result_completion_status.fill_(state)
            torch.distributed.all_reduce(
                batch_result_completion_status,
                op=torch.distributed.ReduceOp.MIN,
                group=self.tp_cpu_group,
            )
            state = batch_result_completion_status.item()
        if state == 0:
            # Every rank must submit delayed sampling before entering this wait.
            raise RuntimeError("Prefill result copy must be submitted before polling")
        return state == 2

    def process_batch_result_disagg_prefill(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ) -> None:
        """
        Transfer kv for prefill completed requests and add it into disagg_prefill_inflight_queue
        Adapted from process_batch_result_prefill
        """
        (
            logits_output,
            next_token_ids,
            extend_input_len_per_req,
            extend_logprob_start_len_per_req,
            copy_done,
        ) = (
            result.logits_output,
            result.next_token_ids,
            result.extend_input_len_per_req,
            result.extend_logprob_start_len_per_req,
            result.copy_done,
        )

        if copy_done is not None:
            copy_done.synchronize()
        auxiliary_output_starts = (
            self.batch_result_processor.snapshot_auxiliary_output_starts(batch, result)
        )
        auxiliary_output = result.auxiliary_host_output
        if result.routed_experts_output is not None:
            result.routed_experts_output.finalize()
            result.routed_experts_output = None
        if result.indexer_topk_output is not None:
            result.indexer_topk_output.finalize()
            result.indexer_topk_output = None

        logprob_pt = 0
        aborted_reqs: List[Req] = []
        assert batch.spec_info is result.next_draft_input
        draft_input = result.next_draft_input
        draft_hidden_states_cpu = None
        draft_dsa_topk_indices_cpu = None
        if self.spec_algorithm.is_eagle() and draft_input is not None:
            draft_hidden_states_cpu = draft_input.hidden_states.to(
                "cpu", non_blocking=False
            )
            if batch.spec_info.dsa_topk_indices is not None:
                draft_dsa_topk_indices_cpu = batch.spec_info.dsa_topk_indices.to(
                    "cpu", non_blocking=False
                )
        # Transfer kv for prefill completed requests and add it into disagg_prefill_inflight_queue
        next_token_ids = result.next_token_ids.tolist()
        self.batch_result_processor.move_logprobs_to_cpu(
            batch=batch,
            logits_output=logits_output,
        )
        if logits_output is not None and logits_output.sampling_mask_output is not None:
            self.batch_result_processor.materialize_sampling_mask_output(
                batch.reqs, logits_output
            )

        def advance_logprob_pt(i: int, req: Req) -> None:
            nonlocal logprob_pt
            if not req.return_logprob or extend_input_len_per_req is None:
                return
            extend_logprob_start_len = extend_logprob_start_len_per_req[i]
            extend_input_len = extend_input_len_per_req[i]
            if extend_logprob_start_len < extend_input_len:
                logprob_pt += extend_input_len - extend_logprob_start_len

        for i, (req, next_token_id) in enumerate(
            zip(batch.reqs, next_token_ids, strict=True)
        ):
            if req.inflight_middle_chunks <= 0:
                req.time_stats.set_prefill_finished_time()

                # Its KV never landed: abort instead of sending it to decode.
                if req.discard_output_reason is not None:
                    req.to_finish = req.discard_output_reason
                if is_aborted(req):
                    self._abort_at_result(req, aborted_reqs)
                    advance_logprob_pt(i, req)
                    continue

                # Test hook: exercise the release/requeue retry path.
                if req.pending_bootstrap and should_force_retry(req):
                    self.optimistic_release_and_requeue(req)
                    advance_logprob_pt(i, req)
                    continue

                sampling_mask_finish_reason = None
                if req.return_sampling_mask:
                    assert logits_output is not None
                    statuses = logits_output.next_token_sampling_mask_status
                    status = None if statuses is None else statuses[i]
                    sampling_mask_finish_reason = (
                        self.batch_result_processor.get_sampling_mask_finish_reason(
                            status=status
                        )
                    )
                if sampling_mask_finish_reason is not None:
                    req.to_finish = sampling_mask_finish_reason
                    req.time_stats.trace_ctx.abort(
                        abort_info={"reason": sampling_mask_finish_reason.message}
                    )
                    self._abort_at_result(req, aborted_reqs)
                    advance_logprob_pt(i, req)
                    continue

                req.output_ids.append(next_token_id)
                if req.grammar is not None:
                    try:
                        req.grammar.accept_token(next_token_id)
                    except ValueError as e:
                        error_message = f"Grammar accept_token failed for req {req.rid} with token {next_token_id}: {e}"
                        prepare_abort(
                            req,
                            error_message,
                            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                        )
                    req.grammar.finished = req.finished()
                    if is_aborted(req):
                        self._abort_at_result(req, aborted_reqs)
                        advance_logprob_pt(i, req)
                        continue

                if self._pp_credit_sol:
                    self._pp_pd_note_lead(req)
                if req.wd_pending:
                    # Inserted at the PP-wide load verdict (_wd_apply), if it holds.
                    req.wd_checkpoint_due = True
                else:
                    self.checkpoint_disagg_prefill(req)
                self.disagg_prefill_inflight_queue.append(req)
                if self.spec_algorithm.is_eagle() and draft_input is not None:
                    req.output_topk_p = draft_input.topk_p[i]
                    req.output_topk_index = draft_input.topk_index[i]
                    req.hidden_states_tensor = draft_hidden_states_cpu[i].clone()
                    if draft_dsa_topk_indices_cpu is not None:
                        req.output_dsa_topk_indices = draft_dsa_topk_indices_cpu[
                            i
                        ].clone()
                    else:
                        req.output_dsa_topk_indices = None
                else:
                    req.hidden_states_tensor = None
                    req.output_dsa_topk_indices = None
                if req.return_logprob:
                    assert extend_logprob_start_len_per_req is not None
                    assert extend_input_len_per_req is not None
                    extend_logprob_start_len = extend_logprob_start_len_per_req[i]
                    extend_input_len = extend_input_len_per_req[i]
                    num_input_logprobs = extend_input_len - extend_logprob_start_len
                    self.batch_result_processor.logprob_result_processor.add_logprob_return_values(
                        i,
                        req,
                        logprob_pt,
                        next_token_ids,
                        num_input_logprobs,
                        logits_output,
                    )
                    logprob_pt += num_input_logprobs
                if req.return_sampling_mask:
                    self.batch_result_processor.add_sampling_mask_return_values(
                        i, req, logits_output
                    )
                if (
                    get_disagg().disaggregation_decode_allocation_policy
                    == "prefill_complete"
                    # A void round computes again: decode allocates for the next one.
                    and not req.wd_taint
                ):
                    req.disagg_kv_sender.mark_prefill_complete()
                if not req.pending_bootstrap:
                    self.send_kv_chunk(req, last_chunk=True)
                else:
                    # Sent from the inflight queue once decode allocates; this
                    # stage's token may be a PD local-result placeholder.
                    req.disagg_aux_placeholder = self._pp_pd_local_placeholder
                    req.disagg_admit_stash = None
                    req.disagg_admit_resulted = True
                    req.disagg_parked_at = time.perf_counter()
                    self._pp_admit_parked += 1
                req.time_stats.set_prefill_transfer_queue_entry_time()

            else:
                # being chunked reqs' prefill is not finished
                req.inflight_middle_chunks -= 1

                # Still chunking iff its next chunk was launched: either it is
                # still self.chunked_req, or its final chunk (extend_end
                # reaching the end of the input) is in flight. A yielded req
                # is neither, so do its deferred release here.
                still_chunking = self.chunked_req is req or (
                    req.extend_end is not None
                    and req.extend_end >= len(req.origin_input_ids)
                )
                # Abort is terminal. Do not requeue an aborted optimistic
                # request merely because bootstrap is still pending.
                if is_aborted(req):
                    if not still_chunking:
                        self._abort_at_result(req, aborted_reqs)
                    advance_logprob_pt(i, req)
                    req.time_stats.set_last_chunked_prefill_finish_time()
                    continue

                if req.pending_bootstrap and not still_chunking:
                    self.optimistic_release_and_requeue(req)
                    advance_logprob_pt(i, req)
                    req.time_stats.set_last_chunked_prefill_finish_time()
                    continue

                if req.return_logprob:
                    extend_logprob_start_len = extend_logprob_start_len_per_req[i]
                    extend_input_len = extend_input_len_per_req[i]
                    if extend_logprob_start_len < extend_input_len:
                        num_input_logprobs = extend_input_len - extend_logprob_start_len
                        self.batch_result_processor.logprob_result_processor.add_input_logprob_return_values(
                            i,
                            req,
                            logits_output,
                            logprob_pt,
                            num_input_logprobs,
                            last_prefill_chunk=False,
                        )
                        logprob_pt += num_input_logprobs

                # In non-overlap-mode, KV is sent in process_prefill_chunk
                # Only send when req's sender is initialized
                if self.enable_overlap and not req.pending_bootstrap:
                    assert req.metadata_buffer_index >= 0, (
                        f"Req {req.rid} does not have metadata buffer allocated"
                    )
                    self.send_kv_chunk(req, last_chunk=False, end_idx=req.tmp_end_idx)
                req.time_stats.set_last_chunked_prefill_finish_time()

        if auxiliary_output is not None:
            self.batch_result_processor.consume_auxiliary_output(
                batch,
                auxiliary_output,
                auxiliary_output_starts,
            )

        if aborted_reqs:
            self.output_streamer.stream_output(
                aborted_reqs,
                any(req.return_logprob for req in aborted_reqs),
            )

        can_run_cuda_graph = result.can_run_cuda_graph
        self.metrics_reporter.report_prefill_stats(
            batch=batch,
            prefill_stats=batch.prefill_stats,
            can_run_cuda_graph=can_run_cuda_graph,
            dp_cooperation_info=batch.dp_cooperation_info,
        )
        self.maybe_send_health_check_signal()

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_QUEUE)
    def process_disagg_prefill_inflight_queue(
        self: Scheduler,
        rids_to_check: Optional[List[str]] = None,
        pp_consensus_polls: Optional[List[int]] = None,
    ) -> List[Req]:
        """
        Poll the requests in the middle of transfer. If done, return the request.
        rids_to_check: For PP, on rank > 0, check the rids from the previous rank has consensus with the current rank.
        pp_consensus_polls: For PP, PP0's polls over every stage, in queue order.
        """
        # A dead mooncake worker stops the instance (its rooms' jobs are never counted done).
        queue = getattr(self, "disagg_prefill_bootstrap_queue", None)
        kv_manager = getattr(queue, "kv_manager", None)
        failure = getattr(kv_manager, "worker_failure", None)
        if failure is not None:
            raise RuntimeError(f"The prefill instance stops: {failure}")
        if len(self.disagg_prefill_inflight_queue) == 0:
            return []

        done_reqs = []

        if pp_consensus_polls is not None:
            polls = pp_consensus_polls
        else:
            polls = poll_and_all_reduce_attn_cp_tp_group(
                [req.disagg_kv_sender for req in self.disagg_prefill_inflight_queue],
                self.attn_cp_cpu_group,
                self.attn_tp_cpu_group,
            )
        if _INFLIGHT_DIAG_REQUESTED.is_set():
            _INFLIGHT_DIAG_REQUESTED.clear()
            self._log_inflight_diag(polls)

        undone_reqs: List[Req] = []
        retired: List[Req] = []
        # Check .poll() for the reqs in disagg_prefill_inflight_queue. If Success, respond to the client and remove it from the queue
        for req, poll in zip(self.disagg_prefill_inflight_queue, polls):
            if rids_to_check is not None:
                if req.rid not in rids_to_check:
                    undone_reqs.append(req)
                    continue

                # In PP mode, the previous rank may have reached a terminal
                # state (Success/Failed) while this rank's local poll is still
                # in a transient state due to clock skew or propagation delay.
                # Treat non-terminal states as undone instead of crashing.
                if poll not in (
                    KVPoll.Success,
                    KVPoll.Failed,
                ):
                    logger.warning_once(
                        f"PP rank {get_parallel().pp_rank}: unexpected poll state {poll} for rid {req.rid} "
                        f"from consensus; treating as undone",
                    )
                    undone_reqs.append(req)
                    continue

            if getattr(req, "disagg_abort_due", False):
                # Aborted after a send: retired once PP0 names it. Without the store
                # nothing is named and the consensus retires it (its abort comes then).
                if self._pp_se_store is None and poll in (KVPoll.Success, KVPoll.Failed):
                    retired.append(req)
                else:
                    undone_reqs.append(req)
                continue

            if req.pending_bootstrap:
                # Parked: prefill finished before bootstrap completed.
                # A send on arrival already posted this stage's last chunk.
                sent = getattr(req, "disagg_sent_on_arrival", False)
                if self.handle_pending_bootstrap(req, poll):
                    if not sent:
                        self.send_kv_chunk(req, last_chunk=True)
                    undone_reqs.append(req)
                elif (
                    poll == KVPoll.Bootstrapping
                    and get_disagg().disaggregation_decode_allocation_policy
                    != "prefill_complete"
                    and self.req_to_token_pool.available_size() == 0
                    and (
                        self.waiting_queue
                        or (
                            self.disagg_prefill_bootstrap_queue.queue
                            and self.req_to_metadata_buffer_idx_allocator.available_size()
                            == 0
                        )
                    )
                ):
                    # Decode may have admitted different requests. Yield one
                    # slot so they can prefill, including peers still waiting
                    # for a metadata buffer in the bootstrap queue.
                    self.optimistic_release_and_requeue(req)
                elif poll != KVPoll.Failed or getattr(req, "disagg_abort_due", False):
                    undone_reqs.append(req)
                continue

            if poll in [KVPoll.WaitingForInput, KVPoll.Transferring]:
                # todo: set Transferring correctly in backend
                undone_reqs.append(req)
            elif poll == KVPoll.Success:  # transfer done
                if req.return_routed_experts:
                    self.batch_result_processor._maybe_collect_routed_experts(req)
                if not isinstance(req.finished_reason, FINISH_ABORT):
                    req.finished_reason = FINISH_LENGTH(length=0)
                # unlock the tree, unless _pp_pd_release_named already did
                if not getattr(req, "disagg_locally_released", False):
                    self._apply_deferred_frees(req)
                    release_kv_cache(req, self.tree_cache, checkpoint=True)
                    self._pp_note_row_life(req, named=False)
                self._free_held_mamba(req)
                self.tree_cache.finish(
                    req.cache_request_handle, CacheRequestOutcome.SUCCESS
                )
                # FIXME: clean up req's data in transfer engine
                req.disagg_kv_sender.clear()
                done_reqs.append(req)
                req.time_stats.set_prefill_kv_transfer_finish_time()
            elif poll == KVPoll.Failed:
                if self._pp_pd_may_have_sent(req, this_round=True):
                    # Another stage's failure or PP0's timeout: a job of it may still
                    # read here. Concluded now, freed once PP0 names it.
                    self._pp_pd_conclude_failed(req, "transfer")
                    self._pp_pd_abort_inflight(req)
                    undone_reqs.append(req)
                    continue
                self._apply_deferred_frees(req)
                self.handle_inflight_transfer_failure(req)
                done_reqs.append(req)
            else:
                raise RuntimeError(
                    f"Unexpected poll state {poll} for req {req.rid} in inflight queue"
                )

        for req in done_reqs:
            req.time_stats.set_completion_time()

        for req in done_reqs:
            if isinstance(req.finished_reason, FINISH_ABORT):
                continue
            if req.bootstrap_host == FAKE_BOOTSTRAP_HOST:
                continue
            kv_mgr = getattr(req.disagg_kv_sender, "kv_mgr", None)
            if kv_mgr and getattr(kv_mgr, "is_dummy_cp_rank", False):
                continue
            metrics = req.time_stats.compute_and_observe_kv_transfer_metrics(
                req.disagg_kv_sender.get_transfer_metric()
            )
            if metrics:
                # Update last-value for REST API
                if "latency_ms" in metrics:
                    self.metrics_reporter.kv_transfer_latency_ms = metrics["latency_ms"]
                if "speed_gb_s" in metrics:
                    self.metrics_reporter.kv_transfer_speed_gb_s = metrics["speed_gb_s"]

        # Stream requests which have finished transfer
        self.output_streamer.stream_output(
            done_reqs,
            any(req.return_logprob for req in done_reqs),
            None,
        )
        for req in done_reqs:
            req: Req

            self._pp_pd_forget_se(req)
            maybe_release_metadata_buffer(
                req, self.req_to_metadata_buffer_idx_allocator
            )

        self.disagg_prefill_inflight_queue = undone_reqs
        if retired:
            self._pp_pd_retire_aborted(retired)

        return done_reqs

    def handle_inflight_transfer_failure(
        self: Scheduler, req: Req
    ) -> Optional[Exception]:
        """Conclude an inflight request whose KV transfer failed."""
        error_message = (
            f"Prefill transfer failed for request rank={get_parallel().tp_rank} "
            f"{req.rid=} {req.bootstrap_room=}"
        )
        exc: Optional[Exception] = None
        try:
            req.disagg_kv_sender.failure_exception()
        except Exception as e:
            exc = e
            error_message += f" with exception {e}"
        # Mute error message for propagated exceptions to avoid duplicate logging
        if getattr(exc, "is_from_another_rank", False):
            logger.debug(error_message)
        else:
            logger.warning(error_message)
        req.time_stats.trace_ctx.abort(abort_info={"reason": error_message})
        if req.finished_reason is None:
            req.finished_reason = FINISH_LENGTH(length=0)
        # unlock the tree; a local release already did, with the same checkpoint, once the send ended
        if not getattr(req, "disagg_locally_released", False):
            release_kv_cache(req, self.tree_cache, checkpoint=True)
        else:
            self._pp_local_release_stats["consensus_failed"] += 1
        self._free_held_mamba(req)
        self._release_aborted_request(req)
        if not isinstance(req.finished_reason, FINISH_ABORT):
            prepare_abort(
                req, error_message, status_code=HTTPStatus.INTERNAL_SERVER_ERROR
            )
        if self.metrics_reporter.enable_metrics:
            self.metrics_collector.increment_transfer_failed_reqs()
        return exc

    def clear_pending_chunk_send(self: Scheduler, req: Req) -> None:
        """Drop `req` from the sent-but-unconcluded chunk set.

        Every path that retires a request without a `last_chunk=True` send must
        call this: a stale entry holds the unified-memory compaction gate closed
        for the process lifetime.
        """
        self.disagg_prefill_pending_chunk_rids.discard(req.rid)

    def _retire_aborted_prefill_result(self: Scheduler, req: Req) -> bool:
        """Release an aborted request when its last prefill result is safe."""
        self._apply_deferred_frees(req)
        self.clear_pending_chunk_send(req)
        sender = req.disagg_kv_sender
        if req.disagg_fail_pass is not None:
            # Ended outside its result (_pp_pd_abort_inflight): the cleanup a failure
            # did at once (clear, its failure record) waited for the naming.
            try:
                sender.failure_exception()
            except KVTransferError:
                pass
        if hasattr(sender, "forget_sends"):
            sender.forget_sends()
        owns_resources = (
            req.kv.holds_kv
            or req.kv.holds_mamba
            or req.metadata_buffer_index >= 0
            or req.disagg_held_mamba is not None
        )
        if not owns_resources:
            # A bootstrap failure or earlier abort already retired it.
            return False

        if not req.disagg_abort_sent:
            self._abort_sender(req)

        if req.to_finish is not None and not req.finished():
            req.update_finish_state()
        maybe_release_metadata_buffer(req, self.req_to_metadata_buffer_idx_allocator)
        req.pending_bootstrap = False
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
        if req.kv.holds_kv or req.kv.holds_mamba:
            release_kv_cache(req, self.tree_cache, checkpoint=False)
        self._free_held_mamba(req)
        return True

    def _abort_sender(self: Scheduler, req: Req) -> None:
        sender = req.disagg_kv_sender
        if sender is not None:
            try:
                sender.abort()
            except Exception:
                # Transport notification is best effort; local ownership must
                # still be released or the next idle invariant check will fail.
                logger.exception("Failed to notify KV sender of abort for %s", req.rid)
        req.disagg_abort_sent = True

    def handle_bootstrap_failure(self: Scheduler, req: Req) -> None:
        self.clear_pending_chunk_send(req)
        self._pp_pd_forget_se(req)
        error_message = (
            f"Prefill bootstrap failed for request rank={get_parallel().tp_rank} "
            f"{req.rid=} {req.bootstrap_room=}"
        )
        is_propagated = False
        try:
            req.disagg_kv_sender.failure_exception()
        except Exception as e:
            error_message += f" with exception {e}"
            is_propagated = getattr(e, "is_from_another_rank", False)
        # Mute error message for propagated exceptions to avoid duplicate logging
        if is_propagated:
            logger.debug(error_message)
        else:
            logger.warning(error_message)
        req.time_stats.trace_ctx.abort(abort_info={"reason": error_message})
        # A parked request's load verdict may have inserted it with its frees held.
        self._apply_deferred_frees(req)
        if req.kv.holds_kv or req.kv.holds_mamba:
            release_kv_cache(req, self.tree_cache, checkpoint=False)
        self._free_held_mamba(req)
        maybe_release_metadata_buffer(req, self.req_to_metadata_buffer_idx_allocator)
        req.pending_bootstrap = False
        prepare_abort(req, error_message, status_code=HTTPStatus.INTERNAL_SERVER_ERROR)
        self.output_streamer.stream_output([req], req.return_logprob)
        if self.metrics_reporter.enable_metrics:
            self.metrics_collector.increment_bootstrap_failed_reqs()
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)

    def handle_pending_bootstrap(self: Scheduler, req: Req, poll: KVPoll) -> bool:
        """Return True when bootstrap is finalized and KV transfer can proceed."""
        if poll == KVPoll.Failed:
            if self._pp_pd_may_have_sent(req, this_round=self._pp_pd_send_on_arrival):
                # A stage may have sent it on arrival: concluded now, freed once PP0
                # names it (it stays in the inflight queue).
                self._pp_pd_conclude_failed(req, "bootstrap")
                self._pp_pd_abort_inflight(req)
            else:
                self.handle_bootstrap_failure(req)
            return False
        elif poll == KVPoll.Bootstrapping:
            return False
        elif poll == KVPoll.WaitingForInput or (
            # Every stage sent on arrival before the consensus saw them all waiting.
            self._pp_pd_send_on_arrival
            and poll in (KVPoll.Transferring, KVPoll.Success)
        ):
            if should_force_retry(req):  # test hook
                return False
            # Metadata buffer was allocated in pop_bootstrapped before
            # the request entered the waiting queue, so finalize should not fail.
            assert self.disagg_prefill_bootstrap_queue.finalize_bootstrap(req)
            if self._pp_pd_send_on_arrival:
                self.publish_parked(req)
            elif req.wd_pending:
                req.wd_checkpoint_due = True  # At the load verdict (_wd_apply).
            else:
                self.checkpoint_disagg_prefill(req)
            return True
        else:
            raise RuntimeError(
                f"Unexpected poll state {poll} for req {req.rid} in handle_pending_bootstrap"
            )

    def send_parked_on_arrival(self: Scheduler) -> None:
        """prefill_complete under PP: this stage sends a parked request's KV as soon
        as decode's destinations reach it, not when the relayed consensus does.
        Transport only: bootstrap-done, the tree insert, failure and release follow
        the consensus, so nothing the stages decide on depends on this poll."""
        parked = [
            req
            for req in self.disagg_prefill_inflight_queue
            if req.pending_bootstrap and not getattr(req, "disagg_sent_on_arrival", False)
        ]
        launched = []
        if self._pp_pd_launched_on_arrival:
            launched = [
                req
                for req in self.disagg_prefill_bootstrap_queue.admit_unbound
                if req.disagg_admit_stash is not None
                and not getattr(req, "disagg_sent_on_arrival", False)
                and not is_aborted(req)
            ]
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender for req in parked + launched],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        for req, poll in zip(parked, polls):
            if poll != KVPoll.WaitingForInput or should_force_retry(req):
                continue
            assert self.disagg_prefill_bootstrap_queue.bind_destinations(req)
            req.disagg_sent_on_arrival = True
            self.send_kv_chunk(req, last_chunk=True)
        if launched:
            self._pp_pd_send_launched_on_arrival(launched, polls[len(parked) :])

    def _pp_pd_send_launched_on_arrival(
        self: Scheduler, launched: List[Req], polls: List[int]
    ) -> None:
        """SGLANG_PP_PD_SEND_LAUNCHED_ON_ARRIVAL: a launched last chunk whose destinations
        reached this stage goes to the early-send queue now, sent once its forward (and
        on the last stage its token's D2H) completed. Transport only, as for a parked
        request: the early-sent set, release and failure still follow the relayed
        binding and consensus (_pp_pd_send_bound, handle_pending_bootstrap)."""
        queue = self.disagg_prefill_bootstrap_queue
        pending = self.disagg_prefill_early_send_pending
        added = False
        for req, poll in zip(launched, polls):
            if poll != KVPoll.WaitingForInput or should_force_retry(req):
                continue
            if not queue.bind_destinations(req):
                continue  # (no metadata buffer here yet: the relayed binding sends it)
            req.disagg_sent_on_arrival = True
            forward_iter, ready, first_tokens, i = req.disagg_admit_stash
            req.disagg_admit_stash = None
            pos = len(pending)
            while pos > 0 and pending[pos - 1][0] > forward_iter:
                pos -= 1
            pending.insert(pos, (forward_iter, ready, first_tokens, [(i, req)]))
            added = True
        if added:
            self._pp_pd_flush_early_sends()

    def publish_parked(self: Scheduler, req: Req) -> None:
        """Insert a parked request into the tree at the relayed consensus, on every
        stage alike: a stage-local insert changes that stage's later prefix matches,
        evictions and pool sizes alone, and the stages build different batches."""
        if req.wd_pending:
            req.wd_checkpoint_due = True  # At the load verdict (_wd_apply).
            return
        self._checkpoint_frees_held(req)

    def _checkpoint_frees_held(self: Scheduler, req: Req) -> None:
        """Insert req, its device frees held until its release. Any insert after the
        result does this on every stage alike, whether or not this stage has sent:
        a stage that has may still be reading the pages the insert dedups."""
        sink = getattr(req, "disagg_deferred_frees", None) or []
        with self.tree_cache.defer_device_frees(sink):
            checkpoint_kv_cache(req, self.tree_cache)
        req.disagg_deferred_frees = sink

    def check_bootstrap(self: Scheduler, req: Req) -> bool:
        """Check bootstrap status for an optimistic prefilled request.
        Returns True if bootstrap is finished."""
        if not req.pending_bootstrap:
            return True
        if get_parallel().pp_size > 1:
            # A stage-local poll can diverge across stages; the relayed inflight
            # consensus resolves the request after its last chunk.
            return False
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        return self.handle_pending_bootstrap(req, polls[0])

    def process_prefill_chunk(
        self: Scheduler,
        last_batch: Optional[ScheduleBatch],
        running_batch: ScheduleBatch,
    ) -> None:
        reqs_to_exclude = set()
        if (req := self.chunked_req) is not None:
            reqs_to_exclude.add(req)
            # #44823 (gated): a parked chunk (add_chunked_req found no budget)
            # leaves extend_end at prefix_len: it computed no new KV to
            # checkpoint or send.
            computed = (
                not park_chunked_prefill_enabled() or req.extend_end > req.prefix_len
            )
            if computed:
                self.checkpoint_disagg_prefill(req)

            if not self.check_bootstrap(req):
                if is_aborted(req):
                    # bootstrap failed
                    self.chunked_req = None
                elif (
                    get_disagg().disaggregation_decode_allocation_policy
                    != "prefill_complete"
                    and self.has_bootstrapped_waiting_req()
                ):
                    # optimistic request yields to waiting requests
                    self.chunked_req = None
                    # Retract may drain every result, leaving no handler to requeue.
                    if not self.enable_overlap or req.inflight_middle_chunks == 0:
                        self.optimistic_release_and_requeue(req)
                # else: still bootstrapping, keep computing without sending
            elif computed and self.enable_overlap:
                # Delay KV transfer to process_batch_result_disagg_prefill when overlap is enabled to ensure results are resolved
                req.tmp_end_idx = min(
                    req.extend_end,
                    len(req.origin_input_ids),
                )
            elif computed:
                self.send_kv_chunk(req)

            if self.chunked_req is not None:
                running_batch.batch_is_full = False

        if last_batch and last_batch.forward_mode.is_extend():
            if last_batch.chunked_req:
                # In the context pipeline parallelism, after the last chunk, the current microbatch still track outdated chunked_req.
                # We need to discard it.
                reqs_to_exclude.add(last_batch.chunked_req)

            last_bs = last_batch.batch_size()
            last_batch.filter_batch(reqs_to_exclude=list(reqs_to_exclude))
            if last_batch.batch_size() < last_bs:
                running_batch.batch_is_full = False

    def maybe_send_cached_prefix_chunk(
        self: Scheduler, req: Req, allow_send: bool = True
    ) -> None:
        if not envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.get():
            return

        # Staging sends into positional grid slots, so the early-send boundary
        # must stay stable across the request's batches: snapshot the at-rest
        # prefix on the first batch. Non-staging reads the live prefix.
        if self.enable_staging and req.early_send_prefix_end is None:
            req.early_send_prefix_end = max(0, req.prefix_len - req.host_hit_length)

        # allow_send=False: a HiCache load-back from this build may still be writing
        # pages matched as device prefix; the post-forward send covers them (#44070).
        if req.pending_bootstrap or not allow_send:
            return

        # Device-resident prefix only; page-aligned so start_send_idx stays exact.
        cached_end = (
            req.early_send_prefix_end
            if self.enable_staging
            else req.prefix_len - req.host_hit_length
        )
        if cached_end <= req.start_send_idx:
            return
        if cached_end % self.token_to_kv_pool_allocator.page_size != 0:
            # DCP radix hits can end on a logical cache-page boundary that is
            # not a complete physical DCP page. The regular final send covers
            # the full range; only skip this optional early-send optimization.
            return
        # Early-send issues the KV read before this step's forward is enqueued,
        # but under overlap scheduling the PRIOR step's prefill forward may still
        # be writing these prefix pages on forward_stream. Record a completion
        # event now so the transfer worker can wait on those writes before the
        # RDMA read, instead of racing them.
        if self.enable_overlap:
            ev = torch.cuda.Event()
            ev.record(self.forward_stream)
            req.disagg_kv_sender._early_send_wait_event = ev
        self.send_kv_chunk(req, last_chunk=False, end_idx=cached_end)

    def _pp_fence_init(self: Scheduler) -> bool:
        """SGLANG_PP_PD_FENCE_TRANSFER_READS, read once by the PP PD prefill loop (off: nothing changes)."""
        self._pp_fence_reads = pp_fence_transfer_reads_enabled()
        self._pp_fence_log_at = time.monotonic()
        if self._pp_fence_reads:
            backend = get_disagg().disaggregation_transfer_backend
            logger.info(
                "PP PD prefill: every KV transfer read waits for the forward that wrote its rows "
                "(%s=1, transfer backend %s).",
                _PP_FENCE_WORD,
                backend,
            )
            if backend not in ("mooncake", "mori"):
                logger.warning(
                    "%s: the %s transfer backend does not wait on a chunk's event; the fence does not apply.",
                    _PP_FENCE_WORD,
                    backend,
                )
        return self._pp_fence_reads

    def _pp_fence_stamp(self: Scheduler, batch: ScheduleBatch, event) -> None:
        """SGLANG_PP_PD_FENCE_TRANSFER_READS: EVENT (recorded on the forward stream after the forward of BATCH was
        enqueued) is what every later KV read of these requests' rows waits on; a request's next launch restamps it."""
        for req in batch.reqs:
            req.disagg_forward_event = event
        stats = _PP_FENCE_STATS
        stats["stamped_reqs"] += len(batch.reqs)
        now = time.monotonic()
        if now - self._pp_fence_log_at >= _PP_FENCE_LOG_EVERY_S:
            self._pp_fence_log_at = now
            logger.info("PP PD fence (cumulative): %s", dict(stats))

    def _pp_pd_early_send_enabled(self: Scheduler) -> bool:
        """SGLANG_PP_PD_PREFILL_EARLY_SEND, where the last chunk needs nothing that
        only the result brings (logprobs, checksums, EAGLE hidden states) and the
        transfer engine can leave the aux to another stage (Mooncake)."""
        return (
            envs.SGLANG_PP_PD_PREFILL_EARLY_SEND.get()
            and get_parallel().pp_size > 1
            and get_disagg().disaggregation_transfer_backend == "mooncake"
            and (
                get_disagg().disaggregation_decode_allocation_policy
                != "prefill_complete"
                # Bound at admission's relayed poll, a request sends as under early.
                or envs.SGLANG_PP_PD_READY_AT_ADMIT.get()
            )
            and self.kv_checksum_computer is None
            and not self.enable_staging
            and (
                not self.enable_unified_cache_external_linker
                or envs.SGLANG_PP_PD_EARLY_SEND_EXTERNAL_LINKER.get()
                != PPEarlySendLinkerLevel.OFF
            )
            and not self.spec_algorithm.is_eagle()
            and not _is_npu
        )

    def _pp_pd_early_send_eligible(self: Scheduler, req: Req, bound: bool = True) -> bool:
        """Whether req's chunk in the just-launched micro-batch is its last one and
        its last KV chunk can leave before the result: bootstrapped (unless bound is
        False), not aborted, and its aux carries only the first token besides what
        scheduling set."""
        return (
            req is not self.chunked_req
            and req.extend_end >= len(req.origin_input_ids)
            and (not req.pending_bootstrap or not bound)
            and req.metadata_buffer_index >= 0
            and req.discard_output_reason is None
            and not is_aborted(req)
            and not req.return_logprob
            and not req.return_sampling_mask
            and req.grammar is None
            and (
                req.bootstrap_host != FAKE_BOOTSTRAP_HOST
                or envs.SGLANG_DISAGG_FAKE_SENDER_ASYNC_INDICES.get()
            )
            and getattr(req.disagg_kv_sender, "supports_host_tensor_indices", False)
        )

    def _pp_pd_early_send_last_chunks(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        launch_event,
    ) -> None:
        """Send the last KV chunk of every request this micro-batch finishes once this
        stage's forward of it completes, instead of when its result returns through
        the pipeline (pp_size - 1 micro-batches later), so its KV is released sooner.

        A stage before the last one hands the chunk to the transfer worker now,
        fenced on the forward's event (with SGLANG_PP_PD_EARLY_SEND_WHEN_READY: once
        that event completed, from _pp_pd_flush_early_sends), and leaves the aux
        (first-token metadata) to the last stage. The last stage, which sampled the
        first token, sends after the token's D2H lands (_pp_pd_flush_early_sends)."""
        if self._pp_kvf:
            # Its last chunk launched here: KV namable before its result (the same batch on every stage).
            for req in batch.reqs:
                if req is not self.chunked_req and req.extend_end >= len(req.origin_input_ids):
                    self._pp_kvf_open[req.rid] = req
                    req.disagg_kvf_iter = batch.forward_iter
        # The rids the external linker loaded for this micro-batch are the same on every
        # stage; whether a load landed is not, so an early-sent set that skips them is.
        loaded = (
            self.tree_cache.linker.last_load_rids
            if self._pp_early_send_hold_loaded
            else ()
        )
        reqs = [
            (i, req)
            for i, req in enumerate(batch.reqs)
            if req.rid not in loaded and self._pp_pd_early_send_eligible(req)
        ]
        # READY_AT_ADMIT: last chunks decode has not bound yet wait for the relayed binding.
        stash = [
            (i, req)
            for i, req in enumerate(batch.reqs)
            if req.disagg_admit_noted
            and req.pending_bootstrap
            and req.rid not in loaded
            and self._pp_pd_early_send_eligible(req, bound=False)
        ]
        if stash:
            self._pp_pd_stash_admitted(batch, result, launch_event, stash)
        if self._pp_ready_at_last_launch:
            # Every stage starts its bootstrap timer; the last one tells decode, whose
            # allocation and destinations overlap this forward.
            for req in batch.reqs:
                if (
                    req.disagg_admit_noted
                    and (req.pending_bootstrap or self._pp_ready_on_room)
                    and req is not self.chunked_req
                    and req.extend_end >= len(req.origin_input_ids)
                ):
                    # (one told at admission: its timer runs, it sends nothing; L counts it)
                    if req.pending_bootstrap:
                        req.disagg_kv_sender.mark_prefill_complete()
                    if self._pp_credit_sol:
                        req.disagg_launched_at = time.monotonic()
        if not reqs:
            return
        # At launch, alike on every stage; when this stage posts it is its own matter.
        self.disagg_prefill_early_sent_rids.update(req.rid for _, req in reqs)
        if not self.pp_group.is_last_rank:
            if launch_event is not None and (
                self._pp_early_send_when_ready
                # A load not judged here yet: sent from the flush once it is (_wd_judge).
                or (self._wd_on and any(req.wd_unjudged for _, req in reqs))
            ):
                # A transfer worker is one FIFO thread: a chunk whose forward is still
                # queued would block it, and every ready chunk behind it, until then.
                self.disagg_prefill_early_send_pending.append(
                    (batch.forward_iter, launch_event, None, reqs)
                )
                return
            for _, req in reqs:
                self._pp_pd_send_last_chunk_early(req, launch_event, None)
            return
        with self.forward_stream_ctx:
            first_tokens = async_d2h(result.next_token_ids)
            ready = self.device_module.Event()
            ready.record(self.device_module.current_stream())
        self.disagg_prefill_early_send_pending.append(
            (batch.forward_iter, ready, first_tokens, reqs)
        )

    def _pp_pd_note_admitted(self: Scheduler, batch: Optional[ScheduleBatch]) -> None:
        """SGLANG_PP_PD_READY_AT_ADMIT: every stage notes the requests this pass admits
        for the first time (the same batch on every stage) for the relayed binding poll;
        PP0's sender tells decode to allocate now, so its destinations reach each stage
        before that stage's forward of the request ends."""
        self._pp_pd_log_admit_stats()
        if batch is None:
            return
        queue = self.disagg_prefill_bootstrap_queue
        # The final batch, after KV/Mamba deferrals, is the same on every stage.
        # Reserve in batch order before the first notification can reach decode.
        unreserved = [req for req in batch.reqs if req.metadata_buffer_index < 0]
        if unreserved:
            pool = queue.req_to_metadata_buffer_idx_allocator
            if len(unreserved) > pool.available_size():
                raise RuntimeError(
                    f"PP rank {queue.pp_rank}: admitted {len(unreserved)} new senders "
                    f"with only {pool.available_size()} metadata slots free"
                )
            for req in unreserved:
                req.metadata_buffer_index = pool.alloc()
            self._pp_meta_reserved += len(unreserved)
        for req in batch.reqs:
            if req.disagg_admit_noted or not req.pending_bootstrap:
                continue
            req.disagg_admit_noted = True
            queue.admit_unbound.append(req)
            if self._pp_credit_sol:
                req.disagg_admitted_at = time.monotonic()
                req.disagg_lead_forecast = self._pp_lead_s
            # All stages bind the transfer. Only stages making admission decisions
            # spend decode credits and retire the corresponding requests.
            if self._pp_headroom_gate and not self._pp_admit_replaying:
                queue.admit_inflight.append(req)
                # Before decode can see the request: its destinations get stamped.
                queue.kv_manager.decode_headroom_stamps[req.bootstrap_room] = {}
            self._pp_admit_noted += 1
            req.disagg_row_at = req.disagg_state_at = time.monotonic()
            if self._pp_ready_on_room and req.disagg_ready_now:
                self._pp_ready_now_noted += 1
                req.disagg_kv_sender.mark_admitted(now=True)
            else:
                req.disagg_kv_sender.mark_admitted()

    def _pp_pd_decode_inflight(self: Scheduler) -> Dict[Optional[str], List[int]]:
        """Per decode DP: KV tokens and requests this prefill admitted that no relayed
        decode report counts yet, bound or not: a report decode sent before allocating one
        leaves its room in the credit. Only admission owners maintain this ledger."""
        queue = self.disagg_prefill_bootstrap_queue
        stamps = queue.kv_manager.decode_headroom_stamps
        kept = []
        inflight = {}
        for req in queue.admit_inflight:
            if req.disagg_headroom_counted or is_aborted(req):
                stamps.pop(req.bootstrap_room, None)
                continue
            kept.append(req)
            used = inflight.setdefault(req.disagg_dst_dp, [0, 0])
            credit = self._decode_credits.get(req.disagg_dst_dp, ())
            # (a request decode bound a grant to is paid by it, tokens and slot)
            if req.bootstrap_room not in credit[2::2]:
                used[0] += admission_tokens(req)
                used[1] += 1
        queue.admit_inflight = kept
        return inflight

    def _pp_pd_decode_left(self: Scheduler) -> Dict[str, List[int]]:
        """Per decode DP, the KV tokens and request slots admission may still spend this
        pass: its relayed credit less its admitted requests no report counts yet."""
        inflight = self._pp_pd_decode_inflight()
        left = {}
        for key, credit in self._decode_credits.items():
            used_tokens, used_reqs = inflight.get(key, (0, 0))
            left[key] = [credit[0] - used_tokens, credit[1] - used_reqs]
            if len(credit) > 2:  # grants bound to requests (split_decode_headroom)
                left[key].append(dict(zip(credit[2::2], credit[3::2])))
        return left

    def _pp_pd_decode_real(
        self: Scheduler, left: Dict[str, List[int]]
    ) -> Dict[str, List[int]]:
        """SGLANG_PP_PD_READY_ON_ROOM, PP0: per decode DP, the KV tokens and request slots
        decode's published room still covers this pass: the credit left (every admitted
        request no report counts yet charged, told now or not) less its release forecast."""
        forecast = self._decode_credit_forecast
        return {
            key: [room[0] - tokens, room[1] - reqs]
            for key, room in left.items()
            for tokens, reqs in (forecast.get(key, (0, 0)),)
        }

    def _pp_pd_ready_now(
        self: Scheduler, req: Req, room: List, real: Dict[str, List[int]]
    ) -> bool:
        """SGLANG_PP_PD_READY_ON_ROOM, PP0, as req spends its credit ``room``: whether decode
        is told now (a grant decode bound to it, or room the published credit covers, which
        it then spends) rather than at its last chunk's launch."""
        if len(room) > 2 and req.bootstrap_room in room[2]:
            return True
        here = real.get(req.disagg_dst_dp)
        need = admission_tokens(req)
        if here is None or not credit_fits(here, req.bootstrap_room, need):
            return False
        credit_spend(here, req.bootstrap_room, need)
        return True

    def _pp_pd_decode_room(
        self: Scheduler, req: Req, left: Dict[str, List[int]]
    ) -> Optional[List[int]]:
        """The credit left on the decode DP of req if req fits it, else None: the grant
        bound to req if decode assigned it one, else the even share (credit_fits). A DP
        whose even share does not fit closes it for the rest of the pass (shortest-first
        order holds within it) while the others and the bound grants go on; a request
        whose DP is not known yet waits."""
        dst = req.disagg_dst_dp
        room = left.get(dst)
        if room is None:
            if dst is None:
                self._decode_unkeyed_waits += 1
            return None
        if not credit_fits(room, req.bootstrap_room, admission_tokens(req)):
            if len(left) == len(self._decode_credits) and room[0] >= 0:
                self._decode_credit_holds += 1  # the pass's first closed DP
            self._decode_dp_holds[dst] += 1
            if len(room) < 3 or not room[2]:
                del left[dst]
            elif req.bootstrap_room not in room[2]:
                room[0] = -1  # (its even share closes; grants bound to requests stay)
            return None
        return room

    def _pp_pd_note_charge(self: Scheduler, req: Req, room: List) -> None:
        """Logging only: when req's admission spent its decode DP's credit, the report
        behind it (PP0: sequence, arrival) and whether it took its bound grant."""
        seq, arrived = self._decode_credit_src.get(req.disagg_dst_dp, (None, None))
        bound = len(room) > 2 and req.bootstrap_room in room[2]
        req.disagg_headroom_charge = (time.monotonic(), seq, arrived, bound)

    def _pp_pd_note_lead(self: Scheduler, req: Req) -> None:
        """SGLANG_PD_DECODE_CREDIT_SOL, PP0 at a request's result: its admission-to-readiness
        time into the average L its release forecast uses, and the minute's error stats."""
        admitted, launched = req.disagg_admitted_at, req.disagg_launched_at
        if admitted is None or launched is None or not self.pp_group.is_first_rank:
            return
        lead = launched - admitted + (time.monotonic() - launched) * self._pp_lead_frac
        ema = self._pp_lead_s
        self._pp_lead_s = lead if ema is None else ema + 0.05 * (lead - ema)
        at = req.disagg_lead_forecast
        n, total, err = self._pp_lead_stats
        self._pp_lead_stats = (n + 1, total + lead, err + abs((at or 0.0) - lead))
        req.disagg_admitted_at = None

    def _pp_pd_log_admit_stats(self: Scheduler) -> None:
        now = time.monotonic()
        if now - self._pp_admit_stats_logged < 60:
            return
        self._pp_admit_stats_logged = now
        self._pp_log_row_life()
        if self._pp_credit_sol:
            n, total, err = self._pp_lead_stats
            self._pp_lead_stats = (0, 0.0, 0.0)
            logger.info(
                "PP PD release forecast (SGLANG_PD_DECODE_CREDIT_SOL): admission to "
                "readiness L %s s (average); last minute %d results, mean %.3f s, mean "
                "|L at admission - measured| %.3f s; forecast per decode DP (tokens, "
                "requests): %s.",
                "none" if self._pp_lead_s is None else f"{self._pp_lead_s:.3f}",
                n,
                total / max(n, 1),
                err / max(n, 1),
                self._decode_forecast or "none",
            )
        queue = self.disagg_prefill_bootstrap_queue
        parked = sum(queue.park_waits)
        credits = self._decode_credits or {}
        inflight = {}
        for req in queue.admit_inflight:
            n = inflight.setdefault(req.disagg_dst_dp, [0, 0])
            n[0] += 1
            n[1] += req.pending_bootstrap
        per_dp = "; ".join(
            f"{key} credit {tokens}/{slots}, closed {self._decode_dp_holds[key]}, "
            f"not counted {inflight.get(key, (0, 0))[0]} "
            f"({inflight.get(key, (0, 0))[1]} unbound)"
            for key, (tokens, slots, *_) in sorted(credits.items())
        )
        logger.info(
            "PP PD prefill admission (cumulative): %d admitted with decode told to "
            "allocate, %d parked (result before decode's destinations), %d passes held "
            "by decode headroom; park wait n %d, mean %.3f s, per bound %s s: %s; decode "
            "credit %s tokens / %s requests, %d admitted not yet counted by a report "
            "(%d of them bound); %d candidate checks before the decode DP was known; "
            "per decode DP (credit tokens/requests, passes closed, admitted not yet "
            "counted): %s. Send metadata: %d deferred, %d reserved at admission, "
            "%d admission skips, %d bootstrap skips, %d free now.",
            self._pp_admit_noted,
            self._pp_admit_parked,
            self._decode_credit_holds,
            parked,
            queue.park_wait_sum / max(parked, 1),
            "/".join(map(str, PARK_WAIT_BOUNDS + ("inf",))),
            "/".join(map(str, queue.park_waits)),
            sum(c[0] for c in credits.values()) if credits else None,
            sum(c[1] for c in credits.values()) if credits else None,
            len(queue.admit_inflight),
            sum(not req.pending_bootstrap for req in queue.admit_inflight),
            self._decode_unkeyed_waits,
            per_dp or "none",
            self._pp_meta_deferred,
            self._pp_meta_reserved,
            self._pp_meta_skips,
            self._pp_meta_bootstrap_skips,
            queue.req_to_metadata_buffer_idx_allocator.available_size(),
        )

    def _pp_pd_headroom_snapshot(self: Scheduler) -> List[DecodeHeadroomReq]:
        """PP0's first rank, each pass: decode's latest headroom report per DP and the
        queued requests whose decode DP is newly known, relayed with the requests so every
        stage admits against them in the same pass."""
        queue = self.disagg_prefill_bootstrap_queue
        arrived = dict(queue.kv_manager.decode_headroom_at)
        headroom = dict(queue.kv_manager.decode_headroom)
        if not headroom:
            return []
        credits = {key.decode("ascii"): entry[1:] for key, entry in headroom.items()}
        dsts = self._pp_pd_new_decode_dsts(credits)
        seq_sum = sum(entry[0] for entry in headroom.values())
        if seq_sum == self._headroom_seq_sum and not dsts:
            return []
        self._headroom_seq_sum = seq_sum
        forecast = {}
        if self._pp_credit_sol and self._pp_lead_s:
            # Relayed with the credit, so every stage admits against the same number.
            rates = dict(queue.kv_manager.decode_release_rate)
            forecast = self._decode_forecast = {
                key.decode("ascii"): release_forecast(
                    rates.get(key, (0, 0)), self._pp_lead_s
                )
                for key in headroom
            }
            for key, (tokens, reqs) in self._decode_forecast.items():
                credit = credits[key]
                credits[key] = (credit[0] + tokens, credit[1] + reqs) + credit[2:]
        self._decode_credit_src = {
            key.decode("ascii"): (entry[0], arrived.get(key))
            for key, entry in headroom.items()
        }
        # A request is counted once its decode rank reported after its destinations
        # (stamps read after the copy: a later stamp only holds a request back).
        stamps = queue.kv_manager.decode_headroom_stamps
        counted = [
            req.rid
            for req in queue.admit_inflight
            if any(
                headroom.get(key, (0, 0, 0))[0] > seq
                for key, seq in tuple(stamps.get(req.bootstrap_room, {}).items())
            )
        ]
        return [
            DecodeHeadroomReq(
                credits=credits,
                counted=counted,
                dsts=dsts,
                forecast=forecast if self._pp_ready_on_room else {},
            )
        ]

    def _pp_pd_cancel_aborts(self: Scheduler) -> List[AbortReq]:
        """PP0's first rank: an AbortReq for each waiting request decode cancelled before
        its admission, relayed with the requests so every stage drops it in the same pass
        (abort_request). A room whose request is still in the bootstrap queue is kept for
        the next pass (its relayed poll may still move it here); any other is done: an
        admitted request keeps today's path."""
        cancelled = self._pp_cancelled_rooms
        rooms = {cancelled.popleft() for _ in range(len(cancelled))}
        queue = self.disagg_prefill_bootstrap_queue
        table = queue.kv_manager.deferred_bootstrap.rooms
        found = [req for req in self.waiting_queue if req.bootstrap_room in rooms]
        aborts, tokens, live = [], 0, None
        for req in found:
            state = table.get(req.bootstrap_room)
            # (the room's state, not the rid: a later round of the rid is not cancelled)
            if (
                req.disagg_admit_noted
                or not req.pending_bootstrap
                or state is None
                or not state.failed
            ):
                continue
            if live is None:
                live = set(
                    chain(
                        self.waiting_queue,
                        queue.queue,
                        self.disagg_prefill_inflight_queue,
                        self.collect_inflight_reqs(),
                        (self.chunked_req,) if self.chunked_req is not None else (),
                    )
                )
            # abort_request matches rid prefixes: wait while another rid starts with it.
            if any(r is not req and r.rid.startswith(req.rid) for r in live):
                cancelled.append(req.bootstrap_room)
                continue
            aborts.append(AbortReq(rid=req.rid))
            tokens += admission_tokens(req)
        rooms.difference_update(req.bootstrap_room for req in found)
        cancelled.extend(
            req.bootstrap_room for req in queue.queue if req.bootstrap_room in rooms
        )
        if aborts:
            logger.info(
                "PP PD prefill: %d waiting requests (%d tokens) decode cancelled before "
                "admission leave the queue on every stage.",
                len(aborts),
                tokens,
            )
        return aborts

    def _pp_pd_new_decode_dsts(
        self: Scheduler, credits: Dict[str, Tuple[int, int]]
    ) -> Dict[str, str]:
        """PP0: rid -> decode DP of each queued request not yet admitted or keyed. The DP
        is the room's registered decode endpoint (BOOTSTRAP) that reports headroom, its
        first rank; prefill_complete's attention TP1 makes this rank hear every DP rank."""
        queue = self.disagg_prefill_bootstrap_queue
        # Read without the table's lock: a registration only appends an endpoint.
        rooms = queue.kv_manager.deferred_bootstrap.rooms
        dsts = {}
        for req in chain(queue.queue, self.waiting_queue):
            if (
                req.disagg_dst_dp is not None
                or req.disagg_admit_noted
                or not req.pending_bootstrap
            ):
                continue
            state = rooms.get(req.bootstrap_room)
            if state is None:
                continue
            for ip, port in tuple(state.endpoints):
                key = f"{ip}:{port}"
                if key in credits:
                    dsts[req.rid] = key
                    break
        return dsts

    def handle_decode_headroom(self: Scheduler, recv_req: DecodeHeadroomReq) -> None:
        if self._decode_credits is None:
            self._decode_dp_holds = defaultdict(int)
        self._decode_credits = recv_req.credits
        self._decode_credit_forecast = recv_req.forecast
        if recv_req.counted:
            counted = set(recv_req.counted)
            for req in self.disagg_prefill_bootstrap_queue.admit_inflight:
                if req.rid in counted:
                    req.disagg_headroom_counted = True
        if recv_req.dsts:
            # Every stage holds the queues PP0 keyed: they change only at relayed points.
            dsts = recv_req.dsts
            queue = self.disagg_prefill_bootstrap_queue
            for req in chain(queue.queue, self.waiting_queue):
                dst = dsts.get(req.rid)
                if dst is not None:
                    req.disagg_dst_dp = dst

    def _pp_pd_stash_admitted(
        self: Scheduler,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        launch_event,
        stash,
    ) -> None:
        """Keep the forward's event (and, on the last stage, the first token's D2H) of
        each unbound last chunk, for the early send its binding starts."""
        if self.pp_group.is_last_rank:
            with self.forward_stream_ctx:
                first_tokens = async_d2h(result.next_token_ids)
                ready = self.device_module.Event()
                ready.record(self.device_module.current_stream())
        else:
            first_tokens, ready = None, launch_event
        for i, req in stash:
            req.disagg_admit_stash = (batch.forward_iter, ready, first_tokens, i)

    def _pp_pd_send_bound(self: Scheduler) -> None:
        """The requests this pass's relayed poll bound, on every stage alike: a last
        chunk already launched sends once its forward ends, as an early send, and joins
        the early-sent set here, before any result can read it."""
        queue = self.disagg_prefill_bootstrap_queue
        bound, queue.just_bound = queue.just_bound, []
        for req in bound:
            stash, req.disagg_admit_stash = req.disagg_admit_stash, None
            if stash is None:
                if getattr(req, "disagg_sent_on_arrival", False):
                    # Posted when decode's destinations reached this stage: early-sent
                    # from this pass, alike on every stage.
                    self.disagg_prefill_early_sent_rids.add(req.rid)
                continue
            self.disagg_prefill_early_sent_rids.add(req.rid)
            forward_iter, ready, first_tokens, i = stash
            # In forward order, so the flush before a result reaches it (it stops at
            # the first entry past its bound that is not ready).
            pending = self.disagg_prefill_early_send_pending
            pos = len(pending)
            while pos > 0 and pending[pos - 1][0] > forward_iter:
                pos -= 1
            pending.insert(pos, (forward_iter, ready, first_tokens, [(i, req)]))

    def _pp_pd_flush_early_sends(
        self: Scheduler, block_upto_forward_iter: Optional[int] = None
    ) -> None:
        """Send the queued last chunks whose forward (and on the last stage, first-token
        D2H) completed; wait for those launched at or before block_upto_forward_iter."""
        pending = self.disagg_prefill_early_send_pending
        wd = self._wd_on
        if wd:
            self._wd_judge()
        while pending:
            forward_iter, ready, first_tokens, reqs = pending[0]
            if wd and any(req.wd_unjudged for _, req in reqs):
                # Its load's verdict is not here yet; its result judges it before it flushes.
                return
            if (
                block_upto_forward_iter is not None
                and forward_iter <= block_upto_forward_iter
            ):
                ready.synchronize()
            elif not ready.query():
                return
            pending.popleft()
            for i, req in reqs:
                if first_tokens is None:
                    # A stage before the last sends as it would have at launch, aborted
                    # since or not.
                    self._pp_pd_send_last_chunk_early(req, None, None)
                # An abort since launch is freed once PP0 names it (_pp_pd_abort_after_send).
                elif not is_aborted(req):
                    self._pp_pd_send_last_chunk_early(req, None, int(first_tokens[i]))

    def _pp_pd_send_last_chunk_early(
        self: Scheduler, req: Req, wait_event, first_output_id: Optional[int]
    ) -> None:
        if wait_event is not None:
            # Consumed by the first transfer chunk; the worker waits before reading.
            req.disagg_kv_sender._early_send_wait_event = wait_event
        self._send_kv_chunk(
            req,
            last_chunk=True,
            first_output_id=first_output_id,
            send_aux=first_output_id is not None,
        )
        stats = self.disagg_prefill_early_send_stats
        stats["early"] += 1
        if stats["early"] % 4096 == 0:
            logger.info(
                "PP PD prefill early send: %d last chunks sent at forward "
                "completion; %d results deferred their frees; %d admitted "
                "requests parked; %d passes held by decode headroom.",
                stats["early"],
                stats.get("deferred", 0),
                self._pp_admit_parked,
                self._decode_credit_holds,
            )

    def _pp_pd_settle_early_sends(self: Scheduler, batch: ScheduleBatch) -> None:
        """Before batch's result, which may free pages an early send still reads (the
        radix checkpoint's dedup, an abort): an early-sent request's frees wait in the
        inflight queue until PP0 names it or the consensus ends it. Decided from
        early-send membership only, so every PP/TP rank defers the same frees."""
        for req in batch.reqs:
            if self._pp_kvf:
                self._pp_kvf_open.pop(req.rid, None)  # (from its result on, the inflight queue's kinds)
            # The release pass after this result (a lag of 0: named in it).
            req.disagg_result_pass = self._pp_release_pass + 1
            if req.rid in self.disagg_prefill_early_sent_rids:
                req.disagg_settle_deferred = True
                self.disagg_prefill_early_send_stats["deferred"] = (
                    self.disagg_prefill_early_send_stats.get("deferred", 0) + 1
                )

    def _log_pool_at_idle(self: Scheduler) -> None:
        """Deferred early-settle leak check: idle pool counts per PP stage, every 30 s."""
        now = time.monotonic()
        if now - getattr(self, "_pool_idle_log_t", 0.0) < 30:
            return
        self._pool_idle_log_t = now
        ps = self.pool_stats_observer.get_pool_stats()
        held = sum(
            1 for r in self.disagg_prefill_inflight_queue
            if getattr(r, "disagg_deferred_frees", None)
        )
        logger.info(
            "PD prefill idle pool: full used=%d available=%d evictable=%d capacity=%s, "
            "mamba used=%s available=%s, inflight=%d, holding deferred frees=%d, deferred settles=%d, "
            "mamba_deferred=%d, fork_skipped_no_slot=%d",
            ps.full_num_used, ps.full_available_size, ps.full_evictable_size,
            ps.full_capacity, ps.mamba_num_used, ps.mamba_available_size,
            len(self.disagg_prefill_inflight_queue), held,
            self.disagg_prefill_early_send_stats.get("deferred", 0),
            self.prefill_mamba_deferrals,
            self.fork_skipped_no_slot,
        )

    def _log_inflight_diag(self: Scheduler, polls: List[int]) -> None:
        """SGLANG_PD_INFLIGHT_DIAG: one line per inflight room, this stage's view."""
        queue = self.disagg_prefill_inflight_queue
        now = time.perf_counter()
        logger.warning(
            "PD inflight diag: PP%d, %d inflight rooms",
            get_parallel().pp_rank,
            len(queue),
        )
        for req, poll in zip(queue, polls):
            sender = req.disagg_kv_sender
            kv_mgr = getattr(sender, "kv_mgr", None)
            last = getattr(sender, "_last_chunk_time", None)
            logger.warning(
                "PD inflight diag: room %s rid %s poll %s conclude %s pending_bootstrap %s "
                "last_chunk_age %s %s",
                req.bootstrap_room,
                req.rid,
                poll,
                getattr(sender, "conclude_state", None),
                req.pending_bootstrap,
                "-" if last is None else f"{now - last:.1f}s",
                kv_mgr.describe_room(req.bootstrap_room)
                if hasattr(kv_mgr, "describe_room")
                else "",
            )

    def _apply_deferred_frees(self: Scheduler, req: Req) -> None:
        frees = getattr(req, "disagg_deferred_frees", None)
        if frees:
            if req.fsf_forward is None:
                self.tree_cache.apply_deferred_frees(frees)
            else:
                with self.tree_cache.forward_clock.request(req.fsf_forward):
                    self.tree_cache.apply_deferred_frees(frees)
        req.disagg_deferred_frees = None

    def _pp_pd_init_ready_at_admit(self: Scheduler, *, release_relay: bool) -> bool:
        """SGLANG_PP_PD_READY_AT_ADMIT at event_loop_pp_disagg_prefill entry; returns
        whether early send is on. Under prefill_complete it is on only with this mode,
        whose relayed binding makes the early-sent set the same on every stage."""
        early_send = self._pp_pd_early_send_enabled()
        if (
            get_disagg().disaggregation_decode_allocation_policy
            != "prefill_complete"
        ):
            return early_send
        self._pp_ready_at_admit = (
            early_send
            and release_relay
            # The parked fallback (send on arrival) needs the consensus insert's held frees.
            and hasattr(self.tree_cache, "defer_device_frees")
        )
        self._pp_ready_at_last_launch = (
            self._pp_ready_at_admit and envs.SGLANG_PP_PD_READY_AT_LAST_LAUNCH.get()
        )
        kv_mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        if isinstance(kv_mgr, CommonKVManager):
            kv_mgr.ready_at_admit = self._pp_ready_at_admit
            kv_mgr.ready_at_last_launch = self._pp_ready_at_last_launch
            stage, last = envs.SGLANG_PP_PD_READY_STAGE.get(), get_parallel().pp_size - 1
            if not 0 <= stage <= last:
                raise ValueError(f"SGLANG_PP_PD_READY_STAGE={stage}: 0 .. {last}")
            kv_mgr.ready_stage = stage
            parallel = get_parallel()
            if (
                parallel.pp_rank == 0
                and parallel.attn_tp_rank == 0
                and parallel.attn_cp_rank == 0
            ):
                kv_mgr.cancelled_rooms = self._pp_cancelled_rooms = deque()
        self._pp_headroom_gate = (
            self._pp_ready_at_admit
            and envs.SGLANG_PD_DECODE_HEADROOM.get()
            and isinstance(kv_mgr, CommonKVManager)
            # Its bootstrap thread stamps decode's destinations (mooncake).
            and hasattr(kv_mgr, "decode_headroom_stamps")
        )
        if self._pp_headroom_gate:
            kv_mgr.decode_headroom_stamps = {}
        # (L is measured to the last stage's launch: without it the forecast stays 0)
        self._pp_credit_sol = (
            self._pp_headroom_gate
            and self._pp_ready_at_last_launch
            and envs.SGLANG_PD_DECODE_CREDIT_SOL.get()
        )
        self._pp_ready_on_room = (
            self._pp_credit_sol and envs.SGLANG_PP_PD_READY_ON_ROOM.get()
        )
        if envs.SGLANG_PP_PD_READY_ON_ROOM.get():
            logger.info(
                "PP PD prefill: PP0 tells decode at admission a request its published room "
                "covers without the release forecast; the others at the last launch "
                "(SGLANG_PP_PD_READY_ON_ROOM): %s (needs SGLANG_PD_DECODE_CREDIT_SOL, on "
                "here: %s).",
                self._pp_ready_on_room,
                self._pp_credit_sol,
            )
        self._pp_row_lives = ([], [])
        if envs.SGLANG_PD_DECODE_CREDIT_SOL.get() and not self._pp_credit_sol:
            logger.warning(
                "SGLANG_PD_DECODE_CREDIT_SOL: no release forecast on this prefill; it "
                "needs the decode headroom gate (on here: %s) and "
                "SGLANG_PP_PD_READY_AT_LAST_LAUNCH (on here: %s).",
                self._pp_headroom_gate,
                self._pp_ready_at_last_launch,
            )
        self._pp_lead_frac = (
            envs.SGLANG_PP_PD_READY_STAGE.get() or get_parallel().pp_size - 1
        ) / get_parallel().pp_size
        if envs.SGLANG_PP_PD_READY_AT_ADMIT.get() and not self._pp_ready_at_admit:
            logger.warning(
                "SGLANG_PP_PD_READY_AT_ADMIT ignored: it needs "
                "SGLANG_PP_PD_PREFILL_EARLY_SEND (usable here: %s) and "
                "SGLANG_PP_PD_PREFILL_RELEASE_RELAY (on here: %s).",
                early_send,
                release_relay,
            )
        elif self._pp_ready_at_admit:
            logger.info(
                "PP PD prefill: PP0 tells decode to allocate at admission; a request "
                "bound at PP0's relayed poll sends at forward end and frees as under "
                "early (SGLANG_PP_PD_READY_AT_ADMIT). Decode headroom gate: %s. "
                "Ready at the last stage's launch instead: %s (stage %s). Release forecast in the "
                "credit (SGLANG_PD_DECODE_CREDIT_SOL): %s.",
                self._pp_headroom_gate,
                self._pp_ready_at_last_launch,
                envs.SGLANG_PP_PD_READY_STAGE.get() or "last",
                self._pp_credit_sol,
            )
        return self._pp_ready_at_admit

    def _pp_pd_init_local_release(
        self: Scheduler, *, early_send: bool, release_relay: bool
    ) -> None:
        """At event_loop_pp_disagg_prefill entry. A free that waits on the stages' sends
        (an early-sent abort, a void round, and with SGLANG_PP_PD_PREFILL_LOCAL_RELEASE_ROUNDS
        > 0 a bound request's rows) happens on every stage at the pass PP0 names it, once
        every stage reported in the PP consensus store that its sends of it ended
        (_pp_pd_name_ready); no stage waits for its own."""
        self._pp_local_release_stats = _new_release_stats()
        kv_mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        if (
            release_relay
            and isinstance(kv_mgr.request_status, PPConsensusStore)
            # A backend that counts each room's transfer jobs (mooncake).
            and hasattr(kv_mgr, "room_sends_ended")
        ):
            self._pp_se_store = kv_mgr.request_status
        rounds = envs.SGLANG_PP_PD_PREFILL_LOCAL_RELEASE_ROUNDS.get()
        if rounds <= 0:
            return
        if not (early_send and self._pp_se_store is not None):
            logger.warning(
                "SGLANG_PP_PD_PREFILL_LOCAL_RELEASE_ROUNDS=%d ignored: it needs "
                "SGLANG_PP_PD_PREFILL_EARLY_SEND (on here: %s), "
                "SGLANG_PP_PD_PREFILL_RELEASE_RELAY (on here: %s) and the PP consensus "
                "store.",
                rounds,
                early_send,
                release_relay,
            )
            return
        if (
            envs.SGLANG_PD_MAMBA_STATE_LAST.get()
            and self.tree_cache.supports_mamba()
            and not get_memory().disable_radix_cache
            and not get_exec().mamba.enable_mamba_extra_buffer
        ):
            # no_buffer gives the main slot to the tree, which may evict it while
            # the stage still waits to send its final state.
            raise ValueError(
                "SGLANG_PD_MAMBA_STATE_LAST with SGLANG_PP_PD_PREFILL_LOCAL_RELEASE_ROUNDS "
                "needs --mamba-radix-cache-strategy extra_buffer"
            )
        self._pp_local_release_rounds = rounds
        logger.info(
            "PP PD prefill: every stage frees a bound request's row and KV at the pass "
            "PP0 names it, once every stage's send of it ended; the Mamba slot, streaming "
            "and the sender wait for PP0's consensus "
            "(SGLANG_PP_PD_PREFILL_LOCAL_RELEASE_ROUNDS=%d).",
            rounds,
        )

    def _pp_pd_init_release_own(self: Scheduler, fsf) -> None:
        """SGLANG_PP_PD_RELEASE_OWN_SEND, once the forward-safe frees are armed (``fsf``).
        A bound request's row, KV and slots are this stage's own and the replay reads only
        the capacity, so the free stays at one pass on every stage (PP0's naming) but needs
        only PP0's own send to have ended: stage k reaches that pass about k passes later,
        about when its own send ends. A stage whose send still runs then frees anyway and
        its frees are held behind that send, counted as free (forward_safe_free)."""
        if not envs.SGLANG_PP_PD_RELEASE_OWN_SEND.get():
            return
        kv_mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        self._pp_release_own = bool(
            self._pp_local_release_rounds
            and fsf is not None
            and hasattr(kv_mgr, "send_wait")
        )
        if not self._pp_release_own:
            logger.warning(
                "SGLANG_PP_PD_RELEASE_OWN_SEND ignored: it needs "
                "SGLANG_PP_PD_PREFILL_LOCAL_RELEASE_ROUNDS in force (here %d), forward-safe "
                "frees (armed here: %s) and a transfer backend with send waits (mooncake: %s).",
                self._pp_local_release_rounds,
                fsf is not None,
                hasattr(kv_mgr, "send_wait"),
            )
            return
        logger.info(
            "PP PD prefill: PP0 names a bound request once its own send ended; every stage "
            "frees it at that pass, and a stage whose own send still runs holds its frees "
            "behind that send (SGLANG_PP_PD_RELEASE_OWN_SEND)."
        )
        self._pp_kv_init()

    def _pp_kv_init(self: Scheduler) -> None:
        """SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT: a bound request whose load waits for the PP-wide verdict has its KV
        pages freed on every stage at one pass PP0 names ("kv": PP0's own verdict good, PP0's own send ended); the row,
        the state slots and the tree lock stay for the release after the verdict, which frees no KV and inserts none."""
        if not envs.SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT.get():
            if envs.SGLANG_PP_PD_RELEASE_KV_AT_FORWARD.get():
                logger.warning("SGLANG_PP_PD_RELEASE_KV_AT_FORWARD ignored: it needs SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT.")
            return
        refused = [
            why
            for why, bad in (
                ("SGLANG_PP_PD_RELEASE_OWN_SEND not in force", not self._pp_release_own),
                ("no external-load void recompute (SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE)", not self._wd_on),
                # (a P store that detaches the prompt at the release would hand over freed pages)
                ("ATRIUM_SGL_P_STORE_DETACH=1", os.environ.get("ATRIUM_SGL_P_STORE_DETACH", "0") == "1"),
            )
            if bad
        ]
        if refused:
            logger.warning("SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT ignored: %s.", "; ".join(refused))
            return
        self._pp_kv_own = self._pp_kv_vote = True
        self._pp_kv_lives = []
        self.tree_cache.use_local_quarantine()
        logger.info(
            "PP PD prefill: PP0 names a loaded request's KV pages once its own load verdict is good and its own "
            "send ended; every stage frees only those pages then, a stage whose own load failed holds them until "
            "the load is quiet (SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT)."
        )
        if envs.SGLANG_PP_PD_RELEASE_KV_AT_FORWARD.get():
            self._pp_kvf, self._pp_kvf_open, self._pp_kvf_lives = True, {}, []
            logger.info(
                "PP PD prefill: PP0 names a request's KV pages before its result, once its own forward of the last "
                "chunk ended, its own load verdict is good and its own send ended; every stage frees them at that "
                "pass, held behind its own forward, send and load (SGLANG_PP_PD_RELEASE_KV_AT_FORWARD)."
            )
        self._pp_rowf_init()

    def _pp_stas_init(self: Scheduler) -> None:
        """SGLANG_PP_PD_RELEASE_STATE_AT_SEND, after _pp_pd_init_release_own: the working slot a release keeps for
        the parked final state (disagg_held_mamba) goes when PP0's own state send ended, not at the consensus."""
        if not envs.SGLANG_PP_PD_RELEASE_STATE_AT_SEND.get():
            return
        kv_mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        state_last = getattr(kv_mgr, "mamba_state_last", False)
        if not self._pp_release_own or not state_last or not hasattr(kv_mgr, "state_wait"):
            logger.warning(
                "SGLANG_PP_PD_RELEASE_STATE_AT_SEND ignored: it needs SGLANG_PP_PD_RELEASE_OWN_SEND in force (here "
                "%s), SGLANG_PD_MAMBA_STATE_LAST (here %s) and a transfer backend with state waits (mooncake: %s).",
                self._pp_release_own, state_last, hasattr(kv_mgr, "state_wait"),
            )
            return
        self._pp_stas, self._pp_stas_lives = True, []
        # The slot a send reads is parked at the release and freed behind that send: no other slot waits for sends.
        hold = self.req_to_token_pool.mamba_allocator.hold
        if hold is not None:
            hold.sends = False
        logger.info(
            "PP PD prefill: PP0 names a released request's working state slot once its own state send ended; every "
            "stage frees it at that pass, held behind its own state send (SGLANG_PP_PD_RELEASE_STATE_AT_SEND)."
        )

    def _pp_rowf_init(self: Scheduler) -> None:
        """SGLANG_PP_PD_RELEASE_ROW_AT_FORWARD: rows get a forward-safe hold like pages and slots (held rows count
        as free, so every stage's capacity changes alike at the free pass)."""
        if not envs.SGLANG_PP_PD_RELEASE_ROW_AT_FORWARD.get():
            return
        pool = self.req_to_token_pool
        if not self._pp_kvf or type(pool) not in (ReqToTokenPool, HybridReqToTokenPool):
            logger.warning(
                "SGLANG_PP_PD_RELEASE_ROW_AT_FORWARD ignored: it needs SGLANG_PP_PD_RELEASE_KV_AT_FORWARD in force "
                "(here %s) and a plain or hybrid request pool (here %s).", self._pp_kvf, type(pool).__name__,
            )
            return
        pool.hold = FreeHold(self.tree_cache.forward_clock, pool._give_back_rows, "rows")
        self._pp_rowf, self._pp_rowf_lives = True, []
        logger.info(
            "PP PD prefill: every stage frees a request's row and its stale track slot at the later of its KV "
            "naming and its result, held behind its own forward, send and load; the working, end-state and fork "
            "slots and the tree lock stay for the release (SGLANG_PP_PD_RELEASE_ROW_AT_FORWARD)."
        )

    def _wd_init(self: Scheduler, *, release_relay: bool) -> None:
        """SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE, at event_loop_pp_disagg_prefill entry.

        A stage's load verdict is its own, and the stages before it have sent and
        inserted by then, so a failed load is settled across PP: each stage judges its
        load batches once the forward passed their layer waits (_wd_judge: at the
        batch's result, or earlier once the linker's verdict is final), never at the
        launch. The verdict travels with the requests or, if those have already
        gone out, with the proxy. The last stage publishes it in the consensus store,
        PP0 relays it with the release polls, and every stage applies it at the same
        pass. Until a stage has its verdict and its upstream's it sends nothing of the
        round; until the PP-wide one a loaded request is not inserted and not freed
        locally; a stage whose round is void sends nothing of it. A voided request is
        requeued on every stage and computes again without a load; the stages that
        sent theirs (good: judged with their upstream) send nothing more. The slots a
        failed load may still write go to the linker's quarantine on every stage, and
        come back at one relayed take."""
        if not (
            envs.SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE.get()
            and self.enable_unified_cache_external_linker
        ):
            return
        kv_mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        refused = [
            why
            for why, bad in (
                ("SGLANG_PP_PD_PREFILL_RELEASE_RELAY off", not release_relay),
                (
                    "transfer backend not mooncake",
                    get_disagg().disaggregation_transfer_backend != "mooncake",
                ),
                ("staging on", self.enable_staging),
                (
                    "no PP consensus store",
                    not isinstance(kv_mgr.request_status, PPConsensusStore),
                ),
            )
            if bad
        ]
        if refused:
            logger.error(
                "SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE: no void recompute on this loop "
                "(%s); a failed load aborts its request.",
                "; ".join(refused),
            )
            return
        self._wd_on = True
        self.tree_cache.use_void_recompute()
        self._wd_store = kv_mgr.request_status
        self._wd_last = self.pp_group.is_last_rank
        self._wd_first = self.pp_group.is_first_rank
        # Load batches waiting for the PP-wide verdict, in launch order: (seq, reqs).
        self._wd_batches: deque = deque()
        # Load batches this stage has not judged, in launch order:
        # (seq, forward_iter, reqs, loaded positions, linker rids, linker index).
        self._wd_open: deque = deque()
        # The stage before's verdicts by seq, and this stage's of this pass to relay.
        self._wd_up: Dict[int, List[int]] = {}
        self._wd_out: List[Tuple[int, List[int]]] = []
        self._wd_got = False
        # Judged before the result once the linker's verdict is final; not where a
        # verdict is reduced across TP ranks (each rank would reach it at its own time).
        self._wd_early = get_parallel().tp_size == 1
        self._wd_seq = 0
        # Voided requests not requeued yet (still chunking, or not back in the queue).
        self._wd_voided: List[Req] = []
        # The quarantine horizon this stage last published.
        self._wd_published = -1
        self._wd_stats = {
            "batches": 0, "voided": 0, "requeued": 0, "taken": 0, "void_unloaded": 0,
            "judged_early": 0, "upstream_missing": 0,
        }
        if not hasattr(self, "_pp_local_release_stats"):
            self._pp_local_release_stats = _new_release_stats()
        logger.info(
            "External load quarantine with void recompute on the PP PD prefill loop: a "
            "failed load voids its request on every stage at PP0's relayed verdict and it "
            "computes again without a load (SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE)."
        )

    def _wd_on_launch(self: Scheduler, batch: ScheduleBatch) -> None:
        """run_batch, after the host launch of a batch: the loads it started wait for this
        stage's verdict (_wd_judge), taken once its forward passed their layer waits."""
        linker = self.tree_cache.linker
        rids, index = linker.take_started_loads()
        if not rids:
            return
        # Taint positions index batch.reqs, the one list every PP stage runs in the same order.
        reqs = list(batch.reqs)
        loaded = [j for j, req in enumerate(reqs) if req.rid in linker.last_load_rids]
        for j in loaded:
            reqs[j].wd_pending = reqs[j].wd_unjudged = True
        seq = self._wd_seq
        self._wd_seq += 1
        self._wd_batches.append((seq, reqs, loaded))
        self._wd_open.append((seq, batch.forward_iter, reqs, loaded, rids, index))
        self._wd_stats["batches"] += 1

    def _wd_judge(self: Scheduler, upto: Optional[int] = None) -> None:
        """This stage's verdicts on its load batches, in launch order: a batch is judged
        once the stage before relayed its own and the linker's is final (its reads ended,
        its post-read check decided), or, at the latest, at the result of the forward
        ``upto`` or a later one (every layer wait passed; the stage before judged it in
        this pass at the latest: its relay arrives before this stage's result). A
        position void here or upstream is tainted: this stage sends nothing of its round.
        The verdict goes on to the next stage. The last stage publishes
        it for PP0's relay."""
        linker = self.tree_cache.linker
        while self._wd_open:
            seq, forward_iter, reqs, loaded, rids, index = self._wd_open[0]
            up = () if self._wd_first else self._wd_up.get(seq)
            if upto is None or forward_iter > upto:
                if not (self._wd_early and up is not None and linker.load_verdict_ready(index)):
                    return
                self._wd_stats["judged_early"] += 1
            self._wd_open.popleft()
            self._wd_up.pop(seq, None)
            if up is None:
                logger.error("load verdict %d: none from the stage before at its result; void", seq)
                self._wd_stats["upstream_missing"] += 1
                up = loaded
            bad = set(linker.finish_started_loads(rids, index))
            taint = sorted({j for j in loaded if reqs[j].rid in bad}.union(up))
            for j in loaded:
                reqs[j].wd_unjudged = False
                reqs[j].wd_own_bad = reqs[j].rid in bad
            for j in taint:
                reqs[j].wd_taint = reqs[j].wd_hold_sends = True
            if self._wd_last:
                # The store holds ints: the positions first, so PP0 finds them when it reads the count.
                for i, j in enumerate(taint):
                    self._wd_store[f"wd:{seq}:{i}"] = j
                self._wd_store[f"wd:{seq}"] = -len(taint) if taint else 1
            else:
                self._wd_out.append((seq, taint))

    def handle_pp_load_verdict(self: Scheduler, recv_req: PPLoadVerdictReq) -> None:
        """The stage before's load verdicts of one pass (with its own upstream's), relayed
        with the requests."""
        self._wd_got = True
        self._wd_up.update(recv_req.verdicts)

    def _wd_relay_out(self: Scheduler, recv_reqs: List) -> List:
        """The request relay to the next stage: this stage's verdicts of the pass replace
        the ones it received."""
        if self._wd_got:
            self._wd_got = False
            recv_reqs = [r for r in recv_reqs if not isinstance(r, PPLoadVerdictReq)]
        if self._wd_out:
            recv_reqs = recv_reqs + [PPLoadVerdictReq(verdicts=self._wd_out)]
            self._wd_out = []
        return recv_reqs

    def _wd_horizon(self: Scheduler) -> int:
        """Quarantine entries this stage can give back, counted from the first ever
        (a stale value is a lower bound)."""
        cache = self.tree_cache
        ready = torch.tensor([cache.quarantine_ready_pp()], dtype=torch.int)
        cache._all_reduce_attn_groups(ready, torch.distributed.ReduceOp.MIN)
        return cache._held_given_back + int(ready.item())

    def _wd_relay_word(self: Scheduler) -> Optional[tuple]:
        """Before the release relay. PP0: the verdicts the last stage published, in
        launch order, and the quarantine entries every stage can give back; called
        after PP0 polled, so a room that concluded on the last stage finds its verdict
        (one replication stream per rank). Later stages: publish their horizon."""
        held = self.tree_cache._held_failed_loads > 0
        if not self._wd_first:
            if held:
                horizon = self._wd_horizon()
                if horizon != self._wd_published:
                    self._wd_store["wd:q"] = horizon
                    self._wd_published = horizon
            return None
        verdicts = []
        for seq, *_ in self._wd_batches:
            value = self._wd_store.collect(f"wd:{seq}")[-1]
            if value is None:
                break
            verdicts.append(
                True if value > 0
                else [self._wd_store.collect(f"wd:{seq}:{i}")[-1] for i in range(-value)]
            )
        take = 0
        if held:
            horizons = [self._wd_horizon()] + self._wd_store.collect("wd:q")[1:]
            if None not in horizons:
                take = max(0, min(horizons) - self.tree_cache._held_given_back)
        if not verdicts and not take:
            return None
        first = self._wd_batches[0][0] if verdicts else -1
        return first, verdicts, take

    def _wd_apply(
        self: Scheduler, first: int, verdicts: List[Union[bool, List[int]]], take: int
    ) -> None:
        """Every stage, before the release relay's polls are processed. A verdict is
        True (every load landed) or the positions of the batch's requests to void."""
        for i, verdict in enumerate(verdicts):
            seq, reqs, loaded = self._wd_batches.popleft()
            assert seq == first + i, f"load verdict {first + i} arrived for batch {seq}"
            void = set() if verdict is True else set(verdict)
            if self._wd_last:
                self._wd_store.pop(f"wd:{seq}", None)
                for k in range(len(void)):
                    self._wd_store.pop(f"wd:{seq}:{k}", None)
            if not void.issubset(loaded):
                # Every stage loads the plans PP0 relays, so a void position is loaded everywhere.
                logger.error("load verdict %d voids positions %s this stage did not load", seq,
                             sorted(set(void).difference(loaded)))
                self._wd_stats["void_unloaded"] += 1
            for j in loaded:
                req = reqs[j]
                if j not in void:
                    req.wd_pending = False
                    if req.wd_checkpoint_due:
                        req.wd_checkpoint_due = False
                        # (KV pages freed at a "kv" naming: nothing to insert)
                        if req.kv.holds_kv and not req.finished() and not req.disagg_kv_freed:
                            self._wd_checkpoint(req)
                elif (req.kv.holds_kv or req.disagg_row_freed) and not req.wd_void:
                    # Stays pending: never inserted; its release holds the load's slots.
                    req.wd_void = True
                    # (PP0 voted this pass before the void: a "kv" vote, not a void's naming)
                    req.wd_void_pass = self._pp_release_pass
                    if req.disagg_kv_freed:
                        self._pp_local_release_stats["kv_voided"] += 1
                    self._wd_voided.append(req)
                    self._wd_stats["voided"] += 1
        if take:
            self.tree_cache.give_back_held_loads(take)
            self._wd_stats["taken"] += take

    def _wd_checkpoint(self: Scheduler, req: Req) -> None:
        """The result's checkpoint, held for the verdict. Its last chunk may be in flight
        here, so dedup frees wait for the release (as with deferred early settles)."""
        if req.pending_bootstrap and not self._pp_pd_send_on_arrival:
            # Bootstrap not concluded and no stage sends before it: nothing reads them.
            self.checkpoint_disagg_prefill(req)
            return
        self._checkpoint_frees_held(req)

    def _wd_requeue_voided(self: Scheduler, named: List[Req]) -> None:
        """After the inflight queue's polls: requeue the voided requests PP0 named in
        this pass (every stage's sends of their round ended), in queue order."""
        if not self._wd_voided:
            return
        # An aborted void is retired, not requeued (_pp_pd_release_named).
        void = {
            id(req)
            for req in named
            if req.wd_void
            and not req.disagg_abort_due
            and req.wd_void_pass != self._pp_release_pass
        }
        queue = self.disagg_prefill_inflight_queue
        done = [req for req in queue if id(req) in void]
        if done:
            self.disagg_prefill_inflight_queue = [
                req for req in queue if id(req) not in void
            ]
            for req in done:
                self._pp_pd_note_named(req)
                self._wd_requeue(req)
        self._wd_voided = [r for r in self._wd_voided if r.wd_void and (r.kv.holds_kv or r.disagg_row_freed)]

    def _wd_requeue(self: Scheduler, req: Req) -> None:
        # Named by PP0: a stage that posted its good KV of the round has sent it; decode
        # keeps it, so the new round sends nothing here.
        self._apply_deferred_frees(req)
        self.clear_pending_chunk_send(req)
        self._forget_early_sent(req)
        self._pp_pd_forget_se(req)
        req.disagg_round += 1
        req.disagg_release_named = False
        req.disagg_result_pass = None
        req.disagg_settle_deferred = False
        req.disagg_sent_on_arrival = False
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
        # SGLANG_PD_MAMBA_STATE_LAST: a posted stage's parked state still reads this slot;
        # every stage holds it so the pools stay alike until the release consensus.
        req.disagg_hold_mamba = req.disagg_kv_sender.kv_mgr.mamba_state_last
        release_kv_cache(req, self.tree_cache, checkpoint=False)
        req.disagg_hold_mamba = False
        req.reset_for_retract()
        if req.grammar is not None and req.output_ids:
            req.grammar.rollback(len(req.output_ids))
            req.grammar.finished = False
        req.output_ids = array("q")
        if req.return_logprob:
            old = req.logprob
            req.logprob = ReqLogprob(
                top_logprobs_num=old.top_logprobs_num,
                token_ids_logprob=old.token_ids_logprob,
                output_token_logprobs_val=[],
                output_token_logprobs_idx=[],
                output_top_logprobs_val=[],
                output_top_logprobs_idx=[],
                output_token_ids_logprobs_val=[],
                output_token_ids_logprobs_idx=[],
            )
            req.input_logprob_sent = False
        req.wd_hold_sends = req.wd_posted
        req.wd_void = req.wd_pending = req.wd_taint = req.wd_own_bad = False
        req.wd_checkpoint_due = req.wd_posted = req.disagg_kv_freed = False
        req.wd_load_wait = None
        req.wd_no_load = True
        # start_send_idx stays: it is where this stage's sender stands.
        req.tmp_end_idx = -1
        req.early_send_prefix_end = None
        req.disagg_admit_stash = None
        req.hidden_states_tensor = None
        req.output_dsa_topk_indices = None
        req.output_topk_p = req.output_topk_index = None
        sender = req.disagg_kv_sender
        if hasattr(sender, "reset_round"):
            sender.reset_round()
        req.time_stats.reset_prefill_retry_time()
        req.advance_cache_request_handle()
        req.storage_prefetch_retry_attempts = 0
        req.storage_prefetch_last_match_len = None
        req.time_stats.set_wait_queue_entry_time()
        req.arrival_processed_tokens = self.processed_tokens_counter
        self.waiting_queue.insert(0, req)
        stats = self._wd_stats
        stats["requeued"] += 1
        logger.warning(
            "External load void: rid %s computes again without a load (stage %s; %s)",
            req.rid,
            "sent its KV" if req.wd_hold_sends else "sends its KV in the new round",
            stats,
        )

    def _abort_at_result(self: Scheduler, req: Req, aborted_reqs: List[Req]) -> None:
        """An aborted request at a result. Retired now if no stage can have sent any of
        it, else once PP0 names it (_pp_pd_abort_after_send). Decided from relayed state
        (early-send membership, the binding), so alike on every stage: a bound request
        may have chunks of it queued or in flight."""
        if self._forget_early_sent(req) or self._pp_pd_may_have_sent(
            req,
            # SGLANG_PP_PD_SEND_LAUNCHED_ON_ARRIVAL: a stage may have posted an admitted
            # request's last chunk before the binding (decided alike on every stage).
            this_round=not req.pending_bootstrap
            or (self._pp_pd_launched_on_arrival and req.disagg_admit_noted),
        ):
            self._pp_pd_abort_after_send(req)
        elif self._retire_aborted_prefill_result(req):
            req.time_stats.set_completion_time()
            aborted_reqs.append(req)

    def _pp_pd_abort_after_send(self: Scheduler, req: Req) -> None:
        """An aborted request a stage may have sent, alike on every stage: it waits in
        the inflight queue until PP0 names it (no stage has a job of it left) and is
        retired then (_pp_pd_retire_aborted). With the store its sender aborts now: the
        transfer worker drops its queued jobs and a parked state goes, so only jobs in
        flight finish; nothing local is freed until the naming."""
        req.disagg_abort_due = True
        if self._pp_se_store is not None:
            self._abort_sender(req)
        self.disagg_prefill_inflight_queue.append(req)

    def _pp_pd_may_have_sent(self: Scheduler, req: Req, this_round: bool) -> bool:
        """With the store, from relayed state (alike on every stage): whether any stage
        may have a job of req queued or in flight, so that every end of it is freed only
        once PP0 names it. ``this_round``: the caller's word for the current round (bound,
        or parked under send on arrival); an earlier, voided round may still have its
        parked state's job (STATE_DST can release it after the requeue)."""
        return (
            self._pp_se_store is not None
            and not isinstance(req.disagg_kv_sender, FakeKVSender)
            and (this_round or req.disagg_round > 0)
        )

    def _pp_pd_abort_inflight(self: Scheduler, req: Req) -> None:
        """A request a stage may have sent ends outside its result (the relayed consensus
        failed it, an AbortReq, a waiting-queue abort of a voided round), at a point alike
        on every stage. As at a result: its sender aborts now (queued jobs drop, a parked
        state goes, jobs in flight finish) and rows, KV, the main Mamba slot and the
        sender's cleanup wait in the inflight queue for PP0 to name it. A new round: a
        report of its earlier kind cannot name it, and a naming PP0 voted before this
        pass's consensus failed it is not taken (_pp_pd_release_named)."""
        self._pp_pd_forget_se(req)
        req.disagg_round += 1
        req.disagg_release_named = False
        req.disagg_fail_pass = self._pp_release_pass
        req.disagg_abort_due = True
        if not req.disagg_abort_sent:
            self._abort_sender(req)

    def _pp_pd_conclude_failed(self: Scheduler, req: Req, what: str) -> None:
        """What handle_inflight_transfer_failure / handle_bootstrap_failure conclude at the
        relayed Failed (the error, its metric, the abort reason), without their frees and
        without the sender's cleanup (failure_exception): both wait for the naming."""
        kv_mgr = req.disagg_kv_sender.kv_mgr
        with kv_mgr.failure_lock:
            reason = kv_mgr.failure_records.get(req.bootstrap_room)
        exc = KVTransferError(
            req.bootstrap_room,
            reason or "Failed due to an unknown reason from another rank",
            is_from_another_rank=reason is None,
        )
        error_message = (
            f"Prefill {what} failed for request rank={get_parallel().tp_rank} "
            f"{req.rid=} {req.bootstrap_room=} with exception {exc}"
        )
        # Mute error message for propagated exceptions to avoid duplicate logging
        if exc.is_from_another_rank:
            logger.debug(error_message)
        else:
            logger.warning(error_message)
        req.time_stats.trace_ctx.abort(abort_info={"reason": error_message})
        if what == "transfer":
            if getattr(req, "disagg_locally_released", False):
                self._pp_local_release_stats["consensus_failed"] += 1
            self._release_aborted_request(req)
        if not isinstance(req.finished_reason, FINISH_ABORT):
            prepare_abort(
                req, error_message, status_code=HTTPStatus.INTERNAL_SERVER_ERROR
            )
        if self.metrics_reporter.enable_metrics:
            if what == "transfer":
                self.metrics_collector.increment_transfer_failed_reqs()
            else:
                self.metrics_collector.increment_bootstrap_failed_reqs()

    def _pp_pd_retire_aborted(self: Scheduler, reqs: List[Req]) -> None:
        aborted = []
        for req in reqs:
            self._pp_pd_forget_se(req)
            if self._retire_aborted_prefill_result(req):
                req.time_stats.set_completion_time()
                aborted.append(req)
        if aborted:
            self.output_streamer.stream_output(
                aborted, any(req.return_logprob for req in aborted)
            )

    def _pp_pd_release_kind(self: Scheduler, req: Req) -> Optional[str]:
        """What of an inflight request waits for every stage's send of its round to end,
        from relayed state only, so the same on every stage at the same pass."""
        if req.disagg_abort_due:
            return "abort"
        if req.wd_void:
            return "void"
        if (
            self._pp_local_release_rounds
            and not req.pending_bootstrap
            and not req.return_routed_experts  # collected from the row at consensus
        ):
            # (A load's verdict decides whether its rows enter the tree: _wd_apply.)
            if not req.wd_pending:
                return "release"
            if self._pp_kv_own and not req.disagg_kv_freed:
                return "kv"  # its KV pages only (SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT)
        return None

    def _pp_pd_send_ended_here(self: Scheduler, req: Req) -> bool:
        """Nothing this stage enqueued of req (KV chunks, a released parked state) is
        queued or in flight, counted by the transfer worker, not read from the room's
        status. The kind says no more will be enqueued (_pp_pd_release_kind)."""
        sender = req.disagg_kv_sender
        return isinstance(sender, FakeKVSender) or sender.kv_mgr.room_sends_ended(
            req.bootstrap_room
        )

    @staticmethod
    def _pp_pd_se_key(req: Req) -> str:
        return f"se:{req.bootstrap_room}:{req.disagg_round}"

    def _pp_pd_publish_ended(self: Scheduler) -> None:
        """Stages 1..n-1, each pass: report in the PP consensus store (its own thread
        replicates it to PP0) every inflight request with a release kind whose sends
        here ended. A fact, not a decision: nothing is freed before PP0 names it.
        (SGLANG_PP_PD_RELEASE_OWN_SEND: PP0 names a bound request on its own send.)"""
        store = self._pp_se_store
        for req in self.disagg_prefill_inflight_queue:
            if req.disagg_se_published or req.disagg_release_named:
                continue
            kind = self._pp_pd_release_kind(req)
            if (
                kind is not None
                and not (kind in ("release", "kv") and self._pp_release_own)
                and self._pp_pd_send_ended_here(req)
            ):
                store[self._pp_pd_se_key(req)] = 1
                req.disagg_se_published = True

    def _pp_pd_name_ready(self: Scheduler) -> List[int]:
        """PP0, before the release relay: per inflight request, 1 if it has a release
        kind, its sends here ended and every other stage reported its own ended; with
        SGLANG_PP_PD_RELEASE_OWN_SEND a bound request needs only its sends here."""
        store = self._pp_se_store
        votes = []
        for req in self.disagg_prefill_inflight_queue:
            if req.disagg_release_named:
                # SGLANG_PP_PD_RELEASE_STATE_AT_SEND: a released request names only its working slot, on PP0's own
                # state send (stage k reaches this pass after PP0 did, so after STATE_DST reached it too).
                votes.append(int(self._pp_stas and self._pp_stas_ready(req)))
                continue
            kind = self._pp_pd_release_kind(req)
            if kind == "kv":
                # PP0's own load verdict (it has no upstream): judged and good.
                kind = (
                    kind
                    if self._pp_kv_vote and not req.wd_unjudged and not req.wd_taint
                    else None
                )
            votes.append(
                int(
                    kind is not None
                    and self._pp_pd_send_ended_here(req)
                    and (
                        (kind in ("release", "kv") and self._pp_release_own)
                        or all(v == 1 for v in store.collect(self._pp_pd_se_key(req))[1:])
                    )
                )
            )
        return votes

    def _pp_pd_forget_se(self: Scheduler, req: Req) -> None:
        if getattr(req, "disagg_se_published", False):
            req.disagg_se_published = False
            self._pp_se_store.pop(self._pp_pd_se_key(req), None)

    def _pp_pd_note_named(self: Scheduler, req: Req) -> None:
        stats = self._pp_local_release_stats
        stats["named"] += 1
        if req.disagg_result_pass is not None:
            lag = self._pp_release_pass - req.disagg_result_pass
            stats["lag_sum"] += lag
            stats["lag_max"] = max(stats["lag_max"], lag)

    def _pp_pd_release_named(self: Scheduler, named: List[Req]) -> None:
        """Every stage, at the pass PP0 named them, after the consensus polls (which end
        any of them first): free what waited for every stage's send to end."""
        queue = self.disagg_prefill_inflight_queue
        here = {id(req) for req in queue}
        aborted = []
        for req in named:
            if id(req) not in here:
                continue
            if req.disagg_release_named:
                # (named for its working slot only: PP0 votes nothing else for a released request)
                if not req.disagg_abort_due:
                    self._pp_free_state_at_send(req)
                continue
            kind = self._pp_pd_release_kind(req)
            if kind == "abort":
                if req.disagg_fail_pass == self._pp_release_pass:
                    # PP0 named its earlier kind before this pass's consensus failed it.
                    continue
                aborted.append(req)
            elif kind == "void" and req.wd_void_pass == self._pp_release_pass:
                continue  # PP0 named its "kv" before this pass's verdict voided it
            elif kind == "kv":
                self._pp_pd_free_kv(req)
                if self._pp_rowf:
                    self._pp_free_row(req)
                continue
            req.disagg_release_named = True
            self._pp_pd_forget_se(req)
            self._pp_pd_note_named(req)
            if kind == "release":
                if req.finished_reason is None:
                    # The mamba checkpoint takes a finished request; consensus sets the final reason.
                    req.finished_reason = FINISH_LENGTH(length=0)
                if self._pp_release_own and not self._pp_pd_send_ended_here(req):
                    wait = req.disagg_kv_sender.kv_mgr.send_wait(req.bootstrap_room)
                    if wait is not None:
                        # Named on PP0's own send: this stage's may still read the ids it frees.
                        self.tree_cache.forward_clock.taint_send(wait)
                        self._pp_local_release_stats["own_send_late"] += 1
                self._apply_deferred_frees(req)
                # SGLANG_PD_MAMBA_STATE_LAST: its final state may still wait for STATE_DST.
                req.disagg_hold_mamba = req.disagg_kv_sender.kv_mgr.mamba_state_last
                release_kv_cache(req, self.tree_cache, checkpoint=True)
                req.disagg_hold_mamba = False
                req.disagg_locally_released = True
                self._pp_note_row_life(req, named=True)
                self._count_local_release()
        if aborted:
            gone = {id(req) for req in aborted}
            self.disagg_prefill_inflight_queue = [r for r in queue if id(r) not in gone]
            self._pp_pd_retire_aborted(aborted)

    def _pp_pd_free_kv(self: Scheduler, req: Req, at_forward: bool = False) -> None:
        """Every stage, at the pass PP0 named req's "kv" (SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT): free its KV pages
        only. Its own send may still read them (held behind it, as a release); its own failed load may still write
        them (held until the linker's quarantine says that load is quiet, and so is every later free of it).
        ``at_forward`` (SGLANG_PP_PD_RELEASE_KV_AT_FORWARD, before the result): a send not posted yet holds them too."""
        stats = self._pp_local_release_stats
        clock = self.tree_cache.forward_clock
        wait = None
        if at_forward and self._pp_kvf_unposted(req):
            wait = PostWait(
                lambda: not self._pp_kvf_unposted(req) and self._pp_pd_send_ended_here(req),
                lambda: self._pp_kvf_drive(req),
            )
            stats["kvf_unposted"] += 1
        elif not self._pp_pd_send_ended_here(req):
            wait = req.disagg_kv_sender.kv_mgr.send_wait(req.bootstrap_room)
            if wait is not None:
                if not at_forward:
                    clock.taint_send(wait)
                stats["own_send_late"] += 1
        if req.wd_own_bad or req.wd_unjudged:
            req.wd_load_wait = self.tree_cache.quarantine_local(req.rid)
            stats["kv_load_held"] += req.wd_load_wait is not None
        stats["kvf_freed" if at_forward else "kv_freed"] += 1
        # (before its result only its own pages wait for its send: nothing of the tree is unlocked)
        with clock.holding(wait if at_forward else None):
            stats["kv_freed_tokens"] += free_kv_pages(req, self.tree_cache)
        admitted = getattr(req, "disagg_row_at", None)
        if admitted is not None:
            (self._pp_kvf_lives if at_forward else self._pp_kv_lives).append(time.monotonic() - admitted)

    def _pp_kvf_ready(self: Scheduler, req: Req) -> bool:
        """SGLANG_PP_PD_RELEASE_KV_AT_FORWARD, from relayed state only (alike on every stage at a pass): a bound,
        early-sent request whose KV may go before its result."""
        return not (
            req.disagg_abort_due
            or req.wd_void
            or req.disagg_kv_freed
            or req.pending_bootstrap
            or req.return_routed_experts
            or req.rid not in self.disagg_prefill_early_sent_rids
        )

    def _pp_kvf_unposted(self: Scheduler, req: Req) -> bool:
        """This stage's last-chunk send of req is still to be posted (its forward or its load's verdict pending)."""
        return req.disagg_admit_stash is not None or any(
            r is req for entry in self.disagg_prefill_early_send_pending for _, r in entry[3]
        )

    def _pp_kvf_names(self: Scheduler) -> List[str]:
        """PP0, before the release relay: the launched, not yet resulted requests whose KV it names now: its own
        forward of the last chunk ended (event query), its own load verdict is good, its own send posted and ended."""
        if not self._pp_kv_vote:
            return []
        clock = self.tree_cache.forward_clock
        return [
            rid
            for rid, req in self._pp_kvf_open.items()
            if self._pp_kvf_ready(req)
            and not is_aborted(req)
            and not req.wd_unjudged
            and not req.wd_taint
            and clock.done(*req.fsf_forward)
            and not self._pp_kvf_unposted(req)
            and self._pp_pd_send_ended_here(req)
        ]

    def _pp_kvf_apply(self: Scheduler, rids: List[str]) -> None:
        """Every stage, at the relayed pass (after this pass's load verdicts): free the KV pages of the requests PP0
        named. This stage launched their last chunk at this pass or earlier (same pass index on every stage); its
        own forward, send and failed or unjudged load hold the pages (counted free: the replay sees the same)."""
        for rid in rids:
            req = self._pp_kvf_open.get(rid)
            assert req is not None, f"KV named for {rid}, not launched here"
            if not self._pp_kvf_ready(req):
                continue  # this pass's verdict voided it after PP0 voted
            del self._pp_kvf_open[rid]
            if self._pp_admit_before_credit:
                self._pp_kvf_named_through = max(
                    self._pp_kvf_named_through, req.disagg_kvf_iter
                )
            self._pp_pd_free_kv(req, at_forward=True)
            # (its row goes at its result: the state store detaches its end state from the row until then)
            req.disagg_row_due = self._pp_rowf

    def _pp_kvf_drive(self: Scheduler, req: Req) -> None:
        """An allocation needs req's held pages before this stage posted its send: do now what its result would
        (its forward waited, its load judged, the early sends up to it flushed), then wait for that send."""
        if self._pp_kvf_unposted(req):
            self._pp_kvf_post(req)
        wait = req.disagg_kv_sender.kv_mgr.send_wait(req.bootstrap_room)
        if wait is not None:
            wait.wait_host()

    def _pp_kvf_post(self: Scheduler, req: Req) -> None:
        req.fsf_forward[1].synchronize()
        if self._wd_on:
            self._wd_judge(req.disagg_kvf_iter)
        self._pp_pd_flush_early_sends(req.disagg_kvf_iter)

    def _pp_free_rows_due(self: Scheduler, batch: ScheduleBatch) -> None:
        """Every stage, after batch's result (the same micro-batch at the same pass index everywhere): the rows of
        the requests whose KV went before it (SGLANG_PP_PD_RELEASE_ROW_AT_FORWARD)."""
        for req in batch.reqs:
            if req.disagg_row_due:
                req.disagg_row_due = False
                self._pp_free_row(req)

    def _pp_free_row(self: Scheduler, req: Req) -> None:
        """Every stage, at a pass decided from relayed state (its KV named and its result here): free its row and
        stale track slot (``free_row_early``). Held like its KV pages: behind its own forward, its own send (which
        reads the page and state indices through the row at its post: one not posted yet is posted first) and its
        own failed or unjudged load; counted free, so an allocation that takes one waits on the host, never a stream
        behind the transfer worker."""
        if not req.kv.holds_kv or not req.disagg_kv_freed or req.disagg_abort_due or req.wd_void:
            return  # (an abort or a void this pass releases it whole)
        stats = self._pp_local_release_stats
        clock = self.tree_cache.forward_clock
        if self._pp_kvf_unposted(req):
            # (the result flushed its sends; a send posted later would read the next owner's row)
            self._pp_kvf_post(req)
            stats["rowf_posted_now"] += 1
            assert not self._pp_kvf_unposted(req), f"{req.rid}: its last chunk's send cannot be posted before its row goes"
        wait = None
        if not self._pp_pd_send_ended_here(req):
            wait = req.disagg_kv_sender.kv_mgr.send_wait(req.bootstrap_room)
        stats["rowf_send_held"] += wait is not None
        with clock.request(req.fsf_forward), clock.holding(wait), clock.holding(req.wd_load_wait):
            stats["rowf_slots"] += free_row_early(req, self.tree_cache)
        stats["rowf_freed"] += 1
        admitted = req.disagg_row_at
        if admitted is not None:
            self._pp_rowf_lives.append(time.monotonic() - admitted)
            req.disagg_row_at = None

    def _pp_stas_ready(self: Scheduler, req: Req) -> bool:
        """PP0: a released request's working slot waits for nothing here: no abort, and its own state send ended
        (every job posted and done, no state parked for a STATE_DST)."""
        sender = req.disagg_kv_sender
        return (
            req.disagg_held_mamba is not None
            and not req.disagg_abort_due
            and not isinstance(sender, FakeKVSender)
            and sender.kv_mgr.room_state_ended(req.bootstrap_room)
        )

    def _pp_free_state_at_send(self: Scheduler, req: Req) -> None:
        """Every stage, at the pass PP0 named a released request's working slot (SGLANG_PP_PD_RELEASE_STATE_AT_SEND):
        free the slots held for its state send. Held behind this stage's own state send (host-checked; the slot is
        counted free, so the replay sees the same on every stage), as the release's frees are behind its KV send."""
        stats = self._pp_local_release_stats
        wait = req.disagg_kv_sender.kv_mgr.state_wait(req.bootstrap_room)
        stats["stas_freed"] += 1
        stats["stas_held"] += wait is not None
        stats["stas_slots"] += len(req.disagg_held_mamba)
        with self.tree_cache.forward_clock.holding(wait):
            self._free_held_mamba(req)
        if req.disagg_state_at is not None:
            self._pp_stas_lives.append(time.monotonic() - req.disagg_state_at)
            req.disagg_state_at = None

    def _free_held_mamba(self: Scheduler, req: Req) -> None:
        """When req leaves prefill (the relayed consensus, or an abort), alike on every
        stage: free the mamba slots held for a state send (SGLANG_PD_MAMBA_STATE_LAST)."""
        if req.disagg_held_mamba is not None:
            clock, wait = self.tree_cache.forward_clock, None
            if self._pp_stas and not isinstance(req.disagg_kv_sender, FakeKVSender):
                # (a round that failed after its release: this stage's own state job may still run)
                wait = req.disagg_kv_sender.kv_mgr.send_wait(req.bootstrap_room)
            with clock.holding(wait), clock.holding(req.wd_load_wait):
                for mamba_index in req.disagg_held_mamba:
                    if isinstance(mamba_index, QuarantinedMamba):
                        mamba_index.retire(self.req_to_token_pool, load=False)
                    else:
                        self.req_to_token_pool.mamba_allocator.free(mamba_index.unsqueeze(0))
            req.disagg_held_mamba = None

    def _pp_note_row_life(self: Scheduler, req: Req, *, named: bool) -> None:
        """A request's row (and its KV) freed here: admission to now, for the 60-s line."""
        admitted = getattr(req, "disagg_row_at", None)
        if admitted is not None:
            self._pp_row_lives[named].append(time.monotonic() - admitted)
            req.disagg_row_at = None

    def _pp_log_row_life(self: Scheduler) -> None:
        """With the admission stats, every 60 s: row life of the rows freed since (named at
        PP0's word, or at the consensus), and what the admissions since were told."""
        consensus, named = self._pp_row_lives
        self._pp_row_lives = ([], [])
        rowf = sorted(self._pp_rowf_lives or ())
        if rowf:
            self._pp_rowf_lives = []
        both = sorted(named + consensus + rowf)
        q = lambda v, p: f"{v[int(p * (len(v) - 1))]:.3f}" if v else "-"
        noted, now, parked = self._pp_row_counts_logged
        self._pp_row_counts_logged = (
            self._pp_admit_noted,
            self._pp_ready_now_noted,
            self._pp_admit_parked,
        )
        kv = ""
        if self._pp_kv_lives is not None:
            lives, self._pp_kv_lives = sorted(self._pp_kv_lives), []
            kv = (
                f"; {len(lives)} KV freed before the PP-wide verdict, admission to KV free "
                f"p50 {q(lives, 0.5)} p90 {q(lives, 0.9)} s"
            )
        if self._pp_kvf_lives is not None:
            lives, self._pp_kvf_lives = sorted(self._pp_kvf_lives), []
            kv += (
                f"; {len(lives)} KV freed before the result, admission to KV free "
                f"p50 {q(lives, 0.5)} p90 {q(lives, 0.9)} s"
            )
        if self._pp_rowf:
            kv += f"; {len(rowf)} rows freed at the forward, admission to free p50 {q(rowf, 0.5)} p90 {q(rowf, 0.9)} s"
        if self._pp_stas:
            st, self._pp_stas_lives = sorted(self._pp_stas_lives), []
            kv += (
                f"; {len(st)} working state slots freed at their own state send, admission to free "
                f"p50 {q(st, 0.5)} p90 {q(st, 0.9)} s"
            )
        logger.info(
            "PP PD row life (last 60 s): %d rows freed, %d at a named pass, %d at the "
            "consensus; admission to free p50 %s p90 %s s (named p50 %s, consensus p50 %s); "
            "%d admitted, %d told decode at admission (published room), %d parked "
            "(result before decode's destinations)%s.",
            len(both),
            len(named),
            len(consensus),
            q(both, 0.5),
            q(both, 0.9),
            q(sorted(named), 0.5),
            q(sorted(consensus), 0.5),
            self._pp_admit_noted - noted,
            self._pp_ready_now_noted - now,
            self._pp_admit_parked - parked,
            kv,
        )

    def _count_local_release(self: Scheduler) -> None:
        stats = self._pp_local_release_stats
        stats["released"] += 1
        now = time.monotonic()
        if (
            stats["released"] == 1
            or stats["released"] % 4096 == 0
            or now - self._pp_release_logged_at >= 60
        ):
            self._pp_release_logged_at = now
            queue = self.disagg_prefill_inflight_queue
            freed = sum(
                1 for r in queue if getattr(r, "disagg_locally_released", False)
            )
            logger.info(
                "PP PD prefill release: %d requests freed at the pass PP0 named them "
                "(%s); %d named in all, release passes from result "
                "to naming %.2f mean, %d max; %d concluded Failed after the free; "
                "inflight %d, %d still holding rows%s.",
                stats["released"],
                "PP0's own send ended" if self._pp_release_own else "every stage's send ended",
                stats["named"],
                stats["lag_sum"] / max(stats["named"], 1),
                stats["lag_max"],
                stats["consensus_failed"],
                len(queue),
                len(queue) - freed,
                (
                    f"; {stats['own_send_late']} freed while this stage's own send still ran"
                    if self._pp_release_own
                    else ""
                )
                + (self._pp_kv_line() if self._pp_kv_own else ""),
            )

    def _pp_kv_line(self: Scheduler) -> str:
        stats, clock = self._pp_local_release_stats, self.tree_cache.forward_clock.stats
        return (
            f"; KV freed before the PP-wide verdict: {stats['kv_freed']} requests, "
            f"{stats['kv_freed_tokens']} tokens; voided after that: {stats['kv_voided']}; pages held "
            f"behind a failed load: {stats['kv_load_held']}; host waits {clock['load_host_waits']} "
            f"({clock['load_host_wait_us'] / 1000:.1f} ms)"
        ) + (
            f"; KV freed before the result: {stats['kvf_freed']} requests, {stats['kvf_unposted']} before this "
            f"stage posted its send (host waits {clock['kvf_host_waits']}, {clock['kvf_host_wait_us'] / 1000:.1f} ms)"
            if self._pp_kvf
            else ""
        ) + (
            f"; rows freed at the forward: {stats['rowf_freed']}, {stats['rowf_slots']} stale track slots, "
            f"{stats['rowf_send_held']} behind this stage's own send, {stats['rowf_posted_now']} posted at the free"
            if self._pp_rowf
            else ""
        ) + (
            f"; working slots freed at the state send: {stats['stas_freed']} requests, {stats['stas_slots']} slots, "
            f"{stats['stas_held']} behind this stage's own state send"
            if self._pp_stas
            else ""
        )

    def _forget_early_sent(self: Scheduler, req: Req) -> bool:
        """Whether req's last chunk was set at its launch (or binding) to leave at
        forward completion (_pp_pd_early_send_last_chunks); forgets it."""
        if req.rid not in self.disagg_prefill_early_sent_rids:
            return False
        self.disagg_prefill_early_sent_rids.discard(req.rid)
        return True

    def send_kv_chunk(
        self,
        req: Req,
        last_chunk: bool = False,
        end_idx: Optional[int] = None,
    ) -> None:
        if last_chunk and getattr(req, "disagg_settle_deferred", False):
            self.disagg_prefill_early_sent_rids.discard(req.rid)
            return  # Sent at forward completion; its frees wait in the inflight queue.
        if last_chunk and self._forget_early_sent(req):
            return  # Sent when this stage's forward of it completed.
        computer: Optional[KvChecksumComputer] = self.kv_checksum_computer
        if last_chunk and computer is not None:
            if is_health_check_req(req):
                digest = signature = 0
            else:
                if end_idx is None:
                    end_idx = min(req.extend_end, len(req.origin_input_ids))
                # Only the pages this prefill sends; decode digests the same
                # range of its row, past the prefix it promised at bootstrap.
                start_idx = req.disagg_decode_prefix_len
                page_indices_gpu = page_indices_for_request(
                    self, req, end_idx, start_idx=start_idx
                )
                state_indices = state_indices_for_request(
                    self, req, end_idx, start_idx=start_idx
                )
                digest = computer.compute(page_indices_gpu, state_indices)
                signature = self.disagg_prefill_bootstrap_queue.kv_checksum_signature
            self.disagg_metadata_buffers.set_kv_checksum(req, digest, signature)
        # PD local result: an earlier stage holds a placeholder token; the last
        # stage alone writes decode's aux.
        self._send_kv_chunk(
            req,
            last_chunk=last_chunk,
            end_idx=end_idx,
            send_aux=not (
                self._pp_pd_local_placeholder
                or getattr(req, "disagg_aux_placeholder", False)
            ),
        )

    def _send_kv_chunk(
        self: Scheduler,
        req: Req,
        last_chunk: bool = False,
        end_idx: Optional[int] = None,
        first_output_id: Optional[int] = None,
        send_aux: bool = True,
    ) -> None:
        """
        Send a prefilled chunk to the decode server.
        first_output_id / send_aux: a last chunk sent before the result appends the
        first token (see _pp_pd_early_send_last_chunks).
        """
        if req.wd_unjudged and not last_chunk:
            return  # Its load has no verdict here yet (_wd_judge): a later send covers these rows.
        if req.wd_hold_sends:
            if last_chunk and hasattr(req.disagg_kv_sender, "hold_last_chunk"):
                # Unsent, it still starts this round's transfer timeout here.
                req.disagg_kv_sender.hold_last_chunk()
            return  # This stage's KV of the round is void, or decode has it (_wd_*).
        page_size = self.token_to_kv_pool_allocator.page_size
        start_idx = req.start_send_idx
        transfer_input_len = len(req.origin_input_ids)
        end_idx = (
            end_idx if end_idx is not None else min(req.extend_end, transfer_input_len)
        )

        if not last_chunk:
            if clamp_nonfinal_kv_send_enabled():
                end_idx = clamp_kv_send_end(req, self.tree_cache, end_idx=end_idx)
            # if not the last chunk and the last page is partial, delay the last partial page to the next send
            end_idx = end_idx - end_idx % page_size
            if self.enable_staging:
                # Staging identifies chunks positionally against a uniform
                # prefetched grid, so non-last sends must end on a grid
                # boundary; the remainder rides with the next send.
                grid_tokens = staging_grid_tokens(
                    get_schedule().chunked_prefill_size, page_size
                )
                base = req.disagg_decode_prefix_len
                end_idx = base + ((end_idx - base) // grid_tokens) * grid_tokens

        if end_idx < start_idx:
            logger.debug(
                "send_kv_chunk skip: rid=%s start_send_idx=%s end_idx=%s",
                req.rid,
                start_idx,
                end_idx,
            )
            return

        sender = req.disagg_kv_sender
        async_indices = (
            # Only Mooncake's worker consumes the async host snapshots under
            # indices_event. Other backends keep synchronous .cpu().numpy().
            getattr(sender, "supports_host_tensor_indices", False)
            and get_disagg().disaggregation_transfer_backend == "mooncake"
            # KV-sharded sends filter host values before enqueueing them.
            # Preserve the existing CP transfer compatibility gate as well.
            and getattr(sender.kv_mgr, "kv_shard_size", 1) == 1
            and not (
                sender.kv_mgr.enable_all_cp_ranks_for_transfer
                and not get_parallel().enable_dsa_cache_layer_split
            )
        ) or (
            # Rig only: the fake sender reads no index values, so it can take the
            # Mooncake readback path and skip a sync production never pays.
            isinstance(sender, FakeKVSender)
            and sender.supports_host_tensor_indices
        )

        def _host_indices(indices):
            if async_indices:
                # NumPy retains the pinned tensor storage without reading it.
                # The transfer worker waits on indices_event before consuming
                # either KV pages or state indices. Resolve mappings here so
                # PP and pending-bootstrap sends use the same readback path.
                return async_d2h(indices).numpy()
            return indices.cpu().numpy()

        def _page_indices(indices):
            return _host_indices(indices[::page_size] // page_size)

        state_indices: Optional[List] = None
        if last_chunk:
            if send_aux:
                self.disagg_metadata_buffers.set_buf(req, first_output_id)

            # Most state payloads read token-pool rows and should match the KV
            # range actually materialized on prefill. C128 state is request
            # scoped, so its transfer index must use the logical input length
            # that decode used to register the destination row.
            seq_len = min(req.extend_end, transfer_input_len)
            c128_seq_len = transfer_input_len

            def _mamba_payload():
                return [
                    _host_indices(
                        self.req_to_token_pool.translate_mamba_indices(
                            self.req_to_token_pool.req_index_to_mamba_index_mapping[
                                req.kv.req_pool_idx
                            ]
                        )
                    )
                ]

            def _swa_payload():
                kvcache = self.token_to_kv_pool_allocator.get_kvcache()
                request_window = kvcache.request_window
                # Under encoder replay the scheduler is not hybrid SWA and keeps no
                # window size; the pool holds it.
                window_size = (
                    self.sliding_window_size
                    if request_window is None
                    else kvcache.sliding_window
                )
                window_start = max(req.disagg_decode_prefix_len, seq_len - window_size)
                window_start = (window_start // page_size) * page_size
                if request_window is not None:
                    return request_window.page_indices(
                        int(req.kv.req_pool_idx), window_start, seq_len
                    )
                window_kv_indices_full = self.req_to_token_pool.req_to_token[
                    req.kv.req_pool_idx, window_start:seq_len
                ]
                window_kv_indices_swa = (
                    self.token_to_kv_pool_allocator.translate_swa_indices_for_transfer(
                        window_kv_indices_full
                    )
                )
                return _page_indices(window_kv_indices_swa)

            def _full_kv_pages_payload():
                kv_indices_full = self.req_to_token_pool.req_to_token[
                    req.kv.req_pool_idx, :seq_len
                ]
                return _page_indices(kv_indices_full)

            def _minimax_payload():
                return minimax_index_transfer_pages(
                    self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :seq_len],
                    page_size=page_size,
                    prefix_len=req.disagg_decode_prefix_len,
                )

            def _dsa_pages_payload():
                # Decode already holds the indexer rows of the prefix it cached
                # (decode_prefix_len, page-aligned), and its rows for a prefix
                # still being restored point at no page yet: send only the
                # suffix, positionally matching decode's _dsa_pages_payload.
                return _page_indices(
                    self.req_to_token_pool.req_to_token[
                        req.kv.req_pool_idx, req.disagg_decode_prefix_len : seq_len
                    ]
                )

            def _dsa_tail_payload():
                return get_dsa_tail_state_indices(
                    self.token_to_kv_pool_allocator.get_kvcache(),
                    req.kv.req_pool_idx,
                    seq_len,
                )

            def _qsa_pending_payload():
                # Raw index-K/RoPE state is one full compression-group ring per
                # request, addressed by the request-pool slot rather than KV pages.
                return get_qsa_pending_state_indices(req)

            def _swa_ring_payload():
                # Unified_kv SWA ring rows (req_pool_idx*ring_stride + pos%ring_stride)
                # for the last `window` positions, in ascending position order so
                # decode (its own req_pool_idx) matches positionally.
                _pool = self.token_to_kv_pool_allocator.get_kvcache()
                ring_stride = _pool.unified_swa_ring_size
                window_size = _pool.unified_swa_window
                window_start = max(0, seq_len - window_size)
                positions = np.arange(window_start, seq_len, dtype=np.int64)
                state_slot = int(req.kv.req_pool_idx)
                ring_rows = state_slot * ring_stride + (positions % ring_stride)
                return ring_rows.astype(np.int32)

            def _request_state_payload():
                kvcache = self.token_to_kv_pool_allocator.get_kvcache()
                return kvcache.request_state_transfer_indices(
                    int(req.kv.req_pool_idx), c128_seq_len
                )

            def _draft_ring_payload():
                ring = get_draft_kv_ring()
                if ring is None:
                    return None
                return ring.transfer_rows(int(req.kv.req_pool_idx), seq_len)

            def _request_row_payload():
                return np.array([req.kv.req_pool_idx], dtype=np.int32)

            state_types = (
                self.disagg_prefill_bootstrap_queue.kv_manager.kv_args.state_types
            )
            payloads = {
                StateType.MAMBA: _mamba_payload,
                StateType.QSA_PENDING: _qsa_pending_payload,
                StateType.QSA_COMPRESSED: _full_kv_pages_payload,
                StateType.SWA: _swa_payload,
                StateType.DSA: _dsa_pages_payload,
                StateType.DSA_TAIL: _dsa_tail_payload,
                StateType.MINIMAX_INDEX_K: _minimax_payload,
                StateType.MINIMAX_DENSE_KV: _full_kv_pages_payload,
                StateType.SWA_RING: _swa_ring_payload,
                StateType.DRAFT_RING: _draft_ring_payload,
                StateType.DSV4_REQUEST_STATE: _request_state_payload,
                StateType.REQUEST_ROW: _request_row_payload,
                StateType.BLOCK_SCALE: _full_kv_pages_payload,
                StateType.BLOCK_SCALE_SWA: _swa_payload,
            }
            if _is_npu and isinstance(
                self.token_to_kv_pool_allocator.get_kvcache(),
                DeepSeekV4TokenToKVPool,
            ):
                from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
                    dsv4_state_payloads,
                )

                payloads.update(
                    dsv4_state_payloads(
                        self.req_to_token_pool,
                        req.kv.req_pool_idx,
                        seq_len,
                        page_size,
                        prefix_len=req.disagg_decode_prefix_len,
                    )
                )
            state_indices = [
                payloads[st]() if st in payloads else None for st in state_types
            ]

        # SGLANG_PP_PD_FENCE_TRANSFER_READS: stamped at the PP launch of the micro-batch that last computed the rows.
        fence_event = (
            getattr(req, "disagg_forward_event", None)
            if getattr(self, "_pp_fence_reads", False)
            else None
        )
        transfer_chunk_tokens = req.disagg_kv_sender.get_max_transfer_tokens()
        if self.enable_staging:
            # One sender.send per grid slot; the sender's cumulative page
            # counter marks only the final sub-send of the final chunk as
            # is_last, routing aux/state correctly.
            transfer_chunk_tokens = staging_grid_tokens(
                get_schedule().chunked_prefill_size, page_size
            )
        if transfer_chunk_tokens is not None:
            # Prefill cache hits can leave more KV to transfer than the DCP pack buffer holds.
            segments = compute_grid_segments(
                start_idx,
                end_idx,
                req.disagg_decode_prefix_len,
                transfer_chunk_tokens,
            )
        else:
            segments = [(start_idx, end_idx)]

        for seg_start, seg_end in segments:
            is_final_segment = seg_end == end_idx
            raw_kv_indices = self.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, seg_start:seg_end
            ]
            # Unified memory: req_to_token holds VIRTUAL ids; the transfer needs
            # physical ones. Per segment, since each is its own gather.
            kv_indices = (
                self.token_to_kv_pool_allocator.translate_kv_indices_for_transfer(
                    raw_kv_indices
                )
            )
            indices_event = None
            if async_indices:
                # The schedule stream may wait on the in-flight forward; move the
                # D2H wait to the transfer worker so scheduling can continue.
                page_indices_dev = kv_indices[::page_size] // page_size
                page_indices = async_d2h(page_indices_dev)
                indices_event = torch.cuda.Event()
                indices_event.record(torch.cuda.current_stream())
            else:
                page_indices = kv_to_page_indices(kv_indices, page_size)
            segment_is_last = last_chunk and is_final_segment
            if not sender.should_send_kv_chunk(len(page_indices), segment_is_last):
                continue
            send_state_indices = state_indices if segment_is_last else None
            aux_kwargs = {} if send_aux else {"send_aux": False}
            if fence_event is not None:
                # send() consumes the event per call: every segment waits for the forward that wrote its rows.
                sender._early_send_wait_event = fence_event
                stats = _PP_FENCE_STATS
                stats["fenced_segments"] += 1
                if not fence_event.query():
                    stats["unready_segments"] += 1
                    if not last_chunk:
                        stats["unready_middle"] += 1
            if indices_event is not None:
                sender.send(
                    page_indices,
                    send_state_indices,
                    num_kv_tokens=seg_end - seg_start,
                    indices_event=indices_event,
                    **aux_kwargs,
                )
            else:
                sender.send(
                    page_indices,
                    send_state_indices,
                    num_kv_tokens=seg_end - seg_start,
                    **aux_kwargs,
                )
        req.start_send_idx = end_idx
        # A last chunk needs no entry: every `last_chunk=True` call site has
        # already put the request on `disagg_prefill_inflight_queue`.
        if last_chunk:
            self.disagg_prefill_pending_chunk_rids.discard(req.rid)
            if req.wd_pending:
                req.wd_posted = True  # (its void round's send must end first: _wd_requeue)
        else:
            self.disagg_prefill_pending_chunk_rids.add(req.rid)

    def optimistic_release_and_requeue(self: Scheduler, req: Req) -> None:
        """Release KV cache and requeue an optimistic prefill request."""
        max_attempts = get_disagg().optimistic_prefill_attempts
        uses_write_through_cache = _uses_write_through_cache(self.tree_cache)
        if not uses_write_through_cache:
            checkpoint_kv_cache(req, self.tree_cache)
        # The cached prefix is evictable once the KV is released. Its length
        # (capped at what a retry can match) seeds the retry's storage baseline,
        # so an evicted prefix is looked up in L3 once before it is recomputed.
        yielded_prefix_len = (
            0
            if req.skip_radix_cache_insert
            else min(
                req.kv.cache_protected_len,
                req._compute_max_prefix_len(len(req.full_untruncated_fill_ids)),
            )
        )
        # The request is requeued, not aborted: keep its multimodal inputs (the
        # re-prefill embeds its image tokens again) and its streaming session.
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
        # The checkpoint above already handed the prefill KV to the tree; the
        # request is not finished, so the release only frees the rest.
        release_kv_cache(req, self.tree_cache, checkpoint=False)
        req.reset_for_retract()
        req.output_ids = array("q")
        req.start_send_idx = 0
        self.clear_pending_chunk_send(req)  # re-sends from scratch
        req.tmp_end_idx = -1
        req.disagg_decode_prefix_len = 0
        req.early_send_prefix_end = None
        req.hidden_states_tensor = None
        req.output_dsa_topk_indices = None
        req.pending_bootstrap = True
        req.time_stats.reset_prefill_retry_time()
        req.advance_cache_request_handle()
        # A fresh lookup budget for the new attempt, as after a retraction.
        req.storage_prefetch_retry_attempts = 0
        req.storage_prefetch_last_match_len = yielded_prefix_len or None
        if (
            req.prefill_attempt_count >= max_attempts
            and get_disagg().disaggregation_decode_allocation_policy
            != "prefill_complete"
        ):
            logger.info(
                f"Req {req.rid} exhausted optimistic prefill attempts "
                "falling back to bootstrap queue"
            )
            # Reset it so the next real bootstrap done can be recorded.
            req.time_stats.bootstrap_done_time = 0.0
            maybe_release_metadata_buffer(
                req, self.req_to_metadata_buffer_idx_allocator
            )
            self.disagg_prefill_bootstrap_queue.queue.append(req)
        else:
            req.prefill_attempt_count += 1
            logger.info(
                f"Req {req.rid} optimistic prefill yielded "
                f"({req.prefill_attempt_count}/{max_attempts} attempts used)"
            )
            if self.metrics_reporter.enable_metrics:
                self.metrics_collector.increment_prefill_retries(1)
            req.time_stats.set_wait_queue_entry_time()
            req.arrival_processed_tokens = self.processed_tokens_counter
            self.waiting_queue.insert(0, req)
