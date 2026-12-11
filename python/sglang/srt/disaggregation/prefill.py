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

import hashlib
import logging
import threading
import time
from array import array
from collections import deque
from http import HTTPStatus
from types import MappingProxyType
from typing import TYPE_CHECKING, List, Optional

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
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
from sglang.srt.disaggregation.common.staging_buffer import (
    compute_grid_segments,
    staging_grid_tokens,
)
from sglang.srt.disaggregation.fake.conn import FakeKVSender
from sglang.srt.disaggregation.minimax import minimax_index_transfer_pages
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
from sglang.srt.speculative.dflash_draft_ring import get_draft_kv_ring
from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT,
    FINISH_LENGTH,
    NextBatchPlan,
    Req,
    ScheduleBatch,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome
from sglang.srt.mem_cache.common import (
    checkpoint_kv_cache,
    kv_to_page_indices,
    kv_to_page_num,
    release_kv_cache,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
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
    get_parallel,
    get_schedule,
)
from sglang.srt.utils import is_npu
from sglang.srt.utils.common import async_d2h

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import GenerationBatchResult, Scheduler
    from sglang.srt.mem_cache.memory_pool import KVCache

logger = logging.getLogger(__name__)

# TP=1 yield between polls of a pending result. An initial heuristic rather
# than a tuned value: long enough that the bootstrap, transfer and cache
# threads reliably win the GIL even when the input socket is empty, and far
# below the duration of any prefill forward, so it adds no visible latency.
PREFILL_INPUT_POLL_INTERVAL_S = 0.0001
# Arbitrary bound (a chunk's write takes milliseconds): past it a stuck transfer must not stall the loop.
_FENCE_DRAIN_TIMEOUT_S = 30.0
# SGLANG_PP_PD_FENCE_TRANSFER_READS counters, logged by the PP prefill loop every 60 s.
_FENCE_STATS = {"fenced_segments": 0, "stamped_reqs": 0, "drains": 0, "drain_waits": 0}

_is_npu = is_npu()


def should_force_retry(req: Req) -> bool:
    """Test hook to force a request into optimistic prefill retry."""
    retry_prob = envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.get()
    # Force only before/during the first attempt (count is 1 while it runs).
    if retry_prob <= 0 or req.prefill_attempt_count > 1 or req.is_retracted:
        return False

    digest = hashlib.sha256(str(req.rid).encode()).digest()
    return int.from_bytes(digest[:8], "big") < retry_prob * 2**64


def _uses_write_through_cache(cache: object) -> bool:
    return (
        isinstance(cache, UnifiedRadixCache)
        and cache.cache_controller is not None
        and cache.cache_controller.write_policy == "write_through"
    )


def _send_before_checkpoint(req: Req, cache: object) -> bool:
    """SGLANG_PP_PD_FENCE_TRANSFER_READS: send a computed chunk before its checkpoint, since the checkpoint's
    dedup may rebind req's row to tree slots that a later forward writes, past req's fence;
    the checkpoint's frees then wait for the room's transfer (_apply_deferred_frees)."""
    return (
        getattr(req, "disagg_forward_event", None) is not None
        and not req.pending_bootstrap
        and hasattr(cache, "defer_device_frees")
    )


def _atrium_read_identity(read):
    if isinstance(read, dict):
        return str(read["ref"]), int(read["attempt"])
    if hasattr(read, "ref"):
        return str(read.ref), int(read.attempt)
    return str(read[0]), int(read[1])


class _AtriumPrefillAttempt:
    """Scheduler-owned state, allocated only for an actual external read.

    PASS means the *whole pipeline's* verdict, not one stage's local success.
    Once PASS permits a write it cannot be converted into a cache-read MISS.
    """

    def __init__(self, read):
        self.identity = _atrium_read_identity(read)
        self.reads = [(read, "PENDING")]
        self.pending_forwards = 0
        self.held_rows = 0
        self.retry_begun = False
        self.sealed = False
        self.reset_done = False

    @property
    def status(self):
        if self.retry_begun or any(status == "MISS" for _, status in self.reads):
            return "MISS"
        if any(status == "PENDING" for _, status in self.reads):
            return "PENDING"
        return "PASS"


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

    prefill_start: bool = False
    asks_reservations: bool = False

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
        # prefill_start: requests leave this queue before decode reserves; the
        # waiting queue admits only reserved ones, and PP0 asks for the next ones.
        self.prefill_start = (
            get_disagg().disaggregation_decode_allocation_policy == "prefill_start"
        )
        self.asks_reservations = self.prefill_start and self.pp_rank == 0
        self.reserve_lookahead = envs.SGLANG_DISAGG_PREFILL_START_LOOKAHEAD.get()
        self.reserve_ask_fifo = envs.SGLANG_DISAGG_PREFILL_START_ASK_FIFO.get()
        self._reserve_asks = 0
        self._reserve_log_at = 0.0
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
            return False
        req.metadata_buffer_index = self.req_to_metadata_buffer_idx_allocator.alloc()
        assert req.metadata_buffer_index is not None
        return True

    def finalize_bootstrap(self, req: Req) -> bool:
        """Initialize the sender after bootstrap completes.
        Returns False if no metadata buffer is available (non-terminal)."""
        assert req.pending_bootstrap, "finalize_bootstrap is not idempotent"
        if not self.ensure_metadata_buffer(req):
            return False

        req.time_stats.set_bootstrap_done_time()
        decode_prefix_len = req.disagg_kv_sender.pop_decode_prefix_len()
        req.start_send_idx = decode_prefix_len
        # Base of the staging chunk grid (suffix-relative send coordinates).
        req.disagg_decode_prefix_len = decode_prefix_len
        num_pages = self._num_pages_to_send(req, decode_prefix_len)
        req.disagg_kv_sender.init(num_pages, req.metadata_buffer_index)
        req.pending_bootstrap = False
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

        # prefill_start: pending waiting requests ride the same PP0 poll relay, so
        # every stage finalizes or fails them in the same iteration.
        pending = (
            [r for r in self.scheduler.waiting_queue if r.pending_bootstrap]
            if self.prefill_start and self.pp_size > 1
            else []
        )
        if len(self.queue) == 0 and not pending:
            return []

        if self.pp_size > 1:
            polls = poll_and_all_reduce_prefill_pp(
                [req.disagg_kv_sender for req in self.queue]
                + [req.disagg_kv_sender for req in pending],
                self.scheduler.attn_cp_cpu_group,
                self.scheduler.attn_tp_cpu_group,
                self.scheduler.pp_group,
                self.pp_rank,
                self.pp_size,
                self.pp_poll_sync_work_list,
                window=pp_sync_window(),
            )
        else:
            polls = poll_and_all_reduce_attn_cp_tp_group(
                [req.disagg_kv_sender for req in self.queue],
                self.scheduler.attn_cp_cpu_group,
                self.scheduler.attn_tp_cpu_group,
            )

        if pending:
            self._resolve_pending_waiting(pending, polls[len(self.queue) :])
        for i, (req, poll) in enumerate(zip(self.queue, polls)):
            if poll == KVPoll.Failed:
                self.scheduler.handle_bootstrap_failure(req)
                indices_to_remove.add(i)
            elif poll == KVPoll.Bootstrapping:
                if self.prefill_start:
                    # No metadata buffer yet: finalize_bootstrap takes it once
                    # decode has reserved.
                    bootstrapped_reqs.append(req)
                    indices_to_remove.add(i)
                    req.time_stats.set_wait_queue_entry_time()
                    req.arrival_processed_tokens = (
                        self.scheduler.processed_tokens_counter
                    )
                elif not req.is_retracted and self.can_prefill_before_bootstrap(req):
                    if not self.ensure_metadata_buffer(req):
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

    def _resolve_pending_waiting(self, pending: List[Req], polls: List[int]) -> None:
        failed = set()
        for req, poll in zip(pending, polls):
            if poll == KVPoll.Failed:
                self.scheduler.handle_bootstrap_failure(req)
                failed.add(req)
            elif poll == KVPoll.WaitingForInput:
                # False (no metadata buffer) keeps it pending; it retries next pass.
                self.finalize_bootstrap(req)
        if failed:
            # In place: a caller may already hold the list it will extend.
            self.scheduler.waiting_queue[:] = [
                r for r in self.scheduler.waiting_queue if r not in failed
            ]

    def ask_reservations(self, waiting_queue: List[Req]) -> None:
        """prefill_start, first PP stage: ask decode to reserve the requests that
        come next in admission order, keeping at most reserve_lookahead held
        (reserved and queued, or asked) before their first forward."""
        if not self.asks_reservations:
            return
        held = sum(
            1 for r in waiting_queue if not r.pending_bootstrap or r.disagg_reserve_asked
        )
        order = (
            sorted(waiting_queue, key=lambda r: r.time_stats.wait_queue_entry_time)
            if self.reserve_ask_fifo
            else waiting_queue
        )
        for req in order:
            if held >= self.reserve_lookahead:
                break
            if (
                req.pending_bootstrap
                and not req.disagg_reserve_asked
                and req.disagg_kv_sender.can_request_reservation()
            ):
                req.disagg_kv_sender.request_reservation()
                req.disagg_reserve_asked = True
                self._reserve_asks += 1
                held += 1
        now = time.monotonic()
        if now >= self._reserve_log_at:
            self._reserve_log_at = now + 30.0
            pending = sum(1 for r in waiting_queue if r.pending_bootstrap)
            logger.info(
                "PD prefill_start: waiting %d (reserved %d, pending %d), held %d of "
                "lookahead %d, asks %d",
                len(waiting_queue),
                len(waiting_queue) - pending,
                pending,
                held,
                self.reserve_lookahead,
                self._reserve_asks,
            )

    def release_memory_occupation(self):
        self.queue.clear()
        if hasattr(self.kv_manager, "deregister_buffer_to_engine"):
            self.kv_manager.deregister_buffer_to_engine()

    def resume_memory_occupation(self):
        if hasattr(self.kv_manager, "register_buffer_to_engine"):
            self.kv_manager.register_buffer_to_engine()


class SchedulerDisaggregationPrefillMixin:
    # Class defaults keep the native no-read path to constant checks; no queues,
    # events, locks or per-request retry state are allocated at scheduler boot.
    _atrium_active_attempts = None
    _atrium_forwards = None
    _atrium_results = None
    _atrium_resuming = False
    _atrium_failed_results = None

    def configure_atrium_bridge(self, *, read_quiet) -> None:
        """Bind U7's local read/DMA completion query once, before arming reads."""
        self._atrium_read_quiet = read_quiet

    def arm_atrium_read(self, req: Req, read) -> None:
        """U7 calls at pick, BEFORE cached-prefix, chunk or PP early sends.

        All participating stages must arm the attempt before any can publish a
        PASS verdict. A later chunk inherits the gate even if it reads nothing.
        """
        identity = _atrium_read_identity(read)
        if req.cache_request_handle.attempt_id != identity[1]:
            raise ValueError("Atrium read does not name the current request attempt")
        if not callable(getattr(self, "_atrium_read_quiet", None)):
            raise RuntimeError("configure_atrium_bridge(read_quiet=...) is required")
        state = getattr(req, "_atrium_attempt", None)
        if state is not None and state.identity == identity:
            if any(key == read for key, _ in state.reads):
                return
            if state.status != "PENDING":
                raise RuntimeError("cannot add a read after the attempt verdict")
            state.reads.append((read, "PENDING"))
            return
        if state is not None and not state.reset_done:
            raise RuntimeError("the previous Atrium attempt is still live")
        req.disagg_kv_sender.begin_atrium_read(identity)
        req._atrium_attempt = _AtriumPrefillAttempt(read)
        if self._atrium_active_attempts is None:
            self._atrium_active_attempts = {}
            self._atrium_forwards = {}
        self._atrium_active_attempts[id(req)] = req

    def resolve_atrium_read(self, req: Req, read, status: str) -> bool:
        """Publish a terminal all-stage verdict; stale notices are harmless.

        A stage-local PASS is insufficient: another stage may still reject the
        same attempt. U7 owns that verdict aggregation and the ordered retry relay.
        """
        if status not in ("PENDING", "PASS", "MISS"):
            raise ValueError(f"unknown Atrium verdict: {status}")
        if getattr(req, "_atrium_transfer_failed", False):
            return False
        state = getattr(req, "_atrium_attempt", None)
        if state is None or state.identity != _atrium_read_identity(read) or state.reset_done:
            return False
        for i, (key, previous) in enumerate(state.reads):
            if key != read:
                continue
            if status == "PENDING":
                return True
            if previous != "PENDING" and previous != status:
                raise RuntimeError("Atrium terminal verdict changed")
            state.reads[i] = (key, status)
            if state.status == "MISS":
                self.begin_atrium_retry(req, read)
            elif state.status == "PASS" and not state.held_rows:
                req.disagg_kv_sender.resolve_atrium_read(state.identity, True)
                self._atrium_active_attempts.pop(id(req), None)
            return True
        raise ValueError("Atrium verdict names a read that was not armed")

    def record_atrium_forward(self, batch: ScheduleBatch) -> None:
        """Track only gated requests, using the existing forward/result identity."""
        rows = []
        for req in batch.reqs:
            if id(req) not in self._atrium_active_attempts:
                continue
            state = req._atrium_attempt
            if state.sealed:
                raise RuntimeError("an old Atrium forward crossed the PP retry cutoff")
            state.pending_forwards += 1
            rows.append((req, state))
        if rows:
            self._atrium_forwards[batch.forward_iter] = rows

    def _complete_atrium_forward(self, batch: ScheduleBatch) -> None:
        # Only way? No new fence: use native result completion. Necessary before
        # page reuse; better than a new wait because the existing result owns it.
        for _, state in self._atrium_forwards.pop(batch.forward_iter, ()):
            state.pending_forwards -= 1

    def defer_atrium_result(self, batch, result, blocked):
        """U7 BEFORE-hook boundary; preserve the ORIGINAL batch and result.

        ``blocked`` maps rid to ReadKeys. The native row loop holds each row's
        irreversible work and keeps PP's ordered final-request membership.
        """
        from sglang.srt.managers.scheduler_components.batch_result_processor import (
            AtriumPrefillResult,
        )

        if getattr(result, "_atrium_prefill_result", None) is None:
            for req in batch.reqs:
                if req.rid in blocked and getattr(req, "_atrium_attempt", None) is None:
                    raise RuntimeError("Atrium must arm the attempt before its forward")
            continuation = AtriumPrefillResult(batch, result, blocked)
            result._atrium_prefill_result = continuation
            if self._atrium_results is None:
                self._atrium_results = []
            self._atrium_results.append(continuation)
        return batch, result

    def resume_atrium_results(self) -> None:
        """One nonblocking pass; U7 also calls this after publishing verdicts."""
        if self._atrium_resuming or not self._atrium_results:
            return
        self._atrium_resuming = True
        try:
            for continuation in tuple(self._atrium_results):
                if continuation.prepared is not None:
                    placeholder = self._pp_pd_local_placeholder
                    self._pp_pd_local_placeholder = continuation.prepared[
                        "pp_pd_local_placeholder"
                    ]
                    try:
                        self.process_batch_result_disagg_prefill(
                            continuation.batch, continuation.result
                        )
                    finally:
                        self._pp_pd_local_placeholder = placeholder
            self._atrium_results[:] = [
                item for item in self._atrium_results if not item.complete
            ]
            self.tree_cache.flush_pending_backups()
        finally:
            self._atrium_resuming = False

    def begin_atrium_retry(self, req: Req, read) -> None:
        """Invalidate only this attempt. No D notification, free or requeue."""
        state = getattr(req, "_atrium_attempt", None)
        if state is None or state.identity != _atrium_read_identity(read) or state.reset_done:
            return
        if state.retry_begun:
            return
        req.disagg_kv_sender.resolve_atrium_read(state.identity, False)
        state.retry_begun = True
        self._drop_atrium_early_sends(req)

    def _drop_atrium_early_sends(self, req: Req) -> None:
        pending = getattr(self, "disagg_prefill_early_send_pending", None)
        if pending:
            kept = []
            for forward_iter, ready, first_tokens, rows in pending:
                rows = [(i, other) for i, other in rows if other is not req]
                if rows:
                    kept.append((forward_iter, ready, first_tokens, rows))
            pending.clear()
            pending.extend(kept)
        self.disagg_prefill_early_sent_rids.discard(req.rid)
        self.clear_pending_chunk_send(req)

    def seal_atrium_retry(self, req: Req, read) -> None:
        """U7 calls at the ordered PP cutoff: no more old-attempt launches.

        Local read completion is NOT a pipeline scheduling cutoff. Stage zero
        must stop scheduling this request and relay the cutoff to every stage.
        Already-launched results continue draining through their native slots.
        """
        state = getattr(req, "_atrium_attempt", None)
        if state is None or state.identity != _atrium_read_identity(read) or state.reset_done:
            return
        if not state.retry_begun:
            raise RuntimeError("Atrium retry must begin before its PP cutoff")
        state.sealed = True

    def try_finish_atrium_retry(self, req: Req, read) -> bool:
        """Report local readiness while keeping the old attempt send-blocked.

        U7 gathers readiness from every stage before its shared retry commit.
        True does not reset the sender or make old inflight slots sendable.
        """
        state = getattr(req, "_atrium_attempt", None)
        if getattr(req, "_atrium_transfer_failed", False):
            return False
        if state is None or state.identity != _atrium_read_identity(read):
            return False
        if state.reset_done:
            return True
        if not state.retry_begun or not state.sealed or state.pending_forwards:
            return False
        # Only way? Local acquire queries suffice. Necessary for own DMA lifetime;
        # better than native settling: return False, never wait on the scheduler.
        if not all(self._atrium_read_quiet(key) for key, _ in state.reads):
            return False
        self.resume_atrium_results()
        if state.held_rows:
            return False
        return True

    def commit_atrium_retry(self, req: Req, read) -> bool:
        """Reset at U7's shared PP commit, immediately before cleanup/requeue.

        U7 first gathers every stage's local readiness, then commits, removes
        the old ordered final slot, releases P KV and queues the stage-zero
        miss without an intervening scheduler pass. It keeps the sender, room,
        metadata row and native decode prefix.
        """
        if not self.try_finish_atrium_retry(req, read):
            return False
        state = req._atrium_attempt
        if state.reset_done:
            return True
        self._drop_atrium_early_sends(req)
        if not req.disagg_kv_sender.restart_atrium_attempt(state.identity):
            return False
        req.start_send_idx = req.disagg_decode_prefix_len
        req.tmp_end_idx = -1
        req.early_send_prefix_end = None
        req.disagg_settle_deferred = False
        # There were no native writes; any deferred checkpoint frees belong to
        # this attempt and are safe now, after its forwards and read DMA settled.
        self._apply_deferred_frees(req)
        req.hidden_states_tensor = None
        req.output_dsa_topk_indices = None
        req.time_stats.reset_prefill_retry_time()
        # U7 removes the old final slot at this shared PP retry commit on
        # every stage before it enqueues the successor attempt.
        req._atrium_inflight_slot = False
        req._atrium_recompute_pending = False
        state.reset_done = True
        self._atrium_active_attempts.pop(id(req), None)
        return True

    def _defer_atrium_transfer_failure(
        self, req: Req, *, detached_slot: bool = False, stream_output: bool = True
    ) -> None:
        """Detach a consensus-failed slot without reusing live read destinations.

        This is a real transport/client abort, never an Atrium read MISS. The
        ordered native PP release removes the slot on every stage now; only
        local physical retirement is deferred until its own work is quiet.
        """
        if detached_slot:
            req._atrium_inflight_slot = False
        if getattr(req, "_atrium_transfer_failed", False):
            if not stream_output:
                req._atrium_failure_stream_output = False
            return
        req._atrium_transfer_failed = True
        req._atrium_failure_stream_output = stream_output
        if stream_output:
            prepare_abort(
                req,
                "Prefill transfer failed while an Atrium result was pending",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        if self._atrium_failed_results is None:
            self._atrium_failed_results = []
        self._atrium_failed_results.append(req)

    def _finish_atrium_transfer_failures(self) -> None:
        """Observe local completion once; never wait for a failed peer's read."""
        remaining = []
        retired = []
        for req in self._atrium_failed_results:
            state = req._atrium_attempt
            # Necessary before physical reuse. Existing native result completion
            # plus U7's local DMA query suffice; no new fence or scheduler wait.
            if state.pending_forwards or not all(
                self._atrium_read_quiet(key) for key, _ in state.reads
            ):
                remaining.append(req)
                continue
            self.resume_atrium_results()
            if state.held_rows:
                remaining.append(req)
                continue
            if self._retire_aborted_prefill_result(req):
                req.time_stats.set_completion_time()
                if req._atrium_failure_stream_output:
                    retired.append(req)
                else:
                    # The client-abort path already sent its native response;
                    # retire its non-KV ownership now, without another response.
                    req.release_mm_inputs_on_abort()
                    if req.session is not None and req.session.streaming:
                        req.session.abort_req()
            self._atrium_active_attempts.pop(id(req), None)
        self._atrium_failed_results = remaining
        if retired:
            self.output_streamer.stream_output(
                retired, any(req.return_logprob for req in retired)
            )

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
    # SGLANG_PP_PD_STAGE_RELEASE (set by event_loop_pp_disagg_prefill): a released room first waits for
    # this stage's own transfer; and its counters.
    _pp_stage_release: bool = False
    _pp_stage_release_wait_s: float = 2.0
    # The current release pass's wait deadline (perf_counter), shared by its rooms.
    _pp_stage_release_deadline: Optional[float] = None
    _pp_stage_release_stats: MappingProxyType = MappingProxyType({})
    # SGLANG_PP_PD_FENCE_TRANSFER_READS (set by event_loop_pp_disagg_prefill).
    _pp_fence_reads: bool = False
    # SGLANG_PP_PD_EARLY_SEND_EXTERNAL_LINKER below LANDED, with an external linker
    # (set by event_loop_pp_disagg_prefill).
    _pp_early_send_hold_loaded: bool = False

    def maybe_prefetch_staging_for_batch(self: Scheduler, batch: ScheduleBatch) -> None:
        """Pre-send STAGING_REQ so decode allocates staging during GPU forward."""
        kv_mgr = self.disagg_prefill_bootstrap_queue.kv_manager
        prefetch = getattr(kv_mgr, "_prefetch_staging_reqs", None)
        if prefetch is None:
            return
        for req in batch.reqs:
            if getattr(req.disagg_kv_sender, "_atrium_send_blocked", False):
                continue
            room = getattr(req, "bootstrap_room", None)
            if room is not None and room in kv_mgr.transfer_infos:
                prefetch(room)

    def checkpoint_disagg_prefill(
        self: Scheduler, req: Req, defer_frees: bool = False
    ) -> None:
        if getattr(req.disagg_kv_sender, "_atrium_send_blocked", False):
            # A later chunk may use its private KV, but cannot publish or free
            # anything derived from an unresolved read.
            req.prefix_len = req.extend_end
            return
        cache = self.tree_cache
        if req.pending_bootstrap and _uses_write_through_cache(cache):
            cache.advance_unpublished_req(req)
            req.prefix_len = req.extend_end
            return

        if (defer_frees or getattr(req, "disagg_settle_deferred", False)) and hasattr(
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
        sender = getattr(req, "disagg_kv_sender", None)
        if sender is not None and hasattr(sender, "abort"):
            sender.abort()
            if (
                isinstance(sender, CommonKVSender)
                and sender.kv_mgr.reserve_gate is not None
            ):
                # Nothing else clears a sender that never reached a forward.
                sender.clear()
                with sender.kv_mgr.failure_lock:
                    sender.kv_mgr.failure_records.pop(sender.bootstrap_room, None)
        maybe_release_metadata_buffer(req, self.req_to_metadata_buffer_idx_allocator)
        if req.kv.holds_kv or req.kv.holds_mamba:
            release_kv_cache(req, self.tree_cache, checkpoint=False)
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
        continuation = getattr(result, "_atrium_prefill_result", None)
        replay = continuation is not None and continuation.prepared is not None
        if not replay:
            if self._atrium_results and not self._atrium_resuming:
                self.resume_atrium_results()
            if self._atrium_forwards:
                blocked = {
                    req.rid: tuple(read for read, _ in state.reads)
                    for req, state in self._atrium_forwards.get(batch.forward_iter, ())
                    if state.status != "PASS"
                }
                if blocked and continuation is None:
                    self.defer_atrium_result(batch, result, blocked)
                    continuation = result._atrium_prefill_result
        if replay:
            logits_output = continuation.prepared["logits_output"]
            next_token_ids = continuation.prepared["next_token_ids"]
            extend_input_len_per_req = continuation.prepared["extend_input_len_per_req"]
            extend_logprob_start_len_per_req = continuation.prepared["extend_logprob_start_len_per_req"]
            auxiliary_output_starts = continuation.prepared["auxiliary_output_starts"]
            auxiliary_output = continuation.prepared["auxiliary_output"]
            draft_input = continuation.prepared["draft_input"]
            draft_hidden_states_cpu = continuation.prepared["draft_hidden_states_cpu"]
            draft_dsa_topk_indices_cpu = continuation.prepared["draft_dsa_topk_indices_cpu"]
        else:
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

            # Reuse native host completion, necessary for payload access. No
            # stronger fence: replay consumes prepared data without another wait.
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

            if self._atrium_forwards:
                self._complete_atrium_forward(batch)
            if continuation is not None:
                continuation.prepare(self, {
                    "logits_output": logits_output,
                    "next_token_ids": next_token_ids,
                    "extend_input_len_per_req": extend_input_len_per_req,
                    "extend_logprob_start_len_per_req": extend_logprob_start_len_per_req,
                    "auxiliary_output_starts": auxiliary_output_starts,
                    "auxiliary_output": auxiliary_output,
                    "draft_input": draft_input,
                    "draft_hidden_states_cpu": draft_hidden_states_cpu,
                    "draft_dsa_topk_indices_cpu": draft_dsa_topk_indices_cpu,
                    "pp_pd_local_placeholder": self._pp_pd_local_placeholder,
                })

        logprob_pt = 0
        aborted_reqs: List[Req] = []

        def advance_logprob_pt(i: int, req: Req) -> None:
            nonlocal logprob_pt
            if not req.return_logprob or extend_input_len_per_req is None:
                return
            extend_logprob_start_len = extend_logprob_start_len_per_req[i]
            extend_input_len = extend_input_len_per_req[i]
            if extend_logprob_start_len < extend_input_len:
                logprob_pt += extend_input_len - extend_logprob_start_len

        rows = (
            continuation.rows_to_process()
            if continuation is not None
            else enumerate(zip(batch.reqs, next_token_ids, strict=True))
        )
        for i, (req, next_token_id) in rows:
            if continuation is not None:
                if not continuation.enter(self, i):
                    continue
                row = continuation.rows[i]
                logprob_pt = row.logprob_pt
            if (row.final if continuation is not None else req.inflight_middle_chunks <= 0):
                # A read-bearing final keeps its native ordered PP slot even
                # when this stage already knows PASS and another still holds.
                if getattr(req, "_atrium_attempt", None) is not None:
                    if not getattr(req, "_atrium_inflight_slot", False):
                        self.disagg_prefill_inflight_queue.append(req)
                        req._atrium_inflight_slot = True
                    if continuation is not None:
                        row.inflight_enqueued = True
                req.time_stats.set_prefill_finished_time()

                # Its KV never landed: abort instead of sending it to decode.
                if req.discard_output_reason is not None:
                    req.to_finish = req.discard_output_reason
                if is_aborted(req):
                    if self._retire_aborted_prefill_result(req):
                        req.time_stats.set_completion_time()
                        aborted_reqs.append(req)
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
                    if self._retire_aborted_prefill_result(req):
                        req.time_stats.set_completion_time()
                        aborted_reqs.append(req)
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
                        if self._retire_aborted_prefill_result(req):
                            req.time_stats.set_completion_time()
                            aborted_reqs.append(req)
                        advance_logprob_pt(i, req)
                        continue

                send_first = _send_before_checkpoint(req, self.tree_cache)
                if not send_first:
                    self.checkpoint_disagg_prefill(req)
                if not getattr(req, "_atrium_inflight_slot", False) and (
                    continuation is None or not row.inflight_enqueued
                ):
                    self.disagg_prefill_inflight_queue.append(req)
                    if continuation is not None:
                        row.inflight_enqueued = True
                if getattr(req, "_atrium_recompute_pending", False):
                    req._atrium_recompute_pending = False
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
                ):
                    req.disagg_kv_sender.mark_prefill_complete()
                if not req.pending_bootstrap:
                    self.send_kv_chunk(req, last_chunk=True)
                if send_first:
                    self.checkpoint_disagg_prefill(req, defer_frees=True)
                req.time_stats.set_prefill_transfer_queue_entry_time()

            else:
                # being chunked reqs' prefill is not finished
                if continuation is None:
                    req.inflight_middle_chunks -= 1

                # Still chunking iff its next chunk was launched: either it is
                # still self.chunked_req, or its final chunk (extend_end
                # reaching the end of the input) is in flight. A yielded req
                # is neither, so do its deferred release here.
                still_chunking = (
                    row.still_chunking if continuation is not None else (
                        self.chunked_req is req or (
                            req.extend_end is not None
                            and req.extend_end >= len(req.origin_input_ids)
                        )
                    )
                )
                # Abort is terminal. Do not requeue an aborted optimistic
                # request merely because bootstrap is still pending.
                if is_aborted(req):
                    if not still_chunking and self._retire_aborted_prefill_result(req):
                        req.time_stats.set_completion_time()
                        aborted_reqs.append(req)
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
                    self.send_kv_chunk(
                        req, last_chunk=False,
                        end_idx=row.end_idx if continuation is not None else req.tmp_end_idx,
                    )
                req.time_stats.set_last_chunked_prefill_finish_time()

        if continuation is not None:
            continuation.finish_pass(self)
        elif auxiliary_output is not None:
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

        if replay:
            return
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
        if self._atrium_results:
            self.resume_atrium_results()
        if self._atrium_failed_results:
            self._finish_atrium_transfer_failures()
        if len(self.disagg_prefill_inflight_queue) == 0:
            return []

        done_reqs = []
        self._pp_stage_release_deadline = None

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

            if getattr(req, "_atrium_result_retired", False):
                # Native abort already freed/streamed this local row. Keep its
                # tombstone until the same authoritative PP release as peers.
                if poll in (KVPoll.Success, KVPoll.Failed):
                    req._atrium_inflight_slot = False
                else:
                    undone_reqs.append(req)
                continue
            if getattr(req.disagg_kv_sender, "_atrium_send_blocked", False):
                if poll == KVPoll.Failed:
                    self._defer_atrium_transfer_failure(req, detached_slot=True)
                else:
                    undone_reqs.append(req)
                continue
            if getattr(req, "_atrium_recompute_pending", False):
                if poll == KVPoll.Failed:
                    self.handle_inflight_transfer_failure(req)
                    done_reqs.append(req)
                else:
                    undone_reqs.append(req)
                continue

            if req.pending_bootstrap:
                # Parked: prefill finished before bootstrap completed.
                if self.handle_pending_bootstrap(req, poll):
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
                    if getattr(req, "_atrium_recompute_pending", False):
                        undone_reqs.append(req)
                elif poll != KVPoll.Failed:
                    undone_reqs.append(req)
                continue

            if poll in [KVPoll.WaitingForInput, KVPoll.Transferring]:
                # todo: set Transferring correctly in backend
                undone_reqs.append(req)
            elif poll == KVPoll.Success:  # transfer done
                if self._pp_stage_release:
                    self._pp_wait_own_transfer(req)
                if self._pp_fence_reads:
                    self._pp_fence_drain_room(req)
                if req.return_routed_experts:
                    self.batch_result_processor._maybe_collect_routed_experts(req)
                if not isinstance(req.finished_reason, FINISH_ABORT):
                    req.finished_reason = FINISH_LENGTH(length=0)
                # unlock the tree
                self._apply_deferred_frees(req)
                release_kv_cache(req, self.tree_cache, checkpoint=True)
                self.tree_cache.finish(
                    req.cache_request_handle, CacheRequestOutcome.SUCCESS
                )
                # FIXME: clean up req's data in transfer engine
                req.disagg_kv_sender.clear()
                done_reqs.append(req)
                req.time_stats.set_prefill_kv_transfer_finish_time()
            elif poll == KVPoll.Failed:
                if self._pp_fence_reads:
                    self._pp_fence_drain_room(req)
                self._apply_deferred_frees(req)
                self.handle_inflight_transfer_failure(req)
                done_reqs.append(req)
            else:
                raise RuntimeError(
                    f"Unexpected poll state {poll} for req {req.rid} in inflight queue"
                )

        for req in done_reqs:
            if getattr(req, "_atrium_inflight_slot", False):
                req._atrium_inflight_slot = False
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

            maybe_release_metadata_buffer(
                req, self.req_to_metadata_buffer_idx_allocator
            )

        self.disagg_prefill_inflight_queue = undone_reqs

        return done_reqs

    def _pp_fence_drain_room(self: Scheduler, req: Req) -> None:
        """SGLANG_PP_PD_FENCE_TRANSFER_READS: before a room's rows are freed, wait until the transfer engine has no
        chunk of it dequeued or in flight; Failed (an abort, a timeout) stops only chunks not yet dequeued. Every
        stage waits at the same release, so the stages stay in step; bounded, after which it frees as before."""
        sender = req.disagg_kv_sender
        outstanding = getattr(getattr(sender, "kv_mgr", None), "_staging_outstanding", None)
        if outstanding is None:
            return
        room = sender.bootstrap_room
        _FENCE_STATS["drains"] += 1
        if outstanding.get(room, 0) <= 0:
            return
        _FENCE_STATS["drain_waits"] += 1
        start = time.perf_counter()
        while outstanding.get(room, 0) > 0:
            if time.perf_counter() - start > _FENCE_DRAIN_TIMEOUT_S:
                logger.warning(
                    "PP PD fence: room %s still has %d transfer chunks out after %.0f s; freeing its rows",
                    room,
                    outstanding.get(room, 0),
                    _FENCE_DRAIN_TIMEOUT_S,
                )
                return
            time.sleep(PREFILL_INPUT_POLL_INTERVAL_S)

    def _pp_wait_own_transfer(self: Scheduler, req: Req) -> None:
        """SGLANG_PP_PD_STAGE_RELEASE: PP0 released this room on its own transfer; this stage frees it only
        once its own transfer ended and its worker chunks drained. The rooms of one release pass share one
        wait of _pp_stage_release_wait_s; a room still unsettled when it is spent is failed as a transfer
        timeout fails it (decode is told and keeps its pages). A room failed here after PP0's release is
        still freed through the success path: the KV is valid locally, and decode fails the request."""
        sender = req.disagg_kv_sender
        kv_mgr = getattr(sender, "kv_mgr", None)
        staging = getattr(kv_mgr, "_staging_outstanding", None)
        room = sender.bootstrap_room

        def settled(status: KVPoll) -> bool:
            return status in (KVPoll.Success, KVPoll.Failed) and (
                staging is None or staging.get(room, 0) <= 0
            )

        stats = self._pp_stage_release_stats
        status = sender.poll()
        if not settled(status):
            start = time.perf_counter()
            if self._pp_stage_release_deadline is None:
                self._pp_stage_release_deadline = start + self._pp_stage_release_wait_s
            deadline = self._pp_stage_release_deadline
            while not settled(status):
                now = time.perf_counter()
                if now >= deadline:
                    stats["wait_timeouts"] += 1
                    fail = getattr(kv_mgr, "fail_room_on_timeout", None)
                    if fail is not None:
                        fail(room, f"the stage-release wait (status {int(status)})", now - start)
                    status = KVPoll.Failed
                    break
                time.sleep(0.0002)
                status = sender.poll()
            waited_ms = (time.perf_counter() - start) * 1e3
            stats["waits"] += 1
            stats["wait_ms"] += waited_ms
            stats["max_wait_ms"] = max(stats["max_wait_ms"], waited_ms)
        if status == KVPoll.Failed:
            stats["late_failed"] += 1
            logger.warning(
                "PP PD stage release: rid %s failed on this stage after PP0 released it; freed locally, "
                "decode fails it",
                req.rid,
            )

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
        # unlock the tree
        release_kv_cache(req, self.tree_cache, checkpoint=True)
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
        if getattr(req, "_atrium_inflight_slot", False):
            req._atrium_result_retired = True
        self._settle_early_sent_last_chunk(req, forget=True)
        self.clear_pending_chunk_send(req)
        owns_resources = (
            req.kv.holds_kv or req.kv.holds_mamba or req.metadata_buffer_index >= 0
        )
        if not owns_resources:
            # A bootstrap failure or earlier abort already retired it.
            self._apply_deferred_frees(req)
            return False

        sender = req.disagg_kv_sender
        if sender is not None:
            try:
                sender.abort()
            except Exception:
                # Transport notification is best effort; local ownership must
                # still be released or the next idle invariant check will fail.
                logger.exception("Failed to notify KV sender of abort for %s", req.rid)
            if self._pp_fence_reads:
                # After the abort: it stops the chunks not yet dequeued, so the count covers every read left.
                self._pp_fence_drain_room(req)
        # After the drain: a chunk sent before its checkpoint may still read these slots.
        self._apply_deferred_frees(req)

        if req.to_finish is not None and not req.finished():
            req.update_finish_state()
        maybe_release_metadata_buffer(req, self.req_to_metadata_buffer_idx_allocator)
        req.pending_bootstrap = False
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
        if req.kv.holds_kv or req.kv.holds_mamba:
            release_kv_cache(req, self.tree_cache, checkpoint=False)
        return True

    def handle_bootstrap_failure(self: Scheduler, req: Req) -> None:
        if getattr(req.disagg_kv_sender, "_atrium_send_blocked", False):
            # A real bootstrap failure does not make the destination of a
            # previously picked read safe to reuse. Retire it on local progress.
            self._defer_atrium_transfer_failure(req)
            return
        self.clear_pending_chunk_send(req)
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
        if req.kv.holds_kv or req.kv.holds_mamba:
            release_kv_cache(req, self.tree_cache, checkpoint=False)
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
            self.handle_bootstrap_failure(req)
            return False
        elif poll == KVPoll.Bootstrapping:
            return False
        elif poll == KVPoll.WaitingForInput:
            if should_force_retry(req):  # test hook
                return False
            # Metadata buffer was allocated in pop_bootstrapped before
            # the request entered the waiting queue, so finalize should not fail.
            assert self.disagg_prefill_bootstrap_queue.finalize_bootstrap(req)
            self.checkpoint_disagg_prefill(req)
            return True
        else:
            raise RuntimeError(
                f"Unexpected poll state {poll} for req {req.rid} in handle_pending_bootstrap"
            )

    def check_bootstrap(self: Scheduler, req: Req) -> bool:
        """Check bootstrap status for an optimistic prefilled request.
        Returns True if bootstrap is finished."""
        if not req.pending_bootstrap:
            return True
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
            send_first = computed and _send_before_checkpoint(req, self.tree_cache)
            if send_first:
                self.send_kv_chunk(req)
                self.checkpoint_disagg_prefill(req, defer_frees=True)
            elif computed:
                self.checkpoint_disagg_prefill(req)

            if not self.check_bootstrap(req):
                if is_aborted(req):
                    # bootstrap failed
                    self.chunked_req = None
                elif (
                    get_disagg().disaggregation_decode_allocation_policy
                    != "prefill_complete"
                    and self.has_bootstrapped_waiting_req()
                    and not getattr(req.disagg_kv_sender, "_atrium_send_blocked", False)
                    and (
                        getattr(req, "_atrium_attempt", None) is None
                        or self._atrium_optimistic_retry_ready(req)
                    )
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
            elif computed and not send_first:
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
        if getattr(req.disagg_kv_sender, "_atrium_send_blocked", False):
            return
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

    def _pp_pd_early_send_enabled(self: Scheduler) -> bool:
        """SGLANG_PP_PD_PREFILL_EARLY_SEND, where the last chunk needs nothing that
        only the result brings (logprobs, checksums, EAGLE hidden states) and the
        transfer engine can leave the aux to another stage (Mooncake)."""
        return (
            envs.SGLANG_PP_PD_PREFILL_EARLY_SEND.get()
            and get_parallel().pp_size > 1
            and get_disagg().disaggregation_transfer_backend == "mooncake"
            and get_disagg().disaggregation_decode_allocation_policy
            != "prefill_complete"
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

    def _pp_pd_early_send_eligible(self: Scheduler, req: Req) -> bool:
        """Whether req's chunk in the just-launched micro-batch is its last one and
        its last KV chunk can leave before the result: bootstrapped, not aborted,
        and its aux carries only the first token besides what scheduling set."""
        if getattr(req.disagg_kv_sender, "_atrium_send_blocked", False):
            return False
        return (
            req is not self.chunked_req
            and req.extend_end >= len(req.origin_input_ids)
            and not req.pending_bootstrap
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
        if not reqs:
            return
        if not self.pp_group.is_last_rank:
            if self._pp_early_send_when_ready and launch_event is not None:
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

    def _pp_pd_flush_early_sends(
        self: Scheduler, block_upto_forward_iter: Optional[int] = None
    ) -> None:
        """Send the queued last chunks whose forward (and on the last stage, first-token
        D2H) completed; wait for those launched at or before block_upto_forward_iter."""
        pending = self.disagg_prefill_early_send_pending
        while pending:
            forward_iter, ready, first_tokens, reqs = pending[0]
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
                    # since or not: every stage keeps the same early-sent set.
                    self._pp_pd_send_last_chunk_early(req, None, None)
                # An abort since launch retires it at its result instead.
                elif not is_aborted(req):
                    self._pp_pd_send_last_chunk_early(req, None, int(first_tokens[i]))

    def _pp_pd_send_last_chunk_early(
        self: Scheduler, req: Req, wait_event, first_output_id: Optional[int]
    ) -> None:
        if getattr(req.disagg_kv_sender, "_atrium_send_blocked", False):
            return
        if wait_event is not None:
            # Consumed by the first transfer chunk; the worker waits before reading.
            req.disagg_kv_sender._early_send_wait_event = wait_event
        self._send_kv_chunk(
            req,
            last_chunk=True,
            first_output_id=first_output_id,
            send_aux=first_output_id is not None,
        )
        self.disagg_prefill_early_sent_rids.add(req.rid)
        stats = self.disagg_prefill_early_send_stats
        stats["early"] += 1
        if stats["early"] % 4096 == 0:
            logger.info(
                "PP PD prefill early send: %d last chunks sent at forward "
                "completion; %d results waited for their transfer.",
                stats["early"],
                stats["waited"],
            )

    def _pp_pd_settle_early_sends(self: Scheduler, batch: ScheduleBatch) -> None:
        """Before batch's result: its early-sent transfers must end on this stage, as
        the result's radix checkpoint (dedup) or abort release may free their pages."""
        defer = envs.SGLANG_PP_PD_DEFER_EARLY_SETTLE.get()
        for req in batch.reqs:
            # Decided from early-send membership only, never this stage's transfer status:
            # every PP/TP rank must defer the same checkpoint frees, or pool sizes diverge.
            if defer and req.rid in self.disagg_prefill_early_sent_rids:
                # The result runs now; its checkpoint frees wait for the transfer.
                req.disagg_settle_deferred = True
                self.disagg_prefill_early_send_stats["deferred"] = (
                    self.disagg_prefill_early_send_stats.get("deferred", 0) + 1
                )
                continue
            self._settle_early_sent_last_chunk(req)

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
            "mamba used=%s available=%s, inflight=%d, holding deferred frees=%d, deferred settles=%d",
            ps.full_num_used, ps.full_available_size, ps.full_evictable_size,
            ps.full_capacity, ps.mamba_num_used, ps.mamba_available_size,
            len(self.disagg_prefill_inflight_queue), held,
            self.disagg_prefill_early_send_stats.get("deferred", 0),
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
            self.tree_cache.apply_deferred_frees(frees)
        req.disagg_deferred_frees = None

    def _settle_early_sent_last_chunk(
        self: Scheduler, req: Req, forget: bool = False
    ) -> bool:
        """Whether req's last chunk already left at forward completion; if so, first
        wait until this stage's transfer of it ends (see _pp_pd_settle_early_sends)."""
        if req.rid not in self.disagg_prefill_early_sent_rids:
            return False
        if forget:
            self.disagg_prefill_early_sent_rids.discard(req.rid)
        kv_mgr = req.disagg_kv_sender.kv_mgr
        room = req.bootstrap_room
        waited = False
        t0 = time.perf_counter()
        t_status = None
        while (
            kv_mgr.request_status.get(room)
            not in (None, KVPoll.Success, KVPoll.Failed)
            or kv_mgr._staging_outstanding.get(room, 0) > 0
        ):
            if t_status is None and kv_mgr.request_status.get(room) in (
                None, KVPoll.Success, KVPoll.Failed
            ):
                t_status = time.perf_counter()
            waited = True
            time.sleep(PREFILL_INPUT_POLL_INTERVAL_S)
        if waited:
            self.disagg_prefill_early_send_stats["waited"] += 1
        diag = getattr(kv_mgr, "settle_diag", None)
        if diag is not None:
            d = diag.pop(room, {})
            t1 = time.perf_counter()
            if t1 - t0 > 0.05:
                rel = {k: round((v - t0) * 1e3, 1) for k, v in d.items() if k in ("deq", "processed", "conclude", "prev_end") and v is not None}
                logger.info(
                    "SETTLE_DIAG room=%s settle_ms=%.1f status_terminal_ms=%s rel_ms=%s info=%s",
                    room, (t1 - t0) * 1e3,
                    None if t_status is None else round((t_status - t0) * 1e3, 1), rel,
                    {k: v for k, v in d.items() if k not in ("deq", "processed", "conclude", "prev_end")},
                )
        return True

    def send_kv_chunk(
        self,
        req: Req,
        last_chunk: bool = False,
        end_idx: Optional[int] = None,
    ) -> None:
        if getattr(req.disagg_kv_sender, "_atrium_send_blocked", False):
            return
        if last_chunk and getattr(req, "disagg_settle_deferred", False):
            self.disagg_prefill_early_sent_rids.discard(req.rid)
            return  # Sent at forward completion; its frees wait in the inflight queue.
        if last_chunk and self._settle_early_sent_last_chunk(req, forget=True):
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
            send_aux=not self._pp_pd_local_placeholder,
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
        if getattr(req.disagg_kv_sender, "_atrium_send_blocked", False):
            return
        page_size = self.token_to_kv_pool_allocator.page_size
        start_idx = req.start_send_idx
        transfer_input_len = len(req.origin_input_ids)
        end_idx = (
            end_idx if end_idx is not None else min(req.extend_end, transfer_input_len)
        )

        if not last_chunk:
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
        fence_event = getattr(req, "disagg_forward_event", None)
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
                # send() consumes the event per call: give every segment the forward that wrote its rows.
                sender._early_send_wait_event = fence_event
                _FENCE_STATS["fenced_segments"] += 1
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
        else:
            self.disagg_prefill_pending_chunk_rids.add(req.rid)

    def _atrium_optimistic_retry_ready(self, req: Req) -> bool:
        state = req._atrium_attempt
        sender = req.disagg_kv_sender
        return (
            state.status == "PASS"
            and not state.held_rows
            and not state.pending_forwards
            and sender._atrium_read_attempt == state.identity
            and sender._atrium_read_passed is True
        )

    def optimistic_release_and_requeue(self: Scheduler, req: Req) -> None:
        """Release KV cache and requeue an optimistic prefill request."""
        if getattr(req.disagg_kv_sender, "_atrium_send_blocked", False):
            # Q7 owns unresolved-read retirement. Keep the current native owner;
            # process_prefill_chunk must not drop its slot before this guard.
            return
        atrium_attempt = getattr(req, "_atrium_attempt", None)
        if atrium_attempt is not None:
            if not self._atrium_optimistic_retry_ready(req):
                return
            req.disagg_kv_sender._assert_atrium_unsent()
        if getattr(req, "_atrium_inflight_slot", False):
            # Preserve PP's ordered slot while the native retry recomputes;
            # its successor final result reuses and reactivates this slot.
            req._atrium_recompute_pending = True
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
        if atrium_attempt is not None:
            # Native optimistic retry has now advanced the attempt. No old
            # forward/result or posted send remains; its successor may arm anew.
            req.disagg_kv_sender._atrium_read_attempt = None
            req.disagg_kv_sender._atrium_read_passed = None
            req._atrium_attempt = None
            if self._atrium_active_attempts:
                self._atrium_active_attempts.pop(id(req), None)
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
