"""CPU coverage for continuous input polling and coordinated prefill completion."""

import faulthandler
import itertools
import logging
import multiprocessing
import queue
import tempfile
import time
import unittest
from array import array
from collections import Counter, deque
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
import torch.distributed as dist

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVSender
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import (
    ReqToMetadataIdxAllocator,
    TransferBackend,
)
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
    ShutdownReq,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.schedule_batch import NextBatchPlan, Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.managers.scheduler import Scheduler, _dispatch_event_loop_once
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


class _StopLoop(Exception):
    pass


class _Event:
    def __init__(self, ready=False, recorded=True, ready_after_queries=None):
        self.ready = ready
        self.recorded = recorded
        # Finish the copy on the Nth query: a wait that takes no input never
        # reaches `ingest_requests`, where `ready_at` advances.
        self.ready_after_queries = ready_after_queries
        self.queries = 0
        self.synchronizations = 0
        self.blocking_synchronizations = 0
        self.records = 0

    def record(self):
        self.recorded = True
        self.records += 1

    def query(self):
        assert self.recorded, "Polled a copy before submission"
        self.queries += 1
        if self.ready_after_queries is not None:
            self.ready = self.ready or self.queries >= self.ready_after_queries
        return self.ready

    def synchronize(self):
        assert self.recorded, "Waited for a copy before submission"
        self.synchronizations += 1
        if not self.ready:
            self.blocking_synchronizations += 1
        self.ready = True


def _batch(forward_iter, reqs=None):
    if reqs is None:
        reqs = [Req(str(forward_iter), "", [1, 2, 3, 4], SamplingParams())]
    return ScheduleBatch(
        reqs=reqs,
        forward_iter=forward_iter,
        forward_mode=ForwardMode.EXTEND,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )


def _result(event=None, delayed=False):
    result = GenerationBatchResult(
        next_token_ids=torch.tensor([11]),
        copy_done=event if event is not None else _Event(),
    )
    if delayed:
        result.delay_sample_func = lambda: result
    return result


def _input(batch):
    return TokenizedGenerateReqInput(
        rid=str(batch.forward_iter),
        input_text="",
        input_ids=array("q", [1, 2, 3, 4]),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )


def _sending(reqs=()):
    sending = IndexedReqList(ListKind.PD_SENDING)
    sending.join(reqs)
    return sending


class _Scheduler(SchedulerDisaggregationPrefillMixin):
    """Run real scheduling and result handling with controlled intake and GPU events."""

    launch_batch_sample_if_needed = Scheduler.launch_batch_sample_if_needed
    _copy_result_to_cpu = Scheduler._copy_result_to_cpu
    pause_generation = Scheduler.pause_generation
    _retract_running_batch = Scheduler._retract_running_batch
    _publish_paused_state = Scheduler._publish_paused_state
    continue_generation = Scheduler.continue_generation
    increment_scheduler_iterations = Scheduler.increment_scheduler_iterations
    _on_step_processed = Scheduler._on_step_processed

    def __init__(
        self,
        arrivals,
        results,
        ready_at,
        pause_at=None,
        resume_at=None,
        pause_mode="in_place",
    ):
        self.arrivals = arrivals
        self.batches = {b.forward_iter: b for b in arrivals if b is not None}
        self.results = results
        self.copy_events = {name: result.copy_done for name, result in results.items()}
        self.ready_at = ready_at
        self.ready_batches = deque()
        self.request_receiver = SimpleNamespace(recv_requests=self.recv_requests)
        self._deferred_input_requests = []
        self._incoming_requests = []
        self.pause_at = pause_at
        self.resume_at = resume_at
        self.pause_mode = pause_mode
        self.paused_states = []
        self.iteration = -1
        self.actions = []
        self.admission_attempts = []
        self.chunk_processes = Counter()
        self.result_processes = Counter()
        self.depths = []
        self.scheduler_stage_metrics = None
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.is_generation = True
        self.dllm_config = None
        self.tp_cpu_group = None
        self.tp_size = 1
        self.attn_cp_cpu_group = None
        self.attn_tp_cpu_group = None
        self.last_batch = None
        self.result_queue = deque()
        self.deferred_responses = DeferredResponses(
            disaggregation_mode=DisaggregationMode.NULL,
            output_streamer=None,
            send_abort=None,
        )
        self.chunked_req = None
        self.decode_offload_manager = None
        self.running_batch = ScheduleBatch(reqs=[])
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.invariant_checker = Mock()
        self.uocr_runtime = None
        self.waiting_queue = IndexedReqList(ListKind.WAITING)
        self.cur_batch_for_debug = None
        self._engine_paused = False
        self._pause_started_at = None
        self._pause_intervals = deque()
        self.gracefully_exit = False
        self.enable_staging = False
        self.enable_hierarchical_cache = False
        self.enable_hicache_storage = False
        self.enable_overlap = True
        self.enable_async_d2h_copy = False
        self.enable_overlap_mlx = False
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            pop_bootstrapped=lambda: []
        )
        self.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req: batch
        )
        self.forward_stream_ctx = nullcontext()
        self.copy_stream_ctx = nullcontext()
        self.forward_stream = Mock(spec=["wait_stream"])
        self.copy_stream = Mock(spec=["wait_stream"])
        self.schedule_stream = object()
        self._relay_forward_payload = Mock()
        self.tree_cache = Mock(spec=["flush_pending_backups", "finish"])
        self.batch_result_processor = Mock(
            spec=[
                "snapshot_auxiliary_output_starts",
                "move_logprobs_to_cpu",
                "_maybe_collect_customized_info",
            ]
        )
        self.metrics_reporter = Mock(
            spec=[
                "report_prefill_stats",
                "log_batch_result_stats",
                "update_device_timer",
                "record_scheduler_active",
            ]
        )
        self.metrics_reporter.current_scheduler_metrics_enabled = False
        self.kv_events_publisher = Mock(spec=["publish_kv_events"])
        self.publish_load_snapshot = Mock()
        self.load_publisher = Mock(spec=["publish_load_stat"])
        self.load_inquirer = SimpleNamespace(get_loads=Mock())
        self.enable_fpm = False
        self._record_step_counters = Mock()
        self._maybe_clear_mm_inputs = Mock()
        self.maybe_send_health_check_signal = Mock()
        self.disagg_prefill_transfer_queue = _sending()
        self.send_kv_chunk = Mock()
        self.process_pending_chunked_abort = Mock()
        self.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda batch: batch,
            shutdown_vote_pending=lambda: False,
        )

    def _process_hicache_events(self, should_retry_storage_prefetch=True):
        self.actions.append((self.iteration, "hicache", should_retry_storage_prefetch))

    def _poll_timeout_aborts(self):
        return []

    def ingest_requests(self, stop_at_pause=False):
        # GPU completion and incoming traffic advance even when intake is held.
        self.iteration += 1
        if self.iteration == len(self.arrivals):
            raise _StopLoop
        self.depths.append(len(self.result_queue))
        for name, iteration in self.ready_at.items():
            event = self.copy_events[name]
            event.ready = event.ready or self.iteration >= iteration
        self._incoming_requests.extend(self._inputs_for_step())
        return Scheduler.ingest_requests(self, stop_at_pause=stop_at_pause)

    def recv_requests(self, local_reqs=None):
        self.actions.append((self.iteration, "receive", None))
        if self.tp_cpu_group is not None:
            # A completion decision must never reorder the next intake collective.
            tick = torch.tensor([self.iteration])
            dist.broadcast(tick, src=0, group=self.tp_cpu_group)
            assert tick.item() == self.iteration
        inputs = self._incoming_requests
        self._incoming_requests = []
        return inputs + (local_reqs or [])

    def _inputs_for_step(self):
        inputs = []
        if self.iteration == self.pause_at:
            inputs.append(PauseGenerationReqInput(mode=self.pause_mode))
        if self.iteration == self.resume_at:
            inputs.append(ContinueGenerationReqInput(torch_empty_cache=False))
        if (batch := self.arrivals[self.iteration]) is not None:
            inputs.append(_input(batch))
        return inputs

    def process_input_requests(self, recv_reqs):
        for req in recv_reqs:
            name = (
                req.rid
                if isinstance(req, TokenizedGenerateReqInput)
                else type(req).__name__
            )
            self.actions.append((self.iteration, "dispatch", name))
            if isinstance(req, TokenizedGenerateReqInput):
                self.ready_batches.append(self.batches[int(req.rid)])
            elif isinstance(req, PauseGenerationReqInput):
                assert len(self.result_queue) <= 1, "Pause bypassed a result wait"
                self.pause_generation(req)
            elif isinstance(req, ContinueGenerationReqInput):
                self.continue_generation(req)
            elif isinstance(req, ShutdownReq):
                Scheduler.handle_shutdown(self, req)
            else:
                raise AssertionError(f"Unexpected input: {req}")

    def _record_scheduler_state_for_paused_engine(self):
        self.actions.append((self.iteration, "pause", None))
        self.paused_states.append((self.last_batch, tuple(self.result_queue)))

    def process_prefill_chunk(self, last_batch, running_batch):
        if last_batch is not None:
            self.chunk_processes[last_batch.forward_iter] += 1
        SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
            self, last_batch=last_batch, running_batch=running_batch
        )

    def get_new_batch_prefill(self, running_batch):
        self.admission_attempts.append(self.iteration)
        batch = self.ready_batches.popleft() if self.ready_batches else None
        if batch is not None:
            self.actions.append((self.iteration, "prepare_batch", batch.forward_iter))
            self.waiting_queue.leave(batch.reqs)
        return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

    def run_batch(self, batch):
        assert len(self.result_queue) < 2, "Overwrote a live forward's keep-alive slot"
        self.actions.append((self.iteration, "launch", batch.forward_iter))
        batch.add_inflight_step()
        self.prefill_launched_reqs.join(
            req for req in batch.reqs if req is not batch.chunked_req
        )
        result = self.results[batch.forward_iter]
        if result.delay_sample_func is not None:

            def sample():
                self.actions.append((self.iteration, "sample", batch.forward_iter))
                return result

            result.delay_sample_func = sample
        return result

    war_barrier_is_coarse = True

    def _war_barrier_is_coarse(self):
        return self.war_barrier_is_coarse

    def _apply_war_barrier(self):
        self.actions.append((self.iteration, "barrier", None))

    def process_batch_result(self, batch, result):
        assert all(pending is not result for _, pending in self.result_queue)
        self.result_processes[batch.forward_iter] += 1
        self.actions.append((self.iteration, "process_result", batch.forward_iter))
        Scheduler.process_batch_result(self, batch, result)
        event = self.copy_events[batch.forward_iter]
        assert event.ready and event.recorded
        assert result.delay_sample_func is None
        self.actions.append((self.iteration, "result", batch.forward_iter))

    def process_disagg_prefill_transfer_queue(self):
        self.actions.append((self.iteration, "inflight", None))

    def on_idle(self):
        self.actions.append((self.iteration, "idle", None))


def _run_loop(scheduler, enabled=True, **topology):
    with (
        published_topology(**topology),
        envs.SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING.override(enabled),
        patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
    ):
        scheduler.tp_size = get_parallel().tp_size
        scheduler.dp_tp_group = SimpleNamespace(
            world_size=get_parallel().attn_tp_size
            if get_parallel().attn_dp_enabled
            else get_parallel().tp_size
        )
        if not get_parallel().attn_dp_enabled:
            scheduler.dp_tp_cpu_group = scheduler.tp_cpu_group
        try:
            _dispatch_event_loop_once(scheduler)
        except _StopLoop:
            return
        if scheduler.gracefully_exit:
            return
    raise AssertionError("Scheduler exited before all arrivals were polled")


@contextmanager
def _single_rank_gloo_group():
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _rank_consensus_worker(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        scheduler = _Scheduler(
            [_batch(1), None, _batch(2)] + [None] * 6,
            {name: _result() for name in (1, 2)},
            {1: (2, 5)[rank], 2: (7, 6)[rank]},
        )
        scheduler.tp_cpu_group = dist.group.WORLD
        _run_loop(scheduler, tp_size=2, ranks={"world_rank": rank})
        finished = [a for a in scheduler.actions if a[1] == "result"]
        assert finished == [(5, "result", 1), (7, "result", 2)], finished
        assert max(scheduler.depths) == 2
        for event in scheduler.copy_events.values():
            assert event.synchronizations == 1
            assert event.blocking_synchronizations == 0

        for depth in (1, 2):
            for mode in ("in_place", "retract"):
                arrivals = [
                    _batch(1),
                    _batch(2) if depth == 2 else None,
                    None,
                    _batch(3),
                ]
                names = (1, 2, 3) if depth == 2 else (1, 3)
                scheduler = _Scheduler(
                    arrivals + [None] * 8,
                    {
                        name: _result(_Event(recorded=False), delayed=True)
                        for name in names
                    },
                    {
                        1: (3, 5)[rank],
                        3: (10, 9)[rank],
                        **({2: (8, 7)[rank]} if depth == 2 else {}),
                    },
                    pause_at=2,
                    resume_at=7,
                    pause_mode=mode,
                )
                scheduler.tp_cpu_group = dist.group.WORLD
                _run_loop(scheduler, tp_size=2, ranks={"world_rank": rank})
                assert (5, "result", 1) in scheduler.actions
                assert (6, "dispatch", "PauseGenerationReqInput") in scheduler.actions
                assert (6, "dispatch", "3") in scheduler.actions
                assert (7, "launch", 3) in scheduler.actions
                assert not set(range(2, 7)).intersection(scheduler.admission_attempts)
                assert all(
                    (step, "receive", None) in scheduler.actions for step in range(3, 7)
                )
                assert scheduler.result_processes == {name: 1 for name in names}
                assert [a[2] for a in scheduler.actions if a[1] == "result"] == list(
                    names
                )
                assert not scheduler._deferred_input_requests
                for name, event in scheduler.copy_events.items():
                    assert event.synchronizations == 1
                    assert event.blocking_synchronizations == int(
                        name == 2 and mode == "retract"
                    )
                    assert event.records == 1

        # Transfer polling adds a TP-wide collective to every waiting pass. The
        # ranks see their copies finish at different times, yet must leave each
        # wait on the same pass, or the next collective pairs with the wrong call.
        class PollingScheduler(_Scheduler):
            def process_disagg_prefill_transfer_queue(self):
                super().process_disagg_prefill_transfer_queue()
                tick = torch.tensor([self.iteration, self.polls])
                ticks = [torch.zeros_like(tick) for _ in range(2)]
                dist.all_gather(ticks, tick, group=self.tp_cpu_group)
                assert ticks[0].tolist() == ticks[1].tolist(), ticks
                self.polls += 1

        for continuous in (True, False):
            # The regular loop's wait takes no input, so its copies finish while
            # polled: after 2 queries on rank 0 and 4 on rank 1.
            queries = None if continuous else (2, 4)[rank]
            scheduler = PollingScheduler(
                [_batch(1), None, _batch(2)] + [None] * 6,
                {name: _result(_Event(ready_after_queries=queries)) for name in (1, 2)},
                {1: (2, 5)[rank], 2: (7, 6)[rank]},
            )
            scheduler.polls = 0
            scheduler.tp_cpu_group = dist.group.WORLD
            scheduler.disagg_prefill_transfer_queue = _sending(["transferring"])
            with envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(True):
                _run_loop(
                    scheduler,
                    enabled=continuous,
                    tp_size=2,
                    ranks={"world_rank": rank},
                )
            finished = [a for a in scheduler.actions if a[1] == "result"]
            assert [a[2] for a in finished] == [1, 2], finished
            if continuous:
                assert finished == [(5, "result", 1), (7, "result", 2)], finished
            assert scheduler.result_processes == {1: 1, 2: 1}
            for event in scheduler.copy_events.values():
                assert event.blocking_synchronizations == 0
            receives = sum(1 for a in scheduler.actions if a[1] == "receive")
            # Each pass polls once; only the regular loop's wait polls more.
            assert (scheduler.polls > receives) == (not continuous), scheduler.polls

        # An unsubmitted copy on either rank is a lifecycle error on every rank.
        with published_topology(tp_size=2, ranks={"world_rank": rank}):
            batch_result_completion_status = torch.empty(1, dtype=torch.int32)
            for missing_event in (True, False):
                result = _result()
                if rank == 0:
                    if missing_event:
                        result.copy_done = None
                    else:
                        result.delay_sample_func = lambda: None
                        result.copy_done.recorded = False
                scheduler.result_queue = deque([(_batch(99), result)])
                try:
                    scheduler.is_disagg_prefill_batch_result_ready(
                        result, batch_result_completion_status
                    )
                except RuntimeError as error:
                    assert "must be submitted" in str(error)
                else:
                    raise AssertionError("An unsubmitted copy was polled")
    finally:
        dist.destroy_process_group()


def _hicache_scheduler(scheduler, storage):
    scheduler.enable_hierarchical_cache = True
    scheduler.enable_hicache_storage = storage
    scheduler.tree_cache = Mock(spec=UnifiedRadixCache)


def _attention_dp_worker(rank, rendezvous, attn_tp_size):
    world_size = 2 * attn_tp_size
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=20),
    )
    try:
        # Every rank creates both attention-TP groups, in the same order.
        shard_groups = [
            dist.new_group(list(range(start, start + attn_tp_size)))
            for start in (0, attn_tp_size)
        ]
        shard = rank // attn_tp_size
        topology = dict(
            tp_size=world_size,
            dp_size=2,
            enable_dp_attention=True,
            ranks={"world_rank": rank},
        )
        # Copies finish after the slowest rank of the shard: 3 queries vs 6.
        queries = {1: (3, 6), 2: (2, 3, 5, 6)}[attn_tp_size][rank]
        # First only shard 0 has a transfer to retire, so shard 1 blocks; then both
        # pump HiCache until all ranks in their shard finish the copy: 2 vs 5 passes.
        for hicache in (False, True):
            scheduler = _Scheduler(
                [_batch(1)] + [None] * 3,
                {1: _result(_Event(ready_after_queries=queries))},
                {},
            )
            scheduler.tp_cpu_group = dist.group.WORLD
            scheduler.dp_tp_cpu_group = shard_groups[shard]
            _hicache_scheduler(scheduler, storage=hicache)
            if not hicache and shard == 0:
                scheduler.disagg_prefill_transfer_queue = _sending(["transferring"])
            flag = (
                envs.SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING
                if hicache
                else envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING
            )
            with flag.override(True):
                _run_loop(scheduler, enabled=False, **topology)
            blocked = scheduler.copy_events[1].blocking_synchronizations
            assert blocked == (shard == 1 and not hicache), blocked
            pumps = scheduler.actions.count((1, "hicache", False))
            assert pumps == ((2, 5)[shard] if hicache else 0), pumps
    finally:
        dist.destroy_process_group()


class TestPrefillResultPolling(CustomTestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_empty_polls_and_arrival_bursts_preserve_storage_retry_pacing(self):
        class CapacityBlockedScheduler(_Scheduler):
            _process_hicache_events = Scheduler._process_hicache_events
            _process_storage_prefetch_retries = (
                Scheduler._process_storage_prefetch_retries
            )
            _retry_storage_prefetch = Scheduler._retry_storage_prefetch

            def _prefetch_kvcache(self, req, storage_hit_end):
                self.reissues.append(self.iteration)
                self.tree_cache.storage_prefetch_retries.poll_miss(req.rid)

            def get_new_batch_prefill(self, running_batch):
                if self.iteration > 0 and not self.result_processes[1]:
                    self.admission_attempts.append(self.iteration)
                    self.policy.calc_priority(self.waiting_queue, running_batch)
                    return NextBatchPlan(batch_to_run=None, running_batch=running_batch)
                return super().get_new_batch_prefill(running_batch)

        for arrivals_during_wait in (False, True):
            with self.subTest(arrivals_during_wait=arrivals_during_wait):
                arrivals = [_batch(1)] + [None] * 13
                if arrivals_during_wait:
                    arrivals[2:12] = [_batch(i) for i in range(2, 12)]
                scheduler = CapacityBlockedScheduler(arrivals, {1: _result()}, {1: 13})
                scheduler.enable_hierarchical_cache = True
                scheduler.enable_hicache_storage = True
                scheduler.reissues = []
                retries = StoragePrefetchRetries()
                radix_cache = RadixCache.create_simulated()
                matched_at = []

                def match_prefix(params):
                    matched_at.append(scheduler.iteration)
                    return radix_cache.match_prefix(params)

                scheduler.tree_cache = SimpleNamespace(
                    check_hicache_events=Mock(),
                    flush_pending_backups=Mock(),
                    storage_prefetch_retries=retries,
                    supports_fast_match_prefix=lambda: True,
                    swa_reprefill_tail_tokens=lambda req=None: 0,
                    match_prefix=match_prefix,
                )
                scheduler.policy = SchedulePolicy(
                    "fcfs", scheduler.tree_cache, False, False, False
                )
                scheduler.ngram_embedding_manager.prepare_for_forward = Mock(
                    side_effect=lambda batch, chunked_req: batch
                )
                head, paced = (_batch(i).reqs[0] for i in (90, 91))
                for req in (head, paced):
                    req.origin_input_ids = array("q", req.origin_input_ids)
                    req.pending_bootstrap = False
                    req.disagg_kv_sender = SimpleNamespace(
                        poll=lambda: KVPoll.WaitingForInput
                    )
                scheduler.waiting_queue.replace([head, paced])
                retries.poll_miss(paced.rid)

                with _single_rank_gloo_group():
                    _run_loop(scheduler, hicache_storage_prefetch_retry_poll_interval=2)

                attempts = list(range(12)) if arrivals_during_wait else [0, 1]
                self.assertEqual(scheduler.admission_attempts, attempts)
                self.assertEqual(
                    matched_at, [step for step in attempts[1:] for _ in range(2)]
                )
                self.assertEqual(
                    scheduler.ngram_embedding_manager.prepare_for_forward.call_count,
                    len(attempts),
                )
                # Empty polls still receive inputs and query completion after a miss.
                self.assertEqual(scheduler.copy_events[1].queries, 13)
                self.assertEqual(
                    [
                        step
                        for step, action, _ in scheduler.actions
                        if action == "receive"
                    ],
                    list(range(14)),
                )
                self.assertEqual(scheduler.reissues, [])
                self.assertEqual(paced.storage_prefetch_retry_attempts, 0)
                self.assertIn((13, "result", 1), scheduler.actions)
                # The next outer admission still gets the retry due at step three.
                self.assertEqual(
                    retries.pop_ready([head, paced], 2, 8), [(paced, None)]
                )

    def test_shutdown_during_intake_stops_new_batches_in_both_modes(self):
        class StoppingScheduler(_Scheduler):
            def _inputs_for_step(self):
                inputs = super()._inputs_for_step()
                if self.iteration == shutdown_at:
                    inputs.insert(0, ShutdownReq())
                return inputs

        for enabled in (False, True):
            for shutdown_at in (0, 1, 2):
                with self.subTest(enabled=enabled, shutdown_at=shutdown_at):
                    scheduler = StoppingScheduler(
                        [_batch(1), _batch(2), _batch(3), None],
                        {
                            name: _result(
                                _Event(ready=True, recorded=False), delayed=True
                            )
                            for name in (1, 2, 3)
                        },
                        {},
                    )
                    _run_loop(scheduler, enabled=enabled)

                    self.assertTrue(scheduler.gracefully_exit)
                    self.assertEqual(
                        scheduler.admission_attempts, list(range(shutdown_at))
                    )
                    self.assertEqual(
                        [a[2] for a in scheduler.actions if a[1] == "launch"],
                        list(range(1, shutdown_at + 1)),
                    )
                    self.assertEqual(
                        scheduler.result_processes,
                        {name: 1 for name in range(1, shutdown_at + 1)},
                    )
                    self.assertFalse(scheduler.result_queue)

    def test_only_disabled_and_unsupported_modes_keep_blocking_results(self):
        for mode in (
            "disabled",
            "independent_dp",
            "attention_dp",
            "cp",
            "speculation",
            "embedding",
            "dllm",
        ):
            with self.subTest(mode=mode):
                scheduler = _Scheduler([_batch(1), None, None], {1: _result()}, {1: 2})
                topology = {}
                if mode == "independent_dp":
                    topology = {"dp_size": 2}
                elif mode == "attention_dp":
                    topology = {"dp_size": 2, "tp_size": 2, "enable_dp_attention": True}
                elif mode == "cp":
                    topology = {"attn_cp_size": 2, "tp_size": 2}
                elif mode == "speculation":
                    scheduler.spec_algorithm = SpeculativeAlgorithm.EAGLE
                elif mode == "embedding":
                    scheduler.is_generation = False
                elif mode == "dllm":
                    scheduler.dllm_config = object()
                _run_loop(scheduler, enabled=mode != "disabled", **topology)
                blocking = mode != "independent_dp"
                self.assertIn((1 if blocking else 2, "result", 1), scheduler.actions)
                self.assertEqual(scheduler.copy_events[1].queries == 0, blocking)
                self.assertEqual(
                    scheduler.copy_events[1].blocking_synchronizations, int(blocking)
                )

    def test_transfers_are_polled_during_result_waits_only_when_enabled(self):
        for poll_transfers, expected in (
            (False, [0, 4, 5]),
            (True, [0, 1, 2, 3, 4, 5]),
        ):
            with self.subTest(poll_transfers=poll_transfers):
                scheduler = _Scheduler([_batch(1)] + [None] * 5, {1: _result()}, {1: 4})
                with envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                    poll_transfers
                ):
                    _run_loop(scheduler)

                polls = [
                    i for i, action, _ in scheduler.actions if action == "inflight"
                ]
                self.assertEqual(polls, expected)
                self.assertEqual(scheduler.result_processes, {1: 1})

    def test_blocking_result_wait_polls_transfers_until_copy_finishes(self):
        class TransferScheduler(_Scheduler):
            def process_disagg_prefill_transfer_queue(self):
                super().process_disagg_prefill_transfer_queue()
                waits = [a for a in self.actions if a == (1, "inflight", None)]
                if len(waits) == 3:
                    self.copy_events[1].ready = True

        cases = (
            (False, ["transferring"], 1, 0),
            (True, [], 1, 0),
            (True, ["transferring"], 0, 3),
        )
        for poll_transfers, inflight, blocking_syncs, wait_polls in cases:
            with self.subTest(poll_transfers=poll_transfers, inflight=inflight):
                scheduler = TransferScheduler(
                    [_batch(1)] + [None] * 3, {1: _result()}, {1: 4}
                )
                scheduler.disagg_prefill_transfer_queue = _sending(inflight)
                with envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                    poll_transfers
                ):
                    _run_loop(scheduler, enabled=False)

                event = scheduler.copy_events[1]
                self.assertEqual(event.blocking_synchronizations, blocking_syncs)
                trace = [a for a in scheduler.actions if a[0] == 1]
                self.assertEqual(
                    trace[-3:],
                    [(1, "process_result", 1), (1, "result", 1), (1, "inflight", None)],
                )
                self.assertEqual(trace.count((1, "inflight", None)), wait_polls + 1)
                self.assertEqual(scheduler.result_processes, {1: 1})

    def test_transfer_polling_waits_keep_pause_and_shutdown_ordering(self):
        # A transfer stays in flight throughout. The continuous loop polls it on
        # every waiting pass and holds a pause until the pending result finishes;
        # a shutdown ends the wait through the blocking path. The regular loop's
        # wait takes no input, so pause and shutdown land on the next pass.
        class EventScheduler(_Scheduler):
            def _inputs_for_step(self):
                inputs = super()._inputs_for_step()
                if self.shutdown_at == self.iteration:
                    inputs.insert(0, ShutdownReq())
                return inputs

        for continuous, event in (
            (continuous, event)
            for continuous in (True, False)
            for event in ("in_place", "retract", "shutdown")
        ):
            with self.subTest(continuous=continuous, event=event):
                pause = event != "shutdown"
                # The regular loop's wait never reaches intake, so its copies
                # finish while polled.
                queries = None if continuous else 3
                scheduler = EventScheduler(
                    [_batch(1), None, None, _batch(3)] + [None] * 6,
                    {
                        name: _result(_Event(ready_after_queries=queries))
                        for name in (1, 3)
                    },
                    {1: 4, 3: 8},
                    pause_at=2 if pause else None,
                    resume_at=6 if pause else None,
                    pause_mode=event if pause else "in_place",
                )
                scheduler.shutdown_at = None if pause else 2
                scheduler.disagg_prefill_transfer_queue = _sending(["transferring"])
                with envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                    True
                ):
                    _run_loop(scheduler, enabled=continuous)

                actions = scheduler.actions
                first_result = actions.index(
                    next(a for a in actions if a[1:] == ("result", 1))
                )
                polls_before_result = [
                    a[0] for a in actions[:first_result] if a[1] == "inflight"
                ]
                if continuous:
                    self.assertEqual(
                        polls_before_result, [0, 1, 2, 3] if pause else [0, 1]
                    )
                else:
                    # Two polls inside pass 1's wait, with no intake between them.
                    self.assertEqual(polls_before_result, [0, 1, 1])
                    self.assertEqual(actions[first_result], (1, "result", 1))
                if pause:
                    self.assertEqual(scheduler.result_processes, {1: 1, 3: 1})
                    pause_dispatch = (
                        5 if continuous else 2,
                        "dispatch",
                        "PauseGenerationReqInput",
                    )
                    self.assertGreater(actions.index(pause_dispatch), first_result)
                    launches = [a for a in actions if a[1] == "launch"]
                    self.assertEqual(launches, [(0, "launch", 1), (6, "launch", 3)])
                    for name, event_ in scheduler.copy_events.items():
                        self.assertEqual(event_.blocking_synchronizations, 0, name)
                else:
                    self.assertTrue(scheduler.gracefully_exit)
                    self.assertEqual(scheduler.result_processes, {1: 1})
                    self.assertEqual(
                        [a for a in actions if a[1] == "launch"], [(0, "launch", 1)]
                    )
                    # Only the continuous loop is still waiting when shutdown lands.
                    self.assertEqual(
                        scheduler.copy_events[1].blocking_synchronizations,
                        int(continuous),
                    )

    def test_transfer_wait_polling_needs_the_flag_and_a_supported_loop(self):
        # `_is_transfer_wait_polling_enabled`: attention CP shards keep
        # different inflight queues, so the TP-wide readiness all-reduce would
        # desynchronize. Those and the other unsupported loops warn and keep the
        # blocking wait; so does the flag left off, silently.
        for mode in (
            "disabled",
            "supported",
            "independent_dp",
            "attention_dp",
            "cp",
            "speculation",
            "embedding",
            "dllm",
        ):
            with self.subTest(mode=mode):
                scheduler = _Scheduler(
                    [_batch(1)] + [None] * 3,
                    {1: _result(_Event(ready_after_queries=3))},
                    {1: 4},
                )
                scheduler.disagg_prefill_transfer_queue = _sending(["transferring"])
                topology = {}
                if mode == "independent_dp":
                    topology = {"dp_size": 2}
                elif mode == "attention_dp":
                    topology = {"dp_size": 2, "tp_size": 2, "enable_dp_attention": True}
                elif mode == "cp":
                    topology = {"attn_cp_size": 2, "tp_size": 2}
                elif mode == "speculation":
                    scheduler.spec_algorithm = SpeculativeAlgorithm.EAGLE
                elif mode == "embedding":
                    scheduler.is_generation = False
                elif mode == "dllm":
                    scheduler.dllm_config = object()
                polling = mode in ("supported", "independent_dp", "attention_dp")
                logs = (
                    self.assertNoLogs
                    if polling or mode == "disabled"
                    else self.assertLogs
                )
                with (
                    envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                        mode != "disabled"
                    ),
                    logs("sglang.srt.disaggregation.prefill", "WARNING"),
                ):
                    _run_loop(scheduler, enabled=False, **topology)

                event = scheduler.copy_events[1]
                self.assertEqual(event.blocking_synchronizations, int(not polling))
                # Two unfinished polls retire transfers before the result.
                self.assertEqual(
                    scheduler.actions.count((1, "inflight", None)),
                    3 if polling else 1,
                )
                self.assertEqual(scheduler.result_processes, {1: 1})

    def test_result_wait_pumps_hicache_events_with_its_flag_and_l3_storage(self):
        # No transfer is in flight, so only a HiCache pump makes the wait poll.
        for flag, storage, pumps in (
            (envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING, True, 0),
            (envs.SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING, False, 0),
            (envs.SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING, True, 2),
        ):
            with self.subTest(flag=flag.name, storage=storage):
                scheduler = _Scheduler(
                    [_batch(1)] + [None] * 3,
                    {1: _result(_Event(ready_after_queries=3))},
                    {1: 4},
                )
                _hicache_scheduler(scheduler, storage)
                with flag.override(True):
                    _run_loop(scheduler, enabled=False)

                event = scheduler.copy_events[1]
                self.assertEqual(event.blocking_synchronizations, int(not pumps))
                # Batch creation retries storage prefetches; the wait does not.
                self.assertEqual(scheduler.actions.count((1, "hicache", False)), pumps)

    def test_delayed_sample_is_submitted_after_predecessor_before_query(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                scheduler = _Scheduler(
                    [_batch(1), _batch(2)] + [None] * 5,
                    {
                        1: _result(_Event(recorded=False), delayed=True),
                        2: _result(_Event(recorded=False), delayed=True),
                    },
                    {1: 4, 2: 5},
                )
                _run_loop(scheduler, enabled=enabled)
                first_done, second_done = (4, 5) if enabled else (1, 2)
                self.assertIn((0, "sample", 1), scheduler.actions)
                self.assertLess(
                    scheduler.actions.index((first_done, "result", 1)),
                    scheduler.actions.index((first_done, "sample", 2)),
                )
                self.assertIn((second_done, "result", 2), scheduler.actions)
                for name, result in scheduler.results.items():
                    event = scheduler.copy_events[name]
                    self.assertEqual(event.records, 1)
                    self.assertIsNone(result.delay_sample_func)
                    self.assertEqual(event.synchronizations, 1)
                    self.assertEqual(event.blocking_synchronizations, int(not enabled))

    def test_transfer_retirement_frees_metadata_once_at_the_first_successful_poll(self):
        # The prior request's transfer finishes at iteration 3 while batch 1's
        # result is pending until 5. Without transfer polling it retires after that
        # result; with it, during the wait. Either way it is released exactly once,
        # and a failed admission still retries only after the result.
        for poll_transfers, retired_at in ((False, 5), (True, 3)):
            with self.subTest(poll_transfers=poll_transfers):
                second = _batch(2)

                class MetadataBlockedScheduler(_Scheduler):
                    process_disagg_prefill_transfer_queue = SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue

                    def run_batch(self, batch):
                        result = super().run_batch(batch)
                        if batch.forward_iter == 1:
                            self.ready_batches.append(second)
                            self.waiting_queue.join(second.reqs)
                        return result

                    def get_new_batch_prefill(self, running_batch):
                        if self.iteration > 0 and second in self.ready_batches:
                            index = self.req_to_metadata_buffer_idx_allocator.alloc()
                            if index is None:
                                self.admission_attempts.append(self.iteration)
                                return NextBatchPlan(
                                    batch_to_run=None, running_batch=running_batch
                                )
                            second.reqs[0].metadata_buffer_index = index
                        return super().get_new_batch_prefill(running_batch)

                first = _batch(1)
                scheduler = MetadataBlockedScheduler(
                    [first] + [None] * 7,
                    {1: _result(), 2: _result()},
                    {1: 5, 2: 6},
                )
                allocator = ReqToMetadataIdxAllocator(2)
                scheduler.req_to_metadata_buffer_idx_allocator = allocator
                scheduler.output_streamer = SimpleNamespace(stream_output=Mock())
                prior = _batch(0).reqs[0]
                prior.metadata_buffer_index = allocator.alloc()
                prior.pending_bootstrap = False
                prior.bootstrap_host = FAKE_BOOTSTRAP_HOST
                prior.disagg_kv_sender = SimpleNamespace(
                    poll=lambda: (
                        KVPoll.Success
                        if scheduler.iteration >= 3
                        else KVPoll.Transferring
                    ),
                    clear=Mock(),
                )
                scheduler.disagg_prefill_transfer_queue = _sending([prior])
                first.reqs[0].metadata_buffer_index = allocator.alloc()
                for req in (first.reqs[0], second.reqs[0]):
                    req.pending_bootstrap = False
                    req.disagg_kv_sender = SimpleNamespace(
                        poll=lambda: KVPoll.Transferring
                    )
                released = []
                scheduler.request_retirer = Mock()
                release = scheduler.request_retirer.release
                release.side_effect = lambda *args, **kwargs: released.append(
                    scheduler.iteration
                )
                with (
                    _single_rank_gloo_group(),
                    envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                        poll_transfers
                    ),
                ):
                    _run_loop(scheduler)

                release.assert_called_once_with(prior, checkpoint=True)
                self.assertEqual(released, [retired_at])
                self.assertEqual(prior.metadata_buffer_index, -1)
                self.assertEqual(second.reqs[0].metadata_buffer_index, 0)
                self.assertIn((5, "result", 1), scheduler.actions)
                self.assertIn((6, "launch", 2), scheduler.actions)
                self.assertEqual(scheduler.admission_attempts[:3], [0, 1, 6])
                self.assertEqual(scheduler.copy_events[1].blocking_synchronizations, 0)
                self.assertEqual(scheduler.result_processes, {1: 1, 2: 1})

    def test_waiting_and_paused_tp1_passes_allow_worker_progress(self):
        scheduler = _Scheduler(
            [_batch(1)] + [None] * 9,
            {1: _result()},
            {1: 5},
            pause_at=3,
            resume_at=8,
        )
        parked_passes = []

        def park(interval_s):
            self.assertGreater(interval_s, 0)
            self.assertLessEqual(interval_s, 0.001)
            parked_passes.append(scheduler.iteration)

        with patch("sglang.srt.disaggregation.prefill.time.sleep", side_effect=park):
            _run_loop(scheduler)

        # Copy waits 1..4 and paused passes 6..7 must let workers reacquire the GIL.
        self.assertEqual(parked_passes, [1, 2, 3, 4, 6, 7])

    def test_dispatch_clears_polling_state_outside_prefill_overlap(self):
        scheduler = _Scheduler([], {}, {})
        for mode, pp_size, overlap, loop in (
            (DisaggregationMode.PREFILL, 2, True, "event_loop_pp_disagg_prefill"),
            (DisaggregationMode.PREFILL, 1, False, "event_loop_normal_disagg_prefill"),
            (DisaggregationMode.DECODE, 1, True, "event_loop_overlap_disagg_decode"),
        ):
            with self.subTest(mode=mode, pp_size=pp_size, overlap=overlap):
                scheduler.disaggregation_mode = mode
                scheduler.enable_overlap = overlap
                scheduler.enable_continuous_input_polling = True
                with (
                    published_topology(pp_size=pp_size),
                    patch.object(scheduler, loop, create=True) as run_loop,
                    patch.object(
                        scheduler, "_is_continuous_input_polling_enabled"
                    ) as check_support,
                ):
                    _dispatch_event_loop_once(scheduler)
                run_loop.assert_called_once_with()
                check_support.assert_not_called()
                self.assertFalse(scheduler.enable_continuous_input_polling)

    def test_coarse_war_barrier_follows_previous_result_processing(self):
        steps = ("launch", "process_result", "inflight", "barrier")
        for coarse, polling, ready_at, expected in (
            # A whole-forward barrier waits until the previous result is processed.
            (True, False, 1, ["launch", "process_result", "inflight", "barrier"]),
            (True, True, 1, ["launch", "process_result", "inflight", "barrier"]),
            # Polling for an unfinished result still applies it before intake.
            (True, True, 2, ["launch", "barrier"]),
            # Transfer polling retires finished transfers before the barrier.
            (True, "transfers", 2, ["launch", "inflight", "barrier"]),
            # A read-done barrier keeps its place right after the launch.
            (False, False, 1, ["launch", "barrier", "process_result", "inflight"]),
            (False, True, 2, ["launch", "barrier"]),
        ):
            with self.subTest(coarse=coarse, polling=polling, ready_at=ready_at):
                scheduler = _Scheduler(
                    [_batch(1), _batch(2)] + [None] * 4,
                    {name: _result() for name in (1, 2)},
                    {1: ready_at, 2: ready_at + 1},
                )
                scheduler.war_barrier_is_coarse = coarse
                scheduler.disagg_prefill_transfer_queue = _sending(["transferring"])
                with envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                    polling == "transfers"
                ):
                    _run_loop(scheduler, enabled=bool(polling))
                # Step 1 launches batch 2 while batch 1's result is pending.
                self.assertEqual(
                    [a[1] for a in scheduler.actions if a[0] == 1 and a[1] in steps],
                    expected,
                )

    def test_chunk_handoffs_across_polling_and_retract_pause(self):
        for enabled, pause_at, blocking_ends in (
            (True, None, ()),
            (False, 1, (4,)),
            (True, 1, (4,)),
            (True, 2, (8,)),
            (True, 4, (12,)),
        ):
            with self.subTest(enabled=enabled, pause_at=pause_at):
                req = Req("chunked", "", list(range(12)), SamplingParams())
                req.metadata_buffer_index = 1
                req.pending_bootstrap = False
                batches = [_batch(end, [req]) for end in (4, 8, 12)]
                results = {
                    b.forward_iter: GenerationBatchResult(
                        next_token_ids=torch.tensor([11]), copy_done=_Event()
                    )
                    for b in batches
                }
                checkpoint_ends = []

                class ChunkScheduler(_Scheduler):
                    def run_batch(self, batch):
                        end = int(batch.forward_iter)
                        req.extend_end = end
                        self.chunked_req = req if end < 12 else None
                        batch.chunked_req = self.chunked_req
                        batch.chunked_req = req if end < 12 else None
                        return super().run_batch(batch)

                    def checkpoint_disagg_prefill(self, req):
                        checkpoint_ends.append(req.extend_end)
                        super().checkpoint_disagg_prefill(req)

                if pause_at == 1:
                    arrivals = [batches[0], None, None, batches[1], batches[2]]
                    ready_at = {4: 20, 8: 7, 12: 8}
                elif pause_at == 2:
                    arrivals = [batches[0], batches[1], None, None, batches[2]]
                    ready_at = {4: 3, 8: 20, 12: 8}
                elif pause_at == 4:
                    # The second pending result is the request's final chunk.
                    arrivals = [batches[0], batches[1], None, batches[2], None]
                    ready_at = {4: 1, 8: 5, 12: 20}
                else:
                    arrivals = [batches[0], None, batches[1], None, batches[2]]
                    ready_at = {4: 4, 8: 6, 12: 8}
                scheduler = ChunkScheduler(
                    arrivals + [None] * 5,
                    results,
                    ready_at,
                    pause_at=pause_at,
                    resume_at=pause_at + 2 if pause_at is not None else None,
                    pause_mode="retract",
                )
                _run_loop(scheduler, enabled=enabled)

                self.assertEqual(
                    scheduler.send_kv_chunk.call_args_list,
                    [
                        call(req, last_chunk=False, end_idx=4),
                        call(req, last_chunk=False, end_idx=8),
                        call(req, last_chunk=True),
                    ],
                )
                # Pause must not take a cache snapshot that resume repeats.
                self.assertEqual(checkpoint_ends, [4, 8, 12])
                self.assertEqual(req.inflight_steps, 0)
                self.assertEqual(list(req.output_ids), [11])
                self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [req])
                self.assertEqual(scheduler.result_processes, {4: 1, 8: 1, 12: 1})
                for end, event in scheduler.copy_events.items():
                    self.assertEqual(event.synchronizations, 1)
                    self.assertEqual(
                        event.blocking_synchronizations,
                        int(not enabled or end in blocking_ends),
                    )

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_retract_resume_requeues_optimistic_chunk_after_result_finishes(self):
        for depth, yield_before_pause in ((1, False), (2, False), (2, True)):
            with self.subTest(depth=depth, yield_before_pause=yield_before_pause):
                req = Req("optimistic", "", list(range(12)), SamplingParams())
                req.metadata_buffer_index = 1
                req.pending_bootstrap = True
                req.kv.req_pool_idx = 1
                req.kv.kv_allocated_len = 8
                req.disagg_kv_sender = SimpleNamespace(
                    poll=lambda: KVPoll.Bootstrapping
                )
                chunk_count = 1 if yield_before_pause else depth
                chunks = [_batch(end, [req]) for end in (4, 8)[:chunk_count]]
                other = _batch(100)
                other.reqs[0].disagg_kv_sender = SimpleNamespace(
                    poll=lambda: KVPoll.WaitingForInput
                )

                class OptimisticScheduler(_Scheduler):
                    def run_batch(self, batch):
                        if req in batch.reqs:
                            req.extend_end = batch.forward_iter
                            self.chunked_req = batch.chunked_req = req
                            batch.chunked_req = req
                        return super().run_batch(batch)

                    def process_input_requests(self, inputs):
                        super().process_input_requests(inputs)
                        if any(
                            isinstance(item, TokenizedGenerateReqInput)
                            and item.rid == "100"
                            for item in inputs
                        ):
                            self.waiting_queue.join(other.reqs)

                pause_at = 2 if yield_before_pause else (1 if depth == 1 else 3)
                ready_at = {**{batch.forward_iter: 20 for batch in chunks}, 100: 7}
                if depth == 2:
                    ready_at[4] = pause_at + 1
                scheduler = OptimisticScheduler(
                    chunks + [other] + [None] * 8,
                    {batch.forward_iter: _result() for batch in [*chunks, other]},
                    ready_at,
                    pause_at=pause_at,
                    resume_at=pause_at + 2,
                    pause_mode="retract",
                )
                scheduler.disagg_prefill_pending_chunk_rids = set()
                scheduler.processed_tokens_counter = 0
                scheduler.metrics_reporter.enable_metrics = False
                release_steps = []

                def release(req, tree_cache, checkpoint):
                    # Only the step being processed still carries it.
                    self.assertLessEqual(req.inflight_steps, 1)
                    release_steps.append(scheduler.iteration)
                    req.kv.req_pool_idx = None
                    req.kv.mark_kv_released()

                with (
                    _single_rank_gloo_group(),
                    patch(
                        "sglang.srt.disaggregation.prefill.release_kv_cache",
                        side_effect=release,
                    ) as release_kv,
                ):
                    _run_loop(scheduler, optimistic_prefill_attempts=2)

                release_kv.assert_called_once_with(
                    req, scheduler.tree_cache, checkpoint=False
                )
                self.assertEqual(
                    release_steps, [3 if depth == 1 or yield_before_pause else 5]
                )
                self.assertEqual(list(scheduler.waiting_queue), [req])
                self.assertEqual(req.prefill_attempt_count, 1)
                self.assertEqual(req.inflight_steps, 0)
                self.assertEqual(list(req.output_ids), [])
                self.assertIsNone(scheduler.chunked_req)
                self.assertEqual(
                    scheduler.result_processes,
                    {b.forward_iter: 1 for b in [*chunks, other]},
                )
                scheduler.send_kv_chunk.assert_called_once_with(
                    other.reqs[0], last_chunk=True
                )

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_ranks_agree_on_fifo_completion_and_copy_submission(self):
        self._run_ranks(_rank_consensus_worker, 2)

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_attention_dp_shards_leave_result_waits_independently(self):
        for attn_tp_size in (1, 2):
            with self.subTest(attn_tp_size=attn_tp_size):
                self._run_ranks(_attention_dp_worker, 2 * attn_tp_size, attn_tp_size)

    def _run_ranks(self, worker, world_size, *args):
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = str(Path(directory) / "rendezvous")
            processes = [
                context.Process(target=worker, args=(rank, rendezvous, *args))
                for rank in range(world_size)
            ]
            try:
                for process in processes:
                    process.start()
                for process in processes:
                    process.join(timeout=60)
                self.assertEqual([p.exitcode for p in processes], [0] * world_size)
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=5)


class _ForwardLaunched(Exception):
    pass


class _EarlySendScheduler(SchedulerDisaggregationPrefillMixin):
    """Just enough Scheduler state for run_batch to reach the forward launch."""

    _on_step_launch = Scheduler._on_step_launch
    _join_prefill_launched = Scheduler._join_prefill_launched

    def __init__(self):
        self.scheduler_stage_metrics = None
        self.metrics_reporter = SimpleNamespace(record_scheduler_active=Mock())
        self.invariant_checker = Mock()
        self.forward_ct = 0
        self._sched_idled = False
        self.processed_tokens_counter = 0
        self.scripted_scheduler_hook = None
        self.profiler_manager = SimpleNamespace(_profile_batch_predicate=Mock())
        self.forward_sleep_time = None
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.dllm_config = None
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.enable_staging = False
        self.enable_overlap = False
        self.token_to_kv_pool_allocator = SimpleNamespace(page_size=64)
        self.send_kv_chunk = Mock()

    @property
    def is_generation(self):
        raise _ForwardLaunched


class _Request(SimpleNamespace):
    # Requests are tracked by identity.
    __hash__ = object.__hash__


class TestCachedPrefixEarlySend(CustomTestCase):
    def test_batch_that_starts_a_hicache_load_back_does_not_early_send(self):
        """A request can match pages whose HiCache load-back was submitted in the same
        build; early-sending them would read KV the H2D has not written yet (#44070)."""
        for consumer_index, expect_send in ((-1, True), (0, False)):
            scheduler = _EarlySendScheduler()
            req = _Request(
                prefix_len=128,
                host_hit_length=0,
                start_send_idx=0,
                pending_bootstrap=False,
                early_send_prefix_end=None,
            )
            batch = SimpleNamespace(
                reqs=[req],
                add_inflight_step=Mock(),
                hicache_consumer_index=consumer_index,
                extend_num_tokens=32,
                forward_mode=SimpleNamespace(
                    is_prebuilt=lambda: False, is_extend=lambda: True
                ),
                chunked_req=None,
            )
            with self.subTest(consumer_index=consumer_index):
                with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
                    with self.assertRaises(_ForwardLaunched):
                        Scheduler.run_batch(scheduler, batch)
                if expect_send:
                    scheduler.send_kv_chunk.assert_called_once_with(
                        req, last_chunk=False, end_idx=128
                    )
                else:
                    scheduler.send_kv_chunk.assert_not_called()


class _OrderedStream:
    """A GPU stream. `after` is the newest forward its queued work runs behind."""

    def __init__(self, order):
        self.order = order
        self.after = 0

    def wait_event(self, event):
        self.after = max(self.after, event.after)

    def wait_stream(self, stream):
        self.after = max(self.after, stream.after)

    def __enter__(self):
        self.order.streams.append(self)

    def __exit__(self, *exc):
        self.order.streams.pop()


class _OrderedEvent:
    """A GPU event. `after` is the newest forward it completes behind."""

    def __init__(self, order):
        self.order = order
        self.after = 0

    def record(self, stream=None):
        self.after = (stream or self.order.current_stream()).after

    def query(self):
        return self.after <= self.order.ended

    def synchronize(self):
        self.order.ended = max(self.order.ended, self.after)


class _StreamOrder:
    """Stands in for the device module of one PP stage. Forwards end in launch
    order, and no earlier than something waits for them: `ended` is the newest
    one a host wait has covered."""

    def __init__(self):
        self.ended = 0
        self.streams = [_OrderedStream(self)]

    def Stream(self, **kwargs):
        return _OrderedStream(self)

    def Event(self, **kwargs):
        return _OrderedEvent(self)

    def current_stream(self):
        return self.streams[-1]


class _PPPrefillStage(SchedulerDisaggregationPrefillMixin, SchedulerPPMixin):
    """The last stage of a PP prefill pipeline with the local result: the real
    loop, launch, checkpoints, result path and sends over a real radix tree. The
    model forward, the other stages, the output copy and the transfer engine are
    stand-ins, which record the forward that writes each KV slot and the newest
    forward each send is ordered behind."""

    chunked_req = Scheduler.chunked_req
    _apply_war_barrier = Scheduler._apply_war_barrier

    def __init__(
        self,
        arrivals,
        chunk_tokens,
        read_done_fastpath,
        paused=(),
        bootstrapped_at=None,
    ):
        # Iteration -> (rid, input ids) of the request that arrives in it.
        self.arrivals = dict(arrivals)
        self.chunk_tokens = chunk_tokens
        self.read_done_fastpath = read_done_fastpath
        # Iterations that launch nothing (the engine is paused in them).
        self.paused = paused
        # Rid -> iteration its bootstrap completes in; the others arrive bootstrapped.
        self.bootstrapped_at = bootstrapped_at or {}
        self.iteration = -1
        self.forward_ct = 0
        self.launched_earlier = 0
        self.writers = {}
        # (rid, slot, forward that writes the slot, newest forward the send is
        # ordered behind, newest forward launched in an earlier iteration)
        self.reads = []

        self.device = "cpu"
        self.device_module = order = _StreamOrder()
        self.schedule_stream = order.current_stream()
        self.forward_stream = self.forward_stream_ctx = order.Stream()
        self.copy_stream = self.copy_stream_ctx = order.Stream()
        self._war_barrier_enabled = True
        self._pp_fence_controller = None
        self.model_worker = SimpleNamespace(
            last_shared_read_runner=SimpleNamespace(shared_read_done_event=None)
        )

        self.req_to_token_pool = ReqToTokenPool(
            size=4, max_context_len=64, device="cpu", enable_memory_saver=False
        )
        self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            size=128,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=MHATokenToKVPool(
                size=128,
                page_size=1,
                dtype=torch.bfloat16,
                head_num=1,
                head_dim=8,
                layer_num=1,
                device="cpu",
                enable_memory_saver=False,
            ),
            need_sort=False,
        )
        with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("python"):
            self.tree_cache = UnifiedRadixCache(
                CacheInitParams(
                    disable=False,
                    req_to_token_pool=self.req_to_token_pool,
                    token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                    page_size=1,
                    tree_slots=tree_slots_of((ComponentType.FULL,)),
                )
            )

        self.pp_group = SimpleNamespace(
            is_first_rank=False, is_last_rank=True, cpu_group=None
        )
        self.attn_tp_group = None
        self.enable_overlap = True
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.transfer_backend = TransferBackend.MOONCAKE
        self.enable_staging = False
        self.kv_checksum_computer = None
        self.kv_manager = SimpleNamespace(
            is_mla_backend=True,
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[]),
            kv_shard_size=1,
            enable_all_cp_ranks_for_transfer=False,
            is_dummy_cp_rank=False,
            prepare_send_state_indices=lambda state_indices: state_indices,
            add_transfer_request=self.add_transfer_request,
            deferred_bootstrap=None,
            _dcp_pack_max_tokens=None,
        )
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            queue=[],
            pp_rank=0,
            pp_size=1,
            pp_poll_sync_work_list=[],
            admit_room_waiters=lambda: None,
            pop_bootstrapped=lambda polls=None: [],
            finalize_bootstrap=self.finalize_bootstrap,
            kv_manager=self.kv_manager,
        )
        PrefillBootstrapQueue.init_pp_poll_sync(self.disagg_prefill_bootstrap_queue)
        self.attn_cp_cpu_group = None
        self.attn_tp_cpu_group = None
        self.scheduler_stage_metrics = None
        self.disagg_metadata_buffers = SimpleNamespace(set_buf=lambda req: None)
        self.disagg_prefill_transfer_queue = _sending()
        self.disagg_prefill_pending_chunk_rids = set()
        self.waiting_queue = IndexedReqList(ListKind.WAITING)
        self.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self._engine_paused = False
        self._deferred_input_requests = []
        self.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda batch: batch
        )
        self.batch_result_processor = Mock()
        self.metrics_reporter = Mock()
        self.invariant_checker = Mock()
        self.maybe_send_health_check_signal = Mock()
        self.process_pending_chunked_abort = Mock()
        self._process_hicache_events = Mock()
        self.process_disagg_prefill_transfer_queue = Mock()
        self.on_idle = Mock()

    def run(self):
        def consensus_polls(sections, *args):
            return [
                [
                    KVPoll.WaitingForInput
                    if self.bootstrapped_at[sender.bootstrap_room] <= self.iteration
                    else KVPoll.Bootstrapping
                    for sender in section
                ]
                for section in sections
            ]

        with patch(
            "sglang.srt.disaggregation.prefill.poll_and_all_reduce_prefill_pp_sections",
            consensus_polls,
        ):
            try:
                self.event_loop_pp_disagg_prefill()
            except _StopLoop:
                pass

    # The loop's stage-to-stage traffic: this stage sends nothing on.
    def _pp_init_pd_async_options(self):
        self._pp_pd_local_result_enabled = True
        self._pp_prefill_relay_before_d2h = False
        self._pp_prefill_host_output_copy = False
        self._pp_hicache_piggyback = False
        self._pp_lagged_drain = False
        self._pp_prefetch_verdict_relay = False

    def _pp_prefetch_linker(self):
        return None

    def _retract_running_batch(self):
        pass

    def increment_scheduler_iterations(self):
        pass

    def _pp_pd_get_prefill_transferred_ids(self):
        return {}

    def _pp_recv_proxy_tensors(self):
        return None

    def _pp_pd_send_consensus_release_ids(self, tmbs, mb_id, release_rids, rids):
        return [], release_rids

    def _pp_recv_pyobj_from_prev_stage(self):
        return {}

    def _pp_take_linker_votes(self, release_rids):
        pass

    def _pp_prepare_tensor_dict(self, result, batch):
        return {}

    def _pp_commit_send_output_work_and_preprocess_output_tensors(
        self, next_first_rank_mb_id, next_mb_id
    ):
        """As _pp_make_local_result on the last stage: the copy that the host
        waits for follows the schedule stream and the micro-batch's own forward."""
        batch = self.mbs[next_mb_id]
        if batch is None:
            return None, None, None
        with self.copy_stream_ctx:
            self.copy_stream.wait_stream(self.schedule_stream)
            self.copy_stream.wait_event(self.mb_metadata[next_mb_id].forward_event)
            d2h_event = self.device_module.Event()
            d2h_event.record()
        return None, GenerationBatchResult(next_token_ids=torch.tensor([11])), d2h_event

    def ingest_requests(self, stop_at_pause=False, take_relay_extras=None):
        self.iteration += 1
        self.launched_earlier = self.forward_ct
        self._engine_paused = self.iteration in self.paused
        if not (
            self.arrivals
            or self.chunked_req is not None
            or len(self.waiting_queue)
            or any(mb is not None for mb in self.mbs)
        ):
            raise _StopLoop
        return []

    def _admit(self, rid, input_ids):
        req = Req(
            rid,
            None,
            array("q", input_ids),
            SamplingParams(max_new_tokens=1),
            bootstrap_host="10.0.0.1",
        )
        self._place(req)
        req.metadata_buffer_index = 0
        req.pending_bootstrap = rid in self.bootstrapped_at
        sender = req.disagg_kv_sender = object.__new__(CommonKVSender)
        sender.kv_mgr = self.kv_manager
        sender.bootstrap_room = rid
        sender.supports_host_tensor_indices = True
        sender.conclude_state = None
        sender.curr_idx = 0
        sender.num_kv_indices = len(input_ids)
        sender.aux_index = 0
        sender._transfer_start_time = None
        sender._early_send_wait_event = None
        sender.trace_ctx = Mock()
        sender._record_transfer_indices = Mock()
        return req

    def _place(self, req):
        """A row holding the request's match against the real tree, and a lock."""
        self.req_to_token_pool.alloc([req])
        req.init_next_round_input(tree_cache=self.tree_cache)
        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(0, req.prefix_len)),
            self.tree_cache.path_device_indices(req.last_node),
        )
        req.lock = self.tree_cache.lock(req.last_node)

    def finalize_bootstrap(self, req):
        req.pending_bootstrap = False
        return True

    def get_new_batch_prefill(self, running_batch):
        """One request per batch, up to chunk_tokens of it: matched against the
        real tree when it arrives, and given real slots."""
        req = self.chunked_req
        if req is not None:
            req.init_next_round_input()
        elif len(self.waiting_queue):
            # A requeued request goes first, matched again.
            req = next(iter(self.waiting_queue))
            self.waiting_queue.leave([req])
            self._place(req)
        elif self.arrivals and min(self.arrivals) <= self.iteration:
            req = self._admit(*self.arrivals.pop(min(self.arrivals)))
        else:
            return NextBatchPlan(batch_to_run=None, running_batch=running_batch)
        input_len = len(req.origin_input_ids)
        end = min(input_len, req.prefix_len + self.chunk_tokens)
        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(req.prefix_len, end)),
            self.token_to_kv_pool_allocator.alloc(end - req.prefix_len),
        )
        req.kv.set_row_len(end)
        req.extend_end = end
        still_chunking = end < input_len
        dst = self.chunked_reqs if still_chunking else self.prefill_launched_reqs
        if req not in dst:
            if req in self.chunked_reqs:
                move([req], self.chunked_reqs, dst)
            else:
                dst.join([req])
        batch = ScheduleBatch(
            reqs=[req],
            forward_mode=ForwardMode.EXTEND,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            chunked_req=req if still_chunking else None,
        )
        return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

    def run_batch(self, batch, pp_proxy_tensors=None):
        self.forward_ct += 1
        batch.forward_iter = self.forward_ct
        batch.add_inflight_step()
        if self.read_done_fastpath:
            # As maybe_publish_prefill_shared_read_done: recorded behind the
            # forward's shared reads, ahead of its KV writes.
            read_done = self.device_module.Event()
            read_done.record()
            self.model_worker.last_shared_read_runner.shared_read_done_event = read_done
        self.forward_stream.after = self.forward_ct
        (req,) = batch.reqs
        row = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        for slot in row[req.prefix_len : req.extend_end].tolist():
            self.writers[slot] = self.forward_ct
        return GenerationBatchResult(next_token_ids=torch.tensor([11]))

    def process_batch_result(self, batch, result):
        self.process_batch_result_disagg_prefill(batch, result)
        batch.drop_inflight_step()

    def add_transfer_request(
        self, room, kv_indices, *args, wait_event, indices_event, **kwargs
    ):
        # The transfer worker synchronizes on both events before it reads.
        ordered_after = max(
            self.device_module.ended, wait_event.after if wait_event else 0
        )
        if indices_event is not None:
            ordered_after = max(ordered_after, indices_event.after)
        for slot in kv_indices.tolist():
            self.reads.append(
                (room, slot, self.writers[slot], ordered_after, self.launched_earlier)
            )


class _ProvisionalPPPrefillStage(_PPPrefillStage):
    """_PPPrefillStage under PP leader admit: ``confirm_at`` maps a rid to the
    iteration whose decision step confirms its read; from its admission until
    then the request is provisional. The send gate and the confirm are the
    linker's own (pp_defer_send, _pp_drop_handoff, pp_take_confirmed_sends)."""

    def __init__(self, arrivals, confirm_at, **kwargs):
        super().__init__(arrivals, **kwargs)
        self.confirm_at = dict(confirm_at)
        self.sent_in = []  # (rid, slot, iteration of the send)
        self.linker = linker = SimpleNamespace(
            pp_leader_admit=True,
            pp_handoffs={},
            pp_deferred_sends={},
            pp_confirmed_sends=[],
            pp_admit_deferred_sends=0,
            private_load_indices={},
            pp_retracts=[],
            pp_retracting=lambda req: False,
        )

        def take_retracts():
            reqs, linker.pp_retracts = linker.pp_retracts, []
            return reqs

        linker.pp_take_retracts = take_retracts
        for name in ("pp_defer_send", "pp_take_confirmed_sends", "_pp_drop_handoff"):
            method = getattr(UnifiedCacheLinkerWrapper, name)
            setattr(linker, name, MethodType(method, linker))

    def _pp_prefetch_linker(self):
        return self.linker

    def ingest_requests(self, stop_at_pause=False, take_relay_extras=None):
        if not self.linker.pp_handoffs:
            return super().ingest_requests(stop_at_pause, take_relay_extras)
        # A request waits for its confirm: the loop goes on.
        self.iteration += 1
        self.launched_earlier = self.forward_ct
        return []

    def _admit(self, rid, input_ids):
        req = super()._admit(rid, input_ids)
        if rid in self.confirm_at:
            self.linker.pp_handoffs[req.cache_request_handle] = rid
        return req

    def _pp_pd_get_prefill_transferred_ids(self):
        for request, rid in list(self.linker.pp_handoffs.items()):
            if self.confirm_at[rid] <= self.iteration:
                self.linker._pp_drop_handoff(request, send=True)
        return {}

    def add_transfer_request(self, room, kv_indices, *args, **kwargs):
        self.sent_in += [(room, slot, self.iteration) for slot in kv_indices.tolist()]
        super().add_transfer_request(room, kv_indices, *args, **kwargs)


class _RetractingPPPrefillStage(_ProvisionalPPPrefillStage):
    """_ProvisionalPPPrefillStage where stage 0 retracts the read of each rid
    in ``retract_at`` in that iteration's decision step (round E) instead of
    confirming it. The real pp_admit_requeue_retracted requeues the request;
    admitted again from the waiting queue it holds no read."""

    def __init__(self, arrivals, retract_at, **kwargs):
        super().__init__(arrivals, dict.fromkeys(retract_at, 10**9), **kwargs)
        self.retract_at = dict(retract_at)
        self.processed_tokens_counter = 0
        self.admitted = {}
        self.held = {}  # handle -> request: retracted, not yet requeued
        self.requeued_in = {}
        self.linker.pp_retracting = lambda req: req.cache_request_handle in self.held

    def ingest_requests(self, stop_at_pause=False, take_relay_extras=None):
        if self.iteration >= 100:
            raise _StopLoop  # a retracted request never requeued: the asserts say so
        return super().ingest_requests(stop_at_pause, take_relay_extras)

    def _admit(self, rid, input_ids):
        req = self.admitted[rid] = super()._admit(rid, input_ids)
        return req

    def _pp_pd_get_prefill_transferred_ids(self):
        for handle, rid in list(self.linker.pp_handoffs.items()):
            if handle not in self.held and self.retract_at[rid] <= self.iteration:
                # As the linker's _pp_retract: its deferred send is dropped.
                self.held[handle] = req = self.admitted[rid]
                self.linker.pp_deferred_sends.pop(handle, None)
                self.linker.pp_retracts.append(req)
        return {}

    def pp_admit_requeue_retracted(self):
        super().pp_admit_requeue_retracted()
        for handle, req in list(self.held.items()):
            if req.cache_request_handle != handle:
                # Requeued: its row release gave the read back (on_release).
                del self.held[handle], self.linker.pp_handoffs[handle]
                self.requeued_in[req.rid] = (
                    self.iteration,
                    self.chunked_req is req or req in self.prefill_launched_reqs,
                )


class TestPPResultSend(CustomTestCase):
    def _check_shared_prefix_sends(self, pp_size, read_done_fastpath, parked=False):
        """Run `whole` and `chunked`, which compute the same uncached prefix in
        different micro-batches. ``parked``: whole's result is processed before
        its bootstrap completes and in an iteration that launches nothing, so
        whole is sent an iteration later, off the result path."""
        shared = list(range(1, 9))
        arrivals = {
            0: ("whole", shared + list(range(100, 104))),
            # Its first chunk is checkpointed right before whole's result.
            max(1, pp_size - 2): ("chunked", shared + list(range(200, 216))),
        }
        topology = dict(
            pp_size=pp_size,
            page_size=1,
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            disaggregation_decode_allocation_policy="prefill_complete",
        )
        stage_kwargs = dict(chunk_tokens=12, read_done_fastpath=read_done_fastpath)
        if parked:
            stage_kwargs.update(
                paused={pp_size - 1}, bootstrapped_at={"whole": pp_size}
            )
        with published_topology(**topology):
            stage = _PPPrefillStage(arrivals, **stage_kwargs)
            stage.run()
        slots = {"whole": set(), "chunked": set()}
        for rid, slot, *_ in stage.reads:
            slots[rid].add(slot)
        # One of the two rows was rebound to the other's prefix slots.
        self.assertEqual(len(slots["whole"] & slots["chunked"]), len(shared))
        self.assertEqual(
            {
                (rid, writer, ordered_after)
                for rid, _, writer, ordered_after, _ in stage.reads
                if writer > ordered_after
            },
            set(),
            "a send reads KV of a forward it is not ordered behind: "
            "(request, that forward, newest forward the send waits for)",
        )
        # No send waits for a forward launched in its own iteration.
        self.assertTrue(
            all(
                ordered_after <= launched_earlier
                for *_, ordered_after, launched_earlier in stage.reads
            )
        )

    def test_sends_follow_the_forwards_that_wrote_their_kv(self):
        """From PP3 up the chunked request's first chunk enters the tree before the
        other's result is processed, so that result's checkpoint rebinds its row
        to slots that a forward launched after its own writes."""
        for pp_size, read_done_fastpath in itertools.product((2, 3, 4), (True, False)):
            with self.subTest(pp_size=pp_size, read_done_fastpath=read_done_fastpath):
                self._check_shared_prefix_sends(pp_size, read_done_fastpath)

    def test_provisional_request_sends_no_kv_before_its_confirm(self):
        """L17 F2 (frev's early-send probe): under PP leader admit a request
        admitted while its read is provisional sends no KV before the round
        that confirms it, from any send its chunks reach (the result step's
        intermediate and last sends). From the confirm on it sends the same
        slots as without leader admit, each once, behind the forwards that
        wrote them: a later chunk's send covers the deferred ranges, and a
        deferred last send goes out once at the confirm. A chunked and a whole
        request; confirmed in iteration 1 (before any send), 4 or 9."""
        topology = dict(
            pp_size=0,
            page_size=1,
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            disaggregation_decode_allocation_policy="prefill_complete",
        )
        arrivals = {
            0: ("chunked", list(range(1, 29))),
            1: ("whole", list(range(40, 48))),
        }
        for pp_size, confirm in itertools.product((2, 3, 4), (1, 4, 9)):
            with self.subTest(pp_size=pp_size, confirm=confirm):
                topology["pp_size"] = pp_size
                runs = {}
                for confirm_at in ({}, {"chunked": confirm, "whole": confirm}):
                    with published_topology(**topology):
                        stage = _ProvisionalPPPrefillStage(
                            arrivals,
                            confirm_at,
                            chunk_tokens=12,
                            read_done_fastpath=False,
                        )
                        stage.run()
                    runs[bool(confirm_at)] = stage
                before, after = runs[False], runs[True]
                early = [(rid, it) for rid, _, it in after.sent_in if it < confirm]
                assert early == [], early
                sent = Counter((rid, slot) for rid, slot, _ in after.sent_in)
                assert set(sent) == {(rid, slot) for rid, slot, _ in before.sent_in}
                assert max(sent.values()) == 1, sent
                # A confirm before the request's first send defers nothing.
                if confirm > min(it for _, _, it in before.sent_in):
                    assert after.linker.pp_admit_deferred_sends > 0
                assert not after.linker.pp_deferred_sends
                assert [
                    (rid, writer, ordered_after)
                    for rid, _, writer, ordered_after, _ in after.reads
                    if writer > ordered_after
                ] == []

    def test_retracted_request_is_requeued_once_its_steps_are_in_and_sent_only_after(
        self,
    ):
        """L17 F3 (frev's retract probe): stage 0 retracts a provisional
        request's read in round E. The real loop drops the results of its steps
        still in flight, a chunked one gives up its slot at once, and it is
        requeued, keeping its bootstrap, in the first iteration with no step of
        it in flight; nothing of it was sent before. Admitted again with no
        read, it sends as many slots as without leader admit, each once, behind
        the forwards that wrote them. A chunked request and a whole one, PP2-4,
        retracted in iteration 1, 3 or 6."""
        topology = dict(
            pp_size=0,
            page_size=1,
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            disaggregation_decode_allocation_policy="prefill_complete",
        )
        arrivals = {
            0: ("chunked", list(range(1, 29))),
            1: ("whole", list(range(40, 48))),
        }
        for pp_size, at in itertools.product((2, 3, 4), (1, 3, 6)):
            with self.subTest(pp_size=pp_size, retract=at):
                topology["pp_size"] = pp_size
                kwargs = dict(chunk_tokens=12, read_done_fastpath=False)
                with published_topology(**topology):
                    before = _ProvisionalPPPrefillStage(arrivals, {}, **kwargs)
                    before.run()
                with published_topology(**topology):
                    after = _RetractingPPPrefillStage(
                        arrivals, {"chunked": at, "whole": at}, **kwargs
                    )
                    after.run()
                assert set(after.requeued_in) == {"chunked", "whole"}
                for rid, (it, still_listed) in after.requeued_in.items():
                    assert it >= at and not still_listed, (rid, it, still_listed)
                    sent = [i for r, _, i in after.sent_in if r == rid]
                    assert sent and min(sent) > it, (rid, it, sent)
                count = Counter(rid for rid, _, _ in after.sent_in)
                assert count == Counter(rid for rid, _, _ in before.sent_in)
                sent = Counter((rid, slot) for rid, slot, _ in after.sent_in)
                assert max(sent.values()) == 1, sent
                assert not after.held and not after.linker.pp_handoffs
                assert not after.linker.pp_deferred_sends
                assert [
                    (rid, writer, ordered_after)
                    for rid, _, writer, ordered_after, _ in after.reads
                    if writer > ordered_after
                ] == []

    def test_parked_send_follows_the_forwards_that_wrote_its_kv(self):
        """A parked request is sent when its bootstrap completes, at the start of
        an iteration: after one that launched nothing, the WAR barrier has not
        ordered the scheduler behind the newest forward."""
        for pp_size, read_done_fastpath in itertools.product((2, 3, 4), (True, False)):
            with self.subTest(pp_size=pp_size, read_done_fastpath=read_done_fastpath):
                self._check_shared_prefix_sends(
                    pp_size, read_done_fastpath, parked=True
                )


class _PollSyncGroup:
    """A real PP group for the bootstrap poll sync only; to the loop the stage
    is a last stage, whose other stage-to-stage traffic is stubbed."""

    is_first_rank = False
    is_last_rank = True
    cpu_group = None

    def __init__(self, group):
        self.send_object = group.send_object
        self.recv_object = group.recv_object


class _SyncedPPPrefillStage(_PPPrefillStage):
    """_PPPrefillStage as stage ``rank`` of a pipeline run one process per
    stage, with the real bootstrap poll sync between the stages over gloo
    (pop_bootstrapped_and_resolve_parked_pp, pp_sync_polls). PP0's own poll of
    the senders is a stand-in and every stage runs ``rounds`` loop rounds.
    ``load_fails``: rids whose layer-wise external load does not land on this
    stage, judged by the linker's own finish_loads, which reduces the verdict
    over the stage's attention ranks only, not over the pipeline."""

    def __init__(self, arrivals, rank, pp_group, rounds, load_fails=(), **kwargs):
        super().__init__(arrivals, **kwargs)
        self.pp_group = _PollSyncGroup(pp_group)
        self.rounds = rounds
        self.load_fails = set(load_fails)
        bootstrap = self.disagg_prefill_bootstrap_queue
        bootstrap.pp_rank, bootstrap.pp_size = rank, pp_group.world_size
        self.req_to_metadata_buffer_idx_allocator = Mock()
        self.request_retirer = Mock()
        self.output_streamer = Mock()

    def run(self):
        def pp0_polls(pollers, *groups):
            return [
                KVPoll.WaitingForInput
                if self.bootstrapped_at[poller.bootstrap_room] <= self.iteration
                else KVPoll.Bootstrapping
                for poller in pollers
            ]

        with patch("sglang.srt.disaggregation.utils._poll_prefill_pp0", pp0_polls):
            try:
                self.event_loop_pp_disagg_prefill()
            except _StopLoop:
                pass

    def ingest_requests(self, stop_at_pause=False, take_relay_extras=None):
        # The same rounds on every stage, as a server that never stops.
        if self.iteration + 1 == self.rounds:
            raise _StopLoop
        self.iteration += 1
        self.launched_earlier = self.forward_ct
        self._engine_paused = self.iteration in self.paused
        return []

    def _admit(self, rid, input_ids):
        req = super()._admit(rid, input_ids)
        req.disagg_kv_sender.abort = req.disagg_kv_sender.clear = Mock()
        return req

    def run_batch(self, batch, pp_proxy_tensors=None):
        result = super().run_batch(batch, pp_proxy_tensors)
        # As Scheduler.run_batch with an external linker, after the forward.
        rids = {req.rid for req in batch.reqs}
        loads = SimpleNamespace(
            inflight_load_rids=sorted(rids),
            inflight_load_index=0,
            cache_linker=SimpleNamespace(
                finish_layer_wise_loading=lambda index: not rids & self.load_fails
            ),
            cache=self.tree_cache,
            private_load_indices={},
        )
        linker = SimpleNamespace(
            finish_loads=MethodType(UnifiedCacheLinkerWrapper.finish_loads, loads)
        )
        UnifiedRadixCache.finish_external_linker_loads(
            SimpleNamespace(linker=linker), batch.reqs
        )
        return result


class _QueueHandler(logging.Handler):
    def __init__(self, rank, results):
        super().__init__(logging.WARNING)
        self.rank, self.results = rank, results

    def emit(self, record):
        self.results.put((self.rank, "warned", record.getMessage()))


def _pp_poll_sync_worker(rank, rendezvous, switches, load_fails, results, release):
    """One stage of TestPPPollSync's pipeline. Reports ("done", its counters),
    ("raised", the error) or ("warned", a warning) on ``results``, then stays
    up with its gloo connections open, as a live server's stage does, until
    ``release``. The stages start their rounds together; one still in them 5 s
    later dumps its stack to ``rendezvous``.<rank>."""
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=3,
        timeout=timedelta(seconds=120),
    )
    pp_group = GroupCoordinator(
        group_ranks=[[0, 1, 2]],
        local_rank=rank,
        torch_distributed_backend="gloo",
        use_pynccl=False,
        use_mscclpp=False,
        use_custom_allreduce=False,
        use_torch_symm_mem_all_reduce=False,
        use_hpu_communicator=False,
        use_xpu_communicator=False,
        use_message_queue_broadcaster=False,
        group_name="pp",
    )
    logging.getLogger("sglang.srt.disaggregation.prefill").addHandler(
        _QueueHandler(rank, results)
    )
    topology = dict(
        pp_size=3,
        page_size=1,
        disaggregation_mode="prefill",
        disaggregation_transfer_backend="mooncake",
        disaggregation_decode_allocation_policy="prefill_complete",
    )
    with ExitStack() as stack, open(f"{rendezvous}.{rank}", "w") as stacks:
        for name in switches:
            stack.enter_context(getattr(envs, name).override(True))
        stack.enter_context(published_topology(**topology))
        stack.enter_context(
            patch("sglang.srt.disaggregation.prefill.PP_POLL_SYNC_WARN_S", 2.0)
        )
        # x arrives in round 0; its result is processed before its bootstrap
        # completes in round 8, so the stages that keep it park it until then.
        stage = _SyncedPPPrefillStage(
            {0: ("x", list(range(1, 9)))},
            rank,
            pp_group,
            rounds=12,
            load_fails=load_fails.get(rank, ()),
            chunk_tokens=16,
            read_done_fastpath=False,
            bootstrapped_at={"x": 8},
        )
        dist.barrier()
        faulthandler.dump_traceback_later(5, file=stacks)
        try:
            stage.run()
        except Exception as e:
            results.put((rank, "raised", f"{type(e).__name__}: {e}"))
        else:
            bootstrap = stage.disagg_prefill_bootstrap_queue
            counters = (
                bootstrap.pp_poll_rounds,
                bootstrap.pp_poll_syncs,
                bootstrap.pp_poll_skips,
            )
            if bootstrap.pp_poll_syncs is not None:
                assert bootstrap.pp_poll_sync_ns > 0
            results.put((rank, "done", counters))
        finally:
            faulthandler.cancel_dump_traceback_later()
        release.wait(120)


class TestPPPollSync(CustomTestCase):
    """The bootstrap poll sync of pop_bootstrapped_and_resolve_parked_pp across
    three real stage processes, and its SGLANG_PP_POLL_SYNC_* switches."""

    def _run(self, switches=(), load_fails=None):
        """{rank: [(outcome, detail), ...]} of what the stages reported within
        a quiet period after their last report, and the stack each stage still
        blocked then dumped. Stage 1's layer-wise load of x fails when
        ``load_fails`` is not given as {}: it retires x, PP0 and PP2 park it."""
        load_fails = {1: ("x",)} if load_fails is None else load_fails
        context = multiprocessing.get_context("spawn")
        results, release = context.Queue(), context.Event()
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = str(Path(directory) / "rendezvous")
            processes = [
                context.Process(
                    target=_pp_poll_sync_worker,
                    args=(rank, rendezvous, switches, load_fails, results, release),
                )
                for rank in range(3)
            ]
            reports = {rank: [] for rank in range(3)}
            try:
                for process in processes:
                    process.start()
                deadline = time.monotonic() + 120
                quiet = None
                while time.monotonic() < deadline:
                    finished = sum(
                        any(o in ("done", "raised") for o, _ in reports[r])
                        for r in reports
                    )
                    if finished == 3:
                        break
                    wait = 1 if quiet is None else max(0, quiet - time.monotonic())
                    try:
                        rank, outcome, detail = results.get(timeout=wait)
                    except queue.Empty:
                        if quiet is not None:
                            break
                        continue
                    reports[rank].append((outcome, detail))
                    quiet = time.monotonic() + 8
                stacks = {
                    rank: Path(f"{rendezvous}.{rank}").read_text() for rank in range(3)
                }
            finally:
                release.set()
                for process in processes:
                    process.join(timeout=3)
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=5)
        return reports, stacks

    def test_a_stage_local_load_failure_leaves_the_next_stage_blocked_silently(self):
        """Switches off: PP1 retires x and returns before the sync while PP0 and
        PP2 sync on x parked; PP2 waits for PP1 in pp_sync_polls with nothing
        reported anywhere (the hang this test is the positive control of)."""
        reports, stacks = self._run()
        self.assertEqual(reports[1][0][0], "done")
        self.assertEqual(reports[2], [])
        self.assertFalse([r for rs in reports.values() for r in rs if r[0] != "done"])
        self.assertIn("recv_object", stacks[2])
        self.assertIn("pp_sync_polls", stacks[2])

    def test_always_sync_fails_the_diverged_stage_by_name(self):
        """SGLANG_PP_POLL_SYNC_ALWAYS: PP1 syncs with its lists empty, so the
        sync's rooms check fails it naming x, in the round PP0 first polls x."""
        reports, _ = self._run(("SGLANG_PP_POLL_SYNC_ALWAYS",))
        ((outcome, detail),) = reports[1]
        self.assertEqual(outcome, "raised")
        self.assertIn("PP stages disagree on polled requests", detail)
        self.assertIn("'x'", detail)

    def test_check_warns_from_the_waiting_stage(self):
        """SGLANG_PP_POLL_SYNC_CHECK: PP2, left waiting by PP1, warns after
        PP_POLL_SYNC_WARN_S, naming its round and its parked request."""
        reports, _ = self._run(("SGLANG_PP_POLL_SYNC_CHECK",))
        warnings = [d for o, d in reports[2] if o == "warned"]
        self.assertTrue(warnings, reports)
        self.assertIn("PP2 has waited", warnings[0])
        self.assertIn("parked 1", warnings[0])

    def test_switches_on_agree_in_step_without_a_divergence(self):
        """All three switches on, no load failure: every stage runs every round
        with the same counters (ALWAYS: no early return), and neither the
        round check nor the rooms check nor the warning fires."""
        reports, _ = self._run(
            (
                "SGLANG_PP_POLL_SYNC_COUNT",
                "SGLANG_PP_POLL_SYNC_CHECK",
                "SGLANG_PP_POLL_SYNC_ALWAYS",
            ),
            load_fails={},
        )
        self.assertEqual(
            {rank: rs for rank, rs in reports.items()},
            {rank: [("done", (12, 12, 0))] for rank in range(3)},
        )

    def test_counts_are_equal_across_stages_without_a_divergence(self):
        """SGLANG_PP_POLL_SYNC_COUNT alone: the stages skip and sync alike."""
        reports, _ = self._run(("SGLANG_PP_POLL_SYNC_COUNT",), load_fails={})
        counters = {rank: rs for rank, rs in reports.items()}
        self.assertEqual(len({str(rs) for rs in counters.values()}), 1, counters)
        ((outcome, (rounds, syncs, skips)),) = counters[0]
        self.assertEqual((outcome, rounds, syncs + skips), ("done", 12, 12))
        self.assertGreater(syncs, 0)
        self.assertGreater(skips, 0)


if __name__ == "__main__":
    unittest.main()
