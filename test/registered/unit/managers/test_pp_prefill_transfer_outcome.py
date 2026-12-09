"""PP consensus on the outcome of PD prefill KV transfers.

Each PP stage of a disaggregated prefill sends the KV of its own layers. A
client abort that lands after the first stage finished sending fails only the
later stages, so the stages must agree not only on which transfers concluded
but also on whether each one failed.
"""

import copy
import datetime
import inspect
import os
import pickle
import tempfile
import threading
import time
import traceback
import unittest
from array import array
from collections import defaultdict, deque
from contextlib import ExitStack
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation import decode as decode_mod
from sglang.srt.disaggregation import prefill
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.decode import DecodeRequest, DecodeTransferQueue
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import ReqToMetadataIdxAllocator
from sglang.srt.distributed import communication_op
from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_pp_mixin import (
    PPHiCacheCounts,
    PPPrefetchVerdicts,
    SchedulerPPMixin,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    PPPrefetchConsensus,
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.observability.trace import TraceNullContext
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import decode_queue
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=40, suite="base-a-test-cpu")


def _stage(first_rank: bool, succeeded, failed, prev=None):
    """A PP stage whose own senders report `succeeded` / `failed` rids."""
    return SimpleNamespace(
        pp_group=SimpleNamespace(is_first_rank=first_rank),
        disagg_prefill_transfer_queue=[],
        get_rids=lambda queue, is_send, *groups: (list(succeeded), list(failed)),
        _pp_recv_pyobj_from_prev_stage=lambda: prev,
        _pp_prefetch_linker=lambda: None,
    )


def _consensus(stage):
    return SchedulerPPMixin._pp_pd_get_prefill_transferred_ids(stage)


class TestPPPrefillTransferOutcomeConsensus(CustomTestCase):
    def test_first_stage_reports_its_own_outcomes(self):
        stage = _stage(first_rank=True, succeeded=["a"], failed=["b"])
        self.assertEqual(_consensus(stage), {"a": False, "b": True})

    def test_failure_on_any_stage_fails_the_transfer_on_every_stage(self):
        # Stage 0 finished sending before the abort; stage 1 had not.
        stage1 = _stage(
            first_rank=False,
            succeeded=["c"],
            failed=["r"],
            prev={"r": False, "c": False},
        )
        self.assertEqual(_consensus(stage1), {"r": True, "c": False})
        # The failure is carried on even where this stage itself succeeded.
        stage2 = _stage(first_rank=False, succeeded=["r"], failed=[], prev={"r": True})
        self.assertEqual(_consensus(stage2), {"r": True})

    def test_only_transfers_concluded_on_every_stage_are_released(self):
        # "a" has not concluded on the previous stages yet.
        stage = _stage(
            first_rank=False, succeeded=["a", "b"], failed=[], prev={"b": False}
        )
        self.assertEqual(_consensus(stage), {"b": False})

    def test_unconcluded_on_this_stage_is_held_back(self):
        # The previous stages concluded "a", this stage's sender is still transferring.
        stage = _stage(first_rank=False, succeeded=[], failed=[], prev={"a": True})
        self.assertEqual(_consensus(stage), {})

    def test_a_load_failure_reason_outlives_a_plain_failure_on_either_side(self):
        # Every stage ends r with the load's 503, whichever stage failed first.
        load_failed = FINISH_ABORT(
            "External KV cache load failed", HTTPStatus.SERVICE_UNAVAILABLE
        )
        queued = [SimpleNamespace(rid="r", discard_output_reason=load_failed)]
        stage = _stage(first_rank=False, succeeded=[], failed=["r"], prev={"r": True})
        stage.disagg_prefill_transfer_queue = queued
        self.assertIs(_consensus(stage)["r"], load_failed)
        stage = _stage(
            first_rank=False, succeeded=[], failed=["r"], prev={"r": load_failed}
        )
        self.assertIs(_consensus(stage)["r"], load_failed)
        # Between two reasons the earlier stage's is kept.
        earlier = FINISH_ABORT("earlier", HTTPStatus.SERVICE_UNAVAILABLE)
        stage = _stage(
            first_rank=False, succeeded=[], failed=["r"], prev={"r": earlier}
        )
        stage.disagg_prefill_transfer_queue = queued
        self.assertIs(_consensus(stage)["r"], earlier)


class TestPPLinkerPrefetchRound(CustomTestCase):
    def _linker_stage(self, rank, enabled, prev=None, rid="r"):
        rounds = []

        def round_(upstream, shutting_down):
            rounds.append((upstream, shutting_down))
            return ("round", rank)

        stage = _stage(rank == 0, succeeded=[rid], failed=[], prev=prev)
        stage.gracefully_exit = rank == 1
        linker = SimpleNamespace(pp_prefetch_round=round_)
        stage._pp_prefetch_linker = lambda: linker if enabled else None
        return stage, rounds

    def test_a_request_id_never_collides_with_the_prefetch_round(self):
        """Any rid, the old reserved key included, keeps its own outcome; the
        prefetch round rides beside the rids, never as one of them."""
        for enabled in (False, True):
            for rid in ("__pp_linker_prefetch__", "r"):
                with self.subTest(enabled=enabled, rid=rid):
                    stage0, rounds0 = self._linker_stage(0, enabled, rid=rid)
                    payload = _consensus(stage0)
                    stage1, rounds1 = self._linker_stage(
                        1, enabled, prev=pickle.loads(pickle.dumps(payload)), rid=rid
                    )
                    result = _consensus(stage1)
                    self.assertEqual(result, {rid: False})
                    self.assertIs(result.get(rid), False)
                    if enabled:
                        # Each stage tells the round whether it is shutting down.
                        self.assertEqual(
                            (rounds0, rounds1),
                            ([(None, False)], [(("round", 0), True)]),
                        )
                        self.assertEqual(result.prefetch, ("round", 1))
                    else:
                        # Linker off: the plain dict the base code returns.
                        self.assertIs(type(payload), dict)
                        self.assertIs(type(result), dict)

    def test_the_round_survives_the_ring_and_the_lag_mark_copy(self):
        consensus = PPPrefetchConsensus({"r": False}, (1, {}, [], [(1, "v")]))
        for moved in (pickle.loads(pickle.dumps(consensus)), copy.copy(consensus)):
            self.assertEqual(moved, {"r": False})
            self.assertEqual(moved.prefetch, (1, {}, [], [(1, "v")]))

    def test_the_loop_hands_the_linker_its_scheduler_before_any_request(self):
        """The PD prefill PP loop gives the linker's stall supervisor this
        scheduler (whose gracefully_exit it reads) before it takes in the
        first request, which can post the first prefetch."""
        loop = inspect.getsource(Scheduler.event_loop_pp_disagg_prefill)
        handover = "linker.pp_scheduler = self\n"
        self.assertEqual(loop.count(handover), 1)
        self.assertLess(loop.index(handover), loop.index("while True:"))
        self.assertLess(loop.index(handover), loop.index("self._pp_ingest_requests()"))

    def test_stage0_takes_the_votes_at_the_release_before_the_transfer_release(self):
        loop = inspect.getsource(Scheduler.event_loop_pp_disagg_prefill)
        hook = "self._pp_take_linker_votes(next_release_rids)\n"
        release = "self.process_disagg_prefill_transfer_queue(next_release_rids)"
        self.assertEqual(loop.count(hook), 1)
        self.assertLess(loop.index(hook), loop.index(release))
        self.assertFalse(hasattr(Scheduler, "_pp_finish_linker_prefetches"))

        prefetch = (3, {}, [], [(1, "vote")])
        for first, enabled, load_mode, expected in (
            (True, True, "prefetch", [prefetch]),
            (False, True, "prefetch", []),
            (True, True, "layer_wise", []),
            (True, False, "prefetch", []),
        ):
            taken = []
            linker = SimpleNamespace(
                load_mode=load_mode, pp_take_ring_votes=taken.append
            )
            stage = SimpleNamespace(
                enable_unified_cache_external_linker=enabled,
                tree_cache=SimpleNamespace(linker=linker if enabled else None),
                pp_group=SimpleNamespace(is_first_rank=first),
            )
            stage._pp_prefetch_linker = lambda stage=stage: (
                SchedulerPPMixin._pp_prefetch_linker(stage)
            )
            release = PPPrefetchConsensus({"r": False}, prefetch) if enabled else {}
            SchedulerPPMixin._pp_take_linker_votes(stage, release)
            self.assertEqual(taken, expected)


class _RoundStage(SchedulerPPMixin):
    """A PD prefill PP stage with only what the consensus, release and their
    transport read; its linker records the rounds and votes it gets."""

    def __init__(self, stage, rids):
        self.world_group = SimpleNamespace(cpu_group=torch.distributed.group.WORLD)
        self.pp_group = SimpleNamespace(
            is_first_rank=stage == 0, is_last_rank=stage == 1
        )
        self.enable_unified_cache_external_linker = True
        self.disagg_prefill_transfer_queue = []
        self.gracefully_exit = False
        self._pp_lagged_drain = False
        self.rids, self.upstream, self.taken = rids, [], []
        self.tree_cache = SimpleNamespace(
            linker=SimpleNamespace(
                load_mode="prefetch",
                pp_prefetch_round=self._round,
                pp_carry_votes=lambda consensus, released: consensus,
                pp_take_ring_votes=self.taken.append,
            )
        )

    def get_rids(self, queue, is_send, *groups):
        return list(self.rids), []

    def _round(self, upstream, shutting_down):
        self.upstream.append(upstream)
        return (
            (len(self.upstream), {}, [], [(0, "vote")])
            if upstream is None
            else upstream
        )


def _pp2_attn_tp2_rounds(rank, init_file):
    """Rank of PP2 x attention TP2 on CPU gloo: the transfer consensus to stage
    1 and the release consensus back to stage 0, with no rid concluded and
    with one, over the real point_to_point_pyobj and the real broadcast_pyobj
    under attn_cp_tp_broadcast_pyobj (its two group lookups stand in for the
    parallel state, over real gloo subgroups)."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        groups = [torch.distributed.new_group(ranks) for ranks in ([0, 1], [2, 3])]
        stage, tp = divmod(rank, 2)
        attn_tp = SimpleNamespace(
            world_size=2,
            rank_in_group=tp,
            rank=rank,
            ranks=[2 * stage, 2 * stage + 1],
            cpu_group=groups[stage],
        )
        attn_cp = SimpleNamespace(
            world_size=1, rank_in_group=0, rank=rank, ranks=[rank]
        )
        with (
            published_topology(
                role="scheduler",
                ranks={"world_rank": rank, "dp_rank": 0},
                tp_size=2,
                pp_size=2,
            ),
            patch.object(communication_op, "get_attn_tp_group", return_value=attn_tp),
            patch.object(communication_op, "get_attn_cp_group", return_value=attn_cp),
        ):
            for number, rids in enumerate(([], ["r"], []), start=1):
                node = _RoundStage(stage, rids)
                node.upstream = [None] * (number - 1)  # this round's number
                expected = dict.fromkeys(rids, False)
                prefetch = (number, {}, [], [(0, "vote")])
                consensus = SchedulerPPMixin._pp_pd_get_prefill_transferred_ids(node)
                assert type(consensus) is PPPrefetchConsensus, (rank, consensus)
                assert consensus == expected and consensus.prefetch == prefetch
                if stage == 0:
                    for work in node._pp_send_pyobj_to_next_stage(
                        consensus, async_send=True
                    ):
                        work.work.wait()
                    release = node._pp_recv_pyobj_from_prev_stage()
                    SchedulerPPMixin._pp_take_linker_votes(node, release)
                    assert type(release) is PPPrefetchConsensus, (rank, release)
                    assert release == expected and node.taken == [prefetch]
                else:
                    assert node.upstream[-1] == prefetch, (rank, node.upstream)
                    works, _ = SchedulerPPMixin._pp_pd_send_consensus_release_ids(
                        node, [object()], 0, None, consensus
                    )
                    for work in works:
                        work.work.wait()
                # A plain empty list still travels as size 0 and arrives as [].
                if stage == 0:
                    for work in node._pp_send_pyobj_to_next_stage([], async_send=True):
                        work.work.wait()
                else:
                    assert node._pp_recv_pyobj_from_prev_stage() == []
    except BaseException:
        # The first rank to fail takes its peers down; keep its own error.
        with open(f"{init_file}.rank{rank}", "w") as error:
            error.write(traceback.format_exc())
        raise
    finally:
        torch.distributed.destroy_process_group()


class TestPPConsensusOverRealTransport(CustomTestCase):
    def test_every_round_reaches_every_stage_and_attention_rank(self):
        """The prefetch round rides every transfer and release consensus, also
        one with no rid (an empty PPPrefetchConsensus, which the transport's
        size-0 shortcut for an empty list used to turn into []), to both
        attention TP ranks of the receiving stage."""
        with tempfile.TemporaryDirectory() as tmp:
            init = os.path.join(tmp, "init")
            try:
                torch.multiprocessing.spawn(
                    _pp2_attn_tp2_rounds, args=(init,), nprocs=4
                )
            except torch.multiprocessing.ProcessRaisedException:
                errors = {
                    rank: open(f"{init}.rank{rank}").read().splitlines()[-1]
                    for rank in range(4)
                    if os.path.exists(f"{init}.rank{rank}")
                }
                raise AssertionError(f"ranks failed: {errors}")


# s: a later request sharing r's prompt; CHUNK: a chunk budget below its extend.
ROOM, PROMPT, S, CHUNK = 7, (1, 2, 3, 4), (1, 2, 3, 4, 5, 6), 2


class _DecodeKVManager(CommonKVManager):
    """Decode's KV manager for one room, with what the receiver's init() and
    send_metadata() leave: a Success expected from each prefill stage, the
    destination sent and the transfer clock started."""

    def __init__(self, room, pp_size):
        self.request_status, self.prefill_response_tracker = {}, {}
        self.required_prefill_response_num_table = {}
        self.addr_to_rooms_tracker = defaultdict(set)
        self._staging_outstanding, self._deferred_ack_targets = {}, {}
        self._deferred_ack_poisoned_rooms = set()
        self.failure_records, self.failure_lock = {}, threading.Lock()
        self.enable_staging = False
        self.waiting_timeout = 300
        self.receiver = CommonKVReceiver(self, "prefill:8998", room)
        self.required_prefill_response_num_table[room] = pp_size
        self.update_status(room, KVPoll.WaitingForInput)
        self.receiver.init_time = time.time()
        self.heard = []

    def deliver(self, parts):
        """Mooncake's decode thread: a prefill status message for the room."""
        room, status, prefill_rank, reason = self.parse_kv_status_message(parts)
        self.heard.append((prefill_rank, status))
        self.apply_prefill_status(
            bootstrap_room=room,
            status=status,
            prefill_rank=prefill_rank,
            failure_reason=reason,
        )


class _Decode:
    """A single-rank decode receiving r: its real transfer queue polls the
    real receiver and, once it concludes, ends r and gives back what decode
    reserved for it (its KV and its metadata buffer)."""

    def __init__(self, room, pp_size):
        self.kv_mgr = _DecodeKVManager(room, pp_size)
        req = Req("r", "", array("q", [1]), SamplingParams())
        req.kv = ReqKvInfo(req_pool_idx=0, kv_allocated_len=1)
        allocator = ReqToMetadataIdxAllocator(4)
        queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
        queue.queue = decode_queue(
            ListKind.PD_RECEIVING,
            [
                DecodeRequest(
                    req=req,
                    kv_receiver=self.kv_mgr.receiver,
                    metadata_buffer_index=allocator.alloc(),
                )
            ],
        )
        queue.enable_staging = queue.enable_host_receive = False
        queue.enable_deferred_kv_release = False
        queue.gloo_group = None
        queue.tp_rank = 0
        queue.req_to_metadata_buffer_idx_allocator = allocator
        queue.metadata_buffers = SimpleNamespace(clear_slot=lambda idx: None)
        queue.tree_cache = SimpleNamespace(unlock=lambda lock: None)
        queue._commit_transfer_to_req = lambda decode_req: None
        queue.scheduler = SimpleNamespace(
            request_retirer=_LoadRetirer(),
            output_streamer=_LoadStreamer(),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            enable_decode_hicache=False,
        )
        self.req, self.queue, self.admitted = req, queue, []

    def step(self):
        self.admitted += self.queue.pop_transferred()

    def outcome(self):
        """(receiving, admitted, finish, reserved metadata buffers, holds KV)."""
        reason = self.req.finished_reason
        return (
            len(self.queue.queue),
            [req.rid for req in self.admitted],
            reason and (reason.to_json()["type"], reason.status_code),
            4 - self.queue.req_to_metadata_buffer_idx_allocator.available_size(),
            self.req.kv.holds_kv,
        )


class _PPStatusTable(dict):
    """PPConsensusStore: a stage's room statuses; PP0 collects every stage's."""

    stages = ()

    def collect(self, room):
        return [table.get(room) for table in self.stages]


class _PrefillKVManager(CommonKVManager):
    """A prefill stage's KV manager; its status messages reach decode through
    an in-memory pipe in place of the socket."""

    def __init__(self, rank, pp_size, decode):
        self.request_status, self.transfer_infos = _PPStatusTable(), {}
        self.req_to_decode_prefix_len = {}
        self._staging_outstanding, self._deferred_ack_targets = {}, {}
        self._deferred_ack_poisoned_rooms = set()
        self.failure_records, self.failure_lock = {}, threading.Lock()
        self.attn_tp_rank = self.attn_cp_rank = 0
        self.attn_cp_size, self.pp_size, self.pp_rank = 1, pp_size, rank
        self.is_dummy_cp_rank, self.bootstrap_timeout = False, 300
        self.decode = decode

    def _send_multipart_locked(self, endpoint, parts, is_ipv6=False):
        self.decode.kv_mgr.deliver(parts)


_DECODE_ENDPOINT = SimpleNamespace(endpoint="127.0.0.1", dst_port=17001, is_dummy=False)


class _LoadSender(CommonKVSender):
    """A stage's sender of the room to decode's one endpoint, bootstrapped."""

    def __init__(self, mgr, room):
        self.kv_mgr, self.bootstrap_room = mgr, room
        self.conclude_state = self._transfer_start_time = None
        self.trace_ctx = TraceNullContext()
        mgr.transfer_infos[room] = {"decode": _DECODE_ENDPOINT}
        mgr.update_status(room, KVPoll.WaitingForInput)


class _LayerWiseLinker:
    """A layer-wise external linker whose load batch lands on this stage
    (True), fails with its reads quiet (False), or raises (an exception)."""

    load_mode = "layer_wise"
    pools = {}

    def __init__(self, landed):
        self.landed = landed

    def finish_layer_wise_loading(self, counter_index):
        if isinstance(self.landed, Exception):
            raise self.landed
        return self.landed


class _PublishedKeys(set):
    """The keys a stage's tree holds: checkpoint inserts the request's tokens up
    to `up_to`; a match is the longest held key that prefixes the tokens."""

    def checkpoint(self, req, *, up_to):
        self.add(tuple(req.origin_input_ids[:up_to]))

    def match(self, tokens):
        return max((len(k) for k in self if tuple(tokens[: len(k)]) == k), default=0)


class _LoadRetirer:
    """RequestRetirer.release: release_kv_cache publishes the request's KV when
    asked to checkpoint it (and it is not barred from the tree), then the KV
    row goes back."""

    def __init__(self, tree=None):
        self.tree = tree

    def release(self, req, *, checkpoint):
        if checkpoint and not req.skip_radix_cache_insert:
            self.tree.checkpoint(req, up_to=req.extend_end)
        req.kv.req_pool_idx = None


class _LoadStreamer:
    def __init__(self):
        self.streamed = []

    def stream_output(self, reqs, return_logprob, *args):
        self.streamed += [req.rid for req in reqs]


class _LoadStage(SchedulerDisaggregationPrefillMixin, SchedulerPPMixin):
    """A PD prefill PP stage with the real batch-result, consensus, release,
    transfer-queue and idle code; its linker wrapper is the real one over a
    layer-wise linker; its pyobj ring is an in-memory pipe to the next stage."""

    is_fully_idle = Scheduler.is_fully_idle
    request_lists = Scheduler.request_lists
    _pp_microbatches_drained = Scheduler._pp_microbatches_drained

    def __init__(self, rank, pp_size, landed, decode):
        self.rank = rank
        self.kv_mgr = _PrefillKVManager(rank, pp_size, decode)
        self.inbox, self.next_stage, self.sent = deque(), None, []
        self.pp_group = SimpleNamespace(
            is_first_rank=rank == 0, is_last_rank=rank == pp_size - 1
        )
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.enable_unified_cache_external_linker = True
        self.enable_hierarchical_cache = self.enable_lmcache = False
        self.enable_overlap = False
        self.gracefully_exit = False
        self._pp_lagged_drain = False
        cache = SimpleNamespace(
            _components_tuple=(),
            components={},
            tree_core=SimpleNamespace(enable_external_cache_linker=False),
            tree_components=(ComponentType.FULL,),
            write_through_threshold=256,
            pp_rank=rank,
            pp_size=pp_size,
            pp_group=None,
            _all_reduce_attn_groups=lambda tensor, op: None,
            pretty_print=lambda: None,
            published=_PublishedKeys(),
        )
        cache.checkpoint = cache.published.checkpoint
        cache.linker = UnifiedCacheLinkerWrapper(cache, _LayerWiseLinker(landed))
        self.tree_cache = cache
        self.request_retirer = _LoadRetirer(cache.published)
        self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(4)
        self.waiting_queue, self.chunked_reqs, self.running_reqs = [], [], []
        self.grammar_manager = SimpleNamespace(grammar_queue=[])
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        self.disagg_prefill_bootstrap_queue = None
        self.disagg_prefill_pending_chunk_rids = set()
        self.disagg_decode_prealloc_queue = self.disagg_decode_transfer_queue = None
        self.dllm_config = self.hisparse_coordinator = self.uocr_runtime = None
        self.deferred_responses = None
        self.dllm_manager = SimpleNamespace(any_staging_reqs=lambda: False)
        self.request_receiver = SimpleNamespace(has_pending=lambda: False)
        self.running_batch = SimpleNamespace(is_empty=lambda: True)
        self.last_batch = None
        self.running_mbs, self.mbs = [], []
        self.batch_result_processor = SimpleNamespace(
            snapshot_auxiliary_output_starts=Mock(return_value=[]),
            move_logprobs_to_cpu=Mock(),
            consume_auxiliary_output=Mock(),
            _maybe_collect_customized_info=Mock(),
        )
        self.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
        self.output_streamer = _LoadStreamer()
        self.metrics_reporter = SimpleNamespace(
            report_prefill_stats=Mock(), enable_metrics=False
        )
        self.maybe_send_health_check_signal = Mock()
        self.attn_cp_cpu_group = self.attn_tp_cpu_group = None
        self.chunked_req = None
        self._pending_chunked_abort_req = None
        self.scheduler_stage_metrics = None
        self.kv_checksum_computer = None
        self.chunk_sends, self.bootstrap_failures = [], []

    def park(self):
        """prefill_complete: a request prefills before decode sends its
        destinations and parks in the transfer queue; the bootstrap queue polls
        it on PP0's consensus of every stage's room status."""
        self.kv_mgr.defer_decode_allocation = True
        self.kv_mgr.deferred_bootstrap = DeferredBootstrap(300)
        self.token_to_kv_pool_allocator = SimpleNamespace(page_size=1)
        self.waiting_queue = IndexedReqList(ListKind.WAITING)
        queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        queue.queue = IndexedReqList(ListKind.PD_BOOTSTRAP)
        queue.room_waiters = IndexedReqList(
            ListKind.PD_ROOM_WAITERS, req_of=lambda waiter: waiter[0]
        )
        queue.kv_manager, queue.scheduler = self.kv_mgr, self
        queue.req_to_metadata_buffer_idx_allocator = (
            self.req_to_metadata_buffer_idx_allocator
        )
        queue.pp_rank, queue.pp_size = self.rank, self.kv_mgr.pp_size
        queue.pp_poll_sync_work_list, queue.scheduler_stage_metrics = [], None
        self.disagg_prefill_bootstrap_queue = queue

    def decode_registers(self):
        """Decode's BOOTSTRAP for r's room, on this stage's bootstrap thread."""
        self.kv_mgr._handle_bootstrap_message(
            [b"BOOTSTRAP", str(ROOM).encode(), b"127.0.0.1", b"17001"]
        )

    def decode_destinations(self):
        """Decode's destinations for r's room: the room may send."""
        self.kv_mgr.transfer_infos[ROOM] = {"decode": _DECODE_ENDPOINT}
        self.kv_mgr.update_status(ROOM, KVPoll.WaitingForInput)

    def handle_bootstrap_failure(self, req):
        self.bootstrap_failures.append(req.rid)
        super().handle_bootstrap_failure(req)

    def _pp_send_pyobj_to_next_stage(self, data, async_send=False):
        self.sent.append(pickle.dumps(data))
        self.next_stage.inbox.append(self.sent[-1])
        return []

    def _pp_recv_pyobj_from_prev_stage(self):
        return pickle.loads(self.inbox.popleft())

    def _send_kv_chunk(self, req, last_chunk=False, end_idx=None):
        """The transfer worker: Success to decode once the last chunk is sent."""
        if not last_chunk:
            self.chunk_sends.append(req.rid)
        else:
            self.kv_mgr.conclude_transfer(
                bootstrap_room=req.disagg_kv_sender.bootstrap_room,
                status=KVPoll.Success,
            )

    def admit(self, rid, parked=False):
        """A request whose prefix the linker loads in the batch being launched;
        parked, it prefills before decode sent its destinations."""
        req = Req(rid, "", array("q", PROMPT), SamplingParams())
        req.extend_end = len(PROMPT)
        req.kv = ReqKvInfo(req_pool_idx=0, kv_allocated_len=1)
        req.metadata_buffer_index = self.req_to_metadata_buffer_idx_allocator.alloc()
        req.disagg_kv_sender = (
            CommonKVSender(self.kv_mgr, "prefill:8998", ROOM)
            if parked
            else _LoadSender(self.kv_mgr, ROOM)
        )
        req.pending_bootstrap = parked
        req.time_stats = Mock()
        req.bootstrap_host = prefill.FAKE_BOOTSTRAP_HOST
        self.prefill_launched_reqs.join([req])
        self.tree_cache.linker.inflight_load_rids.append(rid)
        self.tree_cache.linker.inflight_load_index = 0
        return req

    def batch(self, reqs, chunked_req=None):
        return SimpleNamespace(
            reqs=reqs,
            chunked_req=chunked_req,
            spec_info=None,
            prefill_stats=None,
            dp_cooperation_info=None,
        )

    def run_batch_tail(self, batch):
        """run_batch after the forward: the loads of the batch that just ran."""
        failed = UnifiedRadixCache.finish_external_linker_loads(
            self.tree_cache, batch.reqs
        )
        if self.chunked_req in failed:
            self._pending_chunked_abort_req = self.chunked_req

    def process_result(self, batch):
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([11] * len(batch.reqs))
        )
        self.process_batch_result_disagg_prefill(batch, result)


class TestPPOneStageLoadFailure(CustomTestCase):
    """PP3 PD prefill, layer-wise linker: the load of r's prefix lands on
    stages 0 and 2 and fails on stage 1 alone. The loop's order per
    microbatch: transfer consensus down the stages, run the batch (its loads
    finish), the last stage's release consensus around the ring, the batch's
    result, then each stage's transfer queue against the release consensus.
    With the PD local result each stage processes its result from its own
    output right after its forward, so stage 0 sends r's KV before stage 1
    runs the batch; without it every stage waits for the last stage's output.
    Decode polls r's room after each iteration; it admits r once each of the
    three stages sent its Success.

    Stage 1's failure is either a quiet failed read (the linker returns False:
    atrium's LayerCounter.finish with the load quarantine switch on or off) or
    a kept batch with the switch off (the linker raises)."""

    PP, FAILED_STAGE, ROUNDS = 3, 1, 6
    LOCAL_RESULT = {"off": False, "on": True}

    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            published_topology(
                role="scheduler",
                ranks={"world_rank": 0, "dp_rank": 0},
                pp_size=self.PP,
            )
        )
        for module in (prefill, scheduler_pp_mixin):
            stack.enter_context(
                patch.object(
                    module,
                    "poll_and_all_reduce_attn_cp_tp_group",
                    lambda senders, *groups: [sender.poll() for sender in senders],
                )
            )
        # Decode is one rank.
        stack.enter_context(
            patch.object(
                decode_mod,
                "poll_and_all_reduce",
                lambda pollers, group, **kwargs: [poller.poll() for poller in pollers],
            )
        )
        stack.enter_context(patch("torch.distributed.get_world_size", return_value=1))
        # The bootstrap poll's PP sync: each stage receives PP0's poll from the
        # stage before and sends it on; a receive nothing was sent for blocks.
        inbox = defaultdict(deque)

        def pp_sync_polls(payload, pp_group, pp_rank, pp_size, work_list):
            if pp_rank > 0:
                if not inbox[pp_rank]:
                    raise TimeoutError(
                        f"PP{pp_rank} blocks on a bootstrap poll PP{pp_rank - 1} "
                        "never sends"
                    )
                payload = inbox[pp_rank].popleft()
            if pp_rank + 1 < pp_size:
                inbox[pp_rank + 1].append(copy.deepcopy(payload))
            return payload

        stack.enter_context(
            patch("sglang.srt.disaggregation.utils.pp_sync_polls", pp_sync_polls)
        )

    def _stages(self, failure):
        self.parked = False
        self.decode = _Decode(ROOM, self.PP)
        self.stages = [
            _LoadStage(
                rank,
                self.PP,
                True if rank != self.FAILED_STAGE else failure,
                self.decode,
            )
            for rank in range(self.PP)
        ]
        for stage, after in zip(self.stages, self.stages[1:] + self.stages[:1]):
            stage.next_stage = after

    def _round(self, batches=(), local_result=False):
        """One loop iteration on every stage; returns the release consensus
        each stage received."""
        if self.parked:
            for stage in self.stages:
                stage.process_bootstrapped_queue()
        transferred = []
        for stage in self.stages:
            transferred.append(
                SchedulerPPMixin._pp_pd_get_prefill_transferred_ids(stage)
            )
            if not stage.pp_group.is_last_rank:
                stage._pp_send_pyobj_to_next_stage(transferred[-1])
        for stage, batch in zip(self.stages, batches):
            stage.run_batch_tail(batch)
            if local_result:
                stage.process_result(batch)
        last = self.stages[-1]
        SchedulerPPMixin._pp_pd_send_consensus_release_ids(
            last, [transferred[-1]], 0, None, transferred[-1]
        )
        releases = []
        for stage in self.stages:
            release = stage._pp_recv_pyobj_from_prev_stage()
            if not stage.pp_group.is_last_rank:
                SchedulerPPMixin._pp_pd_send_consensus_release_ids(
                    stage,
                    [transferred[stage.rank]],
                    0,
                    release,
                    transferred[stage.rank],
                )
            releases.append(release)
        if not local_result:
            for stage, batch in zip(self.stages, batches):
                stage.process_result(batch)
        for stage, release in zip(self.stages, releases):
            stage.process_disagg_prefill_transfer_queue(release)
        self.decode.step()
        return releases

    def _run(self, failure, local_result):
        """r's batch on every stage, then ROUNDS more loop iterations; returns
        r on each stage, the releases of each round, the queued stages and
        decode's outcome after each round. self.matched holds, per round, the
        prefix each stage's tree matches for s, a request with r's prompt
        scheduled in the next round."""
        self._stages(failure)
        reqs = [stage.admit("r") for stage in self.stages]
        batches = [stage.batch([req]) for stage, req in zip(self.stages, reqs)]
        releases, queued, decoded, self.matched = [], [], [], []
        self.extends, self.chunk_extends = [], []
        for round_ in range(self.ROUNDS + 1):
            releases.append(self._round(batches if round_ == 0 else (), local_result))
            queued.append(
                [s.rank for s in self.stages if s.disagg_prefill_transfer_queue]
            )
            decoded.append(self.decode.outcome())
            self.matched.append(
                [stage.tree_cache.published.match(PROMPT) for stage in self.stages]
            )
            self.extends.append(self._extend(S))
            self.chunk_extends.append(self._extend(S, CHUNK))
        return reqs, releases, queued, decoded

    def _run_chunked(self, failure, local_result):
        """r prefilled in three chunks, ending at 2, 3 and 4 tokens, its prefix
        loaded with the first; then ROUNDS more loop iterations. Each round
        starts with process_prefill_chunk (publish and send the previous chunk)
        and schedules the next chunk, holding r in the chunked slot until the
        last. Returns r on each stage and, per round, the request each stage
        holds in its chunked slot once the round's batch ran."""
        self._stages(failure)
        reqs = [stage.admit("r") for stage in self.stages]
        slots = []
        for round_ in range(self.ROUNDS + 1):
            batches = ()
            if round_ < 3:
                last = round_ == 2
                batches = []
                for stage, req in zip(self.stages, reqs):
                    if round_ > 0:
                        stage.process_prefill_chunk(
                            None, SimpleNamespace(batch_is_full=False)
                        )
                    req.extend_end = 2 + round_
                    stage.chunked_req = None if last else req
                    batches.append(stage.batch([req], stage.chunked_req))
            self._round(batches, local_result)
            slots.append([s.chunked_req and s.chunked_req.rid for s in self.stages])
        return reqs, slots

    def _run_parked(self, failure, local_result, *, pp0_times_out):
        """r prefilled under prefill_complete before decode sent its
        destinations: every stage parks r in its transfer queue, and each loop
        iteration starts with the bootstrap poll, PP0's consensus of every
        stage's room status, which finalizes r once every stage's room is ready
        or fails it on every stage. Decode registers for r's room before r's
        batch and sends its destinations before round 2; with pp0_times_out it
        never does and PP0's own poll times out (bootstrap timeout 0 on PP0),
        right after r's batch. Returns r on each stage and decode's outcome
        after each round."""
        self._stages(failure)
        self.parked = True
        tables = [stage.kv_mgr.request_status for stage in self.stages]
        for stage in self.stages:
            stage.park()
            stage.kv_mgr.request_status.stages = tables
        if pp0_times_out:
            self.stages[0].kv_mgr.bootstrap_timeout = 0
        reqs = [stage.admit("r", parked=True) for stage in self.stages]
        for stage in self.stages:
            stage.decode_registers()
        batches = [stage.batch([req]) for stage, req in zip(self.stages, reqs)]
        decoded = []
        with get_context().override_server_args(
            pp_size=self.PP, disaggregation_decode_allocation_policy="prefill_complete"
        ):
            for round_ in range(self.ROUNDS + 1):
                # Decode sends them only while it still waits for r.
                if round_ == 2 and not pp0_times_out and self.decode.queue.queue:
                    for stage in self.stages:
                        stage.decode_destinations()
                self._round(batches if round_ == 0 else (), local_result)
                decoded.append(self.decode.outcome())
        return reqs, decoded

    def _extend(self, tokens, chunk=None):
        """(start, count) of the extend each stage schedules for a request with
        these tokens: it starts after the prefix the stage's own tree matches
        and, with a chunk budget, runs for at most that many tokens. The next
        stage takes the previous one's hidden states as they come
        (attn_boundary.from_pp), sized and positioned by the previous stage."""
        extends = []
        for stage in self.stages:
            start = stage.tree_cache.published.match(tokens)
            count = len(tokens) - start
            extends.append((start, count if chunk is None else min(count, chunk)))
        return extends

    def test_quiet_failed_read_on_one_stage_ends_the_request_with_503_on_every_stage(
        self,
    ):
        """Stage 1 queues r with its sender failed instead of retiring it, so
        the transfer consensus (the intersection of the stages' queues) holds r,
        failed, with stage 1's 503: the next release frees r on every stage, each
        ending it with that 503 and streaming it once (stage 0's stream is the
        one the client gets), and every scheduler is idle again."""
        load_failed = ("External KV cache load failed", HTTPStatus.SERVICE_UNAVAILABLE)
        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name):
                reqs, releases, queued, _ = self._run(False, local_result)
                # Queued on every stage after the failure round, released one round on.
                self.assertEqual(queued, [[0, 1, 2]] + [[]] * self.ROUNDS)
                freed = [release["r"] for release in releases[1]]
                self.assertEqual(
                    [(f.message, f.status_code) for f in freed], [load_failed] * 3
                )
                self.assertFalse(
                    any("r" in release for round_ in releases[2:] for release in round_)
                )
                self.assertEqual(
                    [
                        (req.finished_reason.message, req.finished_reason.status_code)
                        for req in reqs
                    ],
                    [load_failed] * 3,
                )
                self.assertEqual(
                    [stage.output_streamer.streamed for stage in self.stages],
                    [["r"]] * 3,
                )
                self.assertEqual([req.kv.holds_kv for req in reqs], [False] * 3)
                self.assertEqual([req.metadata_buffer_index for req in reqs], [-1] * 3)
                self.assertEqual(
                    [
                        stage.req_to_metadata_buffer_idx_allocator.available_size()
                        for stage in self.stages
                    ],
                    [4] * 3,
                )
                self.assertEqual(
                    [len(stage.prefill_launched_reqs) for stage in self.stages],
                    [0] * 3,
                )
                self.assertEqual(
                    [stage.is_fully_idle() for stage in self.stages], [True] * 3
                )

    def test_an_earlier_stage_transfer_failure_keeps_the_load_503_on_every_stage(
        self,
    ):
        """Stage 0's own transfer of r to decode fails in the round stage 1's
        load fails (decode may cancel the room once stage 1 failed it): the
        transfer consensus reaches stage 1 already failed, and every stage still
        ends r with stage 1's 503, not the generic transfer failure."""
        load_failed = ("External KV cache load failed", HTTPStatus.SERVICE_UNAVAILABLE)
        send = _LoadStage._send_kv_chunk

        def fail_on_stage0(stage, req, last_chunk=False, end_idx=None):
            if stage.rank == 0 and last_chunk:
                stage.kv_mgr.conclude_transfer(
                    bootstrap_room=req.disagg_kv_sender.bootstrap_room,
                    status=KVPoll.Failed,
                    failure_reason="Transfer to decode failed",
                )
            else:
                send(stage, req, last_chunk, end_idx)

        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name), patch.object(
                _LoadStage, "_send_kv_chunk", fail_on_stage0
            ):
                reqs, releases, queued, _ = self._run(False, local_result)
                self.assertEqual(queued, [[0, 1, 2]] + [[]] * self.ROUNDS)
                self.assertEqual(
                    [
                        (f.message, f.status_code) if f is not True else f
                        for f in (release["r"] for release in releases[1])
                    ],
                    [load_failed] * 3,
                )
                self.assertEqual(
                    [
                        (req.finished_reason.message, req.finished_reason.status_code)
                        for req in reqs
                    ],
                    [load_failed] * 3,
                )
                self.assertEqual([req.kv.holds_kv for req in reqs], [False] * 3)
                self.assertEqual(
                    [stage.is_fully_idle() for stage in self.stages], [True] * 3
                )

    def test_quiet_failed_read_on_one_stage_fails_the_room_on_decode_in_that_round(
        self,
    ):
        """Stages 0 and 2 send their Success to decode; stage 1, whose load
        failed, sends it Failed through the failure path a transfer error takes,
        so in the round the load failed decode's receiver polls Failed and
        decode ends r with its 500 and gives back r's KV and metadata buffer;
        it never admits r. Prefill ends r one round later, with its 503."""
        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name):
                _, _, _, decoded = self._run(False, local_result)
                self.assertEqual(
                    decoded,
                    [(0, [], ("abort", HTTPStatus.INTERNAL_SERVER_ERROR), 0, False)]
                    * (self.ROUNDS + 1),
                )
                self.assertEqual(self.decode.kv_mgr.request_status, {})

    def test_load_failed_on_one_stage_leaves_every_stage_tree_alike(self):
        """Each stage composes its own batches from its own tree, so the trees
        must hold the same keys at every scheduling point: s, r's prompt, must
        match the same prefix on every stage in every round after r's batch, and
        once r failed no stage may keep r's KV in its tree."""
        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name):
                self._run(False, local_result)
                self.assertEqual(self.matched, [[0, 0, 0]] * (self.ROUNDS + 1))
                self.assertEqual(
                    [stage.tree_cache.published for stage in self.stages],
                    [set()] * self.PP,
                )

    def test_load_failed_on_one_stage_gives_the_stages_different_extend_shapes(self):
        """(b) s, scheduled in a round after r's batch, must extend the same
        tokens on every stage: r failed, so from the start of s. With stage 1's
        tree missing r's prompt, stage 1 extends 6 tokens and stages 0 and 2
        extend 2, so stage 1's forward gets 2 tokens' hidden states for its
        6-token batch."""
        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name):
                self._run(False, local_result)
                self.assertEqual(
                    self.extends, [[(0, len(S))] * self.PP] * (self.ROUNDS + 1)
                )

    def test_load_failed_on_one_stage_misaligns_a_chunk_of_the_same_size(self):
        """(c) With a chunk budget below s's extend every stage runs CHUNK
        tokens, so the shapes agree, but stage 1 computes positions 0 and 1 on
        stage 0's hidden states for positions 4 and 5: no error, wrong KV."""
        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name):
                self._run(False, local_result)
                self.assertEqual(
                    self.chunk_extends, [[(0, CHUNK)] * self.PP] * (self.ROUNDS + 1)
                )

    def test_native_path_builds_each_stage_batch_from_its_own_tree(self):
        """Switch off, no external load: native PP also composes each stage's
        batch from that stage's own tree (get_new_batch_prefill on every stage),
        so trees that differ for any reason give the same shape failure or
        silent misalignment; falling back to native does not remove the cause."""
        self._stages(True)
        for stage in self.stages:
            stage.tree_cache.published.add(PROMPT[:2] if stage.rank == 1 else PROMPT)
        self.assertEqual(self._extend(S), [(4, 2), (2, 4), (4, 2)])
        self.assertEqual(self._extend(S, CHUNK), [(4, 2), (2, 2), (4, 2)])

    def test_chunk_load_failed_on_one_stage_keeps_the_chunks_in_lockstep(self):
        """r's prefix loads with its first chunk and fails on stage 1 alone.
        Every stage keeps r in its chunked slot until its last chunk, so the
        stages compose the same batches; stage 1 sends no KV of r after the
        failure; at the last chunk r enters stage 1's
        transfer queue with its sender failed, and the transfer consensus ends
        it with the load's 503 on every stage, and fails the room on decode."""
        load_failed = ("External KV cache load failed", HTTPStatus.SERVICE_UNAVAILABLE)
        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name):
                reqs, slots = self._run_chunked(False, local_result)
                self.assertEqual(
                    slots,
                    [["r"] * self.PP] * 2 + [[None] * self.PP] * (self.ROUNDS - 1),
                )
                self.assertEqual(
                    [stage.chunk_sends for stage in self.stages],
                    [["r", "r"], [], ["r", "r"]],
                )
                self.assertEqual(
                    [
                        (req.finished_reason.message, req.finished_reason.status_code)
                        for req in reqs
                    ],
                    [load_failed] * self.PP,
                )
                self.assertEqual(
                    self.decode.outcome(),
                    (0, [], ("abort", HTTPStatus.INTERNAL_SERVER_ERROR), 0, False),
                )
                self.assertEqual(
                    [stage.is_fully_idle() for stage in self.stages], [True] * self.PP
                )

    def test_parked_load_failed_on_one_stage_ends_it_with_503_and_fails_the_room_on_decode(
        self,
    ):
        """prefill_complete: r's load fails on stage 1 while r waits for
        decode's destinations. Every stage keeps r parked, so the stages poll
        the same rooms; once decode sent its destinations every stage finalizes
        r on PP0's consensus, stages 0 and 2 send their Success and stage 1 its
        Failed, and the transfer consensus ends r with stage 1's 503 on every
        stage. In that round decode's receiver polls Failed and decode ends r
        with its 500 and gives back what it reserved; no stage publishes r.
        Stage 1 tells decode twice: through its room's bootstrap record and
        through the transfer status."""
        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name):
                reqs, decoded = self._run_parked(
                    False, local_result, pp0_times_out=False
                )
                self._assert_parked_load_failure(
                    reqs,
                    decoded,
                    [(0, KVPoll.Success), (1, KVPoll.Failed), (1, KVPoll.Failed)]
                    + [(2, KVPoll.Success)],
                )

    def test_parked_load_failed_on_one_stage_and_transfer_failed_on_an_earlier_one_ends_it_with_503(
        self,
    ):
        """As above, with stage 0's own transfer of r failing (a plain Failed)
        in the round stage 1 fails r's room: every stage still ends r with
        stage 1's 503."""
        send = _LoadStage._send_kv_chunk

        def fail_on_stage0(stage, req, last_chunk=False, end_idx=None):
            if stage.rank == 0 and last_chunk:
                stage.kv_mgr.conclude_transfer(
                    bootstrap_room=req.disagg_kv_sender.bootstrap_room,
                    status=KVPoll.Failed,
                    failure_reason="Transfer to decode failed",
                )
            else:
                send(stage, req, last_chunk, end_idx)

        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name), patch.object(
                _LoadStage, "_send_kv_chunk", fail_on_stage0
            ):
                reqs, decoded = self._run_parked(
                    False, local_result, pp0_times_out=False
                )
                self._assert_parked_load_failure(
                    reqs,
                    decoded,
                    [(0, KVPoll.Failed), (0, KVPoll.Failed), (1, KVPoll.Failed)]
                    + [(1, KVPoll.Failed), (2, KVPoll.Success)],
                )

    def test_parked_pp0_poll_failed_takes_the_bootstrap_failure_path(self):
        """prefill_complete, no load failure: decode never sends its
        destinations and PP0's own poll fails r (its bootstrap timeout). Every
        stage fails r on that poll in the next round through
        handle_bootstrap_failure, ending it with its 500; decode hears r's
        readiness and then Failed from every stage, and ends r with its 500."""
        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name):
                reqs, decoded = self._run_parked(True, local_result, pp0_times_out=True)
                self._assert_bootstrap_failure_path(reqs, decoded)

    def test_parked_load_failed_on_one_stage_and_pp0_poll_failed_takes_the_bootstrap_failure_path(
        self,
    ):
        """As above, with r's load also failing on stage 1: PP0's failed poll
        still fails r on every stage through handle_bootstrap_failure, with
        its 500, and decode hears the same messages."""
        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name):
                reqs, decoded = self._run_parked(
                    False, local_result, pp0_times_out=True
                )
                self._assert_bootstrap_failure_path(reqs, decoded)

    def _assert_parked_load_failure(self, reqs, decoded, settled):
        """Decode receives r until its destinations, then hears r's readiness
        and `settled` and ends r; every stage ends r with stage 1's 503."""
        self.assertEqual(
            decoded,
            [(1, [], None, 1, True)] * 2
            + [(0, [], ("abort", HTTPStatus.INTERNAL_SERVER_ERROR), 0, False)]
            * (self.ROUNDS - 1),
        )
        self.assertEqual(
            self.decode.kv_mgr.heard,
            [(rank, KVPoll.WaitingForInput) for rank in range(self.PP)] + settled,
        )
        self.assertEqual(
            [stage.bootstrap_failures for stage in self.stages], [[]] * self.PP
        )
        self.assertEqual(
            [
                (req.finished_reason.message, req.finished_reason.status_code)
                for req in reqs
            ],
            [("External KV cache load failed", HTTPStatus.SERVICE_UNAVAILABLE)]
            * self.PP,
        )
        self._assert_parked_request_retired(reqs)

    def _assert_bootstrap_failure_path(self, reqs, decoded):
        self.assertEqual(
            decoded,
            [(0, [], ("abort", HTTPStatus.INTERNAL_SERVER_ERROR), 0, False)]
            * (self.ROUNDS + 1),
        )
        self.assertEqual(
            self.decode.kv_mgr.heard,
            [(rank, KVPoll.WaitingForInput) for rank in range(self.PP)]
            + [(rank, KVPoll.Failed) for rank in range(self.PP)],
        )
        self.assertEqual(
            [stage.bootstrap_failures for stage in self.stages], [["r"]] * self.PP
        )
        self.assertEqual(
            [req.finished_reason.status_code for req in reqs],
            [HTTPStatus.INTERNAL_SERVER_ERROR] * self.PP,
        )
        self._assert_parked_request_retired(reqs)

    def _assert_parked_request_retired(self, reqs):
        """Streamed once per stage, published on none, every stage idle."""
        self.assertEqual(
            [stage.output_streamer.streamed for stage in self.stages], [["r"]] * self.PP
        )
        self.assertEqual(
            [stage.tree_cache.published for stage in self.stages], [set()] * self.PP
        )
        self.assertEqual([req.kv.holds_kv for req in reqs], [False] * self.PP)
        self.assertEqual(
            [
                stage.req_to_metadata_buffer_idx_allocator.available_size()
                for stage in self.stages
            ],
            [4] * self.PP,
        )
        self.assertEqual(
            [stage.is_fully_idle() for stage in self.stages], [True] * self.PP
        )

    def test_kept_batch_switch_off_on_one_stage_raises_out_of_its_scheduler_step(self):
        """With the switch off a kept batch raises in finish_layer_wise_loading;
        it leaves stage 1's run_batch unhandled (fail-stop: the scheduler
        process exits and takes the prefill server down), it does not hang."""
        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name):
                with self.assertRaisesRegex(RuntimeError, "not quiet in time"):
                    self._run(
                        RuntimeError("layer-wise load not quiet in time"), local_result
                    )

    def test_no_load_failure_adds_no_byte_to_either_consensus(self):
        """Every load lands: each transfer and release consensus a stage sends
        is the plain dict of the base ring, byte for byte."""
        nothing, r_done = pickle.dumps({}), pickle.dumps({"r": False})
        # Transfer, then release, per round; the last stage sends the release only.
        relay = [nothing, nothing, r_done, r_done] + [nothing] * 2 * (self.ROUNDS - 1)
        last = [nothing, r_done] + [nothing] * (self.ROUNDS - 1)
        for name, local_result in self.LOCAL_RESULT.items():
            with self.subTest(local_result=name):
                reqs, _, queued, decoded = self._run(True, local_result)
                self.assertEqual(
                    [stage.sent for stage in self.stages], [relay, relay, last]
                )
                self.assertEqual(queued, [[0, 1, 2]] + [[]] * self.ROUNDS)
                # r's KV loaded: every stage publishes it with its release, a
                # round after its result, so s misses r's prompt in that round.
                self.assertEqual(
                    self.matched,
                    [[0] * self.PP] + [[len(PROMPT)] * self.PP] * self.ROUNDS,
                )
                # That round s recomputes r's 4 tokens: it extends 6, not 2.
                self.assertEqual(
                    self.extends,
                    [[(0, len(S))] * self.PP] + [[(4, 2)] * self.PP] * self.ROUNDS,
                )
                self.assertEqual(
                    [stage.tree_cache.published for stage in self.stages],
                    [{PROMPT}] * self.PP,
                )
                # Decode admits r, with its KV, in the round the stages sent it.
                self.assertEqual(
                    decoded, [(0, ["r"], None, 0, True)] * (self.ROUNDS + 1)
                )
                self.assertEqual(
                    [req.finished_reason.to_json() for req in reqs],
                    [FINISH_LENGTH(length=0).to_json()] * 3,
                )


class _OtherRelayObject:
    """An object another layer appends to the request relay (atrium's Verdicts)."""


class TestPPRelayExtras(CustomTestCase):
    def test_relay_extras_leave_other_relay_objects_in_place(self):
        cache = SimpleNamespace(pp_counts_in=[], pp_verdicts_in=deque())
        stage = SimpleNamespace(tree_cache=cache)
        other = _OtherRelayObject()
        received = ["r0", other, PPHiCacheCounts([[1, 2]]), PPPrefetchVerdicts([1, 0])]
        kept = SchedulerPPMixin._pp_take_relay_extras(stage, received + ["r1"])
        self.assertEqual(kept, ["r0", other, "r1"])
        self.assertEqual(
            (cache.pp_counts_in, list(cache.pp_verdicts_in)), ([[1, 2]], [1, 0])
        )


if __name__ == "__main__":
    unittest.main()
