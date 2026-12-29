"""PP prefill stages must release each transfer in the same iteration and the same way.

Each PP stage sends the KV of its own layers, so its sender can conclude a
transfer at a different time, or with a different result, than the other
stages. PP0 decides from every stage's status in PPConsensusStore and forwards
the decision; every stage applies it instead of its own local poll.
"""

import threading
import time
import unittest
from collections import deque
from functools import partial
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation import prefill as prefill_module  # noqa: E402
from sglang.srt.disaggregation import utils  # noqa: E402
from sglang.srt.disaggregation.base import KVPoll  # noqa: E402
from sglang.srt.disaggregation.common.conn import (  # noqa: E402
    CommonKVManager,
    _pp_abort_key,
    _pp_held_key,
)
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.disaggregation.pp_consensus_store import (  # noqa: E402
    PPConsensusStore,
)
from sglang.srt.disaggregation.prefill import (  # noqa: E402
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import (  # noqa: E402
    ABORT_REASON_DECODE,
    ABORT_REASON_REQUEST,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    poll_and_all_reduce_transfer_release,
)
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import get_parallel  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402
from sglang.test.scheduler_test_utils import (  # noqa: E402
    FakeReq,
    leaving_retirer,
)

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class _PPGroup:
    """In-process stand-in for the PP CPU group shared by both stages."""

    def __init__(self):
        self._broadcast = None
        self._inflight = deque()
        self.sends = 0

    def broadcast_object(self, obj, src=0):
        if obj is not None:
            self._broadcast = obj
        return self._broadcast

    def send_object(self, obj, dst, async_send=False, tag=0):
        self.sends += 1
        self._inflight.append(obj)
        return []

    def recv_object(self, src, tag=0):
        return self._inflight.popleft()


class _Sender:
    """Reads the stage's real store the way CommonKVSender does."""

    def __init__(self, kv_mgr, room, new_room=None, **kwargs):
        self.bootstrap_server_url = "test"
        self.kv_mgr = kv_mgr
        self.bootstrap_room = room if new_room is None else new_room
        self.local_polls = 0

    def poll(self):
        self.local_polls += 1
        return self.kv_mgr.request_status[self.bootstrap_room]

    def poll_pp_release(self):
        return CommonKVManager.check_status_pp_release(self.kv_mgr, self.bootstrap_room)

    def poll_pp_consensus(self):
        return CommonKVManager.check_status_pp_consensus(
            self.kv_mgr, self.bootstrap_room
        )

    def pp_failure_reason(self):
        return self.kv_mgr.pp_failure_reason(self.bootstrap_room)

    def clear(self):
        self.kv_mgr.request_status.pop(_pp_abort_key(self.bootstrap_room), None)
        self.kv_mgr.request_status.pop(self.bootstrap_room, None)

    def failure_exception(self):
        self.clear()
        raise RuntimeError(self.kv_mgr.failure_records.get(self.bootstrap_room))

    def get_transfer_metric(self):
        return None


class _Stage(SchedulerDisaggregationPrefillMixin):
    """One prefill PP stage running the real transfer-queue release path."""

    def __init__(self, pp_rank, pp_group):
        self.pp_rank = pp_rank
        self.store = PPConsensusStore(2, pp_rank, pp_group)
        self.kv_mgr = SimpleNamespace(
            request_status=self.store,
            failure_records={},
            failure_lock=threading.Lock(),
            _status_lock=threading.Lock(),
            deferred_bootstrap=None,
        )
        for name in (
            "void_prefill_load",
            "clear_void_prefill_load",
            "pp_failure_reason",
        ):
            setattr(
                self.kv_mgr, name, partial(getattr(CommonKVManager, name), self.kv_mgr)
            )
        self.kv_mgr._room_awaits_release = partial(
            CommonKVManager._room_awaits_release, self.kv_mgr
        )
        self.pp_group = SimpleNamespace(
            recv_object=pp_group.recv_object, send_object=pp_group.send_object
        )
        self.pp_transfer_poll_send_window = PPSyncSendWindow(rounds=1)
        self.attn_cp_cpu_group = self.attn_tp_cpu_group = None
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.transfer_backend = TransferBackend.MOONCAKE
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(4)
        self.request_retirer = leaving_retirer()
        self.metrics_reporter = SimpleNamespace(enable_metrics=True)
        self.metrics_collector = Mock()
        self.scheduler_stage_metrics = None
        self.streamed = []
        self.output_streamer = SimpleNamespace(
            stream_output=lambda reqs, *args: self.streamed.extend(
                (req.rid, req.finished_reason) for req in reqs
            )
        )
        self._release_mm_inputs = lambda req: None

    def release(self):
        # Both stages share one process; scope the parallel place per stage.
        with get_parallel().override(pp_rank=self.pp_rank, pp_size=2, tp_rank=0):
            return self.process_disagg_prefill_transfer_queue()

    def transfer(self, rid, room, status=KVPoll.Transferring):
        self.store[room] = status
        req = FakeReq(
            rid=rid,
            bootstrap_room=room,
            bootstrap_host=prefill_module.FAKE_BOOTSTRAP_HOST,
            metadata_buffer_index=self.req_to_metadata_buffer_idx_allocator.alloc(),
            pending_bootstrap=False,
            finished_reason=None,
            return_logprob=False,
            return_routed_experts=False,
            disagg_kv_sender=_Sender(self.kv_mgr, room),
            time_stats=SimpleNamespace(
                set_prefill_kv_transfer_finish_time=lambda: None,
                set_completion_time=lambda: None,
                trace_ctx=SimpleNamespace(abort=lambda **kw: None),
            ),
        )
        req.finish_outside_step = lambda reason: setattr(req, "finished_reason", reason)
        move([req], self.disagg_prefill_transfer_queue)
        return req

    def fail(self, room, reason):
        """Fail a room the way a backend does: record the reason, then mark Failed."""
        CommonKVManager.record_failure(self.kv_mgr, room, reason)
        self.store[room] = KVPoll.Failed


def _classify(req, message, status_code=None):
    # A real transfer error carries a 500; a requested abort carries none.
    req.finished_reason = (
        "error" if status_code == HTTPStatus.INTERNAL_SERVER_ERROR else "abort"
    )


class TestPPPrefillReleaseConsensus(CustomTestCase):
    def setUp(self):
        self._patches = [
            patch.object(utils, "_all_reduce_polls", lambda polls, group: polls),
            patch.object(prefill_module, "prepare_abort", _classify),
            patch(
                "sglang.srt.distributed.communication_op.attn_cp_tp_broadcast_pyobj",
                lambda x: x,
            ),
        ]
        for p in self._patches:
            p.start()
        self.pp_group = _PPGroup()
        self.pp0 = _Stage(0, self.pp_group)
        self.pp1 = _Stage(1, self.pp_group)

    def tearDown(self):
        self.pp1.store.close()
        self.pp0.store.close()
        for p in self._patches:
            p.stop()

    def _replicated(self, key, expected):
        deadline = time.monotonic() + 2
        while self.pp0.store.collect(key) != expected:
            self.assertLess(time.monotonic(), deadline, f"{key} not replicated")
            time.sleep(0.01)

    def _iterate(self):
        """One scheduler iteration: PP0 decides and forwards, PP1 applies."""
        return self.pp0.release(), self.pp1.release()

    def _both(self, rid, room):
        return self.pp0.transfer(rid, room), self.pp1.transfer(rid, room)

    def _result(self, stage, reqs, failed=(), parked=False, size=2):
        def drop_failed(batch):
            for req in batch:
                if req.rid in failed:
                    prefill_module.void_failed_load(req)
            return []

        def retry(req, src, *, new_room, hold_kv):
            self.assertIs(hold_kv, linker.hold_kv)
            self.assertIs(req.owner_list, src)
            req.bootstrap_room = new_room
            move([req], stage.waiting_queue)

        linker = Mock()
        stage.tree_cache = SimpleNamespace(
            linker=SimpleNamespace(cache_linker=linker),
            external_linker_finishes_itself=True,
            drop_failed_external_loads=drop_failed,
        )
        stage.enable_unified_cache_external_linker = True
        stage.chunked_req = None
        stage.prefill_launched_reqs = IndexedReqList(ListKind.PREFILL_LAUNCHED)
        stage.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(reqs, stage.prefill_launched_reqs)
        stage._pp_sync_voided_loads = Mock()
        stage.requeue_failed_load = retry
        stage.kv_mgr.quarantine_eager_recompute_sender = Mock()
        stage.kv_mgr.request_eager_recompute = Mock()
        stage.kv_mgr.install_eager_recompute_sender = Mock()
        stage.kv_mgr.revoke_eager_recompute = Mock()
        stage.batch_result_processor = stage.metrics_reporter = Mock()
        stage.spec_algorithm = Mock(is_eagle=lambda: False)
        stage.maybe_send_health_check_signal = stage.checkpoint_disagg_prefill = Mock()
        stage._can_send_kv_on_transfer_info = lambda: False
        stage.sent = []
        stage.send_kv = lambda req: stage.sent.append(req.rid)
        for req in reqs:
            req.pending_bootstrap = parked
            req.to_finish = req.grammar = req.discard_output_reason = None
            req.request_discard = lambda reason, r=req: setattr(
                r, "discard_output_reason", reason
            )
            req.return_sampling_mask = False
            req.output_ids = []
            req.time_stats = Mock()
            req.disagg_kv_sender.mark_prefill_complete = Mock()
        batch = Mock(reqs=reqs, chunked_req=None, spec_info=None)
        result = Mock(
            copy_done=None,
            logits_output=None,
            next_draft_input=None,
            auxiliary_host_output=None,
            routed_experts_output=None,
            indexer_topk_output=None,
            kv_weight_version_record=None,
        )
        result.next_token_ids.tolist.return_value = [1] * len(reqs)
        with (
            get_parallel().override(pp_rank=stage.pp_rank, pp_size=size, tp_rank=0),
            patch.object(
                prefill_module,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="prefill_complete"
                ),
            ),
        ):
            stage.process_batch_result_disagg_prefill(batch, result)

    def test_healthy_load_sends_at_local_result_without_store_access(self):
        reqs = self._both("good", 8)
        self._replicated(8, [KVPoll.Transferring] * 2)
        for stage, req in zip((self.pp0, self.pp1), reqs):
            with patch.object(
                stage.kv_mgr, "request_status", wraps=stage.store
            ) as store:
                self._result(stage, [req])
                self.assertEqual(stage.sent, ["good"])
                req.disagg_kv_sender.mark_prefill_complete.assert_called_once()
                self.assertEqual(store.mock_calls, [])
                stage.release()
                self.assertEqual(store.collect.call_count, 1 - stage.pp_rank)
                stage._pp_sync_voided_loads.assert_not_called()

    def _failed_results(self, both=False, parked=False):
        bad = self._both("bad", 8)
        good = self._both("good", 9)
        for i, stage in enumerate((self.pp0, self.pp1)):
            fails = both or i == 1
            self._result(stage, [bad[i], good[i]], ["bad"] if fails else [], parked)
            self.assertEqual(
                stage.sent, [] if parked else ["good"] if fails else ["bad", "good"]
            )
            self.assertEqual(
                bad[i].disagg_kv_sender.mark_prefill_complete.call_count, int(not fails)
            )
            good[i].disagg_kv_sender.mark_prefill_complete.assert_called_once()
        self._replicated(
            8, [KVPoll.Failed if both else KVPoll.Transferring, KVPoll.Failed]
        )
        return bad

    def _assert_retry(self, bad, parked=False):
        self.assertEqual(bad[0].bootstrap_room, bad[1].bootstrap_room)
        self.assertNotIn(bad[0].bootstrap_room, (None, 8))
        for stage, req in zip((self.pp0, self.pp1), bad):
            self.assertEqual(list(stage.waiting_queue), [req])
            stage.tree_cache.linker.cache_linker.load_requeued.assert_called_once_with(
                "bad"
            )
            self.assertEqual(stage._pp_sync_voided_loads.call_count, int(not parked))
            self.assertNotIn(_pp_abort_key(8), stage.store)
            stage.kv_mgr.revoke_eager_recompute.assert_called_once_with(
                8, req.bootstrap_room
            )
        self.pp0.kv_mgr.request_eager_recompute.assert_called_once_with(
            8, bad[0].bootstrap_room
        )
        self.pp1.kv_mgr.request_eager_recompute.assert_not_called()

    def test_failed_stage_does_not_wait_for_other_send(self):
        bad = self._failed_results()
        self._iterate()
        self._iterate()
        self._assert_retry(bad)

    def test_two_failed_stages_retry_once(self):
        bad = self._failed_results(both=True)
        self._iterate()
        self._assert_retry(bad)

    def test_abort_beats_void(self):
        self._failed_results()
        self.pp0.fail(8, ABORT_REASON_REQUEST)
        self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual(stage.streamed, [("bad", "abort")])
            self.assertNotIn(_pp_abort_key(8), stage.store)
            self.assertNotIn(8, stage.store)
            self.assertFalse(stage.waiting_queue)

    def _poll_parked(self, bad):
        self._iterate()
        for stage, req in zip((self.pp0, self.pp1), bad):
            with get_parallel().override(pp_rank=stage.pp_rank, pp_size=2, tp_rank=0):
                polls = utils.poll_and_all_reduce_prefill_pp_sections(
                    [[], [], [req.disagg_kv_sender]],
                    None,
                    None,
                    stage.pp_group,
                    stage.pp_rank,
                    2,
                    stage.pp_transfer_poll_send_window,
                    0,
                )
                stage._resolve_parked_bootstrap(parked=[req], polls=polls[-1])

    def test_parked_void_uses_bootstrap_poll(self):
        bad = self._failed_results(parked=True)
        self._poll_parked(bad)
        self._assert_retry(bad, parked=True)

    def test_parked_void_revokes_held_send(self):
        bad = self._failed_results(parked=True)
        bad[0].kv_sent_on_transfer_info = True
        self._poll_parked(bad)
        self._assert_retry(bad, parked=True)

    def test_abort_beats_parked_void_with_held_send(self):
        bad = self._failed_results(parked=True)
        bad[0].kv_sent_on_transfer_info = True
        self.pp1._can_send_kv_on_transfer_info = lambda: True
        self.pp0.fail(8, ABORT_REASON_REQUEST)
        self._poll_parked(bad)
        self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual(stage.streamed, [("bad", "abort")])
            self.assertNotIn(_pp_abort_key(8), stage.store)

    def test_single_stage_requeues_at_result(self):
        req = self.pp0.transfer("bad", 8)
        self._result(self.pp0, [req], ["bad"], size=1)
        self.assertEqual(list(self.pp0.waiting_queue), [req])
        self.assertEqual(self.pp0.sent, [])
        self.pp0.kv_mgr.revoke_eager_recompute.assert_not_called()

    def test_release_waits_for_every_stage_then_frees_together(self):
        self._both("x", 8)
        self.pp0.store[8] = KVPoll.Success
        self._replicated(8, [KVPoll.Success, KVPoll.Transferring])

        # PP1's transfer is still running: neither stage releases.
        self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual(len(stage.disagg_prefill_transfer_queue), 1)
            self.assertEqual(stage.streamed, [])

        self.pp1.store[8] = KVPoll.Success
        self._replicated(8, [KVPoll.Success, KVPoll.Success])
        self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual(list(stage.disagg_prefill_transfer_queue), [])
            self.assertEqual([rid for rid, _ in stage.streamed], ["x"])
            self.assertEqual(
                stage.req_to_metadata_buffer_idx_allocator.available_size(), 4
            )

    def test_late_local_conclusion_waits_for_pp0(self):
        _, req1 = self._both("x", 10)
        self._replicated(10, [KVPoll.Transferring] * 2)

        self.pp0.release()
        # PP1 concludes locally after PP0 already decided "not yet".
        self.pp1.store[10] = KVPoll.Success
        self.pp1.release()

        self.assertEqual(list(self.pp1.disagg_prefill_transfer_queue), [req1])
        self.assertEqual(self.pp1.streamed, [])
        # The local poll that fires conclusion side effects only runs on release.
        self.assertEqual(req1.disagg_kv_sender.local_polls, 0)

        self.pp0.store[10] = KVPoll.Success
        self._replicated(10, [KVPoll.Success] * 2)
        self._iterate()
        self.assertEqual(self.pp1.streamed, [("x", req1.finished_reason)])
        self.assertEqual(req1.disagg_kv_sender.local_polls, 1)

    def test_failure_on_one_stage_carries_its_classification_everywhere(self):
        """A stage that succeeded locally must not report a 500 for a request
        another stage saw aborted; it concludes with the agreed classification."""
        for room, reason, expected in (
            (20, ABORT_REASON_DECODE, "abort"),
            (21, ABORT_REASON_REQUEST, "abort"),
            (22, "Failed to send kv chunk", "error"),
        ):
            with self.subTest(reason=reason):
                self.pp0.streamed.clear()
                self.pp1.streamed.clear()
                self._both("x", room)
                self.pp0.store[room] = KVPoll.Success
                self.pp1.fail(room, reason)
                self._replicated(room, [KVPoll.Success, KVPoll.Failed])

                self._iterate()

                # PP0 succeeded locally and holds no reason, yet concludes
                # the request the way PP1 saw it.
                self.assertEqual(self.pp0.streamed, [("x", expected)])
                self.assertEqual(self.pp1.streamed, [("x", expected)])
                self.assertEqual(list(self.pp0.disagg_prefill_transfer_queue), [])
                self.assertEqual(list(self.pp1.disagg_prefill_transfer_queue), [])

    def test_real_error_on_any_stage_outranks_an_abort_on_another(self):
        """One stage's transfer error must not be hidden by an abort on another."""
        self._both("x", 13)
        self.pp0.fail(13, ABORT_REASON_REQUEST)
        self.pp1.fail(13, "Failed to send kv chunk")
        self._replicated(13, [KVPoll.Failed, KVPoll.Failed])

        self._iterate()

        self.assertEqual(self.pp0.streamed, [("x", "error")])
        self.assertEqual(self.pp1.streamed, [("x", "error")])
        self.pp0.metrics_collector.increment_transfer_failed_reqs.assert_called_once()

    def test_requested_abort_is_not_counted_as_transfer_failure(self):
        """A requested abort must not inflate the transfer-failure metric."""
        self._both("x", 14)
        self.pp0.store[14] = KVPoll.Success
        self.pp1.fail(14, ABORT_REASON_DECODE)
        self._replicated(14, [KVPoll.Success, KVPoll.Failed])

        self._iterate()

        for stage in (self.pp0, self.pp1):
            self.assertEqual(stage.streamed, [("x", "abort")])
            stage.metrics_collector.increment_transfer_failed_reqs.assert_not_called()

    def test_failure_waits_for_every_stage_to_conclude(self):
        # One stage failed the room while the other stage's transfer worker
        # still sends from (and into) its pages: no stage may free the KV yet.
        for room, failed, sending in (
            (30, self.pp0, self.pp1),
            (31, self.pp1, self.pp0),
        ):
            with self.subTest(failed_stage=failed.pp_rank):
                self.pp0.streamed.clear()
                self.pp1.streamed.clear()
                self._both("x", room)
                failed.fail(room, ABORT_REASON_REQUEST)
                expected = [KVPoll.Transferring] * 2
                expected[failed.pp_rank] = KVPoll.Failed
                self._replicated(room, expected)

                self._iterate()
                for stage in (self.pp0, self.pp1):
                    self.assertEqual(len(stage.disagg_prefill_transfer_queue), 1)
                    self.assertEqual(stage.streamed, [])

                # The sending stage concludes: both stages release together.
                sending.store[room] = KVPoll.Success
                expected[sending.pp_rank] = KVPoll.Success
                self._replicated(room, expected)
                self._iterate()
                for stage in (self.pp0, self.pp1):
                    self.assertEqual(list(stage.disagg_prefill_transfer_queue), [])
                    self.assertEqual(stage.streamed, [("x", "abort")])

    @staticmethod
    def _count_staging(mgr):
        """Give a stage's manager the real staging counts and their PP sync."""
        mgr.defer_decode_allocation = False
        mgr._staging_outstanding = {}
        mgr._staging_lock = threading.Lock()
        for name in (
            "staging_holds_success",
            "_add_staging_outstanding",
            "_pop_staging_outstanding",
            "_sync_staging_held",
        ):
            setattr(mgr, name, partial(getattr(CommonKVManager, name), mgr))

    def test_success_waits_for_staging_chunks_on_every_stage(self):
        # A stage holds Success while its staging chunks are outstanding; PP0
        # must see PP1's hold through the store.
        for stage in (self.pp0, self.pp1):
            self._count_staging(stage.kv_mgr)
        self._both("x", 40)
        self.pp1.kv_mgr._add_staging_outstanding(40, 1)
        self.pp0.store[40] = KVPoll.Success
        self.pp1.store[40] = KVPoll.Success
        self._replicated(40, [KVPoll.Success, KVPoll.Success])

        self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual(len(stage.disagg_prefill_transfer_queue), 1)

        self.pp1.kv_mgr._add_staging_outstanding(40, -1)
        self._replicated(_pp_held_key(40), [None, 0])
        self._iterate()
        for stage in (self.pp0, self.pp1):
            self.assertEqual(list(stage.disagg_prefill_transfer_queue), [])
            self.assertEqual([rid for rid, _ in stage.streamed], ["x"])

    def test_every_staging_count_change_syncs_the_held_flag(self):
        mgr = self.pp1.kv_mgr
        self._count_staging(mgr)
        self.pp1.store[41] = KVPoll.Transferring
        for release in (
            lambda: mgr._add_staging_outstanding(41, -1),
            lambda: mgr._pop_staging_outstanding(41),
        ):
            mgr._add_staging_outstanding(41, 1)
            self.assertEqual(self.pp1.store[_pp_held_key(41)], 1)
            release()
            self.assertEqual(self.pp1.store[_pp_held_key(41)], 0)
        # A guarded decrement of a room that is no longer counted leaves it
        # uncounted, instead of recording -1.
        mgr._pop_staging_outstanding(41)
        self.assertEqual(mgr._add_staging_outstanding(41, -1, if_counted=True), 0)
        self.assertNotIn(41, mgr._staging_outstanding)


class _LocalSender:
    def __init__(self, poll, abort=False):
        self._poll = poll
        self._abort = abort

    def poll(self):
        return self._poll

    def failed_by_requested_abort(self):
        return self._abort


class TestTransferReleaseClassification(CustomTestCase):
    def test_requested_aborts_without_pp(self):
        senders = [
            _LocalSender(KVPoll.Success),
            _LocalSender(KVPoll.Transferring),
            _LocalSender(KVPoll.Failed, abort=True),
            _LocalSender(KVPoll.Failed, abort=False),
        ]
        with patch.object(utils, "_all_reduce_polls", lambda polls, group: polls):
            polls, requested_aborts = poll_and_all_reduce_transfer_release(
                senders, None, None
            )
        self.assertEqual(
            polls,
            [KVPoll.Success, KVPoll.Transferring, KVPoll.Failed, KVPoll.Failed],
        )
        self.assertEqual(requested_aborts, {2})

    def test_tp_peer_error_outranks_local_abort(self):
        """A TP peer's transfer error must win over this rank's own abort."""
        with patch.object(utils, "_all_reduce_polls", lambda f, group: [0] * len(f)):
            _, requested_aborts = poll_and_all_reduce_transfer_release(
                [_LocalSender(KVPoll.Failed, abort=True)], None, None
            )
        self.assertEqual(requested_aborts, frozenset())

    def test_no_failure_reduces_only_the_polls(self):
        """A step without a failed transfer must cost exactly main's two poll
        reductions; the abort reduction only runs once a failure is agreed."""
        reduce = Mock(side_effect=lambda polls, group: polls)
        with patch.object(utils, "_all_reduce_polls", reduce):
            _, requested_aborts = poll_and_all_reduce_transfer_release(
                [_LocalSender(KVPoll.Success), _LocalSender(KVPoll.Transferring)],
                None,
                None,
            )
        self.assertEqual(requested_aborts, frozenset())
        self.assertEqual(reduce.call_count, 2)


if __name__ == "__main__":
    unittest.main()
