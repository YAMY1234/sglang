"""Deferred decode-side KV release on the Mooncake backend.

The bootstrap thread records the ACK target while a transfer is outstanding.
Only the transfer worker can send that ACK after its write has drained.
"""

import os
import threading
import time
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from test_deferred_decode_kv_release import (
    ABORT_GENERATION,
    DeferredAbortNotificationScenarios,
    TaggedAbortNotificationScenarios,
    WorkerFailureAbortScenarios,
)

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
from sglang.srt.disaggregation.common.messages import AckTarget
from sglang.srt.disaggregation.common.utils import TransferKVChunk, TransferScheduler
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.peer_info import TransferInfo
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.transport.base import Copy
from sglang.srt.disaggregation.utils import is_abort_failure_reason
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import (
    TicketEngine,
    attach_mooncake_transport,
    attach_ticket_sender,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ROOM = 106
DECODE_IP = "10.0.0.2"
DECODE_PORT = 6000


def _manager(
    *, enabled: bool = True, status: KVPoll | None = KVPoll.WaitingForInput
) -> MooncakeKVManager:
    manager = MooncakeKVManager.__new__(MooncakeKVManager)
    manager.customized_info_enabled = False
    manager.exchange_aux_item_lens = False
    manager.enable_deferred_decode_kv_release = enabled
    manager.request_status = {} if status is None else {ROOM: status}
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._staging_outstanding = {}
    manager.failure_records = {}
    manager.failure_lock = threading.Lock()
    manager.check_status = lambda room: manager.request_status[room]
    manager.update_status = lambda room, value: manager.request_status.__setitem__(
        room, value
    )
    manager._sent = []
    manager._send_abort_ack = lambda *args: manager._sent.append(args)
    manager._send_multipart_locked = MagicMock()
    return manager


def _chunk(room: int = ROOM) -> TransferKVChunk:
    return TransferKVChunk(
        room=room,
        prefill_kv_indices=np.array([1], dtype=np.int32),
        index_slice=slice(0, 1),
        is_last_chunk=False,
        prefill_aux_index=None,
        state_indices=None,
    )


def _send_with_tickets(manager, engine: TicketEngine) -> None:
    """send_kvcache writes one range to its decode session through `engine`'s
    scatter tickets, which a waiter per session drains."""
    attach_mooncake_transport(
        manager,
        engine,
        kv=[0x1000],
        peer_kv=[0x9000],
        sessions=tuple(manager.decode_kv_args_table),
    )
    attach_ticket_sender(manager)

    def send(session, *args, **kwargs):
        copy = Copy(
            src=manager._local_keys.kv[0],
            dst=manager._peers[session].keys.kv[0],
            ranges=np.array([[0, 0, 8]], dtype=np.uint64),
        )
        return manager._transfer_copies(session, [copy])

    manager.send_kvcache.side_effect = send


def _wait_until(condition) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "condition not met"
        time.sleep(0.01)


def _send_chunk_with_tickets(manager, chunk: TransferKVChunk) -> MagicMock:
    """Run one chunk through transfer_worker and wait for its conclusion."""
    queue = MagicMock()
    queue.get.side_effect = [chunk, None]
    manager.transfer_worker(queue, MagicMock())
    _wait_until(lambda: queue.done.called)
    return queue


def _last_chunk() -> TransferKVChunk:
    return TransferKVChunk(
        room=ROOM,
        prefill_kv_indices=np.array([1], dtype=np.int32),
        index_slice=slice(0, 1),
        is_last_chunk=True,
        prefill_aux_index=0,
        state_indices=[[1]],
    )


class TestMooncakeAbortNotification(
    DeferredAbortNotificationScenarios,
    TaggedAbortNotificationScenarios,
    WorkerFailureAbortScenarios,
    CustomTestCase,
):
    room = ROOM
    decode_ip = DECODE_IP
    decode_port = DECODE_PORT

    def _make_abort_manager(self, status: KVPoll | None):
        return _manager(status=status)

    def test_decode_abort_records_requested_abort_reason(self):
        """A decode-side abort must conclude on prefill as an abort, not a 500."""
        for enabled in (True, False):
            with self.subTest(deferred_release=enabled):
                manager = _manager(enabled=enabled, status=KVPoll.Transferring)

                self.assertTrue(
                    manager._handle_abort_notification(self._abort_message())
                )

                self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
                # Prefill must conclude the request as an abort, not a 500.
                self.assertTrue(is_abort_failure_reason(manager.failure_records[ROOM]))

    def test_decode_abort_keeps_an_earlier_transfer_error(self):
        """Decode also sends an ABORT in reaction to a failure it did not
        initiate; that must not hide the root cause prefill already recorded."""
        for enabled in (True, False):
            with self.subTest(deferred_release=enabled):
                manager = _manager(enabled=enabled, status=KVPoll.Transferring)
                manager.record_failure(ROOM, "Failed to send kv chunk")
                manager.update_status(ROOM, KVPoll.Failed)

                self.assertTrue(
                    manager._handle_abort_notification(self._abort_message())
                )

                self.assertEqual(
                    manager.failure_records[ROOM], "Failed to send kv chunk"
                )

    def _provoke_worker_failure(self, manager) -> None:
        manager.enable_trace = False
        manager.bootstrap_port = 8998
        manager._staging_outstanding = defaultdict(int)
        manager.check_status = MagicMock(side_effect=RuntimeError("worker error"))
        queue = MagicMock()
        queue.get.return_value = _chunk()

        with self.assertRaisesRegex(RuntimeError, "Transfer thread failed"):
            manager.transfer_worker(queue, MagicMock())
        # The failed worker marks its room failed, so no wait on it hangs.
        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
        self.assertIn("Transfer worker failed", manager.failure_records[ROOM])
        manager.check_status = lambda room: manager.request_status[room]

    def _prepare_worker(self, manager, num_dsts: int = 1) -> None:
        """Wire transfer_worker to num_dsts decode ranks that all need the room."""
        manager.enable_trace = False
        manager.enable_staging = False
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.bootstrap_port = 8998
        manager.attn_tp_rank = manager.pp_rank = manager.attn_cp_rank = 0
        manager.pp_size = manager.attn_cp_size = 1
        manager._staging_outstanding = defaultdict(int)
        manager.session_lock = threading.Lock()
        manager.session_failures = defaultdict(int)
        manager.failed_session_probes = {}
        manager.failed_sessions = set()
        manager.state_layout_rejections = {}
        manager.req_to_decode_prefix_len = {}
        manager.kv_args = MagicMock(
            kv_data_ptrs=[0x1000], aux_data_ptrs=[0] * 8, aux_item_lens=[64] * 8
        )
        manager._get_dsa_cache_transfer_skip_flags = lambda info: (False, False)
        manager.decode_kv_args_table = {}
        manager.transfer_infos = {ROOM: {}}
        for i in range(num_dsts):
            session = f"decode-session-{i}"
            manager.decode_kv_args_table[session] = MagicMock(
                requires_dcp_relayout=False,
                dst_tp_rank=0,
                dst_attn_tp_size=1,
                dst_aux_ptrs=[0] * 8,
                dst_aux_item_lens=None,
            )
            manager.transfer_infos[ROOM][(DECODE_IP, DECODE_PORT + i)] = TransferInfo(
                room=ROOM,
                endpoint=DECODE_IP,
                dst_port=DECODE_PORT + i,
                mooncake_session_id=session,
                dst_kv_indices=np.array([1], dtype=np.int32),
                dst_aux_index=0,
                dst_state_indices=[[1]],
                required_dst_info_num=num_dsts,
                is_dummy=False,
            )
        manager.send_kvcache = MagicMock(return_value=0)
        manager.maybe_send_extra = MagicMock(return_value=0)
        manager.send_aux = MagicMock(return_value=0)
        manager.conclude_failure = MagicMock(
            side_effect=lambda **kw: manager.update_status(
                kw["bootstrap_room"], KVPoll.Failed
            )
        )
        manager.conclude_transfer = MagicMock(
            side_effect=lambda **kw: manager.update_status(
                kw["bootstrap_room"], kw["status"]
            )
        )

    def _run_worker(self, manager, chunk: TransferKVChunk) -> None:
        queue = MagicMock()
        queue.get.side_effect = [chunk, None]
        manager.transfer_worker(queue, MagicMock())
        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
        self.assertEqual(manager._staging_outstanding.get(ROOM, 0), 0)

    def _abort_on_call(self, manager):
        """A failed send whose ABORT lands while its writes may be in flight."""

        def send(*args, **kwargs):
            self._dispatch_abort(manager)
            return -1

        return send

    def _run_worker_with_failed_send(self, manager) -> None:
        """Run one chunk through transfer_worker with send_kvcache returning -1."""
        self._prepare_worker(manager)
        manager.send_kvcache.return_value = -1
        self._run_worker(manager, _chunk())
        manager.send_kvcache.assert_called_once()
        manager.conclude_failure.assert_called_once()

    def test_failed_send_never_acks_drained(self):
        # batch_transfer_sync can return -1 with the batch still writing, so a
        # failed send must leave decode to its release timeout, whether the
        # ABORT arrived mid-send or only after the Failed status.
        target = AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION)
        for name, abort_before_send in (("mid-send", True), ("after", False)):
            with self.subTest(name=name):
                manager = _manager()
                if abort_before_send:
                    manager._deferred_ack_targets[ROOM] = {
                        (target.ip, target.port): target
                    }

                self._run_worker_with_failed_send(manager)
                self.assertEqual(manager._sent, [])
                self.assertNotIn(ROOM, manager._deferred_ack_targets)

                self._dispatch_abort(manager)
                self.assertEqual(manager._sent, [])
                self.assertNotIn(ROOM, manager._deferred_ack_targets)

                # A new lifecycle of the same bootstrap_room acks again.
                manager.request_status.pop(ROOM, None)
                CommonKVManager.update_status(manager, ROOM, KVPoll.Bootstrapping)
                self._dispatch_abort(manager)
                self.assertEqual(manager._sent, [(ROOM, target)])

    def test_failed_send_whose_ticket_drained_acks(self):
        """A send ticket that drained proves the failed send stopped writing
        decode's pages: the ACK fires, and a KV release does not wait."""
        manager = _manager()
        self._prepare_worker(manager)
        _send_with_tickets(manager, TicketEngine(lambda session: -1))

        _send_chunk_with_tickets(manager, _chunk())
        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
        self.assertIn("decode-session-0", manager.failed_sessions)
        self._dispatch_abort(manager)

        target = AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION)
        self.assertEqual(manager._sent, [(ROOM, target)])
        self.assertNotIn(ROOM, manager._deferred_ack_poisoned_rooms)
        with patch("time.sleep", side_effect=AssertionError("the release waited")):
            manager.wait_sends_settled(heartbeat=MagicMock())

    def test_abort_acks_once_the_parked_ticket_of_a_failed_room_drains(self):
        """A room fails at its first failed write while its write to another
        decode rank is still in flight: the ABORT's ACK waits for that ticket
        to drain, then fires once, without a timeout."""
        manager = _manager()
        self._prepare_worker(manager, num_dsts=2)
        engine = TicketEngine(
            lambda session: None if session == "decode-session-0" else -1
        )
        _send_with_tickets(manager, engine)

        _send_chunk_with_tickets(manager, _chunk())
        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
        self.assertEqual(manager._staging_outstanding[ROOM], 0)
        self.assertTrue(manager._ticket_sender.has_parked(ROOM))
        self._dispatch_abort(manager)
        self.assertEqual(manager._sent, [])

        engine.tickets("decode-session-0")[0].finish(0)
        target = AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION)
        _wait_until(lambda: manager._sent == [(ROOM, target)])
        self.assertFalse(manager._ticket_sender.has_parked(ROOM))
        self.assertNotIn("decode-session-0", manager.failed_sessions)

    def test_a_state_send_failing_before_its_write_acks_with_send_tickets(self):
        """With tickets a failed state send that submitted nothing leaves no
        write in flight: the room fails at its conclusion and its ACK fires."""
        manager = _manager()
        self._prepare_worker(manager)
        _send_with_tickets(manager, TicketEngine())
        manager.maybe_send_extra.return_value = -1

        _send_chunk_with_tickets(manager, _last_chunk())
        self._dispatch_abort(manager)

        self.assertIn(
            "Failed to send state components",
            manager.conclude_failure.call_args.kwargs["failure_reason"],
        )
        target = AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION)
        _wait_until(lambda: manager._sent == [(ROOM, target)])
        manager.send_aux.assert_not_called()
        manager.conclude_transfer.assert_not_called()

    def test_abort_during_failed_state_send_never_acks(self):
        """A state send that fails after an ABORT marked the room Failed must
        still withhold the drained ACK."""
        manager = _manager()
        self._prepare_worker(manager)
        manager.maybe_send_extra.side_effect = self._abort_on_call(manager)

        self._run_worker(manager, _last_chunk())

        self.assertEqual(manager._sent, [])
        self.assertIn(ROOM, manager._deferred_ack_poisoned_rooms)

    def test_failed_aux_to_one_decode_rank_never_acks(self):
        """An aux send that fails for the first decode rank must withhold the
        ACK even when the second rank stops the room before its own aux send."""
        for name, abort_during_aux in (("mid-send", True), ("dead-session", False)):
            with self.subTest(name=name):
                manager = _manager()
                self._prepare_worker(manager, num_dsts=2)
                if abort_during_aux:
                    manager.send_aux.side_effect = self._abort_on_call(manager)
                else:
                    manager.send_aux.return_value = -1
                    manager.failed_sessions.add("decode-session-1")

                self._run_worker(manager, _last_chunk())
                self._dispatch_abort(manager)

                manager.send_aux.assert_called_once()
                self.assertEqual(manager._sent, [])

    def test_abort_behind_a_chunk_in_flight_acks_once_after_it(self):
        """An ABORT for a room with one chunk in flight and the next one still
        queued acks once, after the write in flight returns; no other worker
        takes the queued chunk meanwhile, and it is then dropped."""
        manager = _manager()
        self._prepare_worker(manager)
        events, sending, release = [], threading.Event(), threading.Event()

        def send(*args, **kwargs):
            sending.set()
            self.assertTrue(release.wait(10))
            events.append("write returned")
            return 0

        manager.send_kvcache.side_effect = send
        manager._send_abort_ack = lambda *args: events.append("ack")
        queue = TransferScheduler(
            max_inflight_per_target=2, target_of=lambda chunk: None
        )
        workers = [
            threading.Thread(target=manager.transfer_worker, args=(queue, MagicMock()))
            for _ in range(2)
        ]
        for worker in workers:
            worker.start()
        queue.put(_chunk())
        queue.put(_chunk())
        try:
            self.assertTrue(sending.wait(10))
            self._dispatch_abort(manager)
            # Closed, get() returns at once: None means nothing is servable.
            queue.close()
            self.assertIsNone(queue.get())
        finally:
            release.set()
            for worker in workers:
                worker.join(10)

        self.assertEqual(events, ["write returned", "ack"])
        manager.send_kvcache.assert_called_once()

    def test_abort_of_a_room_queued_behind_another_acks_once_unsent(self):
        """An ABORT for a room whose chunks all wait behind another room of the
        same decode acks at once, as nothing of it is in flight; the room is
        then dropped unsent, without a second ACK."""
        other = ROOM + 1
        manager = _manager()
        self._prepare_worker(manager)
        manager.request_status[other] = KVPoll.WaitingForInput
        manager.transfer_infos[other] = dict(manager.transfer_infos[ROOM])
        sending, release = threading.Event(), threading.Event()

        def send(*args, **kwargs):
            sending.set()
            self.assertTrue(release.wait(10))
            return 0

        manager.send_kvcache.side_effect = send
        queue = TransferScheduler(
            max_inflight_per_target=1, target_of=lambda chunk: None
        )
        queue.put(_chunk(other))
        queue.put(_chunk())
        workers = [
            threading.Thread(target=manager.transfer_worker, args=(queue, MagicMock()))
            for _ in range(2)
        ]
        for worker in workers:
            worker.start()
        target = AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION)
        try:
            self.assertTrue(sending.wait(10))
            self._dispatch_abort(manager)
            self.assertEqual(manager._sent, [(ROOM, target)])
        finally:
            release.set()
            queue.close()
            for worker in workers:
                worker.join(10)

        self.assertEqual(manager._sent, [(ROOM, target)])
        manager.send_kvcache.assert_called_once()

    def test_abort_after_a_failed_send_never_acks_the_queued_chunk(self):
        """An ABORT that lands after a send failed, with the room's next chunk
        still queued, must not ack once that chunk is dropped: the failed send
        may still be writing decode's pages."""
        manager = _manager()
        self._prepare_worker(manager)
        manager.send_kvcache.return_value = -1

        def conclude_failure(**kwargs):
            manager.update_status(kwargs["bootstrap_room"], KVPoll.Failed)
            # Decode aborts the failed room while its next chunk is queued.
            self._dispatch_abort(manager)

        manager.conclude_failure.side_effect = conclude_failure
        queue = TransferScheduler(
            max_inflight_per_target=1, target_of=lambda chunk: None
        )
        queue.put(_chunk())
        queue.put(_chunk())
        queue.close()
        workers = [
            threading.Thread(target=manager.transfer_worker, args=(queue, MagicMock()))
            for _ in range(2)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(10)

        manager.conclude_failure.assert_called_once()
        manager.send_kvcache.assert_called_once()
        # The second chunk was taken and dropped unsent.
        self.assertIsNone(queue.get())
        self.assertEqual(manager._staging_outstanding.get(ROOM, 0), 0)
        self.assertEqual(manager._sent, [])
        self.assertIn(ROOM, manager._deferred_ack_poisoned_rooms)


class TestMooncakeLastChunkWithoutAux(CustomTestCase):
    """A PP prefill stage that sends its last chunk before its first token
    (SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND) leaves the aux write to the last stage."""

    def test_last_chunk_without_aux_sends_state_and_concludes(self):
        manager = _manager()
        TestMooncakeAbortNotification._prepare_worker(self, manager)
        manager.pp_size = 2
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager._transfer_scheduler = MagicMock()
        manager.send_record = MagicMock()
        manager.note_send_enqueued = MagicMock()
        (info,) = manager.transfer_infos[ROOM].values()
        manager.transfer_infos[ROOM] = {f"{DECODE_IP}:{DECODE_PORT}": info}
        manager.add_transfer_request(
            ROOM,
            np.array([1], dtype=np.int32),
            slice(0, 1),
            True,
            aux_index=None,
            state_indices=[[1]],
        )
        chunk = manager._transfer_scheduler.put.call_args.args[0]
        self.assertIsNone(chunk.prefill_aux_index)

        manager.transfer_infos[ROOM] = {(DECODE_IP, DECODE_PORT): info}
        queue = TransferScheduler(
            max_inflight_per_target=1, target_of=lambda chunk: None
        )
        queue.put(chunk)
        queue.close()
        manager.transfer_worker(queue, MagicMock())
        manager.maybe_send_extra.assert_called_once()
        manager.send_aux.assert_not_called()
        self.assertEqual(manager.request_status[ROOM], KVPoll.Success)

    def test_only_non_last_pp_stages_can_omit_last_chunk_aux(self):
        for flag in (False, True):
            for pp_size, pp_rank in ((1, 0), (2, 0), (2, 1), (4, 2), (4, 3)):
                for is_last_chunk, aux_index in (
                    (False, None),
                    (True, None),
                    (True, 0),
                ):
                    with (
                        self.subTest(
                            flag=flag,
                            pp_size=pp_size,
                            pp_rank=pp_rank,
                            is_last_chunk=is_last_chunk,
                            aux_index=aux_index,
                        ),
                        envs.SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND.override(flag),
                    ):
                        manager = _manager(status=KVPoll.Failed)
                        manager.disaggregation_mode = DisaggregationMode.PREFILL
                        manager.pp_size = pp_size
                        manager.pp_rank = pp_rank

                        def add_chunk():
                            manager.add_transfer_request(
                                ROOM,
                                np.array([1], dtype=np.int32),
                                slice(0, 1),
                                is_last_chunk,
                                aux_index=aux_index,
                            )

                        if (
                            is_last_chunk
                            and aux_index is None
                            and pp_rank == pp_size - 1
                        ):
                            with self.assertRaises(AssertionError):
                                add_chunk()
                        else:
                            add_chunk()

    def test_only_the_request_peer_writes_the_aux(self):
        # Under KV sharding a non-peer rank sends KV pages only, even when its last
        # chunk carries an aux index; the peer writes it.
        for is_peer in (True, False):
            with self.subTest(is_peer=is_peer):
                manager = _manager()
                TestMooncakeAbortNotification._prepare_worker(self, manager)
                manager.disaggregation_mode = DisaggregationMode.PREFILL
                manager._transfer_scheduler = MagicMock()
                manager.send_record = MagicMock()
                manager.note_send_enqueued = MagicMock()
                (info,) = manager.transfer_infos[ROOM].values()
                manager.transfer_infos[ROOM] = {f"{DECODE_IP}:{DECODE_PORT}": info}
                manager.add_transfer_request(
                    ROOM,
                    np.array([1], dtype=np.int32),
                    slice(0, 1),
                    True,
                    aux_index=3,
                    state_indices=[[1]],
                )
                chunk = manager._transfer_scheduler.put.call_args.args[0]
                self.assertEqual(chunk.prefill_aux_index, 3)

                manager.transfer_infos[ROOM] = {(DECODE_IP, DECODE_PORT): info}
                manager.kv_shard_state_peer_only = True
                manager._is_request_peer = MagicMock(return_value=is_peer)
                queue = MagicMock()
                queue.get.side_effect = [chunk, None]
                manager.transfer_worker(queue, MagicMock())
                self.assertEqual(manager.send_aux.called, is_peer)
                self.assertEqual(manager.request_status[ROOM], KVPoll.Success)


class TestPrefillReleaseBeforeDrain(CustomTestCase):
    """The prefill frees a failed or aborted request at once; the drain ACK that
    lets decode reuse its pages still waits for the chunk in flight."""

    room, decode_ip, decode_port = ROOM, DECODE_IP, DECODE_PORT

    def test_release_does_not_wait_and_the_ack_follows_the_chunk_in_flight(self):
        """Decode aborted the room while this rank's worker reads one chunk of it
        and has one more queued."""
        manager = _manager()
        TestMooncakeAbortNotification._prepare_worker(self, manager)
        # The manager's own status handling: a cleared room stays cleared.
        del manager.check_status, manager.update_status
        manager._status_lock = threading.RLock()
        manager.deferred_bootstrap = manager._staging_ctx = None
        manager._send_records = None
        reading, read_done = threading.Event(), threading.Event()
        # A failed assertion must not leave the worker blocked in the read.
        self.addCleanup(read_done.set)

        def send(*args, **kwargs):
            reading.set()
            read_done.wait()
            return 0

        manager.send_kvcache.side_effect = send
        queue = TransferScheduler(
            max_inflight_per_target=1, target_of=lambda chunk: None
        )
        for chunk in (_chunk(), _chunk()):
            queue.put(chunk)
        queue.close()
        worker = threading.Thread(
            target=manager.transfer_worker, args=(queue, MagicMock())
        )
        worker.start()
        self.assertTrue(reading.wait(timeout=10))
        self.assertTrue(
            manager._handle_abort_notification(
                TestMooncakeAbortNotification._abort_message(self)
            )
        )

        sender = CommonKVSender.__new__(CommonKVSender)
        sender.kv_mgr, sender.bootstrap_room = manager, ROOM
        sender.conclude_state, sender.trace_ctx = None, MagicMock()
        req = MagicMock(disagg_kv_sender=sender, finished_reason=FINISH_ABORT())
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
        scheduler.request_retirer = MagicMock()
        with patch(
            "sglang.srt.disaggregation.prefill.get_parallel",
            return_value=SimpleNamespace(tp_rank=0),
        ):
            scheduler.handle_inflight_transfer_failure(req, requested_abort=True)
            scheduler._release_failed_transfer_req(req)
        # Released while the worker still reads the chunk: decode is not acked yet.
        scheduler.request_retirer.release.assert_called_once_with(req, checkpoint=False)
        self.assertNotIn(ROOM, manager.request_status)
        self.assertEqual(manager._staging_outstanding[ROOM], 1)
        self.assertEqual(manager._sent, [])

        read_done.set()
        worker.join(timeout=10)
        self.assertFalse(worker.is_alive())
        # One ACK once the read ended; the chunk queued behind it was never read.
        target = AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION)
        self.assertEqual(manager._sent, [(ROOM, target)])
        manager.send_kvcache.assert_called_once()


class TestKVMemoryReleaseWaitsForSends(CustomTestCase):
    """Releasing the prefill's KV memory (release_memory_occupation) unmaps what
    this rank's transfer worker may still read: it waits for a chunk in flight,
    and for one more transfer timeout after a send that returned unsettled."""

    room, decode_ip, decode_port = ROOM, DECODE_IP, DECODE_PORT

    @staticmethod
    def _bootstrap_queue(manager, events):
        manager.deregister_buffer_to_engine = lambda: events.append("deregister")
        return SimpleNamespace(
            kv_manager=manager, scheduler=SimpleNamespace(feed_watchdog=MagicMock())
        )

    def test_waits_for_the_chunk_in_flight(self):
        manager = _manager()
        TestMooncakeAbortNotification._prepare_worker(self, manager)
        events, reading, read_done = [], threading.Event(), threading.Event()
        # A failed assertion must not leave the worker blocked in the read.
        self.addCleanup(read_done.set)

        def send(*args, **kwargs):
            reading.set()
            read_done.wait()
            events.append("read returned")
            return 0

        manager.send_kvcache.side_effect = send
        queue = TransferScheduler(
            max_inflight_per_target=1, target_of=lambda chunk: None
        )
        queue.put(_chunk())
        queue.close()
        worker = threading.Thread(
            target=manager.transfer_worker, args=(queue, MagicMock())
        )
        worker.start()
        self.assertTrue(reading.wait(timeout=10))
        sleep, sleeps = time.sleep, []

        # The read ends at the wait's second sleep: a release that waits for
        # anything shorter unmaps the memory under it.
        def read_ends(interval):
            sleeps.append(interval)
            self.assertLess(len(sleeps), 100000, "the count never fell")
            if len(sleeps) == 2:
                read_done.set()
            sleep(interval)

        with patch("time.sleep", side_effect=read_ends):
            PrefillBootstrapQueue.release_memory_occupation(
                self._bootstrap_queue(manager, events)
            )
        worker.join(timeout=10)
        self.assertFalse(worker.is_alive())
        self.assertEqual(events, ["read returned", "deregister"])

    def _wait_of_release(self, manager, run_worker, *, after_s):
        """Run the worker, then release ``after_s`` later, on a fake clock that each
        wait step advances by 1 s; return how long the release waited."""
        events, clock = [], [1000.0]
        queue = self._bootstrap_queue(manager, events)

        def tick(_interval):
            clock[0] += 1
            self.assertLess(clock[0], 1100, "the release never gave up")

        with (
            patch.dict(os.environ, {"MC_TRANSFER_TIMEOUT": "10"}),
            patch("time.monotonic", side_effect=lambda: clock[0]),
            patch("time.sleep", side_effect=tick),
        ):
            run_worker()
            clock[0] += after_s
            start = clock[0]
            PrefillBootstrapQueue.release_memory_occupation(queue)
        self.assertEqual(events, ["deregister"])
        queue.scheduler.feed_watchdog.assert_called()
        return clock[0] - start

    def test_waits_a_transfer_timeout_after_an_unsettled_send(self):
        """A send that timed out returns -1 while its batch may still read: the
        release waits until one transfer timeout has passed since it returned,
        also when decode does not wait for drain ACKs."""
        for enabled in (True, False):
            with self.subTest(deferred_release=enabled):
                manager = _manager(enabled=enabled)
                TestMooncakeAbortNotification._prepare_worker(self, manager)
                manager.send_kvcache.return_value = -1

                def run_worker():
                    TestMooncakeAbortNotification._run_worker(self, manager, _chunk())

                waited = self._wait_of_release(manager, run_worker, after_s=3)
                self.assertEqual(waited, 7)

    def test_waits_for_an_undrained_send_ticket_not_a_timeout(self):
        """A failed room whose ticket had not drained when its decode was found
        dead may still be written: the release waits until the ticket drains,
        not a transfer timeout, and the room acks then."""
        manager = _manager()
        TestMooncakeAbortNotification._prepare_worker(self, manager)
        engine = TicketEngine(lambda session: None)
        _send_with_tickets(manager, engine)
        queue = MagicMock()
        queue.get.side_effect = [_chunk(), None]
        manager.transfer_worker(queue, MagicMock())

        manager.failed_sessions.add("decode-session-0")
        _wait_until(lambda: queue.done.called)
        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
        self.assertTrue(
            manager._handle_abort_notification(
                TestMooncakeAbortNotification._abort_message(self)
            )
        )
        self.assertEqual(manager._sent, [])
        events = []
        threading.Timer(
            0.3, lambda: (events.append("drained"), engine.writes[0][1].finish(-1))
        ).start()
        start = time.monotonic()
        with patch.dict(os.environ, {"MC_TRANSFER_TIMEOUT": "10"}):
            PrefillBootstrapQueue.release_memory_occupation(
                self._bootstrap_queue(manager, events)
            )
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(events, ["drained", "deregister"])
        target = AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION)
        _wait_until(lambda: manager._sent == [(ROOM, target)])

    def test_gives_up_after_two_transfer_timeouts(self):
        """A worker that died with a chunk dequeued leaves it counted for good: the
        release waits two transfer timeouts, then warns and goes on."""
        manager = _manager()

        def run_worker():
            TestMooncakeAbortNotification._provoke_worker_failure(self, manager)

        with self.assertLogs("sglang.srt.disaggregation.common.conn", "WARNING"):
            waited = self._wait_of_release(manager, run_worker, after_s=0)
        self.assertEqual(waited, 20)
        self.assertEqual(manager._staging_outstanding[ROOM], 1)


if __name__ == "__main__":
    unittest.main()
