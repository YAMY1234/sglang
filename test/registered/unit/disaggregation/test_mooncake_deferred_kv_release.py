"""Deferred decode-side KV release on the Mooncake backend.

The bootstrap thread records the ACK target while a transfer is outstanding.
Only the transfer worker can send that ACK after its write has drained.
"""

import queue
import threading
import unittest
from collections import defaultdict
from unittest.mock import MagicMock

import numpy as np
from test_deferred_decode_kv_release import (
    ABORT_GENERATION,
    DeferredAbortNotificationScenarios,
    TaggedAbortNotificationScenarios,
    WorkerFailureAbortScenarios,
)

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import AckTarget, CommonKVManager, CommonKVSender
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, TransferInfo
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

ROOM = 106
DECODE_IP = "10.0.0.2"
DECODE_PORT = 6000


def _manager(
    *, enabled: bool = True, status: KVPoll | None = KVPoll.WaitingForInput
) -> MooncakeKVManager:
    manager = MooncakeKVManager.__new__(MooncakeKVManager)
    manager.enable_deferred_decode_kv_release = enabled
    manager.request_status = {} if status is None else {ROOM: status}
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._staging_outstanding = {}
    manager.check_status = lambda room: manager.request_status[room]
    manager.update_status = lambda room, value: manager.request_status.__setitem__(
        room, value
    )
    manager._sent = []
    manager._send_abort_ack = lambda *args: manager._sent.append(args)
    manager._send_multipart_locked = MagicMock()
    return manager


def _chunk() -> TransferKVChunk:
    return TransferKVChunk(
        room=ROOM,
        prefill_kv_indices=np.array([1], dtype=np.int32),
        index_slice=slice(0, 1),
        is_last_chunk=False,
        prefill_aux_index=None,
        state_indices=None,
    )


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

    def _provoke_worker_failure(self, manager) -> None:
        manager.enable_trace = False
        manager.bootstrap_port = 8998
        manager._staging_outstanding = defaultdict(int)
        manager.check_status = MagicMock(side_effect=RuntimeError("worker error"))
        queue = MagicMock()
        queue.get.return_value = _chunk()

        with self.assertRaisesRegex(RuntimeError, "Transfer thread failed"):
            manager.transfer_worker(queue, MagicMock())
        manager.check_status = lambda room: manager.request_status[room]

    def _prepare_worker(self, manager, num_dsts: int = 1) -> None:
        """Wire transfer_worker to num_dsts decode ranks that all need the room."""
        manager.enable_trace = False
        manager.enable_staging = False
        manager.settle_diag = None
        manager._xt_interval = 0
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
        manager.kv_args = MagicMock(kv_data_ptrs=[0x1000])
        manager._get_dsa_cache_transfer_skip_flags = lambda info: (False, False)
        manager.decode_kv_args_table = {}
        manager.transfer_infos = {ROOM: {}}
        for i in range(num_dsts):
            session = f"decode-session-{i}"
            manager.decode_kv_args_table[session] = MagicMock(
                requires_dcp_relayout=False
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


class TestMooncakeLastChunkWithoutAux(CustomTestCase):
    """A PP prefill stage that sends its last chunk before the first token reaches
    it (SGLANG_PP_PD_PREFILL_EARLY_SEND) leaves the aux write to the last stage."""

    def test_last_chunk_without_aux_sends_state_and_concludes(self):
        manager = _manager()
        TestMooncakeAbortNotification._prepare_worker(self, manager)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.transfer_queues = [MagicMock()]
        (info,) = manager.transfer_infos[ROOM].values()
        manager.transfer_infos[ROOM] = {f"{DECODE_IP}:{DECODE_PORT}": info}
        with self.assertRaises(AssertionError):
            manager.add_transfer_request(
                ROOM, np.array([1], dtype=np.int32), slice(0, 1), True
            )
        manager.add_transfer_request(
            ROOM,
            np.array([1], dtype=np.int32),
            slice(0, 1),
            True,
            aux_index=3,
            state_indices=[[1]],
            send_aux=False,
        )
        chunk = manager.transfer_queues[0].put.call_args.args[0]
        self.assertIsNone(chunk.prefill_aux_index)

        queue = MagicMock()
        queue.get.side_effect = [chunk, None]
        manager.transfer_worker(queue, MagicMock())
        manager.maybe_send_extra.assert_called_once()
        manager.send_aux.assert_not_called()
        self.assertEqual(manager.request_status[ROOM], KVPoll.Success)


class TestMooncakeSelectedReadRetry(CustomTestCase):
    def _retry_manager(self, queues=1):
        manager = _manager(status=KVPoll.Transferring)
        TestMooncakeAbortNotification._prepare_worker(self, manager)
        manager.local_ip, manager.rank_port = "10.0.0.1", 5000
        manager.settle_diag = None
        manager._xt_interval = 0
        manager.transfer_queues = [queue.Queue() for _ in range(queues)]
        return manager

    def _run_queued(self, manager, index=0):
        tasks = manager.transfer_queues[index]
        worker_queue = MagicMock()
        worker_queue.put.side_effect = tasks.put
        worker_queue.get.side_effect = lambda: (
            tasks.get_nowait() if not tasks.empty() else None
        )
        manager.transfer_worker(worker_queue, MagicMock())

    def _ack(self, manager, attempt=1):
        return manager.handle_atrium_retry_message([
            b"ATRIUM_RETRY_ACK", str(ROOM).encode(), str(attempt).encode(),
            DECODE_IP.encode(), str(DECODE_PORT).encode(),
        ])

    def test_queued_chunks_are_dropped_before_decode_reset(self):
        manager = self._retry_manager()
        manager.transfer_queues[0].put(_chunk())
        manager.begin_atrium_retry(ROOM, 1, "generation changed")
        self.assertFalse(manager.atrium_retry_ready(ROOM, 1))
        self._run_queued(manager)
        manager.send_kvcache.assert_not_called()
        self.assertEqual(manager._staging_outstanding.get(ROOM, 0), 0)
        self.assertEqual(manager._send_multipart_locked.call_count, 1)
        self.assertFalse(manager.atrium_retry_ready(ROOM, 1))
        self._ack(manager, attempt=0)
        self.assertFalse(manager.atrium_retry_ready(ROOM, 1))
        self._ack(manager)
        self.assertTrue(manager.atrium_retry_ready(ROOM, 1))

    def test_active_send_keeps_pages_owned_until_native_completion_and_ack(self):
        manager = self._retry_manager()
        entered, complete = threading.Event(), threading.Event()

        def transfer(*args, **kwargs):
            entered.set()
            if not complete.wait(5):
                raise RuntimeError("test did not complete native transfer")
            return 0

        manager.send_kvcache.side_effect = transfer
        tasks = manager.transfer_queues[0]
        tasks.put(_chunk())
        worker = threading.Thread(
            target=manager.transfer_worker, args=(tasks, MagicMock())
        )
        worker.start()
        try:
            self.assertTrue(entered.wait(5))
            manager.begin_atrium_retry(ROOM, 1, "consumer rejected")
            self.assertFalse(manager.atrium_retry_ready(ROOM, 1))
            manager._send_multipart_locked.assert_not_called()
            tasks.put(None)
        finally:
            complete.set()
            worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertFalse(manager.atrium_retry_ready(ROOM, 1))
        self._ack(manager)
        self.assertTrue(manager.atrium_retry_ready(ROOM, 1))

    def test_deferred_chunk_behind_fence_still_has_to_drain(self):
        manager = self._retry_manager()
        manager.begin_atrium_retry(ROOM, 1, "cancelled landing")
        # The worker's staging defer can put its already-counted chunk behind
        # the first fence. A second queue turn must drop that chunk first.
        chunk = _chunk()
        chunk.staging_counted = True
        manager._staging_outstanding[ROOM] = 1
        manager.transfer_queues[0].put(chunk)
        self._run_queued(manager)
        manager.send_kvcache.assert_not_called()
        self.assertEqual(manager._staging_outstanding.get(ROOM, 0), 0)
        self.assertEqual(manager._send_multipart_locked.call_count, 1)
        self._ack(manager)
        self.assertTrue(manager.atrium_retry_ready(ROOM, 1))

    def test_all_native_worker_queues_must_pass_the_fence(self):
        manager = self._retry_manager(queues=2)
        manager.begin_atrium_retry(ROOM, 1, "raw transport failed")
        self._run_queued(manager, 0)
        manager._send_multipart_locked.assert_not_called()
        self.assertFalse(manager.atrium_retry_ready(ROOM, 1))
        self._run_queued(manager, 1)
        self.assertEqual(manager._send_multipart_locked.call_count, 1)

    def test_absent_decode_allocation_waits_for_native_bootstrap(self):
        manager = self._retry_manager()
        infos = manager.transfer_infos.pop(ROOM)
        manager.begin_atrium_retry(ROOM, 1, "counter mismatch")
        self._run_queued(manager)
        self.assertFalse(manager.atrium_retry_ready(ROOM, 1))
        manager._send_multipart_locked.assert_not_called()
        manager.transfer_infos[ROOM] = infos
        self.assertFalse(manager.atrium_retry_ready(ROOM, 1))
        manager._send_multipart_locked.assert_not_called()
        manager._atrium_retry_metadata_arrived(ROOM)
        self.assertEqual(manager._send_multipart_locked.call_count, 1)
        self._ack(manager)
        self.assertTrue(manager.atrium_retry_ready(ROOM, 1))

    def test_partial_bootstrap_does_not_publish_or_finalize_a_retry(self):
        manager = self._retry_manager()
        TestMooncakeAbortNotification._prepare_worker(self, manager, num_dsts=2)
        key, info = manager.transfer_infos[ROOM].popitem()
        sender = CommonKVSender.__new__(CommonKVSender)
        sender.kv_mgr, sender.bootstrap_room = manager, ROOM
        manager.begin_atrium_retry(ROOM, 1, "read failed before allocation")
        self._run_queued(manager)
        self.assertFalse(sender.atrium_retry_bootstrapped(1))
        manager._send_multipart_locked.assert_not_called()
        manager.transfer_infos[ROOM][key] = info
        self.assertTrue(sender.atrium_retry_bootstrapped(1))
        manager._atrium_retry_metadata_arrived(ROOM)
        self.assertEqual(manager._send_multipart_locked.call_count, 2)

    def test_unsettled_native_dma_never_claims_a_drain(self):
        manager = self._retry_manager()
        manager.enable_deferred_decode_kv_release = False
        manager._poison_unsettled_send(ROOM)
        manager.begin_atrium_retry(ROOM, 1, "read failed")
        self._run_queued(manager)
        self.assertFalse(manager.atrium_retry_ready(ROOM, 1))
        manager._send_multipart_locked.assert_not_called()

    def test_scheduler_readiness_never_locks_or_sends(self):
        manager = self._retry_manager()
        manager.begin_atrium_retry(ROOM, 1, "read failed")
        state = manager._atrium_retries[ROOM]
        state.lock = MagicMock()
        state.lock.__enter__.side_effect = AssertionError("scheduler locked")
        self.assertFalse(manager.atrium_retry_ready(ROOM, 1))
        state.ready = True
        self.assertTrue(manager.atrium_retry_ready(ROOM, 1))
        state.lock.__enter__.assert_not_called()
        manager._send_multipart_locked.assert_not_called()

    def test_completed_peer_keeps_destinations_for_later_pp_retry(self):
        manager = self._retry_manager()
        manager.transfer_queues[0].put(_last_chunk())
        self._run_queued(manager)
        self.assertEqual(manager.request_status[ROOM], KVPoll.Success)
        self.assertIn(ROOM, manager.transfer_infos)
        manager.begin_atrium_retry(ROOM, 1, "peer stage read failed")
        self._run_queued(manager)
        self.assertEqual(manager._send_multipart_locked.call_count, 1)

    def test_sender_reopens_only_after_reset_ack(self):
        manager = self._retry_manager()
        sender = CommonKVSender.__new__(CommonKVSender)
        sender.kv_mgr, sender.bootstrap_room = manager, ROOM
        sender.curr_idx = 99
        sender.conclude_state = KVPoll.Success
        sender.begin_atrium_retry(1, "owner changed")
        self.assertIsNone(sender.conclude_state)
        sender.send(np.array([1], dtype=np.int32))
        self.assertEqual(sender.curr_idx, 99)
        with self.assertRaisesRegex(RuntimeError, "before decode reset"):
            sender.finish_atrium_retry(1)
        self._run_queued(manager)
        self._ack(manager)
        sender.mark_atrium_retry_ready(1)
        self.assertEqual(manager.request_status[ROOM], KVPoll.RetryReady)
        sender.finish_atrium_retry(1)
        self.assertEqual(sender.curr_idx, 0)
        self.assertEqual(manager._atrium_attempts[ROOM], 1)
        self.assertEqual(manager.request_status[ROOM], KVPoll.WaitingForInput)
        self.assertFalse(sender._atrium_retrying)


if __name__ == "__main__":
    unittest.main()
