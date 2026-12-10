"""Deferred decode-side KV release on the Mooncake backend.

The bootstrap thread records the ACK target while a transfer is outstanding.
Only the transfer worker can send that ACK after its write has drained.
"""

import concurrent.futures
import dataclasses
import itertools
import logging
import os
import sys
import tempfile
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

from sglang.srt.disaggregation import utils as disagg_utils
from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import (
    AbortAck,
    AbortNotification,
    AckTarget,
    CommonKVManager,
)
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake import conn as mooncake_conn
from sglang.srt.disaggregation.mooncake import utils as mooncake_utils
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, TransferInfo
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    MooncakeTransferEngine,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

ROOM = 106
DECODE_IP = "10.0.0.2"
DECODE_PORT = 6000
SESSION = f"{DECODE_IP}:{DECODE_PORT}"
PAGE_BYTES = 64
SRC_BASE, DST_BASE = 0x100000, 0x900000
# The room's own prefill pages and its decode pages.
ROOM_PAGES = np.array([40, 41, 42], dtype=np.int32)
DST_PAGES = np.array([7, 8, 9], dtype=np.int32)
# Wall-clock budget of a sync batch write in the watched-batch tests.
BUDGET_S = 0.05
_LOG_TAGS = {
    "LATE_WRITE armed": "armed",
    "LATE_WRITE done": "done",
    "LATE_WRITE skipped": "skipped",
    "LATE_WRITE off": "off",
    "transfer_unresolved=": "unresolved",
    "transfer_held=": "held",
}


def _manager(
    *, enabled: bool = True, status: KVPoll | None = KVPoll.WaitingForInput
) -> MooncakeKVManager:
    manager = MooncakeKVManager.__new__(MooncakeKVManager)
    manager.customized_info_enabled = False
    manager.enable_deferred_decode_kv_release = enabled
    manager.request_status = {} if status is None else {ROOM: status}
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._ack_held_rooms = set()
    manager._ack_held_targets = {}
    manager._ack_hold_lock = threading.Lock()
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


class _EventLog(logging.Handler):
    def __init__(self, events: list):
        super().__init__(logging.WARNING)
        self.events = events

    def emit(self, record: logging.LogRecord) -> None:
        self.events.append(("log", record.getMessage()))


def _trace(events: list) -> list:
    """Event kinds in order, late-write log lines by tag, other log lines dropped."""
    trace = []
    for kind, *rest in events:
        if kind == "log":
            kind = next((tag for key, tag in _LOG_TAGS.items() if key in rest[0]), None)
        if kind is not None:
            trace.append(kind)
    return trace


def _wait_until(condition, timeout: float = 5) -> bool:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


def _late_write_line(events: list, tag: str) -> str:
    """The one late-write log line with this tag."""
    [line] = [e[1] for e in events if e[0] == "log" and f"LATE_WRITE {tag} " in e[1]]
    return line


def _room_chunk(room: int = ROOM) -> TransferKVChunk:
    """A chunk of the room's own pages (ROOM_PAGES)."""
    return TransferKVChunk(
        room=room,
        prefill_kv_indices=ROOM_PAGES,
        index_slice=slice(0, len(ROOM_PAGES)),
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


class _Mooncake0313:
    """Fake Mooncake engine of the current image (0.3.13.post1): sync and async batch
    writes, no batch_transfer_check_status. Every batch is in state `status`, in the
    codes of master's batch_transfer_check_status: 1 completed, 0 pending, -1 failed
    and drained, -2 failed and not drained. The sync write returns 0 once completed,
    -1 once failed or, with the batch still running, at BUDGET_S."""

    def __init__(self, events: list):
        self.events = events
        self.status = 1
        self.batch_ids = itertools.count(1)

    def batch_transfer_sync_write(self, session, buffers, peers, lengths):
        self.events.append(("write", "sync", session, buffers, peers, lengths))
        deadline = time.monotonic() + BUDGET_S
        while self.status == 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        return 0 if self.status == 1 else -1

    def batch_transfer_async_write(self, session, buffers, peers, lengths):
        self.events.append(("write", "async", session, buffers, peers, lengths))
        return next(self.batch_ids)


class _MooncakeMaster(_Mooncake0313):
    """Mooncake master (a2d8a51): adds batch_transfer_check_status, which frees a
    batch, invalidating its id, once it reports anything but 0 (pending)."""

    def __init__(self, events: list):
        super().__init__(events)
        self.freed = set()
        # Raised by the next status check when set.
        self.check_error = None

    def batch_transfer_check_status(self, batch_ids):
        if self.check_error is not None:
            raise self.check_error
        for batch_id in batch_ids:
            if batch_id in self.freed:
                self.events.append(("freed batch polled", batch_id))
            elif self.status != 0:
                self.freed.add(batch_id)
                self.events.append(("reported", batch_id, self.status))
        return [self.status] * len(batch_ids)


class _BlockingSubmitMaster(_MooncakeMaster):
    """_MooncakeMaster whose submit waits for `go`, so a test can place an ABORT and
    a drain while the send is in flight."""

    def __init__(self, events: list):
        super().__init__(events)
        self.entered = threading.Event()
        self.go = threading.Event()

    def batch_transfer_async_write(self, *args):
        batch_id = super().batch_transfer_async_write(*args)
        self.entered.set()
        assert self.go.wait(10)
        return batch_id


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
        self.enterContext(
            get_context().override_server_args(enable_unified_memory=False)
        )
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
        manager._dsa_p_records = manager._dsa_d576_psend = False
        manager._nvfp4_wire = None
        manager.kv_args = MagicMock(
            kv_data_ptrs=[0x1000],
            aux_data_ptrs=[0] * 8,
            aux_item_lens=[64] * 8,
            nvfp4_pd_sources=None,
        )
        manager._get_dsa_cache_transfer_skip_flags = lambda info: (False, False)
        manager.decode_kv_args_table = {}
        manager.transfer_infos = {ROOM: {}}
        for i in range(num_dsts):
            session = f"decode-session-{i}"
            manager.decode_kv_args_table[session] = MagicMock(
                requires_dcp_relayout=False,
                dst_aux_ptrs=[0] * 8,
                dst_aux_item_lens=None,
                nvfp4_pd=None,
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

    def _late_write_env(self, delay: float, limit: int = 1, gate: str = ""):
        """Turn the test-only late write on, with a fresh per-process count."""
        self.enterContext(envs.SGLANG_TEST_DISAGG_LATE_WRITE_DELAY_S.override(delay))
        self.enterContext(envs.SGLANG_TEST_DISAGG_LATE_WRITE_MAX.override(limit))
        self.enterContext(envs.SGLANG_TEST_DISAGG_FAILURE_GATE_FILE.override(gate))
        injector = disagg_utils._LateWriteInjector()
        self.enterContext(patch.object(mooncake_conn, "late_write_injector", injector))
        return injector

    def _late_write_manager(self):
        """ROOM sent to one decode rank through the real send_kvcache and acked through
        the real _send_abort_ack; only the engine and the ack socket are fake. Engine
        writes, acks and this module's warnings land in manager.events in order."""
        manager = _manager()
        self._prepare_worker(manager)
        del manager.send_kvcache, manager._send_abort_ack
        manager.enable_custom_mem_pool = False
        manager.max_transfer_batch_indices = 0
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[SRC_BASE],
            kv_data_lens=[64 * PAGE_BYTES],
            kv_item_lens=[PAGE_BYTES],
            kv_layer_ids=[0],
            aux_data_ptrs=[0] * 8,
            aux_item_lens=[64] * 8,
            gpu_id=0,
        )
        manager.decode_kv_args_table = {
            SESSION: SimpleNamespace(
                requires_dcp_relayout=False,
                dst_aux_ptrs=[0] * 8,
                dst_aux_item_lens=None,
                dst_kv_ptrs=[DST_BASE],
                dst_kv_layer_ids=[0],
                dst_kv_item_len=PAGE_BYTES,
                dst_attn_tp_size=1,
            )
        }
        manager.transfer_infos = {
            ROOM: {
                SESSION: TransferInfo(
                    room=ROOM,
                    endpoint=DECODE_IP,
                    dst_port=DECODE_PORT,
                    mooncake_session_id=SESSION,
                    dst_kv_indices=DST_PAGES,
                    dst_aux_index=0,
                    dst_state_indices=[[1]],
                    required_dst_info_num=1,
                    is_dummy=False,
                )
            }
        }
        executor = concurrent.futures.ThreadPoolExecutor(1)
        self.addCleanup(executor.shutdown)
        manager.transfer_queues = [MagicMock()]
        manager.executors = [executor]

        manager.events = events = []
        manager.write_entered = threading.Event()
        # Cleared by a test to hold the engine inside a write.
        manager.write_release = threading.Event()
        manager.write_release.set()
        manager.write_rc = 0
        manager.acked = threading.Semaphore(0)
        manager.late_write_finished = threading.Event()
        late_write = manager._late_write

        def batch_transfer_sync(session, src, dst, lengths):
            manager.write_entered.set()
            manager.write_release.wait(10)
            events.append(("write", session, src, dst, lengths))
            return manager.write_rc

        def send_multipart(endpoint, frames, is_ipv6=False):
            events.append(("ack", endpoint, AbortAck.from_zmq(frames)))
            manager.acked.release()

        def run_late_write(*args):
            try:
                late_write(*args)
            finally:
                manager.late_write_finished.set()

        manager.engine = SimpleNamespace(batch_transfer_sync=batch_transfer_sync)
        manager._send_multipart_locked = send_multipart
        manager._late_write = run_late_write
        handler = _EventLog(events)
        mooncake_logger = logging.getLogger(mooncake_conn.__name__)
        mooncake_logger.addHandler(handler)
        self.addCleanup(mooncake_logger.removeHandler, handler)
        return manager

    def test_late_write_off_by_default_acks_as_before(self):
        self.enterContext(patch.dict(os.environ))
        envs.SGLANG_TEST_DISAGG_LATE_WRITE_DELAY_S.clear()
        envs.SGLANG_TEST_DISAGG_LATE_WRITE_MAX.clear()
        manager = self._late_write_manager()
        manager._ack_hold_lock = MagicMock()

        with patch.object(threading, "Thread") as thread:
            self._dispatch_abort(manager)

        thread.assert_not_called()
        manager._ack_hold_lock.__enter__.assert_not_called()
        self.assertEqual(_trace(manager.events), ["ack"])
        self.assertEqual(manager._ack_held_rooms, set())
        self.assertNotIn(ROOM, manager._deferred_ack_targets)

    def test_late_write_holds_the_drain_ack_until_it_returns(self):
        injector = self._late_write_env(delay=0.2)
        manager = self._late_write_manager()
        chunk = TransferKVChunk(
            room=ROOM,
            prefill_kv_indices=ROOM_PAGES,
            index_slice=slice(0, len(ROOM_PAGES)),
            is_last_chunk=False,
            prefill_aux_index=None,
            state_indices=None,
        )
        queue = MagicMock()
        queue.get.side_effect = [chunk, None]
        manager.transfer_worker(queue, MagicMock())
        manager.write_entered.clear()
        manager.write_release.clear()

        self._dispatch_abort(manager)
        # Room teardown (worker cleanup, sender clear) during the delay: the write
        # uses what was captured when it was armed.
        manager.transfer_infos.pop(ROOM)
        manager.decode_kv_args_table.clear()
        self.assertTrue(manager.write_entered.wait(5))
        self.assertEqual(_trace(manager.events), ["write", "armed"])
        self.assertIn(ROOM, manager._ack_held_rooms)

        manager.write_release.set()
        self.assertTrue(manager.acked.acquire(timeout=5))
        self.assertEqual(
            _trace(manager.events), ["write", "armed", "write", "done", "ack"]
        )
        (_, _, room_src, room_dst, room_len), (_, session, src, dst, length) = [
            event for event in manager.events if event[0] == "write"
        ]
        self.assertEqual(session, SESSION)
        self.assertEqual((dst, length), (room_dst, room_len))
        self.assertEqual(dst, [DST_BASE + int(DST_PAGES[0]) * PAGE_BYTES])
        self.assertNotEqual(src, room_src)
        [(_, endpoint, ack)] = [e for e in manager.events if e[0] == "ack"]
        self.assertEqual(endpoint, f"tcp://{SESSION}")
        self.assertEqual(
            (ack.room, ack.prefill_rank, ack.generation), (ROOM, 0, ABORT_GENERATION)
        )
        self.assertEqual(injector.armed, 1)
        self.assertTrue(manager.late_write_finished.wait(5))
        self.assertEqual(manager._ack_held_rooms, set())
        self.assertNotIn(ROOM, manager._deferred_ack_targets)
        self.assertRegex(
            manager.events[-1][1],
            rf"^SGLANG_TEST_DISAGG_LATE_WRITE acked room={ROOM} pid={os.getpid()} "
            r"targets=1 t=\d+\.\d{6}$",
        )

    def test_late_write_holds_the_ack_through_a_skipped_chunk(self):
        """transfer_worker's skip path pops the room's count and retries the ack;
        neither the target held for the write nor one registered before the room
        was armed may be acked before the write returns."""
        gate = os.path.join(self.enterContext(tempfile.TemporaryDirectory()), "gate")
        injector = self._late_write_env(delay=0.01, gate=gate)
        manager = self._late_write_manager()
        # A chunk already counted (re-enqueued after a staging defer) keeps the
        # ABORT handlers' own drain checks from acking.
        chunk = _chunk()
        chunk.staging_counted = True
        manager._staging_outstanding[ROOM] = 1
        manager.write_release.clear()

        # One decode rank aborts before the gate opens, another arms the room.
        self._dispatch_abort(manager)
        open(gate, "w").close()
        injector.next_gate_check = 0.0
        second = AbortNotification(
            ROOM, DECODE_IP, DECODE_PORT + 1, ABORT_GENERATION
        ).to_zmq()
        self.assertTrue(manager._handle_abort_notification(second))
        self.assertTrue(manager.write_entered.wait(5))
        self._run_worker(manager, chunk)
        self.assertEqual(_trace(manager.events), ["armed"])
        self.assertEqual(
            list(manager._deferred_ack_targets[ROOM]), [(DECODE_IP, DECODE_PORT)]
        )
        self.assertEqual(
            list(manager._ack_held_targets[ROOM]), [(DECODE_IP, DECODE_PORT + 1)]
        )

        manager.write_release.set()
        self.assertTrue(manager.acked.acquire(timeout=5))
        self.assertTrue(manager.acked.acquire(timeout=5))
        self.assertEqual(
            _trace(manager.events), ["armed", "write", "done", "ack", "ack"]
        )

    def test_late_write_holds_an_ack_a_drain_could_pop_mid_arm(self):
        """The worker's skip-path drain passes the pending check, then the bootstrap
        thread runs the whole ABORT handler before the drain pops the targets. The
        target must be out of the drain's reach, so the ack waits for the write."""
        self._late_write_env(delay=0.01)
        manager = self._late_write_manager()
        manager.write_release.clear()
        abort = self._dispatch_abort
        handled = []

        class AbortAfterPendingCheck(defaultdict):
            def get(self, room, default=None):
                # Read by the drain only once the room was found not pending.
                if room == ROOM and not handled:
                    handled.append(room)
                    abort(manager)
                return super().get(room, default)

        manager._staging_outstanding = AbortAfterPendingCheck(int)
        # The ABORT marks the room Failed first, which sends the worker's next
        # chunk down the skip path while the handler runs.
        manager.request_status[ROOM] = KVPoll.Failed
        self._run_worker(manager, _chunk())
        self.assertEqual(handled, [ROOM])
        self.assertEqual(_trace(manager.events), ["armed"])
        self.assertNotIn(ROOM, manager._deferred_ack_targets)

        manager.write_release.set()
        self.assertTrue(manager.late_write_finished.wait(5))
        self.assertEqual(_trace(manager.events), ["armed", "write", "done", "ack"])
        self.assertIn(" targets=1 ", _late_write_line(manager.events, "acked"))

    def test_failed_late_write_poisons_the_room_and_never_acks(self):
        """A late write that returns non-zero may still be writing, so like a failed
        production send it poisons the room instead of acking."""
        self._late_write_env(delay=0.01)
        manager = self._late_write_manager()
        manager.write_rc = -1

        self._dispatch_abort(manager)
        self.assertTrue(manager.late_write_finished.wait(5))

        self.assertEqual(
            _trace(manager.events), ["armed", "write", "unresolved", "done"]
        )
        self.assertIn(
            f"SGLANG_TEST_DISAGG_LATE_WRITE done room={ROOM} pid={os.getpid()} rc=-1 ",
            _late_write_line(manager.events, "done"),
        )
        self.assertIn(" targets=0 ", _late_write_line(manager.events, "acked"))
        self.assertIn(ROOM, manager._deferred_ack_poisoned_rooms)
        self.assertNotIn(ROOM, manager._deferred_ack_targets)
        self.assertEqual(manager._ack_held_rooms, set())

    def test_late_write_holds_a_second_decode_ranks_ack_too(self):
        """Another decode rank's ABORT for the pending room neither arms a second
        write nor gets its ack before the pending write returns."""
        injector = self._late_write_env(delay=0.01, limit=2)
        manager = self._late_write_manager()
        manager.write_release.clear()

        self._dispatch_abort(manager)
        self.assertTrue(manager.write_entered.wait(5))
        second = AbortNotification(
            ROOM, DECODE_IP, DECODE_PORT + 1, ABORT_GENERATION
        ).to_zmq()
        self.assertTrue(manager._handle_abort_notification(second))
        self.assertEqual(_trace(manager.events), ["armed"])

        manager.write_release.set()
        self.assertTrue(manager.acked.acquire(timeout=5))
        self.assertTrue(manager.acked.acquire(timeout=5))
        self.assertEqual(
            _trace(manager.events), ["armed", "write", "done", "ack", "ack"]
        )
        self.assertEqual(
            {event[1] for event in manager.events if event[0] == "ack"},
            {
                f"tcp://{DECODE_IP}:{DECODE_PORT}",
                f"tcp://{DECODE_IP}:{DECODE_PORT + 1}",
            },
        )
        self.assertEqual(injector.armed, 1)
        self.assertTrue(manager.late_write_finished.wait(5))
        self.assertIn(" targets=2 ", _late_write_line(manager.events, "acked"))

    def test_late_write_respects_gate_and_max(self):
        gate = os.path.join(self.enterContext(tempfile.TemporaryDirectory()), "gate")
        injector = self._late_write_env(delay=0.01, limit=1, gate=gate)
        for name, gate_exists, expected in (
            ("gate closed", False, ["ack"]),
            ("gate open", True, ["armed", "write", "done", "ack"]),
            ("past max", True, ["ack"]),
        ):
            with self.subTest(name=name):
                if gate_exists and not os.path.exists(gate):
                    open(gate, "w").close()
                    injector.next_gate_check = 0.0
                manager = self._late_write_manager()
                self._dispatch_abort(manager)
                if expected != ["ack"]:
                    self.assertTrue(manager.acked.acquire(timeout=5))
                self.assertEqual(_trace(manager.events), expected)
                self.assertEqual(manager._ack_held_rooms, set())
        self.assertEqual(injector.armed, 1)

    def test_late_write_without_destination_is_skipped(self):
        injector = self._late_write_env(delay=0.01)
        manager = self._late_write_manager()
        manager.transfer_infos.pop(ROOM)

        self._dispatch_abort(manager)

        self.assertEqual(_trace(manager.events), ["skipped", "ack"])
        self.assertEqual(
            manager.events[0][1],
            f"SGLANG_TEST_DISAGG_LATE_WRITE skipped room={ROOM} pid={os.getpid()} "
            "reason=no_destination",
        )
        self.assertEqual(injector.armed, 0)
        self.assertEqual(manager._ack_held_rooms, set())

    def test_late_write_arm_error_is_skipped_and_acks_as_usual(self):
        """An arming error must not leave the bootstrap thread's handler: the room
        is not left pending and its ack follows the drain as if never armed."""
        injector = self._late_write_env(delay=0.01)
        manager = self._late_write_manager()
        manager.transfer_queues = []  # as after teardown()

        self._dispatch_abort(manager)

        self.assertEqual(_trace(manager.events), ["skipped", "ack"])
        self.assertEqual(
            manager.events[0][1],
            f"SGLANG_TEST_DISAGG_LATE_WRITE skipped room={ROOM} pid={os.getpid()} "
            "reason=error error=ZeroDivisionError('integer modulo by zero')",
        )
        self.assertEqual(injector.armed, 0)
        self.assertEqual(manager._ack_held_rooms, set())
        self.assertEqual(manager._ack_held_targets, {})

    def test_late_write_skips_an_elided_kv_entry(self):
        """A 0-length (elided) KV entry has no pages to count, and moves nothing."""
        self._late_write_env(delay=0.01)
        manager = self._late_write_manager()
        kv_args = manager.kv_args
        kv_args.kv_data_ptrs = [SRC_BASE, 0]
        kv_args.kv_data_lens = [64 * PAGE_BYTES, 0]
        kv_args.kv_item_lens = [PAGE_BYTES, 0]
        kv_args.kv_layer_ids = [0, 1]
        reg = manager.decode_kv_args_table[SESSION]
        reg.dst_kv_ptrs = [DST_BASE, 0]
        reg.dst_kv_layer_ids = [0, 1]

        self._dispatch_abort(manager)
        self.assertTrue(manager.late_write_finished.wait(5))

        self.assertEqual(_trace(manager.events), ["armed", "write", "done", "ack"])
        self.assertIn(" rc=0 ", _late_write_line(manager.events, "done"))
        [(_, _, src, dst, _)] = [e for e in manager.events if e[0] == "write"]
        self.assertEqual(dst, [DST_BASE + int(DST_PAGES[0]) * PAGE_BYTES])
        self.assertEqual(src, [SRC_BASE + PAGE_BYTES])

    def _add_room(self, manager, room: int) -> None:
        """Another room, to another decode rank: a failed session skips its rooms."""
        session = f"{DECODE_IP}:{DECODE_PORT + 1}"
        manager.request_status[room] = KVPoll.WaitingForInput
        manager.decode_kv_args_table[session] = manager.decode_kv_args_table[SESSION]
        info = manager.transfer_infos[ROOM][SESSION]
        manager.transfer_infos[room] = {
            session: dataclasses.replace(
                info, room=room, dst_port=DECODE_PORT + 1, mooncake_session_id=session
            )
        }

    def _abort(self, manager, room: int) -> None:
        abort = AbortNotification(room, DECODE_IP, DECODE_PORT, ABORT_GENERATION)
        self.assertTrue(manager._handle_abort_notification(abort.to_zmq()))

    def test_failed_sends_count_unresolved_and_warn_once(self):
        """Two rooms whose engine write fails each add one to transfer_unresolved;
        only the first logs, the stats line shows the total, and neither is acked."""
        manager = self._late_write_manager()
        manager.write_rc = -1
        manager.transfer_stats = mooncake_utils.TransferWorkerStats(0)
        rooms = [ROOM, ROOM + 1]
        self._add_room(manager, ROOM + 1)
        queue = MagicMock()
        queue.get.side_effect = [_room_chunk(room) for room in rooms] + [None]

        with self.assertLogs(mooncake_utils.__name__, logging.INFO) as stats:
            manager.transfer_worker(queue, MagicMock())
        for room in rooms:
            self._abort(manager, room)

        self.assertEqual(manager.transfer_unresolved, 2)
        self.assertEqual(_trace(manager.events), ["write", "unresolved", "write"])
        (warning,) = [e[1] for e in manager.events if "transfer_unresolved=" in e[-1]]
        self.assertTrue(
            warning.startswith(
                f"Prefill send for room {ROOM} failed without proof that it "
                "stopped writing (transfer_unresolved=1)"
            )
        )
        self.assertEqual(
            [line.rsplit("; ", 1)[1] for line in stats.output],
            ["transfer_unresolved 1", "transfer_unresolved 2"],
        )
        self.assertEqual(manager._deferred_ack_poisoned_rooms, set(rooms))
        self.assertEqual(manager._deferred_ack_targets, {})

    def test_failed_send_without_deferred_release_logs_as_before(self):
        """Without deferred release nothing is held, counted or logged."""
        manager = self._late_write_manager()
        manager.enable_deferred_decode_kv_release = False
        manager.write_rc = -1
        queue = MagicMock()
        queue.get.side_effect = [_room_chunk(), None]

        manager.transfer_worker(queue, MagicMock())

        self.assertEqual(
            [event[0] if event[0] != "log" else event[1] for event in manager.events],
            ["write", f"Session {SESSION} failed."],
        )
        self.assertEqual(manager.transfer_unresolved, 0)
        self.assertEqual(manager._deferred_ack_poisoned_rooms, set())

    def _watched_manager(self, mooncake):
        """_late_write_manager on prefill with the production engine wrapper around a
        fake Mooncake engine (BUDGET_S budget), set up through init_engine."""
        manager = self._late_write_manager()
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        engine = MooncakeTransferEngine.__new__(MooncakeTransferEngine)
        engine.engine = mooncake(manager.events)
        engine.transfer_timeout_s = lambda lengths: BUDGET_S
        before = set(threading.enumerate())
        with patch.object(
            mooncake_conn, "get_mooncake_transfer_engine", lambda: engine
        ):
            manager.init_engine()
        watcher = vars(manager).get("_batch_watcher")
        if watcher is not None:
            # Joined, so its teardown logging stays within this test.
            [thread] = [
                t
                for t in threading.enumerate()
                if t not in before and t.name == "MooncakeBatchWatcher"
            ]
            self.addCleanup(thread.join, 5)
            self.addCleanup(watcher.handoffs.put, None)
        return manager

    def _send_room(self, manager, status: int) -> None:
        manager.engine.engine.status = status
        queue = MagicMock()
        queue.get.side_effect = [_room_chunk(), None]
        manager.transfer_worker(queue, MagicMock())
        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)

    def test_batch_past_the_budget_acks_once_after_the_engine_reports_its_end(self):
        """A batch still running at the sync budget fails the room but holds its drain
        ack until the engine reports the batch completed, then acks exactly once."""
        manager = self._watched_manager(_MooncakeMaster)
        self._send_room(manager, status=0)
        self._dispatch_abort(manager)
        self.assertFalse(manager.acked.acquire(timeout=0.2))

        manager.engine.engine.status = 1
        self.assertTrue(manager.acked.acquire(timeout=5))
        self.assertFalse(manager.acked.acquire(timeout=0.2))
        self.assertEqual(_trace(manager.events), ["write", "held", "reported", "ack"])
        self.assertEqual(
            (
                manager.transfer_held,
                manager.transfer_held_released,
                manager.transfer_unresolved,
            ),
            (1, 1, 0),
        )
        self.assertEqual(manager._ack_held_rooms, set())
        self.assertEqual(manager._deferred_ack_poisoned_rooms, set())

    def test_batch_that_stays_pending_keeps_the_ack_held(self):
        """A batch the engine never reports ended keeps its room's ack held:
        counted once, one warning, however many rounds the watcher polls it."""
        manager = self._watched_manager(_MooncakeMaster)
        self._send_room(manager, status=0)
        self._dispatch_abort(manager)

        self.assertFalse(manager.acked.acquire(timeout=0.3))
        self.assertEqual(_trace(manager.events), ["write", "held"])
        self.assertEqual(
            (
                manager.transfer_held,
                manager.transfer_held_released,
                manager.transfer_unresolved,
            ),
            (1, 0, 0),
        )
        self.assertEqual(manager._ack_held_rooms, {ROOM})
        self.assertEqual(manager._deferred_ack_poisoned_rooms, set())

    def test_batch_that_fails_never_acks(self):
        """-1 and -2 free the batch, and on Mooncake master -1 also comes from a
        failed status query with the batch maybe still writing, so neither proves a
        drain: the room is poisoned and counted once, within the budget or after it."""
        for name, first, end, expected in (
            ("-2 within the budget", -2, -2, ["write", "reported", "unresolved"]),
            ("-2 past the budget", 0, -2, ["write", "held", "reported", "unresolved"]),
            ("-1 within the budget", -1, -1, ["write", "reported", "unresolved"]),
            ("-1 past the budget", 0, -1, ["write", "held", "reported", "unresolved"]),
        ):
            with self.subTest(name=name):
                manager = self._watched_manager(_MooncakeMaster)
                self._send_room(manager, status=first)
                self._dispatch_abort(manager)
                manager.engine.engine.status = end

                self.assertFalse(manager.acked.acquire(timeout=0.3))
                self.assertEqual(_trace(manager.events), expected)
                self.assertEqual(manager.transfer_unresolved, 1)
                self.assertEqual(manager.transfer_held_released, 0)
                self.assertEqual(manager._deferred_ack_poisoned_rooms, {ROOM})
                self.assertEqual(manager._ack_held_rooms, set())

    def test_engine_without_check_status_sends_as_before(self):
        """On Mooncake 0.3.13.post1 no watcher thread starts and the batch goes
        through the sync write: a timeout poisons the room as before."""

        def watchers():
            return {
                t for t in threading.enumerate() if t.name == "MooncakeBatchWatcher"
            }

        before = watchers()
        manager = self._watched_manager(_Mooncake0313)
        self._send_room(manager, status=0)
        self._dispatch_abort(manager)
        manager.engine.engine.status = 1

        self.assertFalse(manager.acked.acquire(timeout=0.2))
        self.assertEqual(watchers() - before, set())
        self.assertIsNone(manager._batch_watcher)
        self.assertEqual(manager.events[0][:2], ("write", "sync"))
        self.assertEqual(_trace(manager.events), ["write", "unresolved"])
        self.assertEqual(manager._deferred_ack_poisoned_rooms, {ROOM})

    def _hold_room(self, manager) -> int:
        """The room's batch outlives its budget on this thread, as a send in flight."""
        manager._batch_watcher.local.room = ROOM
        return manager._batch_watcher.transfer(
            SESSION, [SRC_BASE], [DST_BASE], [PAGE_BYTES]
        )

    def test_batch_hold_moves_a_target_a_drain_could_pop(self):
        """The ABORT handler's drain passes the held check, then the room's batch
        outlives its budget before the drain pops the targets. The target must be
        out of the drain's reach, so the ack waits for the engine."""
        manager = self._watched_manager(_MooncakeMaster)
        manager.engine.engine.status = 0
        sent = []
        hold_room = self._hold_room

        class HoldAfterHeldCheck(defaultdict):
            def get(self, room, default=None):
                # Read by the drain only once the room was found not held.
                if room == ROOM and not sent:
                    sent.append(hold_room(manager))
                return super().get(room, default)

        manager._staging_outstanding = HoldAfterHeldCheck(int)
        self._dispatch_abort(manager)

        self.assertEqual(sent, [-1])
        self.assertFalse(manager.acked.acquire(timeout=0.2))
        self.assertNotIn(ROOM, manager._deferred_ack_targets)
        self.assertEqual(
            list(manager._ack_held_targets[ROOM]), [(DECODE_IP, DECODE_PORT)]
        )
        manager.engine.engine.status = 1
        self.assertTrue(manager.acked.acquire(timeout=5))
        self.assertEqual(_trace(manager.events), ["write", "held", "reported", "ack"])

    def test_batch_hold_waits_for_a_target_being_registered(self):
        """A batch hold that starts while the ABORT handler registers the target
        waits for it, then moves it: the target never sits where a drain can pop it
        while the room is held."""
        manager = self._watched_manager(_MooncakeMaster)
        manager.engine.engine.status = 0
        holders = []
        hold_room = self._hold_room

        class HoldDuringRegister(dict):
            def get(self, room, default=None):
                # Read by register_deferred_ack_target before it stores the target.
                if room == ROOM and not holders:
                    holders.append(threading.Thread(target=hold_room, args=(manager,)))
                    holders[0].start()
                    holders[0].join(timeout=0.5)
                return super().get(room, default)

        manager._deferred_ack_targets = HoldDuringRegister()
        # The room's chunk is in flight, so the handler's own drain check waits.
        manager._staging_outstanding = defaultdict(int, {ROOM: 1})
        self._dispatch_abort(manager)
        holders[0].join(timeout=5)
        manager._staging_outstanding[ROOM] = 0

        self.assertEqual(manager._ack_held_rooms, {ROOM})
        self.assertNotIn(ROOM, manager._deferred_ack_targets)
        self.assertEqual(
            list(manager._ack_held_targets[ROOM]), [(DECODE_IP, DECODE_PORT)]
        )
        self.assertFalse(manager.acked.acquire(timeout=0.2))
        manager.engine.engine.status = 1
        self.assertTrue(manager.acked.acquire(timeout=5))

    def test_handler_decides_held_under_the_lock_with_the_watcher(self):
        """The ABORT handler stops just before the lock (the room already Failed), a
        drain on a third thread passes the held check, then the room's batch outlives
        its budget and the worker concludes the chunk. The handler must find the room
        held under the lock, so the stopped drain finds no target to pop."""
        manager = self._watched_manager(_BlockingSubmitMaster)
        engine = manager.engine.engine
        engine.status = 0
        threads = {}
        handler_paused, handler_go = threading.Event(), threading.Event()
        drain_paused, drain_go = threading.Event(), threading.Event()
        lock = threading.Lock()

        class PauseHandlerAtLock:
            def __enter__(self):
                if (
                    threading.current_thread() is threads.get("handler")
                    and not handler_paused.is_set()
                ):
                    handler_paused.set()
                    assert handler_go.wait(10)
                return lock.__enter__()

            def __exit__(self, *exc):
                return lock.__exit__(*exc)

        class PauseDrainAfterHeldCheck(defaultdict):
            def get(self, room, default=None):
                # Read by the drain only once the room was found not held.
                if threading.current_thread() is threads.get("drain") and room == ROOM:
                    drain_paused.set()
                    assert drain_go.wait(10)
                return super().get(room, default)

        manager._ack_hold_lock = PauseHandlerAtLock()
        manager._staging_outstanding = PauseDrainAfterHeldCheck(int)
        queue = MagicMock()
        queue.get.side_effect = [_room_chunk(), None]
        worker = threading.Thread(
            target=manager.transfer_worker, args=(queue, MagicMock())
        )
        worker.start()
        self.assertTrue(engine.entered.wait(5))
        threads["handler"] = threading.Thread(
            target=self._dispatch_abort, args=(manager,)
        )
        threads["handler"].start()
        self.assertTrue(handler_paused.wait(5))
        threads["drain"] = threading.Thread(
            target=manager._maybe_ack_drained_abort, args=(ROOM,)
        )
        threads["drain"].start()
        self.assertTrue(drain_paused.wait(5))
        engine.go.set()
        worker.join(10)
        self.assertFalse(worker.is_alive())
        handler_go.set()
        threads["handler"].join(10)
        drain_go.set()
        threads["drain"].join(10)

        self.assertFalse(manager.acked.acquire(timeout=0.2))
        engine.status = 1
        self.assertTrue(manager.acked.acquire(timeout=5))
        self.assertFalse(manager.acked.acquire(timeout=0.2))

    def test_batch_release_waits_for_a_target_being_held(self):
        """The engine reports the batch ended while the ABORT handler, inside the
        lock, stores its target for the held room. The watcher's release must wait
        and then hand that target to the drain, or it is never acked."""
        manager = self._watched_manager(_MooncakeMaster)
        self._send_room(manager, status=0)
        self.assertEqual(manager._ack_held_rooms, {ROOM})
        handler = []
        paused, go = threading.Event(), threading.Event()

        class PauseHandlerStoringHeld(dict):
            def setdefault(self, room, default=None):
                if threading.current_thread() in handler and not paused.is_set():
                    paused.set()
                    assert go.wait(10)
                return super().setdefault(room, default)

        manager._ack_held_targets = PauseHandlerStoringHeld()
        handler.append(threading.Thread(target=self._dispatch_abort, args=(manager,)))
        handler[0].start()
        self.assertTrue(paused.wait(5))
        manager.engine.engine.status = 1
        self.assertFalse(manager.acked.acquire(timeout=0.3))
        go.set()
        handler[0].join(10)

        self.assertTrue(manager.acked.acquire(timeout=5))
        self.assertEqual(manager._ack_held_rooms, set())
        self.assertEqual(dict(manager._ack_held_targets), {})

    def test_batch_from_an_executor_task_is_watched(self):
        """Sends in executor tasks (custom memory pool, one task per layer batch)
        carry the worker's room: past the budget the room is held, then acked once
        after the engine reports the end."""
        manager = self._watched_manager(_MooncakeMaster)
        manager.enable_custom_mem_pool = True
        manager.custom_mem_pool_type = "NVLINK"
        manager.nvlink_layer_batches = 0
        executor = concurrent.futures.ThreadPoolExecutor(2)
        self.addCleanup(executor.shutdown)
        manager.engine.engine.status = 0
        queue = MagicMock()
        queue.get.side_effect = [_room_chunk(), None]

        manager.transfer_worker(queue, executor)
        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
        self.assertEqual(manager._ack_held_rooms, {ROOM})
        self._dispatch_abort(manager)
        self.assertFalse(manager.acked.acquire(timeout=0.2))
        manager.engine.engine.status = 1
        self.assertTrue(manager.acked.acquire(timeout=5))
        self.assertFalse(manager.acked.acquire(timeout=0.2))

    def test_concurrent_unresolved_counts_warn_once(self):
        """Two threads count at once, the first stopped inside its increment: both
        are counted and exactly one warns."""
        manager = self._late_write_manager()
        first_in, second_done = threading.Event(), threading.Event()

        class PauseFirstAdd(int):
            def __add__(self, other):
                if not first_in.is_set():
                    first_in.set()
                    second_done.wait(0.3)
                return int(self) + other

        def count_second():
            manager._count_unresolved(ROOM + 1)
            second_done.set()

        manager.transfer_unresolved = PauseFirstAdd(0)
        first = threading.Thread(target=manager._count_unresolved, args=(ROOM,))
        first.start()
        self.assertTrue(first_in.wait(5))
        second = threading.Thread(target=count_second)
        second.start()
        first.join(5)
        second.join(5)

        self.assertEqual(manager.transfer_unresolved, 2)
        self.assertEqual(_trace(manager.events), ["unresolved"])

    def test_batch_holds_count_apart_from_unresolved_sends(self):
        """A held batch adds to transfer_held, and to transfer_held_released once the
        engine reports it completed; transfer_unresolved counts only a hold still
        pending at teardown. The stats line shows the held counts."""
        manager = self._watched_manager(_MooncakeMaster)
        manager.transfer_stats = mooncake_utils.TransferWorkerStats(0)
        self._add_room(manager, ROOM + 1)
        engine = manager.engine.engine
        queue = MagicMock()
        queue.get.side_effect = [_room_chunk(ROOM + 1), None]

        with self.assertLogs(mooncake_utils.__name__, logging.INFO) as stats:
            self._send_room(manager, status=0)
            self._dispatch_abort(manager)
            engine.status = 1
            self.assertTrue(manager.acked.acquire(timeout=5))
            engine.status = 0
            manager.transfer_worker(queue, MagicMock())
        manager._batch_watcher.handoffs.put(None)

        self.assertTrue(_wait_until(lambda: manager.transfer_unresolved == 1))
        self.assertEqual(
            (manager.transfer_held, manager.transfer_held_released), (2, 1)
        )
        self.assertEqual(
            _trace(manager.events),
            ["write", "held", "reported", "ack", "write", "unresolved"],
        )
        self.assertEqual(
            [line.rsplit("; ", 1)[1] for line in stats.output],
            ["transfer_held 1 released 0", "transfer_held 2 released 1"],
        )
        self.assertEqual(manager._ack_held_rooms, {ROOM + 1})

    def test_transfer_budget_reads_mc_transfer_timeout_once_as_mooncake_does(self):
        """MC_TRANSFER_TIMEOUT is read when the engine is built, as Mooncake's
        TransferEnginePy reads it with atoi: leading digits, 0 if none, at least 5
        seconds; 30 when unset. Values int() rejects must not raise."""
        mooncake = SimpleNamespace(
            TransferEngine=lambda: SimpleNamespace(get_rpc_port=lambda: 17000)
        )
        self.enterContext(
            patch.dict(sys.modules, {"mooncake": mooncake, "mooncake.engine": mooncake})
        )
        self.enterContext(patch.object(MooncakeTransferEngine, "initialize"))
        self.enterContext(patch.dict(os.environ))
        for value, expected in (
            (None, 30),
            ("", 5),
            ("30s", 30),
            (" 12", 12),
            ("2", 5),
            ("x", 5),
        ):
            with self.subTest(value=value):
                os.environ.pop("MC_TRANSFER_TIMEOUT", None)
                if value is not None:
                    os.environ["MC_TRANSFER_TIMEOUT"] = value
                engine = MooncakeTransferEngine("127.0.0.1")
                os.environ["MC_TRANSFER_TIMEOUT"] = "x"  # read at init only
                self.assertEqual(engine.transfer_timeout_s([]), expected)

    def test_late_write_is_off_with_the_watcher_and_says_so_once(self):
        """With the late write switched on, a prefill whose engine starts the batch
        watcher arms no late write and logs that once per process; an engine
        without batch_transfer_check_status logs nothing."""
        injector = self._late_write_env(delay=0.01, limit=2)

        with self.assertLogs(mooncake_conn.__name__, logging.WARNING) as logs:
            self._watched_manager(_Mooncake0313)
            manager = self._watched_manager(_MooncakeMaster)
            self._watched_manager(_MooncakeMaster)
            self._dispatch_abort(manager)
            self.assertTrue(manager.acked.acquire(timeout=5))

        self.assertEqual(
            [record.getMessage() for record in logs.records],
            [
                f"SGLANG_TEST_DISAGG_LATE_WRITE off pid={os.getpid()} "
                "reason=batch_watcher: the engine has batch_transfer_check_status, "
                "and no late write is armed while the batch watcher shares the "
                "rooms' holds"
            ],
        )
        self.assertEqual(injector.armed, 0)

    def test_watcher_failure_poisons_held_rooms_and_logs_the_error(self):
        """A status check that raises makes the watcher log the error with its
        traceback and poison the held room rather than die with the hold; a later
        batch past its budget is poisoned too, and no room is acked."""
        manager = self._watched_manager(_MooncakeMaster)
        engine = manager.engine.engine
        self._add_room(manager, ROOM + 1)
        queue = MagicMock()
        queue.get.side_effect = [_room_chunk(ROOM + 1), None]
        self._send_room(manager, status=0)
        self._dispatch_abort(manager)

        with self.assertLogs(mooncake_conn.__name__, logging.ERROR) as errors:
            engine.check_error = RuntimeError("status check failed")
            self.assertTrue(
                _wait_until(lambda: ROOM in manager._deferred_ack_poisoned_rooms)
            )
        engine.check_error = None
        manager.transfer_worker(queue, MagicMock())
        self._abort(manager, ROOM + 1)
        self.assertTrue(_wait_until(lambda: not manager._ack_held_rooms))
        engine.status = 1

        self.assertFalse(manager.acked.acquire(timeout=0.3))
        (record,) = errors.records
        self.assertTrue(
            record.getMessage().startswith(
                "Mooncake batch watcher failed with 1 batches pending"
            )
        )
        self.assertIsInstance(record.exc_info[1], RuntimeError)
        self.assertEqual(str(record.exc_info[1]), "status check failed")
        self.assertEqual(manager._deferred_ack_poisoned_rooms, {ROOM, ROOM + 1})
        self.assertEqual(manager._ack_held_targets, {})
        self.assertEqual((manager.transfer_held, manager.transfer_unresolved), (2, 2))


if __name__ == "__main__":
    unittest.main()
