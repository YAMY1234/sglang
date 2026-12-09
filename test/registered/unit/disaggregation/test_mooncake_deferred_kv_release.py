"""Deferred decode-side KV release on the Mooncake backend.

The bootstrap thread records the ACK target while a transfer is outstanding.
Only the transfer worker can send that ACK after its write has drained.
"""

import concurrent.futures
import logging
import os
import tempfile
import threading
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
from sglang.srt.disaggregation.mooncake import conn as mooncake_conn
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, TransferInfo
from sglang.srt.environ import envs
from sglang.srt.platforms import current_platform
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
_LOG_TAGS = {
    "LATE_WRITE armed": "armed",
    "LATE_WRITE done": "done",
    "LATE_WRITE skipped": "skipped",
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
    manager._late_write_pending = set()
    manager._late_write_held = {}
    manager._late_write_lock = threading.Lock()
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


def _late_write_line(events: list, tag: str) -> str:
    """The one late-write log line with this tag."""
    [line] = [e[1] for e in events if e[0] == "log" and f"LATE_WRITE {tag} " in e[1]]
    return line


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
        manager._late_write_lock = MagicMock()

        with patch.object(threading, "Thread") as thread:
            self._dispatch_abort(manager)

        thread.assert_not_called()
        manager._late_write_lock.__enter__.assert_not_called()
        self.assertEqual(_trace(manager.events), ["ack"])
        self.assertEqual(manager._late_write_pending, set())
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
        self.assertIn(ROOM, manager._late_write_pending)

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
        self.assertEqual(manager._late_write_pending, set())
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
            list(manager._late_write_held[ROOM]), [(DECODE_IP, DECODE_PORT + 1)]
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

    def test_late_write_acks_an_abort_racing_its_release(self):
        """Another decode rank's ABORT that runs after the late-write thread popped
        the held targets but before it discarded pending must not be held where
        nothing moves it again: the lock makes it wait, then register and ack."""
        self._late_write_env(delay=0.01)
        manager = self._late_write_manager()
        lock, stopped = manager._late_write_lock, threading.Event()
        second = AbortNotification(
            ROOM, DECODE_IP, DECODE_PORT + 1, ABORT_GENERATION
        ).to_zmq()

        def abort_second():
            try:
                manager._handle_abort_notification(second)
            finally:
                stopped.set()

        racer = threading.Thread(target=abort_second, daemon=True)

        class LockThatSeesTheRacerWait:
            def __enter__(self):
                if not lock.acquire(blocking=False):
                    if threading.current_thread() is racer:
                        stopped.set()
                    lock.acquire()

            def __exit__(self, *exc):
                lock.release()

        class AbortAfterPop(dict):
            def pop(self, room, default=None):
                targets = super().pop(room, default)
                # Run the second ABORT to its end, or until it waits for the lock.
                racer.start()
                stopped.wait(5)
                return targets

        manager._late_write_lock = LockThatSeesTheRacerWait()
        manager._late_write_held = AbortAfterPop()

        self._dispatch_abort(manager)
        self.assertTrue(manager.late_write_finished.wait(5))
        racer.join(5)
        self.assertFalse(racer.is_alive())

        self.assertEqual(
            sorted(event[1] for event in manager.events if event[0] == "ack"),
            [
                f"tcp://{DECODE_IP}:{DECODE_PORT}",
                f"tcp://{DECODE_IP}:{DECODE_PORT + 1}",
            ],
        )
        self.assertEqual(manager._late_write_held, {})
        self.assertEqual(manager._late_write_pending, set())
        self.assertNotIn(ROOM, manager._deferred_ack_targets)

    def test_failed_late_write_poisons_the_room_and_never_acks(self):
        """A late write that returns non-zero may still be writing, so like a failed
        production send it poisons the room instead of acking."""
        self._late_write_env(delay=0.01)
        manager = self._late_write_manager()
        manager.write_rc = -1

        self._dispatch_abort(manager)
        self.assertTrue(manager.late_write_finished.wait(5))

        self.assertEqual(_trace(manager.events), ["armed", "write", "done"])
        self.assertIn(
            f"SGLANG_TEST_DISAGG_LATE_WRITE done room={ROOM} pid={os.getpid()} rc=-1 ",
            _late_write_line(manager.events, "done"),
        )
        self.assertIn(" targets=0 ", _late_write_line(manager.events, "acked"))
        self.assertIn(ROOM, manager._deferred_ack_poisoned_rooms)
        self.assertNotIn(ROOM, manager._deferred_ack_targets)
        self.assertEqual(manager._late_write_pending, set())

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
                self.assertEqual(manager._late_write_pending, set())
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
        self.assertEqual(manager._late_write_pending, set())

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
        self.assertEqual(manager._late_write_pending, set())
        self.assertEqual(manager._late_write_held, {})

    def test_late_write_thread_start_error_is_skipped_and_acks_as_usual(self):
        """An arming error after the room was marked pending (the thread cannot
        start) must take it out of pending again, so its ack follows the drain."""
        injector = self._late_write_env(delay=0.01)
        manager = self._late_write_manager()
        error = RuntimeError("can't start new thread")

        with patch.object(threading, "Thread") as thread:
            thread.return_value.start.side_effect = error
            self._dispatch_abort(manager)

        thread.return_value.start.assert_called_once()
        self.assertEqual(_trace(manager.events), ["skipped", "ack"])
        self.assertEqual(
            _late_write_line(manager.events, "skipped"),
            f"SGLANG_TEST_DISAGG_LATE_WRITE skipped room={ROOM} pid={os.getpid()} "
            f"reason=error error={error!r}",
        )
        self.assertEqual(injector.armed, 0)
        self.assertEqual(manager._late_write_pending, set())
        self.assertEqual(manager._late_write_held, {})
        self.assertNotIn(ROOM, manager._deferred_ack_targets)

    def test_late_write_device_binding_error_is_skipped_and_acks(self):
        """A device-binding error in the late-write thread submits nothing: the
        room leaves pending and its held target is acked as usual."""
        injector = self._late_write_env(delay=0.01)
        manager = self._late_write_manager()
        self.enterContext(
            patch.object(current_platform, "get_device", return_value="cuda:0")
        )
        self.enterContext(
            patch.object(
                current_platform,
                "set_device",
                side_effect=RuntimeError("CUDA error: invalid device ordinal"),
            )
        )

        self._dispatch_abort(manager)
        self.assertTrue(manager.acked.acquire(timeout=5))
        self.assertTrue(manager.late_write_finished.wait(5))

        # The thread may log its skip before the handler logs the arm.
        self.assertIn(
            _trace(manager.events),
            (["armed", "skipped", "ack"], ["skipped", "armed", "ack"]),
        )
        self.assertEqual(
            _late_write_line(manager.events, "skipped"),
            f"SGLANG_TEST_DISAGG_LATE_WRITE skipped room={ROOM} pid={os.getpid()} "
            "reason=error error=RuntimeError('CUDA error: invalid device ordinal')",
        )
        self.assertIn(" targets=1 ", _late_write_line(manager.events, "acked"))
        self.assertEqual(injector.armed, 1)
        self.assertEqual(manager._late_write_pending, set())
        self.assertEqual(manager._late_write_held, {})
        self.assertNotIn(ROOM, manager._deferred_ack_poisoned_rooms)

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


if __name__ == "__main__":
    unittest.main()
