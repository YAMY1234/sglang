"""Mooncake failed sessions: blacklisting a decode whose connection drops, and
the probe loop's backoff and idle pruning."""

import threading
import time
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import zmq

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import PeerDisconnectWatcher
from sglang.srt.disaggregation.common.utils import TransferKVChunk, TransferScheduler
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.peer_info import TransferInfo
from sglang.srt.utils.network import NetworkAddress
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CLOCK = "sglang.srt.disaggregation.mooncake.conn.time.monotonic"
SESSION = "10.0.0.2:15000"
ROOM = 7


def _manager(probe_rc: int = -1, idle_timeout: float = 600.0) -> MooncakeKVManager:
    manager = MooncakeKVManager.__new__(MooncakeKVManager)
    manager.session_lock = threading.Lock()
    manager.failed_sessions = {SESSION}
    manager.session_failures = defaultdict(int, {SESSION: 1})
    manager.failed_session_probes = {}
    manager.failed_session_probe_interval = 30.0
    manager.failed_session_probe_max_interval = 300.0
    manager.failed_session_idle_timeout = idle_timeout
    manager.transport = SimpleNamespace(send_probe=Mock(return_value=probe_rc))
    return manager


def _run_passes(manager, until: float, step: float = 30.0) -> list:
    """Run the probe loop every `step` seconds; return when probes were sent."""
    sent = []
    manager.transport.send_probe.side_effect = lambda session_id: (
        sent.append(now) or manager.transport.send_probe.return_value
    )
    now = 0.0
    while now <= until:
        with patch(CLOCK, return_value=now):
            manager._run_one_probe_pass()
        now += step
    return sent


def _request_blacklisted_session(manager, now: float) -> None:
    """Send one chunk for the blacklisted session through transfer_worker."""
    manager.kv_args = SimpleNamespace(kv_data_ptrs=[], state_types=[])
    manager.is_mla_backend = True
    manager.is_hybrid_mla_backend = False
    manager.attn_tp_size = manager.attn_cp_size = manager.pp_size = 1
    manager.attn_tp_rank = manager.attn_cp_rank = manager.pp_rank = 0
    manager.enable_custom_mem_pool = False
    manager.max_transfer_batch_indices = 0
    manager.enable_trace = manager.enable_staging = False
    manager.bootstrap_port = 1234
    manager.failure_lock = threading.Lock()
    manager.failure_records = {}
    manager._staging_outstanding = defaultdict(int)
    manager.state_layout_rejections = {}
    manager.state_strides_validated = set()
    manager.decode_kv_args_table = {}
    manager.req_to_decode_prefix_len = {ROOM: 0}
    manager.request_status = {ROOM: KVPoll.Transferring}
    manager.transfer_infos = {
        ROOM: {
            SESSION: TransferInfo(
                room=ROOM,
                endpoint="10.0.0.2",
                dst_port=1234,
                mooncake_session_id=SESSION,
                dst_kv_indices=np.array([], dtype=np.int32),
                dst_aux_index=0,
                dst_state_indices=None,
                required_dst_info_num=1,
                is_dummy=False,
            )
        }
    }
    manager._send_multipart_locked = Mock()
    manager._transfer_copies = Mock(return_value=0)
    _send_chunk(manager, now)
    assert manager.request_status[ROOM] == KVPoll.Failed
    manager._transfer_copies.assert_not_called()


def _send_chunk(manager, now: float) -> None:
    """Run one chunk of ROOM through transfer_worker."""
    queue = TransferScheduler(max_inflight_per_target=1, target_of=lambda chunk: None)
    queue.put(
        TransferKVChunk(
            room=ROOM,
            prefill_kv_indices=np.array([], dtype=np.int32),
            index_slice=slice(0, 0),
            is_last_chunk=False,
            prefill_aux_index=None,
            state_indices=None,
        )
    )
    queue.close()
    with patch(CLOCK, return_value=now):
        manager.transfer_worker(queue, executor=None)


class TestMooncakeFailedSessionProbe(CustomTestCase):
    def test_failing_probe_backs_off_to_the_cap(self):
        manager = _manager(idle_timeout=1e9)

        sent = _run_passes(manager, until=1200)

        self.assertEqual(sent, [0, 60, 180, 420, 720, 1020])
        self.assertIn(SESSION, manager.failed_sessions)

    def test_recovery_unblacklists_and_resets_the_schedule(self):
        manager = _manager()
        _run_passes(manager, until=60)
        self.assertEqual(manager.failed_session_probes[SESSION].interval, 120)

        manager.transport.send_probe.return_value = 0
        with patch(CLOCK, return_value=180):
            manager._run_one_probe_pass()
        self.assertFalse(manager.failed_sessions)
        self.assertFalse(manager.session_failures)
        self.assertFalse(manager.failed_session_probes)

        # Blacklisted again later: probed on the next pass, from the base interval.
        manager.failed_sessions.add(SESSION)
        manager.transport.send_probe.return_value = -1
        manager.transport.send_probe.reset_mock()
        with patch(CLOCK, return_value=500):
            manager._run_one_probe_pass()
        manager.transport.send_probe.assert_called_once_with(SESSION)
        self.assertEqual(manager.failed_session_probes[SESSION].interval, 60)

    def test_unrequested_session_is_dropped(self):
        # E.g. the old session id of a restarted decode.
        manager = _manager()

        sent = _run_passes(manager, until=1200)

        self.assertEqual(sent, [0, 60, 180, 420])
        self.assertFalse(manager.failed_sessions)
        self.assertFalse(manager.session_failures)
        self.assertFalse(manager.failed_session_probes)

    def test_requested_session_stays_blacklisted_and_probed(self):
        manager = _manager()
        with patch(CLOCK, return_value=0):
            manager._run_one_probe_pass()

        _request_blacklisted_session(manager, now=590)
        with patch(CLOCK, return_value=600):
            manager._run_one_probe_pass()
        self.assertIn(SESSION, manager.failed_sessions)
        self.assertEqual(manager.failed_session_probes[SESSION].last_requested, 590)

        with patch(CLOCK, return_value=1190):
            manager._run_one_probe_pass()
        self.assertFalse(manager.failed_sessions)

    def test_recovered_session_is_sent_again(self):
        """Once a probe un-blacklists a session, the worker that takes its next
        room sends it instead of failing it."""
        manager = _manager(probe_rc=0)
        _request_blacklisted_session(manager, now=0)
        with patch(CLOCK, return_value=0):
            manager._run_one_probe_pass()
        self.assertFalse(manager.failed_sessions)

        manager.request_status[ROOM] = KVPoll.Transferring
        manager.exchange_aux_item_lens = False
        manager.decode_kv_args_table[SESSION] = SimpleNamespace(
            requires_dcp_relayout=False, dst_aux_ptrs=[], dst_aux_item_lens=None
        )
        _send_chunk(manager, now=1)

        self.assertEqual(manager.request_status[ROOM], KVPoll.Transferring)


class TestMooncakeDecodeDisconnect(CustomTestCase):
    """A decode rank whose status socket drops is blacklisted only once its
    session also fails a probe; real ZMQ sockets, watcher and probe threads."""

    OTHER = "10.0.0.3:15000"

    def setUp(self):
        manager = self.manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager._zmq_ctx = zmq.Context()
        manager._socket_lock = threading.Lock()
        manager._socket_cache = {}
        manager._monitor_cache = {}
        manager._socket_send_locks = {}
        manager.defer_decode_allocation = False
        manager.session_lock = threading.Lock()
        manager.failed_sessions = set()
        manager.session_failures = defaultdict(int)
        manager.failed_session_probes = {}
        manager.decode_kv_args_table = {}
        manager.transport = SimpleNamespace(send_probe=Mock(return_value=-102))
        manager._disconnect_watcher = PeerDisconnectWatcher(
            on_disconnect=manager._on_decode_disconnected
        )
        manager._disconnect_watcher.thread.start()
        self.decodes = {}

    def tearDown(self):
        self.manager._disconnect_watcher.stop()
        self.manager._disconnect_watcher.thread.join(5)
        for pull in self.decodes.values():
            pull.close(linger=0)
        self.manager._zmq_ctx.destroy(linger=0)

    def _start_decode(self, session: str) -> str:
        """A decode rank with one status message received; its endpoint."""
        pull = self.decodes[session] = self.manager._zmq_ctx.socket(zmq.PULL)
        port = pull.bind_to_random_port("tcp://127.0.0.1")
        self.manager.decode_kv_args_table[session] = SimpleNamespace(
            endpoint="127.0.0.1", dst_port=port
        )
        endpoint = NetworkAddress("127.0.0.1", port).to_tcp()
        self.manager._send_multipart_locked(endpoint, [b"status"])
        self.assertTrue(pull.poll(5000))
        pull.recv_multipart()
        return endpoint

    def _kill_decode_and_wait_for_probe(self, session: str) -> None:
        self.decodes.pop(session).close(linger=0)
        probe = self.manager.transport.send_probe
        deadline = time.monotonic() + 5
        while not probe.called:
            self.assertLess(time.monotonic(), deadline, "no probe after the drop")
            time.sleep(0.01)
        for thread in threading.enumerate():
            if thread.name == "MooncakeDisconnectProbe":
                thread.join(5)

    def test_failed_probe_fails_queued_sends_of_that_decode_only(self):
        self._start_decode(SESSION)
        other = self._start_decode(self.OTHER)
        other_sock = self.manager._socket_cache[other]

        with self.assertLogs("sglang.srt.disaggregation.mooncake.conn") as logs:
            self._kill_decode_and_wait_for_probe(SESSION)

        self.manager.transport.send_probe.assert_called_once_with(SESSION)
        self.assertEqual(self.manager.failed_sessions, {SESSION})
        (dead,) = [r for r in logs.records if "failed a probe" in r.getMessage()]
        self.assertEqual(dead.levelname, "WARNING")
        self.assertIn(f"session {SESSION}", dead.getMessage())
        self.assertIs(self.manager._connect(other), other_sock)
        # The next chunk for the dead decode fails without a transfer.
        _request_blacklisted_session(self.manager, now=0)

    def test_answering_probe_fails_nothing_and_reconnects(self):
        """A drop whose session still answers is a network blip: nothing
        fails, and the next status send opens a new socket."""
        self.manager.transport.send_probe.return_value = 0
        endpoint = self._start_decode(SESSION)
        sock = self.manager._socket_cache[endpoint]

        self._kill_decode_and_wait_for_probe(SESSION)

        self.assertFalse(self.manager.failed_sessions)
        self.assertFalse(self.manager.session_failures)
        self.assertIsNot(self.manager._connect(endpoint), sock)


if __name__ == "__main__":
    unittest.main()
