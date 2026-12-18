"""Mooncake failed sessions: blacklisting a decode whose connection drops, and
the probe loop's backoff and idle pruning; on the decode, confirming a prefill
rank dead."""

import errno
import os
import socket
import sys
import threading
import time
import unittest
from collections import defaultdict
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock, patch

import numpy as np
import zmq

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import (
    CommonKVReceiver,
    PeerDisconnectWatcher,
)
from sglang.srt.disaggregation.common.utils import TransferKVChunk, TransferScheduler
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.peer_info import TransferInfo
from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    MooncakeTransferEngine,
)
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
        manager = self.manager = _manager(probe_rc=-102)
        # No session is blacklisted before its decode drops.
        manager.failed_sessions.clear()
        manager.session_failures.clear()
        manager._zmq_ctx = zmq.Context()
        # Also closes the decodes' PULL sockets, made in this context.
        self.addCleanup(manager._zmq_ctx.destroy, linger=0)
        manager._socket_lock = threading.Lock()
        manager._socket_cache = {}
        manager._monitor_cache = {}
        manager._socket_send_locks = {}
        manager.defer_decode_allocation = False
        manager.decode_kv_args_table = {}
        watcher = manager._disconnect_watcher = PeerDisconnectWatcher(
            on_disconnect=manager._on_decode_disconnected
        )
        watcher.thread.start()
        self.addCleanup(watcher.thread.join, 5)
        self.addCleanup(watcher.stop)
        self.decodes = {}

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


PREFILL_SESSION = "127.0.0.1:16001"


class _StockEngine:
    """mooncake.engine.TransferEngine of a Mooncake without fence_peer (0.3.14)."""

    def initialize(self, *args):
        return 0

    def get_rpc_port(self):
        return 17000


class _FencingEngine(_StockEngine):
    """With fence_peer, returning what `fence` returns for the session."""

    def __init__(self, fence=lambda target_hostname: 1):
        self.fence = fence
        self.fenced = []

    def fence_peer(self, target_hostname):
        self.fenced.append(target_hostname)
        return self.fence(target_hostname)


def _transport_over(engine) -> MooncakeTransport:
    """The decode's transport and MooncakeTransferEngine over a fake
    mooncake.engine.TransferEngine."""
    module = SimpleNamespace(TransferEngine=lambda: engine)
    with (
        patch.dict(sys.modules, {"mooncake.engine": module}),
        patch.dict(os.environ, {"MC_FORCE_TCP": "1"}),
    ):
        return MooncakeTransport(engine=MooncakeTransferEngine(hostname="127.0.0.1"))


class _Prefill(NamedTuple):
    sock: zmq.Socket
    port: int
    endpoint: str
    room: int
    instance: str


class TestDecodePrefillRankDeath(CustomTestCase):
    """A decode counts a prefill rank dead for its held rooms only when its
    socket to the rank drops, a fresh connection is then refused, and its fence
    of the rank's Mooncake session has returned >= 0; the refusal also fails
    the rooms in flight from the rank's prefill instance. Real ZMQ sockets,
    watcher and probe threads, transport and engine wrapper."""

    def setUp(self):
        manager = self.manager = _manager()
        manager._deferred_abort_ack_tracker = {}
        manager._deferred_abort_generation = 0
        manager._prefill_fenced = {}
        manager._prefill_connected_at = {}
        manager._prefill_sessions = {}
        manager.connection_lock = threading.Lock()
        manager.connection_pool = {}
        manager.prefill_info_table = {}
        manager.heartbeat_failures = {}
        manager.addr_to_rooms_tracker = defaultdict(set)
        manager.request_status = {}
        manager.failure_lock = threading.Lock()
        manager.failure_records = {}
        manager._prefill_refused = set()
        manager._dead_prefill_instances = {}
        manager._lost_prefill_ranks = {}
        manager.defer_decode_allocation = False
        manager.enable_deferred_decode_kv_release = True
        manager.prefill_response_tracker = {}
        manager.local_ip, manager.rank_port = "127.0.0.1", 5000
        self._use_engine(_FencingEngine())
        # Cleanups run last-in first-out: the context goes after the watcher stops.
        self.ctx = zmq.Context()
        self.addCleanup(self.ctx.destroy, linger=0)
        self.watcher = PeerDisconnectWatcher(
            on_disconnect=manager._on_prefill_disconnected,
            on_connect=manager._on_prefill_connected,
        )
        self.watcher.thread.start()
        self.addCleanup(self.watcher.thread.join, 5)
        self.addCleanup(self.watcher.stop)
        CommonKVReceiver._disconnect_watcher = self.watcher
        self.addCleanup(setattr, CommonKVReceiver, "_disconnect_watcher", None)
        self.endpoints = []
        self.prefill = self._start_prefill(room=ROOM)

    def _use_engine(self, engine) -> None:
        self.engine = engine
        self.manager.transport = _transport_over(engine)

    def _start_prefill(
        self, *, room: int, session=PREFILL_SESSION, instance=None
    ) -> _Prefill:
        """A rank of the prefill instance at bootstrap addr `instance` (a new
        one if None), writing `room` to this decode."""
        sock = self.ctx.socket(zmq.PULL)
        port = sock.bind_to_random_port("tcp://127.0.0.1")
        endpoint = NetworkAddress("127.0.0.1", port).to_tcp()
        self.endpoints.append(endpoint)
        self.addCleanup(CommonKVReceiver.disconnect_endpoint, endpoint)
        info = {"rank_ip": "127.0.0.1", "rank_port": port}
        if session is not None:
            info["mooncake_session_id"] = session
        # As a receiver does on its first fetch of the rank's bootstrap info,
        # and when it holds a room the rank was writing.
        self.manager.note_prefill_sessions([info])
        self.manager.register_deferred_abort_room(
            room,
            endpoints=[endpoint],
            sessions={endpoint: session} if session is not None else {},
        )
        instance = instance or f"10.0.1.{len(self.endpoints)}:8998"
        manager = self.manager
        manager.connection_pool.setdefault(f"{instance}_0_0_0", []).append(info)
        manager.prefill_info_table.setdefault(
            instance, SimpleNamespace(header_ver=None)
        )
        manager.addr_to_rooms_tracker[instance].add(room)
        manager.request_status[room] = KVPoll.Transferring
        return _Prefill(
            sock=sock, port=port, endpoint=endpoint, room=room, instance=instance
        )

    def _wait_for(self, condition, what: str) -> None:
        deadline = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), deadline, what)
            time.sleep(0.01)

    def _connect_decode(self, prefill: _Prefill) -> None:
        sock, lock = CommonKVReceiver._connect(prefill.endpoint)
        with lock:
            sock.send_multipart([b"bootstrap"])
        self.assertTrue(prefill.sock.poll(5000))
        prefill.sock.recv_multipart()
        self._wait_for(
            lambda: prefill.endpoint in self.manager._prefill_connected_at,
            "no connect",
        )

    def _receiver(self, prefill: _Prefill) -> CommonKVReceiver:
        """The receiver of the prefill's room, built from its instance's current
        info, with the rank's bootstrap info."""
        receiver = CommonKVReceiver(self.manager, prefill.instance, prefill.room)
        receiver.prefill_info = self.manager.prefill_info_table[prefill.instance]
        receiver.bootstrap_infos = [{"rank_ip": "127.0.0.1", "rank_port": prefill.port}]
        return receiver

    @staticmethod
    def _notified(prefill: _Prefill) -> bool:
        """Whether the rank received the decode's abort notification."""
        return bool(prefill.sock.poll(5000)) and (
            prefill.sock.recv_multipart()[0] == b"ABORT"
        )

    def _kill(self, prefill: _Prefill) -> None:
        self._connect_decode(prefill)
        self._close(prefill)

    def _close(self, prefill: _Prefill) -> None:
        """Close the rank's socket, then wait until the decode's probe found its
        port refused and all that follows returned."""
        with self.assertLogs("sglang.srt.disaggregation.common.conn") as logs:
            prefill.sock.close(linger=0)
            self._wait_for(
                lambda: any(
                    f"{prefill.endpoint} is dead" in line for line in logs.output
                ),
                "no refusal after the drop",
            )
            self._join_probes()

    def _released(self, prefill: _Prefill) -> bool:
        return self.manager.abort_peers_dead(prefill.room)

    def _probe(self, prefill: _Prefill) -> None:
        self.manager._on_prefill_disconnected(prefill.endpoint, time.monotonic())
        self._join_probes()

    def _join_probes(self) -> None:
        for thread in threading.enumerate():
            if thread.name == "KVPrefillDisconnectProbe":
                thread.join(10)

    def test_a_drop_a_refusal_and_a_fence_release_the_room(self):
        self._connect_decode(self.prefill)
        self.assertFalse(self._released(self.prefill))

        self._kill(self.prefill)

        self.assertEqual(self.engine.fenced, [PREFILL_SESSION])
        self.assertTrue(self._released(self.prefill))

    def test_a_refusal_fails_the_instance_rooms_without_a_heartbeat(self):
        """REGRESSION: a proven-dead rank's rooms failed only at the next
        heartbeat, seconds later, and their pages free only once they fail."""
        done = ROOM + 1
        self.manager.addr_to_rooms_tracker[self.prefill.instance].add(done)
        self.manager.request_status[done] = KVPoll.Success
        other = self._start_prefill(room=ROOM + 2, session="127.0.0.1:16002")

        self._kill(self.prefill)

        self.assertEqual(self.manager.request_status[ROOM], KVPoll.Failed)
        self.assertIn(self.prefill.instance, self.manager.failure_records[ROOM])
        self.assertTrue(self._released(self.prefill))
        self.assertEqual(self.manager.request_status[done], KVPoll.Success)
        self.assertEqual(self.manager.request_status[other.room], KVPoll.Transferring)
        self.assertNotIn(self.prefill.instance, self.manager.prefill_info_table)
        self.assertIn(other.instance, self.manager.prefill_info_table)

    def test_a_room_that_comes_after_the_proof_fails_at_once(self):
        """A dead prefill's bootstrap server refuses too: a room registered for
        it after the proof fails at its first fetch of the instance's info, not
        after the retries for a prefill that may still be starting."""
        self._kill(self.prefill)
        late = ROOM + 1
        # As a receiver registers its room before the decode fetches the info.
        self.manager.addr_to_rooms_tracker[self.prefill.instance].add(late)
        self.manager.request_status[late] = KVPoll.Bootstrapping
        unproven = self._start_prefill(room=ROOM + 2, session="127.0.0.1:16002")
        del self.manager.prefill_info_table[unproven.instance]

        with patch(
            "sglang.srt.disaggregation.common.conn.requests.get",
            side_effect=ConnectionRefusedError,
        ):
            for instance in (self.prefill.instance, unproven.instance):
                self.assertFalse(self.manager.try_ensure_parallel_info(instance))

        self.assertEqual(self.manager.request_status[late], KVPoll.Failed)
        self.assertEqual(
            self.manager.request_status[unproven.room], KVPoll.Transferring
        )

    def test_a_refused_rank_is_probed_again_when_bootstrap_info_names_it(self):
        """A dead prefill's bootstrap server may answer a while longer and name
        the dead rank; a process listening at the endpoint again is live."""
        self._kill(self.prefill)

        self.assertTrue(self.manager.prefill_rank_refuses(self.prefill.endpoint))
        sock = self.ctx.socket(zmq.PULL)
        self._wait_for(lambda: self._bind(sock, self.prefill.port), "port busy")
        self.assertFalse(self.manager.prefill_rank_refuses(self.prefill.endpoint))
        self.assertNotIn(self.prefill.endpoint, self.manager._prefill_refused)

    def test_the_heartbeat_then_finds_the_loss_handled(self):
        self._kill(self.prefill)
        failures = dict(self.manager.failure_records)

        with self.assertNoLogs("sglang.srt.disaggregation.common.conn", "ERROR"):
            self.manager._handle_node_failure(self.prefill.instance)

        self.assertEqual(self.manager.failure_records, failures)

    def test_the_other_ranks_of_a_failed_instance_stay_watched(self):
        """Each rank's held rooms free on its own drop, which only its socket
        reports: failing the instance at the first rank's death keeps them, and
        each rank's own proof and fence close its socket."""
        rank1 = self._start_prefill(
            room=ROOM + 1, session="127.0.0.1:16002", instance=self.prefill.instance
        )
        self._connect_decode(rank1)

        self._kill(self.prefill)
        self.assertEqual(self.manager.request_status[rank1.room], KVPoll.Failed)
        self.assertFalse(self._released(rank1))
        self.assertNotIn(self.prefill.endpoint, CommonKVReceiver._socket_cache)
        self.assertIn(rank1.endpoint, CommonKVReceiver._socket_cache)

        self._close(rank1)
        self.assertTrue(self._released(rank1))
        self.assertNotIn(rank1.endpoint, CommonKVReceiver._socket_cache)

    def test_the_room_releases_only_once_the_fence_returns(self):
        """The dead rank's writes still land while the fence call runs."""
        entered, leave = threading.Event(), threading.Event()

        def fence(target_hostname):
            entered.set()
            leave.wait(10)
            return 1

        self.engine.fence = fence
        self._connect_decode(self.prefill)
        self.prefill.sock.close(linger=0)
        self.assertTrue(entered.wait(5), "no fence after the drop")

        self.assertFalse(self._released(self.prefill))
        # A room failed before the fence returns would not release at the
        # scheduler's first check of it.
        self.assertEqual(self.manager.request_status[ROOM], KVPoll.Transferring)
        leave.set()
        self._join_probes()
        self.assertTrue(self._released(self.prefill))
        self.assertEqual(self.manager.request_status[ROOM], KVPoll.Failed)

    def test_without_a_fence_the_room_waits_for_its_deadline(self):
        """The dead rank's posted writes may still land."""

        def fence_raises(target_hostname):
            raise RuntimeError("fence failed")

        cases = {
            "a transport other than RDMA (MNNVL, TCP)": (
                _FencingEngine(lambda target_hostname: -1),
                PREFILL_SESSION,
            ),
            # 0 is also what a session name that matches nothing returns.
            "a fence that retired no connection": (
                _FencingEngine(lambda target_hostname: 0),
                PREFILL_SESSION,
            ),
            "the fence raises": (_FencingEngine(fence_raises), PREFILL_SESSION),
            "a Mooncake without fence_peer": (_StockEngine(), PREFILL_SESSION),
            "a prefill that registered no session": (_FencingEngine(), None),
        }
        for room, (name, (engine, session)) in enumerate(cases.items(), ROOM + 1):
            with self.subTest(name):
                self._use_engine(engine)
                prefill = self._start_prefill(room=room, session=session)

                self._kill(prefill)

                self.assertNotIn(prefill.endpoint, self.manager._prefill_fenced)
                self.assertFalse(self._released(prefill))
                self.assertEqual(
                    self.manager.request_status[prefill.room], KVPoll.Failed
                )

    def test_a_dead_rank_fences_and_releases_only_its_own_rooms(self):
        other = self._start_prefill(room=ROOM + 1, session="127.0.0.1:16002")
        self._connect_decode(other)

        self._kill(self.prefill)

        self.assertEqual(self.engine.fenced, [PREFILL_SESSION])
        self.assertTrue(self._released(self.prefill))
        self.assertFalse(self._released(other))

    def test_a_new_listener_at_the_endpoint_revokes_the_death(self):
        """The proof closed the rank's socket, so a fresh fetch that finds a
        process listening there again revokes it (one with the same session
        reuses the rank's rpc port too)."""
        self._kill(self.prefill)
        self.assertTrue(self._released(self.prefill))
        sock = self.ctx.socket(zmq.PULL)
        self._wait_for(lambda: self._bind(sock, self.prefill.port), "port not free")

        self.assertFalse(self.manager.prefill_rank_refuses(self.prefill.endpoint))
        self.assertFalse(self._released(self.prefill))

    def test_a_failed_room_opens_no_socket_to_its_dead_rank(self):
        """REGRESSION: the abort notification of a room the proof failed opened
        a new socket to the dead rank right after the proof closed the old one;
        the rank's port stays dead, so it reconnected for the decode's life."""
        receiver = self._receiver(self.prefill)

        self._kill(self.prefill)
        self.assertEqual(self.manager.request_status[ROOM], KVPoll.Failed)
        receiver.ensure_abort_notified(force_arm=True)

        self.assertTrue(receiver.abort_notified)
        self.assertNotIn(self.prefill.endpoint, CommonKVReceiver._socket_cache)

    def test_a_failed_room_opens_no_socket_after_a_heartbeat_loss(self):
        """The same on the heartbeat's path, which main has too: no proof, and
        the instance's sockets are closed on the loss."""
        receiver = self._receiver(self.prefill)
        self._connect_decode(self.prefill)

        self.manager._handle_node_failure(self.prefill.instance)
        self.assertEqual(self.manager.request_status[ROOM], KVPoll.Failed)
        self.assertNotIn(self.prefill.endpoint, CommonKVReceiver._socket_cache)
        receiver.ensure_abort_notified(force_arm=True)

        self.assertTrue(receiver.abort_notified)
        self.assertNotIn(self.prefill.endpoint, CommonKVReceiver._socket_cache)

    def test_a_live_instance_still_gets_the_notification(self):
        live = self._start_prefill(room=ROOM + 1)
        receiver = self._receiver(live)

        self._kill(self.prefill)
        receiver.ensure_abort_notified(force_arm=True)

        self.assertTrue(self._notified(live))

    def test_a_new_listener_at_a_lost_rank_is_notified_again(self):
        """A prefill restarted at the dead rank's port: once a fresh fetch finds
        the port live, the new instance's rooms reach it."""
        old_receiver = self._receiver(self.prefill)
        self._kill(self.prefill)
        sock = self.ctx.socket(zmq.PULL)
        self._wait_for(lambda: self._bind(sock, self.prefill.port), "port busy")
        # The restarted instance registered again, and a new room came for it.
        restarted = self.prefill._replace(sock=sock, room=ROOM + 1)
        manager = self.manager
        manager.prefill_info_table[restarted.instance] = SimpleNamespace(
            header_ver=None
        )
        manager.addr_to_rooms_tracker[restarted.instance].add(restarted.room)
        manager.request_status[restarted.room] = KVPoll.Transferring

        old_receiver.ensure_abort_notified(force_arm=True)
        self.assertNotIn(self.prefill.endpoint, CommonKVReceiver._socket_cache)
        self.assertFalse(self.manager.prefill_rank_refuses(self.prefill.endpoint))
        self._receiver(restarted).ensure_abort_notified(force_arm=True)

        self.assertTrue(self._notified(restarted))

    def test_dead_rank_state_stays_bounded_over_restarts(self):
        """A prefill killed and restarted at its bootstrap addr on new ports,
        over and over: the decode keeps no socket and no state per dead rank
        beyond the last loss."""
        prefill = self.prefill
        dead = []
        for cycle in range(1, 6):
            receiver = self._receiver(prefill)
            self._kill(prefill)
            receiver.ensure_abort_notified(force_arm=True)
            dead.append(prefill.endpoint)
            prefill = self._start_prefill(
                room=ROOM + cycle, instance=self.prefill.instance
            )

            self.assertFalse(set(dead) & set(CommonKVReceiver._socket_cache))
            self.assertEqual(self.manager._prefill_refused, {dead[-1]})
            self.assertEqual(set(self.manager._prefill_connected_at), {dead[-1]})
            self.assertEqual(set(self.manager._prefill_fenced), {dead[-1]})
            self.assertEqual(
                set(self.manager._prefill_sessions), {dead[-1], prefill.endpoint}
            )
            self.assertEqual(
                self.manager._lost_prefill_ranks,
                {self.prefill.instance: {dead[-1]}},
            )

    @staticmethod
    def _bind(sock: zmq.Socket, port: int) -> bool:
        try:
            sock.bind(f"tcp://127.0.0.1:{port}")
        except zmq.ZMQError:
            return False
        return True

    def test_a_rank_that_accepts_a_connection_is_not_dead(self):
        """A drop alone may be a network blip; a live rank is never fenced."""
        self._probe(self.prefill)

        self.assertEqual(self.manager._prefill_refused, set())
        self.assertEqual(self.manager._prefill_fenced, {})
        self.assertEqual(self.engine.fenced, [])
        self.assertFalse(self._released(self.prefill))
        self.assertEqual(self.manager.request_status[ROOM], KVPoll.Transferring)

    def test_a_refusal_after_a_reconnect_fails_nothing(self):
        """A connect since the drop means some process listened there again."""
        self.prefill.sock.close(linger=0)
        dropped_at = time.monotonic()
        self.manager._on_prefill_connected(self.prefill.endpoint, dropped_at + 1e-3)

        self.manager._confirm_prefill_dead(self.prefill.endpoint, dropped_at)

        self.assertEqual(self.manager.request_status[ROOM], KVPoll.Transferring)
        self.assertIn(self.prefill.instance, self.manager.prefill_info_table)

    def test_a_probe_that_times_out_or_cannot_reach_the_host_proves_nothing(self):
        """The rank may be alive behind a partition and write again."""
        self.prefill.sock.close(linger=0)
        for error in (
            socket.timeout("timed out"),
            OSError(errno.EHOSTUNREACH, "No route to host"),
        ):
            with (
                self.subTest(error=error),
                patch(
                    "sglang.srt.disaggregation.common.conn.socket.create_connection",
                    side_effect=error,
                ),
            ):
                self._probe(self.prefill)

            self.assertEqual(self.manager._prefill_refused, set())
            self.assertEqual(self.manager._prefill_fenced, {})
            self.assertEqual(self.engine.fenced, [])
            self.assertFalse(self._released(self.prefill))
            self.assertEqual(self.manager.request_status[ROOM], KVPoll.Transferring)


if __name__ == "__main__":
    unittest.main()
