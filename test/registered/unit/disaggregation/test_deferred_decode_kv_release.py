"""Unit tests for the deferred decode-side KV release mechanism.

When a decode request is aborted while its prefill->decode KV transfer may still
be in flight, the decode side holds its KV pages / req-slot instead of freeing
them immediately (which could let the still-in-flight write land on pages already
reused by another request). The pages are released once every prefill rank acks
that its transfer drained (CommonKVManager.is_abort_release_safe). Device
destinations may also release on timeout; host destinations require the ack.
All decode attention-TP ranks must agree on holding and releasing each request.
"""

import datetime
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import MagicMock, call, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.disaggregation import decode as decode_mod
from sglang.srt.disaggregation import utils as disagg_utils
from sglang.srt.disaggregation.base.conn import BaseKVManager, KVPoll
from sglang.srt.disaggregation.common.conn import (
    ABORT_ACK_TAG,
    AbortAck,
    AbortNotification,
    AckTarget,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeTransferQueue
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodePrefixMatch,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.fake.conn import FakeKVReceiver
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components import request_retirer as retirer_mod
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, release_only_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

ABORT_GENERATION = 7
PREFILL_ADDR = "prefill:8998"


class AbortScenario(NamedTuple):
    name: str
    status: KVPoll | None
    outstanding: int
    expected_status: KVPoll | None


ABORT_SCENARIOS = (
    AbortScenario(
        name="active transfer",
        status=KVPoll.Transferring,
        outstanding=1,
        expected_status=KVPoll.Failed,
    ),
    # Window 2: no worker will revisit a room that is already quiescent.
    AbortScenario(
        name="active quiescent room",
        status=KVPoll.WaitingForInput,
        outstanding=0,
        expected_status=KVPoll.Failed,
    ),
    AbortScenario(
        name="completed transfer",
        status=KVPoll.Success,
        outstanding=1,
        expected_status=KVPoll.Success,
    ),
    AbortScenario(
        name="completed quiescent room",
        status=KVPoll.Success,
        outstanding=0,
        expected_status=KVPoll.Success,
    ),
    # clear() can remove request_status before a counted write drains.
    AbortScenario(
        name="untracked transfer",
        status=None,
        outstanding=1,
        expected_status=None,
    ),
    AbortScenario(
        name="untracked quiescent room",
        status=None,
        outstanding=0,
        expected_status=None,
    ),
)


def _make_manager():
    """A bare CommonKVManager carrying only the deferred-ack state the helpers
    touch (avoids the heavy real __init__)."""
    mgr = CommonKVManager.__new__(CommonKVManager)
    mgr._deferred_abort_ack_tracker = {}
    mgr._deferred_abort_generation = 0
    mgr.enable_deferred_decode_kv_release = True
    return mgr


def _make_prefill_manager():
    mgr = CommonKVManager.__new__(CommonKVManager)
    mgr.enable_deferred_decode_kv_release = True
    mgr.request_status = {}
    mgr.req_to_decode_prefix_len = {}
    mgr.transfer_infos = {}
    mgr._deferred_ack_targets = {}
    mgr._deferred_ack_poisoned_rooms = set()
    mgr._staging_outstanding = {}
    mgr.failure_lock = threading.Lock()
    mgr.failure_records = {}
    mgr._sent = []
    mgr._send_abort_ack = lambda *args: mgr._sent.append(args)
    return mgr


class _TestReceiver(CommonKVReceiver):
    def poll(self):
        raise NotImplementedError

    def failure_exception(self):
        raise NotImplementedError


class _TestSender(CommonKVSender):
    def poll(self):
        raise NotImplementedError

    def failure_exception(self):
        raise NotImplementedError


class DeferredAbortNotificationScenarios:
    room: int
    decode_ip: str
    decode_port: int

    def _make_abort_manager(self, status: KVPoll | None):
        raise NotImplementedError

    def _dispatch_abort(self, manager) -> None:
        claimed = manager._handle_abort_notification(self._abort_message())
        self.assertTrue(claimed)

    def _start_test_transfer(self, manager) -> None:
        manager._staging_outstanding[self.room] = 1

    def _drain_test_transfer(self, manager) -> None:
        manager._staging_outstanding[self.room] -= 1
        manager._maybe_ack_drained_abort(self.room)

    def _abort_message(self) -> list[bytes]:
        return AbortNotification(
            self.room,
            self.decode_ip,
            self.decode_port,
            ABORT_GENERATION,
        ).to_zmq()

    def test_deferred_ack_follows_room_status_and_outstanding_transfers(self):
        target = AckTarget(
            self.decode_ip,
            self.decode_port,
            ABORT_GENERATION,
        )
        for case in ABORT_SCENARIOS:
            with self.subTest(name=case.name):
                manager = self._make_abort_manager(case.status)
                if case.outstanding:
                    self._start_test_transfer(manager)

                self._dispatch_abort(manager)

                self.assertEqual(
                    manager.request_status.get(self.room), case.expected_status
                )
                if case.outstanding:
                    self.assertEqual(
                        manager._deferred_ack_targets[self.room],
                        {(target.ip, target.port): target},
                    )
                    self.assertEqual(manager._sent, [])
                    self._drain_test_transfer(manager)
                self.assertNotIn(self.room, manager._deferred_ack_targets)
                self.assertEqual(manager._sent, [(self.room, target)])


class TaggedAbortNotificationScenarios:
    room: int

    def test_non_abort_message_is_not_claimed(self):
        manager = self._make_abort_manager(KVPoll.WaitingForInput)

        self.assertFalse(
            manager._handle_abort_notification(
                [b"STAGING_REQ", str(self.room).encode()]
            )
        )


class WorkerFailureAbortScenarios:
    room: int
    decode_ip: str
    decode_port: int

    def _provoke_worker_failure(self, manager) -> None:
        raise NotImplementedError

    def test_worker_exception_poison_is_reset_for_reused_room(self):
        target = AckTarget(
            self.decode_ip,
            self.decode_port,
            ABORT_GENERATION,
        )
        manager = self._make_abort_manager(KVPoll.WaitingForInput)
        manager._deferred_ack_targets[self.room] = {(target.ip, target.port): target}

        self._provoke_worker_failure(manager)

        self.assertEqual(manager._staging_outstanding[self.room], 1)
        self.assertNotIn(self.room, manager._deferred_ack_targets)

        self._dispatch_abort(manager)
        self.assertNotIn(self.room, manager._deferred_ack_targets)
        self.assertEqual(manager._sent, [])

        manager.request_status.pop(self.room, None)
        CommonKVManager.update_status(manager, self.room, KVPoll.Bootstrapping)
        self._dispatch_abort(manager)
        self.assertNotIn(self.room, manager._deferred_ack_targets)
        self.assertEqual(manager._sent, [(self.room, target)])


class TestCommonAbortAckDispatch(CustomTestCase):
    def test_abort_ack_message_is_aggregated(self):
        mgr = _make_manager()
        generation = mgr.register_deferred_abort_room(103)

        claimed = mgr.handle_abort_ack_message(AbortAck(103, 4, generation).to_zmq())

        self.assertTrue(claimed)
        self.assertEqual(mgr._deferred_abort_ack_tracker[103].prefill_ranks, {4})

    def test_stale_generation_ack_is_ignored_after_room_reuse(self):
        mgr = _make_manager()
        mgr.register_deferred_abort_room(103)
        mgr.clear_deferred_abort_state(103)
        mgr.register_deferred_abort_room(103)

        claimed = mgr.handle_abort_ack_message([ABORT_ACK_TAG, b"103", b"4", b"1"])

        self.assertTrue(claimed)
        self.assertFalse(mgr.is_abort_release_safe(103, required_acks=1))

        claimed = mgr.handle_abort_ack_message([ABORT_ACK_TAG, b"103", b"4", b"2"])

        self.assertTrue(claimed)
        self.assertTrue(mgr.is_abort_release_safe(103, required_acks=1))

    def test_injected_ack_delay_off_keeps_release(self):
        mgr = _make_manager()
        generation = mgr.register_deferred_abort_room(103)
        injector = disagg_utils._RequestFailureInjector()
        injector.failed_at[103] = 100.0
        with patch.object(disagg_utils, "_request_failure_injector", injector):
            mgr.handle_abort_ack_message(AbortAck(103, 4, generation).to_zmq())
            self.assertTrue(mgr.is_abort_release_safe(103, required_acks=1))

    def test_injected_ack_delay_holds_injected_room(self):
        mgr = _make_manager()
        injector = disagg_utils._RequestFailureInjector()
        injector.failed_at[103] = 100.0
        with (
            patch.object(disagg_utils, "_request_failure_injector", injector),
            patch.object(envs.SGLANG_TEST_DISAGG_ABORT_ACK_DELAY_S, "get", return_value=15.0),
            patch.object(disagg_utils.time, "monotonic", return_value=114.9) as now,
        ):
            for room in (103, 104):
                generation = mgr.register_deferred_abort_room(room)
                mgr.handle_abort_ack_message(AbortAck(room, 4, generation).to_zmq())
            self.assertFalse(mgr.is_abort_release_safe(103, required_acks=1))
            self.assertTrue(mgr.is_abort_release_safe(104, required_acks=1))
            now.return_value = 115.0
            self.assertTrue(mgr.is_abort_release_safe(103, required_acks=1))

    def _make_notifying_receiver(self, mgr, room, init_time):
        receiver = _TestReceiver.__new__(_TestReceiver)
        receiver.kv_mgr = mgr
        receiver.bootstrap_room = room
        receiver.bootstrap_infos = [{"rank_ip": "10.0.0.2", "rank_port": 6000}]
        receiver.init_time = init_time
        receiver.abort_notified = False
        receiver.conclude_state = None
        receiver._abort_generation = None
        mgr.local_ip = "10.0.0.1"
        mgr.rank_port = 5000
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.request_status = {room: KVPoll.WaitingForInput}
        sent = []

        class _Sock:
            def send_multipart(self, frames):
                sent.append(
                    (
                        room in mgr._deferred_abort_ack_tracker,
                        AbortNotification.from_zmq(frames),
                    )
                )

        receiver._connect_to_bootstrap_server = lambda info: (
            _Sock(),
            threading.Lock(),
        )
        return receiver, sent

    def test_abort_arms_tracker_before_sending(self):
        mgr = _make_manager()
        receiver, sent = self._make_notifying_receiver(mgr, 104, init_time=1.0)

        receiver.abort()

        [(armed, notification)] = sent
        self.assertTrue(armed)
        self.assertEqual(
            notification.generation,
            mgr._deferred_abort_ack_tracker[104].generation,
        )

    def test_waiting_timeout_abort_is_armed(self):
        mgr = _make_manager()
        mgr.waiting_timeout = 0
        receiver, sent = self._make_notifying_receiver(mgr, 105, init_time=1.0)
        receiver.invalidate_cached_bootstrap_infos = lambda: None

        self.assertEqual(receiver._check_waiting_timeout(), KVPoll.Failed)

        [(armed, notification)] = sent
        self.assertTrue(armed)
        self.assertIsNotNone(notification.generation)
        self.assertTrue(receiver.abort_notified)

    def test_abort_before_metadata_skips_tracker(self):
        mgr = _make_manager()
        receiver, sent = self._make_notifying_receiver(mgr, 106, init_time=None)

        receiver.abort()

        [(armed, notification)] = sent
        self.assertFalse(armed)
        self.assertIsNone(notification.generation)

    def test_abort_skips_tracker_when_disabled(self):
        mgr = _make_manager()
        mgr.enable_deferred_decode_kv_release = False
        receiver, sent = self._make_notifying_receiver(mgr, 107, init_time=1.0)

        receiver.abort()

        self.assertNotIn(107, mgr._deferred_abort_ack_tracker)
        self.assertIsNone(sent[0][1].generation)


class TestDeferredAckTargets(CustomTestCase):
    def test_target_registered_during_poison_never_acks(self):
        """A target that races past the poisoned check must not ack later."""
        mgr = _make_prefill_manager()
        mgr._staging_outstanding[7] = 1

        class _PoisonOnRead(dict):
            def get(self, *args):
                # The worker poisons between the check and the store.
                mgr.poison_deferred_ack_room(7)
                return dict.get(self, *args)

        mgr._deferred_ack_targets = _PoisonOnRead()
        mgr.register_deferred_ack_target(7, AckTarget("10.0.0.1", 5000, 9))
        mgr._staging_outstanding[7] = 0
        mgr._maybe_ack_drained_abort(7)

        self.assertEqual(mgr._sent, [])
        self.assertNotIn(7, mgr._deferred_ack_targets)

    def test_sender_clear_keeps_target_until_outstanding_transfer_drains(self):
        mgr = _make_prefill_manager()
        mgr.request_status = {7: KVPoll.Failed}
        target = AckTarget("10.0.0.1", 5000, 9)
        mgr.register_deferred_ack_target(7, target)
        mgr._staging_outstanding[7] = 1
        sender = _TestSender.__new__(_TestSender)
        sender.kv_mgr = mgr
        sender.bootstrap_room = 7
        sender.conclude_state = None

        sender.clear()

        self.assertEqual(
            mgr._deferred_ack_targets[7], {(target.ip, target.port): target}
        )
        mgr._staging_outstanding[7] = 0
        mgr._maybe_ack_drained_abort(7)
        self.assertEqual(mgr._sent, [(7, target)])

    def test_sender_clear_discards_target_without_outstanding_transfer(self):
        mgr = _make_prefill_manager()
        mgr.request_status = {7: KVPoll.Failed}
        mgr.register_deferred_ack_target(7, AckTarget("10.0.0.1", 5000, 9))
        sender = _TestSender.__new__(_TestSender)
        sender.kv_mgr = mgr
        sender.bootstrap_room = 7
        sender.conclude_state = None

        sender.clear()

        self.assertNotIn(7, mgr._deferred_ack_targets)

    def test_drain_ack_fans_out_to_every_aborting_decode_rank(self):
        # Prefill TP < decode TP: two decode ranks share the room and each
        # sends its own ABORT. Neither may overwrite the other's target.
        mgr = _make_prefill_manager()
        rank0 = AckTarget("10.0.0.1", 5000, 3)
        rank1 = AckTarget("10.0.0.2", 5001, 8)
        mgr._staging_outstanding[7] = 1
        mgr.register_deferred_ack_target(7, rank0)
        mgr.register_deferred_ack_target(7, rank1)

        mgr._maybe_ack_drained_abort(7)
        self.assertEqual(mgr._sent, [])

        mgr._staging_outstanding[7] = 0
        mgr._maybe_ack_drained_abort(7)
        self.assertEqual(sorted(mgr._sent), [(7, rank0), (7, rank1)])
        mgr._maybe_ack_drained_abort(7)
        self.assertEqual(len(mgr._sent), 2)


class _BareReceiver(CommonKVReceiver):
    """Concrete shell: the ABC check blocks CommonKVReceiver.__new__."""

    def poll(self):
        raise NotImplementedError

    def failure_exception(self):
        raise NotImplementedError


class TestAbortArmsTrackerBeforeSend(CustomTestCase):
    """Prefill can ack the moment the ABORT lands (already-drained room), and a
    peer rank's earlier abort of the same room can fan an ack out even sooner;
    an ack arriving before the tracker is armed is dropped and the rank waits
    out the full release timeout. So the receiver must arm BEFORE sending."""

    def _abort_receiver(self, mgr, init_time):
        recv = _BareReceiver.__new__(_BareReceiver)
        recv.kv_mgr = mgr
        recv.bootstrap_room = 500
        recv.init_time = init_time
        recv.abort_notified = False
        recv._abort_generation = None
        recv.bootstrap_infos = [{"rank_ip": "10.0.0.9", "rank_port": 7000}]
        armed_at_send = []
        sock = SimpleNamespace(
            send_multipart=lambda parts: armed_at_send.append(
                500 in mgr._deferred_abort_ack_tracker
            )
        )
        recv._connect_to_bootstrap_server = lambda info: (sock, threading.Lock())
        return recv, armed_at_send

    def _make_decode_manager(self, enabled=True):
        mgr = _make_manager()
        mgr.enable_deferred_decode_kv_release = enabled
        mgr.local_ip, mgr.rank_port = "10.0.0.1", 6000
        return mgr

    def test_force_arm_arms_unpublished_receiver_before_send(self):
        # Bug regression: a send_metadata that failed partway leaves init_time
        # None while earlier ranks already hold destinations, so the transfer
        # queue's notify-and-defer must still arm (before the send) -- else
        # every drain ack is dropped and the hold runs out the full timeout.
        mgr = self._make_decode_manager()
        recv, armed_at_send = self._abort_receiver(mgr, init_time=None)
        recv.ensure_abort_notified(force_arm=True)
        self.assertEqual(armed_at_send, [True])

    def test_ensure_abort_notified_sends_once_and_keeps_failure_records(self):
        # For failures decode did not initiate the true root cause is already
        # recorded; notifying must not overwrite it the way abort() does.
        mgr = self._make_decode_manager()
        mgr.record_failure = lambda *a, **k: self.fail(
            "ensure_abort_notified must not touch failure records"
        )
        recv, armed_at_send = self._abort_receiver(mgr, init_time=123.0)
        recv.ensure_abort_notified()
        recv.ensure_abort_notified()
        self.assertEqual(armed_at_send, [True])  # one send, tracker armed first
        self.assertTrue(recv.abort_notified)


class _FakeIdxAllocator:
    def __init__(self):
        self.freed = []

    def free(self, idx):
        self.freed.append(idx)


def _make_queue(timeout=30.0, enable_metrics=False):
    q = DecodeTransferQueue.__new__(DecodeTransferQueue)
    q._deferred_releases = IndexedReqList(
        ListKind.PD_RELEASING, req_of=lambda x: x[0].req
    )
    q.queue = IndexedReqList(ListKind.PD_RECEIVING, req_of=lambda x: x.req)
    q.gloo_group = dist.group.WORLD
    q.tp_rank = 0
    q.enable_deferred_kv_release = True
    q.deferred_kv_release_timeout = timeout
    q.enable_deferred_kv_quarantine = False
    q._quarantined_rooms = set()
    q.enable_host_receive = False
    q.enable_staging = False
    q.staging_handler = None
    q.tree_cache = MagicMock()
    q.metadata_buffers = SimpleNamespace(bootstrap_room={})
    q.metadata_buffers.clear_slot = lambda idx: (
        q.metadata_buffers.bootstrap_room.__setitem__(idx, 0)
    )
    q.req_to_metadata_buffer_idx_allocator = _FakeIdxAllocator()
    q.scheduler = SimpleNamespace(
        request_retirer=release_only_retirer(q.tree_cache),
        enable_decode_hicache=False,
        enable_hisparse=False,
        output_streamer=MagicMock(),
        metrics_reporter=SimpleNamespace(enable_metrics=enable_metrics),
        metrics_collector=SimpleNamespace(
            observe_decode_deferred_kv_release=MagicMock()
        ),
    )
    return q


def _make_decode_req(room, idx, mgr, n_prefill_ranks=1):
    receiver = SimpleNamespace(
        kv_mgr=mgr,
        abort_notified=True,
        ensure_abort_notified=MagicMock(),
        failure_exception=lambda: None,
        poll=lambda: KVPoll.Failed,
        # One entry per prefill rank the decode notified of the abort; its length
        # is the required drain-ack count (see DecodeTransferQueue._defer_release).
        bootstrap_infos=[{"rank": r} for r in range(n_prefill_ranks)],
        is_abort_release_safe=lambda: mgr.is_abort_release_safe(room, n_prefill_ranks),
        clear=lambda: None,
        bootstrap_addr=PREFILL_ADDR,
    )
    return SimpleNamespace(
        req=FakeReq(bootstrap_room=room, rid=str(room), return_logprob=False),
        host_staged=False,
        hicache_restore_status=HiCacheRestoreResult.READY,
        prefix_match=None,
        hicache_restore_lock=None,
        kv_receiver=receiver,
        metadata_buffer_index=idx,
        awaiting_publish=False,
        pending_metadata=None,
    )


def _run_as_single_rank(test: unittest.TestCase) -> None:
    # The transfer queue sizes its release collectives from the gloo group;
    # these tests have no process group, so answer as one rank.
    world_size = patch.object(dist, "get_world_size", return_value=1)
    world_size.start()
    test.addCleanup(world_size.stop)


class TestResolveDeferredReleases(CustomTestCase):
    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)

    def test_unpublished_rank_holds_for_peer_without_waiting_for_acks(self):
        mgr = _make_manager()
        queue = _make_queue()
        entry = _make_decode_req(201, 7, mgr, n_prefill_ranks=2)
        entry.pending_metadata = (SimpleNamespace(query=lambda: False), (), {})
        # ABORT was sent before metadata, so this rank has no ack generation.
        # A peer that already published still makes every rank retain capacity.
        queue._defer_release(entry)
        self.assertEqual(list(queue._deferred_releases.items())[0][-1], 0)
        with patch.object(queue.scheduler.request_retirer, "release") as release:
            queue.resolve_deferred_releases()
        release.assert_called_once_with(entry.req, checkpoint=False)
        self.assertEqual(list(queue._deferred_releases.items()), [])
        self.assertEqual(queue.req_to_metadata_buffer_idx_allocator.freed, [7])

    def test_host_release_requires_drain_on_every_rank_even_after_timeout(self):
        mgr = _make_manager()
        q = _make_queue(timeout=-1)
        q.enable_host_receive = True
        q.gloo_group = object()
        entries = [_make_decode_req(room, room, mgr) for room in (1, 2)]
        generations = {}
        for entry in entries:
            entry.host_staged = True
            room = entry.req.bootstrap_room
            generations[room] = mgr.register_deferred_abort_room(room)
            q._defer_release(entry)
        with (
            patch.object(q.scheduler.request_retirer, "release") as release,
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_reduce") as reduce,
        ):
            q.resolve_deferred_releases()
            release.assert_not_called()
            mgr.note_abort_ack(2, 0, generations[2])
            reduce.side_effect = lambda ready, **_: ready.zero_()
            q.resolve_deferred_releases()
            release.assert_not_called()
            reduce.side_effect = None
            q.resolve_deferred_releases()
            release.assert_called_once_with(entries[1].req, checkpoint=False)
            self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [2])
            mgr.note_abort_ack(1, 0, generations[1])
            q.resolve_deferred_releases()
            self.assertEqual(release.call_count, 2)
            self.assertEqual(list(q._deferred_releases.items()), [])

    def test_holds_until_drained_then_releases(self):
        mgr = _make_manager()
        room, idx = 200, 7
        q = _make_queue(enable_metrics=True)
        dreq = _make_decode_req(room, idx, mgr, n_prefill_ranks=2)
        # In production the receiver arms the room just before it sends the
        # ABORT (_send_abort_notification), before the scheduler defers here.
        generation = mgr.register_deferred_abort_room(room)

        with patch.object(
            decode_mod.time, "monotonic", side_effect=[10.0, 11.0, 12.0, 13.0]
        ):
            q._defer_release(dreq)
            with patch.object(q.scheduler.request_retirer, "release") as rel:
                # Not yet acked -> held, not released.
                q.resolve_deferred_releases()
                rel.assert_not_called()
                self.assertEqual(len(q._deferred_releases), 1)
                q.scheduler.metrics_collector.observe_decode_deferred_kv_release.assert_not_called()

                # One of two ranks acked -> still held.
                mgr.note_abort_ack(room, 0, generation)
                q.resolve_deferred_releases()
                rel.assert_not_called()
                self.assertEqual(len(q._deferred_releases), 1)

                # Both ranks acked -> released exactly once.
                mgr.note_abort_ack(room, 1, generation)
                q.resolve_deferred_releases()
                rel.assert_called_once_with(dreq.req, checkpoint=False)

        # Held state fully cleaned up.
        self.assertEqual(list(q._deferred_releases.items()), [])
        self.assertEqual(q.num_pending_deferred_releases(), 0)
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [idx])
        self.assertEqual(q.metadata_buffers.bootstrap_room[idx], 0)
        self.assertNotIn(room, mgr._deferred_abort_ack_tracker)
        self.assertIsNone(dreq.kv_receiver)
        q.scheduler.metrics_collector.observe_decode_deferred_kv_release.assert_called_once_with(
            duration_seconds=3.0,
            outcome="drained",
        )

    def test_releases_on_timeout_without_ack(self):
        mgr = _make_manager()
        room, idx = 300, 3
        q = _make_queue(timeout=30.0, enable_metrics=True)
        dreq = _make_decode_req(room, idx, mgr, n_prefill_ranks=1)
        # Force an already-expired deadline (no ack will ever arrive).
        q._deferred_releases.join([(dreq, 10.0, float("-inf"), idx, 1)])

        with (
            patch.object(decode_mod.time, "monotonic", return_value=42.0),
            patch.object(q.scheduler.request_retirer, "release") as rel,
        ):
            q.resolve_deferred_releases()
            rel.assert_called_once_with(dreq.req, checkpoint=False)

        self.assertEqual(list(q._deferred_releases.items()), [])
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [idx])
        self.assertIsNone(dreq.kv_receiver)
        q.scheduler.metrics_collector.observe_decode_deferred_kv_release.assert_called_once_with(
            duration_seconds=32.0,
            outcome="timeout",
        )

    def test_failed_release_is_isolated_and_not_retried(self):
        # A raising _do_release must drop the entry (no double-free on retry) and
        # not brick resolve for the remaining entries or subsequent calls.
        mgr = _make_manager()
        q = _make_queue(enable_metrics=True)
        good = _make_decode_req(700, 1, mgr)
        bad = _make_decode_req(701, 2, mgr)
        # Both already past deadline -> both selected for release.
        q._deferred_releases.join([(bad, 10.0, float("-inf"), 2, 1)])
        q._deferred_releases.join([(good, 10.0, float("-inf"), 1, 1)])

        calls = []

        def fake_release(req, *, checkpoint):
            calls.append(req)
            if req is bad.req:
                raise RuntimeError("boom")

        with (
            patch.object(decode_mod.time, "monotonic", return_value=40.0),
            patch.object(
                q.scheduler.request_retirer, "release", side_effect=fake_release
            ),
        ):
            q.resolve_deferred_releases()  # must not raise
            # The good one still released despite the bad one throwing.
            self.assertIn(good.req, calls)
            # Nothing left held, and a second call is a clean no-op (no retry).
            self.assertEqual(list(q._deferred_releases.items()), [])
            q.resolve_deferred_releases()
        q.scheduler.metrics_collector.observe_decode_deferred_kv_release.assert_has_calls(
            [
                call(duration_seconds=30.0, outcome="error"),
                call(duration_seconds=30.0, outcome="timeout"),
            ]
        )

    def test_defer_release_records_deadline_and_idx(self):
        mgr = _make_manager()
        q = _make_queue(timeout=12.5)
        dreq = _make_decode_req(room=400, idx=9, mgr=mgr)
        with patch.object(decode_mod.time, "monotonic", return_value=5.0):
            q._defer_release(dreq)
        self.assertEqual(len(q._deferred_releases), 1)
        held_req, start_time, deadline, held_idx, required = list(
            q._deferred_releases.items()
        )[0]
        self.assertIs(held_req, dreq)
        self.assertEqual(start_time, 5.0)
        self.assertEqual(deadline, 17.5)
        self.assertEqual(held_idx, 9)
        self.assertEqual(required, 1)

    def test_two_rank_release_consensus(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _run_release_consensus,
                args=(str(Path(tmp) / "rendezvous"),),
                nprocs=2,
                join=True,
            )


class TestTimedOutDeviceDestinationQuarantine(CustomTestCase):
    """With the quarantine on, only the prefill's drain ack frees a device
    destination: a late prefill write would land on a page a new request
    already owns. Neither the timeout nor a failure detector proves that the
    writes the prefill already posted have stopped."""

    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)

    def _quarantining_queue(self):
        q = _make_queue(timeout=30.0, enable_metrics=True)
        q.enable_deferred_kv_quarantine = True
        return q

    def _hold(self, q, mgr, room, idx):
        dreq = _make_decode_req(room, idx, mgr)
        generation = mgr.register_deferred_abort_room(room)
        with patch.object(decode_mod.time, "monotonic", return_value=10.0):
            q._defer_release(dreq)
        return dreq, generation

    def _page_release(self, q, owned):
        """Release returns the request's pages to `free`, as the allocator does."""
        free = []

        def release(req, *, checkpoint):
            free.extend(owned.pop(req.bootstrap_room))

        return free, patch.object(
            q.scheduler.request_retirer, "release", side_effect=release
        )

    def _lossy_manager(self):
        mgr = _make_manager()
        mgr.connection_lock = threading.Lock()
        mgr.connection_pool = {}
        mgr.prefill_info_table = {PREFILL_ADDR: object()}
        mgr.heartbeat_failures = {PREFILL_ADDR: 3}
        mgr.addr_to_rooms_tracker = {}
        mgr.request_status = {}
        return mgr

    def test_late_prefill_write_never_lands_on_a_reused_page(self):
        mgr = _make_manager()
        q = self._quarantining_queue()
        dreq, generation = self._hold(q, mgr, room=800, idx=4)
        free, release = self._page_release(q, {800: [5, 6]})
        kv = {}
        with release, patch.object(decode_mod.time, "monotonic", return_value=41.0):
            q.resolve_deferred_releases()  # past the deadline, no ack
            # The next request takes freed pages first.
            new_pages = free[:2] or [100, 101]
            for page in new_pages:
                kv[page] = "new request"
            # The aborted request's prefill write lands late.
            for page in (5, 6):
                kv[page] = "room 800"
            self.assertEqual({kv[page] for page in new_pages}, {"new request"})
            self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [])
            self.assertEqual(q.num_pending_deferred_releases(), 1)

            mgr.note_abort_ack(800, 0, generation)
            q.resolve_deferred_releases()

        self.assertEqual(sorted(free), [5, 6])
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [4])
        self.assertEqual(list(q._deferred_releases.items()), [])
        self.assertNotIn(800, mgr._deferred_abort_ack_tracker)
        self.assertIsNone(dreq.kv_receiver)
        q.scheduler.metrics_collector.observe_decode_deferred_kv_release.assert_called_once_with(
            duration_seconds=31.0, outcome="drained"
        )

    def test_heartbeat_failure_does_not_free_an_unacked_destination(self):
        # A missed heartbeat, or a 503 from a live prefill's health endpoint,
        # says nothing about the writes that prefill already posted.
        mgr = self._lossy_manager()
        q = self._quarantining_queue()
        dreq, generation = self._hold(q, mgr, room=900, idx=5)
        free, release = self._page_release(q, {900: [7]})
        kv = {}
        with release:
            mgr._handle_node_failure(PREFILL_ADDR)  # the heartbeat's miss limit
            for now in (11.0, 100.0):  # before and past the deadline
                with patch.object(decode_mod.time, "monotonic", return_value=now):
                    q.resolve_deferred_releases()
            new_page = free[0] if free else 100
            kv[new_page] = "new request"
            kv[7] = "room 900"  # a write the prefill posted before the failure
            self.assertEqual(kv[new_page], "new request")
            self.assertEqual(q.num_pending_deferred_releases(), 1)
            self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [])

            mgr.note_abort_ack(900, 0, generation)
            with patch.object(decode_mod.time, "monotonic", return_value=101.0):
                q.resolve_deferred_releases()
                q.resolve_deferred_releases()  # released once, no double free

        self.assertEqual(free, [7])
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [5])
        self.assertEqual(list(q._deferred_releases.items()), [])
        self.assertEqual(q._quarantined_rooms, set())
        self.assertNotIn(900, mgr._deferred_abort_ack_tracker)
        self.assertIsNone(dreq.kv_receiver)
        q.scheduler.metrics_collector.observe_decode_deferred_kv_release.assert_called_once_with(
            duration_seconds=91.0, outcome="drained"
        )

    def test_idle_checks_count_quarantined_pages_instead_of_skipping(self):
        mgr = _make_manager()
        q = self._quarantining_queue()
        dreq, _ = self._hold(q, mgr, room=950, idx=3)
        dreq.req.kv = SimpleNamespace(
            holds_kv=True, kv_allocated_len=40, cache_protected_len=16
        )
        self.assertFalse(q.skips_idle_pool_checks())
        self.assertEqual(q.idle_held_reqs(), [dreq.req])
        self.assertEqual(q.num_quarantined_kv_pages(16), 0)  # within the timeout
        with patch.object(decode_mod.time, "monotonic", return_value=41.0):
            q.resolve_deferred_releases()
        self.assertEqual(q.num_quarantined_kv_pages(16), 2)
        # Without the quarantine a hold ends by the timeout: skipped as before.
        q.enable_deferred_kv_quarantine = False
        self.assertTrue(q.skips_idle_pool_checks())

    def test_two_rank_quarantine_holds_on_both_ranks_until_both_drain(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _run_quarantine_consensus,
                args=(str(Path(tmp) / "rendezvous"),),
                nprocs=2,
                join=True,
            )


def _run_release_consensus(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        observations = []
        expected = []
        for scenario, host, drained, now, first_freed in (
            ("ack", False, rank == 0, 10.0, [1]),
            ("deadline", False, False, 31.0 if rank == 0 else 29.0, [1]),
            ("mixed", False, rank == 0, 31.0, [0, 1]),
            ("host_ack", True, rank == 0, 10.0, [1]),
            ("host_timeout", True, False, 31.0, [1]),
        ):
            mgr = _make_manager()
            q = _make_queue()
            q.enable_host_receive = host
            dreq = _make_decode_req(42, 0, mgr)
            dreq.host_staged = host
            dreq.kv_receiver.is_abort_release_safe = lambda: drained
            generation = mgr.register_deferred_abort_room(42)
            if drained:
                mgr.note_abort_ack(42, 0, generation)
            # An independently ready entry must be released even while the
            # first entry waits for a peer; agreement is per request.
            ready_req = _make_decode_req(44, 1, mgr)
            ready_req.host_staged = host
            ready_req.kv_receiver.is_abort_release_safe = lambda: True
            ready_generation = mgr.register_deferred_abort_room(44)
            mgr.note_abort_ack(44, 0, ready_generation)
            with patch.object(decode_mod.time, "monotonic", return_value=0.0):
                q._defer_release(dreq)
                q._defer_release(ready_req)
            with (
                patch.object(decode_mod.time, "monotonic", return_value=now) as clock,
                patch.object(q.scheduler.request_retirer, "release"),
            ):
                q.resolve_deferred_releases()
                observations.append(
                    (scenario, list(q.req_to_metadata_buffer_idx_allocator.freed))
                )
                expected.append((scenario, first_freed))

                drained = True
                if scenario != "deadline":
                    mgr.note_abort_ack(42, 0, generation)
                clock.return_value = 31.0
                q.resolve_deferred_releases()
                q.resolve_deferred_releases()
                observations.append(
                    (
                        scenario + "_drained",
                        list(q.req_to_metadata_buffer_idx_allocator.freed),
                    )
                )
                expected.append(
                    (scenario + "_drained", [0, 1] if scenario == "mixed" else [1, 0])
                )

        for notification in ("some", "all", "none", "disabled"):
            mgr = _make_manager()
            q = _make_queue()
            q.enable_deferred_kv_release = notification != "disabled"
            dreq = _make_decode_req(43, 1, mgr)
            receiver = dreq.kv_receiver
            receiver.abort_notified = notification == "all" or (
                notification == "some" and rank == 0
            )
            if not receiver.abort_notified:
                receiver.bootstrap_infos = None
            generation = mgr.register_deferred_abort_room(43)
            q.queue.join([dreq])
            with (
                patch.object(decode_mod, "prepare_abort"),
                patch.object(q.scheduler.request_retirer, "release"),
            ):
                q.pop_transferred()
                held = len(q._deferred_releases)
                observations.append((notification, held))
                expected.append((notification, int(notification in ("some", "all"))))
                held_by_rank = [None, None]
                dist.all_gather_object(held_by_rank, held)
                # Keep a broken implementation from deadlocking the test when
                # just one rank enters the release collective.
                if held_by_rank == [1, 1]:
                    mgr.note_abort_ack(43, 0, generation)
                    q.resolve_deferred_releases()
                observations.append(
                    (
                        notification + "_freed",
                        list(q.req_to_metadata_buffer_idx_allocator.freed),
                    )
                )
                expected.append((notification + "_freed", [1]))

        # Both ranks reach the same assertion even if the old code diverges.
        results = [None, None]
        dist.all_gather_object(results, observations)
        assert results == [expected, expected], results
    finally:
        dist.destroy_process_group()


def _run_quarantine_consensus(rank: int, rendezvous: str) -> None:
    """Attention TP 2, quarantine on. Rank 0 gets the drain ack at t=5; rank 1
    gets none before its deadline (t=30), so it quarantines the room. Both ranks
    hold it (rank 0 for its peer, not quarantined there) until rank 1's ack."""
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        mgr = _make_manager()
        q = _make_queue(timeout=30.0)
        q.enable_deferred_kv_quarantine = True
        dreq = _make_decode_req(42, 0, mgr)
        dreq.req.kv = SimpleNamespace(
            holds_kv=True, kv_allocated_len=40, cache_protected_len=16
        )
        generation = mgr.register_deferred_abort_room(42)
        with patch.object(decode_mod.time, "monotonic", return_value=0.0):
            q._defer_release(dreq)
        observations = []
        with (
            patch.object(decode_mod.time, "monotonic") as clock,
            patch.object(q.scheduler.request_retirer, "release"),
        ):
            for now in (5.0, 31.0, 100.0, 101.0):
                if now == (5.0 if rank == 0 else 101.0):
                    mgr.note_abort_ack(42, 0, generation)
                clock.return_value = now
                q.resolve_deferred_releases()
                observations.append(
                    (
                        now,
                        list(q.req_to_metadata_buffer_idx_allocator.freed),
                        sorted(q._quarantined_rooms),
                        q.num_quarantined_kv_pages(16),
                        len(q.idle_held_reqs()),
                    )
                )
                # Ranks whose holds diverge would not meet in the next release
                # collective: stop both and fail on the assertion below.
                freed_by_rank = [None, None]
                dist.all_gather_object(freed_by_rank, observations[-1][1])
                if freed_by_rank[0] != freed_by_rank[1]:
                    break

        def expected(r):
            rooms, pages = ([42], 2) if r == 1 else ([], 0)
            return [
                (5.0, [], [], 0, 1),
                (31.0, [], rooms, pages, 1),
                (100.0, [], rooms, pages, 1),
                (101.0, [0], [], 0, 0),
            ]

        results = [None, None]
        dist.all_gather_object(results, observations)
        assert results == [expected(0), expected(1)], results
    finally:
        dist.destroy_process_group()


def _make_pop_queue(mgr):
    """DecodeTransferQueue shell wired for pop_transferred's Failed branch."""
    q = _make_queue()
    q.enable_host_receive = False
    q.enable_deferred_kv_release = True
    q.tp_rank = 0
    q.scheduler = SimpleNamespace(
        request_retirer=release_only_retirer(q.tree_cache),
        enable_decode_hicache=False,
        enable_hisparse=False,
        output_streamer=SimpleNamespace(stream_output=lambda reqs, logprob: None),
        metrics_reporter=SimpleNamespace(enable_metrics=False),
    )
    q._poll_with_metadata_gate = lambda: [KVPoll.Failed] * len(q.queue)
    q._clean_hicache_prefetch_resources = lambda decode_req: None
    return q


def _make_failed_req(mgr, room, idx, abort_notified, notifiable=True):
    receiver = SimpleNamespace(
        kv_mgr=mgr,
        abort_notified=abort_notified,
        bootstrap_infos=[{"rank": 0}, {"rank": 1}],
        failure_exception=lambda: None,
        clear=lambda: None,
    )

    def ensure(force_arm=False):
        # A receiver that never published metadata has nobody to notify and
        # leaves abort_notified False, like the real ensure_abort_notified.
        receiver.force_arm_calls.append(force_arm)
        if notifiable:
            receiver.abort_notified = True

    receiver.force_arm_calls = []
    receiver.ensure_abort_notified = ensure
    return SimpleNamespace(
        req=FakeReq(
            bootstrap_room=room,
            rid=f"r{room}",
            return_logprob=False,
            cache_request_handle=None,
            kv=SimpleNamespace(
                holds_kv=True, holds_mamba=False, retraction_backup=None
            ),
        ),
        kv_receiver=receiver,
        metadata_buffer_index=idx,
        hicache_restore_status=None,
        host_staged=False,
        awaiting_publish=False,
        pending_metadata=None,
        is_rebootstrap=False,
    )


class TestFailedTransfersDeferOnEveryFailure(CustomTestCase):
    """A transfer that fails WITHOUT a decode-initiated abort (prefill fault,
    transport error) can still have sibling-rank writes in flight toward the
    request's pages; releasing at t=0 re-opens the reuse race the hold exists
    to prevent. pop_transferred must notify the prefill ranks and defer on
    every failure kind, not only when abort_notified is already set."""

    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)

    def _pop(self, q):
        released = []
        q.scheduler.request_retirer.release = lambda req, *, checkpoint: (
            released.append(req)
        )
        with patch.object(decode_mod, "prepare_abort"):
            q.pop_transferred()
        return released

    def test_non_abort_failure_notifies_and_defers(self):
        mgr = _make_manager()
        mgr.enable_deferred_decode_kv_release = True
        q = _make_pop_queue(mgr)
        entry = _make_failed_req(mgr, room=7, idx=3, abort_notified=False)
        q.queue.join([entry])

        released = self._pop(q)

        self.assertTrue(entry.kv_receiver.abort_notified)  # prefill was told
        # force_arm: the receiver may have failed mid-publish (init_time None),
        # and this deferral only drains via acks if the tracker armed.
        self.assertEqual(entry.kv_receiver.force_arm_calls, [True])
        self.assertEqual(released, [])
        self.assertEqual(len(q._deferred_releases), 1)
        # Metadata slot stays owned by the hold until resolve time.
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [])
        self.assertEqual(list(q.queue.items()), [])

    def test_unnotifiable_failure_releases_immediately(self):
        # Metadata never published: no prefill holds this destination, so no
        # write can be in flight and holding would waste a full timeout.
        mgr = _make_manager()
        mgr.enable_deferred_decode_kv_release = True
        q = _make_pop_queue(mgr)
        entry = _make_failed_req(
            mgr, room=8, idx=4, abort_notified=False, notifiable=False
        )
        q.queue.join([entry])

        released = self._pop(q)

        self.assertEqual(released, [entry.req])
        self.assertEqual(list(q._deferred_releases.items()), [])
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [4])

    def test_failure_before_deferred_publish_releases_immediately(self):
        # A request can join the transfer queue before its destination is sent;
        # an abort in that window leaves nothing for prefill to drain.
        mgr = _make_manager()
        mgr.enable_deferred_decode_kv_release = True
        q = _make_pop_queue(mgr)
        entry = _make_failed_req(mgr, room=10, idx=6, abort_notified=False)
        entry.awaiting_publish = True
        q.queue.join([entry])
        # Under prefill_complete, clear() of a failed receiver that decode did not
        # abort notifies prefill and arms drain tracking no ACK will resolve.
        entry.kv_receiver.clear = lambda: mgr.register_deferred_abort_room(10)

        released = self._pop(q)

        self.assertEqual(released, [entry.req])
        self.assertEqual(list(q._deferred_releases.items()), [])
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [6])
        self.assertNotIn(10, mgr._deferred_abort_ack_tracker)

    def test_held_destination_is_sent_only_by_queued_requests(self):
        # Without the deferred publish, overlap holds a destination until the
        # forward in flight at allocation is done. A request that fails meanwhile
        # never sends it and is released at once; one that already sent it is
        # deferred and awaits its drain acks.
        mgr = _make_manager()
        mgr.enable_deferred_decode_kv_release = True
        q = _make_pop_queue(mgr)
        ready = SimpleNamespace(query=lambda: True)
        held = _make_failed_req(mgr, room=7, idx=3, abort_notified=False)
        held.pending_metadata = (ready, ("held",), {})
        sent = _make_failed_req(mgr, room=8, idx=4, abort_notified=False)
        queued = _make_failed_req(mgr, room=9, idx=5, abort_notified=False)
        queued.pending_metadata = (ready, ("queued",), {})
        for entry in (held, sent, queued):
            entry.kv_receiver.send_metadata = MagicMock()
        held_receiver = held.kv_receiver  # the release path nulls entry.kv_receiver
        q.queue.join([held, sent, queued])
        q._poll_with_metadata_gate = lambda: [
            KVPoll.Failed,
            KVPoll.Failed,
            KVPoll.WaitingForInput,
        ]

        released = self._pop(q)

        held_receiver.send_metadata.assert_not_called()
        queued.kv_receiver.send_metadata.assert_called_once_with("queued")
        self.assertIsNone(queued.pending_metadata)
        self.assertEqual(list(q.queue.items()), [queued])
        self.assertEqual(released, [held.req])
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [3])
        required_acks = {
            entry.req.bootstrap_room: acks
            for entry, _, _, _, acks in q._deferred_releases.items()
        }
        self.assertEqual(required_acks, {8: 2})

    def test_failed_held_destination_respects_delayed_conclusion(self):
        # Defensive coverage: PP currently disables overlap, so it does not
        # create held metadata, but a delayed conclusion must still respect it.
        mgr = _make_manager()
        q = _make_pop_queue(mgr)
        released = []
        q.scheduler.request_retirer.release = lambda req, *, checkpoint: (
            released.append(req)
        )
        ready = SimpleNamespace(query=lambda: True)
        concluded = _make_failed_req(mgr, room=7, idx=3, abort_notified=False)
        concluded.awaiting_publish = True
        # An abort before send_metadata has no generation that prefill can ack.
        aborted = _make_failed_req(mgr, room=8, idx=4, abort_notified=True)
        aborted.pending_metadata = (ready, ("aborted",), {})
        queued = _make_failed_req(mgr, room=9, idx=5, abort_notified=False)
        queued.pending_metadata = (ready, ("queued",), {})
        for entry in (aborted, queued):
            entry.kv_receiver.send_metadata = MagicMock()
        aborted_receiver = aborted.kv_receiver
        pending = aborted.pending_metadata
        q.queue.join([concluded, aborted, queued])
        q._poll_with_metadata_gate = lambda: [
            KVPoll.Failed,
            KVPoll.Failed,
            KVPoll.WaitingForInput,
        ]

        with patch.object(decode_mod, "prepare_abort"):
            q.pop_transferred_with_outcomes({concluded.req.rid: True})

        self.assertEqual(list(q.queue.items()), [aborted, queued])
        self.assertEqual(released, [concluded.req])
        aborted_receiver.send_metadata.assert_not_called()
        self.assertIs(aborted.pending_metadata, pending)
        queued.kv_receiver.send_metadata.assert_called_once_with("queued")
        self.assertIsNone(queued.pending_metadata)

        # PP now agrees to release the abort. Its unsent destination needs no
        # drain acknowledgements, even though the receiver already sent ABORT.
        q._poll_with_metadata_gate = lambda: [KVPoll.Failed, KVPoll.WaitingForInput]
        with patch.object(decode_mod, "prepare_abort"):
            q.pop_transferred_with_outcomes({aborted.req.rid: True})

        self.assertEqual(released, [concluded.req, aborted.req])
        self.assertEqual(list(q.queue.items()), [queued])
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [3, 4])
        self.assertEqual(list(q._deferred_releases.items()), [])
        self.assertEqual(mgr._deferred_abort_ack_tracker, {})
        aborted_receiver.send_metadata.assert_not_called()
        queued.kv_receiver.send_metadata.assert_called_once_with("queued")

    def test_backend_optout_keeps_immediate_release_and_sends_no_abort(self):
        mgr = _make_manager()
        mgr.enable_deferred_decode_kv_release = False
        q = _make_pop_queue(mgr)
        entry = _make_failed_req(mgr, room=9, idx=5, abort_notified=False)
        receiver = entry.kv_receiver  # the release path nulls entry.kv_receiver
        q.queue.join([entry])

        released = self._pop(q)

        self.assertFalse(receiver.abort_notified)
        self.assertEqual(released, [entry.req])
        self.assertEqual(list(q._deferred_releases.items()), [])


class _WaitingReceiver(CommonKVReceiver):
    """Real failure and ABORT paths; the transport itself reports no failure."""

    def poll(self):
        return KVPoll.WaitingForInput


class TestInjectedFailureTakesTheDeferredRelease(CustomTestCase):
    """The EVERY injector must fail a room only once its destination is sent to
    prefill. Failed earlier, no prefill write can be in flight, so the pages are
    freed at once and the deferred release and its quarantine never run."""

    ROOM = 700

    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)
        self.injector = disagg_utils._RequestFailureInjector()
        for patcher in (
            patch.object(disagg_utils, "_request_failure_injector", self.injector),
            patch.dict(
                "os.environ",
                {
                    "SGLANG_TEST_DISAGG_FAILURE_EVERY": "1",
                    "SGLANG_TEST_DISAGG_FAILURE_MAX": "1",
                    "SGLANG_TEST_DISAGG_FAILURE_GATE_FILE": "",
                    "SGLANG_TEST_DISAGG_ABORT_ACK_DELAY_S": "15",
                },
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _queue(self, quarantine):
        mgr = _make_manager()
        q = _make_pop_queue(mgr)
        del q._poll_with_metadata_gate  # the real poll, through the injector
        # Shorter than the 15 s ack hold, so the hold outlives the deadline.
        q.deferred_kv_release_timeout = 5.0
        q.enable_deferred_kv_quarantine = quarantine
        q.scheduler.metrics_reporter.enable_metrics = True
        q.scheduler.metrics_collector = MagicMock()
        self.released = []
        q.scheduler.request_retirer.release = lambda req, *, checkpoint: (
            self.released.append(req.rid)
        )
        return mgr, q

    def _entry(self, mgr, published):
        entry = _make_failed_req(mgr, room=self.ROOM, idx=3, abort_notified=False)
        entry.kv_receiver.poll = lambda: KVPoll.WaitingForInput
        entry.kv_receiver.send_metadata = MagicMock()
        entry.kv_receiver.bootstrap_addr = PREFILL_ADDR
        if not published:
            ready = SimpleNamespace(query=lambda: True)
            entry.pending_metadata = (ready, ("dst",), {})
        return entry

    def _pop_at(self, q, now):
        with (
            patch.object(decode_mod.time, "monotonic", return_value=now),
            patch.object(decode_mod, "prepare_abort"),
        ):
            q.pop_transferred()

    def _resolve_at(self, q, now):
        with patch.object(decode_mod.time, "monotonic", return_value=now):
            q.resolve_deferred_releases()

    def _fail_after_publish(self, quarantine):
        mgr, q = self._queue(quarantine)
        entry = self._entry(mgr, published=False)
        receiver = entry.kv_receiver
        q.queue.join([entry])

        with self.assertLogs(disagg_utils.logger, level="WARNING") as logs:
            self._pop_at(q, 100.0)
            # Decided, but its destination was not sent yet: the real poll
            # stands and the destination goes out.
            self.assertEqual(self.released, [])
            self.assertEqual(list(q.queue.items()), [entry])
            receiver.send_metadata.assert_called_once_with("dst")
            self.assertEqual(self.injector.failed_at, {})

            self._pop_at(q, 101.0)
        self.assertEqual(self.injector.failed_at, {self.ROOM: 101.0})
        self.assertEqual(receiver.force_arm_calls, [True])
        self.assertEqual(len(q._deferred_releases), 1)
        self.assertEqual(self.released, [])
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [])
        decided, injected = [line for line in logs.output if "room=700 " in line]
        self.assertIn("SGLANG_TEST_DISAGG_FAILURE_EVERY decided room=700 ", decided)
        self.assertRegex(
            injected,
            r"injected KVPoll.Failed room=700 pid=\d+ n=1/1 seen=1 published=1$",
        )

        # Prefill drains and acks at once (the receiver armed the room when it
        # sent the ABORT); the injected ack hold keeps it unseen for 15 s.
        generation = mgr.register_deferred_abort_room(self.ROOM)
        for prefill_rank in (0, 1):
            mgr.note_abort_ack(self.ROOM, prefill_rank, generation)
        self._resolve_at(q, 103.0)
        self.assertEqual(len(q._deferred_releases), 1)
        self.assertEqual(q._quarantined_rooms, set())
        return q

    def test_quarantine_holds_the_injected_failure_until_the_ack_counts(self):
        q = self._fail_after_publish(quarantine=True)

        with self.assertLogs(decode_mod.logger, level="WARNING") as logs:
            self._resolve_at(q, 107.0)  # past the deadline, ack still held
        self.assertEqual(q._quarantined_rooms, {self.ROOM})
        self.assertIn("quarantined until the ack arrives", logs.output[-1])
        self.assertEqual(len(q._deferred_releases), 1)
        self.assertEqual(self.released, [])

        self._resolve_at(q, 116.0)  # 15 s after the failure
        self.assertEqual(self.released, ["r700"])
        self.assertEqual(q._quarantined_rooms, set())
        self.assertEqual(list(q._deferred_releases.items()), [])
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.freed, [3])
        q.scheduler.metrics_collector.observe_decode_deferred_kv_release.assert_called_once_with(
            duration_seconds=15.0, outcome="drained"
        )

    def test_without_quarantine_the_injected_failure_times_out(self):
        q = self._fail_after_publish(quarantine=False)

        with self.assertLogs(decode_mod.logger, level="WARNING") as logs:
            self._resolve_at(q, 107.0)  # past the deadline, ack still held
        self.assertIn("releasing anyway", logs.output[-1])
        self.assertEqual(self.released, ["r700"])
        self.assertEqual(list(q._deferred_releases.items()), [])
        q.scheduler.metrics_collector.observe_decode_deferred_kv_release.assert_called_once_with(
            duration_seconds=6.0, outcome="timeout"
        )

    def test_inline_published_room_fails_at_its_first_poll(self):
        mgr, q = self._queue(quarantine=True)
        entry = self._entry(mgr, published=True)
        q.queue.join([entry])

        with self.assertLogs(disagg_utils.logger, level="WARNING") as logs:
            self._pop_at(q, 100.0)

        self.assertEqual(self.injector.failed_at, {self.ROOM: 100.0})
        self.assertEqual(len(q._deferred_releases), 1)
        self.assertEqual(self.released, [])
        entry.kv_receiver.send_metadata.assert_not_called()
        self.assertRegex(
            logs.output[-1],
            r"injected KVPoll.Failed room=(\S+) pid=(\d+)( n=\d+/\d+ seen=(\d+))?",
        )

    def _real_receiver(self, mgr):
        mgr.defer_decode_allocation = True  # prefill_complete
        mgr.request_status = {self.ROOM: KVPoll.WaitingForInput}
        mgr.required_prefill_response_num_table = {}
        mgr.prefill_response_tracker = {}
        mgr.addr_to_rooms_tracker = {PREFILL_ADDR: {self.ROOM}}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.local_ip, mgr.rank_port = "10.0.0.1", 5000
        receiver = _WaitingReceiver.__new__(_WaitingReceiver)
        receiver.kv_mgr = mgr
        receiver.bootstrap_room = self.ROOM
        receiver.bootstrap_addr = PREFILL_ADDR
        receiver.bootstrap_infos = [
            {"rank_ip": "10.0.0.2", "rank_port": 6000 + rank} for rank in range(2)
        ]
        receiver.init_time = None  # send_metadata sets it
        receiver.abort_notified = False
        receiver.conclude_state = None
        receiver._abort_generation = None
        receiver._owns_bootstrap_room = True
        receiver.handed_off = False
        receiver._lifecycle_lock = threading.Lock()
        receiver.sent = []

        def connect(info):
            # One socket per prefill rank, recording where each send went.
            sock = SimpleNamespace(
                send_multipart=lambda frames: receiver.sent.append(
                    (
                        info["rank_port"],
                        self.ROOM in mgr._deferred_abort_ack_tracker,
                        frames,
                    )
                )
            )
            return sock, threading.Lock()

        receiver._connect_to_bootstrap_server = connect
        return receiver

    def test_deferred_publish_room_fails_only_after_its_publish(self):
        # A deferred publish queues the room with awaiting_publish set and no
        # pending_metadata, so awaiting_publish alone must hold the injection back.
        mgr, q = self._queue(quarantine=True)
        entry = _make_failed_req(mgr, room=self.ROOM, idx=3, abort_notified=False)
        receiver = entry.kv_receiver = self._real_receiver(mgr)
        entry.awaiting_publish = True
        q.queue.join([entry])

        with self.assertLogs(disagg_utils.logger, level="WARNING") as logs:
            self._pop_at(q, 100.0)
        self.assertEqual(list(self.injector.failed), [self.ROOM])
        self.assertEqual(self.injector.failed_at, {})
        self.assertFalse([line for line in logs.output if "injected" in line])
        self.assertEqual(list(q.queue.items()), [entry])
        self.assertEqual(self.released, [])
        self.assertEqual(receiver.sent, [])

        # What publish_pending_destinations leaves behind.
        entry.awaiting_publish = False
        receiver.init_time = 100.5
        with self.assertLogs(disagg_utils.logger, level="WARNING") as logs:
            self._pop_at(q, 101.0)
        self.assertEqual(self.injector.failed_at, {self.ROOM: 101.0})
        self.assertRegex(
            logs.output[-1], r"injected KVPoll.Failed room=700 .* published=1$"
        )
        self.assertEqual(list(q.queue.items()), [])
        self.assertEqual(self.released, [])
        [(held, _, _, _, required_acks)] = q._deferred_releases.items()
        self.assertIs(held, entry)
        self.assertEqual(required_acks, 2)
        # One ABORT to each prefill rank, sent after the ack tracker armed the
        # generation it carries.
        generation = mgr._deferred_abort_ack_tracker[self.ROOM].generation
        self.assertEqual(generation, 1)
        abort = AbortNotification(
            room=self.ROOM,
            decode_ip="10.0.0.1",
            decode_port=5000,
            generation=generation,
        ).to_zmq()
        self.assertEqual(receiver.sent, [(6000, True, abort), (6001, True, abort)])


PAGE = 4


class _LateWriteLines(logging.Handler):
    """The decode hook's SGLANG_TEST_DISAGG_LATE_WRITE lines, pid dropped (raw:
    as logged)."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.lines = []
        self.raw = []

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("SGLANG_TEST_DISAGG_LATE_WRITE "):
            self.raw.append(message)
            self.lines.append(re.sub(r" pid=\d+", "", message.split(" ", 1)[1]))


class TestLateWriteDecodeContentCheck(CustomTestCase):
    """The decode side of the prefill late write: hash an injected room's pages
    when its deadline passes, again at its drain release (quarantine), and once
    DELAY + 5 s after the abort, split into pages still free and reallocated."""

    ENV = {
        "SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE": "1",
        "SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT": "0.2",
        "SGLANG_TEST_DISAGG_LATE_WRITE_DELAY_S": "15",
    }

    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)
        self.injector = disagg_utils._RequestFailureInjector()
        injector = patch.object(
            disagg_utils, "_request_failure_injector", self.injector
        )
        injector.start()
        self.addCleanup(injector.stop)
        self.log = _LateWriteLines()
        decode_mod.logger.addHandler(self.log)
        self.addCleanup(decode_mod.logger.removeHandler, self.log)
        self.mgr = _make_manager()

    def _queue(self, quarantine, late_write=True, num_pages=8, tp_rank=0):
        """The real DecodeTransferQueue.__init__ from the environment, over CPU KV
        buffers registered as decode does (two target layers, then the draft's)
        and the real paged allocator with need_sort on, as on decode."""
        self.alloc = PagedTokenToKVPoolAllocator(
            num_pages * PAGE, PAGE, torch.uint8, "cpu", kvcache=None, need_sort=True
        )
        rows = (num_pages + 1) * PAGE
        target = SimpleNamespace(
            kv_buffer=[torch.zeros(rows, 1, 6, dtype=torch.uint8) for _ in range(2)]
        )
        draft = SimpleNamespace(kv_buffer=[torch.zeros(rows, 1, 6, dtype=torch.uint8)])
        self.buffers = target.kv_buffer + draft.kv_buffer
        kv_args = SimpleNamespace(
            kv_data_ptrs=[t.data_ptr() for t in self.buffers],
            kv_item_lens=[t[0].nbytes * PAGE for t in self.buffers],
        )
        self.req_to_token = torch.zeros(4, num_pages * PAGE, dtype=torch.int32)
        self.released = []

        def release(req, *, checkpoint):
            self.alloc.free(self.req_to_token[req.kv.req_pool_idx, : req.kv.n])
            self.released.append(req.rid)

        scheduler = SimpleNamespace(
            spec_algorithm=None,
            request_retirer=SimpleNamespace(release=release),
            metrics_reporter=SimpleNamespace(enable_metrics=True),
            metrics_collector=MagicMock(),
            token_to_kv_pool_allocator=self.alloc,
            req_to_token_pool=SimpleNamespace(req_to_token=self.req_to_token),
            disagg_decode_prealloc_queue=SimpleNamespace(
                kv_manager=SimpleNamespace(kv_args=kv_args),
                token_to_kv_pool=target,
                draft_token_to_kv_pool=draft,
            ),
        )
        metadata_buffers = SimpleNamespace(clear_slot=lambda idx: None)
        env = dict(self.ENV)
        env["SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_QUARANTINE"] = str(
            int(quarantine)
        )
        parallel = SimpleNamespace(
            attn_tp_group=SimpleNamespace(cpu_group=dist.group.WORLD), tp_rank=tp_rank
        )
        disagg = SimpleNamespace(disaggregation_decode_host_receive_threshold=1.0)
        with (
            patch.dict(os.environ, env),
            patch.object(decode_mod, "get_parallel", return_value=parallel),
            patch.object(decode_mod, "get_disagg", return_value=disagg),
        ):
            if not late_write:
                del os.environ["SGLANG_TEST_DISAGG_LATE_WRITE_DELAY_S"]
            self.q = DecodeTransferQueue(
                _FakeIdxAllocator(), metadata_buffers, scheduler, MagicMock()
            )
        return self.q

    def _hold(
        self,
        room,
        slot,
        num_tokens,
        injected=True,
        at=100.0,
        order=None,
        prefix_match=None,
    ):
        """A request holding allocator pages, published to prefill (pages in
        `order`, if given; those past `prefix_match`'s decode prefix), then
        aborted (and, if injected, failed by the EVERY injector) at `at`."""
        loc = self.alloc.alloc(num_tokens)
        if order is not None:
            loc = loc.view(-1, PAGE)[order].reshape(-1)
        self.req_to_token[slot, :num_tokens] = loc
        dreq = _make_decode_req(room, slot, self.mgr)
        dreq.prefix_match = prefix_match
        dreq.req.origin_input_ids = [0] * num_tokens
        dreq.req.output_ids = []
        dreq.req.kv = SimpleNamespace(req_pool_idx=slot, n=num_tokens)
        if injected:
            self.injector.failed_at[room] = at
        generation = self.mgr.register_deferred_abort_room(room)
        with patch.object(decode_mod.time, "monotonic", return_value=at):
            self.q._defer_release(dreq)
        return (loc[::PAGE] // PAGE).tolist(), generation

    def _resolve_at(self, now):
        with patch.object(decode_mod.time, "monotonic", return_value=now):
            self.q.resolve_deferred_releases()

    def _late_write(self, buffer, pages):
        """Prefill's late write: other bytes at ptr + page * item_len (the page's
        last byte here)."""
        flat, item_len = buffer.view(-1), buffer[0].nbytes * PAGE
        for page in pages:
            flat[(page + 1) * item_len - 1] = 0xA5

    def test_off_by_default_hashes_nothing_and_releases_as_before(self):
        for quarantine in (False, True):
            with (
                self.subTest(quarantine=quarantine),
                patch.object(DecodeTransferQueue, "_late_write_hashes") as hashes,
            ):
                self._queue(quarantine, late_write=False)
                self.assertIsNone(self.q._late_write_rooms)
                pages, generation = self._hold(room=600, slot=1, num_tokens=3 * PAGE)
                self._resolve_at(100.5)
                self._late_write(self.buffers[-1], pages)
                self.mgr.note_abort_ack(600, 0, generation)
                for now in (115.5, 120.0, 121.0):
                    self._resolve_at(now)
                hashes.assert_not_called()
                self.assertIsNone(self.q._late_write_rooms)
                self.assertEqual(self.log.lines, [])
                self.assertEqual(self.released, ["600"])
                self.assertEqual(
                    sorted(self.alloc.get_all_free_pages().tolist()), list(range(1, 9))
                )
                self.q.scheduler.metrics_collector.observe_decode_deferred_kv_release.assert_called_once_with(
                    duration_seconds=15.5 if quarantine else 0.5,
                    outcome="drained" if quarantine else "timeout",
                )

    def test_quarantine_sees_the_write_while_held_and_nothing_after(self):
        self._queue(quarantine=True)
        pages, generation = self._hold(room=601, slot=1, num_tokens=3 * PAGE)
        self._resolve_at(100.5)  # past the 0.2 s deadline: quarantined
        self.assertEqual(
            self.log.lines,
            [
                "d_snapshot room=601 arm=quarantine pages=3 buffers=0,2/3 since_abort=0.50"
            ],
        )
        # Prefill writes the draft layer, the last registered buffer, then acks.
        self._late_write(self.buffers[-1], pages)
        self.mgr.note_abort_ack(601, 0, generation)
        self._resolve_at(115.5)
        self.assertEqual(self.released, ["601"])
        self.assertEqual(
            self.log.lines[1:],
            ["d_release room=601 changed_while_held=3/3 since_abort=15.50"],
        )
        self._resolve_at(119.5)  # before abort + DELAY + 5 s
        self.assertEqual(len(self.log.lines), 2)
        self._resolve_at(120.0)
        self._resolve_at(121.0)
        self.assertEqual(
            self.log.lines[2:],
            [
                "d_check room=601 arm=quarantine changed_while_held=3/3 free=3 "
                "changed_free=0/3 reallocated=0 since_abort=20.00"
            ],
        )
        self.assertEqual(self.q._late_write_rooms, {})

    def test_timeout_release_sees_the_write_on_freed_pages(self):
        self._queue(quarantine=False)
        pages, _ = self._hold(room=602, slot=1, num_tokens=4 * PAGE)
        self._resolve_at(100.5)  # past the deadline, no ack: released anyway
        self.assertEqual(self.released, ["602"])
        self.assertEqual(
            self.log.lines,
            ["d_snapshot room=602 arm=timeout pages=4 buffers=0,2/3 since_abort=0.50"],
        )
        # A new request takes the rest of the free list; the next one runs short,
        # merges the freed pages back in sorted, and takes the lowest of them.
        self.alloc.alloc(4 * PAGE)
        [reused] = (self.alloc.alloc(PAGE)[::PAGE] // PAGE).tolist()
        self.assertEqual(reused, min(pages))
        self._late_write(self.buffers[0], pages)  # the first registered buffer
        self._resolve_at(119.5)
        self.assertEqual(len(self.log.lines), 1)
        self._resolve_at(120.0)
        self.assertEqual(
            self.log.lines[1:],
            [
                "d_check room=602 arm=timeout changed_while_held=na free=3 "
                "changed_free=3/3 reallocated=1 since_abort=20.00"
            ],
        )

    def test_only_rooms_the_injector_failed_are_hooked(self):
        self._queue(quarantine=False)
        self._hold(room=603, slot=1, num_tokens=PAGE)
        self._hold(room=604, slot=2, num_tokens=PAGE, injected=False)
        self._resolve_at(100.5)
        self.assertEqual(sorted(self.released), ["603", "604"])
        self.assertEqual(list(self.q._late_write_rooms), [603])
        self._resolve_at(120.0)
        self.assertEqual(
            [line.split(" since_abort")[0] for line in self.log.lines],
            [
                "d_snapshot room=603 arm=timeout pages=1 buffers=0,2/3",
                "d_check room=603 arm=timeout changed_while_held=na free=1 "
                "changed_free=0/1 reallocated=0",
            ],
        )

    def test_release_hook_failure_still_releases_every_room(self):
        """A raising release hook (e.g. the hashing fails) is logged; both rooms
        that leave the hold in the same call are still released and observed."""
        for quarantine in (True, False):
            with (
                self.subTest(quarantine=quarantine),
                patch.object(
                    DecodeTransferQueue,
                    "_late_write_release",
                    side_effect=RuntimeError("hashing failed"),
                ) as hook,
            ):
                self.log.lines.clear()
                self._queue(quarantine)
                _, first_generation = self._hold(room=620, slot=1, num_tokens=2 * PAGE)
                _, second_generation = self._hold(room=621, slot=2, num_tokens=PAGE)
                self._resolve_at(100.5)
                if quarantine:
                    self.assertEqual(self.released, [])
                    self.mgr.note_abort_ack(620, 0, first_generation)
                    self.mgr.note_abort_ack(621, 0, second_generation)
                    self._resolve_at(115.5)
                self.assertEqual(hook.call_count, 2)
                self.assertEqual(self.released, ["620", "621"])
                self.assertEqual(
                    sorted(self.alloc.get_all_free_pages().tolist()), list(range(1, 9))
                )
                self.assertEqual(list(self.q._deferred_releases.items()), [])
                self.assertEqual(self.q._quarantined_rooms, set())
                self.assertEqual(
                    self.q.scheduler.metrics_collector.observe_decode_deferred_kv_release.call_args_list,
                    [
                        call(
                            duration_seconds=15.5 if quarantine else 0.5,
                            outcome="drained" if quarantine else "timeout",
                        )
                    ]
                    * 2,
                )
                self.assertEqual(
                    [line for line in self.log.lines if " hook failed " in line],
                    [
                        "release hook failed for room 620",
                        "release hook failed for room 621",
                    ],
                )

    def test_snapshot_hook_failure_still_quarantines_until_the_ack(self):
        self._queue(quarantine=True)
        _, generation = self._hold(room=622, slot=1, num_tokens=2 * PAGE)
        with patch.object(
            DecodeTransferQueue,
            "_late_write_snapshot",
            side_effect=RuntimeError("hashing failed"),
        ) as hook:
            self._resolve_at(100.5)  # past the deadline: quarantined, must not raise
        hook.assert_called_once()
        self.assertEqual(self.log.lines, ["snapshot hook failed for room 622"])
        self.assertEqual(self.q._quarantined_rooms, {622})
        self.assertEqual(len(self.q._deferred_releases), 1)
        self.assertEqual(self.released, [])
        self._resolve_at(110.0)  # still no ack: still held
        self.assertEqual(self.released, [])
        self.mgr.note_abort_ack(622, 0, generation)
        self._resolve_at(115.5)
        self.assertEqual(self.released, ["622"])
        self.assertEqual(
            sorted(self.alloc.get_all_free_pages().tolist()), list(range(1, 9))
        )
        self.assertEqual(self.q._quarantined_rooms, set())
        self.assertEqual(list(self.q._deferred_releases.items()), [])
        self.q.scheduler.metrics_collector.observe_decode_deferred_kv_release.assert_called_once_with(
            duration_seconds=15.5, outcome="drained"
        )
        self.assertEqual(len(self.log.lines), 1)

    def test_check_hook_failure_still_releases_the_rooms_due(self):
        """A raising d_check (the hashing fails) or an allocator without a page
        free list does not leave resolve_deferred_releases: a room due in the
        same call is still reduced and released. Neither writes a d_check
        page-id record."""
        for case in ("hashing_fails", "no_free_list"):
            with self.subTest(case=case):
                self.log.lines.clear()
                path = self._pages_queue(quarantine=False)
                pages, _ = self._hold(room=630, slot=1, num_tokens=2 * PAGE)
                self._resolve_at(100.5)  # timeout arm: released, checked at 120
                self._hold(room=631, slot=2, num_tokens=PAGE, injected=False, at=120.0)
                if case == "hashing_fails":
                    fail = patch.object(
                        DecodeTransferQueue,
                        "_late_write_hashes",
                        side_effect=RuntimeError("hashing failed"),
                    )
                else:
                    fail = patch.object(
                        self.alloc, "get_all_free_pages", return_value=None
                    )
                with (
                    fail,
                    patch.object(
                        decode_mod,
                        "all_reduce_flags",
                        wraps=decode_mod.all_reduce_flags,
                    ) as reduce,
                ):
                    self._resolve_at(121.0)  # 630's check is due, 631 times out
                reduce.assert_called_once()
                self.assertEqual(reduce.call_args.kwargs["flags"], [True])
                self.assertEqual(self.released, ["630", "631"])
                self.assertEqual(self.q._late_write_rooms, {})
                self.assertEqual(
                    self.log.lines,
                    [
                        self._pages_line(630, "d_snapshot", pages, path),
                        "d_snapshot room=630 arm=timeout pages=2 buffers=0,2/3 "
                        "since_abort=0.50",
                    ]
                    + (
                        ["check hook failed"]
                        if case == "hashing_fails"
                        else [
                            "d_check room=630 arm=timeout changed_while_held=na "
                            "free=na since_abort=21.00"
                        ]
                    ),
                )
                with open(path) as f:
                    self.assertEqual(
                        [json.loads(line)["ev"] for line in f], ["d_snapshot"]
                    )

    def test_snapshot_hook_failure_keeps_the_rooms_flag(self):
        """The room whose snapshot failed still adds its (not ready) flag, so a
        ready room after it in the same call is paired with its own flag."""
        self._queue(quarantine=True)
        self._hold(room=623, slot=1, num_tokens=2 * PAGE)
        _, generation = self._hold(room=624, slot=2, num_tokens=PAGE)
        self.mgr.note_abort_ack(624, 0, generation)
        with (
            patch.object(
                DecodeTransferQueue,
                "_late_write_snapshot",
                side_effect=RuntimeError("hashing failed"),
            ),
            patch.object(
                decode_mod, "all_reduce_flags", wraps=decode_mod.all_reduce_flags
            ) as reduce,
        ):
            self._resolve_at(100.5)  # 623 quarantined (snapshot fails), 624 drained
        self.assertEqual(reduce.call_args.kwargs["flags"], [False, True])
        self.assertEqual(self.released, ["624"])
        self.assertEqual(self.q._quarantined_rooms, {623})
        self.assertEqual(
            [entry[0].req.bootstrap_room for entry in self.q._deferred_releases.items()],
            [623],
        )
        self.assertEqual(self.log.lines, ["snapshot hook failed for room 623"])

    def test_release_hook_hashes_the_pages_before_they_are_freed(self):
        """The release hook reads the room's pages before _do_release frees them:
        a release that hands the pages to a new owner (other bytes) shows up at
        d_check, not at d_release."""
        self._queue(quarantine=True)
        pages, generation = self._hold(room=625, slot=1, num_tokens=3 * PAGE)
        release = self.q.scheduler.request_retirer.release

        def release_and_reuse(req, *, checkpoint):
            release(req, checkpoint=checkpoint)
            for buffer in self.buffers:
                for page in pages:
                    buffer[page * PAGE : (page + 1) * PAGE] = 0x5A

        self.q.scheduler.request_retirer.release = release_and_reuse
        self._resolve_at(100.5)  # quarantined: d_snapshot
        self.mgr.note_abort_ack(625, 0, generation)
        self._resolve_at(115.5)  # nothing written while held
        self.assertEqual(self.released, ["625"])
        self.assertEqual(
            self.log.lines[1:],
            ["d_release room=625 changed_while_held=0/3 since_abort=15.50"],
        )
        self._resolve_at(120.0)
        self.assertEqual(
            self.log.lines[2:],
            [
                "d_check room=625 arm=quarantine changed_while_held=0/3 free=3 "
                "changed_free=3/3 reallocated=0 since_abort=20.00"
            ],
        )

    def test_snapshot_hashes_only_the_pages_past_the_decode_prefix(self):
        """D publishes to prefill only the pages past the decode prefix (L1 +
        L2 + L3 hits): writes to the prefix pages are not counted."""
        self._queue(quarantine=True)
        prefix = DecodePrefixMatch(
            prefix_indices=torch.zeros(PAGE, dtype=torch.int64),
            l2_host_hit_length=PAGE,
            l3_storage_hit_length=PAGE,
            last_device_node=None,
        )
        pages, generation = self._hold(
            room=626, slot=1, num_tokens=5 * PAGE, prefix_match=prefix
        )
        self._resolve_at(100.5)
        # All three prefix pages (L1, L2, L3) change; prefill writes the last
        # published page.
        self._late_write(self.buffers[0], [pages[0], pages[1], pages[2], pages[4]])
        self.mgr.note_abort_ack(626, 0, generation)
        self._resolve_at(115.5)
        self.assertEqual(
            self.log.lines,
            [
                "d_snapshot room=626 arm=quarantine pages=2 buffers=0,2/3 since_abort=0.50",
                "d_release room=626 changed_while_held=1/2 since_abort=15.50",
            ],
        )

    def _pages_queue(self, quarantine, pages_dir=None, tp_rank=0):
        """_queue with the pages dir switch set (to a new directory by default);
        returns the file the hook appends to."""
        if pages_dir is None:
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            pages_dir = tmp.name
        with envs.SGLANG_TEST_DISAGG_LATE_WRITE_PAGES_DIR.override(pages_dir):
            self._queue(quarantine, tp_rank=tp_rank)
        return os.path.join(pages_dir, f"d-pages-{os.getpid()}.jsonl")

    def _pages_line(self, room, ev, pages, file):
        ids = ",".join(map(str, sorted(pages))).encode()
        sha = hashlib.blake2b(ids, digest_size=8).hexdigest()
        return f"d_pages room={room} ev={ev} n={len(pages)} sha={sha} file={file}"

    def _pages_records(self, path, t0, t1):
        """The file's JSON lines, each t_wall checked against [t0, t1] and dropped,
        and each page list checked against pages (_assert_page_split)."""
        with open(path) as f:
            records = [json.loads(line) for line in f]
        for record in records:
            self.assertTrue(t0 <= record.pop("t_wall") <= t1)
            self._assert_page_split(record)
        return records

    def _assert_page_split(self, record):
        """d_check puts every page in exactly one of its three lists; d_release's
        changed_while_held is a sub-list of pages, in pages' order."""
        pages = record["pages"]
        if record["ev"] == "d_check":
            split = (
                record["changed_free"]
                + record["unchanged_free"]
                + record["reallocated"]
            )
            self.assertEqual(sorted(split), sorted(pages))
        elif record["ev"] == "d_release":
            held = record["changed_while_held"]
            self.assertEqual(held, [p for p in pages if p in held])

    def _pages_record(self, ev, room, arm, pages, t_mono, rank=0, **ids):
        """One expected JSON line (no t_wall), for a room aborted at 100.0."""
        return dict(
            ev=ev,
            room=room,
            pid=os.getpid(),
            rank=rank,
            t_mono=t_mono,
            since_abort=t_mono - 100.0,
            arm=arm,
            pages=pages,
            **ids,
        )

    def test_pages_off_writes_no_file_and_keeps_the_lines(self):
        """Pages dir unset or empty with the hook on, or set with the hook off: no
        d_pages line, no file, and the hook's lines as without the switch."""
        self.addCleanup(os.chdir, os.getcwd())
        name = envs.SGLANG_TEST_DISAGG_LATE_WRITE_PAGES_DIR.name
        hooked = [
            "d_snapshot room=601 arm=quarantine pages=3 buffers=0,2/3 since_abort=0.50",
            "d_release room=601 changed_while_held=3/3 since_abort=15.50",
            "d_check room=601 arm=quarantine changed_while_held=3/3 free=3 "
            "changed_free=0/3 reallocated=0 since_abort=20.00",
        ]
        for pages_dir, late_write, lines in (
            (None, True, hooked),
            ("", True, hooked),
            (".", False, []),
        ):
            with (
                self.subTest(pages_dir=pages_dir, late_write=late_write),
                patch.dict(os.environ),
                tempfile.TemporaryDirectory() as cwd,
            ):
                os.chdir(cwd)  # where a file for an empty dir would land
                os.environ.pop(name, None)
                if pages_dir is not None:
                    os.environ[name] = pages_dir
                self.log.lines.clear()
                self._queue(quarantine=True, late_write=late_write)
                pages, generation = self._hold(room=601, slot=1, num_tokens=3 * PAGE)
                self._resolve_at(100.5)
                self._late_write(self.buffers[-1], pages)
                self.mgr.note_abort_ack(601, 0, generation)
                for now in (115.5, 120.0, 121.0):
                    self._resolve_at(now)
                self.assertEqual(self.log.lines, lines)
                self.assertEqual(self.released, ["601"])
                self.assertEqual(os.listdir(cwd), [])

    def test_pages_quarantine_writes_the_published_ids_per_event(self):
        path = self._pages_queue(quarantine=True, tp_rank=1)
        t0 = time.time()
        # Published out of order: the file keeps that order, the sha sorts.
        pages, generation = self._hold(
            room=611, slot=1, num_tokens=3 * PAGE, order=[2, 0, 1]
        )
        self.assertEqual(pages, [3, 1, 2])
        self._resolve_at(100.5)
        self._late_write(self.buffers[-1], pages)
        self.mgr.note_abort_ack(611, 0, generation)
        self._resolve_at(115.5)
        self._resolve_at(120.0)
        t1 = time.time()
        self.assertEqual(
            self.log.lines,
            [
                self._pages_line(611, "d_snapshot", pages, path),
                "d_snapshot room=611 arm=quarantine pages=3 buffers=0,2/3 since_abort=0.50",
                self._pages_line(611, "d_release", pages, path),
                "d_release room=611 changed_while_held=3/3 since_abort=15.50",
                self._pages_line(611, "d_check", pages, path),
                "d_check room=611 arm=quarantine changed_while_held=3/3 free=3 "
                "changed_free=0/3 reallocated=0 since_abort=20.00",
            ],
        )
        # The pid that names the file is on each d_pages line as logged.
        self.assertEqual(
            [m.split(" ev=")[0] for m in self.log.raw if " d_pages " in m],
            [f"SGLANG_TEST_DISAGG_LATE_WRITE d_pages room=611 pid={os.getpid()}"] * 3,
        )

        def record(ev, t_mono, **ids):
            return self._pages_record(
                ev, 611, "quarantine", pages, t_mono, rank=1, **ids
            )

        self.assertEqual(
            self._pages_records(path, t0, t1),
            [
                record("d_snapshot", 100.5),
                record("d_release", 115.5, changed_while_held=[3, 1, 2]),
                record(
                    "d_check",
                    120.0,
                    changed_free=[],
                    unchanged_free=[3, 1, 2],
                    reallocated=[],
                ),
            ],
        )

    def test_pages_timeout_writes_the_published_ids_per_event(self):
        path = self._pages_queue(quarantine=False)
        t0 = time.time()
        pages, _ = self._hold(room=612, slot=1, num_tokens=4 * PAGE, order=[1, 2, 3, 0])
        self.assertEqual(pages, [2, 3, 4, 1])
        self._resolve_at(100.5)
        self.assertEqual(self.released, ["612"])
        # As above, but the two lowest freed pages are reused. Prefill writes one
        # still free page and one reused page: each page in a different list, and
        # the reused pages in published order (2 before 1).
        self.alloc.alloc(4 * PAGE)
        reused = (self.alloc.alloc(2 * PAGE)[::PAGE] // PAGE).tolist()
        self.assertEqual(sorted(reused), [1, 2])
        self._late_write(self.buffers[0], [3, 1])
        self._resolve_at(120.0)
        t1 = time.time()
        self.assertEqual(
            self.log.lines,
            [
                self._pages_line(612, "d_snapshot", pages, path),
                "d_snapshot room=612 arm=timeout pages=4 buffers=0,2/3 since_abort=0.50",
                self._pages_line(612, "d_check", pages, path),
                "d_check room=612 arm=timeout changed_while_held=na free=2 "
                "changed_free=1/2 reallocated=2 since_abort=20.00",
            ],
        )
        self.assertEqual(
            self._pages_records(path, t0, t1),
            [
                self._pages_record("d_snapshot", 612, "timeout", pages, 100.5),
                self._pages_record(
                    "d_check",
                    612,
                    "timeout",
                    pages,
                    120.0,
                    changed_free=[3],
                    unchanged_free=[4],
                    reallocated=[2, 1],
                ),
            ],
        )

    def test_pages_dir_unwritable_says_so_and_serves_on(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        missing = os.path.join(tmp.name, "missing")
        self._pages_queue(quarantine=False, pages_dir=missing)
        pages, _ = self._hold(room=613, slot=1, num_tokens=PAGE)
        self._resolve_at(100.5)
        self._resolve_at(120.0)
        self.assertEqual(self.released, ["613"])
        error = "none error=FileNotFoundError(2, 'No such file or directory')"
        self.assertEqual(
            self.log.lines,
            [
                self._pages_line(613, "d_snapshot", pages, error),
                "d_snapshot room=613 arm=timeout pages=1 buffers=0,2/3 since_abort=0.50",
                self._pages_line(613, "d_check", pages, error),
                "d_check room=613 arm=timeout changed_while_held=na free=1 "
                "changed_free=0/1 reallocated=0 since_abort=20.00",
            ],
        )
        self.assertFalse(os.path.exists(missing))


class TestProbInjectionUnderDecodeHiCache(CustomTestCase):
    """With decode HiCache the transfer queue polls HiCacheRestoreGatedKVReceiver
    wrappers, which have no bootstrap_room. A PROB injection must still fail the
    poll and log the request's room."""

    def test_injection_logs_the_room_of_a_restore_gated_poll(self):
        _run_as_single_rank(self)
        q = _make_queue()
        q.scheduler.enable_decode_hicache = True
        mgr = _make_manager()
        # Two rooms, so a poll paired with the wrong request logs the wrong room.
        entries = [
            _make_decode_req(room=room, idx=idx, mgr=mgr)
            for idx, room in ((2, 801), (3, 811))
        ]
        for entry in entries:
            entry.kv_receiver.poll = lambda: KVPoll.Transferring
        q.queue.join(entries)

        with (
            patch.object(envs.SGLANG_TEST_DISAGG_FAILURE_PROB, "get", return_value=1.0),
            self.assertLogs(disagg_utils.logger, level="WARNING") as logs,
        ):
            polls = q._poll_with_metadata_gate()

        self.assertEqual(polls, [int(KVPoll.Failed)] * 2)
        self.assertEqual(len(logs.output), 2)
        for line, room in zip(logs.output, (801, 811)):
            self.assertRegex(line, rf"injected KVPoll.Failed room={room} pid=\d+$")


class TestProbInjectionUnderFakeTransfer(CustomTestCase):
    """A fake-transfer request polls a FakeKVReceiver, which has no
    bootstrap_room. A PROB injection on the polls that pass raw receivers must
    still fail each request and log that request's room."""

    ROOMS = (802, 812)  # two, so a poll paired with the wrong request shows

    def setUp(self):
        super().setUp()
        _run_as_single_rank(self)
        failure_prob = patch.object(
            envs.SGLANG_TEST_DISAGG_FAILURE_PROB, "get", return_value=1.0
        )
        failure_prob.start()
        self.addCleanup(failure_prob.stop)
        q = DecodePreallocQueue.__new__(DecodePreallocQueue)
        q.queue = IndexedReqList(ListKind.PD_PREALLOC, req_of=lambda x: x.req)
        q.transfer_backend = disagg_utils.TransferBackend.FAKE
        q.kv_manager = None
        q.pp_size = 1
        q.gloo_group = dist.group.WORLD
        q.tp_rank = 0
        q.scheduler = SimpleNamespace(
            metrics_reporter=SimpleNamespace(enable_metrics=False)
        )
        self.reqs = [
            FakeReq(
                bootstrap_room=room,
                rid=str(room),
                bootstrap_host="10.0.0.2",
                bootstrap_port=8998,
            )
            for room in self.ROOMS
        ]
        for req in self.reqs:
            decode_req = q._create_receiver_and_enqueue(req)
            self.assertIsInstance(decode_req.kv_receiver, FakeKVReceiver)
        self.q = q

    def _assert_logged_rooms(self, logs):
        self.assertEqual(len(logs.output), len(self.ROOMS))
        for line, room in zip(logs.output, self.ROOMS):
            self.assertRegex(line, rf"injected KVPoll.Failed room={room} pid=\d+$")

    def test_prealloc_handshake_poll_logs_the_request_room(self):
        with (
            patch.object(decode_mod, "prepare_abort") as prepare_abort,
            self.assertLogs(disagg_utils.logger, level="WARNING") as logs,
        ):
            self.q._update_handshake_waiters()

        self._assert_logged_rooms(logs)
        self.assertEqual([c.args[0] for c in prepare_abort.call_args_list], self.reqs)

    def test_pp_decode_consensus_poll_logs_the_request_room(self):
        scheduler = SimpleNamespace(
            attn_cp_cpu_group=dist.group.WORLD, attn_tp_cpu_group=dist.group.WORLD
        )
        with self.assertLogs(disagg_utils.logger, level="WARNING") as logs:
            rids = SchedulerPPMixin.get_rids(
                scheduler,
                list(self.q.queue.items()),
                False,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )

        self.assertEqual(rids, ([], [req.rid for req in self.reqs]))
        self._assert_logged_rooms(logs)


class TestHiSparseDestinationFollowsTheHold(CustomTestCase):
    """Under HiSparse the transfer writes into the coordinator's host pages."""

    def setUp(self):
        super().setUp()
        world_size = patch.object(dist, "get_world_size", return_value=1)
        world_size.start()
        self.addCleanup(world_size.stop)

    def _queue(self, mgr, log):
        q = _make_pop_queue(mgr)
        q.scheduler.request_retirer = release_only_retirer(
            q.tree_cache,
            SimpleNamespace(
                request_finished=lambda req: log.append(("hisparse", req.rid))
            ),
        )
        return q

    def _pop_and_resolve(self, q, mgr, room, log):
        release = lambda req, *args, **kwargs: log.append(("kv", req.rid))
        abort = lambda req, *args, **kwargs: setattr(
            req, "finished_reason", FINISH_ABORT()
        )
        with (
            patch.object(decode_mod, "prepare_abort", side_effect=abort),
            patch.object(q.scheduler.request_retirer, "_detach"),
            patch.object(retirer_mod, "release_kv_cache", side_effect=release),
        ):
            q.pop_transferred()
            at_failure = list(log)
            generation = mgr.register_deferred_abort_room(room)
            for prefill_rank in (0, 1):
                mgr.note_abort_ack(room, prefill_rank, generation)
            q.resolve_deferred_releases()
        return at_failure

    def test_deferred_failure_keeps_the_destination_until_release(self):
        mgr = _make_manager()
        log = []
        q = self._queue(mgr, log)
        q.queue.join([_make_failed_req(mgr, room=12, idx=6, abort_notified=False)])

        at_failure = self._pop_and_resolve(q, mgr, 12, log)

        self.assertEqual(at_failure, [])
        self.assertEqual(log, [("hisparse", "r12"), ("kv", "r12")])

    def test_immediate_failure_frees_the_destination_once(self):
        mgr = _make_manager()
        log = []
        q = self._queue(mgr, log)
        q.queue.join(
            [
                _make_failed_req(
                    mgr, room=13, idx=7, abort_notified=False, notifiable=False
                )
            ]
        )

        at_failure = self._pop_and_resolve(q, mgr, 13, log)

        self.assertEqual(at_failure, [("hisparse", "r13"), ("kv", "r13")])
        self.assertEqual(log, at_failure)


class TestBackendOptIn(CustomTestCase):
    """Without a prefill ack, every hold waits out the full release timeout."""

    def test_backends_without_a_drain_ack_stay_opted_out(self):
        # Inheriting CommonKVManager is not enough: a backend must send the
        # drain ack itself before it may opt in.
        self.assertFalse(BaseKVManager.supports_deferred_decode_kv_release)
        self.assertFalse(CommonKVManager.supports_deferred_decode_kv_release)


if __name__ == "__main__":
    unittest.main()
