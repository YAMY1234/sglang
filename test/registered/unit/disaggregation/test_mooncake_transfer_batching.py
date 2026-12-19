import concurrent.futures
import ctypes
import os
import sys
import time
import unittest
from collections import defaultdict
from functools import partial
from queue import Queue
from threading import Event, Lock, Thread, current_thread
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import zmq

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common.utils import (
    PeerSliceBudget,
    TransferKVChunk,
    TransferScheduler,
    contiguous_units,
    group_concurrent_contiguous,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake import send_tickets
from sglang.srt.disaggregation.mooncake.buffers import (
    PEER_STAGING_KEY,
    BufferKind,
    MooncakeBufferKey,
    copy_ranges,
    group_units,
)
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVSender,
)
from sglang.srt.disaggregation.mooncake.decode_outbox import DecodeOutboxes
from sglang.srt.disaggregation.mooncake.draft_head_packer import (
    DraftEntryJob,
    DraftHeadPacker,
)
from sglang.srt.disaggregation.mooncake.peer_info import TransferInfo
from sglang.srt.disaggregation.mooncake.send_tickets import (
    LeasePool,
    SendGroup,
    TicketSender,
    send_context,
)
from sglang.srt.disaggregation.mooncake.transport import (
    MooncakeHandle,
    MooncakeTransport,
    Registration,
    choose_send_ticket,
    choose_slice_cap,
)
from sglang.srt.disaggregation.transport.base import Copy, Result, Status
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    MooncakeTransferEngine,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import (
    FakeTicket,
    TicketEngine,
    attach_mooncake_transport,
    attach_ticket_sender,
    engine_writes,
    scatter_triples,
)
from sglang.test.test_utils import CustomTestCase

FOREGROUND = TransferIntent.FOREGROUND

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _closed_scheduler(*chunks):
    """A one-decode scheduler holding ``chunks``, closed so that a transfer
    worker returns once it has sent them."""
    queue = TransferScheduler(max_inflight_per_target=1, target_of=lambda chunk: None)
    for chunk in chunks:
        queue.put(chunk)
    queue.close()
    return queue


def _start_workers(manager, queue, count):
    workers = [
        Thread(
            target=MooncakeKVManager.transfer_worker,
            args=(manager, queue, MagicMock()),
            daemon=True,
        )
        for _ in range(count)
    ]
    for worker in workers:
        worker.start()
    return workers


class TestMooncakeTransferScheduler(CustomTestCase):
    def wait_until(self, condition):
        deadline = time.monotonic() + 10
        while not condition():
            self.assertLess(time.monotonic(), deadline, "condition not met")
            time.sleep(0.01)

    def test_one_room_in_flight_per_decode_keeps_put_order(self):
        """At SGLANG_DISAGGREGATION_QUEUE_SIZE=1 one decode's chunks go out in
        put order, as from the single FCFS queue."""
        queue = TransferScheduler(
            max_inflight_per_target=1, target_of=lambda chunk: "decode"
        )
        put, taken = [], []

        def put_chunk(room):
            put.append(SimpleNamespace(room=room))
            queue.put(put[-1])

        def send_next():
            taken.append(queue.get())
            queue.done(taken[-1])

        # Room 1's second chunk is queued before room 2's first one, and its
        # third one while the second still waits.
        for room in (1, 1, 2):
            put_chunk(room)
        send_next()
        put_chunk(1)
        put_chunk(3)
        for _ in range(4):
            send_next()

        self.assertEqual(taken, put)
        self.assertEqual((queue._rooms, queue._ready, queue._inflight), ({}, {}, {}))

    def test_a_retried_chunk_keeps_its_room_order_and_lets_other_rooms_go(self):
        """A staging chunk that is not ready yet goes back to the head of its
        room: the room's later chunk cannot overtake it, and while it waits the
        decode's other room takes the slot."""
        queue = TransferScheduler(
            max_inflight_per_target=1, target_of=lambda chunk: "decode"
        )
        first, second, other = (SimpleNamespace(room=room) for room in (1, 1, 2))
        for chunk in (first, second, other):
            queue.put(chunk)

        self.assertIs(queue.get(), first)
        queue.done(first, requeue=True)
        taken = []
        for _ in range(3):
            taken.append(queue.get())
            queue.done(taken[-1])

        self.assertEqual(taken, [other, first, second])

    def test_a_target_is_counted_only_while_it_has_a_room_queued_or_held(self):
        """A target's counts are its rooms held by workers and its chunks done
        without a retry. It is dropped once it has no room queued or held, so a
        decode that is gone leaves no entry behind."""
        queue = TransferScheduler(
            max_inflight_per_target=2, target_of=lambda chunk: "decode"
        )
        first, second = (SimpleNamespace(room=room) for room in (1, 2))
        for chunk in (first, second):
            queue.put(chunk)
        self.assertEqual(queue.target_counts(), {"decode": (0, 0)})

        self.assertIs(queue.get(), first)
        self.assertIs(queue.get(), second)
        self.assertEqual(queue.target_counts(), {"decode": (2, 0)})
        queue.done(first, requeue=True)
        queue.done(second)
        self.assertEqual(queue.target_counts(), {"decode": (0, 1)})
        queue.done(queue.get())

        self.assertEqual(queue.target_counts(), {})

    def test_a_hung_decode_holds_at_most_k_workers(self):
        """A decode whose sends never return ties up at most K of the 2K
        workers, however many of its rooms are queued; the other decode's rooms
        all go out meanwhile. An attention-DP decode sends each room to one DP
        rank's session: its instance id caps those rooms together, where a cap
        per session set would let them take every worker. A decode that
        registers no instance id, as the healthy one here, is capped per
        session set. The send counts name a decode by its instance id, or by
        its sessions without one, and drop it once nothing of it is left."""
        cases = {
            "decode without instance id": (["hung"], None, "hung"),
            "attention-DP decode": (
                ["dp0", "dp1", "dp2", "dp3"],
                "hung-instance",
                "hung-instance",
            ),
        }
        for name, (hung_sessions, instance_id, hung_name) in cases.items():
            with self.subTest(name):
                self._check_hung_decode_holds_k_workers(
                    hung_sessions=hung_sessions,
                    instance_id=instance_id,
                    hung_name=hung_name,
                )

    def _check_hung_decode_holds_k_workers(
        self, *, hung_sessions, instance_id, hung_name
    ):
        k = 2
        hung, healthy = range(20), range(100, 105)
        manager, _ = TestMooncakeEarlySend._worker(None, rooms=(*hung, *healthy))
        peer = manager.transfer_infos[hung[0]]["peer"]
        registration = manager.decode_kv_args_table["peer"]

        def route(room, session, decode_instance_id):
            manager.transfer_infos[room] = {
                session: SimpleNamespace(
                    **{**vars(peer), "mooncake_session_id": session}
                )
            }
            manager.decode_kv_args_table[session] = SimpleNamespace(
                **{**vars(registration), "decode_instance_id": decode_instance_id}
            )

        for room in hung:
            route(room, hung_sessions[room % len(hung_sessions)], instance_id)
        for room in healthy:
            route(room, "healthy", None)
        target_of = partial(MooncakeKVManager._transfer_target, manager)
        self.assertEqual(
            [target_of(SimpleNamespace(room=room)) for room in (hung[0], healthy[0])],
            [frozenset([hung_name]), frozenset(["healthy"])],
        )
        lock, release = Lock(), Event()
        in_flight, most_in_flight, healthy_sent = [0], [0], [0]

        def send(session, *args, **kwargs):
            with lock:
                if session == "healthy":
                    healthy_sent[0] += 1
                    return 0
                in_flight[0] += 1
                most_in_flight[0] = max(most_in_flight[0], in_flight[0])
            release.wait()
            with lock:
                in_flight[0] -= 1
            return 0

        manager.send_kvcache.side_effect = send
        queue = TransferScheduler(max_inflight_per_target=k, target_of=target_of)
        send_target_counts = partial(
            MooncakeKVManager.send_target_counts,
            SimpleNamespace(_transfer_scheduler=queue),
        )
        for room in (*hung, *healthy):
            queue.put(TransferKVChunk(room, [0], slice(0, 1), False, None, None))
        workers = _start_workers(manager, queue, 2 * k)
        try:
            self.wait_until(
                lambda: healthy_sent[0] == len(healthy) and in_flight[0] == k
            )
            self.wait_until(lambda: send_target_counts() == {hung_name: (k, 0)})
        finally:
            release.set()
            queue.close()
            for worker in workers:
                worker.join(10)

        self.assertEqual(most_in_flight[0], k)
        self.assertEqual(send_target_counts(), {})

    def test_a_dummy_room_does_not_wait_for_a_hung_decode(self):
        """A room whose every transfer info here is dummy writes nothing to the
        decode, so it concludes while the decode's only slot hangs, and the
        send counts leave it out. A skip_kv room still writes state, so it
        waits for the slot, then concludes."""
        hung, dummy, skip_kv = 1, 2, 3
        manager, _ = TestMooncakeEarlySend._worker(None, rooms=(hung, dummy, skip_kv))
        peer = manager.transfer_infos[hung]["peer"]
        for room in (hung, dummy, skip_kv):
            manager.transfer_infos[room] = {
                "peer": SimpleNamespace(
                    **{**vars(peer), "room": room, "is_dummy": room == dummy},
                    required_dst_info_num=1,
                )
            }
        sending, release, sent_state, concluded = Event(), Event(), [], []

        def send_state(req, *args):
            sent_state.append(req.room)
            if req.room == hung:
                sending.set()
                self.assertTrue(release.wait(10))
            return 0

        vars(manager).update(
            kv_shard_state_peer_only=False,
            _get_dsa_cache_transfer_skip_flags=lambda reg: (True, False),
            maybe_send_extra=MagicMock(side_effect=send_state),
            update_status=MagicMock(),
            conclude_transfer=MagicMock(
                side_effect=lambda **kwargs: concluded.append(
                    (kwargs["bootstrap_room"], kwargs["status"])
                )
            ),
        )
        queue = TransferScheduler(
            max_inflight_per_target=1,
            target_of=partial(MooncakeKVManager._transfer_target, manager),
        )
        for room in (hung, dummy, skip_kv):
            queue.put(TransferKVChunk(room, [room], slice(0, 1), True, None, [5]))
        self.assertEqual(
            MooncakeKVManager.send_target_counts(
                SimpleNamespace(_transfer_scheduler=queue)
            ),
            {"peer": (0, 0)},
        )
        workers = _start_workers(manager, queue, 2)
        try:
            self.assertTrue(sending.wait(10))
            self.wait_until(lambda: manager.update_status.called)
            manager.update_status.assert_called_once_with(dummy, KVPoll.Success)
            self.assertEqual((sent_state, concluded), ([hung], []))
        finally:
            release.set()
            queue.close()
            for worker in workers:
                worker.join(10)

        self.assertEqual(sent_state, [hung, skip_kv])
        self.assertEqual(concluded, [(hung, KVPoll.Success), (skip_kv, KVPoll.Success)])
        manager.send_kvcache.assert_not_called()

    def test_a_room_sends_one_chunk_at_a_time_in_put_order(self):
        """No worker takes a room's next chunk before the previous one is done:
        each finishes, and is counted finished, in put order, and the last one
        concludes after all of them."""
        manager, _ = TestMooncakeEarlySend._worker(None)
        queue = TransferScheduler(
            max_inflight_per_target=2,
            target_of=partial(MooncakeKVManager._transfer_target, manager),
        )
        vars(manager.transfer_infos[1]["peer"]).update(
            room=1, required_dst_info_num=1, dst_kv_indices=[10, 11, 12]
        )
        vars(manager.decode_kv_args_table["peer"]).update(dst_tp_rank=0)
        events, sending, release = [], Event(), Event()

        def send(session, indices, *args, **kwargs):
            events.append(("send", int(indices[0])))
            if indices[0] == 0:
                sending.set()
                self.assertTrue(release.wait(10))
            events.append(("sent", int(indices[0])))
            return 0

        manager.send_kvcache.side_effect = send
        vars(manager).update(
            disaggregation_mode=DisaggregationMode.PREFILL,
            _transfer_scheduler=queue,
            _send_records=None,
            kv_shard_state_peer_only=False,
            _is_aux_writer=lambda **kwargs: True,
            send_aux=MagicMock(return_value=0),
            conclude_transfer=MagicMock(
                side_effect=lambda **kwargs: events.append("conclude")
            ),
        )
        for name in (
            "_hold_until_transfer_info",
            "_queue_transfer_chunk",
            "send_record",
            "note_send_enqueued",
            "note_send_finished",
            "send_counts",
        ):
            setattr(manager, name, partial(getattr(MooncakeKVManager, name), manager))
        workers = _start_workers(manager, queue, 2)
        for start in range(3):
            MooncakeKVManager.add_transfer_request(
                manager,
                bootstrap_room=1,
                kv_indices=np.array([start], dtype=np.int32),
                index_slice=slice(start, start + 1),
                is_last_chunk=start == 2,
                aux_index=0,
            )
        try:
            self.assertTrue(sending.wait(10))
            # Closed, get() returns at once: None means nothing is servable.
            queue.close()
            self.assertIsNone(queue.get())
            self.assertEqual(manager.send_counts(1), (3, 0))
        finally:
            release.set()
            for worker in workers:
                worker.join(10)

        self.assertEqual(
            events,
            [
                *(("send", 0), ("sent", 0), ("send", 1), ("sent", 1)),
                *(("send", 2), ("sent", 2), "conclude"),
            ],
        )
        self.assertEqual(manager.send_counts(1), (3, 3))

    def test_a_worker_that_raises_frees_its_decode(self):
        """A worker that dies on one room releases the room's decode, so another
        worker still sends that decode's next room."""
        manager, queue = TestMooncakeEarlySend._worker(None, rooms=(1, 2))
        queue.put(TransferKVChunk(2, [0], slice(0, 1), False, None, None))
        manager.record_failure = manager.update_status = MagicMock()
        manager.send_kvcache.side_effect = [RuntimeError("send raised"), 0]

        with self.assertRaisesRegex(RuntimeError, "Transfer thread failed"):
            MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())

        self.assertEqual(manager.send_kvcache.call_count, 2)

    def test_room_torn_down_before_the_queue_pick_does_not_raise(self):
        room = 100
        manager = SimpleNamespace(transfer_infos={})
        manager._transfer_scheduler = TransferScheduler(
            max_inflight_per_target=1,
            target_of=partial(MooncakeKVManager._transfer_target, manager),
        )
        chunk = TransferKVChunk(
            room=room,
            prefill_kv_indices=np.array([room], dtype=np.int32),
            index_slice=slice(None),
            is_last_chunk=False,
            prefill_aux_index=None,
            state_indices=None,
        )

        MooncakeKVManager._queue_transfer_chunk(manager, chunk)

        manager._transfer_scheduler.close()
        self.assertIs(manager._transfer_scheduler.get(), chunk)

    def test_failed_session_skips_chunk_from_another_worker(self):
        """A session failed by one worker must be skipped by every other worker."""
        rooms = (101, 202)
        manager, queue = TestMooncakeEarlySend._worker(None, rooms)
        manager.send_kvcache.side_effect = [17, 0]

        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        self.assertIn("peer", manager.failed_sessions)
        queue.put(TransferKVChunk(rooms[1], [0], slice(0, 1), False, None, None))
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())

        manager.send_kvcache.assert_called_once()


class TestMooncakeSliceCap(CustomTestCase):
    """SGLANG_MOONCAKE_MAX_SLICES_PER_PEER: sends to one decode rank, counted in
    Mooncake slices, wait while they would pass the cap."""

    def wait_until(self, condition):
        deadline = time.monotonic() + 10
        while not condition():
            self.assertLess(time.monotonic(), deadline, "condition not met")
            time.sleep(0.01)

    @staticmethod
    def _manager(engine, *, max_slices, slice_size=4, failed=None):
        failed = set() if failed is None else failed
        manager = SimpleNamespace(
            _slice_budget=PeerSliceBudget(
                max_slices, slice_size, peer_failed=failed.__contains__
            ),
            engine=engine,
        )
        manager._hold_slices = partial(MooncakeKVManager._hold_slices, manager)
        attach_mooncake_transport(
            manager,
            engine,
            kv=[1000],
            staging=[3000],
            peer_kv=[5000],
            peer_staging=7000,
            sessions=("d1", "d2"),
        )
        return manager

    @staticmethod
    def _kv_copy(manager, *lengths):
        return Copy(
            src=manager._local_keys.kv[0],
            dst=manager._peers["d1"].keys.kv[0],
            ranges=np.array([[16 * i, 16 * i, n] for i, n in enumerate(lengths)])
            .astype(np.uint64)
            .reshape(-1, 3),
        )

    @staticmethod
    def _start(target, *args):
        thread = Thread(target=target, args=args, daemon=True)
        thread.start()
        return thread

    def test_a_decode_rank_holds_at_most_its_cap_and_other_ranks_never_wait(self):
        """A block counts ceil(length / slice size) slices. Writes to d1 wait while
        its slices in flight would pass the cap; writes to d2 go meanwhile."""
        lock, release = Lock(), Event()
        inflight, most = defaultdict(int), defaultdict(int)

        def write(session, blocks):
            slices = sum(-(-length // 4) for _, _, length in blocks)
            with lock:
                inflight[session] += slices
                most[session] = max(most[session], inflight[session])
            if session == "d1":
                release.wait(10)
            with lock:
                inflight[session] -= slices
            return 0

        manager = self._manager(engine_writes(write), max_slices=8)
        budget = manager._slice_budget
        # Two blocks of two 4-byte slices each: two writes fill the cap of 8.
        copy = self._kv_copy(manager, 6, 8)
        results = defaultdict(list)

        def send(session, times):
            for _ in range(times):
                ret = MooncakeKVManager._transfer_copies(manager, session, [copy])
                results[session].append(ret)

        d1 = [self._start(send, "d1", 1) for _ in range(5)]
        try:
            self.wait_until(
                lambda: inflight["d1"] == 8 and len(budget._waiting.get("d1", ())) == 3
            )
            d2 = self._start(send, "d2", 5)
            d2.join(10)
            self.assertEqual(results["d2"], [0] * 5)
            self.assertEqual((inflight["d1"], len(results["d1"])), (8, 0))
        finally:
            release.set()
            for thread in d1:
                thread.join(10)

        self.assertEqual(results["d1"], [0] * 5)
        self.assertEqual((most["d1"], most["d2"], budget.peak_slices), (8, 4, 8))
        self.assertEqual((budget._inflight, budget._waiting, budget.waits), ({}, {}, 3))

    def test_a_waiting_write_has_its_lists_built_before_it_is_admitted(self):
        """A write builds its engine lists before it waits for its decode
        rank's cap; only the engine submit follows admission."""
        release, built = Event(), []

        def write(session, blocks):
            release.wait(10)
            return 0

        manager = self._manager(engine_writes(write), max_slices=4)
        prepare = manager.transport.prepare_all
        manager.transport.prepare_all = lambda *args: (
            built.append(args) or prepare(*args)
        )
        copy = self._kv_copy(manager, 6, 8)
        senders = [
            self._start(MooncakeKVManager._transfer_copies, manager, "d1", [copy])
            for _ in range(2)
        ]
        try:
            self.wait_until(
                lambda: len(manager._slice_budget._waiting.get("d1", ())) == 1
            )
            self.assertEqual(len(built), 2)
        finally:
            release.set()
            for thread in senders:
                thread.join(10)
        self.assertEqual(manager._slice_budget._inflight, {})

    def test_a_write_hands_the_engine_contiguous_uint64_arrays(self):
        """The engine's array API reads 1-D C-contiguous 8-byte buffers, so a
        write passes absolute addresses and lengths in that form, not lists."""
        seen = []

        def write_arrays(session, src, dst, lengths, intent=None):
            seen.append((src, dst, lengths))
            return 0

        engine = SimpleNamespace(
            batch_register=lambda ptrs, lengths: 0,
            batch_transfer_sync_arrays=write_arrays,
        )
        manager = self._manager(engine, max_slices=64)
        copies = [self._kv_copy(manager, 6, 8), self._kv_copy(manager, 3)]
        self.assertEqual(MooncakeKVManager._transfer_copies(manager, "d1", copies), 0)
        (arrays,) = seen
        for array in arrays:
            self.assertIsInstance(array, np.ndarray)
            self.assertEqual((array.dtype, array.ndim), (np.dtype(np.uint64), 1))
            self.assertTrue(array.flags.c_contiguous)
        self.assertEqual(
            [array.tolist() for array in arrays],
            [[1000, 1016, 1000], [5000, 5016, 5000], [6, 8, 3]],
        )

    def test_a_capped_decode_rank_ties_up_only_its_own_workers(self):
        """A send waits for its decode rank's cap inside a transfer worker that
        holds one of the decode's K slots, so a decode whose sends hang still
        holds at most K workers and the other decode's rooms all go out."""
        k = 2
        hung, healthy = range(20), range(100, 105)
        manager, _ = TestMooncakeEarlySend._worker(None, rooms=(*hung, *healthy))
        peer = manager.transfer_infos[hung[0]]["peer"]
        for room in (*hung, *healthy):
            session = "hung" if room in hung else "healthy"
            manager.transfer_infos[room] = {
                session: SimpleNamespace(
                    **{**vars(peer), "mooncake_session_id": session}
                )
            }
            manager.decode_kv_args_table[session] = manager.decode_kv_args_table["peer"]
        lock, release = Lock(), Event()
        in_flight, healthy_sent = [0], [0]

        def write(session, blocks):
            with lock:
                if session == "healthy":
                    healthy_sent[0] += 1
                    return 0
                in_flight[0] += 1
            release.wait(10)
            with lock:
                in_flight[0] -= 1
            return 0

        vars(manager).update(
            engine=engine_writes(write),
            _slice_budget=PeerSliceBudget(
                1, 4, peer_failed=manager.failed_sessions.__contains__
            ),
        )
        manager._hold_slices = partial(MooncakeKVManager._hold_slices, manager)
        manager.send_kvcache.side_effect = lambda session, *args, **kwargs: (
            MooncakeKVManager._send_raw_blocks(manager, session, [(0, 0, 4)])
        )
        queue = TransferScheduler(
            max_inflight_per_target=k,
            target_of=partial(MooncakeKVManager._transfer_target, manager),
        )
        for room in (*hung, *healthy):
            queue.put(TransferKVChunk(room, [0], slice(0, 1), False, None, None))
        workers = _start_workers(manager, queue, 2 * k)
        budget = manager._slice_budget
        try:
            self.wait_until(
                lambda: (
                    healthy_sent[0] == len(healthy)
                    and in_flight[0] == 1
                    and len(budget._waiting.get("hung", ())) == k - 1
                )
            )
        finally:
            release.set()
            queue.close()
            for worker in workers:
                worker.join(10)

        self.assertEqual((budget._inflight, budget._waiting), ({}, {}))

    def test_an_oversize_write_goes_once_its_rank_is_idle_and_keeps_its_turn(self):
        """A write larger than the cap waits until nothing is in flight to its
        rank, then goes alone; a later write that would fit waits behind it."""
        budget = PeerSliceBudget(8, 1, peer_failed=lambda peer: False)
        admitted, gates = [], {name: Event() for name in ("first", "big", "later")}

        def write(name, slices):
            with budget.hold("d1", slices) as ok:
                admitted.append((name, ok, budget._inflight["d1"]))
                gates[name].wait(10)

        threads = [self._start(write, "first", 4)]
        self.wait_until(lambda: len(admitted) == 1)
        threads.append(self._start(write, "big", 20))
        self.wait_until(lambda: len(budget._waiting.get("d1", ())) == 1)
        threads.append(self._start(write, "later", 2))
        self.wait_until(lambda: len(budget._waiting.get("d1", ())) == 2)
        try:
            gates["first"].set()
            self.wait_until(lambda: len(admitted) == 2)
            time.sleep(0.1)
            self.assertEqual(len(admitted), 2)
            gates["big"].set()
            self.wait_until(lambda: len(admitted) == 3)
        finally:
            for name, gate in gates.items():
                gate.set()
            for thread in threads:
                thread.join(10)

        self.assertEqual(
            admitted, [("first", True, 4), ("big", True, 20), ("later", True, 2)]
        )
        self.assertEqual(
            (budget._inflight, budget._waiting, budget.waits, budget.peak_slices),
            ({}, {}, 2, 20),
        )

    def test_a_write_frees_its_slices_however_it_ends(self):
        """A send that succeeds, fails or raises frees its slices, and the send
        waiting behind it goes."""
        for outcome in ("done", "failed", "raised"):
            with self.subTest(outcome):
                release, calls = Event(), []

                def write(session, blocks):
                    calls.append(session)
                    if len(calls) > 1:
                        return 0
                    release.wait(10)
                    if outcome == "raised":
                        raise RuntimeError("engine raised")
                    return 0 if outcome == "done" else -1

                manager = self._manager(engine_writes(write), max_slices=1)
                copy = self._kv_copy(manager, 4)
                results = {}

                def send(name):
                    try:
                        ret = MooncakeKVManager._transfer_copies(manager, "d1", [copy])
                    except RuntimeError as e:
                        ret = str(e)
                    results[name] = ret

                first = self._start(send, "first")
                self.wait_until(lambda: len(calls) == 1)
                second = self._start(send, "second")
                budget = manager._slice_budget
                self.wait_until(lambda: "d1" in budget._waiting)
                release.set()
                for thread in (first, second):
                    thread.join(10)

                expected = {"done": 0, "failed": -1, "raised": "engine raised"}
                self.assertEqual(results, {"first": expected[outcome], "second": 0})
                self.assertEqual((budget._inflight, budget._waiting), ({}, {}))

    def test_sends_queued_for_a_failed_rank_give_up_without_writing(self):
        """Once the rank's session is blacklisted, the sends waiting for its cap
        fail without reaching the engine, as the worker's session check would."""
        release, calls, failed = Event(), [], set()

        def write(session, blocks):
            calls.append(session)
            release.wait(10)
            return -1

        manager = self._manager(engine_writes(write), max_slices=1, failed=failed)
        copy = self._kv_copy(manager, 4)
        results = []

        def send():
            results.append(MooncakeKVManager._transfer_copies(manager, "d1", [copy]))

        threads = [self._start(send)]
        self.wait_until(lambda: len(calls) == 1)
        threads += [self._start(send), self._start(send)]
        budget = manager._slice_budget
        self.wait_until(lambda: len(budget._waiting.get("d1", ())) == 2)
        failed.add("d1")
        release.set()
        for thread in threads:
            thread.join(10)

        self.assertEqual((calls, results), (["d1"], [-1, -1, -1]))
        self.assertEqual((budget._inflight, budget._waiting, budget.waits), ({}, {}, 2))

    def test_staging_bulk_raw_blocks_and_pending_writes_count_their_slices(self):
        """A staging bulk write and a gathered raw-block write count their large
        blocks by slice size; a write counts until its status is final, so a
        scatter write counts until it drains."""
        seen = []

        def write(session, blocks):
            seen.append(manager._slice_budget._inflight[session])
            return 0

        manager = self._manager(engine_writes(write), max_slices=100, slice_size=8)
        staging = Copy(
            src=manager._staging_keys[3000],
            dst=PEER_STAGING_KEY,
            ranges=np.array([[0, 0, 64], [64, 64, 65]], dtype=np.uint64),
        )
        self.assertEqual(
            MooncakeKVManager._transfer_copies(manager, "d1", [staging]), 0
        )
        self.assertEqual(
            MooncakeKVManager._send_raw_blocks(manager, "d2", [(1, 2, 17), (3, 4, 8)]),
            0,
        )
        # 64 B = 8 slices and 65 B = 9; 17 B = 3 and 8 B = 1.
        self.assertEqual(seen, [17, 4])

        status, release = Event(), Event()

        def drain(handles):
            status.set()
            release.wait(10)
            return Result(Status.DONE)

        manager.transport = MagicMock(
            write_all=MagicMock(return_value=[object()]),
            status_all=MagicMock(side_effect=drain),
        )
        sender = self._start(
            MooncakeKVManager._transfer_copies, manager, "d1", [staging]
        )
        try:
            self.assertTrue(status.wait(10))
            self.assertEqual(manager._slice_budget._inflight, {"d1": 17})
        finally:
            release.set()
            sender.join(10)
        self.assertEqual(manager._slice_budget._inflight, {})


class TestMooncakeArrayWrites(CustomTestCase):
    @staticmethod
    def _engine(binding):
        """MooncakeTransferEngine over a fake mooncake.engine.TransferEngine."""
        module = SimpleNamespace(TransferEngine=lambda: binding)
        with (
            patch.dict(sys.modules, {"mooncake.engine": module}),
            patch.dict(os.environ, {"MC_FORCE_TCP": "1"}),
        ):
            return MooncakeTransferEngine(hostname="127.0.0.1")

    @staticmethod
    def _binding(**methods):
        return SimpleNamespace(
            initialize=lambda *args: 0, get_rpc_port=lambda: 17000, **methods
        )

    def test_arrays_reach_the_array_api_and_lists_only_without_it(self):
        arrays = [np.array([1, 2], dtype=np.uint64) + i for i in range(3)]
        write_arrays, write_lists = MagicMock(return_value=0), MagicMock(return_value=0)
        engine = self._engine(
            self._binding(
                batch_transfer_sync_write_arrays=write_arrays,
                batch_transfer_sync_write=write_lists,
            )
        )
        self.assertEqual(engine.batch_transfer_sync_arrays("d", *arrays), 0)
        write_arrays.assert_called_once()
        self.assertEqual(write_arrays.call_args.args[0], "d")
        for passed, array in zip(write_arrays.call_args.args[1:], arrays):
            self.assertIs(passed, array)
        write_lists.assert_not_called()

        engine = self._engine(self._binding(batch_transfer_sync_write=write_lists))
        self.assertEqual(engine.batch_transfer_sync_arrays("d", *arrays), 0)
        write_lists.assert_called_once_with("d", [1, 2], [2, 3], [3, 4])


class TestMooncakeTransferBatching(unittest.TestCase):
    @staticmethod
    def _make_manager(
        side_effect=None, enable_custom_mem_pool=False, max_batch_indices=0
    ):
        engine = MagicMock()
        if side_effect is None:
            engine.batch_transfer_sync.return_value = 0
        else:
            engine.batch_transfer_sync.side_effect = side_effect
        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.__dict__.update(
            engine=engine,
            is_mla_backend=True,
            is_hybrid_mla_backend=False,
            pp_size=1,
            enable_custom_mem_pool=enable_custom_mem_pool,
            custom_mem_pool_type="NVLINK" if enable_custom_mem_pool else None,
            enable_deferred_decode_kv_release=False,
            max_transfer_batch_indices=max_batch_indices,
            get_mla_kv_ptrs_with_pp=MagicMock(return_value=([0, 1], [0, 1], 2)),
        )
        attach_mooncake_transport(
            manager, engine, kv=[1000, 2000], peer_kv=[5000, 6000]
        )
        return manager

    @staticmethod
    def _send(
        manager,
        dst_device_data_indices=None,
        dst_device_entries=None,
    ):
        with concurrent.futures.ThreadPoolExecutor() as executor:
            return MooncakeKVManager._send_kvcache_generic(
                manager,
                mooncake_session_id="session",
                item_lens=[10, 20],
                prefill_data_indices=np.array([0, 1, 2, 3, 4], dtype=np.int32),
                dst_data_indices=np.array([10, 11, 12, 13, 14], dtype=np.int32),
                executor=executor,
                dst_device_data_indices=dst_device_data_indices,
                dst_device_entries=dst_device_entries,
                src_keys=manager._local_keys.kv,
                dst_keys=manager._peers["session"].keys.kv,
            )

    def test_pending_transport_result_is_not_success(self):
        manager = self._make_manager()
        manager.transport = MagicMock(
            write_all=MagicMock(return_value=[object()]),
            status_all=MagicMock(return_value=Result(Status.PENDING)),
        )
        copy = Copy(
            src=manager._local_keys.kv[0],
            dst=manager._peers["session"].keys.kv[0],
            ranges=np.array([[0, 0, 10]], dtype=np.uint64),
        )

        ret = MooncakeKVManager._transfer_copies(manager, "session", [copy])

        self.assertEqual(ret, -1)


class TestMooncakeSendTicket(CustomTestCase):
    """With send tickets a worker submits a chunk's writes and moves on; one
    waiter per decode rank drains them and concludes the chunk."""

    def wait_until(self, condition):
        deadline = time.monotonic() + 10
        while not condition():
            self.assertLess(time.monotonic(), deadline, "condition not met")
            time.sleep(0.01)

    def test_scatter_write_only_when_asked_and_supported(self):
        """Without the flag or an engine that has submit_scatter_write, sends
        stay on batch_transfer_sync. A scatter write maps each copy to one
        range: the source key's registered region, and the copy's own extent
        at the decode's base."""
        keys = [MooncakeBufferKey(BufferKind.KV, i) for i in range(2)]
        copies = [
            Copy(
                src=keys[0],
                dst=keys[0],
                ranges=np.array([[0, 8, 4], [16, 0, 8]], dtype=np.uint64),
            ),
            Copy(
                src=keys[1], dst=keys[1], ranges=np.array([[4, 2, 6]], dtype=np.uint64)
            ),
        ]
        for asked, supported in ((False, True), (True, False), (True, True)):
            with self.subTest(asked=asked, supported=supported):
                engine = SimpleNamespace(
                    supports_scatter_write=supported,
                    supports_scatter_write_arrays=False,
                    batch_register=lambda ptrs, lengths: 0,
                    batch_transfer_sync_arrays=MagicMock(return_value=0),
                    submit_scatter_write=MagicMock(return_value=FakeTicket(0)),
                )
                transport = MooncakeTransport(engine=engine, send_ticket=asked)
                transport.register_all(
                    [
                        Registration(key=keys[0], ptr=1000, length=64, device=0),
                        Registration(key=keys[1], ptr=2000, length=32, device=0),
                    ]
                )
                remote = transport.import_registration(
                    session_id="session", bases={keys[0]: 5000, keys[1]: 6000}
                )

                handles = transport.write_all(remote, copies)

                self.assertIs(
                    transport.wait(handles[0], timeout_s=0).status, Status.DONE
                )
                if not (asked and supported):
                    engine.submit_scatter_write.assert_not_called()
                    engine.batch_transfer_sync_arrays.assert_called_once()
                    continue
                engine.batch_transfer_sync_arrays.assert_not_called()
                engine.submit_scatter_write.assert_called_once_with(
                    "session",
                    local_bases=[1000, 2000],
                    local_capacities=[64, 32],
                    remote_bases=[5000, 6000],
                    remote_capacities=[12, 8],
                    local_offsets=[[0, 16], [4]],
                    remote_offsets=[[8, 0], [2]],
                    lengths=[[4, 8], [6]],
                    expected_instance="",
                )

    def test_tickets_by_default_only_with_the_engines_array_form(self):
        """Unset, SGLANG_MOONCAKE_SEND_TICKET sends with tickets only when the
        engine takes arrays: with per-range lists a ticketed send is slower
        than a synchronous one. Set, it decides, within what the engine can."""
        self.assertIsNone(envs.SGLANG_MOONCAKE_SEND_TICKET.default)
        for requested, scatter, arrays, tickets, why in (
            (None, True, True, True, "the engine has submit_scatter_write_arrays"),
            (None, True, False, False, "no submit_scatter_write_arrays"),
            (True, True, False, True, "SGLANG_MOONCAKE_SEND_TICKET=1"),
            (False, True, True, False, "SGLANG_MOONCAKE_SEND_TICKET=0"),
            (None, False, False, False, "no submit_scatter_write over RDMA"),
            (True, False, False, False, "no submit_scatter_write over RDMA"),
        ):
            with self.subTest(requested=requested, scatter=scatter, arrays=arrays):
                engine = SimpleNamespace(
                    supports_scatter_write=scatter,
                    supports_scatter_write_arrays=arrays,
                )
                chosen, reason = choose_send_ticket(engine, requested)
                self.assertEqual(chosen, tickets)
                self.assertIn(why, reason)

    def test_slice_cap_by_default_only_without_the_engines_array_form(self):
        """Unset, SGLANG_MOONCAKE_MAX_SLICES_PER_PEER caps a decode rank's slices
        at 4096 only on an engine without arrays; set, it decides (0 = no cap)."""
        self.assertIsNone(envs.SGLANG_MOONCAKE_MAX_SLICES_PER_PEER.default)
        for requested, arrays, cap, why in (
            (None, True, 0, "the engine has submit_scatter_write_arrays"),
            (None, False, 4096, "no submit_scatter_write_arrays"),
            (8192, True, 8192, "SGLANG_MOONCAKE_MAX_SLICES_PER_PEER=8192"),
            (0, False, 0, "SGLANG_MOONCAKE_MAX_SLICES_PER_PEER=0"),
        ):
            with self.subTest(requested=requested, arrays=arrays):
                engine = SimpleNamespace(supports_scatter_write_arrays=arrays)
                chosen, reason = choose_slice_cap(engine, requested)
                self.assertEqual(chosen, cap)
                self.assertIn(why, reason)

    def test_tickets_only_on_the_classic_engine_over_rdma(self):
        """TENT, a transport other than RDMA, and Ascend keep synchronous sends;
        Mooncake reads MC_USE_TENT as set unless it is 0, false, off or no."""
        engine = MooncakeTransferEngine.__new__(MooncakeTransferEngine)
        engine.engine = SimpleNamespace(submit_scatter_write=MagicMock())
        for env, supported in (
            ({}, True),
            ({"MC_USE_TENT": "off"}, True),
            ({"MC_USE_TENT": "1"}, False),
            ({"MC_USE_TEV1": "yes"}, False),
            ({"MOONCAKE_PROTOCOL": "tcp"}, False),
            ({"ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "1"}, False),
        ):
            with self.subTest(env=env), patch.dict(os.environ, env):
                for name in ("MC_USE_TENT", "MC_USE_TEV1"):
                    if name not in env:
                        os.environ.pop(name, None)
                self.assertEqual(engine.supports_scatter_write, supported)
        engine.engine = SimpleNamespace()
        self.assertFalse(engine.supports_scatter_write)

    def test_only_an_engine_with_instance_ids_pins_a_write(self):
        """A process's instance id, and a write's expected_instance, come
        from the engine only when it has get_instance_id (Mooncake pst10): an
        older engine gives "" and gets no expected_instance, and no engine
        gets an empty one."""
        pin = "d" * 32
        for pinned in (False, True):
            with self.subTest(pinned=pinned):
                inner = SimpleNamespace(
                    get_rpc_port=lambda: 16000,
                    submit_scatter_write=MagicMock(),
                    submit_scatter_write_arrays=MagicMock(),
                )
                if pinned:
                    inner.get_instance_id = lambda: "c" * 32
                mooncake = SimpleNamespace(TransferEngine=lambda: inner)
                with (
                    patch.dict(
                        sys.modules,
                        {
                            "mooncake": ModuleType("mooncake"),
                            "mooncake.engine": mooncake,
                        },
                    ),
                    patch.dict(os.environ, {"MC_FORCE_TCP": "1"}),
                    patch.object(MooncakeTransferEngine, "initialize"),
                ):
                    engine = MooncakeTransferEngine("127.0.0.1")
                self.assertEqual(engine.get_instance_id(), "c" * 32 if pinned else "")
                arrays = [np.zeros(1, dtype=np.uint64)] * 3
                lists = [[0], [8], [0], [8], [[0]], [[0]], [[8]]]
                for instance in ("", pin):
                    engine.submit_scatter_write_arrays(
                        "s", *arrays, expected_instance=instance
                    )
                    engine.submit_scatter_write("s", *lists, expected_instance=instance)
                expected = [{}, {"expected_instance": pin} if pinned else {}]
                for submit in (
                    inner.submit_scatter_write_arrays,
                    inner.submit_scatter_write,
                ):
                    self.assertEqual(
                        [call.kwargs for call in submit.call_args_list], expected
                    )

    def test_a_rooms_ticket_writes_name_the_decode_process_it_came_from(self):
        """Each ticket write of a room names the Mooncake instance its decode
        rank had registered as when the room arrived. Another process that
        registers at that address later is a new decode: the old room's writes
        still name the old process, and their failure fails that room only,
        not the new decode's session or rooms. A failed write of the new
        process fails its session."""
        old, new = "a" * 32, "b" * 32
        for arrays in (False, True):
            with self.subTest(arrays=arrays):
                engine = TicketEngine(lambda session: None, arrays=arrays)
                manager = self._manager(engine, {1: ["d1"], 2: ["d1"], 3: ["d1"]})
                registration = vars(manager.decode_kv_args_table["d1"])
                arrived, manager.transfer_infos = manager.transfer_infos, {}
                manager.__dict__.update(
                    _kv_layout_mismatch=lambda info: None,
                    _validate_peer_state_layout=lambda info: (True, None),
                    check_peer_aux_buffer_count=MagicMock(),
                    _import_peer=lambda session, info: manager._peers[session],
                    state_strides_validated=set(),
                    _on_transfer_info_ready=MagicMock(),
                )
                for room, instance in ((1, old), (2, new), (3, new)):
                    MooncakeKVManager._publish_peer_registration(
                        manager,
                        "d1",
                        SimpleNamespace(
                            **{**registration, "mooncake_instance_id": instance}
                        ),
                    )
                    MooncakeKVManager._on_transfer(manager, arrived[room]["d1"])

                self._send(manager, 1, 2, 3)

                self.assertEqual(engine.instances, [old, new, new])
                engine.writes[0][1].finish(-1)
                self.wait_until(lambda: manager.request_status[1] == KVPoll.Failed)
                engine.writes[1][1].finish(0)
                self.wait_until(lambda: manager.request_status[2] == KVPoll.Success)
                self.assertFalse(manager.failed_sessions)
                engine.writes[2][1].finish(-1)
                self.wait_until(lambda: "d1" in manager.failed_sessions)
                self.assertEqual(manager.request_status[3], KVPoll.Failed)

    @staticmethod
    def _manager(engine, rooms, *, slice_budget=None, kv=(1000,), staging=()):
        """A prefill sending one 8-byte KV range per chunk to each decode
        session of rooms[room], through `engine`'s tickets."""
        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        sessions = sorted(
            {s for room_sessions in rooms.values() for s in room_sessions}
        )
        manager.__dict__.update(
            enable_trace=False,
            enable_staging=False,
            enable_deferred_decode_kv_release=False,
            is_mla_backend=True,
            is_hybrid_mla_backend=False,
            kv_shard_state_peer_only=False,
            bootstrap_port=8998,
            _staging_outstanding=defaultdict(int),
            request_status={room: KVPoll.WaitingForInput for room in rooms},
            session_lock=Lock(),
            session_failures=defaultdict(int),
            failed_session_probes={},
            _reprobing={},
            _trial_reprobe_s={},
            failed_session_probe_interval=30.0,
            failed_session_probe_max_interval=300.0,
            failed_session_idle_timeout=600.0,
            failed_sessions=set(),
            _dead_sessions=set(),
            state_layout_rejections={},
            req_to_decode_prefix_len={},
            kv_args=SimpleNamespace(kv_data_ptrs=list(kv)),
            validate_aux_buffers=MagicMock(),
            _get_dsa_cache_transfer_skip_flags=lambda info: (False, False),
            decode_kv_args_table={
                session: SimpleNamespace(
                    endpoint="127.0.0.1",
                    dst_port=9000 + i,
                    requires_dcp_relayout=False,
                    dst_kv_ptrs=[5000],
                    dst_kv_layer_ids=None,
                    dst_kv_item_len=8,
                    dst_attn_tp_size=1,
                    dst_aux_ptrs=[],
                    dst_aux_item_lens=None,
                    num_draft_entries=None,
                    mooncake_instance_id="",
                )
                for i, session in enumerate(sessions)
            },
            transfer_infos={
                room: {
                    session: TransferInfo(
                        room=room,
                        endpoint="127.0.0.1",
                        dst_port=7000 + i,
                        mooncake_session_id=session,
                        dst_kv_indices=np.array([0, 1], dtype=np.int32),
                        dst_aux_index=0,
                        dst_state_indices=[],
                        required_dst_info_num=len(room_sessions),
                        is_dummy=False,
                    )
                    for i, session in enumerate(room_sessions)
                }
                for room, room_sessions in rooms.items()
            },
        )

        def set_status(*, bootstrap_room, status=KVPoll.Failed, **kwargs):
            manager.request_status[bootstrap_room] = status

        manager.conclude_failure = MagicMock(side_effect=set_status)
        manager.conclude_transfer = MagicMock(side_effect=set_status)
        manager.check_status = lambda room: manager.request_status[room]
        attach_mooncake_transport(
            manager,
            engine,
            kv=kv,
            staging=staging,
            peer_kv=[5000],
            peer_staging=0x100000,
            sessions=sessions,
        )
        attach_ticket_sender(manager, slice_budget=slice_budget)

        def send_kvcache(session, *args, **kwargs):
            copy = Copy(
                src=manager._local_keys.kv[0],
                dst=manager._peers[session].keys.kv[0],
                ranges=np.array([[0, 0, 8]], dtype=np.uint64),
            )
            return MooncakeKVManager._transfer_copies(manager, session, [copy])

        manager.send_kvcache = MagicMock(side_effect=send_kvcache)
        return manager

    @staticmethod
    def _scheduler(*chunks):
        queue = TransferScheduler(
            max_inflight_per_target=1, target_of=lambda chunk: chunk.room
        )
        for chunk in chunks:
            queue.put(chunk)
        return queue

    @staticmethod
    def _chunk(room, *, last=True, page=0):
        return TransferKVChunk(
            room,
            np.array([page], dtype=np.int32),
            slice(page, page + 1),
            last,
            None,
            None,
        )

    def test_two_dead_decodes_hold_no_worker_and_delay_no_other_decode(self):
        """One worker sends a room to each of three decode ranks, two of which
        never answer: it returns once it submitted, the live rank's room
        succeeds meanwhile, and the dead ranks' rooms fail once their sessions
        are found dead. Their tickets stay parked until they drain."""
        dead = ("d1", "d2")
        engine = TicketEngine(lambda session: None if session in dead else 0)
        manager = self._manager(engine, {1: ["d1"], 2: ["d2"], 3: ["d3"]})
        queue = self._scheduler(*(self._chunk(room) for room in (1, 2, 3)))
        queue.close()

        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())

        self.assertEqual([s for s, _, _ in engine.writes], ["d1", "d2", "d3"])
        self.wait_until(lambda: manager.request_status[3] == KVPoll.Success)
        self.assertEqual(manager.request_status[1], KVPoll.WaitingForInput)
        self.assertEqual(manager.request_status[2], KVPoll.WaitingForInput)

        manager.failed_sessions.update(dead)
        self.wait_until(
            lambda: (
                manager.request_status[1] == manager.request_status[2] == KVPoll.Failed
            )
        )
        sender = manager._ticket_sender
        self.assertTrue(sender.has_parked(1) and sender.has_parked(2))
        self.assertEqual(queue._rooms, {})
        for session in dead:
            engine.tickets(session)[0].finish(-1)
        self.wait_until(lambda: not sender.has_undrained())
        self.assertFalse(sender.has_parked(1) or sender.has_parked(2))
        self.assertEqual(manager._staging_outstanding, {})

    @patch(
        "sglang.srt.disaggregation.common.staging_buffer.gather_all_layers_to_staging"
    )
    @patch(
        "sglang.srt.disaggregation.common.staging_handler.get_schedule",
        return_value=SimpleNamespace(chunked_prefill_size=1),
    )
    def test_a_decode_finds_no_staging_buffer_and_still_sends(self, _schedule, _gather):
        """Two decodes that never answer, not yet found dead, hold both staging
        buffers: a third decode's room writes straight from the KV pages instead
        of waiting for one, and succeeds while they still hold them."""
        dead = ("d1", "d2")
        engine = TicketEngine(lambda session: None if session in dead else 0)
        k, v = (torch.zeros((2, 1, 4), dtype=torch.int16) for _ in range(2))
        buffers = [
            SimpleNamespace(fits=lambda size: True, get_ptr=lambda ptr=ptr: ptr)
            for ptr in (0x9000, 0xA000)
        ]
        manager = self._manager(
            engine,
            {1: ["d1"], 2: ["d2"], 3: ["d3"]},
            kv=(k.data_ptr(), v.data_ptr()),
            staging=(0x9000, 0xA000),
        )
        for infos in manager.transfer_infos.values():
            for info in infos.values():
                info.staging = SimpleNamespace(offsets=[0], rounds=[0], ends=[64])
        for registration in manager.decode_kv_args_table.values():
            vars(registration).update(
                dst_tp_rank=0,
                staging_base_ptr=0x100000,
                staging_total_size=4096,
                staging=None,
            )
        vars(manager.kv_args).update(
            main_kv_page_row=None, engine_rank=0, total_kv_head_num=2
        )
        vars(manager).update(
            enable_staging=True,
            is_mla_backend=False,
            attn_tp_size=2,
            pp_size=1,
            kv_buffer_tensors={"k_buffers": [k], "v_buffers": [v], "page_size": 1},
            send_chunk_ready=MagicMock(),
            _is_watermark_ready=lambda *args: True,
            _staging_leases=LeasePool(buffers),
        )
        queue = self._scheduler(*(self._chunk(room) for room in (1, 2, 3)))
        queue.close()

        MooncakeKVManager.transfer_worker(
            manager, queue, MagicMock(), staging_buffer=buffers[0]
        )

        bases = {s: ranges["local_bases"] for s, _, ranges in engine.writes}
        self.assertEqual(
            bases,
            {"d1": [0x9000], "d2": [0xA000], "d3": [k.data_ptr(), v.data_ptr()]},
        )
        self.wait_until(lambda: manager.request_status[3] == KVPoll.Success)
        self.assertEqual(manager.request_status[1], KVPoll.WaitingForInput)
        self.assertEqual(manager.request_status[2], KVPoll.WaitingForInput)
        self.assertIsNone(manager._staging_leases.lease())
        for session in dead:
            engine.tickets(session)[0].finish(0)
        self.wait_until(
            lambda: all(s == KVPoll.Success for s in manager.request_status.values())
        )
        leases = [manager._staging_leases.lease() for _ in range(3)]
        self.assertCountEqual(leases, buffers + [None])

    def test_a_room_sends_its_next_chunk_once_every_rank_has_the_last_one(self):
        """A room's next chunk goes out only after every decode rank has the
        previous one, and its Success only after every rank has its last one."""
        engine = TicketEngine(lambda session: None)
        manager = self._manager(engine, {1: ["d1", "d2"]})
        queue = self._scheduler(
            self._chunk(1, last=False, page=0), self._chunk(1, last=True, page=1)
        )
        worker = Thread(
            target=MooncakeKVManager.transfer_worker,
            args=(manager, queue, MagicMock()),
            daemon=True,
        )
        worker.start()
        try:
            for chunk in range(2):
                self.wait_until(lambda: len(engine.writes) == 2 * (chunk + 1))
                for session in ("d1", "d2"):
                    time.sleep(0.05)
                    self.assertEqual(len(engine.writes), 2 * (chunk + 1))
                    self.assertEqual(manager.request_status[1], KVPoll.WaitingForInput)
                    engine.tickets(session)[chunk].finish(0)
            self.wait_until(lambda: manager.request_status[1] == KVPoll.Success)
        finally:
            queue.close()
            worker.join(10)
        self.assertFalse(worker.is_alive())
        manager.conclude_transfer.assert_called_once()

    def test_a_write_over_the_slice_cap_queues_for_its_rank_not_a_worker(self):
        """A write that would pass its rank's slice cap waits in that rank's
        queue: the worker goes on, another rank is not held, and the rank's
        waiter submits it once the write ahead of it drained."""
        engine = TicketEngine(lambda session: None)
        budget = PeerSliceBudget(1, 4, peer_failed=lambda peer: False)
        manager = self._manager(
            engine, {1: ["d1"], 2: ["d1"], 3: ["d2"]}, slice_budget=budget
        )
        queue = self._scheduler(*(self._chunk(room) for room in (1, 2, 3)))
        queue.close()

        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())

        self.assertEqual([s for s, _, _ in engine.writes], ["d1", "d2"])
        engine.tickets("d1")[0].finish(0)
        self.wait_until(lambda: len(engine.tickets("d1")) == 2)
        for _, ticket, _ in engine.writes:
            ticket.finish(0)
        self.wait_until(
            lambda: all(s == KVPoll.Success for s in manager.request_status.values())
        )
        self.assertEqual(budget.waits, 1)

    def _send(self, manager, *rooms):
        queue = self._scheduler(*(self._chunk(room) for room in rooms))
        queue.close()
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())

    def test_a_decode_that_exits_fails_its_rooms_at_once_and_is_fenced_once(self):
        """Once the exit watcher's probe confirms a decode rank dead, its posted
        and queued writes' rooms fail on that thread, without waiting for the
        tickets: the queued write is dropped unsent, the posted one stays parked
        until it drains. Repeated signals of the same death fence it once."""
        engine = TicketEngine(lambda session: None, probe=lambda session: -1)
        budget = PeerSliceBudget(1, 4, peer_failed=lambda peer: False)
        manager = self._manager(engine, {1: ["d1"], 2: ["d1"]}, slice_budget=budget)
        self._send(manager, 1, 2)
        sender = manager._ticket_sender
        self.assertEqual(len(engine.writes), 1)

        with self.assertLogs("sglang.srt.disaggregation.mooncake") as logs:
            manager._confirm_decode_dead("tcp://127.0.0.1:9000", time.monotonic())

        self.assertEqual(manager.request_status, {1: KVPoll.Failed, 2: KVPoll.Failed})
        self.assertTrue(sender.has_parked(1))
        self.assertFalse(sender.has_parked(2))
        self.assertEqual(engine.fenced, ["d1"])
        lines = [r.getMessage() for r in logs.records]
        self.assertTrue(
            any("d1 is dead: tcp://127.0.0.1:9000 disc" in m for m in lines)
        )
        self.assertTrue(any("2 rooms, 1 tickets parked, 1 queued" in m for m in lines))
        manager._confirm_decode_dead("tcp://127.0.0.1:9000", time.monotonic())
        manager._on_stalled_session_probe_failed("d1", -1, 1.0)
        self.assertEqual(engine.fenced, ["d1"])

        with self.assertLogs("sglang.srt.disaggregation.mooncake") as logs:
            engine.tickets("d1")[0].finish(-1)
            self.wait_until(lambda: not sender.has_parked(1))
        self.assertTrue(
            any(
                "Parked tickets of decode session d1 drained: 1" in m
                for m in logs.output
            )
        )
        self.assertEqual(len(engine.writes), 1)

    @patch.object(send_tickets, "_STALL_PROBE_S", 0.05)
    def test_a_decode_whose_writes_stall_is_probed_and_failed_without_an_exit(self):
        """No exit signal comes (a lost host): a rank with writes in flight and
        none done is probed, and fails with its rooms only once the probe fails.
        A rank that answers its probe keeps its rooms."""
        engine = TicketEngine(
            lambda session: None, probe=lambda session: -102 if session == "d1" else 0
        )
        manager = self._manager(engine, {1: ["d1"], 2: ["d2"]})

        self._send(manager, 1, 2)

        self.wait_until(lambda: manager.request_status[1] == KVPoll.Failed)
        self.assertEqual(engine.fenced, ["d1"])
        self.assertEqual(manager._dead_sessions, {"d1"})
        time.sleep(0.2)
        self.assertEqual(manager.request_status[2], KVPoll.WaitingForInput)
        engine.tickets("d2")[0].finish(0)
        self.wait_until(lambda: manager.request_status[2] == KVPoll.Success)
        engine.tickets("d1")[0].finish(-1)
        self.wait_until(lambda: not manager._ticket_sender.has_undrained())

    @patch.object(send_tickets, "_STALL_PROBE_S", 0.05)
    def test_a_rank_wrongly_found_dead_sends_again_once_it_answers(self):
        """A live rank whose writes stall and whose probe fails once is taken
        for dead; it is probed again a second later, answers, and its next room
        is sent and succeeds."""
        probes = iter([-1])
        engine = TicketEngine(
            lambda session: None, probe=lambda session: next(probes, 0)
        )
        manager = self._manager(engine, {1: ["d1"], 2: ["d1"]})
        self._send(manager, 1)
        self.wait_until(lambda: manager.request_status[1] == KVPoll.Failed)
        found_dead = time.monotonic()
        engine.tickets("d1")[0].finish(-1)

        self.wait_until(lambda: "d1" not in manager.failed_sessions)
        engine.outcome = lambda session: 0
        self._send(manager, 2)
        self.wait_until(lambda: manager.request_status[2] == KVPoll.Success)

        self.assertLess(time.monotonic() - found_dead, 1.5)
        self.assertFalse(manager._dead_sessions or manager._reprobing)

    @patch.object(send_tickets, "_STALL_PROBE_S", 10.0)
    @patch("sglang.srt.disaggregation.mooncake.conn._FIRST_REPROBE_S", 0.1)
    @patch("sglang.srt.disaggregation.mooncake.conn._MAX_REPROBE_S", 0.4)
    def test_a_rank_that_answers_probes_but_fails_writes_is_retried_less_often(self):
        """A decode rank whose probe answers while its writes fail (TCP up,
        RDMA down) is revived at each answer, but until a write to it
        completes, each new failure waits twice as long before its first
        probe, up to the cap. A completed write resets the wait."""
        probed_at, waits = [], []
        engine = TicketEngine(
            lambda session: None,
            probe=lambda session: probed_at.append(time.monotonic()) or 0,
        )
        manager = self._manager(engine, {room: ["d1"] for room in range(1, 7)})

        def send(room, rc):
            self._send(manager, room)
            finished_at = time.monotonic()
            engine.writes[-1][1].finish(rc)
            if rc == 0:
                self.wait_until(lambda: manager.request_status[room] == KVPoll.Success)
                self.wait_until(lambda: "d1" not in manager._trial_reprobe_s)
                return
            self.wait_until(lambda: manager.request_status[room] == KVPoll.Failed)
            self.wait_until(lambda: "d1" not in manager.failed_sessions)
            waits.append(probed_at[-1] - finished_at)

        for room, rc in ((1, -1), (2, -1), (3, -1), (4, -1), (5, 0), (6, -1)):
            send(room, rc)

        self.assertEqual(len(probed_at), 5)
        for wait, expected in zip(waits, (0.1, 0.2, 0.4, 0.4, 0.1)):
            self.assertGreaterEqual(wait, expected)
            self.assertLess(wait, expected + 0.2)

    def test_send_counts_are_logged_only_when_they_change(self):
        engine = TicketEngine(lambda session: None)
        manager = self._manager(engine, {1: ["d1"]})
        manager.__dict__.update(
            _stopped=False,
            executors=[None] * 2,
            _transfer_scheduler=self._scheduler(),
        )
        thread = Thread(target=manager._log_send_stats)
        with (
            patch(
                "sglang.srt.disaggregation.mooncake.conn._SEND_STATS_INTERVAL_S", 0.01
            ),
            self.assertLogs("sglang.srt.disaggregation.mooncake.conn", "DEBUG") as logs,
        ):
            thread.start()
            time.sleep(0.1)
            self._send(manager, 1)
            time.sleep(0.1)
            manager._stopped = True
            manager._transfer_scheduler = None
            thread.join(5)
        records = [r for r in logs.records if "Ticket sends" in r.getMessage()]
        lines = [r.getMessage().split("Ticket sends: ")[1] for r in records]
        self.assertEqual(len(lines), len(set(lines)))
        self.assertTrue(all(r.levelname == "DEBUG" for r in records))
        self.assertEqual(
            (lines[0], lines[-1]),
            (
                "0 of 2 workers busy, 0 waiters, 0 writes posted, 0 submitting, "
                "0 pending, 0 parked in 0 rooms, 0 sessions failed",
                "0 of 2 workers busy, 1 waiters, 1 writes posted, 0 submitting, "
                "0 pending, 0 parked in 0 rooms, 0 sessions failed",
            ),
        )
        engine.tickets("d1")[0].finish(0)

    def test_with_tickets_a_message_a_decode_cannot_take_yet_goes_later_in_order(
        self,
    ):
        """With tickets no thread waits on a decode socket, and no message is
        lost: one the socket refuses waits in its endpoint's outbox, whose own
        sender sends it and every later one in order; an idle outbox sends on
        the caller. Without tickets sends block as before."""
        endpoint = "tcp://127.0.0.1:1"

        class Socket:
            def __init__(self, refusals):
                self.refusals, self.sent = refusals, []

            def poll(self, timeout, flags):
                return True

            def send_multipart(self, parts, flags):
                if self.refusals:
                    self.refusals -= 1
                    raise zmq.Again()
                self.sent.append((parts[0], current_thread().name))

        sock = Socket(refusals=3)
        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager._connect = MagicMock(return_value=sock)
        manager._socket_send_locks = {endpoint: Lock()}
        manager._ticket_sender = MagicMock()
        manager._decode_outboxes = DecodeOutboxes(connect=manager._connect)
        self.addCleanup(manager._decode_outboxes.close)

        start = time.monotonic()
        for message in (b"chunk ready", b"success"):
            MooncakeKVManager._send_multipart_locked(manager, endpoint, [message])
        self.assertLess(time.monotonic() - start, 0.1)
        self.wait_until(lambda: len(sock.sent) == 2)
        sender = f"MooncakeDecodeOutbox-{endpoint}"
        self.assertEqual(sock.sent, [(b"chunk ready", sender), (b"success", sender)])
        MooncakeKVManager._send_multipart_locked(manager, endpoint, [b"next"])
        self.assertEqual(sock.sent[-1], (b"next", current_thread().name))

        manager._decode_outboxes = None
        sync = manager._connect.return_value = MagicMock()
        MooncakeKVManager._send_multipart_locked(manager, endpoint, [b"z"])
        sync.send_multipart.assert_called_once_with([b"z"])

    def test_a_decode_wrongly_found_dead_gets_its_queued_messages_in_order(self):
        """A live decode that reads slowly is taken for dead: the Success queued
        for it before, and the Failed of the room failed with it, stay queued
        while it is failed and reach it in order once it reads again."""
        engine = TicketEngine(lambda session: 0)
        manager = self._manager(engine, {1: ["d1"]})
        endpoint, reading, sent = "tcp://127.0.0.1:9000", Event(), []
        sock = MagicMock()
        sock.poll.side_effect = lambda timeout, flags: reading.wait(timeout / 1000)

        def send_multipart(parts, flags):
            if not reading.is_set():
                raise zmq.Again()
            sent.append(parts[0])

        sock.send_multipart.side_effect = send_multipart
        manager._decode_outboxes = DecodeOutboxes(
            connect=lambda endpoint, is_ipv6: sock
        )
        self.addCleanup(manager._decode_outboxes.close)
        manager._decode_outboxes.put(endpoint, [b"success 1"], is_ipv6=False)
        manager._mark_session_dead("d1", signal="a probe failed")
        manager._decode_outboxes.put(endpoint, [b"failed 2"], is_ipv6=False)
        time.sleep(0.3)
        self.assertEqual(len(manager._decode_outboxes._outboxes[endpoint].messages), 2)

        self.wait_until(lambda: "d1" not in manager.failed_sessions)
        reading.set()
        self.wait_until(lambda: len(sent) == 2)
        self.assertEqual(sent, [b"success 1", b"failed 2"])

    def test_an_outbox_is_dropped_only_when_its_decode_is_replaced_or_gone(self):
        """Messages queued for a decode rank are dropped when another launch of
        that decode registers at its endpoint, or when its socket drops and no
        decode is registered there; its sender ends."""
        engine = TicketEngine(lambda session: 0, probe=lambda session: -1)
        manager = self._manager(engine, {1: ["d1"]})
        manager.decode_kv_args_table["d1"].decode_instance_id = "launch-1"
        sock = MagicMock()
        sock.poll.side_effect = lambda timeout, flags: time.sleep(timeout / 1000)
        sock.send_multipart.side_effect = zmq.Again()
        outboxes = manager._decode_outboxes = DecodeOutboxes(
            connect=lambda endpoint, is_ipv6: sock
        )
        self.addCleanup(outboxes.close)
        registered, unknown = "tcp://127.0.0.1:9000", "tcp://127.0.0.1:9999"
        for endpoint in (registered, unknown):
            outboxes.put(endpoint, [b"m"], is_ipv6=False)
        senders = [outboxes._outboxes[e].sender for e in (registered, unknown)]
        same, other = (
            SimpleNamespace(
                endpoint="127.0.0.1", dst_port=9000, decode_instance_id=launch
            )
            for launch in ("launch-1", "launch-2")
        )

        with manager.session_lock:
            manager._forget_replaced_decode("d1", same)
        self.assertIn(registered, outboxes._outboxes)
        with self.assertLogs(
            "sglang.srt.disaggregation.mooncake.decode_outbox", "WARNING"
        ) as logs:
            with manager.session_lock:
                manager._forget_replaced_decode("d1", other)
            manager._confirm_decode_dead(unknown, time.monotonic())
        self.assertIn("in place of launch-1", logs.output[0])
        self.assertIn("no decode registered there", logs.output[1])
        for sender in senders:
            sender.join(5)
            self.assertFalse(sender.is_alive())
        self.assertFalse(outboxes._outboxes)
        self.assertFalse(manager.failed_sessions)

    def test_a_decode_registering_while_its_endpoint_is_cleared_keeps_its_messages(
        self,
    ):
        """The socket to an endpoint with no decode registered drops, and a
        decode registers there while the drop is handled: what was queued
        before is dropped, what is queued for the new decode is kept."""
        engine = TicketEngine(lambda session: 0)
        manager = self._manager(engine, {1: ["d1"]})
        sock = MagicMock()
        sock.poll.side_effect = lambda timeout, flags: time.sleep(timeout / 1000)
        sock.send_multipart.side_effect = zmq.Again()
        outboxes = manager._decode_outboxes = DecodeOutboxes(
            connect=lambda endpoint, is_ipv6: sock
        )
        self.addCleanup(outboxes.close)
        endpoint = "tcp://127.0.0.1:9999"
        outboxes.put(endpoint, [b"old"], is_ipv6=False)

        def register():
            with manager.session_lock:
                manager.decode_kv_args_table["d2"] = SimpleNamespace(
                    endpoint="127.0.0.1", dst_port=9999
                )
            outboxes.put(endpoint, [b"new"], is_ipv6=False)

        registrar, remove = Thread(target=register), outboxes.remove

        def remove_after_a_registration(endpoint, *, reason):
            registrar.start()
            registrar.join(0.3)
            remove(endpoint, reason=reason)

        outboxes.remove = remove_after_a_registration
        manager._confirm_decode_dead(endpoint, time.monotonic())
        registrar.join(5)

        self.assertEqual(
            [parts for parts, _ in outboxes._outboxes[endpoint].messages], [[b"new"]]
        )

    class _Scatter:
        """A write whose submit waits for `gate`, when given."""

        expected_instance = ""

        def __init__(self, name, gate=None):
            self.name, self.gate, self.ticket = name, gate, FakeTicket()
            self.submitting = Event()

    class _Transport:
        """Posts _Scatters, recording their names, and drains their tickets
        as MooncakeTransport does."""

        wait = MooncakeTransport.wait

        def __init__(self):
            self.posted = []
            self.submitted_by = {}

        def submit(self, scatter):
            scatter.submitting.set()
            if scatter.gate is not None:
                scatter.gate.wait(10)
            self.posted.append(scatter.name)
            self.submitted_by[scatter.name] = current_thread().name
            return MooncakeHandle(Result(Status.PENDING), ticket=scatter.ticket)

    def _sender(self, *, failed=frozenset(), on_write_failed=None):
        """A sender with a cap of 10 slices per decode rank; the rooms it
        reports drained."""
        transport, drained = self._Transport(), []
        sender = TicketSender(
            transport=transport,
            slice_budget=PeerSliceBudget(10, 1, peer_failed=lambda peer: False),
            session_failed=failed.__contains__,
            on_write_failed=on_write_failed or MagicMock(),
            on_room_drained=drained.append,
            init_waiter=lambda: None,
            probe=lambda session_id: 0,
            on_probe_failed=MagicMock(),
        )
        return sender, transport, drained

    def test_a_write_still_being_submitted_holds_back_its_rooms_ack(self):
        """A failed chunk concludes while one of its writes, admitted from its
        rank's slice-cap queue, is still being submitted: the room counts that
        write as one that may still land until it drained."""
        sender, transport, drained = self._sender()
        group, concluded = SendGroup(7), Event()
        a1, a2, b1 = (
            self._Scatter("A1"),
            self._Scatter("A2", gate=Event()),
            self._Scatter("B1"),
        )
        sender.submit(group, "A", a1, slices=8)
        sender.submit(group, "A", a2, slices=8)  # over the cap: queued
        sender.submit(group, "B", b1, slices=1)
        sender.seal(group, lambda g: concluded.set())
        a1.ticket.finish(0)
        self.assertTrue(a2.submitting.wait(10))
        b1.ticket.finish(-1)

        self.assertTrue(concluded.wait(10))
        self.assertIsNotNone(group.failure)
        self.assertTrue(sender.has_parked(7))
        a2.gate.set()
        self.wait_until(lambda: "A2" in transport.posted)
        self.assertTrue(sender.has_parked(7))
        self.assertEqual(drained, [])
        a2.ticket.finish(0)
        self.wait_until(lambda: drained == [7])
        self.assertFalse(sender.has_parked(7))

    def test_a_write_sent_as_its_rank_fails_is_dropped_not_stranded(self):
        """A rank's write fails while another worker sends it a chunk, before
        the failure is reported: that chunk's write is not queued for good,
        every room with a write to the rank concludes as failed, and the rank
        takes writes again once revived."""
        failed, conclusions = set(), []
        g1, g2, g3 = SendGroup(1), SendGroup(2), SendGroup(3)

        def on_write_failed(session_id, reason):
            # Another worker sends a chunk to the rank, then G2's worker seals.
            sender.submit(g3, "A", self._Scatter("A3"), slices=1)
            sender.seal(g3, conclusions.append)
            sender.seal(g2, conclusions.append)
            failed.add(session_id)

        sender, transport, _ = self._sender(
            failed=failed, on_write_failed=on_write_failed
        )
        a1 = self._Scatter("A1")
        sender.submit(g1, "A", a1, slices=9)
        sender.seal(g1, conclusions.append)
        sender.submit(g2, "A", self._Scatter("P1"), slices=9)  # over the cap: queued
        a1.ticket.finish(-1)

        self.wait_until(lambda: len(conclusions) == 3)
        self.assertEqual(sorted(g.room for g in conclusions), [1, 2, 3])
        self.assertTrue(all(g.failure for g in conclusions))
        self.assertEqual(transport.posted, ["A1"])
        self.assertFalse(sender.has_undrained())

        failed.clear()
        sender.revive("A")
        a4 = self._Scatter("A4")
        a4.ticket.finish(0)
        g4 = SendGroup(4)
        sender.submit(g4, "A", a4, slices=1)
        sender.seal(g4, conclusions.append)
        self.wait_until(lambda: len(conclusions) == 4)
        self.assertIsNone(g4.failure)

    def test_a_waiter_that_raises_fails_its_rooms_and_is_replaced(self):
        """A waiter that raises fails the rooms writing to its rank; a new one
        drains what is in flight, the rank serves later rooms, and the rank is
        forgotten once idle."""
        sender, transport, drained = self._sender()
        wait, raised = transport.wait, []

        def wait_raising_once(handle, *, timeout_s):
            if not raised:
                raised.append(handle)
                raise RuntimeError("drain broke")
            return wait(handle, timeout_s=timeout_s)

        transport.wait = wait_raising_once
        a1, a2, conclusions = self._Scatter("A1"), self._Scatter("A2"), []
        a2.ticket.finish(0)
        g1, g2 = SendGroup(1), SendGroup(2)
        with (
            patch.object(send_tickets, "_WAITER_IDLE_S", 0.05),
            self.assertLogs(send_tickets.logger, "ERROR"),
        ):
            sender.submit(g1, "A", a1, slices=1)
            sender.seal(g1, conclusions.append)
            self.wait_until(lambda: conclusions == [g1])
            self.assertIn("raised", g1.failure)
            self.assertTrue(sender.has_parked(1))
            a1.ticket.finish(0)
            self.wait_until(lambda: drained == [1])

            sender.submit(g2, "A", a2, slices=1)
            sender.seal(g2, conclusions.append)
            self.wait_until(lambda: len(conclusions) == 2)
            self.assertIsNone(g2.failure)
            self.wait_until(lambda: not sender._sessions)

    def test_only_a_ranks_own_waiter_submits_to_it(self):
        """A failed chunk drops its write queued for rank B; the write queued
        behind it, which now fits, is submitted by B's own waiter, not by the
        waiter of rank A that concluded the chunk."""
        sender, transport, _ = self._sender()
        g1, g2, g3 = SendGroup(1), SendGroup(2), SendGroup(3)
        b1, a1, b2, b3 = (self._Scatter(name) for name in ("B1", "A1", "B2", "B3"))
        sender.submit(g1, "B", b1, slices=5)
        sender.submit(g2, "A", a1, slices=1)
        sender.submit(g2, "B", b2, slices=10)  # over the cap: queued
        sender.submit(g3, "B", b3, slices=1)  # queued behind B2
        for group in (g1, g2, g3):
            sender.seal(group, lambda group: None)

        a1.ticket.finish(-1)

        self.wait_until(lambda: "B3" in transport.posted)
        self.assertEqual(transport.submitted_by["B3"], "MooncakeTicketWaiter-B")
        self.assertNotIn("B2", transport.posted)
        b1.ticket.finish(0)
        b3.ticket.finish(0)
        self.wait_until(lambda: not sender.has_undrained())

    def test_a_rank_revived_before_its_sends_are_failed_stays_revived(self):
        """A revive (here a new registration) between a rank's blacklisting and
        its fail_session wins: the late fail_session fails nothing, the room in
        flight succeeds and the next room is sent."""
        engine = TicketEngine(lambda session: None)
        manager = self._manager(engine, {1: ["d1"], 2: ["d1"]})
        self._send(manager, 1)
        fail_session = manager._ticket_sender.fail_session

        def revived_first(session_id, reason):
            with manager.session_lock:
                manager._unblacklist_session(session_id)
            fail_session(session_id, reason)

        manager._ticket_sender.fail_session = revived_first
        manager._mark_session_dead("d1", signal="a probe failed")
        engine.tickets("d1")[0].finish(0)
        self.wait_until(lambda: manager.request_status[1] == KVPoll.Success)
        engine.outcome = lambda session: 0
        self._send(manager, 2)
        self.wait_until(lambda: manager.request_status[2] == KVPoll.Success)
        self.assertFalse(manager.failed_sessions)

    def test_a_write_from_before_a_rank_failed_fails_only_its_room_after_revival(
        self,
    ):
        """A write posted before its rank failed fails after the rank was
        revived: it fails its own room only, not a room started after the
        revival, and does not fail the rank again."""
        failed, conclusions = set(), []
        on_write_failed = MagicMock()
        sender, _, _ = self._sender(failed=failed, on_write_failed=on_write_failed)
        old, new = self._Scatter("D1"), self._Scatter("D2")
        g21, g23 = SendGroup(21), SendGroup(23)
        sender.submit(g21, "D", old, slices=1)
        sender.seal(g21, conclusions.append)
        failed.add("D")
        self.wait_until(lambda: conclusions == [g21])
        failed.clear()
        sender.revive("D")
        new.ticket.finish(0)
        sender.submit(g23, "D", new, slices=1)
        sender.seal(g23, conclusions.append)

        old.ticket.finish(-1)

        self.wait_until(lambda: len(conclusions) == 2)
        self.assertIsNone(g23.failure)
        on_write_failed.assert_not_called()
        self.wait_until(lambda: not sender.has_undrained())
        self.assertFalse(sender.has_parked(21))

    @patch.object(send_tickets, "_GIVEN_UP_RETRY_S", 0.01)
    def test_a_ticket_its_waiter_keeps_raising_on_is_set_aside_until_it_drains(
        self,
    ):
        """A waiter that raises on the same ticket again and again sets that
        ticket aside after a few tries, and the rank's later tickets drain. The
        set-aside one keeps its room parked and its slices held until it drains
        on the side; a write waiting for those slices then goes."""
        sender, transport, drained = self._sender()
        a1, a2, a3 = self._Scatter("A1"), self._Scatter("A2"), self._Scatter("A3")
        wait, raising, conclusions = transport.wait, Event(), []
        raising.set()

        def wait_raising_on_a1(handle, *, timeout_s):
            if raising.is_set() and handle.ticket is a1.ticket:
                raise RuntimeError("drain broke")
            return wait(handle, timeout_s=timeout_s)

        transport.wait = wait_raising_on_a1
        a2.ticket.finish(0)
        g1, g2, g3 = SendGroup(1), SendGroup(2), SendGroup(3)
        with self.assertLogs(send_tickets.logger, "ERROR") as logs:
            sender.submit(g1, "A", a1, slices=8)
            sender.submit(g2, "A", a2, slices=1)
            for group in (g1, g2):
                sender.seal(group, conclusions.append)
            self.wait_until(lambda: len(conclusions) == 2 and drained == [2])
        self.assertTrue(sender.has_parked(1))
        self.assertEqual(sum("raised;" in line for line in logs.output), 3)
        self.assertIn("Gave up on a ticket of decode session A", logs.output[-1])

        sender.submit(g3, "A", a3, slices=9)  # 8 of the cap's 10 still held
        sender.seal(g3, conclusions.append)
        time.sleep(0.1)
        self.assertNotIn("A3", transport.posted)
        raising.clear()
        a1.ticket.finish(0)
        self.wait_until(lambda: "A3" in transport.posted)
        self.assertEqual(drained, [2, 1])
        a3.ticket.finish(0)
        self.wait_until(lambda: len(conclusions) == 3)
        self.assertIsNone(g3.failure)
        self.assertFalse(sender.has_undrained())

    def test_array_and_list_scatter_writes_send_the_same_fragments(self):
        """With the engine's array form a scatter write carries prepare_all's
        uint64 arrays, and the same (local, remote, length) fragments as the
        list form: for page rows, a staging ring, a DCP pack buffer and a TP-up
        gather scratch. A room sends through it end to end."""

        def page_rows(peer, keys):
            return [
                Copy(
                    src=keys.kv[layer],
                    dst=peer.keys.kv[layer],
                    ranges=copy_ranges(
                        (src * width, dst * width, pages * width)
                        for src, dst, pages in ((3, 0, 3), (9, 3, 2), (20, 8, 4))
                    ),
                )
                for layer, width in ((0, 64), (1, 32))
            ] + [Copy(src=keys.kv[1], dst=peer.keys.kv[1], ranges=copy_ranges([]))]

        def staging(peer, staging_keys):
            return [
                Copy(
                    src=staging_keys[0x9000],
                    dst=PEER_STAGING_KEY,
                    ranges=copy_ranges([(0, 0x40, 4096), (4096, 0x2040, 512)]),
                )
            ]

        def dcp(peer, staging_keys):
            return [
                Copy(
                    src=staging_keys[0xA000],
                    dst=peer.keys.kv[0],
                    ranges=copy_ranges((i * 8, (2 * i + 1) * 8, 8) for i in range(6)),
                )
            ]

        blocks = [(0x2010, 0x9000, 8), (0x2000, 0xA000, 4)]
        fragments = {}
        for arrays in (False, True):
            engine = TicketEngine(arrays=arrays)
            stub = SimpleNamespace(failed_sessions=set())
            attach_mooncake_transport(
                stub,
                engine,
                kv=(0x10000, 0x20000),
                staging=(0x9000, 0xA000),
                peer_kv=(0x100000, 0x200000),
                peer_staging=0x300000,
                sessions=("d1",),
            )
            attach_ticket_sender(stub)
            transport, peer = stub.transport, stub._peers["d1"]
            writes = {
                "page rows": transport.prepare_scatter(
                    remote=peer.remote, copies=page_rows(peer, stub._local_keys)
                ),
                "staging": transport.prepare_scatter(
                    remote=peer.remote, copies=staging(peer, stub._staging_keys)
                ),
                "dcp": transport.prepare_scatter(
                    remote=peer.remote, copies=dcp(peer, stub._staging_keys)
                ),
                "tp-up": transport.prepare_raw(session_id="d1", blocks=blocks),
            }
            for write in writes.values():
                transport.submit(write)
            self.assertEqual(
                ["local_addrs" in ranges for _, _, ranges in engine.writes],
                [arrays] * len(writes),
            )
            fragments[arrays] = {
                path: scatter_triples(ranges)
                for path, (_, _, ranges) in zip(writes, engine.writes)
            }
        self.assertEqual(fragments[True], fragments[False])
        self.assertEqual(fragments[True]["tp-up"], blocks)
        self.assertEqual(len(fragments[True]["page rows"]), 6)

        engine = TicketEngine(arrays=True)
        manager = self._manager(engine, {1: ["d1"]})
        self._send(manager, 1)
        self.wait_until(lambda: manager.request_status[1] == KVPoll.Success)
        [(_, _, ranges)] = engine.writes
        self.assertEqual(scatter_triples(ranges), [(1000, 5000, 8)])

    def test_a_raw_write_gives_its_source_back_once_drained(self):
        """A write of absolute addresses (a TP-up gather scratch) submits one
        range based at its lowest source address, the decode addresses as
        offsets from 0, and returns the scratch only once its ticket drained."""
        engine = TicketEngine(lambda session: None)
        manager = self._manager(engine, {1: ["d1"]})
        group = send_context.group = SendGroup(1, instances={"d1": ""})
        give_back = MagicMock()
        try:
            MooncakeKVManager._send_raw_blocks(
                manager,
                "d1",
                [(0x2010, 0x9000, 8), (0x2000, 0xA000, 4)],
                give_back=give_back,
            )
        finally:
            send_context.group = None
        manager._ticket_sender.seal(group, MagicMock())

        [(_, ticket, ranges)] = engine.writes
        self.assertEqual(
            ranges,
            dict(
                local_bases=[0x2000],
                local_capacities=[0x18],
                remote_bases=[0],
                remote_capacities=[0xA004],
                local_offsets=[[0x10, 0]],
                remote_offsets=[[0x9000, 0xA000]],
                lengths=[[8, 4]],
            ),
        )
        time.sleep(0.05)
        give_back.assert_not_called()
        ticket.finish(0)
        self.wait_until(lambda: give_back.called)


class TestMooncakeScatteredPages(unittest.TestCase):
    SRC = np.array([3, 4, 5, 9, 10, 20, 21, 22, 23, 40], dtype=np.int32)
    DST = np.array([0, 1, 2, 3, 4, 8, 9, 10, 11, 12], dtype=np.int32)
    DEVICE_DST = np.array([30, 31, 32, 50, 51, 52, 53, 54, 70, 71], dtype=np.int32)
    LAYERS = [(1000, 5000, 10), (2000, 6000, 20)]

    def _sent(self, *, custom_pool, max_batch, device_dst):
        manager = TestMooncakeTransferBatching._make_manager(
            enable_custom_mem_pool=custom_pool, max_batch_indices=max_batch
        )
        with concurrent.futures.ThreadPoolExecutor() as executor:
            ret = MooncakeKVManager._send_kvcache_generic(
                manager,
                mooncake_session_id="session",
                item_lens=[10, 20],
                prefill_data_indices=self.SRC,
                dst_data_indices=self.DST,
                executor=executor,
                dst_device_data_indices=self.DEVICE_DST if device_dst else None,
                dst_device_entries={1} if device_dst else None,
                src_keys=manager._local_keys.kv,
                dst_keys=manager._peers["session"].keys.kv,
            )
        self.assertEqual(ret, 0)
        return [c.args[1:4] for c in manager.engine.batch_transfer_sync.call_args_list]

    def _expected(self, *, layers, lo, hi, device_dst):
        srcs, dsts, lens = [], [], []
        for src_ptr, dst_ptr, item_len in layers:
            dst = self.DEVICE_DST if device_dst and dst_ptr == 6000 else self.DST
            src_groups, dst_groups = group_concurrent_contiguous(
                self.SRC[lo:hi], dst[lo:hi]
            )
            for g, h in zip(src_groups, dst_groups):
                srcs.append(src_ptr + g[0] * item_len)
                dsts.append(dst_ptr + h[0] * item_len)
                lens.append(len(g) * item_len)
        return (srcs, dsts, lens)

    def test_batched_branches_send_one_block_per_run(self):
        for max_batch in (0, 4):
            for device_dst in (False, True):
                with self.subTest(max_batch=max_batch, device_dst=device_dst):
                    step = max_batch or self.SRC.size
                    self.assertEqual(
                        self._sent(
                            custom_pool=False,
                            max_batch=max_batch,
                            device_dst=device_dst,
                        ),
                        [
                            self._expected(
                                layers=self.LAYERS,
                                lo=lo,
                                hi=lo + step,
                                device_dst=device_dst,
                            )
                            for lo in range(0, self.SRC.size, step)
                        ],
                    )

    def test_custom_pool_branch_sends_one_block_per_run_per_layer(self):
        for device_dst in (False, True):
            with self.subTest(device_dst=device_dst):
                self.assertCountEqual(
                    self._sent(custom_pool=True, max_batch=4, device_dst=device_dst),
                    [
                        self._expected(
                            layers=[layer],
                            lo=0,
                            hi=self.SRC.size,
                            device_dst=device_dst,
                        )
                        for layer in self.LAYERS
                    ],
                )

    def test_a_negative_page_index_raises(self):
        """A negative page id must raise, not wrap to a huge uint64 offset."""
        negative = self.DST.copy()
        negative[3] = -1
        for dst, device_dst in ((negative, None), (self.DST, negative)):
            with self.subTest(device_dst=device_dst is not None):
                manager = TestMooncakeTransferBatching._make_manager(
                    enable_custom_mem_pool=False, max_batch_indices=0
                )
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    with self.assertRaises(OverflowError):
                        MooncakeKVManager._send_kvcache_generic(
                            manager,
                            mooncake_session_id="session",
                            item_lens=[10, 20],
                            prefill_data_indices=self.SRC,
                            dst_data_indices=dst,
                            executor=executor,
                            dst_device_data_indices=device_dst,
                            dst_device_entries=None if device_dst is None else {1},
                            src_keys=manager._local_keys.kv,
                            dst_keys=manager._peers["session"].keys.kv,
                        )
                manager.engine.batch_transfer_sync.assert_not_called()


class TestMiniMaxStateTransfer(CustomTestCase):
    def test_index_truncates_but_dense_rejects_mismatched_page_lists(self):
        """Legacy index transfers copy the common prefix; incomplete dense KV must fail."""

        def copy_bytes(session, blocks):
            for src, dst, length in blocks:
                ctypes.memmove(dst, src, length)
            return 0

        for state in (StateType.MINIMAX_INDEX_K, StateType.MINIMAX_DENSE_KV):
            for src_pages, dst_pages in (([1], [0]), ([1, 2], [0]), ([1], [0, 2])):
                with self.subTest(state=state, src=src_pages, dst=dst_pages):
                    src = np.arange(3, dtype=np.int32)
                    dst = np.full(3, -1, dtype=np.int32)
                    manager = MooncakeKVManager.__new__(MooncakeKVManager)
                    manager.kv_args = SimpleNamespace(
                        state_types=[state],
                        state_data_ptrs=[[src.ctypes.data]],
                        state_item_lens=[[src.itemsize]],
                        state_dim_per_tensor=[[]],
                        state_layer_ids=[[]],
                    )
                    attach_mooncake_transport(
                        manager,
                        engine_writes(copy_bytes),
                        state=[[src.ctypes.data]],
                        peer_state=[[dst.ctypes.data]],
                        sessions=("cpu",),
                    )
                    manager.pp_size = manager.attn_tp_size = 1
                    manager.is_mla_backend = manager.is_hybrid_mla_backend = False
                    manager.enable_custom_mem_pool = False
                    manager.max_transfer_batch_indices = 0
                    peer = SimpleNamespace(
                        dst_state_data_ptrs=[[dst.ctypes.data]],
                        dst_state_item_lens=[[dst.itemsize]],
                        dst_state_dim_per_tensor=[[]],
                        dst_state_layer_ids=[[]],
                        dst_attn_tp_size=1,
                    )
                    kwargs = dict(
                        req=SimpleNamespace(
                            mooncake_session_id="cpu", dst_state_indices=[dst_pages]
                        ),
                        prefill_state_indices=[src_pages],
                        executor=None,
                        target_rank_registration_info=peer,
                    )
                    if state == StateType.MINIMAX_DENSE_KV and len(src_pages) != len(
                        dst_pages
                    ):
                        with self.assertRaisesRegex(
                            RuntimeError, "state index length mismatch"
                        ):
                            manager.maybe_send_extra(**kwargs)
                        np.testing.assert_array_equal(dst, [-1, -1, -1])
                    else:
                        self.assertEqual(manager.maybe_send_extra(**kwargs), 0)
                        np.testing.assert_array_equal(dst, [1, -1, -1])

    @staticmethod
    def _copy_bytes(session, blocks):
        for src, dst, length in blocks:
            ctypes.memmove(dst, src, length)
        return 0

    def _pp_stage_manager(self, state, src_layers, src_layer_ids, dst_layers):
        src_ptrs = [layer.ctypes.data for layer in src_layers]
        dst_ptrs = [layer.ctypes.data for layer in dst_layers]
        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.kv_args = SimpleNamespace(
            state_types=[state],
            state_data_ptrs=[src_ptrs],
            state_item_lens=[[src_layers[0].itemsize] * len(src_layers)],
            state_dim_per_tensor=[[]],
            state_layer_ids=[src_layer_ids],
        )
        attach_mooncake_transport(
            manager,
            engine_writes(self._copy_bytes),
            state=[src_ptrs],
            peer_state=[dst_ptrs],
            sessions=("cpu",),
        )
        manager.pp_size = 2
        manager.attn_tp_size = 1
        manager.is_mla_backend = manager.is_hybrid_mla_backend = False
        manager.enable_custom_mem_pool = False
        manager.max_transfer_batch_indices = 0
        return manager

    def test_pp_stage_pairs_compact_entries_with_decode_by_layer_id(self):
        """A PP stage's compact entries land in the decode entries of the same layers."""
        # Decode (PP1) registers layers 0..3; this prefill stage owns layers 2..3.
        cases = {
            StateType.MINIMAX_INDEX_K: ([2, 3], [0, 1, 2, 3]),
            # Dense KV registers K entries, then V entries.
            StateType.MINIMAX_DENSE_KV: ([2, 3, 2, 3], [0, 1, 2, 3, 0, 1, 2, 3]),
        }
        for state, (src_ids, dst_ids) in cases.items():
            with self.subTest(state=state):
                src_layers = [
                    np.full(4, 10 * (i + 1), dtype=np.int32)
                    for i in range(len(src_ids))
                ]
                dst_layers = [np.full(4, -1, dtype=np.int32) for _ in dst_ids]
                manager = self._pp_stage_manager(state, src_layers, src_ids, dst_layers)
                peer = SimpleNamespace(
                    dst_state_data_ptrs=[[layer.ctypes.data for layer in dst_layers]],
                    dst_state_item_lens=[[dst_layers[0].itemsize] * len(dst_ids)],
                    dst_state_dim_per_tensor=[[]],
                    dst_state_layer_ids=[dst_ids],
                    dst_attn_tp_size=1,
                )
                ret = manager.maybe_send_extra(
                    req=SimpleNamespace(
                        mooncake_session_id="cpu", dst_state_indices=[[0, 3]]
                    ),
                    prefill_state_indices=[[1, 2]],
                    executor=None,
                    target_rank_registration_info=peer,
                )
                self.assertEqual(ret, 0)
                expected = [np.full(4, -1, dtype=np.int32) for _ in dst_ids]
                pending = list(range(len(dst_ids)))
                for i, layer_id in enumerate(src_ids):
                    j = next(j for j in pending if dst_ids[j] == layer_id)
                    pending.remove(j)
                    expected[j][[0, 3]] = 10 * (i + 1)
                for got, want in zip(dst_layers, expected):
                    np.testing.assert_array_equal(got, want)

    def test_pp_stage_rejects_decode_peer_without_layer_ids(self):
        src_layers = [np.zeros(2, dtype=np.int32) for _ in range(2)]
        dst_layers = [np.full(2, -1, dtype=np.int32) for _ in range(4)]
        manager = self._pp_stage_manager(
            StateType.MINIMAX_INDEX_K, src_layers, [2, 3], dst_layers
        )
        peer = SimpleNamespace(
            dst_state_data_ptrs=[[layer.ctypes.data for layer in dst_layers]],
            dst_state_item_lens=[[4] * 4],
            dst_state_dim_per_tensor=[[]],
            dst_state_layer_ids=[[]],
            dst_attn_tp_size=1,
        )
        with self.assertRaisesRegex(RuntimeError, "Layer metadata"):
            manager.maybe_send_extra(
                req=SimpleNamespace(mooncake_session_id="cpu", dst_state_indices=[[0]]),
                prefill_state_indices=[[1]],
                executor=None,
                target_rank_registration_info=peer,
            )
        for layer in dst_layers:
            np.testing.assert_array_equal(layer, [-1, -1])


class TestDraftHeadPacker(unittest.TestCase):
    def test_writes_unpacked_when_every_buffer_is_lent(self):
        """With every pack buffer lent, maybe to writes to dead decodes, the
        packer writes the pages straight from the draft KV, the same bytes at
        the same decode pages as packing, instead of waiting for a buffer."""
        page_size, dst_base = 2, 0x50000
        # [slot, head, head_dim]: 4 heads of 4 bytes.
        tensor = torch.randint(-(2**15), 2**15, (8, 4, 2)).to(torch.int16)
        packer = object.__new__(DraftHeadPacker)
        vars(packer).update(
            _tensors=[tensor],
            _page_size=page_size,
            _pages_per_batch=1,
            _free=Queue(),
            _lend=True,
        )
        src_pages, dst_pages = np.array([3, 1]), np.array([0, 2])
        writes = []

        ret = packer.send(
            src_page_indices=src_pages,
            dst_page_indices=dst_pages,
            jobs=[
                DraftEntryJob(entry=0, dst_base_ptr=dst_base, head_start=1, num_heads=2)
            ],
            transfer=lambda src, dst, lengths: (
                writes.extend(zip(src, dst, lengths)) or 0
            ),
        )

        self.assertEqual(ret, 0)
        memory = tensor.view(torch.uint8).numpy().tobytes()
        sent = bytearray(64)
        for src, dst, length in writes:
            src -= tensor.data_ptr()
            sent[dst - dst_base : dst - dst_base + length] = memory[src : src + length]
        # What packing lays out per decode page: [token, the job's heads, head bytes].
        picked = (
            tensor.view(torch.uint8)
            .view(-1, page_size, 4, 4)[:, :, 1:3]
            .index_select(0, torch.from_numpy(src_pages))
        )
        packed = bytearray(64)
        page_bytes = picked[0].numel()
        for page, dst_page in zip(picked, dst_pages):
            start = dst_page * page_bytes
            packed[start : start + page_bytes] = page.numpy().tobytes()
        self.assertEqual(sent, packed)


class TestDcpDraftHeadTransfer(unittest.TestCase):
    def test_transfers_draft_heads_to_logical_destination_rows(self):
        for src_tp, dst_tp in ((4, 8), (8, 4), (8, 8), (4, 32), (32, 4)):
            for custom_pool in (False, True):
                for batch_size in (0, 37):
                    with self.subTest(
                        src_tp=src_tp,
                        dst_tp=dst_tp,
                        custom_pool=custom_pool,
                        batch_size=batch_size,
                    ):
                        self._check_transfer(src_tp, dst_tp, custom_pool, batch_size)

    def test_rejects_pure_mla_with_unequal_draft_head_widths(self):
        for src_tp, dst_tp in ((4, 8), (8, 4)):
            with self.subTest(src_tp=src_tp, dst_tp=dst_tp):
                with self.assertRaisesRegex(ValueError, "dummy prefill senders"):
                    self._check_transfer(src_tp, dst_tp, False, 37, pure_mla=True)

    def test_sliced_draft_stops_after_failed_batch(self):
        self._check_transfer(4, 8, False, 37, fail_draft=True)

    def _check_transfer(
        self, src_tp, dst_tp, custom_pool, batch_size, fail_draft=False, pure_mla=False
    ):
        page_size, tokens, heads, head_bytes = 64, 249, 16, 4
        src_width, dst_width = (
            max(1, heads // src_tp) * head_bytes,
            max(1, heads // dst_tp) * head_bytes,
        )
        src_pages = np.array([1, 3, 4, 7], dtype=np.int32)
        logical = np.arange(tokens)
        src_rows = src_pages[logical // page_size] * page_size + logical % page_size
        expected = (
            np.arange(tokens * heads * head_bytes, dtype=np.int64)
            .reshape(tokens, heads, head_bytes)
            .astype(np.uint8)
        )
        for dst_rank in range(dst_tp):
            dst_buffers = {
                base: np.zeros(16384 * max(8, dst_width), dtype=np.uint8)
                for base in (1000000, 2000000, 3000000, 4000000)
            }
            source_ranks = (
                range(dst_rank * src_tp // dst_tp, (dst_rank + 1) * src_tp // dst_tp)
                if src_tp >= dst_tp
                else [dst_rank * src_tp // dst_tp]
            )
            for src_rank in source_ranks:
                src_head_start = (src_rank // max(1, src_tp // heads)) * max(
                    1, heads // src_tp
                )
                source = np.zeros(1024 * src_width, dtype=np.uint8)
                source.reshape(-1, src_width)[src_rows] = expected[
                    :, src_head_start : src_head_start + max(1, heads // src_tp)
                ].reshape(tokens, src_width)
                target = np.zeros(1024 * 8, dtype=np.uint8)
                target.reshape(-1, 8)[src_rows] = (
                    np.arange(tokens * 8).reshape(tokens, 8).astype(np.uint8)
                )
                src_buffers = {10000: target, 100000: source, 200000: source}

                failed_batches = []

                def transfer(
                    session, blocks, src_buffers=src_buffers, dst_buffers=dst_buffers
                ):
                    draft_blocks = [block for block in blocks if block[1] >= 3000000]
                    if fail_draft and draft_blocks:
                        failed_batches.append(draft_blocks)
                        return 17
                    if batch_size and src_width != dst_width:
                        self.assertLessEqual(
                            len(draft_blocks), batch_size * (1 if custom_pool else 2)
                        )
                    for src, dst, size in blocks:
                        src_base = max(base for base in src_buffers if base <= src)
                        dst_base = max(base for base in dst_buffers if base <= dst)
                        dst_buffers[dst_base][
                            dst - dst_base : dst - dst_base + size
                        ] = src_buffers[src_base][
                            src - src_base : src - src_base + size
                        ]
                    return 0

                manager = MooncakeKVManager.__new__(MooncakeKVManager)
                manager.__dict__.update(
                    is_mla_backend=pure_mla,
                    kv_args=SimpleNamespace(
                        page_size=page_size,
                        kv_layer_ids=[47, 93, 93],
                        kv_data_ptrs=[10000, 100000, 200000],
                        num_draft_entries=2,
                        engine_rank=src_rank + 2 * src_tp,
                    ),
                    attn_tp_size=src_tp,
                    max_transfer_batch_indices=batch_size,
                    enable_custom_mem_pool=custom_pool,
                    _await_transfer_futures=lambda futures: max(
                        f.result() for f in futures
                    ),
                )
                attach_mooncake_transport(
                    manager,
                    engine_writes(transfer),
                    kv=[10000, 100000, 200000],
                    peer_kv=[1000000, 2000000, 3000000, 4000000],
                )
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    result = MooncakeKVManager.send_kvcache_dcp(
                        manager,
                        "session",
                        src_pages,
                        [1000000, 2000000, 3000000, 4000000],
                        np.array([2], dtype=np.int32),
                        dcp_token_item_lens=[8, src_width, src_width],
                        dst_dcp_size=dst_tp,
                        dst_dcp_rank=dst_rank,
                        src_page_offset=0,
                        decode_prefix_len=0,
                        num_kv_tokens=tokens,
                        executor=executor,
                        dst_layer_ids=[3, 47, 93, 93],
                        dst_kv_item_lens=[
                            page_size * 8,
                            page_size * 8,
                            page_size * dst_tp * dst_width,
                            page_size * dst_tp * dst_width,
                        ],
                        dst_tp_rank=dst_rank,
                        dst_attn_tp_size=dst_tp,
                    )
                if fail_draft:
                    self.assertEqual(result, -1)
                    self.assertEqual(len(failed_batches), 1)
                    return
                self.assertEqual(result, 0)
            dst_head_start = (dst_rank // max(1, dst_tp // heads)) * max(
                1, heads // dst_tp
            )
            for base in (3000000, 4000000):
                actual = dst_buffers[base].reshape(-1, dst_width)[
                    2 * page_size * dst_tp + logical
                ]
                np.testing.assert_array_equal(
                    actual,
                    expected[
                        :,
                        dst_head_start : dst_head_start + max(1, heads // dst_tp),
                    ].reshape(tokens, dst_width),
                )
            owned = np.arange(dst_rank, tokens, dst_tp)
            actual_target = dst_buffers[2000000].reshape(-1, 8)[
                2 * page_size + owned // dst_tp
            ]
            np.testing.assert_array_equal(
                actual_target,
                np.arange(tokens * 8).reshape(tokens, 8).astype(np.uint8)[owned],
            )
            self.assertFalse(dst_buffers[1000000].any())


class TestDcpCollapsedDraftPack(CustomTestCase):
    def test_collapsed_draft_is_packed_with_the_target_rows(self):
        """A DCP-collapsed draft must reach the decode in page runs, not one block per token."""
        page_size, dcp, tokens, width = 4, 2, 8, 8
        src_pages = np.array([1, 3], dtype=np.int32)
        draft = np.arange(16 * width, dtype=np.uint8)
        buffers = {
            10000: np.zeros(16 * width, dtype=np.uint8),
            20000: draft,
            500000: np.zeros(4 * tokens * width, dtype=np.uint8),
            1000000: np.zeros(16 * width, dtype=np.uint8),
            2000000: np.zeros(16 * width, dtype=np.uint8),
        }

        def view(addr, size):
            base = max(b for b in buffers if b <= addr)
            return buffers[base][addr - base : addr - base + size]

        def pack(
            *, kv_data_ptrs, src_token_indices, token_item_lens, pack_offset_bytes, **_
        ):
            ptrs = []
            addr = 500000 + pack_offset_bytes
            for ptr, item_len in zip(kv_data_ptrs, token_item_lens):
                ptrs.append(addr)
                for row in src_token_indices:
                    view(addr, item_len)[:] = view(ptr + int(row) * item_len, item_len)
                    addr += item_len
            return ptrs, np.arange(src_token_indices.size, dtype=np.int64)

        draft_blocks = []

        def transfer(session, blocks):
            draft_blocks.extend(block for block in blocks if block[1] >= 2000000)
            for src, dst, size in blocks:
                view(dst, size)[:] = view(src, size)
            return 0

        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.__dict__.update(
            is_mla_backend=True,
            kv_args=SimpleNamespace(
                page_size=page_size,
                kv_layer_ids=[],
                kv_data_ptrs=[10000, 20000],
                num_draft_entries=1,
                engine_rank=0,
            ),
            attn_tp_size=1,
            max_transfer_batch_indices=0,
            enable_custom_mem_pool=False,
            get_mla_kv_ptrs_with_pp=lambda src, dst, *_: (src, dst, len(src)),
        )
        # The pack buffer is registered as staging at 500000.
        attach_mooncake_transport(
            manager,
            engine_writes(transfer),
            kv=[10000, 20000],
            staging=[500000],
            peer_kv=[1000000, 2000000],
        )
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.try_pack_dcp_src",
                side_effect=lambda **kwargs: pack(**{"pack_offset_bytes": 0, **kwargs}),
            ),
            concurrent.futures.ThreadPoolExecutor() as executor,
        ):
            result = MooncakeKVManager.send_kvcache_dcp(
                manager,
                "session",
                src_pages,
                [1000000, 2000000],
                np.array([2], dtype=np.int32),
                dcp_token_item_lens=[width, width],
                dst_dcp_size=dcp,
                dst_dcp_rank=1,
                src_page_offset=0,
                decode_prefix_len=0,
                num_kv_tokens=tokens,
                executor=executor,
                dst_layer_ids=[],
                pack_buffer=SimpleNamespace(get_ptr=lambda: 500000),
                draft_rows_collapsed=True,
            )
        self.assertEqual(result, 0)
        owned = np.arange(1, tokens, dcp)
        src_rows = src_pages[owned // page_size] * page_size + owned % page_size
        np.testing.assert_array_equal(
            buffers[2000000].reshape(-1, width)[
                2 * page_size : 2 * page_size + owned.size
            ],
            draft.reshape(-1, width)[src_rows],
        )
        self.assertEqual(len(draft_blocks), 1)


class TestDcpDsaIndexKTransfer(unittest.TestCase):
    def test_moves_keys_and_scales_to_owner_rows(self):
        page_size, value_bytes, scale_bytes, dcp = 64, 8, 4, 8
        page_bytes = page_size * (value_bytes + scale_bytes)
        tokens = 300
        src_pages = np.array([1, 3, 4, 7, 9], dtype=np.int32)
        logical = np.arange(tokens)
        src_rows = src_pages[logical // page_size] * page_size + logical % page_size
        keys = (np.arange(tokens * value_bytes) % 251).astype(np.uint8)
        keys = keys.reshape(tokens, value_bytes)
        scales = (np.arange(tokens * scale_bytes) % 241 + 1).astype(np.uint8)
        scales = scales.reshape(tokens, scale_bytes)

        def write(buf, rows, k, sc):
            pages = buf.reshape(-1, page_bytes)
            for row, key, scale in zip(rows, k, sc):
                page, off = divmod(int(row), page_size)
                pages[page, off * value_bytes : (off + 1) * value_bytes] = key
                start = page_size * value_bytes + off * scale_bytes
                pages[page, start : start + scale_bytes] = scale

        for dst_rank in range(dcp):
            with self.subTest(dst_rank=dst_rank):
                layers = {500000: None, 600000: None}
                src_buffers = {10000: np.zeros(1024 * 8, dtype=np.uint8)}
                for base in layers:
                    src = np.zeros(16 * page_bytes, dtype=np.uint8)
                    write(src, src_rows, keys, scales)
                    src_buffers[base] = src
                dst_buffers = {
                    base: np.zeros(8 * page_bytes, dtype=np.uint8)
                    for base in (1000000, 5000000, 6000000)
                }

                def transfer(session, blocks):
                    for src, dst, size in blocks:
                        src_base = max(b for b in src_buffers if b <= src)
                        dst_base = max(b for b in dst_buffers if b <= dst)
                        dst_buffers[dst_base][
                            dst - dst_base : dst - dst_base + size
                        ] = src_buffers[src_base][
                            src - src_base : src - src_base + size
                        ]
                    return 0

                manager = MooncakeKVManager.__new__(MooncakeKVManager)
                manager.__dict__.update(
                    is_mla_backend=False,
                    kv_args=SimpleNamespace(
                        page_size=page_size,
                        kv_layer_ids=[],
                        kv_data_ptrs=[10000],
                        num_draft_entries=0,
                        engine_rank=0,
                        dsa_index_k_replicated_on_decode=False,
                        dsa_index_k_token_bytes=(value_bytes, scale_bytes),
                        state_types=[StateType.DSA],
                        state_data_ptrs=[[500000, 600000]],
                        state_item_lens=[[page_bytes, page_bytes]],
                    ),
                    attn_tp_size=8,
                    max_transfer_batch_indices=0,
                    enable_custom_mem_pool=False,
                    get_mla_kv_ptrs_with_pp=lambda src, dst, *_: (src, dst, len(src)),
                )
                attach_mooncake_transport(
                    manager,
                    engine_writes(transfer),
                    kv=[10000],
                    state=[[500000, 600000]],
                    peer_kv=[1000000],
                    peer_state=[[5000000, 6000000]],
                )
                index_k = manager.dsa_index_k_dcp_entries(
                    SimpleNamespace(
                        mooncake_session_id="session",
                        dst_state_data_ptrs=[[5000000, 6000000]],
                        dst_state_item_lens=[[page_bytes, page_bytes]],
                    )
                )
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    result = MooncakeKVManager.send_kvcache_dcp(
                        manager,
                        "session",
                        src_pages,
                        [1000000],
                        np.array([2], dtype=np.int32),
                        dcp_token_item_lens=[8],
                        dst_dcp_size=dcp,
                        dst_dcp_rank=dst_rank,
                        src_page_offset=0,
                        decode_prefix_len=0,
                        num_kv_tokens=tokens,
                        executor=executor,
                        dst_layer_ids=[],
                        dsa_index_k=index_k,
                    )
                self.assertEqual(result, 0)
                owned = np.arange(dst_rank, tokens, dcp)
                expected = np.zeros(8 * page_bytes, dtype=np.uint8)
                write(
                    expected, 2 * page_size + owned // dcp, keys[owned], scales[owned]
                )
                for base in (5000000, 6000000):
                    np.testing.assert_array_equal(dst_buffers[base], expected)


class TestDcpVectorizedDescriptors(CustomTestCase):
    def test_units_match_python_groups_on_random_layouts(self):
        rng = np.random.default_rng(7)
        for n in (0, 1, 2, 63, 64, 65, 1000):
            for _ in range(5):
                # Runs of random length with random jumps, as page-mapped rows are.
                src = np.cumsum(rng.choice([1, 1, 1, 5, -40], size=n)) + 10**6
                dst = np.cumsum(rng.choice([1, 1, 1, 1, 9], size=n)) + 10**5
                with self.subTest(n=n):
                    expected = group_units(*group_concurrent_contiguous(src, dst))
                    actual = contiguous_units(src, dst)
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(actual.dtype, np.dtype(np.uint64))
                    if n == 0:
                        self.assertEqual(actual.shape, (0, 3))
        with self.assertRaisesRegex(ValueError, "equal-length"):
            contiguous_units(np.arange(3), np.arange(4))


class TestDcpPackLifetime(CustomTestCase):
    def test_failed_transfer_drains_before_pack_buffer_reuse(self):
        """A failed layer must not release the pack buffer while another transfer reads it."""
        manager = TestMooncakeTransferBatching._make_manager(
            enable_custom_mem_pool=True
        )
        manager.kv_args = SimpleNamespace(
            page_size=1, kv_layer_ids=[], kv_data_ptrs=[1000, 2000], num_draft_entries=0
        )
        source = np.array([11], dtype=np.uint8)
        observed = []
        running, release = Event(), Event()

        def transfer(session, blocks):
            if blocks[0][0] == 1000:
                self.assertTrue(running.wait(10))
                return 17
            running.set()
            self.assertTrue(release.wait(10))
            observed.append(int(source[0]))
            return 0

        def send(executor):
            result = MooncakeKVManager.send_kvcache_dcp(
                manager,
                "session",
                np.array([0, 1], dtype=np.int32),
                [5000, 6000],
                np.array([0], dtype=np.int32),
                dcp_token_item_lens=[1, 1],
                dst_dcp_size=2,
                dst_dcp_rank=0,
                src_page_offset=0,
                decode_prefix_len=0,
                num_kv_tokens=2,
                executor=executor,
                dst_layer_ids=[],
                pack_buffer=SimpleNamespace(get_ptr=lambda: 1000),
            )
            source[0] = 22
            return result

        # try_pack_dcp_src is patched to pack at 1000 and 2000, inside the
        # pack buffer registered at 1000.
        attach_mooncake_transport(
            manager,
            engine_writes(transfer),
            kv=[1000, 2000],
            staging=[1000],
            peer_kv=[5000, 6000],
        )
        with (
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.try_pack_dcp_src",
                return_value=([1000, 2000], np.array([0], dtype=np.int64)),
            ),
            concurrent.futures.ThreadPoolExecutor(max_workers=2) as transfers,
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as worker,
        ):
            future = worker.submit(send, transfers)
            try:
                self.assertTrue(running.wait(10))
                with self.assertRaises(concurrent.futures.TimeoutError):
                    future.result(timeout=1)
            finally:
                release.set()
            self.assertEqual(future.result(timeout=10), -1)
        self.assertEqual(observed, [11])


class TestMooncakeEarlySend(CustomTestCase):
    def test_sender_queues_event_once_without_waiting_on_scheduler(self):
        for last in (False, True):
            with self.subTest(last=last):
                ready = MagicMock()
                manager = MagicMock()
                sender = object.__new__(MooncakeKVSender)
                vars(sender).update(
                    kv_mgr=manager,
                    bootstrap_room=1,
                    aux_index=0,
                    trace_ctx=MagicMock(),
                    conclude_state=None,
                    _transfer_start_time=None,
                    _next_send_wait_event=ready,
                    _prepare_send_indices=lambda ids, state: (
                        ids,
                        slice(0, 1),
                        last,
                        False,
                    ),
                    _record_transfer_indices=MagicMock(),
                )
                indices_ready = MagicMock()
                sender.send([0], indices_event=indices_ready)
                kwargs = manager.add_transfer_request.call_args.kwargs
                self.assertIs(kwargs["wait_event"], ready)
                self.assertIs(kwargs["indices_event"], indices_ready)
                ready.synchronize.assert_not_called()
                indices_ready.synchronize.assert_not_called()
                sender.send([1])
                kwargs = manager.add_transfer_request.call_args.kwargs
                self.assertIsNone(kwargs["wait_event"])
                self.assertIsNone(kwargs["indices_event"])

    @staticmethod
    def _worker(event, rooms=(1,), **chunk_fields):
        chunk = TransferKVChunk(
            rooms[0], [0], slice(0, 1), False, None, None, wait_event=event
        )
        vars(chunk).update(chunk_fields)
        queue = _closed_scheduler(chunk)
        peer = SimpleNamespace(
            is_dummy=False,
            endpoint="127.0.0.1",
            dst_port=80,
            mooncake_session_id="peer",
            mooncake_instance_id="",
            dst_device_kv_indices=None,
            dst_kv_indices=[10],
        )
        registration = SimpleNamespace(
            requires_dcp_relayout=False,
            dst_kv_ptrs=[1000],
            dst_kv_layer_ids=[0],
            dst_kv_item_len=16,
            dst_attn_tp_size=1,
            dst_aux_ptrs=[2000],
            dst_aux_item_lens=[16],
            num_draft_entries=None,
            decode_instance_id=None,
        )
        manager = SimpleNamespace(
            enable_trace=False,
            enable_staging=False,
            enable_deferred_decode_kv_release=True,
            _staging_outstanding=defaultdict(int),
            request_status={room: KVPoll.WaitingForInput for room in rooms},
            transfer_infos={room: {"peer": peer} for room in rooms},
            _prefill_unique_rank=lambda: 0,
            session_lock=Lock(),
            failed_sessions=set(),
            # Read under session_lock alongside failed_sessions on every
            # non-dummy req, and invoked by the worker's except path.
            state_layout_rejections={},
            failed_session_probes={},
            session_failures=defaultdict(int),
            conclude_failure=MagicMock(),
            _poison_unsettled_send=MagicMock(),
            poison_deferred_ack_room=MagicMock(),
            decode_kv_args_table={"peer": registration},
            _get_dsa_cache_transfer_skip_flags=lambda reg: (False, False),
            kv_args=SimpleNamespace(kv_data_ptrs=[1]),
            is_mla_backend=True,
            send_kvcache=MagicMock(return_value=0),
            _maybe_ack_drained_abort=MagicMock(),
            validate_aux_buffers=MagicMock(),
            bootstrap_port=8998,
            note_send_finished=MagicMock(),
            send_ticket=False,
            _dcp_pack_leases=None,
            _reprobing=None,
            _trial_reprobe_s=None,
        )
        manager.check_status = lambda room: manager.request_status[room]
        for name in (
            "_blacklist_session",
            "_add_staging_outstanding",
            "_pop_staging_outstanding",
            "_finish_chunk",
            "_after_writes",
            "_fail_chunk",
            "_succeed_dummy",
        ):
            setattr(manager, name, partial(getattr(MooncakeKVManager, name), manager))
        return manager, queue

    def test_worker_waits_before_reading_kv(self):
        ready = MagicMock()
        manager, queue = self._worker(ready)

        def transfer(*args, **kwargs):
            ready.synchronize.assert_called_once_with()
            return 0

        manager.send_kvcache.side_effect = transfer
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        manager.send_kvcache.assert_called_once()

    def test_worker_sends_indices_after_copy_completes(self):
        host_indices = torch.full((1,), -1, dtype=torch.int32)
        indices_event = MagicMock()
        indices_event.synchronize.side_effect = lambda: host_indices.fill_(7)
        manager, queue = self._worker(
            None, prefill_kv_indices=host_indices, indices_event=indices_event
        )
        sent_indices = []

        def transfer(session, indices, *args, **kwargs):
            self.assertIsInstance(indices, np.ndarray)
            sent_indices.extend(indices.tolist())
            return 0

        manager.send_kvcache.side_effect = transfer
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())

        self.assertEqual(sent_indices, [7])

    def test_abort_during_wait_prevents_transfer_and_releases_ack(self):
        ready = MagicMock()
        manager, queue = self._worker(ready)
        ready.synchronize.side_effect = lambda: manager.request_status.update(
            {1: KVPoll.Failed}
        )
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        ready.synchronize.assert_called_once_with()
        manager.send_kvcache.assert_not_called()
        manager._maybe_ack_drained_abort.assert_called_once_with(1)
        self.assertNotIn(1, manager._staging_outstanding)

    def test_failed_room_skips_wait(self):
        ready = MagicMock()
        manager, queue = self._worker(ready)
        manager.request_status[1] = KVPoll.Failed
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())
        ready.synchronize.assert_not_called()
        manager.send_kvcache.assert_not_called()
        manager._maybe_ack_drained_abort.assert_called_once_with(1)
        self.assertNotIn(1, manager._staging_outstanding)

    def test_worker_waits_before_the_staging_gather(self):
        """The staged path gathers the pages into the staging buffer before the
        RDMA post, so a wait covering only the post ships partially written KV."""
        order = []
        manager, queue = self._worker(
            SimpleNamespace(synchronize=lambda: order.append("wait"))
        )
        manager.enable_staging = True

        def stop_at_strategy(_staging_buffer):
            order.append("gather")
            raise SystemExit

        manager._try_create_staging_strategy = stop_at_strategy
        with self.assertRaises(SystemExit):
            MooncakeKVManager.transfer_worker(
                manager, queue, MagicMock(), staging_buffer=object()
            )
        self.assertEqual(order, ["wait", "gather"])

    def test_unready_staging_chunk_is_retried(self):
        """A staging chunk whose decode buffer is not ready yet is sent again
        later, and counted finished once, instead of being dropped. Meanwhile
        the decode's next room goes first, but not its own room's next chunk."""
        manager, _ = self._worker(None, rooms=(1, 2))
        queue = TransferScheduler(
            max_inflight_per_target=1, target_of=lambda chunk: None
        )
        for room, start in ((1, 0), (1, 1), (2, 0)):
            queue.put(
                TransferKVChunk(
                    room, [start], slice(start, start + 1), False, None, None
                )
            )
        vars(manager.transfer_infos[1]["peer"]).update(dst_kv_indices=[10, 11])
        vars(manager.decode_kv_args_table["peer"]).update(
            staging_base_ptr=1, staging_total_size=0
        )
        manager.kv_args.main_kv_page_row = False
        deferred, sent = [], []

        def stage(strategy, kv_chunk, *args):
            # Room 1's buffer becomes ready once room 2 has gone.
            if kv_chunk.room == 1 and not sent:
                deferred.append(kv_chunk.index_slice.start)
                if len(deferred) > 1:
                    queue.close()  # Retried before room 2 went: stop, do not spin.
                return (-1, True)
            sent.append((kv_chunk.room, kv_chunk.index_slice.start))
            if len(sent) == 3:
                queue.close()
            return (0, False)

        vars(manager).update(
            enable_staging=True,
            is_mla_backend=False,
            is_hybrid_mla_backend=False,
            attn_tp_size=2,
            _try_create_staging_strategy=lambda staging_buffer: object(),
            _do_staging_transfer=MagicMock(side_effect=stage),
        )
        MooncakeKVManager.transfer_worker(
            manager, queue, MagicMock(), staging_buffer=object()
        )

        self.assertEqual((deferred, sent), ([0], [(2, 0), (1, 0), (1, 1)]))
        self.assertEqual(manager.note_send_finished.call_count, 3)


class TestMooncakeDcpPackWindows(CustomTestCase):
    @staticmethod
    def _manager():
        # Request pages 2-4 hold 10 tokens; a window holds 2 pages.
        manager, queue = TestMooncakeEarlySend._worker(
            None,
            prefill_kv_indices=np.array([7, 8, 9]),
            index_slice=slice(2, 5),
            is_last_chunk=True,
            num_kv_tokens=10,
            state_indices=[[3]],
        )
        vars(manager.transfer_infos[1]["peer"]).update(
            decode_prefix_len=8, endpoint="127.0.0.1", dst_port=1
        )
        vars(manager.decode_kv_args_table["peer"]).update(
            requires_dcp_relayout=True,
            dcp_token_item_lens=[16],
            dst_dcp_size=2,
            dst_dcp_rank=0,
            dst_kv_item_lens=None,
            dst_draft_rows_dcp_collapsed=False,
            dst_tp_rank=0,
        )
        manager.kv_args.page_size = 4
        vars(manager).update(
            _dcp_pack_buffers=None,
            _dcp_pack_max_tokens=8,
            dsa_index_k_dcp_entries=lambda info: None,
            req_to_decode_prefix_len={},
            send_aux=MagicMock(),
            maybe_send_extra=MagicMock(return_value=0),
        )
        return manager, queue

    def test_failed_window_fails_the_last_chunk(self):
        manager, queue = self._manager()

        def conclude_failure(*, bootstrap_room, failure_reason):
            manager.request_status[bootstrap_room] = KVPoll.Failed

        vars(manager).update(
            send_kvcache_dcp=MagicMock(side_effect=[0, 1]),
            conclude_failure=conclude_failure,
        )
        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())

        calls = manager.send_kvcache_dcp.call_args_list
        self.assertEqual([c.args[1].tolist() for c in calls], [[7, 8], [9]])
        self.assertEqual(
            [(c.kwargs["src_page_offset"], c.kwargs["num_kv_tokens"]) for c in calls],
            [(2, 8), (4, 2)],
        )
        self.assertEqual(manager.request_status[1], KVPoll.Failed)
        manager.maybe_send_extra.assert_not_called()
        manager.send_aux.assert_not_called()

    def test_a_window_without_a_pack_buffer_sends_unpacked(self):
        """With send tickets a window leases its pack buffer until its writes
        drain: a window that finds none idle sends unpacked rather than waiting,
        and the chunk concludes once, after both windows' writes."""
        manager, closed = self._manager()
        chunk = closed.get()
        vars(manager.transfer_infos[1]["peer"]).update(room=1, required_dst_info_num=1)
        engine = TicketEngine(lambda session: None)
        manager.transport = MooncakeTransport(engine=engine, send_ticket=True)
        attach_ticket_sender(manager)
        for name in ("_lease", "_conclude_chunk"):
            setattr(manager, name, partial(getattr(MooncakeKVManager, name), manager))

        def send_kvcache_dcp(session, *args, pack_buffer, **kwargs):
            manager._ticket_sender.submit(
                send_context.group,
                session,
                manager.transport.prepare_raw(
                    session_id=session, blocks=[(0x1000, 0x2000, 8)]
                ),
                slices=0,
            )
            return 0

        pool = LeasePool(["pack"])
        vars(manager).update(
            kv_shard_state_peer_only=False,
            _dcp_pack_leases=pool,
            send_kvcache_dcp=MagicMock(side_effect=send_kvcache_dcp),
            conclude_transfer=MagicMock(),
        )
        queue = _closed_scheduler(chunk)

        MooncakeKVManager.transfer_worker(manager, queue, MagicMock())

        calls = manager.send_kvcache_dcp.call_args_list
        self.assertEqual(
            [(c.kwargs["src_page_offset"], c.kwargs["pack_buffer"]) for c in calls],
            [(2, "pack"), (4, None)],
        )
        engine.writes[0][1].finish(0)
        time.sleep(0.05)
        manager.conclude_transfer.assert_not_called()
        self.assertIsNone(pool.lease())
        engine.writes[1][1].finish(0)
        TestMooncakeSendTicket.wait_until(
            self, lambda: manager.conclude_transfer.called
        )
        self.assertEqual(pool.lease(), "pack")
        manager.conclude_transfer.assert_called_once()
        self.assertEqual(
            manager.conclude_transfer.call_args.kwargs["status"], KVPoll.Success
        )


class TestMooncakeStagingSendFailure(CustomTestCase):
    @patch(
        "sglang.srt.disaggregation.common.staging_buffer.gather_all_layers_to_staging"
    )
    @patch(
        "sglang.srt.disaggregation.common.staging_handler.get_schedule",
        return_value=SimpleNamespace(chunked_prefill_size=1),
    )
    def test_failed_staging_write_fails_only_its_room(self, _schedule, _gather):
        """A staged write the transport fails must fail only its room; the
        worker thread stays alive and sends the next chunk."""
        manager, _ = TestMooncakeEarlySend._worker(None, rooms=(1, 2))
        queue = _closed_scheduler(
            *(
                TransferKVChunk(room, [0], slice(0, 1), False, None, None)
                for room in (1, 2)
            )
        )
        # Room 1 goes to a dead decode, room 2 to a live one; both need staging.
        for room, session in ((1, "dead"), (2, "live")):
            manager.transfer_infos[room] = {
                session: SimpleNamespace(
                    room=room,
                    is_dummy=False,
                    endpoint="127.0.0.1",
                    dst_port=room,
                    mooncake_session_id=session,
                    mooncake_instance_id="",
                    dst_device_kv_indices=None,
                    dst_kv_indices=[10],
                    staging=SimpleNamespace(offsets=[0], rounds=[0], ends=[64]),
                )
            }
        registration = manager.decode_kv_args_table["peer"]
        vars(registration).update(
            dst_tp_rank=0,
            staging_base_ptr=0x100000,
            staging_total_size=4096,
            staging=None,
        )
        failures = {}

        def conclude_failure(*, bootstrap_room, failure_reason):
            manager.request_status[bootstrap_room] = KVPoll.Failed
            failures[bootstrap_room] = failure_reason

        tensor = SimpleNamespace(shape=(1, 1, 8), element_size=lambda: 2)
        vars(manager).update(
            enable_staging=True,
            is_mla_backend=False,
            is_hybrid_mla_backend=False,
            attn_tp_size=2,
            pp_size=1,
            kv_args=SimpleNamespace(
                kv_data_ptrs=[1],
                main_kv_page_row=None,
                engine_rank=0,
                total_kv_head_num=2,
            ),
            kv_buffer_tensors={
                "k_buffers": [tensor],
                "v_buffers": [tensor],
                "page_size": 1,
            },
            decode_kv_args_table={"dead": registration, "live": registration},
            conclude_failure=conclude_failure,
            send_chunk_ready=MagicMock(),
            _is_watermark_ready=lambda *args: True,
            _slice_budget=None,
        )
        for name in (
            "_try_create_staging_strategy",
            "_do_staging_transfer",
            "send_kvcache_staged",
            "_transfer_copies",
            "_hold_slices",
        ):
            setattr(manager, name, partial(getattr(MooncakeKVManager, name), manager))
        attach_mooncake_transport(
            manager,
            engine_writes(lambda session, writes: -1 if session == "dead" else 0),
            staging=[0x9000],
            peer_staging=0x100000,
            sessions=("dead", "live"),
        )

        MooncakeKVManager.transfer_worker(
            manager,
            queue,
            MagicMock(),
            staging_buffer=SimpleNamespace(
                fits=lambda size: True, get_ptr=lambda: 0x9000
            ),
        )

        self.assertEqual(manager.request_status[1], KVPoll.Failed)
        self.assertIn("Failed to send kv chunk of 1", failures[1])
        self.assertEqual(manager.request_status[2], KVPoll.WaitingForInput)
        manager.send_chunk_ready.assert_called_once()
        self.assertEqual(manager.send_chunk_ready.call_args.kwargs["room"], 2)


if __name__ == "__main__":
    unittest.main()
