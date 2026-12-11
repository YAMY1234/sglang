"""Q7 sender CPU regressions, using native methods with host-only fixtures.

Like the disaggregation unit tests, instantiate the sender with ``__new__`` and
provide a fake manager. Extract classes to avoid importing torch/CUDA/NumPy in
the isolated desktop Python. The enqueue method and transfer record are native;
these checks establish no-post semantics, not transport or GPU completion.
"""

import ast
import dataclasses
import logging
from enum import IntEnum
from pathlib import Path
from queue import SimpleQueue
from threading import Lock
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock


SRT = Path(__file__).resolve().parents[3] / "python/sglang/srt"


class Poll(IntEnum):
    Failed = 0
    Bootstrapping = 1
    WaitingForInput = 2
    Transferring = 3
    Success = 4


class Trace:
    def copy_for_thread(self):
        return self

    def trace_req_finish(self):
        pass


def load_class(path, name, namespace, *, methods=None, bases=None):
    tree = ast.parse((SRT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    if methods is not None:
        node.body = [
            n
            for n in node.body
            if not isinstance(n, ast.FunctionDef) or n.name in methods
        ]
    if bases is not None:
        node.bases = [ast.Name(id=b, ctx=ast.Load()) for b in bases]
    for member in node.body:
        if isinstance(member, ast.FunctionDef):
            member.decorator_list = []
    mod = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            node,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(SRT / path), "exec"), namespace)
    return namespace[name]


class SenderRetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        namespace = {
            "__name__": __name__,
            "dataclasses": dataclasses,
            "KVPoll": Poll,
            "time": NS(time=lambda: 1000.0, perf_counter=lambda: 2000.0),
            "logger": logging.getLogger(__name__),
            "get_parallel": lambda: NS(enable_kv_cache_sharding=False),
            "TraceNullContext": Trace,
            "DisaggregationMode": NS(PREFILL="prefill"),
            "envs": NS(
                SGLANG_DISAGG_TRANSFER_SHARD_BY_ROOM=NS(get=lambda: False),
                SGLANG_DISAGG_TRANSFER_SHARD_BY_DST_RR=NS(get=lambda: False),
                SGLANG_DISAGG_DCP_SEND_STATS_INTERVAL=NS(get=lambda: 0),
            ),
        }
        cls.Metric = load_class(
            "disaggregation/base/conn.py", "KVTransferMetric", namespace
        )
        load_class("disaggregation/common/utils.py", "TransferKVChunk", namespace)
        cls.Common = load_class(
            "disaggregation/common/conn.py", "CommonKVSender", namespace, bases=[]
        )
        cls.CommonManager = load_class(
            "disaggregation/common/conn.py",
            "CommonKVManager",
            namespace,
            methods={"check_status", "check_status_pp_consensus"},
            bases=[],
        )
        cls.Store = load_class(
            "disaggregation/pp_consensus_store.py", "PPConsensusStore", namespace
        )
        cls.Sender = load_class(
            "disaggregation/mooncake/conn.py", "MooncakeKVSender", namespace
        )
        cls.Manager = load_class(
            "disaggregation/mooncake/conn.py",
            "MooncakeKVManager",
            namespace,
            methods={"add_transfer_request"},
            bases=[],
        )

    def sender(self, sender_class=None):
        manager = self.Manager.__new__(self.Manager)
        manager.disaggregation_mode = "prefill"
        manager.pp_size = 2
        manager.pp_rank = 0
        manager.kv_shard_size = 1
        manager.enable_all_cp_ranks_for_transfer = False
        manager.is_dummy_cp_rank = False
        manager.defer_decode_allocation = False
        manager.reports_transfer_latency = False
        manager.transfer_timeout = 0
        manager._staging_outstanding = {}
        manager.request_status = {77: Poll.WaitingForInput}
        manager.transfer_infos = {77: {"decode:1234": object()}}
        manager.req_to_decode_prefix_len = {77: 256}
        manager.reserve_gate = object()
        manager.transfer_queues = [SimpleQueue()]
        manager._xt_interval = 0
        manager.prepare_send_state_indices = lambda state: state
        manager.state_item_lens_sums = [8]
        manager.check_status = lambda room: manager.request_status[room]
        manager.check_status_pp_consensus = manager.check_status
        manager.fail_room_on_timeout = MagicMock()

        sender_class = sender_class or self.Sender
        sender = sender_class.__new__(sender_class)
        sender.kv_mgr = manager
        sender.bootstrap_room = 77
        sender._owns_bootstrap_room = True
        sender.curr_idx = 0
        sender.num_kv_indices = 2
        sender.aux_index = 9
        sender.conclude_state = None
        sender._last_chunk_time = None
        sender._inflight_since = None
        sender._prefill_complete_time = None
        sender._transfer_start_time = None
        sender._transfer_metric = self.Metric()
        sender._transfer_num_kv_indices = 0
        sender._transfer_num_state_indices = 0
        sender._transfer_state_bytes = 0
        sender._early_send_wait_event = None
        sender.init_time = 1.0
        sender.trace_ctx = Trace()
        return sender, manager

    def native_status_store(self, manager, pp_size, pp_rank, status):
        manager.pp_size = pp_size
        manager.pp_rank = pp_rank
        manager.check_status = self.CommonManager.check_status.__get__(manager)
        manager.check_status_pp_consensus = (
            self.CommonManager.check_status_pp_consensus.__get__(manager)
        )
        if pp_size == 1:
            manager.request_status = {77: status}
            return
        store = self.Store.__new__(self.Store)
        store._pp_size = pp_size
        store._pp_rank = pp_rank
        store._local_map = {77: status}
        store._peer_map = {1: {77: Poll.WaitingForInput}} if pp_rank == 0 else {}
        store._cache_lock = Lock()
        manager.request_status = store

    def test_pending_read_never_posts_direct_sender_calls(self):
        sender, manager = self.sender()
        sender.begin_atrium_read(("request", 1))
        for pages, state in (([100], None), ([100, 101], [[7]]), ([], None)):
            sender.send(pages, state_indices=state, num_kv_tokens=128)
        self.assertTrue(manager.transfer_queues[0].empty())
        self.assertEqual(sender.curr_idx, 0)
        self.assertIsNone(sender._last_chunk_time)
        self.assertIsNone(sender._transfer_start_time)
        self.assertEqual(sender._transfer_num_kv_indices, 0)
        self.assertEqual(sender._transfer_state_bytes, 0)

    def test_miss_retry_preserves_bootstrap_and_reservation(self):
        sender, manager = self.sender()
        token = ("request", 1)
        room_infos = manager.transfer_infos[77]
        reserve_gate = manager.reserve_gate
        sender.begin_atrium_read(token)
        sender.send([100, 101], state_indices=[[7]])
        sender.resolve_atrium_read(token, False)
        sender.conclude_state = Poll.Failed  # stale sender-local terminal state
        sender._inflight_since = 5.0
        sender._prefill_complete_time = 7.0
        sender._early_send_wait_event = object()
        sender._transfer_metric.transfer_latency_s = 9.0
        self.assertTrue(sender.restart_atrium_attempt(token))
        self.assertEqual(sender.bootstrap_room, 77)
        self.assertTrue(sender._owns_bootstrap_room)
        self.assertIs(manager.transfer_infos[77], room_infos)
        self.assertIs(manager.reserve_gate, reserve_gate)
        self.assertEqual(manager.req_to_decode_prefix_len, {77: 256})
        self.assertEqual(manager.request_status, {77: Poll.WaitingForInput})
        self.assertIsNone(sender.conclude_state)
        self.assertIsNone(sender._inflight_since)
        self.assertIsNone(sender._prefill_complete_time)
        self.assertIsNone(sender._last_chunk_time)
        self.assertIsNone(sender._early_send_wait_event)
        self.assertIsNone(sender._transfer_metric.transfer_latency_s)
        self.assertEqual(sender.init_time, 1000.0)
        sender.send([200, 201], state_indices=[[8]], num_kv_tokens=128)
        chunk = manager.transfer_queues[0].get_nowait()
        self.assertEqual(chunk.prefill_kv_indices, [200, 201])
        self.assertEqual(chunk.index_slice, slice(0, 2))
        self.assertEqual(chunk.room, 77)
        self.assertTrue(chunk.is_last_chunk)
        self.assertEqual(chunk.prefill_aux_index, 9)
        self.assertEqual(chunk.state_indices, [[8]])
        self.assertIsNone(chunk.wait_event)
        self.assertTrue(manager.transfer_queues[0].empty())

    def test_next_chunk_early_prefix_cannot_send_previous_failed_read(self):
        sender, manager = self.sender()
        sender.begin_atrium_read(("request", "chunk-k"))
        # The next forward tries an early cached-prefix send while the previous
        # chunk's read verdict is pending; the existing D reservation is ready.
        self.assertEqual(manager.request_status[77], Poll.WaitingForInput)
        sender.send([100], num_kv_tokens=64, send_aux=False)
        sender.resolve_atrium_read(("request", "chunk-k"), False)
        sender.send([100, 101], num_kv_tokens=128)
        self.assertTrue(manager.transfer_queues[0].empty())
        self.assertEqual(sender.curr_idx, 0)

    def test_pass_opens_native_send_and_conflicting_miss_is_rejected(self):
        sender, manager = self.sender()
        sender.begin_atrium_read(1)
        self.assertTrue(sender.resolve_atrium_read(1, True))
        sender.send([100], num_kv_tokens=64, send_aux=False)
        chunk = manager.transfer_queues[0].get_nowait()
        self.assertEqual(chunk.index_slice, slice(0, 1))
        self.assertFalse(chunk.is_last_chunk)
        with self.assertRaisesRegex(RuntimeError, "verdict cannot change"):
            sender.resolve_atrium_read(1, False)
        with self.assertRaisesRegex(RuntimeError, "requires a MISS"):
            sender.restart_atrium_attempt(1)

    def test_late_gate_rejects_queued_but_not_dequeued_transfer(self):
        sender, manager = self.sender()
        sender.send([100], num_kv_tokens=64, send_aux=False)
        self.assertEqual(manager._staging_outstanding.get(77, 0), 0)
        self.assertFalse(manager.transfer_queues[0].empty())
        with self.assertRaisesRegex(RuntimeError, "never posted KV"):
            sender.begin_atrium_read(1)

    def test_late_gate_rejects_zero_page_aux_write(self):
        sender, manager = self.sender()
        sender.num_kv_indices = 0
        sender.send([], num_kv_tokens=0)
        self.assertEqual(sender.curr_idx, 0)
        self.assertFalse(manager.transfer_queues[0].empty())
        with self.assertRaisesRegex(RuntimeError, "never posted KV"):
            sender.begin_atrium_read(1)

    def test_pending_and_miss_polls_do_not_start_or_check_transport_timeout(self):
        sender, manager = self.sender()
        manager.transfer_timeout = 1
        manager.transfer_timeout_any_state = True
        sender._inflight_since = 1.0
        sender.begin_atrium_read(1)
        for verdict in (None, False):
            if verdict is not None:
                sender.resolve_atrium_read(1, verdict)
            self.assertEqual(sender.poll(), Poll.WaitingForInput)
            self.assertEqual(sender.own_status(), Poll.WaitingForInput)
            self.assertEqual(sender.poll_pp_consensus(), Poll.WaitingForInput)
        manager.fail_room_on_timeout.assert_not_called()
        self.assertIsNone(sender._inflight_since)
        self.assertIsNone(sender.conclude_state)

    def test_stale_verdict_cannot_open_new_attempt(self):
        sender, _ = self.sender()
        sender.begin_atrium_read(1)
        sender.begin_atrium_read(1)  # repeated hook entry is idempotent
        self.assertFalse(sender.resolve_atrium_read(0, True))
        with self.assertRaisesRegex(RuntimeError, "already pending"):
            sender.begin_atrium_read(2)
        sender.resolve_atrium_read(1, False)
        sender.restart_atrium_attempt(1)
        sender.begin_atrium_read(2)
        self.assertFalse(sender.resolve_atrium_read(1, True))
        self.assertFalse(sender.restart_atrium_attempt(1))
        self.assertTrue(sender._atrium_send_blocked)

    def test_terminal_or_lost_reservation_is_not_resurrected(self):
        for status in (Poll.Success, Poll.Failed, None):
            with self.subTest(status=status):
                sender, manager = self.sender()
                sender.begin_atrium_read(1)
                sender.resolve_atrium_read(1, False)
                if status is None:
                    manager.request_status.pop(77)
                else:
                    manager.request_status[77] = status
                with self.assertRaisesRegex(RuntimeError, "released decode reservation"):
                    sender.restart_atrium_attempt(1)
                self.assertTrue(sender._atrium_send_blocked)
                self.assertTrue(manager.transfer_queues[0].empty())

    def test_pass_local_success_cannot_release_before_pp_consensus(self):
        sender, manager = self.sender()
        sender.begin_atrium_read(1)
        sender.resolve_atrium_read(1, True)
        manager.request_status[77] = Poll.Success
        manager.check_status_pp_consensus = lambda room: Poll.WaitingForInput
        self.assertEqual(sender.own_status(), Poll.WaitingForInput)
        self.assertEqual(sender.poll(), Poll.WaitingForInput)
        self.assertIsNone(sender.conclude_state)
        self.assertEqual(sender.poll_pp_consensus(), Poll.WaitingForInput)
        self.assertEqual(sender.own_status(), Poll.WaitingForInput)
        manager.check_status_pp_consensus = lambda room: Poll.Success
        self.assertEqual(sender.poll_pp_consensus(), Poll.Success)
        self.assertEqual(sender.own_status(), Poll.WaitingForInput)

    def test_held_bootstrap_stays_bootstrapping_without_timeout(self):
        for pp_size, pp_rank in ((1, 0), (2, 0), (2, 1)):
            with self.subTest(pp_size=pp_size, pp_rank=pp_rank):
                sender, manager = self.sender()
                self.native_status_store(manager, pp_size, pp_rank, Poll.Bootstrapping)
                manager.check_status_pp_consensus = MagicMock(
                    wraps=manager.check_status_pp_consensus
                )
                sender.begin_atrium_read(1)
                for poll in (sender.poll, sender.own_status, sender.poll_pp_consensus):
                    self.assertEqual(poll(), Poll.Bootstrapping)
                self.assertIsNone(sender._inflight_since)
                self.assertIsNone(sender.conclude_state)
                self.assertEqual(
                    manager.check_status_pp_consensus.call_count,
                    2 if pp_size > 1 and pp_rank == 0 else 0,
                )
                manager.fail_room_on_timeout.assert_not_called()
                sender.resolve_atrium_read(1, False)
                self.assertTrue(sender.restart_atrium_attempt(1))
                self.assertEqual(manager.check_status(77), Poll.Bootstrapping)

    def test_held_pp0_observes_real_peer_failure_without_opening_or_timing(self):
        sender, manager = self.sender()
        self.native_status_store(manager, 2, 0, Poll.WaitingForInput)
        sender.begin_atrium_read(1)
        manager.request_status._peer_map[1][77] = Poll.Failed
        for poll in (sender.poll, sender.poll_pp_consensus):
            self.assertEqual(poll(), Poll.Failed)
        self.assertEqual(sender.own_status(), Poll.WaitingForInput)
        self.assertTrue(sender._atrium_send_blocked)
        self.assertEqual(sender._atrium_read_attempt, 1)
        self.assertIsNone(sender._inflight_since)
        self.assertIsNone(sender.conclude_state)
        manager.fail_room_on_timeout.assert_not_called()
        sender.send([100, 101])
        self.assertTrue(manager.transfer_queues[0].empty())

    def test_armed_pp1_poll_uses_native_dict_without_collect(self):
        sender, manager = self.sender()
        self.native_status_store(manager, 1, 0, Poll.Success)
        sender.begin_atrium_read(1)
        sender.resolve_atrium_read(1, True)
        self.assertEqual(sender.poll(), Poll.Success)
        self.assertEqual(sender.conclude_state, Poll.Success)
        self.assertEqual(sender._inflight_since, 2000.0)

    def test_armed_nonzero_pp_rank_reads_local_status_without_concluding(self):
        sender, manager = self.sender()
        self.native_status_store(manager, 2, 1, Poll.Success)
        sender.begin_atrium_read(1)
        sender.resolve_atrium_read(1, True)
        # The real PPConsensusStore.collect() raises on this rank. Neither
        # entry may call it, or cache local Success as global completion.
        self.assertEqual(sender.poll(), Poll.Success)
        self.assertEqual(sender.poll_pp_consensus(), Poll.Success)
        self.assertIsNone(sender.conclude_state)
        self.assertEqual(sender.own_status(), Poll.WaitingForInput)

    def test_armed_pp0_uses_real_store_peer_consensus(self):
        sender, manager = self.sender()
        self.native_status_store(manager, 2, 0, Poll.Success)
        sender.begin_atrium_read(1)
        sender.resolve_atrium_read(1, True)
        self.assertEqual(sender.poll(), Poll.WaitingForInput)
        self.assertIsNone(sender.conclude_state)
        manager.request_status._peer_map[1][77] = Poll.Success
        self.assertEqual(sender.poll(), Poll.Success)
        self.assertEqual(sender.conclude_state, Poll.Success)
        self.assertEqual(sender.own_status(), Poll.WaitingForInput)

    def test_no_read_send_and_poll_preserve_native_behavior(self):
        native, native_manager = self.sender(self.Common)
        sender, manager = self.sender()
        event, indices_event = object(), object()
        for current in (native, sender):
            current._early_send_wait_event = event
            current.send([100], num_kv_tokens=64, indices_event=indices_event, send_aux=False)
            current.send([101], state_indices=[[7]], num_kv_tokens=64)
        for _ in range(2):
            expected = native_manager.transfer_queues[0].get_nowait()
            actual = manager.transfer_queues[0].get_nowait()
            expected.trace_ctx = actual.trace_ctx = None
            self.assertEqual(expected, actual)
        for name in (
            "curr_idx",
            "_last_chunk_time",
            "_transfer_start_time",
            "_transfer_num_kv_indices",
            "_transfer_num_state_indices",
            "_transfer_state_bytes",
            "_early_send_wait_event",
        ):
            self.assertEqual(getattr(sender, name), getattr(native, name), name)
        self.assertEqual(sender.poll(), native.poll())
        self.assertEqual(sender.own_status(), native.own_status())
        self.assertEqual(sender.poll_pp_consensus(), native.poll_pp_consensus())
        self.assertNotIn("_atrium_read_attempt", sender.__dict__)
        self.assertNotIn("_atrium_send_blocked", sender.__dict__)

    def test_unblocked_poll_bodies_remain_exactly_native(self):
        def body(path, class_name, name):
            tree = ast.parse((SRT / path).read_text())
            klass = next(
                n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
            )
            method = next(
                n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == name
            )
            return [
                n
                for n in method.body
                if not (
                    isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, str)
                )
            ]

        for name in ("poll", "own_status", "poll_pp_consensus"):
            with self.subTest(method=name):
                native = body("disaggregation/common/conn.py", "CommonKVSender", name)
                guarded = body("disaggregation/mooncake/conn.py", "MooncakeKVSender", name)
                expected = "self._atrium_read_attempt is not None"
                self.assertEqual(ast.unparse(guarded[0].test), expected)
                self.assertEqual(
                    [ast.dump(n) for n in guarded[1:]],
                    [ast.dump(n) for n in native],
                )


if __name__ == "__main__":
    unittest.main()
