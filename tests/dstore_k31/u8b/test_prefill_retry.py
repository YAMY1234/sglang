"""CPU Q7 lifecycle checks using exact SGLang methods and host fixtures.

The isolated desktop Python deliberately does not import torch. Method extraction
follows U8's disaggregation bridge probes and executes production method bodies.
These are scheduler-state tests, not GPU, NIC or pipeline integration measurements.
"""

import ast
from collections import deque
from copy import copy
from dataclasses import dataclass, field
import dataclasses
import logging
from pathlib import Path
from types import MappingProxyType, SimpleNamespace as NS
from typing import NamedTuple
import unittest


SRT = Path(__file__).resolve().parents[3] / "python/sglang/srt"
PREFILL = SRT / "disaggregation/prefill.py"


class ReadKey(NamedTuple):
    ref: str
    attempt: int
    stage: int = 0
    chunk: int = 0


def fail_wait(*args, **kwargs):
    raise AssertionError("Atrium retry entered a blocking/native wait")


class Sender:
    """Native Mooncake reset is separately covered by test_sender_retry.py."""

    def __init__(self):
        self.calls = []
        self._early_send_wait_event = None
        self.curr_idx = 0
        self.conclude_state = None
        self.bootstrap_room = 77
        self.num_kv_indices = 8
        self.aux_index = 9
        self._atrium_send_blocked = False

    def begin_atrium_read(self, token):
        self.calls.append(("begin", token))
        self._atrium_send_blocked = True

    def resolve_atrium_read(self, token, passed):
        self.calls.append(("resolve", token, passed))
        self._atrium_send_blocked = not passed
        return True

    def restart_atrium_attempt(self, token):
        self.calls.append(("restart", token))
        self._atrium_send_blocked = False
        self._early_send_wait_event = None
        self.curr_idx = 0
        return True

    abort = clear = fail_wait


def load_prefill():
    tree = ast.parse(PREFILL.read_text())
    source = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef)
        and n.name == "SchedulerDisaggregationPrefillMixin"
    )
    selected = {
        "_pp_pd_send_last_chunk_early", "_pp_pd_early_send_eligible",
        "send_kv_chunk", "_send_kv_chunk", "maybe_send_cached_prefix_chunk",
        "maybe_prefetch_staging_for_batch",
        "checkpoint_disagg_prefill",
        "clear_pending_chunk_send", "_apply_deferred_frees",
    }
    methods = [
        n for n in source.body
        if isinstance(n, ast.FunctionDef)
        and ("atrium" in n.name or n.name in selected)
    ]
    for method in methods:
        method.decorator_list = []
    # Include native state/helper definitions while leaving heavy imports out.
    helpers = [
        n for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        and "atrium" in n.name.lower()
    ]
    defaults = [
        n for n in source.body
        if isinstance(n, (ast.Assign, ast.AnnAssign))
        and "atrium" in ast.unparse(n).lower()
    ]
    klass = ast.ClassDef(
        name="NativePrefill", bases=[], keywords=[],
        body=[*defaults, *methods], decorator_list=[],
    )
    mod = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *helpers, klass,
        ], type_ignores=[],
    )
    ast.fix_missing_locations(mod)
    namespace = {
        "__name__": __name__, "dataclass": dataclass, "field": field,
        "dataclasses": dataclasses, "deque": deque, "copy": copy,
        "MappingProxyType": MappingProxyType,
        "logger": logging.getLogger(__name__),
        "is_aborted": lambda req: req.to_finish is not None,
        "torch": NS(cuda=NS(Event=fail_wait)),
        "time": NS(sleep=fail_wait),
        "envs": NS(
            SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=NS(get=lambda: True),
            SGLANG_DISAGG_FAKE_SENDER_ASYNC_INDICES=NS(get=lambda: False),
        ),
        "get_disagg": lambda: NS(disaggregation_decode_allocation_policy="prefill_start"),
        "get_parallel": lambda: NS(pp_size=8),
        "FAKE_BOOTSTRAP_HOST": "fake",
    }
    exec(compile(mod, str(PREFILL), "exec"), namespace)
    return namespace["NativePrefill"]


class PrefillRetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Native = load_prefill()

    def fixture(self):
        sched = self.Native()
        self.quiet = {}
        sched.configure_atrium_bridge(read_quiet=lambda read: self.quiet.get(read, True))
        sched.disagg_prefill_early_send_pending = deque()
        sched.disagg_prefill_early_sent_rids = set()
        sched.disagg_prefill_early_send_stats = {"early": 0, "waited": 0}
        sched.disagg_prefill_pending_chunk_rids = set()
        sched.disagg_prefill_inflight_queue = []
        sched.waiting_queue = []
        sched.chunked_req = None
        sched._pending_chunked_abort_req = None
        sched._settle_early_sent_last_chunk = fail_wait
        sched.kv_checksum_computer = None
        sched._pp_pd_local_placeholder = False
        sched.tree_cache = NS(apply_deferred_frees=fail_wait)
        sender = Sender()
        req = NS(
            rid="retry", cache_request_handle=NS(attempt_id=4),
            bootstrap_room=77, bootstrap_host="decode", bootstrap_port=1234,
            metadata_buffer_index=9, disagg_kv_sender=sender,
            disagg_decode_prefix_len=256, start_send_idx=256, tmp_end_idx=-1,
            early_send_prefix_end=None, pending_bootstrap=False,
            disagg_reserve_asked=True, disagg_settle_deferred=False,
            disagg_deferred_frees=None, inflight_middle_chunks=0,
            to_finish=None, discard_output_reason=None,
            origin_input_ids=list(range(1024)), prefix_len=512,
            host_hit_length=0, extend_end=1024,
            return_logprob=False, return_sampling_mask=False, grammar=None,
            time_stats=NS(reset_prefill_retry_time=lambda: None),
        )
        return sched, req, ReadKey("cache-retry", 4)

    def fail_attempt(self, sched, req, read):
        sched.arm_atrium_read(req, read)
        sched.resolve_atrium_read(req, read, "MISS")
        sched.begin_atrium_retry(req, read)

    def test_retry_requires_explicit_ordered_cutoff(self):
        sched, req, read = self.fixture()
        self.fail_attempt(sched, req, read)
        self.assertFalse(sched.try_finish_atrium_retry(req, read))
        self.assertFalse(sched.commit_atrium_retry(req, read))
        self.assertFalse(any(call[0] == "restart" for call in req.disagg_kv_sender.calls))
        sched.seal_atrium_retry(req, read)
        self.assertTrue(sched.try_finish_atrium_retry(req, read))

    def test_retry_keeps_decode_bootstrap_and_does_not_advance_handle(self):
        sched, req, read = self.fixture()
        sender, handle = req.disagg_kv_sender, req.cache_request_handle
        self.fail_attempt(sched, req, read)
        req.start_send_idx, req.tmp_end_idx = 768, 1024
        req.early_send_prefix_end = 512
        sched.seal_atrium_retry(req, read)
        self.assertTrue(sched.commit_atrium_retry(req, read))
        self.assertIs(req.disagg_kv_sender, sender)
        self.assertIs(req.cache_request_handle, handle)
        self.assertEqual((req.bootstrap_room, req.metadata_buffer_index), (77, 9))
        self.assertEqual((req.disagg_decode_prefix_len, req.start_send_idx), (256, 256))
        self.assertEqual(req.tmp_end_idx, -1)
        self.assertIsNone(req.early_send_prefix_end)
        self.assertFalse(req.pending_bootstrap)
        self.assertTrue(req.disagg_reserve_asked)
        self.assertEqual((sender.num_kv_indices, sender.aux_index), (8, 9))
        self.assertEqual(sched.waiting_queue, [])  # U7 owns requeue, free and handle advance.

    def test_readiness_keeps_old_attempt_blocked_until_shared_commit(self):
        sched, req, read = self.fixture()
        self.fail_attempt(sched, req, read)
        sender = req.disagg_kv_sender
        req.start_send_idx, req.tmp_end_idx = 768, 1024
        req.early_send_prefix_end = 512
        req.pending_bootstrap = True
        req._atrium_inflight_slot = True
        resets = []
        req.time_stats.reset_prefill_retry_time = lambda: resets.append(True)
        sched.seal_atrium_retry(req, read)
        for _ in range(2):
            self.assertTrue(sched.try_finish_atrium_retry(req, read))
            self.assertTrue(sender._atrium_send_blocked)
            self.assertFalse(req._atrium_attempt.reset_done)
            self.assertTrue(req._atrium_inflight_slot)
            self.assertIs(sched._atrium_active_attempts[id(req)], req)
            sched.send_kv_chunk(req, last_chunk=True)
            self.assertEqual((req.start_send_idx, req.tmp_end_idx), (768, 1024))
            self.assertEqual(req.early_send_prefix_end, 512)
            self.assertEqual((sender.bootstrap_room, sender.aux_index), (77, 9))
        self.assertFalse(any(call[0] == "restart" for call in sender.calls))
        self.assertEqual(resets, [])
        # U7 removes the old ordered slot at the shared commit before requeue.
        self.assertTrue(sched.commit_atrium_retry(req, read))
        self.assertTrue(sched.commit_atrium_retry(req, read))
        self.assertFalse(sender._atrium_send_blocked)
        self.assertEqual((req.start_send_idx, req.tmp_end_idx), (256, -1))
        self.assertEqual(sum(call[0] == "restart" for call in sender.calls), 1)
        self.assertEqual(resets, [True])

    def test_read_dma_quiet_is_required_without_waiting(self):
        sched, req, read = self.fixture()
        self.quiet[read] = False
        self.fail_attempt(sched, req, read)
        sched.seal_atrium_retry(req, read)
        self.assertFalse(sched.try_finish_atrium_retry(req, read))
        self.assertFalse(sched.commit_atrium_retry(req, read))
        self.quiet[read] = True
        self.assertTrue(sched.try_finish_atrium_retry(req, read))

    def test_final_forward_is_not_quiet_when_middle_count_is_zero(self):
        sched, req, read = self.fixture()
        sched.arm_atrium_read(req, read)
        batch = NS(forward_iter=12, reqs=[req])
        sched.record_atrium_forward(batch)
        self.assertEqual(req.inflight_middle_chunks, 0)
        self.assertEqual(req._atrium_attempt.pending_forwards, 1)
        sched.resolve_atrium_read(req, read, "MISS")
        sched.seal_atrium_retry(req, read)
        self.assertFalse(sched.try_finish_atrium_retry(req, read))
        sched._complete_atrium_forward(batch)
        self.assertTrue(sched.try_finish_atrium_retry(req, read))

    def test_every_old_chunk_result_must_retire_once(self):
        sched, req, read = self.fixture()
        sched.arm_atrium_read(req, read)
        first, second = NS(forward_iter=12, reqs=[req]), NS(forward_iter=13, reqs=[req])
        sched.record_atrium_forward(first)
        sched.record_atrium_forward(second)
        sched.resolve_atrium_read(req, read, "MISS")
        sched.seal_atrium_retry(req, read)
        sched._complete_atrium_forward(second)
        sched._complete_atrium_forward(second)  # duplicate completion is harmless
        self.assertEqual(req._atrium_attempt.pending_forwards, 1)
        self.assertFalse(sched.try_finish_atrium_retry(req, read))
        sched._complete_atrium_forward(first)
        self.assertEqual(req._atrium_attempt.pending_forwards, 0)
        self.assertTrue(sched.try_finish_atrium_retry(req, read))

    def test_old_launch_cannot_cross_ordered_cutoff(self):
        sched, req, read = self.fixture()
        self.fail_attempt(sched, req, read)
        sched.seal_atrium_retry(req, read)
        with self.assertRaisesRegex(RuntimeError, "cutoff"):
            sched.record_atrium_forward(NS(forward_iter=13, reqs=[req]))
        self.assertEqual(req._atrium_attempt.pending_forwards, 0)

    def test_stale_verdict_and_duplicate_finish_leave_successor_untouched(self):
        sched, req, read = self.fixture()
        self.fail_attempt(sched, req, read)
        sched.seal_atrium_retry(req, read)
        self.assertTrue(sched.commit_atrium_retry(req, read))
        self.assertTrue(sched.commit_atrium_retry(req, read))
        self.assertEqual(sum(call[0] == "restart" for call in req.disagg_kv_sender.calls), 1)
        req.cache_request_handle = NS(attempt_id=5)  # U7 owns this advance.
        successor = ReadKey(read.ref, 5)
        sched.arm_atrium_read(req, successor)
        self.assertFalse(sched.resolve_atrium_read(req, read, "PASS"))
        self.assertFalse(sched.try_finish_atrium_retry(req, read))
        self.assertFalse(sched.commit_atrium_retry(req, read))
        self.assertEqual(req._atrium_attempt.identity, (read.ref, 5))
        self.assertEqual(req._atrium_attempt.status, "PENDING")
        self.assertTrue(req.disagg_kv_sender._atrium_send_blocked)

    def test_all_read_verdicts_are_required_before_pass_send(self):
        sched, req, first = self.fixture()
        second = ReadKey(first.ref, first.attempt, 0, 1)
        sched.arm_atrium_read(req, first)
        sched.arm_atrium_read(req, second)
        sched.resolve_atrium_read(req, first, "PASS")
        self.assertTrue(req.disagg_kv_sender._atrium_send_blocked)
        sched.resolve_atrium_read(req, second, "PASS")
        self.assertFalse(req.disagg_kv_sender._atrium_send_blocked)

    def test_pending_and_miss_gate_every_outer_send_before_side_effects(self):
        for status in ("PENDING", "MISS"):
            for method, args, kwargs in (
                ("_pp_pd_send_last_chunk_early", (object(), 7), {}),
                ("send_kv_chunk", (), {"last_chunk": True}),
                ("_send_kv_chunk", (), {"last_chunk": True}),
                ("maybe_send_cached_prefix_chunk", (), {"allow_send": True}),
            ):
                with self.subTest(status=status, method=method):
                    sched, req, read = self.fixture()
                    sched.arm_atrium_read(req, read)
                    if status == "MISS":
                        sched.resolve_atrium_read(req, read, status)
                    getattr(sched, method)(req, *args, **kwargs)
                    self.assertEqual(req.start_send_idx, 256)
                    self.assertIsNone(req.disagg_kv_sender._early_send_wait_event)
                    self.assertEqual(sched.disagg_prefill_early_sent_rids, set())
                    self.assertEqual(sched.disagg_prefill_early_send_stats["early"], 0)
                    self.assertEqual(sched.disagg_prefill_pending_chunk_rids, set())

    def test_chunk_k_plus_one_cached_prefix_keeps_previous_read_gate(self):
        sched, req, read = self.fixture()
        sched.arm_atrium_read(req, read)
        # Chunk k+1 has no new load; k is now classified as a device prefix.
        req.prefix_len, req.host_hit_length = 768, 0
        sched.maybe_send_cached_prefix_chunk(req, allow_send=True)
        sched._pp_pd_send_last_chunk_early(req, object(), 17)
        sched.resolve_atrium_read(req, read, "MISS")
        sched.maybe_send_cached_prefix_chunk(req, allow_send=True)
        self.assertEqual(req.start_send_idx, 256)
        self.assertIsNone(req.disagg_kv_sender._early_send_wait_event)
        self.assertEqual(sched.disagg_prefill_early_sent_rids, set())

    def test_staging_prefetch_waits_for_pass_and_keeps_healthy_peer(self):
        for status in ("PENDING", "MISS", "PASS"):
            with self.subTest(status=status):
                sched, req, read = self.fixture()
                calls = []
                peer = NS(bootstrap_room=88, disagg_kv_sender=Sender())
                sched.disagg_prefill_bootstrap_queue = NS(kv_manager=NS(
                    transfer_infos={77: object(), 88: object()},
                    _prefetch_staging_reqs=calls.append,
                ))
                sched.arm_atrium_read(req, read)
                if status != "PENDING":
                    sched.resolve_atrium_read(req, read, status)
                sched.maybe_prefetch_staging_for_batch(NS(reqs=[req, peer]))
                self.assertEqual(calls, [77, 88] if status == "PASS" else [88])

    def test_no_read_staging_prefetch_preserves_native_rooms(self):
        sched, req, _ = self.fixture()
        calls = []
        sched.disagg_prefill_bootstrap_queue = NS(kv_manager=NS(
            transfer_infos={77: object()}, _prefetch_staging_reqs=calls.append,
        ))
        sched.maybe_prefetch_staging_for_batch(NS(reqs=[req]))
        self.assertEqual(calls, [77])
        self.assertFalse(hasattr(req, "_atrium_attempt"))

    def test_pending_chunk_advances_private_progress_without_cache_publication(self):
        for status in ("PENDING", "MISS"):
            with self.subTest(status=status):
                sched, req, read = self.fixture()
                sched.arm_atrium_read(req, read)
                if status == "MISS":
                    sched.resolve_atrium_read(req, read, status)
                sched.checkpoint_disagg_prefill(req, defer_frees=True)
                self.assertEqual(req.prefix_len, req.extend_end)
                self.assertIsNone(req.disagg_deferred_frees)
                self.assertEqual(req.start_send_idx, 256)

    def test_retry_drops_old_early_rows_and_preserves_healthy_peer_indices(self):
        sched, req, read = self.fixture()
        peer = NS(rid="healthy")
        ready, tokens = object(), object()
        sched.arm_atrium_read(req, read)
        sched.disagg_prefill_early_send_pending.append((12, ready, tokens, [(0, req), (3, peer)]))
        sched.resolve_atrium_read(req, read, "MISS")
        sched.begin_atrium_retry(req, read)
        self.assertEqual(list(sched.disagg_prefill_early_send_pending), [(12, ready, tokens, [(3, peer)])])

    def test_no_read_early_send_preserves_native_call_and_bookkeeping(self):
        sched, req, _ = self.fixture()
        calls = []
        sched._send_kv_chunk = lambda *args, **kwargs: calls.append((args, kwargs))
        event = object()
        sched._pp_pd_send_last_chunk_early(req, event, 17)
        self.assertEqual(calls, [((req,), {"last_chunk": True, "first_output_id": 17, "send_aux": True})])
        self.assertIs(req.disagg_kv_sender._early_send_wait_event, event)
        self.assertEqual(sched.disagg_prefill_early_sent_rids, {req.rid})
        self.assertEqual(sched.disagg_prefill_early_send_stats["early"], 1)
        self.assertFalse(hasattr(req, "_atrium_attempt"))
        self.assertEqual(req.disagg_kv_sender.calls, [])

    def test_no_read_public_send_preserves_native_path(self):
        sched, req, _ = self.fixture()
        calls = []
        sched._settle_early_sent_last_chunk = lambda request, forget: calls.append(("settle", request, forget)) or False
        sched._send_kv_chunk = lambda *args, **kwargs: calls.append(("send", args, kwargs))
        sched.send_kv_chunk(req, last_chunk=True, end_idx=1024)
        self.assertEqual(calls, [
            ("settle", req, True),
            ("send", (req,), {"last_chunk": True, "end_idx": 1024, "send_aux": True}),
        ])
        self.assertFalse(hasattr(req, "_atrium_attempt"))
        self.assertEqual(req.disagg_kv_sender.calls, [])

    def test_no_read_cached_prefix_uses_native_aligned_range(self):
        sched, req, _ = self.fixture()
        calls = []
        sched.enable_staging = sched.enable_overlap = False
        sched.token_to_kv_pool_allocator = NS(page_size=256)
        sched.send_kv_chunk = lambda *args, **kwargs: calls.append((args, kwargs))
        sched.maybe_send_cached_prefix_chunk(req, allow_send=True)
        self.assertEqual(calls, [((req,), {"last_chunk": False, "end_idx": 512})])
        self.assertFalse(hasattr(req, "_atrium_attempt"))
        self.assertEqual(req.disagg_kv_sender.calls, [])


if __name__ == "__main__":
    unittest.main()
