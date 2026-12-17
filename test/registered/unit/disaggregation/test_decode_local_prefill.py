"""A PD decode server prefills a prefill-only request (max_new_tokens 1) that
arrives without a prefill peer (SGLANG_DISAGG_DECODE_LOCAL_PREFILL)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.decode import (
    DecodeLocalPrefillBudget,
    DecodePreallocQueue,
    is_decode_local_prefill,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.schedule_batch import NextBatchPlan
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    PD_KINDS,
    IndexedReqList,
    ListKind,
    move,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, leaving_retirer
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(rid="r", max_new_tokens=1, bootstrap_room=None, input_len=100):
    return FakeReq(
        rid=rid,
        bootstrap_room=bootstrap_room,
        bootstrap_host=None if bootstrap_room is None else "peer",
        sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
        origin_input_ids=list(range(input_len)),
        priority=None,
        finished_reason=None,
        time_stats=MagicMock(),
    )


def _prealloc_queue(scheduler):
    queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
    queue.scheduler = scheduler
    queue.local_prefill_queue = IndexedReqList(
        ListKind.PD_LOCAL_PREFILL, abort=queue._abort_local_prefill
    )
    queue.add = MagicMock()
    queue._local_prefill_fits = MagicMock(return_value=False)
    queue.local_prefill_budget = MagicMock()
    queue.local_prefill_budget.chunk.side_effect = lambda cap: cap
    return queue


GIB, KIB = 1 << 30, 1 << 10


def _cuda(allocated=0, peak=0, free=0, reserved=0):
    """Patch the allocator counters the budget reads (no GPU in this test)."""
    cuda = MagicMock()
    cuda.memory_allocated.return_value = allocated
    cuda.max_memory_allocated.return_value = peak
    cuda.mem_get_info.return_value = (free, 0)
    cuda.memory_reserved.return_value = reserved
    return patch("sglang.srt.disaggregation.decode.torch.cuda", cuda)


def _step(global_num_tokens):
    return SimpleNamespace(global_num_tokens=global_num_tokens, extend_num_tokens=0)


def _scheduler():
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.enable_priority_scheduling = False
    scheduler.abort_on_priority_when_disabled = False
    scheduler.processed_tokens_counter = 7
    scheduler.invariant_checker = MagicMock()
    scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
    scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    scheduler._pending_chunked_abort_req = None
    scheduler.chunked_prefill_size = 64
    scheduler.max_prefill_tokens = 128
    scheduler.last_batch = None
    scheduler.scheduler_stage_metrics = None
    scheduler.request_retirer = leaving_retirer()
    scheduler.disagg_decode_prealloc_queue = _prealloc_queue(scheduler)
    return scheduler


class TestDecodeLocalPrefill(CustomTestCase):
    def test_only_a_peerless_prefill_only_request_is_local(self):
        with envs.SGLANG_DISAGG_DECODE_LOCAL_PREFILL.override(True):
            self.assertTrue(is_decode_local_prefill(_req()))
            self.assertFalse(is_decode_local_prefill(_req(max_new_tokens=2)))
            self.assertFalse(is_decode_local_prefill(_req(bootstrap_room=3)))
        with envs.SGLANG_DISAGG_DECODE_LOCAL_PREFILL.override(False):
            self.assertFalse(is_decode_local_prefill(_req()))

    def test_local_queue_is_a_pd_list(self):
        self.assertIn(ListKind.PD_LOCAL_PREFILL, PD_KINDS)

    def test_decode_intake_queues_a_local_request_apart_from_prealloc(self):
        scheduler = _scheduler()
        local, peer = _req("local"), _req("peer", bootstrap_room=3)
        with envs.SGLANG_DISAGG_DECODE_LOCAL_PREFILL.override(True):
            scheduler._add_request_to_queue(local)
            scheduler._add_request_to_queue(peer)
        queue = scheduler.disagg_decode_prealloc_queue
        self.assertEqual(list(queue.local_prefill_queue), [local])
        self.assertTrue(local.disagg_local_prefill)
        self.assertEqual(local.arrival_processed_tokens, 7)
        queue.add.assert_called_once_with(peer, is_retracted=False)
        self.assertEqual(list(scheduler.waiting_queue), [])

    def test_no_local_work_schedules_nothing(self):
        scheduler = _scheduler()
        scheduler.get_new_batch_prefill = MagicMock()
        running = SimpleNamespace(is_empty=lambda: True)
        self.assertIsNone(scheduler.get_new_local_prefill_batch(running))
        scheduler.get_new_batch_prefill.assert_not_called()

    def test_prefill_pass_reads_the_local_queue_then_restores_waiting(self):
        scheduler = _scheduler()
        landed = scheduler.waiting_queue
        queue = scheduler.disagg_decode_prealloc_queue
        req = _req(input_len=100)
        move([req], queue.local_prefill_queue)
        running = SimpleNamespace(is_empty=lambda: True)
        batch = object()
        seen = []

        def prefill(running_batch):
            seen.append(scheduler.waiting_queue)
            return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

        scheduler.get_new_batch_prefill = prefill
        plan = scheduler.get_new_local_prefill_batch(running)
        self.assertIs(plan.batch_to_run, batch)
        self.assertEqual(seen, [queue.local_prefill_queue])
        self.assertIs(scheduler.waiting_queue, landed)
        queue._local_prefill_fits.assert_not_called()

    def test_refused_admission_asks_whether_the_head_fits(self):
        scheduler = _scheduler()
        queue = scheduler.disagg_decode_prealloc_queue
        move([_req(input_len=100)], queue.local_prefill_queue)
        running = SimpleNamespace(is_empty=lambda: True)
        scheduler.get_new_batch_prefill = lambda running_batch: NextBatchPlan(
            batch_to_run=None, running_batch=running_batch
        )
        plan = scheduler.get_new_local_prefill_batch(running)
        self.assertIsNone(plan.batch_to_run)
        # Full prompt plus its one output token; the window side is one chunk.
        queue._local_prefill_fits.assert_called_once_with(101, 64)

    def test_local_chunk_bounds_the_prefill_pass_then_restores(self):
        scheduler = _scheduler()
        queue = scheduler.disagg_decode_prealloc_queue
        move([_req(input_len=100)], queue.local_prefill_queue)
        running = SimpleNamespace(is_empty=lambda: True)
        seen = []

        def prefill(running_batch):
            seen.append((scheduler.chunked_prefill_size, scheduler.max_prefill_tokens))
            return NextBatchPlan(batch_to_run=None, running_batch=running_batch)

        scheduler.get_new_batch_prefill = prefill
        with envs.SGLANG_DISAGG_DECODE_LOCAL_PREFILL_CHUNK.override(32):
            scheduler.get_new_local_prefill_batch(running)
        self.assertEqual(seen, [(32, 32)])
        self.assertEqual(
            (scheduler.chunked_prefill_size, scheduler.max_prefill_tokens), (64, 128)
        )
        queue._local_prefill_fits.assert_called_once_with(101, 32)

    def test_budget_bounds_the_chunk_below_the_cap(self):
        scheduler = _scheduler()
        queue = scheduler.disagg_decode_prealloc_queue
        move([_req(input_len=100)], queue.local_prefill_queue)
        queue.local_prefill_budget.chunk.side_effect = lambda cap: min(cap, 16)
        running = SimpleNamespace(is_empty=lambda: True)
        seen = []
        batch = object()

        def prefill(running_batch):
            seen.append((scheduler.chunked_prefill_size, scheduler.max_prefill_tokens))
            return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

        scheduler.get_new_batch_prefill = prefill
        with envs.SGLANG_DISAGG_DECODE_LOCAL_PREFILL_CHUNK.override(32):
            scheduler.get_new_local_prefill_batch(running)
        self.assertEqual(seen, [(16, 16)])
        queue.local_prefill_budget.chunk.assert_called_once_with(32)
        # The step that runs is measured at the next pass.
        queue.local_prefill_budget.started.assert_called_once_with(batch)

    def test_budget_is_the_room_over_the_dp_ranks(self):
        budget = DecodeLocalPrefillBudget(15 * GIB, dp_size=16, page_size=128)
        dp_tokens = int(15 * GIB * 0.9 / (1.5 * (1 << 20)))
        self.assertEqual(budget.per_rank_tokens(), dp_tokens // 16 // 128 * 128)
        self.assertEqual(budget.chunk(8192), budget.per_rank_tokens())
        self.assertEqual(budget.chunk(256), 256)

    def test_a_room_without_a_page_per_rank_fails_at_boot(self):
        with self.assertRaisesRegex(RuntimeError, "cannot hold one page per DP rank"):
            DecodeLocalPrefillBudget(1 * GIB, dp_size=16, page_size=128)

    def test_measure_reads_free_and_cached_memory(self):
        with _cuda(allocated=200 * GIB, free=10 * GIB, reserved=205 * GIB):
            budget = DecodeLocalPrefillBudget.measure(None, dp_size=4, page_size=128)
        self.assertEqual(budget.room_bytes, 15 * GIB)

    def test_a_measured_step_sets_the_per_token_cost(self):
        budget = DecodeLocalPrefillBudget(15 * GIB, dp_size=16, page_size=128)
        prior_tokens = budget.per_rank_tokens()
        gathered = 16 * prior_tokens
        with _cuda(allocated=100 * GIB, peak=100 * GIB + gathered * 256 * KIB):
            budget.started(_step([prior_tokens] * 16))
            chunk = budget.chunk(1 << 20)
        self.assertEqual(budget.bytes_per_token, 256 * KIB)
        self.assertEqual(chunk, int(15 * GIB * 0.9 / (256 * KIB)) // 16 // 128 * 128)
        self.assertGreater(chunk, prior_tokens)

    def test_a_smaller_step_keeps_the_larger_measurement(self):
        budget = DecodeLocalPrefillBudget(15 * GIB, dp_size=4, page_size=128)
        with _cuda(allocated=0, peak=8192 * 300 * KIB):
            budget.started(_step([2048] * 4))
            budget.chunk(1 << 20)
        with _cuda(allocated=0, peak=1024 * 900 * KIB):
            budget.started(_step([1024, 0, 0, 0]))
            budget.chunk(1 << 20)
        self.assertEqual(budget.bytes_per_token, 300 * KIB)
        self.assertEqual(budget.measured_tokens, 8192)

    def test_every_rank_full_never_exceeds_the_room(self):
        # The DEP16 crash shape: 14.97 GiB room, MoE launcher ~192 KiB per gathered
        # token plus a fixed 384 MiB (256 experts x 64-row tiles); every rank full.
        room, fixed, per_token = int(14.97 * GIB), 384 << 20, 240 * KIB
        budget = DecodeLocalPrefillBudget(room, dp_size=16, page_size=128)
        gathered = 16 * budget.chunk(8192)
        for _ in range(4):
            self.assertLessEqual(fixed + gathered * per_token, room)
            with _cuda(allocated=0, peak=fixed + gathered * per_token):
                budget.started(_step([gathered // 16] * 16))
                gathered = 16 * budget.chunk(8192)
        self.assertLessEqual(fixed + gathered * per_token, room)
        self.assertLess(gathered, 131_072)
        self.assertGreaterEqual(gathered, 32_768)

    def test_a_step_that_cannot_fit_a_page_per_rank_raises(self):
        budget = DecodeLocalPrefillBudget(15 * GIB, dp_size=16, page_size=128)
        with _cuda(allocated=0, peak=15 * GIB):
            budget.started(_step([128] * 16))
            with self.assertRaisesRegex(RuntimeError, r"cannot\s+hold one page"):
                budget.chunk(8192)

    def test_takes_turns_with_a_running_decode_batch(self):
        scheduler = _scheduler()
        queue = scheduler.disagg_decode_prealloc_queue
        move([_req()], queue.local_prefill_queue)
        scheduler.get_new_batch_prefill = MagicMock()
        scheduler.last_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True)
        )
        running = SimpleNamespace(is_empty=lambda: False)
        plan = scheduler.get_new_local_prefill_batch(running)
        self.assertIsNone(plan.batch_to_run)
        self.assertIs(plan.running_batch, running)
        scheduler.get_new_batch_prefill.assert_not_called()

    def test_decode_step_runs_the_local_batch(self):
        scheduler = _scheduler()
        running = SimpleNamespace(is_empty=lambda: False)
        batch = MagicMock()
        scheduler.get_new_prebuilt_batch = lambda running_batch: None
        scheduler.get_new_local_prefill_batch = lambda running_batch: NextBatchPlan(
            batch_to_run=batch, running_batch=running_batch
        )
        scheduler.update_running_batch = MagicMock()
        scheduler.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda b: b
        )
        with patch("sglang.srt.disaggregation.decode.set_schedule_time_batch"):
            plan = scheduler.get_next_disagg_decode_batch_to_run(running)
        self.assertIs(plan.batch_to_run, batch)
        scheduler.update_running_batch.assert_not_called()

    def test_abort_retires_a_queued_local_request(self):
        scheduler = _scheduler()
        queue = scheduler.disagg_decode_prealloc_queue
        req = _req("victim")
        move([req], queue.local_prefill_queue)
        queue.local_prefill_queue.abort(AbortReq(rid="victim"))
        scheduler.request_retirer.abort.assert_called_once()
        self.assertEqual(list(queue.local_prefill_queue), [])


if __name__ == "__main__":
    unittest.main()
