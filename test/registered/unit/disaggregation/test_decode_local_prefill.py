"""A PD decode server prefills a prefill-only request (max_new_tokens 1) that
arrives without a prefill peer (SGLANG_DISAGG_DECODE_LOCAL_PREFILL)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.decode import (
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
    return queue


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
