"""CE gate diagnostics attribute scheduler blocking, not worker elapsed time."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.managers import pp_ce_push


class TestGateWaitAttribution(unittest.TestCase):
    def test_intersects_phases_with_scheduler_wait(self):
        trace = pp_ce_push._GateWaitTrace()
        trace.start, trace.ready, trace.slot, trace.enqueued = (
            10_000_000, 30_000_000, 70_000_000, 75_000_000
        )
        # The worker spent 20 ms waiting for readiness, all before the scheduler
        # arrived. Counting its full durations would misidentify the bottleneck.
        stats = trace.blocking_stats(50_000_000, 80_000_000)
        self.assertEqual(stats, {
            "wait_n": 1, "wait_ms": 30, "queue_ms": 0, "ready_ms": 0,
            "slot_ms": 20, "enqueue_ms": 5, "wake_ms": 5,
        })
        stats = trace.blocking_stats(0, 80_000_000)
        self.assertEqual(stats["ready_ms"], 20)
        self.assertEqual(stats["queue_ms"], 10)
        self.assertEqual(sum(stats[name] for name in (
            "queue_ms", "ready_ms", "slot_ms", "enqueue_ms", "wake_ms"
        )), stats["wait_ms"])

    def test_already_enqueued_work_has_no_ready_or_slot_wait(self):
        trace = pp_ce_push._GateWaitTrace()
        trace.start, trace.ready, trace.slot, trace.enqueued = (1, 2, 3, 4)
        stats = trace.blocking_stats(5, 7)
        self.assertEqual(stats["ready_ms"], 0)
        self.assertEqual(stats["slot_ms"], 0)
        self.assertEqual(stats["wake_ms"], stats["wait_ms"])

    def test_ready_observer_keeps_exactly_one_existing_synchronize(self):
        trace = pp_ce_push._GateWaitTrace()
        ready = Mock()
        with patch.object(pp_ce_push.time, "perf_counter_ns", side_effect=(10, 20)):
            pp_ce_push._DiagnosedGateReady(ready, trace).synchronize()
        ready.synchronize.assert_called_once_with()
        self.assertEqual((trace.start, trace.ready), (10, 20))

    def test_ordinary_work_does_not_read_clock_or_add_a_wait(self):
        landing = SimpleNamespace(enqueued=Mock(), done=object())
        stream = Mock()
        with patch.object(pp_ce_push.time, "perf_counter_ns", side_effect=AssertionError), \
             patch.object(pp_ce_push.torch.cuda, "current_stream", return_value=stream):
            pp_ce_push._GatedWork(landing).wait()
        landing.enqueued.wait.assert_called_once_with()
        stream.wait_event.assert_called_once_with(landing.done)

    def test_selecting_diagnostics_does_not_change_existing_work(self):
        ce = pp_ce_push.PPCEPush.__new__(pp_ce_push.PPCEPush)
        ce._gate_wait_diag = False
        ce._gate_wait_stats = {}
        ordinary_push = ce.push.__func__
        ce.gate_wait_diag = True
        self.assertIs(ce.push.__func__, pp_ce_push.PPCEPush._push_with_gate_diag)
        ce._record_gate_wait({"wait_n": 1, "ready_ms": 3})
        ce._record_gate_wait({"wait_n": 1, "ready_ms": 7})
        self.assertEqual(ce.take_gate_wait_stats(), {"wait_n": 2, "ready_ms": 10})
        self.assertEqual(ce.take_gate_wait_stats(), {})
        ce.gate_wait_diag = False
        self.assertIs(ce.push.__func__, ordinary_push)


if __name__ == "__main__":
    unittest.main()
