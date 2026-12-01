"""Tests for gating the prefill/decode interval on running batch size."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler import MemGatedPrefillAdmission, Scheduler

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _make_scheduler(*, interval: int, min_bs: int) -> Scheduler:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.prefill_decode_interval = interval
    scheduler._prefill_decode_interval_remaining = 0
    scheduler.prefill_decode_interval_min_bs = min_bs
    scheduler.require_mlp_sync = False
    return scheduler


def _arm(scheduler: Scheduler) -> None:
    scheduler._arm_prefill_decode_interval(
        SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            is_extend_in_batch=False,
        )
    )


def _make_running_batch(batch_size: int):
    return SimpleNamespace(batch_size=lambda: batch_size)


class TestPrefillDecodeIntervalMinBs(unittest.TestCase):
    def test_small_running_batch_admits_prefill_and_clears_interval(self):
        scheduler = _make_scheduler(interval=4, min_bs=8)
        _arm(scheduler)

        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(7)))
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)
        # The cleared interval does not resume once the batch grows.
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(8)))

    def test_large_running_batch_defers_prefill(self):
        scheduler = _make_scheduler(interval=2, min_bs=8)
        _arm(scheduler)

        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(8)))
        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(9)))
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(9)))

    def test_running_batch_shrinking_below_threshold_ends_interval(self):
        scheduler = _make_scheduler(interval=4, min_bs=8)
        _arm(scheduler)

        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(8)))
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(5)))
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)


def _make_gated_scheduler(
    usage, *, interval=15, max_consec=2, min_decode=1, queue=1, gate=True, clock=None
) -> Scheduler:
    scheduler = _make_scheduler(interval=interval, min_bs=44)
    scheduler.waiting_queue = [object()] * queue
    scheduler.chunked_req = None
    scheduler._s10_gate = MemGatedPrefillAdmission(
        gate=gate,
        threshold=0.9,
        max_consec_prefill=max_consec,
        min_decode_rounds=min_decode,
        log_interval_s=300,
        usage_fn=lambda: usage[0],
        log_enabled=False,
        clock=clock or (lambda: 0.0),
    )
    return scheduler


def _batch(*, extend: bool, bs: int = 4):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: extend, is_idle=lambda: False),
        is_extend_in_batch=extend,
        batch_size=lambda: bs,
    )


class TestMemGatedPrefillAdmission(unittest.TestCase):
    def test_off_by_default(self):
        self.assertIsNone(Scheduler._s10_gate)
        env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_S10_")}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertIsNone(MemGatedPrefillAdmission.from_env(lambda: 0.0, False))

    def test_from_env_reads_knobs(self):
        env = {
            "SGLANG_S10_MEM_GATE": "1",
            "SGLANG_S10_MEM_GATE_USAGE": "0.85",
            "SGLANG_S10_MEM_GATE_MAX_CONSEC_PREFILL": "3",
            "SGLANG_S10_MEM_GATE_MIN_DECODE_ROUNDS": "2",
        }
        with mock.patch.dict(os.environ, env):
            gate = MemGatedPrefillAdmission.from_env(lambda: 0.0, False)
        self.assertTrue(gate.gate)
        self.assertEqual(
            (gate.threshold, gate.max_consec_prefill, gate.min_decode_rounds),
            (0.85, 3, 2),
        )
        with mock.patch.dict(os.environ, {"SGLANG_S10_STATS": "1"}):
            self.assertFalse(MemGatedPrefillAdmission.from_env(lambda: 0.0, False).gate)

    def test_below_threshold_admits_right_after_a_prefill(self):
        scheduler = _make_gated_scheduler([0.5], max_consec=0)
        scheduler._arm_prefill_decode_interval(_batch(extend=True))

        # The stock interval (15) is not armed; the gate admits on usage alone.
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(80)))

    def test_usage_at_threshold_defers_until_it_drops(self):
        usage = [0.9]
        scheduler = _make_gated_scheduler(usage)

        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(95)))
        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(95)))
        usage[0] = 0.899
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(94)))
        self.assertEqual(scheduler._s10_gate._win["blocked"], 2)

    def test_nothing_pending_does_not_read_usage(self):
        def boom():
            raise AssertionError("usage read without a pending request")

        scheduler = _make_gated_scheduler([0.0], queue=0)
        scheduler._s10_gate.usage_fn = boom
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(95)))

        # A continuing chunked request is pending work.
        scheduler._s10_gate.usage_fn = lambda: 0.95
        scheduler.chunked_req = object()
        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(95)))

    def test_empty_running_batch_never_defers(self):
        scheduler = _make_gated_scheduler([0.99])
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(0)))

    def test_cadence_guard_after_consecutive_prefills(self):
        scheduler = _make_gated_scheduler([0.1], max_consec=2, min_decode=1)
        running = _make_running_batch(30)

        self.assertFalse(scheduler._should_defer_prefill(running))
        scheduler._arm_prefill_decode_interval(_batch(extend=True))
        self.assertFalse(scheduler._should_defer_prefill(running))
        scheduler._arm_prefill_decode_interval(_batch(extend=True))
        # Two back-to-back prefills: the next round is decode even below the threshold.
        self.assertTrue(scheduler._should_defer_prefill(running))
        scheduler._arm_prefill_decode_interval(_batch(extend=False, bs=30))
        self.assertFalse(scheduler._should_defer_prefill(running))

        # A decode round in between resets the streak.
        scheduler._arm_prefill_decode_interval(_batch(extend=True))
        scheduler._arm_prefill_decode_interval(_batch(extend=False, bs=31))
        scheduler._arm_prefill_decode_interval(_batch(extend=True))
        self.assertFalse(scheduler._should_defer_prefill(running))
        self.assertEqual(scheduler._s10_gate._win["guard"], 1)

    def test_window_stats_and_rollover(self):
        now = [0.0]
        usage = [0.88]
        scheduler = _make_gated_scheduler(usage, clock=lambda: now[0])
        gate = scheduler._s10_gate
        for _ in range(3):
            scheduler._arm_prefill_decode_interval(_batch(extend=True))
            for bs in range(90, 100):
                scheduler._arm_prefill_decode_interval(_batch(extend=False, bs=bs))

        stats = gate.window_stats(now[0])
        self.assertEqual((stats["prefill"], stats["decode"]), (3, 30))
        self.assertEqual(stats["eff_pdi"], 10.0)
        self.assertEqual(stats["bs_mean"], 94.5)
        self.assertEqual(stats["bs_p10_p50_p90"], [91, 94, 98])
        self.assertEqual(stats["usage_p50_p90_p99"], [0.88, 0.88, 0.88])
        self.assertEqual(stats["queue_mean"], 1.0)

        now[0] = 301.0
        scheduler._arm_prefill_decode_interval(_batch(extend=False, bs=95))
        self.assertEqual(gate.totals["decode"], 31)
        self.assertEqual(gate.window_stats(now[0])["decode"], 0)

    def test_stats_only_keeps_the_stock_interval(self):
        scheduler = _make_gated_scheduler([0.1], interval=2, gate=False)
        scheduler._arm_prefill_decode_interval(_batch(extend=True))

        self.assertEqual(scheduler._prefill_decode_interval_remaining, 2)
        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(60)))
        self.assertEqual(scheduler._s10_gate._win["prefill"], 1)


if __name__ == "__main__":
    unittest.main()
