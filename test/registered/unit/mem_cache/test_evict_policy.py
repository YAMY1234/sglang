"""Unit tests for evict_policy.py"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cpu_ci(est_time=5, suite="stage-b-test-cpu-intel")

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.mem_cache import cache_residency
from sglang.srt.mem_cache.cache_residency import SubagentEvictFirstTracker
from sglang.srt.mem_cache.evict_policy import (
    FIFOStrategy,
    FILOStrategy,
    LFUStrategy,
    LRUStrategy,
    MRUStrategy,
    PriorityStrategy,
    SLRUStrategy,
)


def _make_node(**kwargs):
    node = MagicMock()
    node.last_access_time = kwargs.get("last_access_time", 0.0)
    node.hit_count = kwargs.get("hit_count", 0)
    node.creation_time = kwargs.get("creation_time", 0.0)
    node.priority = kwargs.get("priority", 0)
    return node


class TestLRUStrategy(unittest.TestCase):
    def setUp(self):
        self.strategy = LRUStrategy()

    def test_older_access_evicted_first(self):
        old = _make_node(last_access_time=1.0)
        new = _make_node(last_access_time=10.0)
        self.assertLess(
            self.strategy.get_priority(old), self.strategy.get_priority(new)
        )


class TestLFUStrategy(unittest.TestCase):
    def setUp(self):
        self.strategy = LFUStrategy()

    def test_lower_hit_count_evicted_first(self):
        cold = _make_node(hit_count=1, last_access_time=10.0)
        hot = _make_node(hit_count=100, last_access_time=1.0)
        self.assertLess(
            self.strategy.get_priority(cold), self.strategy.get_priority(hot)
        )

    def test_same_hit_count_older_access_evicted_first(self):
        old = _make_node(hit_count=3, last_access_time=1.0)
        new = _make_node(hit_count=3, last_access_time=10.0)
        self.assertLess(
            self.strategy.get_priority(old), self.strategy.get_priority(new)
        )


class TestFIFOStrategy(unittest.TestCase):
    def setUp(self):
        self.strategy = FIFOStrategy()

    def test_earlier_created_evicted_first(self):
        first = _make_node(creation_time=1.0)
        second = _make_node(creation_time=5.0)
        self.assertLess(
            self.strategy.get_priority(first), self.strategy.get_priority(second)
        )


class TestMRUStrategy(unittest.TestCase):
    def setUp(self):
        self.strategy = MRUStrategy()

    def test_most_recently_used_evicted_first(self):
        """MRU evicts the most recently accessed node first (lowest priority value)."""
        old = _make_node(last_access_time=1.0)
        new = _make_node(last_access_time=10.0)
        self.assertLess(
            self.strategy.get_priority(new), self.strategy.get_priority(old)
        )


class TestFILOStrategy(unittest.TestCase):
    def setUp(self):
        self.strategy = FILOStrategy()

    def test_last_created_evicted_first(self):
        """FILO evicts the most recently created node first."""
        first = _make_node(creation_time=1.0)
        second = _make_node(creation_time=5.0)
        self.assertLess(
            self.strategy.get_priority(second), self.strategy.get_priority(first)
        )


class TestPriorityStrategy(unittest.TestCase):
    def setUp(self):
        self.strategy = PriorityStrategy()

    def test_lower_priority_evicted_first(self):
        low = _make_node(priority=1, last_access_time=10.0)
        high = _make_node(priority=5, last_access_time=1.0)
        self.assertLess(
            self.strategy.get_priority(low), self.strategy.get_priority(high)
        )

    def test_same_priority_older_access_evicted_first(self):
        old = _make_node(priority=3, last_access_time=1.0)
        new = _make_node(priority=3, last_access_time=10.0)
        self.assertLess(
            self.strategy.get_priority(old), self.strategy.get_priority(new)
        )


class TestSLRUStrategy(unittest.TestCase):
    def setUp(self):
        self.strategy = SLRUStrategy(protected_threshold=2)

    def test_probationary_segment(self):
        node = _make_node(hit_count=1, last_access_time=5.0)
        self.assertEqual(self.strategy.get_priority(node), (0, 5.0))

    def test_protected_segment(self):
        node = _make_node(hit_count=2, last_access_time=5.0)
        self.assertEqual(self.strategy.get_priority(node), (1, 5.0))

    def test_highly_accessed_is_protected(self):
        node = _make_node(hit_count=100, last_access_time=5.0)
        self.assertEqual(self.strategy.get_priority(node), (1, 5.0))

    def test_probationary_evicted_before_protected(self):
        prob = _make_node(hit_count=1, last_access_time=10.0)
        prot = _make_node(hit_count=5, last_access_time=1.0)
        self.assertLess(
            self.strategy.get_priority(prob), self.strategy.get_priority(prot)
        )

    def test_same_segment_older_access_evicted_first(self):
        old = _make_node(hit_count=0, last_access_time=1.0)
        new = _make_node(hit_count=0, last_access_time=10.0)
        self.assertLess(
            self.strategy.get_priority(old), self.strategy.get_priority(new)
        )

    def test_custom_threshold(self):
        strategy = SLRUStrategy(protected_threshold=5)
        below = _make_node(hit_count=4, last_access_time=1.0)
        at = _make_node(hit_count=5, last_access_time=1.0)
        self.assertEqual(strategy.get_priority(below), (0, 1.0))
        self.assertEqual(strategy.get_priority(at), (1, 1.0))


class TestEvictionOrdering(unittest.TestCase):
    """Integration-style test: sort a list of nodes by eviction priority."""

    def test_lru_ordering(self):
        strategy = LRUStrategy()
        nodes = [
            _make_node(last_access_time=5.0),
            _make_node(last_access_time=1.0),
            _make_node(last_access_time=3.0),
        ]
        eviction_order = sorted(nodes, key=strategy.get_priority)
        times = [n.last_access_time for n in eviction_order]
        self.assertEqual(times, [1.0, 3.0, 5.0])

    def test_slru_ordering(self):
        strategy = SLRUStrategy(protected_threshold=2)
        nodes = [
            _make_node(hit_count=5, last_access_time=1.0),  # protected, old
            _make_node(hit_count=0, last_access_time=10.0),  # probationary, new
            _make_node(hit_count=0, last_access_time=2.0),  # probationary, old
            _make_node(hit_count=3, last_access_time=8.0),  # protected, new
        ]
        eviction_order = sorted(nodes, key=strategy.get_priority)
        expected = [
            (0, 2.0),  # probationary old
            (0, 10.0),  # probationary new
            (1, 1.0),  # protected old
            (1, 8.0),  # protected new
        ]
        actual = [strategy.get_priority(n) for n in eviction_order]
        self.assertEqual(actual, expected)


class TestSubagentEvictFirstTracker(unittest.TestCase):
    """Host evict-first marks of sub-agent sessions (S6 F2 and S12 F2idle)."""

    def _tracker(self, first_prompt_max, idle_s):
        for name, value in (
            ("_S6_SUBAGENT_FIRST_PROMPT_MAX", first_prompt_max),
            ("_S12_SUBAGENT_IDLE_MARK_S", idle_s),
        ):
            p = patch.object(cache_residency, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.marked = []
        self.now = 0.0
        self.counts = Counter()
        tracker = SubagentEvictFirstTracker(
            mark_host_evict_first=lambda ids: self.marked.append(list(ids))
            or len(ids),
            counts=self.counts,
            note_once=lambda *args: None,
        )
        tracker._clock = lambda: self.now
        self.rid = 0
        return tracker

    def _turn(self, tracker, session, parent, isl, node, t_admit, t_release):
        self.rid += 1
        req = SimpleNamespace(
            rid=f"r{self.rid}",
            session_id=session,
            parent_session_id=parent,
            origin_input_ids=[0] * isl,
            last_node=None,
            time_stats=SimpleNamespace(wait_queue_entry_time=t_admit),
        )
        self.now = t_admit
        tracker.on_admit(req)
        if t_release is not None:
            self.now = t_release
            req.last_node = node
            tracker.on_release(req)
        return req

    def _poll(self, tracker, t):
        self._turn(tracker, "other", None, 10, None, t, None)

    def test_idle_mark_after_idle_window(self):
        tracker = self._tracker(32768, 30.0)
        self._turn(tracker, "main", None, 50000, 1, 0.0, 5.0)
        self._turn(tracker, "sub", "main", 1000, 7, 6.0, 10.0)
        self.assertEqual(self.marked, [])  # no mark at release
        self._poll(tracker, 39.9)
        self.assertEqual(self.marked, [])
        self._poll(tracker, 40.0)
        self.assertEqual(self.marked, [[7]])
        self.assertEqual(self.counts["s12_idle_children"], 1)
        self._poll(tracker, 100.0)
        self.assertEqual(self.marked, [[7]])  # marked once

    def test_short_gap_turn_keeps_path(self):
        tracker = self._tracker(32768, 30.0)
        self._turn(tracker, "sub", "main", 1000, 7, 0.0, 10.0)
        # Next turn arrives 15 s later and runs past the first due time (40 s).
        req = self._turn(tracker, "sub", "main", 1200, None, 25.0, None)
        self._poll(tracker, 41.0)
        self.assertEqual(self.marked, [])
        self.assertEqual(self.counts["s12_idle_busy"], 1)
        self.now = 45.0
        req.last_node = 8
        tracker.on_release(req)
        self._poll(tracker, 74.0)
        self.assertEqual(self.marked, [])
        self._poll(tracker, 75.0)
        self.assertEqual(self.marked, [[7, 8]])

    def test_release_rearms_idle_window(self):
        tracker = self._tracker(32768, 30.0)
        self._turn(tracker, "sub", "main", 1000, 7, 0.0, 10.0)
        self._turn(tracker, "sub", "main", 1100, 8, 20.0, 25.0)
        self._poll(tracker, 41.0)
        self.assertEqual(self.marked, [])
        self._poll(tracker, 55.0)
        self.assertEqual(self.marked, [[7, 8]])

    def test_long_first_prompt_keeps_parent_rule(self):
        tracker = self._tracker(32768, 30.0)
        self._turn(tracker, "flat", "main", 40000, 9, 0.0, 10.0)
        self._turn(tracker, "flat", "main", 1000, 10, 15.0, 20.0)
        self._poll(tracker, 100.0)
        self.assertEqual(self.marked, [])
        # The parent's next request still demotes its finished children.
        self._turn(tracker, "main", None, 60000, None, 101.0, None)
        self.assertEqual(self.marked, [[9, 10]])

    def test_parent_demote_after_idle_mark_is_empty(self):
        tracker = self._tracker(32768, 30.0)
        self._turn(tracker, "sub", "main", 1000, 7, 0.0, 10.0)
        self._poll(tracker, 40.0)
        self._turn(tracker, "main", None, 60000, None, 50.0, None)
        self.assertEqual(self.marked, [[7]])

    def test_zero_idle_marks_at_release(self):
        tracker = self._tracker(32768, 0.0)
        self._turn(tracker, "sub", "main", 1000, 7, 0.0, 10.0)
        self.assertEqual(self.marked, [[7]])
        self.assertEqual(self.counts["s6_release_marks"], 1)

    def test_off_by_default(self):
        tracker = self._tracker(0, 30.0)
        self._turn(tracker, "sub", "main", 1000, 7, 0.0, 10.0)
        self._poll(tracker, 100.0)
        self.assertEqual(self.marked, [])

    def _liveness(self):
        p = patch.object(cache_residency, "_S13_LIVENESS", True)
        p.start()
        self.addCleanup(p.stop)
        return self._tracker(0, 0.0)

    def test_liveness_one_shot_short_first_prompt(self):
        tracker = self._liveness()
        self._turn(tracker, "side", "main", 1000, 7, 0.0, 10.0)
        self._poll(tracker, 14.9)
        self.assertEqual(self.marked, [])
        self._poll(tracker, 15.0)
        self.assertEqual(self.marked, [[7]])
        self.assertEqual(self.counts["s13_liv_children"], 1)
        self.assertEqual(self.counts["s13_liv_first_small"], 1)

    def test_liveness_long_first_prompt_child(self):
        tracker = self._liveness()
        self._turn(tracker, "flat", "main", 40000, 9, 0.0, 10.0)
        self._poll(tracker, 39.9)
        self.assertEqual(self.marked, [])
        self._poll(tracker, 40.0)
        self.assertEqual(self.marked, [[9]])
        self.assertEqual(self.counts["s13_liv_first"], 1)

    def test_liveness_threshold_follows_own_gaps(self):
        tracker = self._liveness()
        self._turn(tracker, "sub", "main", 20000, 7, 0.0, 10.0)
        self._turn(tracker, "sub", "main", 20500, 8, 25.0, 30.0)  # gap 15 -> wait 30
        self._poll(tracker, 50.0)
        self.assertEqual(self.marked, [])
        self._turn(tracker, "sub", "main", 21000, 9, 55.0, 60.0)  # gap 25 -> wait 50
        self._poll(tracker, 109.9)
        self.assertEqual(self.marked, [])
        self._poll(tracker, 110.0)
        self.assertEqual(self.marked, [[7, 8, 9]])
        self.assertEqual(self.counts["s13_liv_adaptive"], 1)

    def test_liveness_wait_is_capped(self):
        tracker = self._liveness()
        self._turn(tracker, "flat", "main", 40000, 7, 0.0, 10.0)  # first: wait 30
        self._turn(tracker, "flat", "main", 41000, 8, 39.0, 40.0)  # gap 29 -> wait 58
        self._turn(tracker, "flat", "main", 42000, 9, 95.0, 100.0)  # gap 55 -> wait 110
        self._turn(tracker, "flat", "main", 43000, 10, 205.0, 210.0)  # gap 105 -> wait 120 (cap)
        self._poll(tracker, 329.9)
        self.assertEqual(self.marked, [])
        self._poll(tracker, 330.0)
        self.assertEqual(self.marked, [[7, 8, 9, 10]])

    def test_liveness_in_flight_turn_keeps_path(self):
        tracker = self._liveness()
        self._turn(tracker, "sub", "main", 1000, 7, 0.0, 10.0)  # wait 5
        req = self._turn(tracker, "sub", "main", 1200, None, 12.0, None)
        self._poll(tracker, 100.0)
        self.assertEqual(self.marked, [])
        self.now = 101.0
        req.last_node = 8
        tracker.on_release(req)  # gap 2 -> wait 30 (floor)
        self._poll(tracker, 130.9)
        self.assertEqual(self.marked, [])
        self._poll(tracker, 131.0)
        self.assertEqual(self.marked, [[7, 8]])

    def test_liveness_long_first_prompt_cap(self):
        tracker = self._liveness()
        p = patch.object(cache_residency, "_S13_TCAP_LONG_S", 60.0)
        p.start()
        self.addCleanup(p.stop)
        self._turn(tracker, "flat", "main", 40000, 7, 0.0, 10.0)
        self._turn(tracker, "flat", "main", 41000, 8, 39.0, 40.0)  # gap 29 -> wait min(60, 58)
        self._turn(tracker, "flat", "main", 42000, 9, 95.0, 100.0)  # gap 55 -> wait 60 (long cap)
        self._poll(tracker, 159.9)
        self.assertEqual(self.marked, [])
        self._poll(tracker, 160.0)
        self.assertEqual(self.marked, [[7, 8, 9]])

    def test_liveness_first_prompt_filter(self):
        tracker = self._liveness()
        p = patch.object(cache_residency, "_S13_FIRST_MAX", 32768)
        p.start()
        self.addCleanup(p.stop)
        self._turn(tracker, "flat", "main", 40000, 9, 0.0, 10.0)
        self._turn(tracker, "side", "main", 1000, 7, 0.0, 10.0)
        self._poll(tracker, 100.0)
        self.assertEqual(self.marked, [[7]])
        # The long-first-prompt child keeps the parent rule.
        self._turn(tracker, "main", None, 60000, None, 101.0, None)
        self.assertEqual(self.marked, [[7], [9]])

    def test_liveness_replaces_s12_rule(self):
        tracker = self._tracker(32768, 30.0)
        p = patch.object(cache_residency, "_S13_LIVENESS", True)
        p.start()
        self.addCleanup(p.stop)
        self._turn(tracker, "side", "main", 1000, 7, 0.0, 10.0)
        self._poll(tracker, 100.0)
        self.assertEqual(self.marked, [[7]])
        self.assertEqual(self.counts["s12_idle_children"], 0)


if __name__ == "__main__":
    unittest.main()
