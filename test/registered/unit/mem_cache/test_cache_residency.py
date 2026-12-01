"""Unit tests for cache_residency.py's logging-only eviction counters."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import os
import unittest
from array import array
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache import cache_residency
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.cache_residency import (
    CacheResidency,
    EvictCounters,
    SubagentEvictFirstTracker,
    _exclusive_chain_kv,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.tree_core_registry import create_tree_core
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    TreePathNodeInfo,
)
from sglang.test.tree_slots import tree_slots_of

STATE = ComponentType.MAMBA


class _FakeTree:
    """Host states by node id; a freed node raises KeyError like the binding."""

    def __init__(self):
        self.states: dict[int, bool] = {}
        self.paths: dict[int, tuple] = {}

    def component_has_host_value_only(self, node, component_type):
        assert component_type == STATE
        return self.states[node]

    def collect_path_info(self, nodes):
        return tuple(self.paths[node] for node in nodes)


def _req(rid, session, parent=None, node=None, n=1000, protected=0):
    return SimpleNamespace(
        rid=rid,
        session_id=session,
        parent_session_id=parent,
        last_node=node,
        origin_input_ids=[0] * n,
        kv=SimpleNamespace(cache_protected_len=protected),
    )


def _match(usable, kv):
    return SimpleNamespace(
        device_prefix_len=usable, host_hit_length=0, full_kv_hit_length=kv
    )


def _counters(tree):
    counts = Counter()
    return EvictCounters(
        tree_core=tree, state_component=STATE, page_size=64, counts=counts
    ), counts


def _info(node, start, end, device, children):
    return TreePathNodeInfo(node, node - 1, start, end, device, children)


class TestRequestCounters(unittest.TestCase):
    def test_kv_past_the_usable_prefix_counts_as_no_state(self):
        counters, counts = _counters(_FakeTree())
        req = _req("a", "s")
        counters.on_match(req, _match(usable=100, kv=900))
        counters.on_match(req, _match(usable=300, kv=900))  # last match wins
        counters.on_release(req)
        self.assertEqual(counts["adm_root_reqs"], 1)
        self.assertEqual(counts["adm_root_usable"], 300)
        self.assertEqual(counts["adm_root_kv_no_state"], 600)
        self.assertEqual(counts["adm_root_kv_no_state_reqs"], 1)
        self.assertEqual(counts["adm_root_plain_miss"], 100)

    def test_lost_checkpoint_split_by_whether_its_state_is_still_there(self):
        tree = _FakeTree()
        tree.states[5] = True
        counters, counts = _counters(tree)
        first = _req("a", "child", "root", node=5, protected=800)
        counters.on_match(first, _match(0, 0))
        counters.on_release(first)
        self.assertEqual(counts["adm_sub_plain_miss"], 1000)
        # Returning with only 100 tokens of K/V left under a present state.
        back = _req("b", "child", "root", node=None)
        counters.on_match(back, _match(usable=100, kv=100))
        counters.on_release(back)
        self.assertEqual(counts["adm_sub_kv_missing_state_present"], 700)
        self.assertEqual(counts["adm_sub_kv_missing_state_present_reqs"], 1)
        self.assertEqual(counts["adm_sub_plain_miss"], 1000 + 1000 - 100 - 700)
        # The same loss with the state gone is a plain miss of cached tokens.
        tree.states[5] = False
        again = _req("c", "child", "root")
        counters.on_match(again, _match(usable=100, kv=100))
        counters.on_release(again)
        self.assertEqual(counts["adm_sub_kv_missing_state_present_reqs"], 1)
        self.assertEqual(counts["adm_sub_plain_miss_prev_cached"], 700)

    def test_a_divergence_inside_the_last_pages_is_not_a_loss(self):
        tree = _FakeTree()
        tree.states[5] = True
        counters, counts = _counters(tree)
        first = _req("a", "s", node=5, protected=800)
        counters.on_match(first, _match(0, 0))
        counters.on_release(first)
        back = _req("b", "s")
        counters.on_match(back, _match(usable=700, kv=700))
        counters.on_release(back)
        self.assertEqual(counts["adm_root_kv_missing_state_present"], 0)
        self.assertEqual(counts["adm_root_plain_miss_prev_cached"], 0)

    def test_idle_sessions_are_counted_again_separately(self):
        counters, counts = _counters(_FakeTree())
        with patch.object(cache_residency.time, "monotonic", return_value=0.0):
            counters.on_release(_req("a", "s", node=None))
        counters._sessions["s"] = (0.0, 5, 0)
        with patch.object(cache_residency.time, "monotonic", return_value=301.0):
            req = _req("b", "s")
            counters.on_match(req, _match(10, 10))
            counters.on_release(req)
        self.assertEqual(counts["adm_root_reqs"], 1)
        self.assertEqual(counts["adm_idle300_reqs"], 1)


class TestStatePoolCounters(unittest.TestCase):
    def test_poll_counts_lost_states_with_age_mark_and_dead_kv(self):
        tree = _FakeTree()
        tree.states.update({5: True, 6: True})
        counters, counts = _counters(tree)
        with patch.object(cache_residency.time, "monotonic", return_value=0.0):
            counters.on_release(_req("a", "child", "root", node=5))
            counters.on_release(_req("b", "other", None, node=6))
        counters.on_marked(["child"])
        # Node 5 loses its state and keeps a 64 + 128 token chain below a fork;
        # node 6 is freed together with its K/V.
        tree.states[5] = False
        del tree.states[6]
        tree.paths[5] = (
            _info(3, 0, 1000, 1000, 2),
            _info(4, 1000, 1128, None, 1),
            _info(5, 1128, 1192, 64, 0),
        )
        with patch.object(cache_residency.time, "monotonic", return_value=400.0):
            counters.poll()
        self.assertEqual(counts["state_lost_sub_n"], 1)
        self.assertEqual(counts["state_lost_sub_marked"], 1)
        self.assertEqual(counts["state_lost_sub_lt1800s"], 1)
        self.assertEqual(counts["state_lost_sub_dead_kv_tokens"], 192)
        self.assertEqual(counts["state_lost_sub_dead_kv_device_tokens"], 64)
        self.assertEqual(counts["state_lost_root_with_kv"], 1)
        self.assertEqual(counts["state_lost_root_age_s"], 400)
        counters.poll()  # each loss is counted once
        self.assertEqual(counts["state_lost_sub_n"], 1)

    def test_a_session_moving_to_a_new_checkpoint_is_not_a_loss(self):
        tree = _FakeTree()
        tree.states.update({5: True, 7: True})
        counters, counts = _counters(tree)
        counters.on_release(_req("a", "s", node=5))
        tree.states[5] = False  # the path cap moved the state to node 7
        counters.on_release(_req("b", "s", node=7))
        counters.poll()
        self.assertEqual(counts["state_lost_root_n"], 0)

    def test_host_drives_count_freed_states_by_pool(self):
        counters, counts = _counters(_FakeTree())
        counters.on_host_eviction(STATE, {STATE: 3})
        counters.on_host_eviction(
            ComponentType.FULL, {ComponentType.FULL: 64, STATE: 2}
        )
        self.assertEqual(counts["host_states_freed_by_state_pool"], 3)
        self.assertEqual(counts["host_states_freed_by_kv_pool"], 2)


class TestSubagentMarkDelay(unittest.TestCase):
    def test_release_to_mark_delay_and_unmarked_children(self):
        tree = _FakeTree()
        counters, counts = _counters(tree)
        mark = MagicMock(return_value=1)
        tracker = SubagentEvictFirstTracker(
            mark_host_evict_first=mark,
            counts=counts,
            note_once=lambda *a: None,
            on_marked=counters.on_marked,
        )
        for rid, session in (("c1", "child1"), ("c2", "child2")):
            req = _req(rid, session, "root", node=9)
            tracker.on_admit(req)
            with patch.object(cache_residency.time, "monotonic", return_value=0.0):
                tracker.on_release(req)
                counters.on_release(req)
        tracker.on_admit(_req("busy", "child2", "root"))
        with patch.object(cache_residency.time, "monotonic", return_value=90.0):
            tracker.on_admit(_req("p", "root"))
        self.assertEqual(counts["sub_marked"], 1)
        self.assertEqual(counts["sub_mark_delay_s"], 90)
        self.assertEqual(counts["sub_mark_delay_lt300s"], 1)
        with patch.object(cache_residency.time, "monotonic", return_value=700.0):
            counters.poll()
        self.assertEqual(counts["sub_unmarked_over_600s"], 1)


class TestExclusiveChainOnRustTreeCore(unittest.TestCase):
    def test_chain_stops_at_the_fork(self):
        core = create_tree_core(
            "rust",
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
                page_size=1,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            ),
            components={},
        )
        nodes = []
        for token_ids in ([1, 2, 3, 4], [1, 2, 9, 9, 9]):
            params = InsertParams(
                key=RadixKey(array("q", token_ids)),
                value=torch.arange(len(token_ids), dtype=torch.int64),
            )
            step = core.begin_insert(params)
            while step.result is None:
                step = core.resume_insert()
            core.end_insert()
            nodes.append(step.result.last_device_node)
        (path,) = core.collect_path_info([nodes[1]])
        self.assertEqual(_exclusive_chain_kv(path), (3, 3))


class TestSwitchOff(unittest.TestCase):
    def _residency(self, **env):
        tree_core = MagicMock()
        with (
            patch.dict(os.environ, env),
            patch(
                "sglang.srt.mem_cache.rust_tree_core.adapter.RustUnifiedTreeCore",
                MagicMock,
            ),
        ):
            residency = CacheResidency(
                tree_core=tree_core, is_write_back=True, state_component=STATE
            )
        return residency, tree_core

    def test_off_by_default_makes_no_calls(self):
        residency, tree_core = self._residency()
        self.assertFalse(residency.evict_counters)
        self.assertIsNone(residency.counters)
        self.assertFalse(residency.any_enabled)
        self.assertEqual(tree_core.mock_calls, [])

    def test_counters_alone_mark_nothing(self):
        residency, tree_core = self._residency(SGLANG_HICACHE_EVICT_COUNTERS="1")
        self.assertIsNotNone(residency.counters)
        self.assertIsNone(residency.subagents)
        tree_core.configure_cache_residency.assert_called_once_with(
            keep_backed_mamba_states=False, host_evict_first=False
        )

    def test_counters_need_write_back(self):
        with patch.dict(os.environ, {"SGLANG_HICACHE_EVICT_COUNTERS": "1"}):
            with self.assertRaises(ValueError):
                CacheResidency(tree_core=MagicMock(), is_write_back=False)


if __name__ == "__main__":
    unittest.main()
