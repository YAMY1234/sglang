"""Local tier handover (unified_cache_handover) on a window tree: the claimer's
pages fill FULL rows only, and SWA loads its window as in load_back."""

import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    InitLoadBackParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_handover import (
    LOCAL_HANDOVER_CAPABILITY,
    local_handover_refusal,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinker,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

FULL, SWA = ComponentType.FULL, ComponentType.SWA
REFUSED = "tree components other than FULL"
PAGE, WINDOW = 2, 4


class _Claimer:
    """Hands over ``pages`` at the logical runs ``accepted`` (None: no receipt)."""

    def __init__(self):
        self.accepted, self.pages, self.calls = None, [], []

    def claim_local(self, rid, logical_a, logical_b):
        self.calls.append((rid, logical_a, logical_b))
        if self.accepted is None:
            return None
        return SimpleNamespace(accepted=self.accepted, pages=self.pages, failed=False)


class _TierLinker(UnifiedCacheLinker):
    """Restores every looked-up page and records the loads it is given."""

    def __init__(self, claimer):
        self.layer_done_counter = object()
        self.pools = dict.fromkeys((PoolName.KV, PoolName.SWA))
        self.local_tier_claimer = claimer
        self.queued = True
        self.loads = {}

    def lookup(self, rid, transfers):
        return list(range(1, len(transfers[0].keys) + 1))

    def load(self, rid, transfers):
        self.loads[rid] = {transfer.name: transfer for transfer in transfers}
        return self.queued

    def start_layer_wise_loading(self):
        return -1

    def finish_layer_wise_loading(self, counter_index):
        return True

    def cancel_queued_load(self, rid):
        return False

    def offload(self, transfers, session_id=None):
        return False

    def num_completed_offloads(self):
        return 0

    def pop_completed_offload(self):
        return False

    def reset(self):
        pass

    def close(self):
        pass


def _window_fixture(test):
    """A FULL + SWA tree on the SWA allocator (CPU unless CUDA is present)."""
    if not torch.cuda.is_available():
        patcher = mock.patch.object(fixtures, "get_device", return_value="cpu")
        patcher.start()
        test.addCleanup(patcher.stop)
    test.cfg = CacheConfig(
        page_size=PAGE,
        components=(FULL, SWA),
        sliding_window_size=WINDOW,
        kv_size=64,
        max_context_len=64,
    )
    return fixtures.build_fixture(test.cfg)


class TestLocalHandoverRefusal(CustomTestCase):
    def setUp(self):
        _, self.window_allocator, _ = _window_fixture(self)
        self.paged = self.window_allocator.full_attn_allocator

    def refusal(self, allocator, components):
        return local_handover_refusal(allocator, PAGE, components, "layer_wise", 1)

    def test_other_component_sets_keep_the_same_refusal(self):
        others = (
            [SWA],
            [FULL, ComponentType.MAMBA],
            [FULL, SWA, ComponentType.MAMBA],
            [FULL, ComponentType.C128],
            [FULL, SWA, ComponentType.C128],
        )
        for allocator in (self.paged, self.window_allocator):
            for components in others:
                with self.subTest(allocator=type(allocator).__name__, c=components):
                    self.assertEqual(self.refusal(allocator, components), REFUSED)

    def test_window_tree_takes_the_full_side_of_the_swa_allocator(self):
        self.assertIsNone(self.refusal(self.window_allocator, [FULL, SWA]))
        self.assertIsNone(self.refusal(self.paged, [FULL]))
        self.assertEqual(
            self.refusal(self.paged, [FULL, SWA]),
            "allocator PagedTokenToKVPoolAllocator is not SWATokenToKVPoolAllocator",
        )
        self.assertEqual(
            self.refusal(self.window_allocator, [FULL]),
            "allocator SWATokenToKVPoolAllocator is not PagedTokenToKVPoolAllocator",
        )
        self.assertEqual(
            local_handover_refusal(
                self.window_allocator, 4, [FULL, SWA], "layer_wise", 1
            ),
            f"allocator page {PAGE} != cache page 4",
        )


class TestWindowTreeHandover(UnifiedRadixCacheFixtures, CustomTestCase):
    def setUp(self):
        self.cache, self.allocator, self.req_pool = _window_fixture(self)
        self.full_side = self.allocator.full_attn_allocator
        self.window_side = self.allocator.swa_attn_allocator
        self.claimer = _Claimer()
        self.linker = _TierLinker(self.claimer)
        self.cache.init_cache_linker(self.linker)
        self.wrapper = self.cache.linker
        self.window = self.cache.window_sub_pool_of_slot(SWA)

    def _hold(self, num_pages):
        """Tier pages: FULL pages the claimer owns until it hands them over."""
        tokens = self.full_side.alloc(num_pages * PAGE)
        return (tokens[::PAGE] // PAGE).tolist()

    def _load(self, tokens, accepted=None, pages=()):
        self.claimer.accepted, self.claimer.pages = accepted, list(pages)
        req = self._make_req(self.req_pool)
        match = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)), req=req)
        )
        self.assertEqual(match.host_hit_length, len(tokens))
        self._apply_match_to_req(req, match)
        loaded, _ = self.cache.init_load_back(
            InitLoadBackParams(
                best_match_node=match.best_match_node,
                host_hit_length=match.host_hit_length,
                req=req,
            )
        )
        return req, loaded

    def _counters(self):
        stats = self.wrapper.local_handover.stats
        return tuple(
            stats[f"handover_{name}"] for name in ("loads", "pages", "swa_loads")
        )

    def _window_state(self, req):
        """What SWA's LOAD and PREPARE leave: its transfer, binding and range."""
        loads = self.linker.loads[req.rid]
        full, window = loads[PoolName.KV], loads[PoolName.SWA]
        mapping = self.allocator.full_to_swa_index_mapping
        bound = mapping[full.device_indices].tolist()
        return dict(
            keys=window.keys == full.keys[-(WINDOW // PAGE) :],
            slots=len(window.device_indices),
            bound=bound[-WINDOW:] == window.device_indices.tolist(),
            unbound=bound[:-WINDOW] == [0] * (len(bound) - WINDOW),
            evicted=req.kv.get_evicted_seqlen(self.window),
        )

    def test_window_tree_selects_the_handover(self):
        self.assertEqual(
            self.wrapper.local_handover.capability,
            "unified_cache_linker.local_handover.paged_full.v1",
        )
        self.assertEqual(
            self.wrapper.local_handover.capability, LOCAL_HANDOVER_CAPABILITY
        )
        self.assertEqual(self.wrapper.load_back, self.wrapper._load_back_handover)
        self.assertEqual(
            [c.component_type for c in self.wrapper._components], [FULL, SWA]
        )

    def test_handed_pages_fill_full_rows_only_and_swa_loads_its_window(self):
        pages = self._hold(2)
        full_free, window_free = (
            self.full_side.available_size(),
            self.window_side.available_size(),
        )
        tokens = list(range(1, 9))
        req, loaded = self._load(tokens, accepted=[(1, 100, 2)], pages=pages)

        self.assertEqual(loaded, 8)
        self.assertEqual(self.claimer.calls, [(req.rid, 0, 4)])
        full = self.linker.loads[req.rid][PoolName.KV].device_indices.tolist()
        handed = [page * PAGE + offset for page in pages for offset in range(PAGE)]
        self.assertEqual(full[2:6], handed)
        self.assertFalse(set(full[:2] + full[6:]) & set(handed))
        # FULL allocated the two other pages only; SWA its two window pages.
        self.assertEqual(self.full_side.available_size(), full_free - 2 * PAGE)
        self.assertEqual(self.window_side.available_size(), window_free - WINDOW)
        self.assertEqual(
            self._window_state(req),
            dict(keys=True, slots=WINDOW, bound=True, unbound=True, evicted=8 - WINDOW),
        )
        self.assertEqual(self.wrapper.private_load_indices[req.rid].tolist(), full)
        self.assertEqual(self.wrapper.inflight_load_rids, [req.rid])
        self.assertEqual(self._counters(), (1, 2, 1))

    def test_window_bookkeeping_matches_load_back(self):
        plain, _ = self._load(list(range(1, 9)))
        self.assertEqual(self._counters(), (0, 0, 0))
        handed, _ = self._load(
            list(range(101, 109)), accepted=[(2, 7, 2)], pages=self._hold(2)
        )
        self.assertEqual(self._counters(), (1, 2, 1))
        self.assertEqual(self._window_state(handed), self._window_state(plain))
        # Two accepted runs on one load: their pages add up, one window load.
        split, _ = self._load(
            list(range(201, 209)), accepted=[(0, 3, 1), (2, 9, 1)], pages=self._hold(2)
        )
        self.assertEqual(self._counters(), (2, 4, 2))
        self.assertEqual(self._window_state(split), self._window_state(plain))

    def test_refused_load_frees_handed_full_and_swa_pages(self):
        full_free, window_free = (
            self.full_side.available_size(),
            self.window_side.available_size(),
        )
        pages = self._hold(2)
        self.linker.queued = False
        req, loaded = self._load(list(range(1, 9)), accepted=[(0, 0, 2)], pages=pages)

        self.assertEqual(loaded, 0)
        self.assertEqual(set(self.linker.loads[req.rid]), {PoolName.KV, PoolName.SWA})
        self.assertEqual(self.full_side.available_size(), full_free)
        self.assertEqual(self.window_side.available_size(), window_free)
        # (the mapping's last slot is its -1 sentinel)
        self.assertEqual(
            int(self.allocator.full_to_swa_index_mapping[:-1].count_nonzero()), 0
        )
        self.assertNotIn(req.rid, self.wrapper.private_load_indices)
        self.assertEqual(self.wrapper.inflight_load_rids, [])
        # Handed over, then freed by ABORT: no window was loaded.
        self.assertEqual(self._counters(), (1, 2, 0))

    def test_swa_allocation_failure_frees_handed_full_pages(self):
        full_free = self.full_side.available_size()
        pages = self._hold(2)
        self.window_side.alloc(self.window_side.available_size())
        req, loaded = self._load(list(range(1, 9)), accepted=[(2, 0, 2)], pages=pages)

        self.assertEqual(loaded, 0)
        self.assertNotIn(req.rid, self.linker.loads)
        self.assertEqual(self.full_side.available_size(), full_free)
        self.assertNotIn(req.rid, self.wrapper.private_load_indices)
        self.assertEqual(self._counters(), (1, 2, 0))


if __name__ == "__main__":
    unittest.main()
