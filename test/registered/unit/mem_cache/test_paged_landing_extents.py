"""Contiguous landings (SGLANG_LANDING_EXTENTS=1): a single-request allocation of
n >= 8 pages on the full-attention band is one ascending run of page ids.

A landing (a P load's ``take_units``, a D pre-allocation) takes the smallest
free extent of at least n pages, its bottom n pages, the lowest start on a tie;
without one, the largest extents in order of size, then by start, and it counts
a fallback. A CPU map of the free extents equals the merged free list
(``free_pages``) after every operation, so the choice needs no GPU-CPU sync.
Every rank runs the same operations, so every rank takes the same ids. Off,
the allocator hands out exactly what the parent did.
"""

import os
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.decode import alloc_for_decode_prealloc
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PAGE = 4
SWITCH = "SGLANG_LANDING_EXTENTS"


def _allocator(num_pages, *, on=True) -> PagedTokenToKVPoolAllocator:
    with patch.dict(os.environ, {SWITCH: "1" if on else "0"}):
        return PagedTokenToKVPoolAllocator(
            size=num_pages * PAGE,
            page_size=PAGE,
            dtype=torch.float16,
            device="cpu",
            kvcache=None,
            need_sort=True,
        )


def _tokens(pages) -> torch.Tensor:
    pages = torch.as_tensor(pages, dtype=torch.int64)
    return (pages[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)


def _pages(tokens: torch.Tensor) -> list:
    return (tokens[::PAGE] // PAGE).tolist()


def _runs(pages: list) -> int:
    return 1 + sum(b != a + 1 for a, b in zip(pages, pages[1:])) if pages else 0


def _free_only(allocator, free_extents):
    """Take every page, then free the given (start, length) extents: staged
    until the next allocation runs short and merges them."""
    allocator.alloc(allocator.num_pages * PAGE)
    for start, length in free_extents:
        allocator.free(_tokens(range(start, start + length)))


def _land(allocator, n) -> list:
    storage = StaticKVStorage(None, allocator)
    return _pages(storage.take_units("full", n * PAGE))


def _fragment(allocator):
    """Requests of 3, 1, 2, 1, 2, 1 and 14 pages on a 24-page band, then every
    other small one and the long one end: free 1-3, 5-6, 8-9, 11-24."""
    held = [allocator.alloc(n * PAGE) for n in (3, 1, 2, 1, 2, 1, 14)]
    for ids in held[0:6:2] + held[-1:]:
        allocator.free(ids)


class TestLandingExtents(CustomTestCase):
    def test_a_landing_of_n_pages_is_one_ascending_run_when_an_extent_fits(self):
        allocator = _allocator(24)
        _fragment(allocator)
        self.assertEqual(_land(allocator, 8), list(range(11, 19)))
        # The rest of the extent stays one extent, below T the lowest ids.
        self.assertEqual(_land(allocator, 2), [1, 2])

    def test_best_fit_takes_the_smallest_extent_and_the_lowest_start_on_a_tie(self):
        for extents, n, start in (
            ([(1, 10), (12, 8), (21, 9), (31, 8)], 8, 12),
            ([(1, 12), (14, 9), (24, 10)], 9, 14),
            ([(1, 9), (11, 9), (21, 20)], 9, 1),
            ([(1, 3), (5, 30)], 8, 5),
        ):
            with self.subTest(extents=extents, n=n):
                allocator = _allocator(48)
                _free_only(allocator, extents)
                self.assertEqual(_land(allocator, n), list(range(start, start + n)))

    def test_without_a_large_enough_extent_the_landing_takes_the_largest_extents_and_counts_a_fallback(
        self,
    ):
        allocator = _allocator(24)
        _free_only(allocator, [(1, 3), (5, 3), (9, 5), (15, 2)])
        pages = _land(allocator, 8)
        self.assertEqual(sorted(pages), [1, 2, 3, 9, 10, 11, 12, 13])
        self.assertEqual(_runs(pages), 2)
        stats = allocator.landing_stats
        self.assertEqual(stats["landing_fallbacks"], 1)
        self.assertEqual(stats["landing_fallback_runs"], 2)

    def test_the_extent_map_equals_the_device_free_list(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                self._random_operations(seed)

    def _random_operations(self, seed):
        rng = random.Random(seed)
        allocator = _allocator(64)
        self.assertTrue(
            hasattr(allocator, "landing_extents"), "the allocator keeps no extent map"
        )
        live, staged = [], set()

        def check(handed=()):
            free = allocator.free_pages.tolist()
            self.assertEqual(free, sorted(free))
            extents, page = [], None
            for p in free:
                if page is not None and p == page + 1:
                    extents[-1][1] += 1
                else:
                    extents.append([p, 1])
                page = p
            self.assertEqual([list(e) for e in allocator.landing_extents()], extents)
            if allocator.num_staged_pages:  # (no merge ran: the staged ids wait)
                self.assertFalse(staged & set(handed))
            else:
                staged.clear()

        for _ in range(200):
            op = rng.choice(
                ("alloc", "extend", "decode", "free", "group", "merge", "clear")
            )
            if op == "alloc":
                ids = allocator.alloc(rng.randint(1, 12) * PAGE)
                if ids is not None:
                    live.append(_pages(ids))
                    check(live[-1])
                    continue
            elif op == "extend":
                n = rng.randint(1, 3)
                lens = [rng.randint(1, 5) * PAGE for _ in range(n)]
                total = sum(lens)
                ids = allocator.alloc_extend(
                    torch.zeros(n, dtype=torch.int64),
                    torch.zeros(n, dtype=torch.int64),
                    torch.tensor(lens),
                    torch.tensor(lens),
                    torch.full((n,), -1, dtype=torch.int64),
                    total,
                )
                if ids is not None:
                    live.append(sorted(set(_pages(ids))))
                    check(live[-1])
                    continue
            elif op == "decode":
                n = rng.randint(1, 4)
                lens = torch.full((n,), PAGE + 1, dtype=torch.int64)
                ids = allocator.alloc_decode(
                    lens, lens, torch.full((n,), -1, dtype=torch.int64)
                )
                if ids is not None:
                    live.append(sorted(set((ids // PAGE).tolist())))
                    check(live[-1])
                    continue
            elif op in ("free", "group") and live:
                if op == "group":
                    allocator.free_group_begin()
                for _ in range(rng.randint(1, 3) if live else 0):
                    pages = live.pop(rng.randrange(len(live)))
                    allocator.free(_tokens(pages))
                    staged.update(pages)
                if op == "group":
                    allocator.free_group_end()
            elif op == "merge":
                allocator.merge_and_sort_free()
            elif op == "clear":
                allocator.clear()
                live.clear()
            check()

    def test_no_gpu_cpu_sync_on_the_landing_and_free_paths(self):
        allocator = _allocator(24)
        _fragment(allocator)
        allocator.merge_and_sort_free()

        def sync(*args, **kwargs):
            raise AssertionError("a GPU-CPU sync on the landing or free path")

        with (
            patch.object(torch.Tensor, "item", sync),
            patch.object(torch.Tensor, "cpu", sync),
            patch.object(torch.Tensor, "tolist", sync),
            patch.object(torch.cuda, "synchronize", sync),
        ):
            storage = StaticKVStorage(None, allocator)
            landed = storage.take_units("full", 8 * PAGE)
            allocator.free(landed)
            allocator.free_page_ids(torch.tensor([4, 7]))  # (live: 4 and 7 were held)
        self.assertEqual(_pages(landed), list(range(11, 19)))

    def test_switch_off_equals_the_parent_on_a_recorded_trace(self):
        allocator = _allocator(24, on=False)
        _fragment(allocator)
        trace = [_land(allocator, n) for n in (8, 2, 3)]
        allocator.merge_and_sort_free()
        trace.append(allocator.free_pages.tolist())
        # Recorded from the parent allocator (daba845f): the lowest free ids.
        self.assertEqual(
            trace,
            [
                [1, 2, 3, 5, 6, 8, 9, 11],
                [12, 13],
                [14, 15, 16],
                [17, 18, 19, 20, 21, 22, 23, 24],
            ],
        )

    def test_a_decode_preallocation_of_n_pages_is_one_run(self):
        allocator = _allocator(24)
        _free_only(allocator, [(3, 1), (6, 1), (9, 1), (12, 13)])
        prefix = _tokens([1, 2])  # the request's prefix, live
        req = SimpleNamespace(
            kv=SimpleNamespace(allocate_prealloc=lambda fill_len: None)
        )
        out = alloc_for_decode_prealloc(
            StaticKVStorage(None, allocator),
            allocator,
            req=req,
            fill_len=2 * PAGE + 10 * PAGE,
            delta_len=10 * PAGE,
            prefix_len=2 * PAGE,
            total_prefix_len=2 * PAGE,
            prefix_indices=prefix,
            uses_swa_tail=False,
            window_tails={},
        )
        self.assertEqual(_pages(out), list(range(12, 22)))

    def test_free_extents_stay_within_live_plus_held_plus_one(self):
        """E <= L + H + 1: whole-unit frees of landings that are runs leave at
        most one free extent per live or held unit, plus the top."""
        for seed in range(10):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                allocator = _allocator(256)
                live = []
                for _ in range(300):
                    if live and (
                        rng.random() < 0.45 or allocator.available_size() < 40 * PAGE
                    ):
                        allocator.free(_tokens(live.pop(rng.randrange(len(live)))))
                    else:
                        pages = _land(allocator, rng.randint(8, 32))
                        self.assertEqual(_runs(pages), 1)
                        live.append(pages)
                    allocator.merge_and_sort_free()
                    extents = _runs(allocator.free_pages.tolist())
                    self.assertLessEqual(extents, len(live) + 1)


if __name__ == "__main__":
    unittest.main()
