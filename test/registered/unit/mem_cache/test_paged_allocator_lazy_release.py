"""need_sort allocators stage released pages and merge only under allocation pressure."""

import unittest
from collections import deque
from unittest.mock import Mock, patch

import torch

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.page_lease import PageLease
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PAGE_SIZE = 2
NUM_PAGES = 16


def _make_allocator(*, need_sort: bool) -> PagedTokenToKVPoolAllocator:
    return PagedTokenToKVPoolAllocator(
        size=NUM_PAGES * PAGE_SIZE,
        page_size=PAGE_SIZE,
        dtype=torch.float16,
        device="cpu",
        kvcache=None,
        need_sort=need_sort,
    )


def _page_ids(indices: torch.Tensor) -> torch.Tensor:
    return indices[::PAGE_SIZE] // PAGE_SIZE


class TestPagedAllocatorLazyRelease(CustomTestCase):
    def test_release_stages_until_free_pages_run_dry(self):
        allocator = _make_allocator(need_sort=True)
        allocated = allocator.alloc(24)
        free_pages_before = allocator.free_pages

        with patch.object(torch, "cat", wraps=torch.cat) as cat_mock:
            allocator.free(allocated[:2])
            allocator.free(allocated[4:6])
            self.assertIs(allocator.free_pages, free_pages_before)
            self.assertEqual(allocator.num_staged_pages, 2)
            self.assertEqual(allocator.available_size(), 12)
            cat_mock.assert_not_called()

            # free_pages still covers this: no merge.
            primary = allocator.alloc(8)
            self.assertTrue(torch.equal(_page_ids(primary), torch.arange(13, 17)))
            cat_mock.assert_not_called()

            # Pressure: one merge, staged pages come back sorted.
            reused = allocator.alloc(4)
            self.assertTrue(torch.equal(_page_ids(reused), torch.tensor([1, 3])))
            self.assertEqual(cat_mock.call_count, 1)

        self.assertEqual(allocator.num_staged_pages, 0)
        self.assertEqual(allocator.staged_pages, [])

    def test_clear_drops_staged_pages(self):
        allocator = _make_allocator(need_sort=True)
        allocator.free(allocator.alloc(4))

        allocator.clear()
        self.assertEqual(allocator.available_size(), allocator.size)
        self.assertEqual(allocator.staged_pages, [])

    def test_reuse_guard_waits_only_when_staged_pages_are_needed(self):
        allocator = _make_allocator(need_sort=True)
        allocated = allocator.alloc(24)
        event = Mock()
        allocator.set_reuse_guard_event(event)
        allocator.free(allocated[:2])
        # Fresh pages are safe to hand to an asynchronous PD transfer.
        allocator.alloc(8)
        event.synchronize.assert_not_called()

        reused = allocator.alloc(2)
        self.assertTrue(torch.equal(_page_ids(reused), torch.tensor([1])))
        event.synchronize.assert_called_once_with()
        allocator.merge_and_sort_free()
        event.synchronize.assert_called_once_with()


def _leased_allocator(batches: int):
    allocator = _make_allocator(need_sort=False)
    lease = PageLease(batches=batches)
    allocator.page_lease, lease.allocator = lease, allocator
    return allocator, lease


class TestPageLease(CustomTestCase):
    LEASE = 3

    def _run(self, *, gather_lag: int):
        """One stage: each batch takes two pages, and its request ends at once,
        freeing them after the launch. The stage gathers a batch's pages for a
        later stage ``gather_lag`` launches after launching it. Returns the
        pages each batch took, the first batch each freed page went to after
        its free, and whether a gather found a page of another batch."""
        allocator, lease = _leased_allocator(self.LEASE)
        owner, freed_after, reused_by = {}, {}, {}
        taken, gathers, overwritten = [], deque(), False
        for batch in range(16):
            indices = allocator.alloc(2 * PAGE_SIZE)
            pages = _page_ids(indices).tolist()
            for page in pages:
                if page in freed_after:
                    reused_by.setdefault(freed_after.pop(page), []).append(batch)
                owner[page] = batch
            taken.append(pages)
            gathers.append((batch, pages))
            lease.on_launch()
            while gathers and gathers[0][0] <= batch - gather_lag:
                read, read_pages = gathers.popleft()
                overwritten |= any(owner[page] != read for page in read_pages)
            allocator.free(indices)
            for page in pages:
                freed_after[page] = batch
        return taken, reused_by, overwritten

    def test_a_freed_page_comes_back_a_lease_later_alike_on_every_stage(self):
        """Under PP loop prefix reads a stage gathers a batch's pages for a later
        stage up to a lease of launches after the batch. A page freed after batch
        n launched goes to no batch before n + lease + 1, or its next owner's KV
        overwrites it before the gather; and every stage hands out the same pages
        in the same order, whenever its gathers run, or their pools part."""
        stages = [self._run(gather_lag=lag) for lag in (0, self.LEASE)]
        self.assertEqual(stages[0][0], stages[1][0])
        for taken, reused_by, overwritten in stages:
            self.assertFalse(overwritten)
            self.assertTrue(reused_by, "no page came back within the run")
            for freed, batches in reused_by.items():
                self.assertGreaterEqual(min(batches), freed + self.LEASE + 1)
        # A gather one launch later than the lease reads the next owner's page.
        self.assertTrue(self._run(gather_lag=self.LEASE + 1)[2])

    def test_eviction_frees_now_and_held_actions_run_in_order(self):
        """An eviction's victims were unlocked a lease ago: they serve the
        allocation that evicted them. A held unlock runs with the frees held
        alongside it, in order, and an idle server releases everything."""
        allocator, lease = _leased_allocator(self.LEASE)
        indices = allocator.alloc(allocator.available_size())
        with lease.bypass():
            allocator.free(indices[:PAGE_SIZE])
        self.assertEqual(allocator.available_size(), PAGE_SIZE)
        ran = []
        allocator.free(indices[PAGE_SIZE : 2 * PAGE_SIZE])
        lease.hold(lambda: ran.append(allocator.available_size()))
        allocator.free(indices[2 * PAGE_SIZE : 3 * PAGE_SIZE])
        self.assertEqual(lease.held_tokens, 2 * PAGE_SIZE)
        for _ in range(self.LEASE - 1):
            lease.on_launch()
        self.assertEqual((ran, allocator.available_size()), ([], PAGE_SIZE))
        lease.on_launch()
        self.assertEqual(ran, [2 * PAGE_SIZE])
        self.assertEqual(allocator.available_size(), 3 * PAGE_SIZE)
        allocator.free(indices[3 * PAGE_SIZE :])
        lease.release_all()
        self.assertEqual(allocator.available_size(), allocator.size)
        self.assertEqual(lease.held_tokens, 0)


if __name__ == "__main__":
    unittest.main()
