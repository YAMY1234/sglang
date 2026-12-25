"""Page frees and tree unlocks that take effect a fixed number of launched
batches later.

Under PP loop prefix reads (``distributed/pp_stage_reads.py``) a stage gathers
every page a batch holds, for a later stage, on a stream of its own that follows
that later stage and is not ordered before this stage's next forwards. A page
freed, or unlocked and then evicted, and handed to a later batch could be
overwritten before the gather reads it. Held for as many batches as a stage may
launch past the last result it waited for, a page comes back only after every
stage finished the batches that read it. Every stage launches the same batches
and makes the same frees and unlocks in the same order, so their allocators and
trees stay alike; nothing waits on the device.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Deque, Optional, Tuple

if TYPE_CHECKING:
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class PageLease:
    """``hold`` an action made after ``launched`` batches; it runs once
    ``launched + batches`` batches are launched (`on_launch`)."""

    def __init__(self, batches: int):
        self.batches = batches
        self.launched = 0
        # The full-attention allocator whose page releases it holds.
        self.allocator: Optional[PagedTokenToKVPoolAllocator] = None
        # (due launch count, held tokens, action), in hold order.
        self._held: Deque[Tuple[int, int, Callable[[], None]]] = deque()
        self.held_tokens = 0
        self._bypass = 0

    @property
    def bypassed(self) -> bool:
        return self._bypass > 0

    @contextmanager
    def bypass(self):
        """Frees made inside take effect at once: an eviction's victims were
        unlocked a lease ago or more, and a due action is past its lease."""
        self._bypass += 1
        try:
            yield
        finally:
            self._bypass -= 1

    def hold(self, action: Callable[[], None], *, tokens: int = 0) -> None:
        self._held.append((self.launched + self.batches, tokens, action))
        self.held_tokens += tokens

    def on_launch(self) -> None:
        """A batch was launched: run the actions now due."""
        self.launched += 1
        self._run(lambda due: due <= self.launched)

    def release_all(self) -> None:
        """Run every held action: every launched batch has finished on every
        stage (an idle server whose results all came over the output ring)."""
        self._run(lambda due: True)

    def discard(self) -> None:
        """Drop what is held: the pool and the tree were reset."""
        self._held.clear()
        self.held_tokens = 0

    def _run(self, is_due: Callable[[int], bool]) -> None:
        with self.bypass():
            while self._held and is_due(self._held[0][0]):
                _, tokens, action = self._held.popleft()
                self.held_tokens -= tokens
                action()


def install_page_lease(
    lease: PageLease,
    *,
    allocator: BaseTokenToKVPoolAllocator,
    tree_cache: BasePrefixCache,
) -> None:
    """Hold the full-attention pages ``allocator`` frees and the request
    unlocks of ``tree_cache``; the tree's evictions bypass the lease."""
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    full = (
        allocator.full_attn_allocator
        if isinstance(allocator, SWATokenToKVPoolAllocator)
        else allocator
    )
    # A pool that releases its pages its own way (KV sharding) would skip the lease.
    releases_through_lease = (
        isinstance(full, PagedTokenToKVPoolAllocator)
        and type(full)._release_page_ids
        is PagedTokenToKVPoolAllocator._release_page_ids
    )
    if not releases_through_lease or not isinstance(tree_cache, UnifiedRadixCache):
        raise ValueError(
            "PP loop prefix reads hold freed pages in a paged full-attention "
            f"allocator under the unified radix cache; got {type(full).__name__} "
            f"and {type(tree_cache).__name__}"
        )
    full.page_lease = lease
    tree_cache.page_lease = lease
    lease.allocator = full
