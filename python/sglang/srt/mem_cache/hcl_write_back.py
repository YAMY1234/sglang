"""Write-back ahead of the prefill (SGLANG_HCL_WRITE_BACK_AHEAD, default off).

Stock, under the write-back policy with device-ordered acks (write_back_order.py): a prefill batch
that needs device rows evicts during its own admission. Each victim's copy (the C4 encoder on every
SM) waits for the in-flight decode round, and the schedule, forward and load streams wait for the
copy, so the encode runs between the last decode round and the prefill forward, and the load-back of
the batch's host hits starts after it.

Here the decode passes just before a prefill evict ahead of it, up to a free target, through the same
eviction walk (same victims, same order). Their copies run under the decode rounds with a small encoder
CTA quota. The device rows they release are handed to the allocator only once the copy has landed
(a host poll of its finish event, never a wait), so no stream waits on these copies except the load
stream: a load-back may read a victim's new host copy. An allocation that needs rows still held takes
the landed ones first and the rest behind the stock ordering (``write_back_order.order_after``), as do
idle and reset, so no path is ordered more weakly than stock.

Single-rank caches only: the landing poll is rank-local, and TP ranks must free rows in step.

Knobs: SGLANG_HCL_FREE_TARGET_TOKENS (free + held device tokens to have at the prefill),
SGLANG_HCL_PACE_TOKENS (most tokens one decode pass evicts), SGLANG_HCL_LEAD_PASSES (evict only in
the last N decode passes before a prefill; 0 = every decode pass), SGLANG_HCL_ENC_CTAS (encoder CTA
quota of these copies).
"""

from __future__ import annotations

import collections
import logging
import os
from typing import TYPE_CHECKING, Any, Callable, Deque, List, Optional

from sglang.srt.mem_cache import hicache_compress as _hc
from sglang.srt.mem_cache import write_back_order as _write_back_order
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeComponentDeviceSlot,
    FreeDeviceKV,
    FreeDeviceKVFullOnly,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

if TYPE_CHECKING:
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


ENABLED = os.environ.get("SGLANG_HCL_WRITE_BACK_AHEAD", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
FREE_TARGET_TOKENS = _env_int("SGLANG_HCL_FREE_TARGET_TOKENS", 196608)
PACE_TOKENS = _env_int("SGLANG_HCL_PACE_TOKENS", 65536)
LEAD_PASSES = _env_int("SGLANG_HCL_LEAD_PASSES", 4)
ENC_CTAS = _env_int("SGLANG_HCL_ENC_CTAS", 48)
REPORT_EVERY = _env_int("SGLANG_HCL_REPORT_EVERY", 4096)

_DEVICE_FREES = (FreeComponentDeviceSlot, FreeDeviceKV, FreeDeviceKVFullOnly)


class _Pending:
    __slots__ = ("events", "actions", "tokens")

    def __init__(self, events: list, actions: list, tokens: int) -> None:
        self.events = events
        self.actions = actions
        self.tokens = tokens

    def landed(self) -> bool:
        return all(event.query() for event in self.events)


class WriteBackAhead:
    """Per-cache state. ``defer`` is a list while an ahead walk runs: device frees go there and the
    walk's copy acks go to ``events``; ``pending`` holds the walks whose rows are still held."""

    def __init__(self, cache: "UnifiedRadixCache") -> None:
        self.cache = cache
        self.defer: Optional[List[Any]] = None
        self.events: List[Any] = []
        self.pending: Deque[_Pending] = collections.deque()
        self.pending_tokens = 0
        self.stats = collections.Counter()

    # ------------------------------------------------------------ hooks in the cache
    def intercept(self, action) -> bool:
        """True when ``action`` is a device free of an ahead walk; it is held until the copy lands."""
        if self.defer is None or not isinstance(action, _DEVICE_FREES):
            return False
        self.defer.append(action)
        return True

    def order_ack(self, cc, finish_event) -> None:
        """The ahead walk's replacement for ``order_after``: the rows stay out of the allocator until
        the copy lands, so only a reader of the new host copy (the load stream) is ordered after it."""
        cc.l2_transfer_engine.host_to_device_stream.wait_event(finish_event)
        _write_back_order.note_pending(cc, finish_event)
        self.events.append(finish_event)

    # ------------------------------------------------------------ ahead eviction
    def step(self, passes_before_prefill: int) -> int:
        """Called after a decode batch is launched; ``passes_before_prefill`` decode passes remain
        before the next prefill. Evicts toward the free target; returns the tokens evicted."""
        self.stats["calls"] += 1
        if self.stats["calls"] % REPORT_EVERY == 0:
            self._log()
        if LEAD_PASSES and not 1 <= passes_before_prefill <= LEAD_PASSES:
            return 0
        cache = self.cache
        cc = cache.cache_controller
        if cc.write_queue or cc.ack_write_queue:
            # Copies of another path are queued: they keep the stock ordering.
            self.stats["busy"] += 1
            return 0
        self.drain(urgent=False)
        free = cache._component_available_size(cache.slot_id(TREE_TOKEN))
        need = FREE_TARGET_TOKENS - free - self.pending_tokens
        if need <= 0:
            return 0
        need = min(need, PACE_TOKENS, cache.full_evictable_size())
        if need <= 0:
            self.stats["no_evictable"] += 1
            return 0
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        self.defer, self.events = [], []
        previous = _hc.set_quota_override(ENC_CTAS)
        try:
            result = cache.evict(EvictParams(num_tokens=need))
        finally:
            _hc.set_quota_override(previous)
            actions, events = self.defer, self.events
            self.defer, self.events = None, []
        tokens = result.num_tokens_evicted
        if actions:
            if events:
                self.pending.append(_Pending(events, actions, tokens))
                self.pending_tokens += tokens
            else:
                # Nothing was copied (victims already backed up on the host): free at once.
                self._release(actions, events, urgent=False)
        if not self.stats["walks"]:
            logger.info(
                "SGLANG_HCL_WRITE_BACK_AHEAD: on (free target %d tokens, pace %d, lead passes %d, "
                "encoder %d CTAs); first walk evicted %d tokens, %d copies",
                FREE_TARGET_TOKENS, PACE_TOKENS, LEAD_PASSES, ENC_CTAS, tokens, len(events),
            )
        self.stats["walks"] += 1
        self.stats["evicted_tokens"] += tokens
        self.stats["copies"] += len(events)
        return tokens

    # ------------------------------------------------------------ release
    def drain(self, urgent: bool) -> int:
        """Release landed walks (host poll, oldest first); with ``urgent`` also the rest, each behind
        the stock stream ordering. Returns the full tokens released."""
        released = 0
        while self.pending and self.defer is None:
            entry = self.pending[0]
            landed = entry.landed()
            if not landed and not urgent:
                break
            self.pending.popleft()
            self.pending_tokens -= entry.tokens
            released += entry.tokens
            self._release(entry.actions, entry.events, urgent=not landed)
        return released

    def feed_alloc(
        self,
        params: "EvictParams",
        reclaim_satisfied: Optional[Callable[[], bool]] = None,
    ) -> Optional["EvictParams"]:
        """An allocation that would evict takes the held rows first: landed walks, then (if still
        short) the rest behind the stock ordering. Returns what is left to evict (the request less
        what the release made available, so availability targets are those of stock), or None."""
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        cache = self.cache
        requests = {
            ct: n for ct, n in cache._evict_request_by_type(params).items() if n > 0
        }
        before = {ct: cache._component_available_size(ct) for ct in requests}

        def rest() -> dict:
            return {
                ct: n - (cache._component_available_size(ct) - before[ct])
                for ct, n in requests.items()
            }

        def covered(left: dict) -> bool:
            if reclaim_satisfied is not None:
                return reclaim_satisfied()
            return all(n <= 0 for n in left.values())

        released = self.drain(urgent=False)
        left = rest()
        if not covered(left) and self.pending:
            released += self.drain(urgent=True)
            left = rest()
        self.stats["alloc_drains"] += 1
        self.stats["alloc_drain_tokens"] += released
        if covered(left):
            return None
        if reclaim_satisfied is not None:
            return params
        return EvictParams(
            num_tokens=max(0, left.get(ComponentType.FULL, 0)),
            swa_num_tokens=max(0, left.get(ComponentType.SWA, 0)),
            mamba_num=max(0, left.get(ComponentType.MAMBA, 0)),
        )

    def _release(self, actions, events, urgent: bool) -> None:
        cache = self.cache
        if urgent:
            cc = cache.cache_controller
            for event in events:
                _write_back_order.order_after(cc, event)
            self.stats["urgent_releases"] += 1
        else:
            self.stats["landed_releases"] += 1
        for action in actions:
            cache._apply_cache_action(action)

    def reset(self) -> None:
        """A reset clears the allocator after the tree: drop the held frees once their copies end."""
        for entry in self.pending:
            for event in entry.events:
                event.synchronize()
        self.pending.clear()
        self.pending_tokens = 0

    def _log(self) -> None:
        s = self.stats
        logger.info(
            "SGLANG_HCL_WRITE_BACK_AHEAD: %d decode passes, %d walks (%d busy, %d no evictable), "
            "%d tokens evicted ahead, %d copies; releases %d landed, %d urgent; alloc-time drains %d "
            "(%d tokens); held now %d tokens",
            s["calls"], s["walks"], s["busy"], s["no_evictable"], s["evicted_tokens"], s["copies"],
            s["landed_releases"], s["urgent_releases"], s["alloc_drains"], s["alloc_drain_tokens"],
            self.pending_tokens,
        )


def device_supported(cache: "UnifiedRadixCache") -> bool:
    cc = cache.cache_controller
    return bool(
        cc is not None
        and cache.tp_world_size == 1
        and cache.pp_size == 1
        and cache._write_back_device_ordered(cc)
    )
