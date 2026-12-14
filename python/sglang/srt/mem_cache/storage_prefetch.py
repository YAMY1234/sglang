from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import msgspec

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.radix_cache import RadixKey


@dataclass
class _StoragePrefetchRetry:
    immediate: bool
    storage_hit_end: Optional[int] = None
    due_step: Optional[int] = None
    # The previous pass never reached L3 (host-side prefetch limiter declined
    # it); see StoragePrefetchRetries.rate_limited_free.
    rate_limited: bool = False


def _env_flag(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in ("1", "true", "yes")


class StoragePrefetchRetries:
    """New L3 attempts only (parked IO and retained staging retry at their owner);
    step deadlines keep TP ranks in lockstep, retries follow queue order, and a
    request past its re-issue budget is admitted with what the device holds."""

    def __init__(self, rate_limited_free: Optional[bool] = None):
        self._pending: dict[str, _StoragePrefetchRetry] = {}
        self._step = 0
        # SGLANG_HICACHE_PREFETCH_RL_FREE_REISSUE=1: a re-issue whose previous
        # pass was declined by the host prefetch limiter (no L3 lookup ran) does
        # not spend the re-issue budget. Without it, a burst of revisits that
        # saturates the limiter exhausts the budget in max_attempts * interval
        # passes and the request is later admitted device-only (root-in) though
        # L3 still holds its prefix. Length-blind: depends only on limiter state.
        self.rate_limited_free = (
            _env_flag("SGLANG_HICACHE_PREFETCH_RL_FREE_REISSUE")
            if rate_limited_free is None
            else rate_limited_free
        )
        self._free_reissues: set[str] = set()

    def poll_miss(
        self,
        req_id: str,
        storage_hit_end: Optional[int] = None,
        *,
        rate_limited: bool = False,
    ) -> None:
        self._pending[req_id] = _StoragePrefetchRetry(
            False, storage_hit_end, rate_limited=rate_limited
        )

    def take_free_reissue(self, req_id: str) -> bool:
        """True when the re-issue just popped for ``req_id`` must not count
        against the budget (its previous pass was limiter-declined)."""
        if req_id in self._free_reissues:
            self._free_reissues.discard(req_id)
            return True
        return False

    def refetch(self, req_id: str, storage_hit_end: Optional[int] = None) -> None:
        self._pending[req_id] = _StoragePrefetchRetry(True, storage_hit_end)

    def cancel(self, req_id: str) -> None:
        self._pending.pop(req_id, None)

    def clear(self) -> None:
        self._pending.clear()
        self._free_reissues.clear()

    def pop_ready(
        self, waiting_queue: list[Req], interval: int, max_attempts: int
    ) -> list[tuple[Req, Optional[int]]]:
        self._step += 1
        if not waiting_queue or not self._pending:
            return []
        # A speculative miss must never delay the queue head.
        head_id = waiting_queue[0].rid
        head_retry = self._pending.get(head_id)
        if head_retry is not None and not head_retry.immediate:
            self.cancel(head_id)
        if not any(
            retry.due_step is None or retry.due_step <= self._step
            for retry in self._pending.values()
        ):
            return []

        ready = []
        for req in waiting_queue:
            retry = self._pending.get(req.rid)
            if retry is None:
                continue
            free = self.rate_limited_free and retry.rate_limited
            if req.storage_prefetch_retry_attempts >= max_attempts and not free:
                self.cancel(req.rid)
                continue
            if not retry.immediate:
                if interval <= 0:
                    self.cancel(req.rid)
                    continue
                if retry.due_step is None:
                    retry.due_step = self._step + interval
                if retry.due_step > self._step:
                    continue
            self.cancel(req.rid)
            if free:
                self._free_reissues.add(req.rid)
            ready.append((req, retry.storage_hit_end))
        return ready


class WindowLoadBackPlan(msgspec.Struct, frozen=True):
    """Logical coverage and the missing subranges that need new device rows."""

    start: int
    end: int
    missing_ranges: tuple[tuple[int, int], ...]

    @property
    def num_tokens(self) -> int:
        return sum(end - start for start, end in self.missing_ranges)


@dataclass(frozen=True)
class StagedPrefetchPlan:
    """One admission pass, computed before promoting the joint component match."""

    operation_id: int
    key: RadixKey
    device_prefix_len: int
    full_tokens: int
    windows: dict[ComponentType, WindowLoadBackPlan]
    mamba_slots: int = 0
    # Each window slot's sub-pool, the name its host hit goes by outside the tree.
    window_sub_pools: dict[ComponentType, str] = field(default_factory=dict)

    def window_tokens(self, component_type: ComponentType) -> int:
        window = self.windows.get(component_type)
        return window.num_tokens if window is not None else 0

    def window_host_hit_lengths(self) -> dict[str, int]:
        """Host hit tokens per window sub-pool."""
        return {
            self.window_sub_pools[ct]: window.num_tokens
            for ct, window in self.windows.items()
        }
