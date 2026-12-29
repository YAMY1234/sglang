"""Adopt local FULL pages and let the ordinary linker load any window."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.unified_cache.components import (
    ComponentType,
    LinkerTransferPhase,
)
from sglang.srt.utils import get_device_module

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

LOCAL_HANDOVER_CAPABILITY = "unified_cache_linker.local_handover.paged_full.v1"


def local_handover_refusal(
    allocator, page_size: int, component_types, load_mode: str, tp_world_size: int
) -> Optional[str]:
    hybrid = type(allocator) is SWATokenToKVPoolAllocator
    expected = [ComponentType.FULL]
    if hybrid:
        expected.append(ComponentType.SWA)
        allocator = allocator.full_attn_allocator
    if list(component_types) != expected:
        return "expected FULL and its allocator's window"
    if type(allocator) is not PagedTokenToKVPoolAllocator:
        return f"allocator {type(allocator).__name__} is not PagedTokenToKVPoolAllocator"
    if allocator.storage is not None or allocator.hands_out_virtual_ids:
        return "allocator ids are not physical pages"
    if allocator.page_size != page_size:
        return f"allocator page {allocator.page_size} != cache page {page_size}"
    if load_mode != "layer_wise":
        return f"load mode {load_mode}"
    if tp_world_size != 1:
        return f"TP world of {tp_world_size} ranks"
    return None


class LocalHandover:
    capability = LOCAL_HANDOVER_CAPABILITY

    def __init__(self, wrapper: UnifiedCacheLinkerWrapper, claimer):
        cache = wrapper.cache
        allocator = cache.token_to_kv_pool_allocator
        refusal = local_handover_refusal(
            allocator,
            cache.page_size,
            [component.component_type for component in wrapper._components],
            wrapper.load_mode,
            cache.tp_world_size,
        )
        if refusal is not None:
            raise ValueError(f"External linker local tier handover refused: {refusal}")
        # The claimer's own method: a load without accepted rows pays one call.
        self.claim_local = claimer.claim_local
        self._full = wrapper._components[0]
        if type(allocator) is SWATokenToKVPoolAllocator:
            allocator = allocator.full_attn_allocator
        self._allocator = allocator
        self._page_size = cache.page_size
        self._device = allocator.device
        self._offsets = torch.arange(
            self._page_size, dtype=torch.int64, device=self._device
        )
        # Pinned ring for the page-id uploads; a region is rewritten only after
        # the latest upload from it completed (else that one upload pins its own).
        self._ring = None
        if torch.device(self._device).type == "cuda":
            self._ring = torch.empty(
                (2 * allocator.num_pages + 8,), dtype=torch.int64, pin_memory=True
            )
            self._ring_np = self._ring.numpy()
            self._ring_off = 0
            self._ring_ready = get_device_module().Event()
        self.stats = dict.fromkeys(
            (
                "handover_loads",
                "handover_ns",
                "handover_alloc_failed",
                "handover_released_pages",
                "handover_slow_uploads",
            ),
            0,
        )

    def full_transfer(
        self, receipt, tail_hashes: list[str], first: int
    ) -> Optional[PoolTransfer]:
        # Until FULL owns the combined transfer, we must free both allocations.
        t0 = time.perf_counter_ns()
        ids = fresh = None
        try:
            ids = self._upload(receipt.pages)
            adopted = torch.add(
                self._offsets, ids[:, None], alpha=self._page_size
            ).reshape(-1)
            # (adopted?, pages) runs in logical order; keys of the rows FULL takes.
            runs, keys, pos = [], [], 0
            for start, _, count in receipt.accepted:
                lo = start - first
                if lo > pos:
                    runs.append((False, lo - pos))
                    keys.extend(tail_hashes[pos:lo])
                runs.append((True, count))
                pos = lo + count
            if pos < len(tail_hashes):
                runs.append((False, len(tail_hashes) - pos))
                keys.extend(tail_hashes[pos:])
            if not keys:
                indices = adopted
            else:
                fresh = self._full.build_external_linker_transfer(
                    LinkerTransferPhase.LOAD, None, keys
                )
                indices = (
                    None if fresh is None else self._interleave(runs, adopted, fresh)
                )
        except BaseException:
            self._release(receipt.pages, ids, fresh)
            raise
        if indices is None:
            self._release(receipt.pages, ids, None)
            self.stats["handover_alloc_failed"] += 1
            return None
        self.stats["handover_loads"] += 1
        self.stats["handover_ns"] += time.perf_counter_ns() - t0
        return PoolTransfer(
            name=PoolName.KV, device_indices=indices, keys=list(tail_hashes)
        )

    def _interleave(self, runs, adopted: torch.Tensor, fresh: PoolTransfer):
        page = self._page_size
        parts, a, f = [], 0, 0
        for is_adopted, count in runs:
            if is_adopted:
                parts.append(adopted[a * page : (a + count) * page])
                a += count
            else:
                parts.append(fresh.device_indices[f * page : (f + count) * page])
                f += count
        return torch.cat(parts)

    def _upload(self, pages) -> torch.Tensor:
        if self._ring is None:
            return torch.from_numpy(np.array(pages, dtype=np.int64))
        n, off = len(pages), self._ring_off
        if off + n > len(self._ring_np):
            if n > len(self._ring_np) or not self._ring_ready.query():
                self.stats["handover_slow_uploads"] += 1
                host = torch.from_numpy(np.array(pages, dtype=np.int64)).pin_memory()
                return host.to(self._device, non_blocking=True)
            off = 0
        self._ring_np[off : off + n] = pages
        ids = self._ring[off : off + n].to(self._device, non_blocking=True)
        self._ring_ready.record()
        self._ring_off = off + n
        return ids

    def _release(self, pages, ids, fresh: Optional[PoolTransfer]) -> None:
        """Free what the transaction holds when no FULL transfer will carry it:
        the handed-over pages by id (no dedup), FULL's own pages as its ABORT."""
        if ids is None:  # the upload itself failed: a blocking copy, on this path only
            ids = torch.as_tensor(np.array(pages, dtype=np.int64), device=self._device)
        self._allocator.free_page_ids(ids)
        self.stats["handover_released_pages"] += len(ids)
        if fresh is not None:
            storage, sub_pool = self._full.storage_and_sub_pool()
            storage.release_taken(sub_pool, fresh.device_indices)
