"""
Copyright 2026 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Slot allocator for the Mamba state pool.

Mamba caches one whole state tensor per request, so the allocator hands out
fixed-size slots (1 per request) rather than paged token KV indices.  The
underlying tensor storage lives in ``MambaPool``; this class owns only the
free-slot bookkeeping.
"""

from __future__ import annotations

from typing import Iterator, Optional

import torch


class MambaSlotAllocator:
    """Free-list of Mamba pool slot indices. Deliberately not a subclass of
    ``BaseTokenToKVPoolAllocator``: slots are per request, not per token."""

    def __init__(self, size: int, device: str):
        self.size = size
        self.device = device
        # Set by alloc_group_begin(); alloc(1) drains it until alloc_group_end().
        self._alloc_iter: Optional[Iterator] = None
        self.clear()

    def available_size(self) -> int:
        return len(self.free_slots)

    def schedulable_available_size(self) -> int:
        """Planner-facing free count. Same as ``available_size`` for a static pool;
        byte-coordinated allocators return their byte-limited view instead."""
        return self.available_size()

    def alloc_group_begin(self, num_reqs: int):
        """Pre-allocate a batch of slots for match_prefix to amortize overhead."""
        self._alloc_iter = None
        if num_reqs > 0:
            result = self._do_alloc(num_reqs)
            if result is not None:
                self._alloc_iter = iter(result.split(1))

    def alloc_group_end(self):
        """Return any unused pre-allocated slots from the current group."""
        if self._alloc_iter is not None:
            remaining = list(self._alloc_iter)
            if remaining:
                self.free(torch.cat(remaining))
        self._alloc_iter = None

    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        if self._alloc_iter is not None and need_size == 1:
            slot = next(self._alloc_iter, None)
            if slot is not None:
                return slot
        return self._do_alloc(need_size)

    def _do_alloc(self, need_size: int) -> Optional[torch.Tensor]:
        if need_size > len(self.free_slots):
            return None
        select_index = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]
        return select_index

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return
        self.free_slots = torch.cat((self.free_slots, free_index))

    def clear(self):
        # Slot 0 is reserved as a dummy write target for padded tokens.
        self.free_slots = torch.arange(
            1, self.size + 1, dtype=torch.int64, device=self.device
        )


class DieBalancedMambaSlotAllocator(MambaSlotAllocator):
    """wkda DLP v0.1 P2 (SGLANG_K31_KDA_DIE_POOL, default off): the KDA temporal pool homes slots
    [1, half) on die 0 and [half, size] on die 1 (slot 0 stays the reserved dummy). A batch of new
    slots keeps the two dies' live counts as equal as the free lists allow (ties: die 0) and
    alternates dies within the batch (die 0 first), so consecutive requests of a batch sit on
    alternate dies, as in the rig form timed as H0 (U-KLD4 / U-KLD5). FIFO within a die."""

    def __init__(self, size: int, device: str, half: int):
        if not 1 < half <= size:
            raise ValueError(f"DieBalancedMambaSlotAllocator: half {half} outside (1, {size}]")
        self.half = half
        self._cap = (half - 1, size + 1 - half)
        super().__init__(size, device)  # calls clear()
        import logging

        logging.getLogger(__name__).info(
            f"K31_KDA_DIE_ALLOC v0.1 size={size} half={half} cap0={self._cap[0]} cap1={self._cap[1]}"
        )

    def clear(self):
        self._free = [
            torch.arange(1, self.half, dtype=torch.int64, device=self.device),
            torch.arange(self.half, self.size + 1, dtype=torch.int64, device=self.device),
        ]

    @property
    def free_slots(self):
        return torch.cat(self._free)

    @free_slots.setter
    def free_slots(self, value):
        self._free = [value[value < self.half], value[value >= self.half]]

    def available_size(self) -> int:
        return len(self._free[0]) + len(self._free[1])

    def live_per_die(self):
        return self._cap[0] - len(self._free[0]), self._cap[1] - len(self._free[1])

    def _do_alloc(self, need_size: int) -> Optional[torch.Tensor]:
        f0, f1 = len(self._free[0]), len(self._free[1])
        if need_size > f0 + f1:
            return None
        live0, live1 = self._cap[0] - f0, self._cap[1] - f1
        k0 = (live1 - live0 + need_size + 1) // 2  # equal live counts after the batch; ties to die 0
        k0 = min(max(k0, 0), f0, need_size)
        k1 = need_size - k0
        if k1 > f1:
            k1 = f1
            k0 = need_size - k1
        a, b = self._free[0][:k0], self._free[1][:k1]
        self._free = [self._free[0][k0:], self._free[1][k1:]]
        m = min(k0, k1)
        both = torch.stack((a[:m], b[:m]), dim=1).reshape(-1)
        select_index = torch.cat((both, a[m:], b[m:]))
        for hook in getattr(self, "alloc_hooks", ()):
            hook(select_index)
        return select_index

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return
        d1 = free_index >= self.half
        self._free = [
            torch.cat((self._free[0], free_index[~d1])),
            torch.cat((self._free[1], free_index[d1])),
        ]
