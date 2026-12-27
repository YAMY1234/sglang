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

from typing import Optional

import torch

from sglang.srt.mem_cache.allocator.forward_safe_free import held_in_build


class MambaSlotAllocator:
    """Free-list of Mamba pool slot indices. Deliberately not a subclass of
    ``BaseTokenToKVPoolAllocator``: slots are per request, not per token."""

    def __init__(self, size: int, device: str):
        self.size = size
        self.device = device
        # Set by alloc_group_begin(); alloc() drains it until alloc_group_end().
        self._group: Optional[torch.Tensor] = None
        self._group_at = 0
        # forward_safe_free.FreeHold, armed by an external linker that writes allocated slots off-stream
        self.hold = None
        self.clear()

    def available_size(self) -> int:
        if self.hold is not None:
            return len(self.free_slots) + self.hold.n
        return len(self.free_slots)

    def takeable_size(self) -> int:
        """Slots an alloc now can get: the free ones, the open group's unused ones and
        the held frees a launched forward covers (a free made while the launch is built
        waits for it)."""
        n = len(self.free_slots) + self._group_left()
        if self.hold is None:
            return n
        building = sum(g[3] for g in self.hold.groups if held_in_build(g[1]))
        return n + self.hold.n - building

    def _group_left(self) -> int:
        return 0 if self._group is None else len(self._group) - self._group_at

    def schedulable_available_size(self) -> int:
        """Planner-facing free count. Same as ``available_size`` for a static pool;
        byte-coordinated allocators return their byte-limited view instead."""
        return self.available_size()

    def alloc_group_begin(self, num_reqs: int):
        """Pre-allocate a batch of slots for match_prefix to amortize overhead. Free and ready held slots
        only: a request short of them takes held ones in ``alloc``, so a pass waits only for what it uses."""
        self._group, self._group_at = None, 0
        if num_reqs > 0:
            self._group = self._do_alloc(num_reqs, ready_only=True)

    def alloc_group_end(self):
        """Return any unused pre-allocated slots from the current group."""
        if self._group_left():
            # taken this pass and never handed out: no forward touched them
            self._free_now(self._group[self._group_at :])
        self._group, self._group_at = None, 0

    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        if 0 < need_size <= self._group_left():
            self._group_at += need_size
            return self._group[self._group_at - need_size : self._group_at]
        return self._do_alloc(need_size)

    def _do_alloc(self, need_size: int, ready_only: bool = False) -> Optional[torch.Tensor]:
        if self.hold is not None and need_size > len(self.free_slots):
            taken = self.hold.take(need_size - len(self.free_slots), ready_only)
            if taken:
                self._free_now(*taken)
        if need_size > len(self.free_slots):
            return None
        select_index = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]
        return select_index

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return
        if self.hold is not None and self.hold.put((free_index,), clone=True):
            return
        self.free_slots = torch.cat((self.free_slots, free_index))

    def _free_now(self, *free_index: torch.Tensor):
        self.free_slots = torch.cat((self.free_slots, *free_index))

    def clear(self):
        # Slot 0 is reserved as a dummy write target for padded tokens.
        self.free_slots = torch.arange(
            1, self.size + 1, dtype=torch.int64, device=self.device
        )
        if self.hold is not None:
            self.hold.clear()
