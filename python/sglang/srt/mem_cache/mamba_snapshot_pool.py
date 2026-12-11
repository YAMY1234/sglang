# SPDX-License-Identifier: Apache-2.0
"""Boot-owned KDA checkpoint capacity and zero-copy slot ownership exchange.

The native allocator still owns exactly ``size`` logical slots. Extra persistent
storage supplies a new physical write destination when the previous checkpoint
becomes an immutable snapshot. ReplaySSM scratch remains indexed by logical slot.
No temporal/conv bytes are copied during an exchange.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@triton.jit
def _commit_slot_map(read_map, write_map, slots, count: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + offset, offset < count, other=-1).to(tl.int64)
    valid = (offset < count) & (slot > 0)
    destination = tl.load(write_map + slot, valid, other=0)
    tl.store(read_map + slot, destination, valid)


@dataclass(eq=False)
class SnapshotReservation:
    """One boot-allocated metadata/event cell; valid until release_snapshot."""

    cell: int
    event: object
    logical_slot: int = 0
    request_row: int = -1
    source_slot: int = 0
    replacement_slot: int = 0
    event_recorded: bool = False
    owned: bool = False


class MambaSnapshotPool:
    """A separate persistent capacity budget sharing checkpoint addressing.

    ``reserve_snapshot`` is called on the native scheduler stream after receive
    completion and before first verify. Its logical slot is a CPU ID already
    produced by native transfer metadata, never a GPU scalar readback. The
    keeper controls snapshot generation and policy; this class owns storage.
    """

    def __init__(self, pool, capacity: int):
        self.pool = pool
        self.capacity = capacity
        self.native_capacity = pool.size
        self.physical_capacity = pool.size + capacity
        self.read_map = torch.arange(
            pool.size + 2, dtype=torch.int64, device=pool.device
        )
        # Python indexing by the native -1 padding sentinel remains -1.
        self.read_map[-1] = -1
        self.write_map = self.read_map.clone()
        self._physical_ids = torch.arange(
            self.physical_capacity + 1, dtype=torch.int64, device=pool.device
        )
        # This mirror follows the next destination, including an armed commit.
        self._destinations = list(range(pool.size + 1))
        self._logical_for_physical = {slot: slot for slot in range(1, pool.size + 1)}
        self._free_slots = list(range(self.physical_capacity, pool.size, -1))
        self._cells = [
            SnapshotReservation(i, torch.cuda.Event(enable_timing=False))
            for i in range(capacity)
        ]
        # CUDA events allocate lazily; materialize them during boot, not capture.
        for cell in self._cells:
            cell.event.record()
        self._free_cells = list(reversed(self._cells))
        self._pending: dict[int, SnapshotReservation] = {}

    def available_size(self) -> int:
        return len(self._free_slots)

    def logical_slot_for_physical(self, physical_slot: int) -> int:
        """Translate an already-CPU native transfer destination, without readback."""
        return self._logical_for_physical[physical_slot]

    def reserve_snapshot(
        self, logical_slot: int, request_row: int
    ) -> SnapshotReservation | None:
        if not isinstance(logical_slot, int) or not 0 < logical_slot <= self.native_capacity:
            raise ValueError("snapshot needs the native CPU logical slot ID")
        if request_row in self._pending:
            raise ValueError("request already has an uncommitted snapshot exchange")
        if not self._free_slots:
            return None
        replacement = self._free_slots.pop()
        cell = self._free_cells.pop()
        cell.logical_slot = logical_slot
        cell.request_row = request_row
        cell.source_slot = self._destinations[logical_slot]
        cell.replacement_slot = replacement
        cell.event_recorded = False
        cell.owned = True
        del self._logical_for_physical[cell.source_slot]
        self._logical_for_physical[replacement] = logical_slot
        self._destinations[logical_slot] = replacement
        self._pending[request_row] = cell
        # Only slot metadata moves; verify continues to read the landed source.
        self.write_map[logical_slot : logical_slot + 1].copy_(
            self._physical_ids[replacement : replacement + 1]
        )
        return cell

    def commit_state_slots(self, logical_indices: torch.Tensor) -> None:
        """Called after the native fold/scatter on its existing CUDA stream."""
        # Metadata only, with no temporary tensors or state copy. Padded -1
        # indices must never rebind the last real logical slot.
        count = logical_indices.numel()
        if count:
            _commit_slot_map[(triton.cdiv(count, 128),)](
                self.read_map, self.write_map, logical_indices, count, 128
            )

    def complete_commit(self, reqs) -> None:
        """Record source-read completion only for newly exchanged requests."""
        if not self._pending:
            return
        for req in reqs:
            row = req.kv.req_pool_idx
            cell = self._pending.pop(row, None)
            if cell is not None:
                # Native commit orders all source reads. The event only guards
                # keeper reuse; querying it adds no native wait or stronger fence.
                cell.event.record()
                cell.event_recorded = True

    def before_free(self, req) -> None:
        """An aborted/unrun request must release its replacement, not source."""
        cell = self._pending.pop(req.kv.req_pool_idx, None)
        if cell is not None:
            self._detach(cell)

    def _detach(self, cell: SnapshotReservation) -> None:
        logical = cell.logical_slot
        self.read_map[logical : logical + 1].copy_(
            self.write_map[logical : logical + 1]
        )
        # Native release prevents later forwards for this request. Its stream
        # orders earlier reads; this event only guards keeper reuse. No added
        # stream wait is necessary or better than native release ordering.
        cell.event.record(self.pool.kda_flush_stream)
        cell.event_recorded = True

    def before_reset(self) -> None:
        """Keep physical ownership while the native logical allocator resets."""
        for cell in self._pending.values():
            self._detach(cell)
        self._pending.clear()

    def source_quiet(self, cell: SnapshotReservation) -> bool:
        return cell.owned and cell.event_recorded and cell.event.query()

    def release_snapshot(self, cell: SnapshotReservation) -> bool:
        """After generation invalidation, recycle only a quiet owned source."""
        if not cell.owned:
            raise ValueError("snapshot reservation already released")
        if not self.source_quiet(cell):
            return False
        self._free_slots.append(cell.source_slot)
        cell.owned = False
        self._free_cells.append(cell)
        return True
