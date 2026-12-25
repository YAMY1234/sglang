"""Direct reads of tensors an earlier pipeline stage produced.

A stage hands the next one its hidden states. A tensor that only a later stage
needs goes from its producer straight to that reader, past the stages between:

    source, batch n, field j:  wait every reader's done >= n - depth + 1  (slot free)
                               copy the tensor into slot n % depth
                               write each reader's ready = n * fields + j + 1
    reader, batch n, field j:  wait own ready >= n * fields + j + 1
                               copy the field out of the source's slot
                               after its last field, write the source's done = n + 1

A source publishes a field as soon as its forward has produced it, and a reader
starts reading when it launches the batch, one or more stages later. Both work on
streams of their own, so no hand-off carries the fields and no forward waits for a
copy that is still under way unless it has reached the field's first use.
Every stage runs the same batches in the same order, so batch numbers alone pair
the two sides and no CPU message is needed.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from typing import Dict, Mapping, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.distributed.pp_copy_engine import _ALIGN_BYTES, _Driver

logger = logging.getLogger(__name__)


class StageField(msgspec.Struct, frozen=True, array_like=True):
    """A tensor ``[rows, *row_shape]`` one stage publishes for later stages."""

    name: str
    row_shape: Tuple[int, ...]
    dtype: torch.dtype

    def nbytes(self, rows: int) -> int:
        return rows * math.prod(self.row_shape) * self.dtype.itemsize


class StageReadPlan(msgspec.Struct, frozen=True, kw_only=True):
    """Who publishes and who reads what, the same on every rank."""

    # By source rank, in the order its forward produces them.
    published: Tuple[Tuple[StageField, ...], ...]
    # By reader rank: per source rank the field names, in the order of first use.
    wanted: Tuple[Dict[int, Tuple[str, ...]], ...]
    max_rows: int

    @property
    def depth(self) -> int:
        """Slots per source: a reader d stages later is d batches behind, and one
        more may be launched ahead on each side."""
        distances = [
            reader - source
            for reader, sources in enumerate(self.wanted)
            for source in sources
        ]
        return max(distances) + 2

    @property
    def slot_bytes(self) -> int:
        return max(self._layout(fields)[1] for fields in self.published)

    def offsets(self, source: int) -> Dict[str, int]:
        return self._layout(self.published[source])[0]

    def _layout(self, fields: Sequence[StageField]) -> Tuple[Dict[str, int], int]:
        offsets, offset = {}, 0
        for field in fields:
            offsets[field.name] = offset
            offset += -(-field.nbytes(self.max_rows) // _ALIGN_BYTES) * _ALIGN_BYTES
        return offsets, offset


class StageReadModel(ABC):
    """A model whose pipeline stages read tensors of stages before their own."""

    @abstractmethod
    def stage_read_plan(
        self, *, kv_row_bytes: int, max_rows: int
    ) -> Optional[StageReadPlan]:
        """The reads between this pipeline's stages, or None without any."""

    @abstractmethod
    def attach_stage_reads(self, reads: StageReads) -> None:
        """Take this rank's side of the plan's reads."""


class _StageDriver(_Driver):
    """The transport's driver calls plus the row copies; a recorder in tests."""

    def gather(self, stream, source, index, out) -> None:
        torch.index_select(source, 0, index, out=out)

    def scatter(self, stream, target, index, rows) -> None:
        target[index] = rows


class _Source(msgspec.Struct, frozen=True, kw_only=True):
    """One source rank as a reader sees it, by address."""

    num_fields: int
    # (number, field, address in the source's slot 0)
    fields: Tuple[Tuple[int, StageField, int], ...]
    ready: int
    done: int


class StageReads:
    """One rank's side of the reads: what it publishes and what it reads."""

    def __init__(
        self,
        *,
        plan: StageReadPlan,
        rank: int,
        staging: torch.Tensor,
        peer_staging_ptrs: Sequence[int],
        flags: torch.Tensor,
        peer_flag_ptrs: Sequence[int],
        write_stream: torch.cuda.Stream,
        read_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
        device_module,
        driver=None,
    ):
        self._staging = staging
        # int32: [ready, by source rank | done, by reader rank]
        self._flags = flags
        self._write_stream = write_stream
        self._read_stream = read_stream
        self._store_stream = store_stream
        self._device_module = device_module
        self._driver = driver if driver is not None else _StageDriver()
        self._max_rows = plan.max_rows
        self._depth = plan.depth
        self._slot_bytes = plan.slot_bytes
        self._batches_published = 0
        self._batches_read = 0
        self._published_event: Optional[torch.Event] = None

        world_size, word = len(plan.published), flags.element_size()
        self._fields = {f.name: (j, f) for j, f in enumerate(plan.published[rank])}
        self._offsets = plan.offsets(rank)
        readers = [r for r, sources in enumerate(plan.wanted) if rank in sources]
        self._own_done = [
            flags.data_ptr() + (world_size + reader) * word for reader in readers
        ]
        self._readers_ready = {
            name: [
                peer_flag_ptrs[reader] + rank * word
                for reader in readers
                if name in plan.wanted[reader][rank]
            ]
            for name in self._fields
        }
        self._sources = []
        for source, names in plan.wanted[rank].items():
            fields = {f.name: (j, f) for j, f in enumerate(plan.published[source])}
            offsets = plan.offsets(source)
            self._sources.append(
                _Source(
                    num_fields=len(fields),
                    fields=tuple(
                        (*fields[name], peer_staging_ptrs[source] + offsets[name])
                        for name in names
                    ),
                    ready=flags.data_ptr() + source * word,
                    done=peer_flag_ptrs[source] + (world_size + rank) * word,
                )
            )

    def publishes(self, name: str) -> bool:
        return name in self._fields

    def begin_batch(self) -> None:
        """Before a batch's forward: rows it overwrites may still be on their way
        into the previous batch's slot."""
        if self._published_event is not None:
            self.wait(self._published_event)

    def publish(
        self, name: str, tensor: torch.Tensor, *, index: Optional[torch.Tensor] = None
    ) -> None:
        """Offer a field of the current batch, or its rows ``index``, once the
        current stream has produced it. Fields come in the plan's order."""
        number, field = self._fields[name]
        batch, stream = self._batches_published, self._write_stream
        rows = tensor.shape[0] if index is None else index.shape[0]
        self._check(field, tensor, rows)
        slot = batch % self._depth * self._slot_bytes + self._offsets[name]
        produced = self._record(self._device_module.current_stream())
        with self._device_module.stream(stream):
            if number == 0 and batch >= self._depth:
                for done in self._own_done:
                    self._driver.wait(stream, done, batch - self._depth + 1)
            stream.wait_event(produced)
            if index is None:
                tensor = tensor.contiguous()
                self._keep(tensor, stream)
                self._driver.copy(
                    stream,
                    self._staging.data_ptr() + slot,
                    tensor.data_ptr(),
                    field.nbytes(rows),
                )
            else:
                self._keep(index, stream)
                staged = self._staging[slot : slot + field.nbytes(rows)]
                self._driver.gather(
                    stream,
                    tensor,
                    index,
                    staged.view(field.dtype).view(rows, *field.row_shape),
                )
            for ready in self._readers_ready[name]:
                self._driver.write(
                    stream, ready, batch * len(self._fields) + number + 1
                )
        if number == len(self._fields) - 1:
            self._published_event = self._record(stream)
            self._batches_published += 1

    def read(
        self,
        *,
        rows: int,
        device: torch.device,
        stores: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
    ) -> Dict[str, Tuple[Optional[torch.Tensor], torch.Event]]:
        """Start reading the next batch's fields. Each lands in a fresh tensor or,
        with ``stores[name] = (target, index)``, in those rows of ``target``; the
        current stream waits on its event before it uses the field."""
        forward_stream = self._device_module.current_stream()
        # A target row may still serve a forward launched before this one.
        launched = self._record(forward_stream)
        self._store_stream.wait_event(launched)
        batch, stream = self._batches_read, self._read_stream
        landed = {}
        for source in self._sources:
            for number, field, base in source.fields:
                with self._device_module.stream(stream):
                    self._driver.wait(
                        stream, source.ready, batch * source.num_fields + number + 1
                    )
                    tensor = torch.empty(
                        (rows, *field.row_shape), dtype=field.dtype, device=device
                    )
                    self._check(field, tensor, rows)
                    self._driver.copy(
                        stream,
                        tensor.data_ptr(),
                        base + batch % self._depth * self._slot_bytes,
                        field.nbytes(rows),
                    )
                copied = self._record(stream)
                if field.name in stores:
                    target, index = stores[field.name]
                    stored = self._store(target, index, rows=tensor, after=copied)
                    landed[field.name] = (None, stored)
                else:
                    self._keep(tensor, forward_stream)
                    landed[field.name] = (tensor, copied)
            with self._device_module.stream(stream):
                self._driver.write(stream, source.done, batch + 1)
        self._batches_read += 1
        return landed

    def wait(self, event: torch.Event) -> None:
        self._device_module.current_stream().wait_event(event)

    def _store(self, target, index, *, rows, after) -> torch.Event:
        stream = self._store_stream
        with self._device_module.stream(stream):
            stream.wait_event(after)
            self._keep(rows, stream)
            self._keep(index, stream)
            self._driver.scatter(stream, target, index, rows)
        return self._record(stream)

    def _record(self, stream) -> torch.Event:
        event = self._device_module.Event()
        event.record(stream)
        return event

    @staticmethod
    def _keep(tensor: torch.Tensor, stream) -> None:
        if tensor.is_cuda:
            tensor.record_stream(stream)

    def _check(self, field: StageField, tensor: torch.Tensor, rows: int) -> None:
        if (
            rows > self._max_rows
            or tensor.shape[1:] != field.row_shape
            or tensor.dtype != field.dtype
        ):
            raise ValueError(
                f"pipeline stage field {field.name!r} got {rows} rows of "
                f"{tuple(tensor.shape[1:])} {tensor.dtype}; its slot holds "
                f"{self._max_rows} rows of {field.row_shape} {field.dtype}"
            )


def create_stage_reads(
    plan: StageReadPlan,
    *,
    group,
    rank: int,
    device,
    device_module,
    avoid_streams: Sequence[torch.cuda.Stream],
) -> StageReads:
    """Collective over the PP group: allocate and map every rank's slots and flags."""
    import torch.distributed._symmetric_memory as symm_mem

    from sglang.srt.managers.utils import allocate_distinct_stream

    world_size = len(plan.published)
    staging = symm_mem.empty(
        (plan.depth * plan.slot_bytes,), dtype=torch.uint8, device=device
    )
    flags = symm_mem.empty((2 * world_size,), dtype=torch.int32, device=device)
    flags.zero_()
    staging_handle = symm_mem.rendezvous(staging, group)
    flag_handle = symm_mem.rendezvous(flags, group)
    streams = []
    for _ in range(3):
        streams.append(
            allocate_distinct_stream(device_module, (*avoid_streams, *streams))
        )
    device_module.synchronize()
    flag_handle.barrier(channel=0)
    logger.info(
        "Pipeline stage reads: rank %d publishes %d fields and reads %s, "
        "%d slots of %d MiB",
        rank,
        len(plan.published[rank]),
        {source: len(names) for source, names in plan.wanted[rank].items()},
        plan.depth,
        plan.slot_bytes >> 20,
    )
    write_stream, read_stream, store_stream = streams
    return StageReads(
        plan=plan,
        rank=rank,
        staging=staging,
        peer_staging_ptrs=list(staging_handle.buffer_ptrs),
        flags=flags,
        peer_flag_ptrs=list(flag_handle.buffer_ptrs),
        write_stream=write_stream,
        read_stream=read_stream,
        store_stream=store_stream,
        device_module=device_module,
    )
