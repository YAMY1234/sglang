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

A prefix field is read whole for each batch: every pool row the batch's requests
hold, in their order. The reader maps the source's pool read-only at start-up
and gathers those rows straight out of it, by the pool ids the source publishes
as its first slot field of the batch (``PREFIX_IDS``), since the stages'
allocators need not agree. Each (source, reader) pair has a ring of
``prefix_ring_depth`` buffers and a stream of its own on the reader; ``k``
counts the pair's fields over all batches:

    source, field k:  once its forward wrote the layer, write the reader's ready = k + 1
    reader, field k:  wait the forward's last use of field k - depth (an event)
                      wait own ready >= k + 1, and for the batch's ids
                      gather the batch's rows of the source's pool into buffer k % depth

The source waits for no reader, and a reader waits only for flags of batches the
source has launched, so no device wait needs a host that may be waiting for it.
A reader starts the first ``depth`` fields of a batch when it launches it, and
each later one when the forward has launched the last use of the field whose
buffer it takes. A source reuses a freed page only ``pp_loop_size`` launches
later (``mem_cache/page_lease.py``), after the result of its last batch launched
before the free came back: each stage's forward of it, so each gather, finished.

Pool slots that index such a prefix (a Top-K) go through the slots above as the
rows they take in it (`StageReads.publish_rows`): the source maps them on its
write stream, so the reader, the slowest stage, attends with them as they are.
"""

from __future__ import annotations

import logging
import math
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.distributed.pp_copy_engine import _ALIGN_BYTES, _Driver

logger = logging.getLogger(__name__)

# Buffers of a reader's prefix ring: gathers run up to two fields ahead of the
# forward's use. Not tuned.
PREFIX_RING_DEPTH = 3


def _aligned(nbytes: int) -> int:
    return -(-nbytes // _ALIGN_BYTES) * _ALIGN_BYTES


class StageField(msgspec.Struct, frozen=True, array_like=True):
    """A tensor ``[rows, *row_shape]`` one stage publishes for later stages."""

    name: str
    row_shape: Tuple[int, ...]
    dtype: torch.dtype
    # One row per token the batch holds, up to ``max_prefix_rows``, instead of
    # one per new token.
    whole: bool = False

    def nbytes(self, rows: int) -> int:
        return rows * math.prod(self.row_shape) * self.dtype.itemsize


# The pool ids of every token a batch holds, which a reader of the source's
# prefix fields gathers by; the source's first field.
PREFIX_IDS = StageField("prefix_ids", (), torch.int32, whole=True)


class StageReadPlan(msgspec.Struct, frozen=True, kw_only=True):
    """Who publishes and who reads what, the same on every rank."""

    # By source rank, in the order its forward produces them.
    published: Tuple[Tuple[StageField, ...], ...]
    # By reader rank: per source rank the field names, in the order of first use.
    wanted: Tuple[Dict[int, Tuple[str, ...]], ...]
    max_rows: int
    # By reader rank: per source rank the fields read whole, every row a batch's
    # requests hold, in the order the source produces them. Empty without any.
    prefix_wanted: Tuple[Dict[int, Tuple[StageField, ...]], ...] = ()
    max_prefix_rows: int = 0
    prefix_ring_depth: int = PREFIX_RING_DEPTH

    @property
    def depth(self) -> int:
        """Slots per source: a reader d stages later is d batches behind, and one
        more may be launched ahead on each side."""
        distances = [
            reader - source
            for reader, sources in enumerate(self.wanted)
            for source in sources
        ]
        return max(distances, default=0) + 2

    @property
    def slot_bytes(self) -> int:
        return max(self._layout(fields)[1] for fields in self.published)

    def offsets(self, source: int) -> Dict[str, int]:
        return self._layout(self.published[source])[0]

    def max_rows_of(self, field: StageField) -> int:
        return self.max_prefix_rows if field.whole else self.max_rows

    def prefix_readers(self, source: int) -> Tuple[int, ...]:
        return tuple(
            reader
            for reader, sources in enumerate(self.prefix_wanted)
            if source in sources
        )

    @property
    def prefix_buffer_bytes(self) -> int:
        """One ring buffer: one field of ``max_prefix_rows`` rows."""
        return max(
            (
                _aligned(field.nbytes(self.max_prefix_rows))
                for sources in self.prefix_wanted
                for fields in sources.values()
                for field in fields
            ),
            default=0,
        )

    @property
    def prefix_ring_bytes(self) -> int:
        return self.prefix_ring_depth * self.prefix_buffer_bytes

    def _layout(self, fields: Sequence[StageField]) -> Tuple[Dict[str, int], int]:
        offsets, offset = {}, 0
        for field in fields:
            offsets[field.name] = offset
            offset += _aligned(field.nbytes(self.max_rows_of(field)))
        return offsets, offset


class StageReadModel(ABC):
    """A model whose pipeline stages read tensors of stages before their own."""

    @abstractmethod
    def stage_read_plan(
        self, *, kv_row_bytes: int, max_rows: int, max_prefix_rows: Optional[int]
    ) -> Optional[StageReadPlan]:
        """The reads between this pipeline's stages, or None without any.
        ``max_prefix_rows`` reads KV as whole prefixes of at most that many rows."""

    @abstractmethod
    def stage_read_sources(self, *, kv_layers) -> Dict[str, torch.Tensor]:
        """This rank's pool tensors a later stage may read whole, by field name;
        a reader gathers their rows by the pool ids of `PREFIX_IDS`."""

    @abstractmethod
    def attach_stage_reads(self, reads: StageReads) -> None:
        """Take this rank's side of the plan's reads."""


class _StageDriver(_Driver):
    """The transport's driver calls plus the row copies; a recorder in tests."""

    def gather(self, stream, source, index, out) -> None:
        torch.index_select(source, 0, index, out=out)

    def scatter(self, stream, target, index, rows) -> None:
        target[index] = rows

    def number_rows(self, stream, table, index) -> None:
        # Requests sharing a prefix repeat its ids; their rows hold the same bytes.
        table[index.long()] = torch.arange(
            index.shape[0], dtype=table.dtype, device=table.device
        )

    def map_rows(self, stream, table, slots, out) -> None:
        rows = table[slots.clamp(min=0).long()]
        torch.where(slots < 0, slots, rows, out=out)


class _Source(msgspec.Struct, frozen=True, kw_only=True):
    """One source rank as a reader sees it, by address."""

    rank: int
    num_fields: int
    # (number, field, address in the source's slot 0)
    fields: Tuple[Tuple[int, StageField, int], ...]
    ready: int
    done: int


class _PrefixFlag:
    """A source's side of a (source, reader) pair: the reader's ready flag and
    the pair's fields published so far."""

    __slots__ = ("ready", "count")

    def __init__(self, ready: int):
        self.ready = ready
        self.count = 0


class _PrefixRing:
    """A reader's ring of one source's prefix fields."""

    __slots__ = (
        "source",
        "stream",
        "ring",
        "buffer_bytes",
        "depth",
        "ready",
        "fields",
        "pools",
        "count",
        "base",
        "ids",
        "released",
    )

    def __init__(
        self,
        *,
        source: int,
        stream,
        ring: torch.Tensor,
        buffer_bytes: int,
        depth: int,
        ready: int,
        fields: Tuple[StageField, ...],
        pools: Tuple[torch.Tensor, ...],
    ):
        self.source = source
        self.stream = stream
        self.ring = ring
        self.buffer_bytes = buffer_bytes
        self.depth = depth
        # The address of this rank's ready flag the source writes.
        self.ready = ready
        # The fields in the source's order, and the source's pool tensor of each.
        self.fields = fields
        self.pools = pools
        # Fields started so far, over all batches.
        self.count = 0
        # The current batch: its first field's count and the source's pool ids.
        self.base = 0
        self.ids: Optional[torch.Tensor] = None
        # By buffer: the forward's last use of the field it holds.
        self.released: List[Optional[torch.Event]] = [None] * depth

    def buffer(self, count: int, field: StageField, rows: int) -> torch.Tensor:
        start = count % self.depth * self.buffer_bytes
        tensor = self.ring[start : start + field.nbytes(rows)]
        return tensor.view(field.dtype).view(rows, *field.row_shape)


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
        peer_pools: Optional[Mapping[str, torch.Tensor]] = None,
        prefix_rings: Optional[torch.Tensor] = None,
        prefix_streams: Optional[Mapping[int, torch.cuda.Stream]] = None,
    ):
        self._staging = staging
        # int32: [ready, by source rank | done, by reader rank |
        #         prefix ready, by source rank]
        self._flags = flags
        self._write_stream = write_stream
        self._read_stream = read_stream
        self._store_stream = store_stream
        self._device_module = device_module
        self._driver = driver if driver is not None else _StageDriver()
        self._max_rows = plan.max_rows
        self._max_prefix_rows = plan.max_prefix_rows
        self._depth = plan.depth
        self._slot_bytes = plan.slot_bytes
        self._batches_published = 0
        self._batches_read = 0
        self._published_event: Optional[torch.Event] = None
        # `publish_rows`: pool slot -> row of the batch numbered ``_rows_batch``.
        self._row_of_slot: Optional[torch.Tensor] = None
        self._rows_batch = -1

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
        self._read_names = {n for names in plan.wanted[rank].values() for n in names}
        self._sources = []
        for source, names in plan.wanted[rank].items():
            fields = {f.name: (j, f) for j, f in enumerate(plan.published[source])}
            offsets = plan.offsets(source)
            self._sources.append(
                _Source(
                    rank=source,
                    num_fields=len(fields),
                    fields=tuple(
                        (*fields[name], peer_staging_ptrs[source] + offsets[name])
                        for name in names
                    ),
                    ready=flags.data_ptr() + source * word,
                    done=peer_flag_ptrs[source] + (world_size + rank) * word,
                )
            )
        self._init_prefix(
            plan,
            rank=rank,
            word=word,
            peer_flag_ptrs=peer_flag_ptrs,
            peer_pools=peer_pools,
            prefix_rings=prefix_rings,
            prefix_streams=prefix_streams,
        )

    def _init_prefix(
        self,
        plan,
        *,
        rank,
        word,
        peer_flag_ptrs,
        peer_pools,
        prefix_rings,
        prefix_streams,
    ) -> None:
        world_size, ring_bytes = len(plan.published), plan.prefix_ring_bytes
        # A source's flag of each reader, by the field it signals.
        self._prefix_flags: Dict[str, List[_PrefixFlag]] = {}
        for reader in plan.prefix_readers(rank):
            flag = _PrefixFlag(peer_flag_ptrs[reader] + (2 * world_size + rank) * word)
            for field in plan.prefix_wanted[reader][rank]:
                self._prefix_flags.setdefault(field.name, []).append(flag)
        # A reader's ring of each source, and the ring each field lands in.
        self._prefix_rings: List[_PrefixRing] = []
        self._prefix_ring_of: Dict[str, Tuple[_PrefixRing, int]] = {}
        wanted = plan.prefix_wanted[rank] if plan.prefix_wanted else {}
        for i, source in enumerate(sorted(wanted)):
            ring = _PrefixRing(
                source=source,
                stream=prefix_streams[source],
                ring=prefix_rings[i * ring_bytes : (i + 1) * ring_bytes],
                buffer_bytes=plan.prefix_buffer_bytes,
                depth=plan.prefix_ring_depth,
                ready=self._flags.data_ptr() + (2 * world_size + source) * word,
                fields=wanted[source],
                pools=tuple(peer_pools[field.name] for field in wanted[source]),
            )
            self._prefix_rings.append(ring)
            for j, field in enumerate(wanted[source]):
                self._prefix_ring_of[field.name] = (ring, j)
        # Source rank -> (its pool ids for the batch being read, copied event).
        self._fetched_ids: Dict[int, Tuple[torch.Tensor, torch.Event]] = {}

    def publishes(self, name: str) -> bool:
        return name in self._fields or name in self._prefix_flags

    def publishes_prefix(self, name: str) -> bool:
        return name in self._prefix_flags

    def reads_prefix(self, name: str) -> bool:
        return name in self._prefix_ring_of

    def reads(self, name: str) -> bool:
        return name in self._read_names or name in self._prefix_ring_of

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
        rows = tensor.shape[0] if index is None else index.shape[0]

        def stage(stream, staged):
            if index is None:
                source = tensor.contiguous()
                self._keep(source, stream)
                self._driver.copy(
                    stream, staged.data_ptr(), source.data_ptr(), staged.nbytes
                )
            else:
                self._keep(index, stream)
                self._driver.gather(stream, tensor, index, staged)

        self._stage(name, tensor, rows=rows, stage=stage)

    def publish_prefix(self, name: str) -> None:
        """The current stream has written this batch's rows of field ``name`` in
        the pool; tell each reader, which gathers them from there."""
        produced = self._record(self._device_module.current_stream())
        stream = self._write_stream
        with self._device_module.stream(stream):
            stream.wait_event(produced)
            for flag in self._prefix_flags[name]:
                flag.count += 1
                self._driver.write(stream, flag.ready, flag.count)

    def publish_rows(
        self,
        name: str,
        slots: torch.Tensor,
        *,
        token_ids: torch.Tensor,
        num_slots: int,
    ) -> None:
        """Offer pool ``slots`` (a Top-K, negative where empty) as the rows they
        take in the batch's whole prefix ``token_ids``, the row ids a reader of
        that prefix attends with as they are. The write stream builds the
        slot-to-row table once per batch and maps the field once."""

        def stage(stream, staged):
            if self._rows_batch != self._batches_published:
                if self._row_of_slot is None:
                    self._row_of_slot = torch.empty(
                        num_slots, dtype=slots.dtype, device=slots.device
                    )
                self._keep(token_ids, stream)
                self._driver.number_rows(stream, self._row_of_slot, token_ids)
                self._rows_batch = self._batches_published
            self._keep(slots, stream)
            self._driver.map_rows(stream, self._row_of_slot, slots, staged)

        self._stage(name, slots, rows=slots.shape[0], stage=stage)

    def _stage(self, name: str, tensor: torch.Tensor, *, rows: int, stage) -> None:
        """Fill the current batch's slot of field ``name`` on the write stream
        with ``stage(stream, slot view)``, once the current stream produced it."""
        number, field = self._fields[name]
        batch, stream = self._batches_published, self._write_stream
        self._check(field, tensor, rows, max_rows=self._max_rows_of(field))
        slot = batch % self._depth * self._slot_bytes + self._offsets[name]
        staged = self._staging[slot : slot + field.nbytes(rows)]
        produced = self._record(self._device_module.current_stream())
        with self._device_module.stream(stream):
            if number == 0 and batch >= self._depth:
                for done in self._own_done:
                    self._driver.wait(stream, done, batch - self._depth + 1)
            stream.wait_event(produced)
            stage(stream, staged.view(field.dtype).view(rows, *field.row_shape))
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
        prefix_rows: int = 0,
    ) -> Dict[str, Tuple[Optional[torch.Tensor], torch.Event]]:
        """Start reading the next batch's fields, of ``rows`` rows or, read whole,
        ``prefix_rows``. Each lands in a fresh tensor or, with ``stores[name] =
        (target, index)``, in those rows of ``target``; the current stream waits
        on its event before it uses the field."""
        if prefix_rows > self._max_prefix_rows:
            raise ValueError(
                f"a batch holding {prefix_rows} KV rows exceeds the "
                f"{self._max_prefix_rows} rows a pipeline prefix read buffer holds; "
                "prefill admission keeps a batch within "
                "SGLANG_PP_LOOP_PREFIX_READS_MAX_ROWS, so a path added rows past it"
            )
        forward_stream = self._device_module.current_stream()
        # A target row may still serve a forward launched before this one.
        launched = self._record(forward_stream)
        self._store_stream.wait_event(launched)
        batch, stream = self._batches_read, self._read_stream
        landed = {}
        for source in self._sources:
            for number, field, base in source.fields:
                field_rows = prefix_rows if field.whole else rows
                with self._device_module.stream(stream):
                    self._driver.wait(
                        stream, source.ready, batch * source.num_fields + number + 1
                    )
                    tensor = torch.empty(
                        (field_rows, *field.row_shape), dtype=field.dtype, device=device
                    )
                    self._check(
                        field, tensor, field_rows, max_rows=self._max_rows_of(field)
                    )
                    self._driver.copy(
                        stream,
                        tensor.data_ptr(),
                        base + batch % self._depth * self._slot_bytes,
                        field.nbytes(field_rows),
                    )
                copied = self._record(stream)
                if field.name == PREFIX_IDS.name:
                    self._fetched_ids[source.rank] = (tensor, copied)
                elif field.name in stores:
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

    def read_prefix(self) -> Dict[str, Tuple[torch.Tensor, torch.Event]]:
        """After `read`: start the batch's whole-prefix reads a free buffer can
        take now. Each lands in the first rows of its buffer ``[max_prefix_rows,
        *row]``, and the current stream waits on its event before it uses the
        field. The others start in `release_prefix`."""
        landed = {}
        for ring in self._prefix_rings:
            ring.ids, copied = self._fetched_ids.pop(ring.source)
            ring.base = ring.count
            ring.count += len(ring.fields)
            ring.stream.wait_event(copied)
            self._keep(ring.ids, ring.stream)
            for number in range(min(ring.depth, len(ring.fields))):
                landed.update(self._pull_prefix(ring, number))
        return landed

    def release_prefix(self, name: str) -> Dict[str, Tuple[torch.Tensor, torch.Event]]:
        """The current stream has launched the last use of ``name`` this batch;
        start the read that waits for its buffer, as `read_prefix` returns it."""
        ring, number = self._prefix_ring_of[name]
        count = ring.base + number
        ring.released[count % ring.depth] = self._record(
            self._device_module.current_stream()
        )
        number += ring.depth
        if number >= len(ring.fields):
            return {}
        return self._pull_prefix(ring, number)

    def _pull_prefix(
        self, ring: _PrefixRing, number: int
    ) -> Dict[str, Tuple[torch.Tensor, torch.Event]]:
        field, count, stream = ring.fields[number], ring.base + number, ring.stream
        buffer = ring.buffer(count, field, self._max_prefix_rows)
        with self._device_module.stream(stream):
            released = ring.released[count % ring.depth]
            if released is not None:
                stream.wait_event(released)
            self._driver.wait(stream, ring.ready, count + 1)
            self._driver.gather(
                stream, ring.pools[number], ring.ids, buffer[: ring.ids.shape[0]]
            )
        return {field.name: (buffer, self._record(stream))}

    def wait(self, event: torch.Event) -> None:
        self._device_module.current_stream().wait_event(event)

    def _max_rows_of(self, field: StageField) -> int:
        return self._max_prefix_rows if field.whole else self._max_rows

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

    @staticmethod
    def _check(
        field: StageField, tensor: torch.Tensor, rows: int, *, max_rows: int
    ) -> None:
        if (
            rows > max_rows
            or tensor.shape[1:] != field.row_shape
            or tensor.dtype != field.dtype
        ):
            raise ValueError(
                f"pipeline stage field {field.name!r} got {rows} rows of "
                f"{tuple(tensor.shape[1:])} {tensor.dtype}; its slot holds "
                f"{max_rows} rows of {field.row_shape} {field.dtype}"
            )


def create_stage_reads(
    plan: StageReadPlan,
    *,
    group,
    cpu_group,
    rank: int,
    device,
    device_module,
    avoid_streams: Sequence[torch.cuda.Stream],
    pools: Mapping[str, torch.Tensor],
) -> StageReads:
    """Collective over the PP group: allocate and map every rank's slots and
    flags, and map the pool tensors ``pools`` this rank's readers gather from."""
    import torch.distributed._symmetric_memory as symm_mem

    from sglang.srt.managers.utils import allocate_distinct_stream

    world_size = len(plan.published)
    staging = symm_mem.empty(
        (plan.depth * plan.slot_bytes,), dtype=torch.uint8, device=device
    )
    flags = symm_mem.empty((3 * world_size,), dtype=torch.int32, device=device)
    flags.zero_()
    staging_handle = symm_mem.rendezvous(staging, group)
    flag_handle = symm_mem.rendezvous(flags, group)
    prefix_wanted = plan.prefix_wanted[rank] if plan.prefix_wanted else {}
    # A source's own gather stream on the reader: a flag wait holds back nothing else.
    streams = []
    for _ in range(3 + len(prefix_wanted)):
        streams.append(
            allocate_distinct_stream(device_module, (*avoid_streams, *streams))
        )
    write_stream, read_stream, store_stream, *pair_streams = streams
    prefix = {}
    if any(plan.prefix_wanted):
        prefix = dict(
            peer_pools=_map_peer_pools(
                plan, pools=pools, group=cpu_group, rank=rank, device=device
            ),
            prefix_rings=torch.empty(
                (len(prefix_wanted) * plan.prefix_ring_bytes,),
                dtype=torch.uint8,
                device=device,
            ),
            prefix_streams=dict(zip(sorted(prefix_wanted), pair_streams)),
        )
    device_module.synchronize()
    flag_handle.barrier(channel=0)
    logger.info(
        "Pipeline stage reads: rank %d publishes %d fields and reads %s, "
        "%d slots of %d MiB; whole prefixes to %s and from %s, %d buffers of %d MiB",
        rank,
        len(plan.published[rank]),
        {source: len(names) for source, names in plan.wanted[rank].items()},
        plan.depth,
        plan.slot_bytes >> 20,
        plan.prefix_readers(rank),
        {source: len(fields) for source, fields in prefix_wanted.items()},
        plan.prefix_ring_depth,
        plan.prefix_buffer_bytes >> 20,
    )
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
        **prefix,
    )


def _map_peer_pools(
    plan: StageReadPlan,
    *,
    pools: Mapping[str, torch.Tensor],
    group,
    rank: int,
    device,
) -> Dict[str, torch.Tensor]:
    """Collective: export this rank's pool tensor of each field it publishes
    whole and map, read-only, the sources' tensors of each field it reads whole.
    Stages hold different layers, so each source sends its tensors' rows."""
    import torch.distributed as dist

    from sglang.srt.utils.cuda_vmm_utils import (
        exchange_shareable_handles,
        get_device_granularity,
        import_peer_handle,
        release_allocation_handle,
        retain_tensor_allocation,
    )

    device_id = torch.device(device).index
    if device_id is None:
        device_id = torch.cuda.current_device()
    published = dict.fromkeys(
        field.name
        for reader in plan.prefix_readers(rank)
        for field in plan.prefix_wanted[reader][rank]
    )
    handles = [retain_tensor_allocation(pools[name]) for name in published]
    world_size = len(plan.published)
    use_fabric, peer_handles = exchange_shareable_handles(
        handles, group, rank, world_size
    )
    for handle in handles:
        release_allocation_handle(handle)
    rows = [None] * world_size
    dist.all_gather_object(
        rows, [(name, pools[name].shape[0]) for name in published], group=group
    )
    granularity = get_device_granularity(device_id)
    mapped = {}
    for source, fields in plan.prefix_wanted[rank].items():
        index = {name: (i, n) for i, (name, n) in enumerate(rows[source])}
        for field in fields:
            i, n = index[field.name]
            handle = peer_handles[(source, i)]
            mapped[field.name] = _map_read_only(
                import_peer_handle(
                    handle if use_fabric else None,
                    None if use_fabric else handle,
                    use_fabric=use_fabric,
                    peer_rank=source,
                ),
                field=field,
                rows=n,
                granularity=granularity,
                device_id=device_id,
            )
    if not use_fabric:
        for fd in peer_handles.values():
            os.close(fd)
    return mapped


def _map_read_only(
    handle, *, field: StageField, rows: int, granularity: int, device_id: int
) -> torch.Tensor:
    """Map a peer's allocation of one pool tensor, ``rows`` rows of ``field``."""
    from sglang.srt.utils.cuda_vmm_utils import (
        VmmReservation,
        align_up,
        make_device_allocation_prop,
        release_allocation_handle,
        tensor_from_pointer,
    )

    nbytes = field.nbytes(rows)
    size = align_up(nbytes, granularity)
    # Never closed: the mapping lives as long as the process.
    reservation = VmmReservation(
        size,
        make_device_allocation_prop(device_id),
        device_id,
        alignment=granularity,
        read_only=True,
    )
    reservation.map_existing(0, size, handle)
    release_allocation_handle(handle)
    return tensor_from_pointer(
        reservation.base,
        nbytes,
        shape=(rows, *field.row_shape),
        dtype=field.dtype,
        device_id=device_id,
    )
