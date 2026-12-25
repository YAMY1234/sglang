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
hold, in their order. It does not go through the slots above. Each (source,
reader) pair has a ring of ``prefix_ring_depth`` buffers on both sides and a
stream of its own on both sides; ``k`` counts the pair's fields over all batches:

    source, field k:  wait own free >= k - depth + 1   (reader copied buffer k - depth)
                      gather the pool rows into buffer k % depth
                      write the reader's ready = k + 1
    reader, field k:  wait the forward's last use of field k - depth (an event)
                      wait own ready >= k + 1
                      copy buffer k % depth into its own buffer k % depth
                      write the source's free = k + 1

A reader starts the first ``depth`` fields of a batch when it launches it, and
each later one when the forward has launched the last use of the field whose
buffer it takes.

Pool slots that index such a prefix (a Top-K) go through the slots above as the
rows they take in it (`StageReads.publish_rows`): the source maps them on its
write stream, so the reader, the slowest stage, attends with them as they are.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from collections import deque
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.srt.distributed.pp_copy_engine import _ALIGN_BYTES, _Driver

logger = logging.getLogger(__name__)

# Buffers per side of a prefix ring: one being gathered, one being copied, one
# in use by the forward.
PREFIX_RING_DEPTH = 3


def _aligned(nbytes: int) -> int:
    return -(-nbytes // _ALIGN_BYTES) * _ALIGN_BYTES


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

    @property
    def prefix_staging_bytes(self) -> int:
        """A source's rings, one per reader; every rank maps the same size."""
        most = max(
            (len(self.prefix_readers(rank)) for rank in range(len(self.published))),
            default=0,
        )
        return most * self.prefix_ring_bytes

    def _layout(self, fields: Sequence[StageField]) -> Tuple[Dict[str, int], int]:
        offsets, offset = {}, 0
        for field in fields:
            offsets[field.name] = offset
            offset += _aligned(field.nbytes(self.max_rows))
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

    num_fields: int
    # (number, field, address in the source's slot 0)
    fields: Tuple[Tuple[int, StageField, int], ...]
    ready: int
    done: int


class _PrefixRing:
    """One side of a (source, reader) pair's prefix ring."""

    __slots__ = (
        "stream",
        "ring",
        "buffer_bytes",
        "depth",
        "ready",
        "free",
        "fields",
        "peer_ring",
        "count",
        "base",
        "rows",
        "released",
    )

    def __init__(
        self,
        *,
        stream,
        ring: torch.Tensor,
        buffer_bytes: int,
        depth: int,
        ready: int,
        free: int,
        fields: Tuple[StageField, ...] = (),
        peer_ring: int = 0,
    ):
        self.stream = stream
        self.ring = ring
        self.buffer_bytes = buffer_bytes
        self.depth = depth
        # Flag addresses: the reader's ready (written by the source) and the
        # source's free (written by the reader).
        self.ready = ready
        self.free = free
        # A reader's fields in the source's order, and the source's ring.
        self.fields = fields
        self.peer_ring = peer_ring
        # Fields sent or started so far, over all batches.
        self.count = 0
        # A reader's batch: its first field's count and its rows.
        self.base = 0
        self.rows = 0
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
        prefix_staging: Optional[torch.Tensor] = None,
        peer_prefix_staging_ptrs: Sequence[int] = (),
        prefix_rings: Optional[torch.Tensor] = None,
        prefix_streams: Optional[Mapping[int, torch.cuda.Stream]] = None,
    ):
        self._staging = staging
        # int32: [ready, by source rank | done, by reader rank |
        #         prefix ready, by source rank | prefix free, by reader rank]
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
                    num_fields=len(fields),
                    fields=tuple(
                        (*fields[name], peer_staging_ptrs[source] + offsets[name])
                        for name in names
                    ),
                    ready=flags.data_ptr() + source * word,
                    done=peer_flag_ptrs[source] + (world_size + rank) * word,
                )
            )
        self._init_prefix_rings(
            plan,
            rank=rank,
            word=word,
            prefix_staging=prefix_staging,
            peer_prefix_staging_ptrs=peer_prefix_staging_ptrs,
            prefix_rings=prefix_rings,
            prefix_streams=prefix_streams,
            peer_flag_ptrs=peer_flag_ptrs,
        )

    def _init_prefix_rings(
        self,
        plan: StageReadPlan,
        *,
        rank,
        word,
        prefix_staging,
        peer_prefix_staging_ptrs,
        prefix_rings,
        prefix_streams,
        peer_flag_ptrs,
    ) -> None:
        # The peers' rings stay mapped only while this rank's own staging lives,
        # also on a rank that serves no reader.
        self._prefix_staging = prefix_staging
        world_size, ring_bytes = len(plan.published), plan.prefix_ring_bytes
        self._max_prefix_rows = plan.max_prefix_rows
        # A source's ring of each reader, by field; the fields it gathers.
        self._prefix_senders: Dict[str, List[_PrefixRing]] = {}
        self._prefix_fields: Dict[str, StageField] = {}
        # (name, source tensor, rows, produced event) not gathered yet.
        self._published_prefixes: List[
            Tuple[str, torch.Tensor, torch.Tensor, torch.Event]
        ] = []
        for i, reader in enumerate(plan.prefix_readers(rank)):
            sender = _PrefixRing(
                stream=prefix_streams[reader],
                ring=prefix_staging[i * ring_bytes : (i + 1) * ring_bytes],
                buffer_bytes=plan.prefix_buffer_bytes,
                depth=plan.prefix_ring_depth,
                ready=peer_flag_ptrs[reader] + (2 * world_size + rank) * word,
                free=self._flags.data_ptr() + (3 * world_size + reader) * word,
            )
            for field in plan.prefix_wanted[reader][rank]:
                self._prefix_senders.setdefault(field.name, []).append(sender)
                self._prefix_fields[field.name] = field
        # A reader's ring of each source, and the ring each field lands in.
        self._prefix_receivers: List[_PrefixRing] = []
        self._prefix_receiver_of: Dict[str, Tuple[_PrefixRing, int]] = {}
        wanted = plan.prefix_wanted[rank] if plan.prefix_wanted else {}
        for i, source in enumerate(sorted(wanted)):
            receiver = _PrefixRing(
                stream=prefix_streams[source],
                ring=prefix_rings[i * ring_bytes : (i + 1) * ring_bytes],
                buffer_bytes=plan.prefix_buffer_bytes,
                depth=plan.prefix_ring_depth,
                ready=self._flags.data_ptr() + (2 * world_size + source) * word,
                free=peer_flag_ptrs[source] + (3 * world_size + rank) * word,
                fields=wanted[source],
                peer_ring=peer_prefix_staging_ptrs[source]
                + plan.prefix_readers(source).index(rank) * ring_bytes,
            )
            self._prefix_receivers.append(receiver)
            for j, field in enumerate(wanted[source]):
                self._prefix_receiver_of[field.name] = (receiver, j)
        # (gather index, gathered event) a reader may not have fetched yet; None
        # unless the debug check of frees is on.
        self._unfetched: Optional[deque] = None

    def publishes(self, name: str) -> bool:
        return name in self._fields or name in self._prefix_senders

    def publishes_prefix(self, name: str) -> bool:
        return name in self._prefix_senders

    def reads_prefix(self, name: str) -> bool:
        return name in self._prefix_receiver_of

    def reads(self, name: str) -> bool:
        return name in self._read_names or name in self._prefix_receiver_of

    def begin_batch(self) -> None:
        """Before a batch's forward: rows it overwrites may still be on their way
        into the previous batch's slot."""
        if self._published_event is not None:
            self.wait(self._published_event)

    def publish(
        self, name: str, tensor: torch.Tensor, *, index: Optional[torch.Tensor] = None
    ) -> None:
        """Offer a field of the current batch, or its rows ``index``, once the
        current stream has produced it. Fields come in the plan's order; a
        prefix field takes every pool row of the batch's requests as ``index``."""
        if name in self._prefix_senders:
            self._publish_prefix(name, tensor, index=index)
            return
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
        self._check(field, tensor, rows, max_rows=self._max_rows)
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

    def _publish_prefix(
        self, name: str, tensor: torch.Tensor, *, index: torch.Tensor
    ) -> None:
        """Note the rows ``index`` of ``tensor`` each reader takes; they are
        gathered by `start_prefix_gathers`."""
        self._check(
            self._prefix_fields[name],
            tensor,
            index.shape[0],
            max_rows=self._max_prefix_rows,
        )
        produced = self._record(self._device_module.current_stream())
        self._published_prefixes.append((name, tensor, index, produced))

    def start_prefix_gathers(self) -> None:
        """Gather the prefix fields published since the last call into each
        reader's ring, on that pair's stream. Call it once the batch's message is
        on its way to the next stage: a gather waits on the device for a buffer
        the reader frees in this batch's forward, and until that message is sent
        a host call that drains the device (a kernel's first launch) would wait
        for a reader that has not started."""
        for name, tensor, index, produced in self._published_prefixes:
            field, rows = self._prefix_fields[name], index.shape[0]
            for sender in self._prefix_senders[name]:
                self._gather_prefix(sender, field, tensor, index, rows, produced)
        self._published_prefixes.clear()

    def _gather_prefix(self, sender, field, tensor, index, rows, produced) -> None:
        count, stream = sender.count, sender.stream
        sender.count += 1
        with self._device_module.stream(stream):
            if count >= sender.depth:
                self._driver.wait(stream, sender.free, count - sender.depth + 1)
            stream.wait_event(produced)
            # Computed at launch from req_to_token, whose rows may be reused
            # before this stream gets here.
            self._keep(index, stream)
            self._driver.gather(
                stream, tensor, index, sender.buffer(count, field, rows)
            )
            self._driver.write(stream, sender.ready, count + 1)
        if self._unfetched is not None:
            self._unfetched.append((index, self._record(stream)))

    def read_prefix(self, *, rows: int) -> Dict[str, Tuple[torch.Tensor, torch.Event]]:
        """Start the next batch's prefix reads a free buffer can take now; each
        lands in the first ``rows`` rows of its buffer ``[max_prefix_rows, *row]``,
        and the current stream waits on its event before it uses the field. The
        others start in `release_prefix`."""
        if rows > self._max_prefix_rows:
            raise ValueError(
                f"a batch holding {rows} KV rows exceeds the {self._max_prefix_rows} "
                "rows a pipeline prefix read buffer holds; prefill admission keeps "
                "a batch within SGLANG_PP_LOOP_PREFIX_READS_MAX_ROWS, so a path "
                "added rows past it"
            )
        landed = {}
        for receiver in self._prefix_receivers:
            receiver.base, receiver.rows = receiver.count, rows
            receiver.count += len(receiver.fields)
            for number in range(min(receiver.depth, len(receiver.fields))):
                landed.update(self._pull_prefix(receiver, number))
        return landed

    def release_prefix(self, name: str) -> Dict[str, Tuple[torch.Tensor, torch.Event]]:
        """The current stream has launched the last use of ``name`` this batch;
        start the read that waits for its buffer, as `read_prefix` returns it."""
        receiver, number = self._prefix_receiver_of[name]
        count = receiver.base + number
        receiver.released[count % receiver.depth] = self._record(
            self._device_module.current_stream()
        )
        number += receiver.depth
        if number >= len(receiver.fields):
            return {}
        return self._pull_prefix(receiver, number)

    def _pull_prefix(
        self, receiver: _PrefixRing, number: int
    ) -> Dict[str, Tuple[torch.Tensor, torch.Event]]:
        field, count = receiver.fields[number], receiver.base + number
        stream, offset = receiver.stream, count % receiver.depth * receiver.buffer_bytes
        with self._device_module.stream(stream):
            released = receiver.released[count % receiver.depth]
            if released is not None:
                stream.wait_event(released)
            self._driver.wait(stream, receiver.ready, count + 1)
            self._driver.copy(
                stream,
                receiver.ring.data_ptr() + offset,
                receiver.peer_ring + offset,
                field.nbytes(receiver.rows),
            )
            self._driver.write(stream, receiver.free, count + 1)
        buffer = receiver.buffer(count, field, self._max_prefix_rows)
        return {field.name: (buffer, self._record(stream))}

    def track_unfetched(self) -> None:
        """Debug: remember the rows each gather reads, for `check_freed`."""
        if self._prefix_senders:
            self._unfetched = deque()

    def check_freed(self, slots: torch.Tensor) -> None:
        """Debug: raise if a reader may still fetch one of the pool ``slots`` a
        free hands back; synchronizes with the device."""
        if self._unfetched is None:
            return
        self._unfetched = deque(
            (index, gathered)
            for index, gathered in self._unfetched
            if not gathered.query()
        )
        slots = slots.to(device=self._flags.device, dtype=torch.int64)
        published = [index for _, _, index, _ in self._published_prefixes]
        for index in (*(index for index, _ in self._unfetched), *published):
            hit = torch.isin(slots, index.to(torch.int64))
            if bool(hit.any()):
                raise RuntimeError(
                    "PP loop prefix reads: KV slots "
                    f"{slots[hit][:8].tolist()} were freed before a later stage "
                    "fetched them; the next owner's KV would reach that stage"
                )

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
                    self._check(field, tensor, rows, max_rows=self._max_rows)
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
    flags = symm_mem.empty((4 * world_size,), dtype=torch.int32, device=device)
    flags.zero_()
    staging_handle = symm_mem.rendezvous(staging, group)
    flag_handle = symm_mem.rendezvous(flags, group)
    prefix_wanted = plan.prefix_wanted[rank] if plan.prefix_wanted else {}
    # A pair's own stream on each side: a ring wait holds back nothing else.
    peers = (*plan.prefix_readers(rank), *prefix_wanted)
    streams = []
    for _ in range(3 + len(peers)):
        streams.append(
            allocate_distinct_stream(device_module, (*avoid_streams, *streams))
        )
    write_stream, read_stream, store_stream, *pair_streams = streams
    prefix = {}
    if plan.prefix_staging_bytes:
        prefix_staging = symm_mem.empty(
            (plan.prefix_staging_bytes,), dtype=torch.uint8, device=device
        )
        prefix = dict(
            prefix_staging=prefix_staging,
            peer_prefix_staging_ptrs=list(
                symm_mem.rendezvous(prefix_staging, group).buffer_ptrs
            ),
            prefix_rings=torch.empty(
                (len(prefix_wanted) * plan.prefix_ring_bytes,),
                dtype=torch.uint8,
                device=device,
            ),
            prefix_streams=dict(zip(peers, pair_streams)),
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
