from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import msgspec
import numpy as np

from sglang.srt.disaggregation.transport.base import (
    BufferKey,
    Copy,
    Handle,
    RemoteBuffers,
    Result,
    Status,
    Transport,
)
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)

# ScatterTransferCompletionStatus values of a drained ticket.
_TICKET_COMPLETED = 0
_TICKET_FAILED_DRAINED = -1


class Registration(msgspec.Struct, frozen=True):
    key: BufferKey
    ptr: int
    length: int
    # GPU index, or -1 for page-locked host memory.
    device: int


class MooncakeRemoteBuffers(RemoteBuffers):
    def __init__(self, session_id: str, bases: Dict[BufferKey, int]):
        self.session_id = session_id
        # Mooncake addresses a peer write by its absolute target address.
        self.bases = bases


class MooncakeWrite(NamedTuple):
    """One write_all batch as the engine takes it: absolute addresses, each a
    1-D C-contiguous uint64 array."""

    session_id: str
    src: np.ndarray
    dst: np.ndarray
    lengths: np.ndarray
    # Ticket writes only: the decode process the write must reach, or "".
    expected_instance: str = ""


class MooncakeScatter(NamedTuple):
    """One submit_scatter_write as the engine takes it: per range a local
    region, a remote base, and its fragments' offsets and lengths."""

    session_id: str
    local_bases: List[int]
    local_capacities: List[int]
    remote_bases: List[int]
    remote_capacities: List[int]
    local_offsets: List[List[int]]
    remote_offsets: List[List[int]]
    lengths: List[List[int]]
    expected_instance: str = ""


class MooncakeHandle(Handle):
    def __init__(self, result: Result, ticket=None):
        self.result = result
        # A scatter write's ScatterTransferTicket; PENDING until it drains.
        self.ticket = ticket


def choose_send_ticket(engine, requested: Optional[bool]) -> Tuple[bool, str]:
    """Whether KV sends use scatter tickets, and why. Unless asked either way,
    only with the engine's array form: with per-range lists, converting them
    in the binding makes a ticketed send slower than a synchronous one."""
    if requested is False:
        return False, "SGLANG_MOONCAKE_SEND_TICKET=0"
    if not engine.supports_scatter_write:
        return False, "the engine has no submit_scatter_write over RDMA"
    if requested:
        return True, "SGLANG_MOONCAKE_SEND_TICKET=1"
    if engine.supports_scatter_write_arrays:
        return True, "the engine has submit_scatter_write_arrays"
    return False, (
        "the engine has no submit_scatter_write_arrays, and per-range lists "
        "make ticketed sends slower (SGLANG_MOONCAKE_SEND_TICKET=1 forces them)"
    )


def choose_slice_cap(engine, requested: Optional[int]) -> Tuple[int, str]:
    """Most Mooncake slices in flight to one decode rank (0 = no cap), and why.
    Unless set, a cap only on an engine whose posting thread pays per queued
    slice: the release with submit_scatter_write_arrays fixed that cost."""
    if requested is not None:
        return requested, f"SGLANG_MOONCAKE_MAX_SLICES_PER_PEER={requested}"
    if engine.supports_scatter_write_arrays:
        return 0, "the engine has submit_scatter_write_arrays"
    return 4096, (
        "the engine has no submit_scatter_write_arrays, and its posting thread "
        "slows each write by every slice queued on it"
    )


class MooncakeTransport(Transport):
    """Transport over the process-wide Mooncake engine (or its Ascend subclass).

    write() and write_all() block until batch_transfer_sync returns, then report
    DONE or FAILED; the binding's async batch status call (v0.3.13.post1) also
    blocks. A timeout can leave transfers running after FAILED, for T_err of
    about 5 s (ADR #44186). The protocol's worker threads supply concurrency.

    With send_ticket, write_all() and submit() start one scatter write and
    return at once; its handle is PENDING until the ticket drains, and FAILED
    means drained. Drop a PENDING handle only once it drained: the ticket's
    destructor waits for the DMA with the GIL held.
    """

    def __init__(self, *, engine, send_ticket: bool = False):
        # Shared with HiCache, the encoder and elastic EP: close() never destroys it.
        self._engine = engine
        self.send_ticket = send_ticket and engine.supports_scatter_write
        # Scatter writes as prepare_all's arrays, which the engine takes without
        # converting each element; else as per-range lists.
        self._scatter_arrays = self.send_ticket and engine.supports_scatter_write_arrays
        # (ptr, length) each key is registered with. Keys sharing a region share
        # one engine registration: double registration fails in the engine.
        self._registrations: Dict[BufferKey, Tuple[int, int]] = {}

    @property
    def session_id(self) -> str:
        return self._engine.get_session_id()

    def register(self, key: BufferKey, ptr: int, length: int, device: int) -> None:
        self.register_all(
            [Registration(key=key, ptr=ptr, length=length, device=device)]
        )

    def register_all(self, registrations: Sequence[Registration]) -> None:
        """Register in one batch_register call: Ascend's MemFabric merges
        overlapping 2 MiB aligned ranges only within one batch."""
        self.deregister(
            [
                r.key
                for r in registrations
                if self._registrations.get(r.key, (r.ptr, r.length))
                != (r.ptr, r.length)
            ]
        )
        registered_regions = set(self._registrations.values())
        new_regions = []
        for r in registrations:
            if r.length == 0:
                # Elided DSA index-K layers keep a 0-row buffer for alignment;
                # the engine rejects zero-length regions and nothing writes them.
                continue
            region = (r.ptr, r.length)
            if region not in registered_regions:
                registered_regions.add(region)
                new_regions.append(region)
            self._registrations[r.key] = region
        if new_regions:
            ptrs, lens = zip(*new_regions)
            self._engine.batch_register(list(ptrs), list(lens))

    def deregister(self, keys: Sequence[BufferKey]) -> None:
        """Unregister `keys`, preserving regions still held by other keys."""
        released_regions = {
            self._registrations.pop(key) for key in keys if key in self._registrations
        }
        unused_regions = released_regions - set(self._registrations.values())
        if unused_regions:
            self._engine.batch_deregister([ptr for ptr, _ in unused_regions])

    def import_registration(
        self, *, session_id: str, bases: Dict[BufferKey, int]
    ) -> MooncakeRemoteBuffers:
        """Import the current registration fields; the first write triggers
        the engine handshake with this session."""
        return MooncakeRemoteBuffers(session_id=session_id, bases=bases)

    def write(
        self,
        remote: MooncakeRemoteBuffers,
        src: BufferKey,
        dst: BufferKey,
        ranges: np.ndarray,
    ) -> MooncakeHandle:
        return self.write_all(remote, [Copy(src=src, dst=dst, ranges=ranges)])[0]

    def write_all(
        self, remote: MooncakeRemoteBuffers, copies: Sequence[Copy]
    ) -> List[MooncakeHandle]:
        """Copy all ranges in one blocking batch and return its result handle.
        An empty copy list returns no handles."""
        if not copies:
            return []
        if self.send_ticket:
            return [self.submit(self.prepare_scatter(remote=remote, copies=copies))]
        return self.write_prepared(self.prepare_all(remote, copies))

    def prepare_all(
        self, remote: MooncakeRemoteBuffers, copies: Sequence[Copy]
    ) -> MooncakeWrite:
        """The engine arguments of write_all(remote, copies), built without
        writing; copies must not be empty."""
        ranges = np.concatenate([c.ranges for c in copies])
        counts = [len(c.ranges) for c in copies]
        # uint64: XPU pointers can set bit 63.
        src_bases = np.array(
            [self._registrations[c.src][0] for c in copies], dtype=np.uint64
        )
        dst_bases = np.array([remote.bases[c.dst] for c in copies], dtype=np.uint64)
        return MooncakeWrite(
            remote.session_id,
            ranges[:, 0] + np.repeat(src_bases, counts),
            ranges[:, 1] + np.repeat(dst_bases, counts),
            np.ascontiguousarray(ranges[:, 2]),
        )

    def write_prepared(self, write: MooncakeWrite) -> List[MooncakeHandle]:
        """Write one batch from prepare_all, as write_all does."""
        ret = self._engine.batch_transfer_sync_arrays(
            write.session_id,
            write.src,
            write.dst,
            write.lengths,
            # Decode waits on every PD write, so all of them ride the foreground lane.
            TransferIntent.FOREGROUND,
        )
        if ret == 0:
            return [MooncakeHandle(Result(Status.DONE))]
        # A timeout can return -1 while the batch still accesses memory.
        return [
            MooncakeHandle(
                Result(Status.FAILED, reason=f"batch_transfer_sync returned {ret}")
            )
        ]

    def prepare_scatter(
        self, remote: MooncakeRemoteBuffers, copies: Sequence[Copy]
    ) -> Union[MooncakeWrite, MooncakeScatter]:
        """The submit() arguments of one scatter write: prepare_all's arrays,
        or one range per copy for an engine without the array form."""
        if self._scatter_arrays:
            return self.prepare_all(remote, copies)
        copies = [c for c in copies if len(c.ranges)]
        return MooncakeScatter(
            remote.session_id,
            local_bases=[self._registrations[c.src][0] for c in copies],
            local_capacities=[self._registrations[c.src][1] for c in copies],
            remote_bases=[remote.bases[c.dst] for c in copies],
            # Decode registers no buffer lengths; the engine still rejects a
            # write that no registered peer buffer covers.
            remote_capacities=[
                int((c.ranges[:, 1] + c.ranges[:, 2]).max()) for c in copies
            ],
            local_offsets=[c.ranges[:, 0].tolist() for c in copies],
            remote_offsets=[c.ranges[:, 1].tolist() for c in copies],
            lengths=[c.ranges[:, 2].tolist() for c in copies],
        )

    def prepare_raw(
        self, session_id: str, blocks: Sequence[Tuple[int, int, int]]
    ) -> Union[MooncakeWrite, MooncakeScatter]:
        """One scatter write of (src, dst, length) blocks by absolute address,
        all inside one region registered with the engine directly."""
        src, dst, lengths = (np.array(col, dtype=np.uint64) for col in zip(*blocks))
        if self._scatter_arrays:
            return MooncakeWrite(session_id, src, dst, lengths)
        base = int(src.min())
        return MooncakeScatter(
            session_id,
            local_bases=[base],
            local_capacities=[int((src + lengths).max()) - base],
            # Base 0: the offsets are the decode addresses themselves.
            remote_bases=[0],
            remote_capacities=[int((dst + lengths).max())],
            local_offsets=[(src - base).tolist()],
            remote_offsets=[dst.tolist()],
            lengths=[lengths.tolist()],
        )

    def submit(self, write: Union[MooncakeWrite, MooncakeScatter]) -> MooncakeHandle:
        if isinstance(write, MooncakeWrite):
            ticket = self._engine.submit_scatter_write_arrays(
                write.session_id,
                write.src,
                write.dst,
                write.lengths,
                expected_instance=write.expected_instance,
            )
            return MooncakeHandle(Result(Status.PENDING), ticket=ticket)
        ticket = self._engine.submit_scatter_write(
            write.session_id,
            local_bases=write.local_bases,
            local_capacities=write.local_capacities,
            remote_bases=write.remote_bases,
            remote_capacities=write.remote_capacities,
            local_offsets=write.local_offsets,
            remote_offsets=write.remote_offsets,
            lengths=write.lengths,
            expected_instance=write.expected_instance,
        )
        return MooncakeHandle(Result(Status.PENDING), ticket=ticket)

    def status(self, handle: MooncakeHandle) -> Result:
        return self.wait(handle, timeout_s=0)

    def wait(self, handle: MooncakeHandle, *, timeout_s: float) -> Result:
        """Drain a scatter write for up to timeout_s; other handles are final."""
        if handle.result.status is Status.PENDING:
            ret = int(handle.ticket.drain(int(timeout_s * 1000)))
            if ret == _TICKET_COMPLETED:
                handle.result = Result(Status.DONE)
            elif ret == _TICKET_FAILED_DRAINED:
                handle.result = Result(
                    Status.FAILED, reason="scatter write failed; drained"
                )
        return handle.result

    def open_peer(self, session_id: str) -> None:
        """Fetch a peer's segment metadata now: submit() fetches an unknown one
        over the network on the calling thread. On failure the first submit does."""
        self._engine.open_segment(session_id)

    def send_probe(self, session_id: str) -> int:
        """Lifts the engine's blacklist of a failed session when it answers."""
        return self._engine.send_probe(session_id)

    def fence_peer(self, session_id: str) -> int:
        """Retire the connections to a dead session: none of its writes can
        land here after, and ours to it end. -1 if the engine cannot fence."""
        return self._engine.fence_peer(session_id)

    def close(self) -> None:
        self.deregister(list(self._registrations))
