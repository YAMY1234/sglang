import contextlib
import ctypes
import dataclasses
import heapq
import itertools
import struct
import threading
import time
from collections import deque
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    Hashable,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
)

import numpy as np
import numpy.typing as npt

from sglang.srt.observability.trace import (
    TraceNullContext,
    TraceReqContext,
)


@dataclasses.dataclass
class TransferKVChunk:
    """Work unit for KV cache transfer from prefill to decode."""

    room: int
    prefill_kv_indices: npt.NDArray[np.int32]
    index_slice: slice
    is_last_chunk: bool
    prefill_aux_index: Optional[int]
    state_indices: Optional[List]
    num_kv_tokens: Optional[int] = None
    trace_ctx: Union[TraceReqContext, TraceNullContext] = dataclasses.field(
        default_factory=TraceNullContext
    )
    # Set when the staging worker first counts this chunk toward the per-room
    # outstanding count; stays set across re-enqueue on a watermark defer.
    staging_counted: bool = False
    # GPU event to synchronize before reading KV a forward may still write (optional).
    wait_event: Optional[object] = None
    # Must complete before reading asynchronously copied host indices.
    indices_event: Optional[object] = None
    # The room's send record this chunk was counted in when queued (a
    # `SendRecord`); the worker reports the chunk finished to it only.
    send_record: Optional[object] = None
    # Where a chunk handed back half sent continues (Mooncake send tickets).
    resume: Optional[object] = None


def bind_thread_to_device(gpu_id: int) -> None:
    """Make ``gpu_id`` the calling thread's current device.

    New threads default to device 0; binding keeps a transfer worker's device
    calls on this rank's GPU instead of opening a context on device 0.
    """
    from sglang.srt.platforms import current_platform

    try:
        current_platform.set_device(current_platform.get_device(gpu_id))
    except NotImplementedError:
        pass


def run_on_device(gpu_id: int, fn, *args) -> None:
    """Thread target: bind the thread to ``gpu_id``, then run ``fn(*args)``."""
    bind_thread_to_device(gpu_id)
    fn(*args)


def pack_list_of_buffers(buffers: List[bytes]) -> bytes:
    if not buffers:
        return b""
    n = len(buffers)
    header = struct.pack(f"<{n + 1}I", n, *(len(b) for b in buffers))
    return header + b"".join(buffers)


def unpack_list_of_buffers(buf: bytes) -> List[bytes]:
    if buf == b"":
        return []
    (n,) = struct.unpack("<I", buf[:4])
    lens = struct.unpack(f"<{n}I", buf[4 : 4 + 4 * n])
    out = []
    offset = 4 + 4 * n
    for length in lens:
        out.append(buf[offset : offset + length])
        offset += length
    return out


def pack_int_lists(lists, fmt: str) -> bytes:
    return pack_list_of_buffers([struct.pack(f"<{len(a)}{fmt}", *a) for a in lists])


def unpack_int_lists(buf: bytes, fmt: str) -> List[List[int]]:
    width = struct.calcsize(fmt)
    return [
        list(struct.unpack(f"<{len(b) // width}{fmt}", b))
        for b in unpack_list_of_buffers(buf)
    ]


class FastQueue:
    def __init__(self):
        self._buf = deque()
        self._cond = threading.Condition()

    def put(self, item):
        with self._cond:
            self._buf.append(item)
            # wake up a thread of wait()
            self._cond.notify()

    def get(self):
        with self._cond:
            # if queue is empty  ,block until is notified()
            while not self._buf:
                self._cond.wait()
            return self._buf.popleft()


class _RoomSends:
    """A room's queued chunks as (put order, chunk); busy while a worker holds one."""

    __slots__ = ("target", "chunks", "busy")

    def __init__(self, target: Hashable) -> None:
        self.target = target
        self.chunks: Deque[Tuple[int, Any]] = deque()
        self.busy = False


class TransferScheduler:
    """Hands queued chunks (items with a ``room``) to a pool of transfer workers.

    A room's chunks go out one at a time, in put order. At most
    ``max_inflight_per_target`` rooms of one target are held by workers at once,
    so a target whose sends hang ties up at most that many workers. Within a
    target the oldest queued chunk goes first; targets take turns.
    """

    def __init__(
        self,
        *,
        max_inflight_per_target: int,
        target_of: Callable[[Any], Hashable],
    ):
        self._max_inflight = max_inflight_per_target
        # Called for a room's first chunk, when nothing of it is queued or held.
        self._target_of = target_of
        self._cond = threading.Condition()
        self._put_order = itertools.count()
        self._rooms: Dict[int, _RoomSends] = {}
        # Per target, a heap of (put order of the head chunk, room) of the rooms
        # with a queued chunk and none held.
        self._ready: Dict[Hashable, List[Tuple[int, int]]] = {}
        self._inflight: Dict[Hashable, int] = {}
        # Chunks done without requeue, per target with a room queued or held;
        # a target's entry goes once it has neither, so its count restarts.
        self._completed: Dict[Hashable, int] = {}
        # Targets with a ready room and under the cap, each listed once.
        self._servable: Deque[Hashable] = deque()
        self._closed = False

    def put(self, chunk) -> None:
        with self._cond:
            room = self._rooms.get(chunk.room)
            if room is None:
                room = self._rooms[chunk.room] = _RoomSends(self._target_of(chunk))
            room.chunks.append((next(self._put_order), chunk))
            if not room.busy and len(room.chunks) == 1:
                self._make_ready(chunk.room, room)

    def get(self):
        """Block for the next chunk; None once closed with nothing to hand out."""
        with self._cond:
            while not self._servable:
                if self._closed:
                    return None
                self._cond.wait()
            target = self._servable.popleft()
            ready = self._ready[target]
            _, room_id = heapq.heappop(ready)
            room = self._rooms[room_id]
            room.busy = True
            inflight = self._inflight.get(target, 0) + 1
            self._inflight[target] = inflight
            if not ready:
                del self._ready[target]
            elif inflight < self._max_inflight:
                self._servable.append(target)
            if self._servable:
                self._cond.notify()
            return room.chunks.popleft()[1]

    def done(self, chunk, *, requeue: bool = False) -> None:
        """Release a chunk taken by get(). With requeue, put it back at the head
        of its room, behind every chunk now queued for its target."""
        with self._cond:
            room = self._rooms[chunk.room]
            room.busy = False
            if requeue:
                room.chunks.appendleft((next(self._put_order), chunk))
            else:
                self._completed[room.target] += 1
            target = room.target
            inflight = self._inflight.pop(target) - 1
            if inflight:
                self._inflight[target] = inflight
            if inflight == self._max_inflight - 1 and target in self._ready:
                self._servable.append(target)
                self._cond.notify()
            # After close, handing a retried chunk out again would keep its
            # worker alive; the room stays parked instead.
            if room.chunks and not (requeue and self._closed):
                self._make_ready(chunk.room, room)
            elif not room.chunks:
                del self._rooms[chunk.room]
            if target not in self._inflight and target not in self._ready:
                del self._completed[target]

    def target_counts(self) -> Dict[Hashable, Tuple[int, int]]:
        """(rooms held by workers, chunks done without requeue) of each target
        with a room queued or held."""
        with self._cond:
            return {
                target: (self._inflight.get(target, 0), completed)
                for target, completed in self._completed.items()
            }

    def close(self) -> None:
        """Wake every worker: get() returns None once nothing is left to hand out."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def _make_ready(self, room_id: int, room: _RoomSends) -> None:
        ready = self._ready.setdefault(room.target, [])
        heapq.heappush(ready, (room.chunks[0][0], room_id))
        self._completed.setdefault(room.target, 0)
        if self._inflight.get(room.target, 0) < self._max_inflight:
            if len(ready) == 1:
                self._servable.append(room.target)
            self._cond.notify()


class PeerSliceBudget:
    """Caps the transfer-engine slices in flight to each peer.

    The engine splits a block into slices of at most ``slice_size`` bytes, and
    Mooncake's RDMA worker walks every slice queued for a peer each time it
    posts, so a deep queue slows every write to that peer. A write waits until
    its slices fit, behind the writes already waiting for its peer; one larger
    than the cap goes once its peer has nothing in flight. Peers never wait for
    each other.
    """

    def __init__(
        self,
        max_slices_per_peer: int,
        slice_size: int,
        *,
        peer_failed: Callable[[Hashable], bool],
    ):
        self._max_slices = max_slices_per_peer
        self._slice_size = slice_size
        # A waiting write gives up once its peer failed, as its send would.
        self._peer_failed = peer_failed
        self._lock = threading.Lock()
        self._inflight: Dict[Hashable, int] = {}
        # Per peer, a condition for each waiting write, in arrival order.
        self._waiting: Dict[Hashable, Deque[threading.Condition]] = {}
        # Writes that waited, their waits in seconds, and the most slices in
        # flight to one peer, since start.
        self.waits = 0
        self.wait_seconds = 0.0
        self.peak_slices = 0

    def slices(self, lengths: Iterable[npt.ArrayLike]) -> int:
        size = self._slice_size
        return sum(
            int(((np.asarray(block_lens, dtype=np.uint64) + (size - 1)) // size).sum())
            for block_lens in lengths
        )

    @contextlib.contextmanager
    def hold(self, peer: Hashable, slices: int) -> Iterator[bool]:
        """Count ``slices`` against ``peer`` inside the block. Yields False,
        holding nothing, if the peer failed while the write waited."""
        if not self._acquire(peer, slices):
            yield False
            return
        try:
            yield True
        finally:
            self.release(peer, slices)

    def try_acquire(self, peer: Hashable, slices: int) -> bool:
        """Count ``slices`` against ``peer`` if they fit now, without waiting;
        the caller queues the write otherwise and retries after a release."""
        with self._lock:
            if peer in self._waiting or not self._fits(peer, slices):
                return False
            self._add(peer, slices)
            return True

    def release(self, peer: Hashable, slices: int) -> None:
        with self._lock:
            # A write of no slices may find no entry for its peer.
            inflight = self._inflight.pop(peer, 0) - slices
            if inflight:
                self._inflight[peer] = inflight
            if peer in self._waiting:
                self._waiting[peer][0].notify()

    def note_wait(self, seconds: float) -> None:
        """Count a write queued outside this budget until its slices fit."""
        with self._lock:
            self.waits += 1
            self.wait_seconds += seconds

    def _fits(self, peer: Hashable, slices: int) -> bool:
        inflight = self._inflight.get(peer, 0)
        return not inflight or inflight + slices <= self._max_slices

    def _acquire(self, peer: Hashable, slices: int) -> bool:
        with self._lock:
            waiting = self._waiting.get(peer)
            admitted = waiting is None and self._fits(peer, slices)
            if not admitted:
                if waiting is None:
                    waiting = self._waiting[peer] = deque()
                turn = threading.Condition(self._lock)
                waiting.append(turn)
                start = time.perf_counter()
                while True:
                    if waiting[0] is turn:
                        if self._peer_failed(peer):
                            break
                        if self._fits(peer, slices):
                            admitted = True
                            break
                    turn.wait()
                waiting.popleft()
                if waiting:
                    waiting[0].notify()
                else:
                    del self._waiting[peer]
                self.waits += 1
                self.wait_seconds += time.perf_counter() - start
            if admitted:
                self._add(peer, slices)
            return admitted

    def _add(self, peer: Hashable, slices: int) -> None:
        inflight = self._inflight[peer] = self._inflight.get(peer, 0) + slices
        self.peak_slices = max(self.peak_slices, inflight)


class AuxDataCodec:
    """Handles serialization and deserialization of auxiliary data buffers."""

    @staticmethod
    def serialize_data_from_buffer(src_addr, data_length):
        """Serialize data from memory buffer to bytes."""
        buffer = (ctypes.c_byte * data_length).from_address(src_addr)
        return bytes(buffer)

    @staticmethod
    def deserialize_data_to_buffer(kv_args, buffer_index, aux_index, data):
        """Deserialize bytes into target memory buffer."""
        if not (0 <= buffer_index < len(kv_args.aux_data_ptrs)):
            raise ValueError(
                f"Metadata buffer index {buffer_index} out of range for "
                f"{len(kv_args.aux_data_ptrs)} local buffers: the peer has "
                "a different metadata buffer layout."
            )
        dst_aux_ptr = kv_args.aux_data_ptrs[buffer_index]
        item_len = kv_args.aux_item_lens[buffer_index]
        if len(data) > item_len:
            raise ValueError(
                f"Metadata item of {len(data)} bytes does not fit buffer "
                f"{buffer_index}, whose items are {item_len} bytes: the peer has "
                "a different metadata buffer layout."
            )
        dst_addr = dst_aux_ptr + item_len * aux_index
        buffer = (ctypes.c_byte * len(data)).from_address(dst_addr)
        # One memcpy through the buffer protocol. Assigning a ctypes slice converts every
        # byte to a Python int while holding the GIL (~14 ms per MiB), which stalls the
        # scheduler thread of the receiving decode rank.
        memoryview(buffer).cast("B")[:] = data
        return


def group_concurrent_contiguous(
    src_indices: npt.NDArray[np.int32], dst_indices: npt.NDArray[np.int32]
) -> Tuple[List[npt.NDArray[np.int32]], List[npt.NDArray[np.int32]]]:
    """Vectorised NumPy implementation."""
    # src/dst indices are transferred pairwise, so an empty side means there is
    # nothing to transfer. Guarding both sides (not just src) avoids a cryptic
    # NumPy broadcast error from np.diff() below when only one side is empty, e.g.
    # a non-empty prefill DSA/SWA state list paired with an empty decode registration.
    if src_indices.size == 0 or dst_indices.size == 0:
        return [], []

    if src_indices.size != dst_indices.size:
        raise ValueError(
            "group_concurrent_contiguous requires equal-length src/dst index arrays, "
            f"got {src_indices.size} and {dst_indices.size}"
        )

    brk = np.where((np.diff(src_indices) != 1) | (np.diff(dst_indices) != 1))[0] + 1
    src_groups = np.split(src_indices, brk)
    dst_groups = np.split(dst_indices, brk)

    src_groups = [g.tolist() for g in src_groups]
    dst_groups = [g.tolist() for g in dst_groups]

    return src_groups, dst_groups


def contiguous_runs(
    src_indices: npt.NDArray[np.integer], dst_indices: npt.NDArray[np.integer]
) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The runs of group_concurrent_contiguous as (src starts, dst starts,
    lengths) arrays, without one Python list per run."""
    src = np.asarray(src_indices, dtype=np.int64)
    dst = np.asarray(dst_indices, dtype=np.int64)
    if src.size == 0 or dst.size == 0:
        return (np.empty((0,), dtype=np.int64),) * 3
    if src.size != dst.size:
        raise ValueError(
            "contiguous_runs requires equal-length src/dst index arrays, "
            f"got {src.size} and {dst.size}"
        )
    brk = np.flatnonzero((np.diff(src) != 1) | (np.diff(dst) != 1)) + 1
    starts = np.concatenate(([0], brk))
    lengths = np.diff(np.concatenate((starts, [src.size])))
    return src[starts], dst[starts], lengths


def contiguous_units(
    src_indices: npt.NDArray[np.integer], dst_indices: npt.NDArray[np.integer]
) -> npt.NDArray[np.uint64]:
    """Rows of (src start, dst start, length), without one Python list per run."""
    src_starts, dst_starts, lengths = contiguous_runs(src_indices, dst_indices)
    units = np.empty((lengths.size, 3), dtype=np.uint64)
    units[:, 0] = src_starts
    units[:, 1] = dst_starts
    units[:, 2] = lengths
    return units


def staging_ranges_from_kv(
    page_indices: npt.NDArray[np.integer],
    *,
    page_size: int,
    src_token_bytes: int,
    src_head_offset: int,
    run_bytes: int,
) -> npt.NDArray[np.uint64]:
    """(src offset, dst offset, length) rows copying a head slice of one paged
    KV layer into the layout the staging gather packs, [token, head, head_dim]."""
    slots = (
        np.asarray(page_indices, dtype=np.int64)[:, None] * page_size
        + np.arange(page_size)
    ).reshape(-1)
    if run_bytes == src_token_bytes:
        # Whole tokens: consecutive pages make one run.
        return contiguous_units(slots, np.arange(slots.size)) * np.uint64(run_bytes)
    rows = np.empty((slots.size, 3), dtype=np.uint64)
    rows[:, 0] = slots * src_token_bytes + src_head_offset
    rows[:, 1] = np.arange(slots.size) * run_bytes
    rows[:, 2] = run_bytes
    return rows


@dataclasses.dataclass(frozen=True)
class DCPTokenTransferPlan:
    target_src_token_indices: npt.NDArray[np.int64]
    target_dst_token_indices: npt.NDArray[np.int64]
    draft_src_token_indices: npt.NDArray[np.int64]
    draft_dst_token_indices: npt.NDArray[np.int64]

    def empty(self) -> bool:
        return (
            self.target_src_token_indices.size == 0
            and self.draft_src_token_indices.size == 0
        )


def build_dcp_token_transfer_plan(
    src_page_indices: npt.NDArray[np.int32],
    dst_page_indices: npt.NDArray[np.int32],
    *,
    physical_page_size: int,
    dcp_size: int,
    dcp_rank: int,
    src_page_offset: int = 0,
    decode_prefix_len: int = 0,
    num_kv_tokens: Optional[int] = None,
    draft_rows_collapsed: bool = False,
) -> DCPTokenTransferPlan:
    src_pages = np.asarray(src_page_indices, dtype=np.int64)
    dst_pages = np.asarray(dst_page_indices, dtype=np.int64)
    virtual_page_size = physical_page_size * dcp_size
    if decode_prefix_len % virtual_page_size != 0:
        raise ValueError(
            "PD DCP transfer requires decode_prefix_len to align to the virtual "
            f"DCP page size ({virtual_page_size}), got {decode_prefix_len}"
        )
    if num_kv_tokens is None:
        num_kv_tokens = src_pages.size * physical_page_size
    if num_kv_tokens == 0:
        empty = np.empty((0,), dtype=np.int64)
        return DCPTokenTransferPlan(empty, empty.copy(), empty.copy(), empty.copy())

    def rows(offsets, dst_page_size, dst_local):
        return (
            src_pages[offsets // physical_page_size] * physical_page_size
            + offsets % physical_page_size,
            dst_pages[dst_local // dst_page_size] * dst_page_size
            + dst_local % dst_page_size,
        )

    draft_offsets = np.arange(num_kv_tokens, dtype=np.int64)
    draft_local = src_page_offset * physical_page_size + draft_offsets
    chunk_start = decode_prefix_len + src_page_offset * physical_page_size
    target_offsets = np.arange(
        (dcp_rank - chunk_start) % dcp_size,
        num_kv_tokens,
        dcp_size,
        dtype=np.int64,
    )
    target_local = (src_page_offset * physical_page_size + target_offsets) // dcp_size
    target_src, target_dst = rows(target_offsets, physical_page_size, target_local)
    if draft_rows_collapsed:
        return DCPTokenTransferPlan(
            target_src, target_dst, target_src.copy(), target_dst.copy()
        )
    draft_src, draft_dst = rows(draft_offsets, virtual_page_size, draft_local)
    return DCPTokenTransferPlan(target_src, target_dst, draft_src, draft_dst)


def dcp_pack_windows(
    src_page_offset: int,
    num_kv_tokens: int,
    *,
    page_size: int,
    max_tokens: Optional[int],
) -> List[Tuple[slice, int, int]]:
    """Split a chunk's KV into windows of max_tokens (page aligned) from its
    first token; None means one window. Each window is its slice of the
    chunk's pages, its src_page_offset, and its num_kv_tokens."""
    if max_tokens is None or num_kv_tokens <= max_tokens:
        return [(slice(None), src_page_offset, num_kv_tokens)]
    windows = []
    for start in range(0, num_kv_tokens, max_tokens):
        first_page = start // page_size
        num_tokens = min(max_tokens, num_kv_tokens - start)
        end_page = first_page + -(-num_tokens // page_size)
        windows.append(
            (slice(first_page, end_page), src_page_offset + first_page, num_tokens)
        )
    return windows
