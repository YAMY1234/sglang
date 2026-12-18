import ctypes
import dataclasses
import struct
import threading
import time
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple, Union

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
    # Early-send: GPU event to synchronize before reading KV (optional).
    wait_event: Optional[object] = None
    # Must complete before reading asynchronously copied host indices.
    indices_event: Optional[object] = None
    # perf_counter() at enqueue when SGLANG_DISAGG_TRANSFER_TIME_STATS_INTERVAL > 0, else 0.
    enqueued_at: float = 0.0
    # With those stats: whether both events had already completed at enqueue.
    ready_at_enqueue: bool = False
    # SGLANG_PD_MAMBA_STATE_LAST: a state-only job for this decode session's STATE_DST.
    state_session: Optional[str] = None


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
    from sglang.srt.environ import envs

    if envs.SGLANG_DISAGG_TRANSFER_WORKER_STREAM.get():
        import torch

        # The current stream is thread-local; without this it is the legacy default stream.
        torch.cuda.set_stream(torch.cuda.Stream())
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



def wait_cuda(work) -> None:
    """Wait for a CUDA event or stream on a transfer worker thread; with
    SGLANG_DISAGG_TRANSFER_POLL_WAIT_US > 0, poll instead of spinning in synchronize()."""
    from sglang.srt.environ import envs

    us = envs.SGLANG_DISAGG_TRANSFER_POLL_WAIT_US.get()
    if us <= 0:
        work.synchronize()
        return
    while not work.query():
        time.sleep(us * 1e-6)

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
        dst_aux_ptr = kv_args.aux_data_ptrs[buffer_index]
        item_len = kv_args.aux_item_lens[buffer_index]
        dst_addr = dst_aux_ptr + item_len * aux_index
        buffer = (ctypes.c_byte * len(data)).from_address(dst_addr)
        buffer[:] = data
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
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty.copy(), empty.copy()
    if src.size != dst.size:
        raise ValueError(
            "contiguous_runs requires equal-length src/dst index arrays, "
            f"got {src.size} and {dst.size}"
        )
    brk = np.flatnonzero((np.diff(src) != 1) | (np.diff(dst) != 1)) + 1
    starts = np.concatenate(([0], brk))
    lengths = np.diff(np.concatenate((starts, [src.size])))
    return src[starts], dst[starts], lengths


def transfer_blocks_from_runs(
    src_ptr: int, dst_ptr: int, token_item_len: int, runs
) -> List[Tuple[int, int, int]]:
    """(src address, dst address, bytes) per run, as group_concurrent_contiguous's
    callers build them."""
    src_starts, dst_starts, lengths = runs
    return list(
        zip(
            (src_ptr + src_starts * token_item_len).tolist(),
            (dst_ptr + dst_starts * token_item_len).tolist(),
            (lengths * token_item_len).tolist(),
        )
    )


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
    """Rows to copy for one decode DCP rank.

    The target lands on owner rows (``loc // dcp_size``, physical page). The
    draft lands on raw widened rows (virtual page) unless the decode's draft
    pool is DCP-collapsed too (``draft_rows_collapsed``, an MLA draft), in
    which case it takes the target mapping.
    """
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
    draft_offsets = np.arange(num_kv_tokens, dtype=np.int64)
    draft_local = src_page_offset * physical_page_size + draft_offsets
    draft_src, draft_dst = rows(draft_offsets, virtual_page_size, draft_local)
    return DCPTokenTransferPlan(target_src, target_dst, draft_src, draft_dst)


def build_dcp_chunk_rows(
    src_page_indices: npt.NDArray[np.int32],
    dst_page_indices: npt.NDArray[np.int32],
    *,
    physical_page_size: int,
    dcp_size: int,
    dcp_ranks: Sequence[int],
    src_page_offset: int = 0,
    decode_prefix_len: int = 0,
    num_kv_tokens: Optional[int] = None,
) -> Tuple[
    npt.NDArray[np.int64], npt.NDArray[np.int64], Dict[int, Tuple[int, int]]
]:
    """Target rows of one transfer chunk for several decode DCP ranks.

    Concatenates each rank's ``build_dcp_token_transfer_plan`` target source
    and destination rows (in ``dcp_ranks`` order) and returns each rank's
    ``[start, end)`` span in them, so one gather can pack the chunk for all
    ranks.
    """
    src_parts, dst_parts = [], []
    spans: Dict[int, Tuple[int, int]] = {}
    start = 0
    for rank in dcp_ranks:
        plan = build_dcp_token_transfer_plan(
            src_page_indices,
            dst_page_indices,
            physical_page_size=physical_page_size,
            dcp_size=dcp_size,
            dcp_rank=rank,
            src_page_offset=src_page_offset,
            decode_prefix_len=decode_prefix_len,
            num_kv_tokens=num_kv_tokens,
            # Only the target rows are used; this skips the replicated draft rows.
            draft_rows_collapsed=True,
        )
        src_parts.append(plan.target_src_token_indices)
        dst_parts.append(plan.target_dst_token_indices)
        spans[rank] = (start, start + plan.target_src_token_indices.size)
        start = spans[rank][1]
    empty = np.empty((0,), dtype=np.int64)
    return (
        np.concatenate(src_parts) if src_parts else empty,
        np.concatenate(dst_parts) if dst_parts else empty.copy(),
        spans,
    )


def build_dcp_chunk_src_rows(
    src_page_indices: npt.NDArray[np.int32],
    dst_page_indices: npt.NDArray[np.int32],
    **kwargs,
) -> Tuple[npt.NDArray[np.int64], Dict[int, Tuple[int, int]]]:
    """Source rows of ``build_dcp_chunk_rows`` and each rank's span in them."""
    rows, _, spans = build_dcp_chunk_rows(src_page_indices, dst_page_indices, **kwargs)
    return rows, spans


def paged_pack_rows(
    dst_rows: npt.NDArray[np.int64],
    spans: Dict[int, Tuple[int, int]],
    page_rows: int,
) -> Tuple[npt.NDArray[np.int64], Dict[int, int], int]:
    """Lay packed rows out in their destination's pages.

    Each destination page a rank's rows touch gets one packed page, in row
    order, and each row keeps its slot. Returns every row's packed row, each
    rank's first packed page and the number of packed pages, so that pages
    consecutive on a destination move as one block (``paged_transfer_blocks``).
    """
    dst_rows = np.asarray(dst_rows, dtype=np.int64)
    if dst_rows.size == 0:
        return dst_rows.copy(), {rank: 0 for rank in spans}, 0
    pages = dst_rows // page_rows
    new_page = np.empty(dst_rows.size, dtype=bool)
    new_page[0] = True
    np.not_equal(pages[1:], pages[:-1], out=new_page[1:])
    # Ranks are different buffers, so each starts its own packed page.
    starts = [start for start, end in spans.values() if end > start]
    new_page[starts] = True
    packed_pages = np.cumsum(new_page) - 1
    first_pages = {
        rank: int(packed_pages[start]) if end > start else 0
        for rank, (start, end) in spans.items()
    }
    return (
        packed_pages * page_rows + dst_rows % page_rows,
        first_pages,
        int(packed_pages[-1]) + 1,
    )


def paged_transfer_blocks(
    dst_rows: npt.NDArray[np.int64],
    first_packed_page: int,
    entries: Sequence[Tuple[int, int]],
    *,
    page_rows: int,
    page_nbytes: int,
    pieces: Sequence[Tuple[int, int]],
) -> List[List[Tuple[int, int, int]]]:
    """Transfer blocks for one rank's rows packed by ``paged_pack_rows``.

    ``entries`` holds (packed base, destination base) per buffer and ``pieces``
    (offset in the page, bytes per row) per piece of a row. A run of whole
    pages consecutive on the destination is one block; a partial page is one
    block per piece. A page's rows must be consecutive slots.
    """
    dst_rows = np.asarray(dst_rows, dtype=np.int64)
    if dst_rows.size == 0:
        return [[] for _ in entries]
    pages = dst_rows // page_rows
    page_change = pages[1:] != pages[:-1]
    if np.any(~page_change & (np.diff(dst_rows) != 1)):
        raise ValueError("Paged transfer requires consecutive slots within a page")
    starts = np.concatenate(([0], np.flatnonzero(page_change) + 1))
    counts = np.diff(np.append(starts, dst_rows.size))
    dst_pages = pages[starts]
    slots = dst_rows[starts] % page_rows
    packed_pages = first_packed_page + np.arange(starts.size, dtype=np.int64)

    whole = np.flatnonzero(counts == page_rows)
    run_firsts = np.empty((0,), dtype=np.int64)
    run_pages = run_firsts
    if whole.size:
        breaks = np.flatnonzero(
            (np.diff(whole) != 1) | (np.diff(dst_pages[whole]) != 1)
        )
        run_firsts = whole[np.concatenate(([0], breaks + 1))]
        run_pages = np.diff(np.append(np.concatenate(([0], breaks + 1)), whole.size))
    partial = np.flatnonzero(counts != page_rows)

    blocks = []
    for packed_base, dst_base in entries:
        entry_blocks = list(
            zip(
                (packed_base + packed_pages[run_firsts] * page_nbytes).tolist(),
                (dst_base + dst_pages[run_firsts] * page_nbytes).tolist(),
                (run_pages * page_nbytes).tolist(),
            )
        )
        for i in partial.tolist():
            for offset, row_nbytes in pieces:
                at = offset + int(slots[i]) * row_nbytes
                entry_blocks.append(
                    (
                        packed_base + int(packed_pages[i]) * page_nbytes + at,
                        dst_base + int(dst_pages[i]) * page_nbytes + at,
                        int(counts[i]) * row_nbytes,
                    )
                )
        blocks.append(entry_blocks)
    return blocks


def row_transfer_blocks(
    src_rows: npt.NDArray[np.int64],
    dst_rows: npt.NDArray[np.int64],
    entries: Sequence[Tuple[int, int, int]],
) -> List[List[Tuple[int, int, int]]]:
    """Transfer blocks moving source row ``src_rows[i]`` to destination row
    ``dst_rows[i]`` of each entry.

    ``entries`` holds (source base, destination base, row bytes). Each entry
    gets one (src, dst, length) block per run of rows consecutive on both
    sides; packed sources are consecutive, so that is one block per
    destination page or less.
    """
    src_rows = np.asarray(src_rows, dtype=np.int64)
    dst_rows = np.asarray(dst_rows, dtype=np.int64)
    if src_rows.size != dst_rows.size:
        raise ValueError(
            "row_transfer_blocks requires equal-length src/dst rows, "
            f"got {src_rows.size} and {dst_rows.size}"
        )
    if dst_rows.size == 0:
        return [[] for _ in entries]
    run_starts = np.flatnonzero((np.diff(src_rows) != 1) | (np.diff(dst_rows) != 1)) + 1
    run_starts = np.concatenate((np.zeros(1, dtype=np.int64), run_starts))
    run_lens = np.diff(np.append(run_starts, dst_rows.size))
    src_runs = src_rows[run_starts]
    dst_runs = dst_rows[run_starts]
    blocks = []
    for src_base, dst_base, width in entries:
        width = int(width)
        blocks.append(
            list(
                zip(
                    (int(src_base) + src_runs * width).tolist(),
                    (int(dst_base) + dst_runs * width).tolist(),
                    (run_lens * width).tolist(),
                )
            )
        )
    return blocks
