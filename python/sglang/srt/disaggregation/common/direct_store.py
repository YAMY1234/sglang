"""Direct store (opt-in, SGLANG_DISAGG_DIRECT_STORE): the prefill writer copies
each KV page straight into the decode worker's KV pool over the NVLink fabric.

Decode exports the FABRIC handles behind its KV buffers once, in its
registration message. Prefill imports and maps them, translates the decode page
addresses it already computes (the same math as ``send_kvcache_slice``) into its
own mapping, and copies with one CTA-capped kernel launch for all decode ranks
of a send; the kernel computes page addresses from the page lists. Decode needs
no staging ring, watermark or scatter: the bytes land where the per-token RDMA
path would put them, so decode treats the room like any non-staged one.

The mapping stays valid because the KV pool is fixed once registered with the
transfer engine; the RDMA path relies on the same invariant.
"""

from __future__ import annotations

import logging
import struct
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Probe step over a pool: the smallest physical granularity VMM pools use.
PROBE_BYTES = 2 << 20
FABRIC_HANDLE_BYTES = 64
_ALLOC_HEADER = struct.Struct("<QQ")  # decode VA of the allocation, its size
_PAYLOAD_HEADER = struct.Struct("<II")  # format version, allocation count
PAYLOAD_VERSION = 1


# ---------------------------------------------------------------------------
# Payload codec (pure; CPU-testable)
# ---------------------------------------------------------------------------


def encode_payload(allocs: Sequence[Tuple[int, int, bytes]]) -> bytes:
    """(decode va, size, 64-byte fabric handle) per allocation -> bytes."""
    out = [_PAYLOAD_HEADER.pack(PAYLOAD_VERSION, len(allocs))]
    for va, size, blob in allocs:
        if len(blob) != FABRIC_HANDLE_BYTES:
            raise ValueError(f"fabric handle of {len(blob)} bytes")
        if size <= 0:
            raise ValueError(f"allocation 0x{va:x} has size {size}")
        out.append(_ALLOC_HEADER.pack(va, size))
        out.append(bytes(blob))
    return b"".join(out)


def decode_payload(payload: bytes) -> List[Tuple[int, int, bytes]]:
    version, count = _PAYLOAD_HEADER.unpack_from(payload, 0)
    if version != PAYLOAD_VERSION:
        raise ValueError(f"direct store payload version {version}")
    pos = _PAYLOAD_HEADER.size
    allocs = []
    for _ in range(count):
        va, size = _ALLOC_HEADER.unpack_from(payload, pos)
        pos += _ALLOC_HEADER.size
        blob = payload[pos : pos + FABRIC_HANDLE_BYTES]
        if len(blob) != FABRIC_HANDLE_BYTES:
            raise ValueError("direct store payload truncated")
        pos += FABRIC_HANDLE_BYTES
        allocs.append((va, size, blob))
    if pos != len(payload):
        raise ValueError("direct store payload: trailing bytes")
    return allocs


class AddressTranslator:
    """Maps decode addresses inside the imported allocations to local ones."""

    def __init__(self, ranges: Sequence[Tuple[int, int, int]]):
        """ranges: (decode base, size, local base)."""
        order = sorted(ranges)
        self._bases = np.asarray([r[0] for r in order], dtype=np.int64)
        self._ends = np.asarray([r[0] + r[1] for r in order], dtype=np.int64)
        self._local = np.asarray([r[2] for r in order], dtype=np.int64)
        if len(order) > 1 and np.any(self._bases[1:] < self._ends[:-1]):
            raise ValueError("direct store: overlapping decode allocations")

    def translate_range(self, start: int, end: int) -> Optional[int]:
        """Local address of ``start`` when [start, end) lies inside one
        imported allocation, else None."""
        i = int(np.searchsorted(self._bases, start, side="right")) - 1
        if i < 0 or end > int(self._ends[i]):
            return None
        return int(self._local[i]) + start - int(self._bases[i])


# ---------------------------------------------------------------------------
# Page plan (pure; CPU-testable)
# ---------------------------------------------------------------------------


@dataclass
class SegmentPlan:
    """A send as the page-list kernel takes it: per entry pair one segment row
    (src base, dst base, src item bytes, dst item bytes, src row stride, dst row
    stride, row bytes; bases at the head slice, dst a decode address until
    localized) over the same prefill / decode page lists."""

    segs: np.ndarray  # int64 [entries, 7]
    prefill_pages: np.ndarray  # int64
    decode_pages: np.ndarray  # int64
    rows: int

    def total_bytes(self) -> int:
        return int(self.segs[:, 6].sum()) * self.rows * int(self.prefill_pages.size)


def build_segment_plan(
    *,
    src_ptrs: Sequence[int],
    src_item_lens: Sequence[int],
    dst_ptrs: Sequence[int],
    dst_item_lens: Sequence[int],
    entry_pairs: Sequence[Tuple[int, int]],
    prefill_pages: np.ndarray,
    decode_pages: np.ndarray,
    page_size: int,
    src_heads_per_rank: int,
    dst_heads_per_rank: int,
    src_head_start: int,
    dst_head_start: int,
    num_heads: int,
) -> Optional[SegmentPlan]:
    """Fragments of ``send_kvcache_slice`` grouped per (entry pair, page).

    Per entry the head byte size is derived from the decode item length the
    same way the slice path does; an entry whose prefill row does not hold
    ``src_heads_per_rank`` such heads returns None (caller falls back).
    """
    prefill_pages = np.asarray(prefill_pages, dtype=np.int64).reshape(-1)
    decode_pages = np.asarray(decode_pages, dtype=np.int64).reshape(-1)
    if prefill_pages.size != decode_pages.size:
        return None
    segs = []
    for s, d in entry_pairs:
        s_item = int(src_item_lens[s])
        d_item = int(dst_item_lens[d])
        if s_item % page_size or d_item % page_size:
            return None
        s_tok = s_item // page_size
        d_tok = d_item // page_size
        if d_tok % dst_heads_per_rank:
            return None
        head_bytes = d_tok // dst_heads_per_rank
        if head_bytes * src_heads_per_rank != s_tok:
            return None
        segs.append(
            (
                int(src_ptrs[s]) + src_head_start * head_bytes,
                int(dst_ptrs[d]) + dst_head_start * head_bytes,
                s_item,
                d_item,
                s_tok,
                d_tok,
                num_heads * head_bytes,
            )
        )
    return SegmentPlan(
        np.asarray(segs, dtype=np.int64).reshape(-1, 7), prefill_pages, decode_pages, page_size
    )


def localize_segments(plan: SegmentPlan, translator: AddressTranslator) -> Optional[np.ndarray]:
    """The plan's segment rows with local dst bases, or None when a segment's
    pages are not inside one imported allocation or a value is not 8-byte
    aligned (the kernel moves 8-byte words)."""
    segs = plan.segs.copy()
    if plan.decode_pages.size == 0:
        return segs
    lo = int(plan.decode_pages.min())
    hi = int(plan.decode_pages.max())
    for seg in segs:
        d_item, d_tok, row = int(seg[3]), int(seg[5]), int(seg[6])
        start = int(seg[1]) + lo * d_item
        end = int(seg[1]) + hi * d_item + (plan.rows - 1) * d_tok + row
        local = translator.translate_range(start, end)
        if local is None:
            return None
        seg[1] = local - lo * d_item
    if np.any(segs % 8):
        return None
    return segs


# ---------------------------------------------------------------------------
# CUDA driver: export (decode) and import (prefill)
# ---------------------------------------------------------------------------


def _drv():
    from sglang.srt.utils.cuda_vmm_utils import _get_cuda_driver

    return _get_cuda_driver()


def _ck(result, label: str):
    from sglang.srt.utils.cuda_vmm_utils import check_drv

    return check_drv(result, label)


def _handle_at(addr: int) -> Optional[int]:
    """Int value of the allocation handle behind addr, or None if unmapped."""
    drv = _drv()
    res = drv.cuMemRetainAllocationHandle(addr)
    if res[0] != drv.CUresult.CUDA_SUCCESS:
        return None
    h = res[1]
    try:
        return int(h)
    finally:
        drv.cuMemRelease(h)


def _allocation_extent(ptr: int, probe_at: Callable[[int], Optional[int]] = _handle_at):
    """[start, end) of the VMM allocation that backs ptr, found by doubling then
    binary search over PROBE_BYTES steps. Assumes the allocation is mapped whole
    and contiguously (cuMemMap with offset 0)."""
    base = ptr - ptr % PROBE_BYTES
    h = probe_at(base)
    if h is None:
        raise ValueError(f"0x{ptr:x} is not a VMM allocation")

    def edge(direction: int) -> int:
        # largest k with probe(base + direction*k*step) == h
        lo, hi = 0, 1
        while probe_at(base + direction * hi * PROBE_BYTES) == h:
            lo, hi = hi, hi * 2
            if hi > (1 << 22):  # 8 PiB of 2 MiB steps: something is wrong
                raise ValueError("allocation extent probe did not terminate")
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if probe_at(base + direction * mid * PROBE_BYTES) == h:
                lo = mid
            else:
                hi = mid
        return lo

    start = base - edge(-1) * PROBE_BYTES
    end = base + (edge(1) + 1) * PROBE_BYTES
    return start, end, h


def export_kv_pool(ptrs: Sequence[int], device_id: int) -> bytes:
    """Fabric payload covering every allocation behind ``ptrs``. Raises when a
    buffer is not FABRIC-exportable (caller then exports nothing)."""
    drv = _drv()
    fabric = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    allocs: Dict[int, Tuple[int, int, bytes]] = {}
    for ptr in ptrs:
        if any(s <= ptr < s + n for s, n, _ in allocs.values()):
            continue
        start, end, _ = _allocation_extent(int(ptr))
        h = _ck(drv.cuMemRetainAllocationHandle(start), "cuMemRetainAllocationHandle")
        try:
            prop = _ck(
                drv.cuMemGetAllocationPropertiesFromHandle(h),
                "cuMemGetAllocationPropertiesFromHandle",
            )
            if not int(prop.requestedHandleTypes) & int(fabric):
                raise ValueError(
                    f"KV allocation 0x{start:x} is not FABRIC-exportable "
                    "(set SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK)"
                )
            exported = _ck(
                drv.cuMemExportToShareableHandle(h, fabric, 0),
                "cuMemExportToShareableHandle(FABRIC)",
            )
            blob = bytes(exported.data) if hasattr(exported, "data") else bytes(exported)
        finally:
            drv.cuMemRelease(h)
        allocs[start] = (start, end - start, blob)
    return encode_payload(list(allocs.values()))


class PeerPool:
    """One decode rank's KV allocations imported and mapped locally."""

    def __init__(self, payload: bytes, device_id: int):
        from sglang.srt.utils.cuda_vmm_utils import make_rw_access_desc

        drv = _drv()
        fabric = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        self._maps: List[Tuple[int, int, object]] = []
        ranges = []
        try:
            for va, size, blob in decode_payload(payload):
                h = _ck(
                    drv.cuMemImportFromShareableHandle(blob, fabric),
                    "cuMemImportFromShareableHandle(FABRIC)",
                )
                local = int(_ck(drv.cuMemAddressReserve(size, PROBE_BYTES, 0, 0), "cuMemAddressReserve"))
                self._maps.append((local, size, h))
                _ck(drv.cuMemMap(local, size, 0, h, 0), "cuMemMap")
                _ck(
                    drv.cuMemSetAccess(local, size, [make_rw_access_desc(device_id)], 1),
                    "cuMemSetAccess",
                )
                ranges.append((va, size, local))
            self.translator = AddressTranslator(ranges)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        drv = _drv()
        for local, size, h in self._maps:
            drv.cuMemUnmap(local, size)
            drv.cuMemRelease(h)
            drv.cuMemAddressFree(local, size)
        self._maps = []


# ---------------------------------------------------------------------------
# Copy kernel
# ---------------------------------------------------------------------------

_list_kernel = None


def _get_list_kernel():
    global _list_kernel
    if _list_kernel is not None:
        return _list_kernel
    import triton
    import triton.language as tl

    @triton.jit
    def _page_list_copy_kernel(
        seg_ptr,
        src_page_ptr,
        dst_page_ptr,
        n_segs,
        rows,
        NUM_PROGRAMS: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        # seg row: src base, dst base, src item, dst item, src stride, dst
        # stride, row bytes, page list offset, page count
        pid = tl.program_id(0)
        offs_r = tl.arange(0, BLOCK_R)
        offs_w = tl.arange(0, BLOCK_W)
        for seg in range(0, n_segs):
            row = seg_ptr + seg * 9
            src_base = tl.load(row)
            dst_base = tl.load(row + 1)
            s_item = tl.load(row + 2)
            d_item = tl.load(row + 3)
            s_stride = tl.load(row + 4) // 8
            d_stride = tl.load(row + 5) // 8
            words = tl.load(row + 6) // 8
            off = tl.load(row + 7)
            n_pages = tl.load(row + 8)
            for pg in range(pid, n_pages, NUM_PROGRAMS):
                sp = tl.load(src_page_ptr + off + pg)
                dp = tl.load(dst_page_ptr + off + pg)
                src = (src_base + sp * s_item).to(tl.uint64).to(tl.pointer_type(tl.int64))
                dst = (dst_base + dp * d_item).to(tl.uint64).to(tl.pointer_type(tl.int64))
                for r0 in range(0, rows, BLOCK_R):
                    r = r0 + offs_r
                    for w0 in range(0, words, BLOCK_W):
                        w = w0 + offs_w
                        m = (r[:, None] < rows) & (w[None, :] < words)
                        v = tl.load(src + r[:, None] * s_stride + w[None, :], mask=m)
                        tl.store(dst + r[:, None] * d_stride + w[None, :], v, mask=m)

    _list_kernel = _page_list_copy_kernel
    return _list_kernel


def page_list_copy(parts, rows: int, *, num_programs: int, device):
    """Launch one copy over ``parts``, each (local segment rows, prefill pages,
    decode pages) of one ``rows``; returns the device metadata, which must live
    until the copy finished (caller synchronizes the stream)."""
    import torch

    seg_rows, src_pages, dst_pages = [], [], []
    off = 0
    for segs, pp, dp in parts:
        n = int(pp.size)
        tail = np.empty((segs.shape[0], 2), dtype=np.int64)
        tail[:, 0] = off
        tail[:, 1] = n
        seg_rows.append(np.concatenate([segs, tail], axis=1))
        src_pages.append(pp)
        dst_pages.append(dp)
        off += n
    segs = np.concatenate(seg_rows).reshape(-1)
    host = np.concatenate([segs] + src_pages + dst_pages).astype(np.int64, copy=False)
    meta = torch.from_numpy(host).pin_memory().to(device, non_blocking=True)
    n_segs = segs.size // 9
    max_words = int(np.concatenate(seg_rows)[:, 6].max()) // 8
    block_w = 1 << max(0, (min(max_words, 256) - 1).bit_length())
    block_r = max(1, min(64, 2048 // block_w))
    _get_list_kernel()[(num_programs,)](
        meta[: segs.size],
        meta[segs.size : segs.size + off],
        meta[segs.size + off :],
        n_segs,
        rows,
        NUM_PROGRAMS=num_programs,
        BLOCK_R=block_r,
        BLOCK_W=block_w,
        num_warps=4,
    )
    return meta


# ---------------------------------------------------------------------------
# Writer (prefill)
# ---------------------------------------------------------------------------


class DirectStoreWriter:
    """Imports each decode session's pool on first use and stores pages into it.
    Thread-safe; a session whose pool cannot be imported is remembered and never
    retried (its transfers keep the existing path)."""

    def __init__(self, device_id: int, ctas: int):
        self._device_id = device_id
        self._ctas = ctas
        self._lock = threading.Lock()
        self._peer_locks: Dict[str, threading.Lock] = {}
        self._peers: Dict[str, Optional[PeerPool]] = {}
        self._local = threading.local()

    def peer(self, session_id: str, payload: Optional[bytes]) -> Optional[PeerPool]:
        with self._lock:
            if session_id in self._peers:
                return self._peers[session_id]
            lock = self._peer_locks.setdefault(session_id, threading.Lock())
        with lock:
            with self._lock:
                if session_id in self._peers:
                    return self._peers[session_id]
            pool = None
            if payload:
                try:
                    import torch

                    torch.cuda.set_device(self._device_id)
                    pool = PeerPool(payload, self._device_id)
                    logger.info(
                        "[direct-store] mapped the KV pool of decode session %s", session_id
                    )
                except Exception as e:  # noqa: BLE001 - any failure -> fallback
                    logger.warning(
                        "[direct-store] importing the KV pool of %s failed (%s); "
                        "its transfers keep the existing path",
                        session_id,
                        e,
                    )
            else:
                logger.warning(
                    "[direct-store] decode session %s exported no KV pool; its "
                    "transfers keep the existing path",
                    session_id,
                )
            with self._lock:
                self._peers[session_id] = pool
            return pool

    def has_peer(self, session_id: str) -> Optional[bool]:
        with self._lock:
            if session_id not in self._peers:
                return None
            return self._peers[session_id] is not None

    def forget(self, session_id: str) -> None:
        with self._lock:
            pool = self._peers.pop(session_id, None)
        if pool is not None:
            pool.close()

    def _stream(self):
        import torch

        stream = getattr(self._local, "stream", None)
        if stream is None:
            torch.cuda.set_device(self._device_id)
            stream = torch.cuda.Stream(device=self._device_id)
            self._local.stream = stream
        return stream

    def add(self, plan: SegmentPlan, local_segs: np.ndarray) -> None:
        """Queue a localized send on the calling thread; ``flush`` copies every
        queued send with one launch."""
        pending = getattr(self._local, "pending", None)
        if pending is None:
            pending = self._local.pending = []
        pending.append((plan, local_segs))

    def has_pending(self) -> bool:
        return bool(getattr(self._local, "pending", None))

    def drop_pending(self) -> None:
        self._local.pending = []

    def flush(self) -> int:
        """Copy the calling thread's queued sends with one launch and wait;
        returns the bytes moved. The queue is empty afterwards either way."""
        import torch

        pending, self._local.pending = getattr(self._local, "pending", None) or [], []
        by_rows: Dict[int, list] = {}
        for p, segs in pending:
            if p.prefill_pages.size:
                by_rows.setdefault(p.rows, []).append((segs, p.prefill_pages, p.decode_pages))
        if not by_rows:
            return 0
        stream = self._stream()
        metas = []
        with torch.cuda.stream(stream):
            try:
                for rows, parts in by_rows.items():
                    metas.append(
                        page_list_copy(
                            parts,
                            rows,
                            num_programs=self._ctas,
                            device=torch.device("cuda", self._device_id),
                        )
                    )
            finally:
                # whatever reached the stream still writes decode pages and reads
                # ours: drain before reporting success or failure.
                stream.synchronize()
        return sum(p.total_bytes() for p, _ in pending)

    def close(self) -> None:
        with self._lock:
            peers, self._peers = self._peers, {}
        for pool in peers.values():
            if pool is not None:
                pool.close()
