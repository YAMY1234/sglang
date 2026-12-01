"""Compressed MHA host (L2) KV pool (``SGLANG_HICACHE_KVZ_HOST=zstd`` / ``rans``, see
``sglang.srt.mem_cache.hicache_kvz_host``).

- Logical slots: the stock allocator over ``page_num`` pages; the tree, the controller and the
  index host pool (which shares the slot ids) see an ordinary host pool.
- Pinned ring: ``kv_buffer`` holds ``RING_PAGES`` whole pages in the stock ``page_first``
  geometry, so the stock staged write-back and per-layer load kernels run on ring token ids.
- Arena: anonymous memory cut into fixed segments; a page's blob (K frame, then V frame, or one
  rANS blob once the tables are trained) lives in the segments of its row of ``page_segs``.
  ``alloc`` reserves a page's raw size in segments and the compression returns what the blob
  does not use, so ``available_size`` is
  min(free slots, free segments // segments per page * page_size).
- Page states: FREE, RESERVED (allocated, not written), IN_RING (written into a dirty ring page,
  owned by a compression job), COMPRESSED. Ring page s holds a valid copy of logical page p while
  ``ring_page[s] == p``, ``page_ring[p] == s`` and ``ring_gen[s] == page_gen[p]``; ``free`` bumps
  the generation, so a copy or a job's result of a freed page is dropped where it lands.
- Ring page states: EMPTY, DIRTY (a compression job reads it), FILLING (a decompression job
  writes it), CLEAN. A CLEAN unpinned page is reusable, stale copies and then the least recently
  used first. ``prepare_load`` pins a load's ring pages and fills the missing ones; the pins go
  once the load's completion event has passed. Loads pin at most ``ring - WRITE_RESERVE_PAGES``
  pages, so a write-back always finds ring pages that free without the scheduler; the ring is
  sized so that the longest request's load fits there alone. ``prefetch`` (for a request held
  back at admission) fills ring pages without pinning them, behind the loads.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import itertools
import logging
import mmap
import os
import queue
import threading
import time
from typing import Optional

import numpy as np
import torch

from sglang.srt.mem_cache import hicache_kvz_host as kvz
from sglang.srt.mem_cache.pool_host.base import host_memory_budget_bytes
from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS
from sglang.srt.mem_cache.pool_host.kvz_codec import (
    CODEC_RANS,
    CODEC_RAW,
    PageCodec,
    RansTables,
    rans_bits,
    zstd_version,
)
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.utils import get_device_module

logger = logging.getLogger(__name__)
device_module = get_device_module()

FREE, RESERVED, IN_RING, COMPRESSED = 0, 1, 2, 3
EMPTY, DIRTY, FILLING, CLEAN = 0, 1, 2, 3

# Pages per write-back chunk under back-pressure: one staging round of the staged kernel.
WRITE_CHUNK_PAGES = 64
WRITE_RESERVE_PAGES = 4 * WRITE_CHUNK_PAGES
# Pages per write-back job while the ring has room: one lock round, one copy and one event each.
WRITE_JOB_PAGES = 512
# Pages the compression thread takes in one batch call (whole jobs); its ring pages turn CLEAN
# together, so a larger batch holds them longer (~60 ms at 16 threads).
COMPRESS_BATCH_PAGES = 1024
# Ring pages ranked least recently used first at a time; takes then cost O(pages taken), and a
# page is ranked again (or newly) at the next ranking only.
VICTIM_PAGES = 2048
# Decompression job priorities: an admitted load, then a request held back at admission
# until its hit is in the ring (SGLANG_HICACHE_KVZ_DEFER).
LOAD, DEFERRED = 0, 1
# Pages per decompression batch call: a load queued behind a running deferred batch waits
# for at most this many pages (~6 ms on 16 threads).
FILL_CHUNK_PAGES = 128
# rANS: pages per decompression thread in a batch call (the decoder reuses each context's table
# across a thread's pages: 16 pages run ~1.5x as fast as 4), ~22 ms per call.
RANS_FILL_GROUP = 16


def _sched(name: str):
    """A scheduler-thread entry point: its calls and wall time count in the ``sched`` stats."""

    def wrap(fn):
        @functools.wraps(fn)
        def timed(self, *args, **kwargs):
            t0 = self.sched_enter()
            out = fn(self, *args, **kwargs)
            self.sched_exit(name, t0)
            return out

        return timed

    return wrap


class MHATokenToKVPoolZstdHost(MHATokenToKVPoolHost):
    def __init__(
        self,
        buffer_info,
        host_to_device_ratio,
        host_size,
        page_size,
        layout,
        *args,
        max_load_tokens: Optional[int],
        **kwargs,
    ):
        if layout != "page_first" or buffer_info.head_dim != buffer_info.v_head_dim:
            raise NotImplementedError(
                f"{kvz.ENV}: needs the page_first host layout and equal K / V widths"
            )
        self.ring_pages = kvz.ring_pages(page_size, max_load_tokens)
        self.ratio_cap = kvz.RATIO_CAP
        self.seg_bytes = kvz.SEGMENT_BYTES
        self.verify = kvz.VERIFY
        if self.ring_pages < 2 * WRITE_RESERVE_PAGES:
            raise ValueError(
                f"SGLANG_HICACHE_KVZ_RING_PAGES={self.ring_pages}: needs >= {2 * WRITE_RESERVE_PAGES}"
            )
        self._codec_c = PageCodec(kvz.THREADS, kvz.LEVEL)
        self._codec_d = PageCodec(kvz.DECODE_THREADS, kvz.LEVEL)
        super().__init__(
            buffer_info,
            host_to_device_ratio,
            host_size,
            page_size,
            layout,
            *args,
            **kwargs,
        )
        if self.pin_memory and not self.can_use_write_back_jit:
            raise NotImplementedError(
                f"{kvz.ENV}: needs the staged page_first write-back"
            )
        slots = np.arange(self.ring_pages, dtype=np.uint64) * np.uint64(
            self.frame_bytes
        )
        self._ring_k = slots + np.uint64(self.k_buffer.data_ptr())
        self._ring_v = slots + np.uint64(self.v_buffer.data_ptr())
        self._cv = threading.Condition(self.lock)
        self._compress_q: queue.Queue = queue.Queue()
        self._decompress_q: queue.PriorityQueue = queue.PriorityQueue()
        self._job_seq = itertools.count()
        for name, fn in (
            ("compress", self._compress_loop),
            ("decompress", self._decompress_loop),
        ):
            threading.Thread(target=fn, name=f"hicache-kvz-{name}", daemon=True).start()
        kvz.log_once(
            "host_pool",
            "%d logical KV tokens (%d pages of %d B), ring %d pages %.2f GB pinned, arena %d x %d KB "
            "segments %.2f GB (ratio cap %.3g), %s, libzstd %s level %d, %d / %d compression / "
            "decompression threads%s",
            self.size,
            self.page_num,
            2 * self.frame_bytes,
            self.ring_pages,
            self.ring_bytes / 1e9,
            self.n_seg,
            self.seg_bytes // 1024,
            self.arena_bytes / 1e9,
            self.ratio_cap,
            (
                f"rANS {rans_bits()}-bit tables {self.table_bytes / 1e9:.2f} GB, "
                f"{self._rans.lanes} lanes, trained on the first {kvz.RANS_TRAIN_PAGES} pages"
                if self._rans
                else "zstd"
            ),
            zstd_version(),
            kvz.LEVEL,
            kvz.THREADS,
            kvz.DECODE_THREADS,
            ", CRC32C verify" if self.verify else "",
        )

    # ------------------------------------------------------------ storage
    def _allocate_host_buffer(self) -> None:
        if self.dcp_size != 1:
            raise NotImplementedError(f"{kvz.ENV}: needs dcp_size 1")
        self.sched_ns = collections.Counter()
        self.sched_calls = collections.Counter()
        self.sched_top_ns = 0
        self.sched_stock_ns = 0
        self._sched_depth = 0
        self._t_first_write = None
        self.frame_bytes = self.page_size * self.get_size_per_token() // 2
        self.max_seg = -(-2 * self.frame_bytes // self.seg_bytes)
        self.n_seg = int(self.page_num * self.max_seg / self.ratio_cap)
        self.arena_bytes = self.n_seg * self.seg_bytes
        self.ring_bytes = self.ring_pages * 2 * self.frame_bytes
        self.meta_bytes = self.page_num * (self.max_seg * 4 + kvz.PAGE_META_BYTES)
        self._rans = (
            RansTables(self.frame_bytes, self.page_size) if kvz.RANS else None
        )
        self.table_bytes = RansTables.nbytes(self._rans.nctx) if self._rans else 0
        requested = self.physical_bytes()
        available = host_memory_budget_bytes(requested)
        if requested > available:
            raise ValueError(
                f"Not enough host memory available. Requesting {requested / 1e9:.2f} GB "
                f"({self.host_bytes_detail()}) but only have {available / 1e9:.2f} GB free."
            )
        self.kv_buffer = self.init_kv_buffer()
        self.fd = getattr(self.allocator, "fd", None)
        self._arena_map = mmap.mmap(
            -1, self.arena_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        )
        self.arena = np.frombuffer(self._arena_map, dtype=np.uint8)
        t0 = time.perf_counter()
        self._codec_c.prefault(self.arena)
        kvz.log_once(
            "arena",
            "%.2f GB resident in %.1f s",
            self.arena_bytes / 1e9,
            time.perf_counter() - t0,
        )

    def physical_bytes(self) -> int:
        return self.ring_bytes + self.arena_bytes + self.meta_bytes + self.table_bytes

    def host_bytes_detail(self) -> str:
        return (
            f"ring {self.ring_bytes / 1e9:.3f} GB pinned + arena {self.arena_bytes / 1e9:.3f} GB + "
            f"metadata {self.meta_bytes / 1e9:.3f} GB + rANS tables "
            f"{self.table_bytes / 1e9:.3f} GB for {self.size} logical tokens"
        )

    def init_kv_buffer(self):
        self.token_stride_size = self.head_num * self.head_dim * self.dtype.itemsize
        self.layout_dim = self.token_stride_size * self.layer_num
        dims = (
            2,
            self.ring_pages * self.page_size,
            self.layer_num,
            self.head_num,
            self.head_dim,
        )
        return ALLOC_MEMORY_FUNCS[self._transfer_device.type](
            dims,
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
            registration_granularity_bytes=self.page_size * self.layout_dim,
        )

    def clear(self):
        with self.lock:
            super().clear()
            n, r = self.page_num, self.ring_pages
            self.page_state = np.zeros(n, np.uint8)
            self.page_codec = np.zeros(n, np.int8)
            self.page_ksize = np.zeros(n, np.int32)
            self.page_vsize = np.zeros(n, np.int32)
            self.page_crc = np.zeros(n, np.uint32)
            self.page_segs = np.full((n, self.max_seg), -1, np.int32)
            self.page_ring = np.full(n, -1, np.int32)
            self.page_gen = np.zeros(n, np.int32)
            self.seg_stack = np.arange(self.n_seg, dtype=np.int32)[::-1].copy()
            self.seg_top = self.n_seg
            self.ring_page = np.full(r, -1, np.int32)
            self.ring_state = np.zeros(r, np.uint8)
            self.ring_gen = np.zeros(r, np.int32)
            self.ring_pin = np.zeros(r, np.int32)
            self.ring_used = np.zeros(r, np.int64)
            # _take_slots' ranking: reusable ring pages, least recently used first, and their
            # ring_used when ranked (a page touched since is passed over)
            self._victims = np.zeros(0, np.int32)
            self._victims_used = np.zeros(0, np.int64)
            self._victims_at = 0
            # id of the D2H event of a DIRTY ring page's write, in _events; 0 when none
            self.ring_evt = np.zeros(r, np.int64)
            self._events: dict = {}
            self._event_seq = 0
            self.fills_done = 0
            self._defer_ms = np.zeros(1 << 12, np.float32)
            self._n_defer = 0
            self._inflight_ms = np.zeros(1 << 12, np.float32)
            self._n_inflight = 0
            self._tick = 0
            self._load_pins: collections.deque = collections.deque()
            self._prepared: list = []
            self._loading = np.zeros(0, np.int32)
            self._prefetching = 0
            self._error: Optional[str] = None
            self.stats = collections.Counter()
            self._stats_logged = time.monotonic()
            self._ratios = np.zeros(1 << 16, np.float32)
            self._n_ratios = 0

    # ------------------------------------------------------------ scheduler-thread time
    def sched_enter(self) -> int:
        self._sched_depth += 1
        return time.perf_counter_ns()

    def sched_exit(self, name: str, t0: int, total: bool = True) -> None:
        """Close a ``sched_enter``: name's calls and time; only an outermost entry counts in the
        total (``total=False`` for one shown apart, such as the stock eviction it wraps)."""
        ns = time.perf_counter_ns() - t0
        self._sched_depth -= 1
        self.sched_ns[name] += ns
        self.sched_calls[name] += 1
        if total and not self._sched_depth:
            self.sched_top_ns += ns

    @contextlib.contextmanager
    def _sched_lock(self):
        """``self.lock`` on the scheduler thread, the wait for it (a codec thread's lock section,
        then the GIL) timed as lock_wait."""
        t0 = time.perf_counter_ns()
        with self.lock:
            self.sched_ns["lock_wait"] += time.perf_counter_ns() - t0
            self.sched_calls["lock_wait"] += 1
            yield

    def _stock(self, name: str, fn, *args):
        """The stock host-pool code a timed entry wraps: shown apart, not counted as kvz time."""
        t0 = time.perf_counter_ns()
        out = fn(*args)
        ns = time.perf_counter_ns() - t0
        self.sched_ns[name] += ns
        self.sched_calls[name] += 1
        self.sched_stock_ns += ns
        return out

    @_sched("avail")
    def available_size(self):
        return min(
            super().available_size(), self.seg_top // self.max_seg * self.page_size
        )

    def _pages(self, indices: torch.Tensor) -> np.ndarray:
        return indices.numpy()[:: self.page_size] // self.page_size

    def _push_segs(self, segs: np.ndarray) -> None:
        segs = segs[segs >= 0]
        self.seg_stack[self.seg_top : self.seg_top + len(segs)] = segs
        self.seg_top += len(segs)

    @_sched("alloc")
    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        with self._sched_lock():
            indices = self._stock("stock_alloc", super().alloc, need_size)
            if indices is None:
                return None
            pages = self._pages(indices)
            k = len(pages) * self.max_seg
            self.page_segs[pages] = self.seg_stack[
                self.seg_top - k : self.seg_top
            ].reshape(-1, self.max_seg)
            self.seg_top -= k
            self.page_state[pages] = RESERVED
            return indices

    @_sched("free")
    def free(self, indices: torch.Tensor) -> int:
        with self._sched_lock():
            n = self._stock("stock_free", super().free, indices)
            pages = self._pages(indices.cpu())
            self.page_gen[pages] += 1
            # A compression job owns an IN_RING page's segments until it lands.
            self._push_segs(
                self.page_segs[pages[self.page_state[pages] != IN_RING]].reshape(-1)
            )
            self.page_segs[pages] = -1
            self.page_ring[pages] = -1
            self.page_state[pages] = FREE
            return n

    # ------------------------------------------------------------ ring
    def _slot_valid(self, slots: np.ndarray) -> np.ndarray:
        p = self.ring_page[slots]
        ok = p >= 0
        p = np.where(ok, p, 0)
        return (
            ok
            & (self.page_ring[p] == slots)
            & (self.ring_gen[slots] == self.page_gen[p])
        )

    def _page_in_ring(self, pages: np.ndarray) -> np.ndarray:
        s = self.page_ring[pages]
        ok = s >= 0
        return ok & self._slot_valid(np.where(ok, s, 0))

    def _touch(self, slots: np.ndarray) -> None:
        self.ring_used[slots] = self._tick
        self._tick += 1

    def _reusable_mask(self, slots=slice(None)) -> np.ndarray:
        st = self.ring_state[slots]
        return (st == EMPTY) | ((st == CLEAN) & (self.ring_pin[slots] == 0))

    def _n_reusable(self) -> int:
        return int(np.count_nonzero(self._reusable_mask()))

    def _rank_victims(self, need: int, exclude: np.ndarray) -> None:
        cand = np.flatnonzero(self._reusable_mask())
        if len(exclude):
            cand = cand[~np.isin(cand, exclude)]
        key = np.where(
            (self.ring_state[cand] == CLEAN) & self._slot_valid(cand),
            self.ring_used[cand],
            -1,
        )
        k = min(len(cand), max(VICTIM_PAGES, need))
        pick = np.argpartition(key, k - 1)[:k] if k < len(cand) else np.arange(len(cand))
        pick = pick[np.argsort(key[pick], kind="stable")]
        self._victims = cand[pick]
        self._victims_used = self.ring_used[self._victims]
        self._victims_at = 0

    def _take_slots(self, n: int) -> Optional[np.ndarray]:
        """n reusable ring pages, empty or stale ones first, then the least recently used (as of
        the last ranking); None when the ring has fewer. The caller must move them out of EMPTY
        before the next take."""
        if self._n_reusable() < n:
            return None
        parts, need = [self._victims[:0]], n
        while need:
            at = self._victims_at
            q = self._victims[at:]
            ok = self._reusable_mask(q) & (self.ring_used[q] == self._victims_used[at:])
            idx = np.flatnonzero(ok)[:need]
            parts.append(q[idx])
            need -= len(idx)
            if need:
                self._rank_victims(need, np.concatenate(parts))
            else:
                self._victims_at = at + int(idx[-1]) + 1
        take = np.concatenate(parts)
        valid = (self.ring_state[take] == CLEAN) & self._slot_valid(take)
        lost = take[valid]
        self.page_ring[self.ring_page[lost]] = -1
        self.ring_page[take] = -1
        self.ring_state[take] = EMPTY
        self.stats["ring_evicted_copies"] += len(lost)
        return take.astype(np.int32)

    def _acquire(self, n: int, kind: str) -> np.ndarray:
        """n reusable ring pages; waits (back-pressure) for compressions and loads to free some."""
        t0 = None
        while True:
            self._reap_loads()
            slots = self._take_slots(n)
            if slots is not None:
                if t0 is not None:
                    self.stats[f"{kind}_slot_wait_us"] += int(
                        (time.perf_counter() - t0) * 1e6
                    )
                return slots
            if t0 is None:
                t0 = time.perf_counter()
                self.stats[f"{kind}_slot_waits"] += 1
            self._raise_error()
            self._cv.wait(timeout=0.001)

    def _reap_loads(self) -> None:
        while self._load_pins and self._load_pins[0][0].query():
            np.subtract.at(self.ring_pin, self._load_pins.popleft()[1], 1)

    def pinned_slots(self) -> int:
        return int(np.count_nonzero(self.ring_pin))

    def _raise_error(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"HICACHE_KVZ: {self._error}")

    def _ring_tokens(self, host_indices: torch.Tensor) -> torch.Tensor:
        """The ring token ids of a span of whole host pages, page by page."""
        P = self.page_size
        starts = self.page_ring[self._pages(host_indices)].astype(np.int64) * P
        return torch.from_numpy((starts[:, None] + np.arange(P)).reshape(-1))

    def _record_event(self):
        event = device_module.Event()
        event.record()
        return event

    # ------------------------------------------------------------ write-back
    @_sched("write")
    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        pages = self._pages(host_indices)
        P = self.page_size
        if self._t_first_write is None:
            self._t_first_write = time.monotonic()
        with self._sched_lock():
            if (self.page_state[pages] != RESERVED).any():
                raise RuntimeError(
                    "HICACHE_KVZ: write-back into a page that is not freshly allocated"
                )
        c0 = 0
        while c0 < len(pages):
            rest = len(pages) - c0
            with self._sched_lock():
                self._reap_loads()
                n = min(rest, WRITE_JOB_PAGES, self._n_reusable())
                slots = (
                    self._take_slots(n)
                    if n
                    else self._acquire(min(rest, WRITE_CHUNK_PAGES), "write")
                )
                chunk = pages[c0 : c0 + len(slots)]
                tok = slice(c0 * P, (c0 + len(chunk)) * P)
                self.page_ring[chunk] = slots
                self.ring_page[slots] = chunk
                self.ring_gen[slots] = self.page_gen[chunk]
                self.ring_state[slots] = DIRTY
                self._touch(slots)
                self.page_state[chunk] = IN_RING
                self._event_seq += 1
                eid = self._event_seq
                job = (
                    chunk,
                    self.ring_gen[slots].copy(),
                    slots,
                    self.page_segs[chunk].copy(),
                    np.full(len(chunk), eid, np.int64),
                )
                ring_tokens = self._ring_tokens(host_indices[tok])
                self.stats["write_pages"] += len(chunk)
                self.stats["write_jobs"] += 1
            self._stock(
                "stock_write",
                super().backup_from_device_all_layer,
                device_pool,
                ring_tokens,
                device_indices[tok],
                io_backend,
            )
            event = self._record_event()
            with self._sched_lock():
                self._events[eid] = event
                self.ring_evt[slots] = eid
            self._compress_q.put((*job, event))
            c0 += len(chunk)

    def _compress_jobs(self) -> list:
        jobs = [self._compress_q.get()]
        n = len(jobs[0][0])
        while n < COMPRESS_BATCH_PAGES:
            try:
                jobs.append(self._compress_q.get_nowait())
            except queue.Empty:
                break
            n += len(jobs[-1][0])
        return jobs

    def _compress_loop(self) -> None:
        if kvz.CPUS:
            os.sched_setaffinity(0, kvz.CPUS)
        while True:
            jobs = self._compress_jobs()
            cpu0 = time.thread_time_ns()
            for job in jobs:
                job[-1].synchronize()
            sync_ns = time.thread_time_ns() - cpu0
            pages, gens, slots, segs, eids = (
                np.concatenate([j[i] for j in jobs]) for i in range(5)
            )
            n = len(pages)
            ks, vs = np.zeros(n, np.int32), np.zeros(n, np.int32)
            codec, crc = np.zeros(n, np.int8), np.zeros(n, np.uint32)
            rans = self._rans
            t0 = time.perf_counter()
            c0 = time.thread_time_ns()
            bad = self._codec_c.compress(
                self._ring_k[slots],
                self._ring_v[slots],
                self.frame_bytes,
                self.arena,
                self.seg_bytes,
                segs,
                ks,
                vs,
                codec,
                crc if self.verify else None,
                rans if rans and rans.fc is not None else None,
            )
            dt = time.perf_counter() - t0
            c_ns = time.thread_time_ns() - c0
            if rans and rans.fc is None:
                # the ring pages stay DIRTY, so unchanged, until this batch is marked CLEAN
                self._train(rans, slots)
            used = -(-(ks + vs) // self.seg_bytes)
            tail = np.arange(self.max_seg)[None, :] >= used[:, None]
            kept = np.where(tail, -1, segs)
            with self.lock:
                if bad.any():
                    self._error = (
                        f"compression failed on {int(np.count_nonzero(bad))} pages"
                    )
                self.ring_evt[slots] = 0
                for eid in np.unique(eids):
                    del self._events[eid]
                self.ring_state[slots] = CLEAN
                fresh = self.page_gen[pages] == gens  # else freed while in the ring
                self._push_segs(np.where(tail | ~fresh[:, None], segs, -1).reshape(-1))
                p = pages[fresh]
                self.page_segs[p] = kept[fresh]
                self.page_ksize[p], self.page_vsize[p] = ks[fresh], vs[fresh]
                self.page_codec[p], self.page_crc[p] = codec[fresh], crc[fresh]
                self.page_state[p] = COMPRESSED
                self._cv.notify_all()
            st = self.stats
            st["compress_us"] += int(dt * 1e6)
            st["compress_pages"] += n
            st["compress_batches"] += 1
            st["raw_bytes"] += 2 * self.frame_bytes * len(p)
            st["stored_bytes"] += int((ks[fresh] + vs[fresh]).sum())
            st["segment_bytes"] += int(used[fresh].sum()) * self.seg_bytes
            st["raw_pages"] += int(np.count_nonzero(codec[fresh] == CODEC_RAW))
            st["rans_pages"] += int(np.count_nonzero(codec[fresh] == CODEC_RANS))
            r = 2 * self.frame_bytes / (ks[fresh] + vs[fresh])
            at = (self._n_ratios + np.arange(len(r))) % len(self._ratios)
            self._ratios[at] = r
            self._n_ratios += len(r)
            st["compress_py_us"] += (time.thread_time_ns() - cpu0 - sync_ns - c_ns) // 1000

    def _train(self, rans: RansTables, slots: np.ndarray) -> None:
        t0 = time.perf_counter()
        rans.count(self._codec_c, self._ring_k[slots], self._ring_v[slots])
        if rans.pages >= kvz.RANS_TRAIN_PAGES:
            rans.build()
            kvz.log_once(
                "rans",
                "tables built from %d pages in %.2f s; later pages are coded with them",
                rans.pages,
                time.perf_counter() - t0,
            )

    # ------------------------------------------------------------ load-back
    @_sched("prepare")
    def prepare_load(self, host_indices: torch.Tensor) -> bool:
        """At admission: pin the load's pages in the ring and start decompressing the missing
        ones. False (nothing pinned) when the ring cannot hold the load beside the write reserve.
        """
        pages = self._pages(host_indices)
        with self._sched_lock():
            self._raise_error()
            self._reap_loads()
            if not np.isin(self.page_state[pages], (IN_RING, COMPRESSED)).all():
                raise RuntimeError(
                    "HICACHE_KVZ: load of a host page that holds no data"
                )
            if len(pages) > self.ring_pages - WRITE_RESERVE_PAGES:
                raise RuntimeError(
                    f"HICACHE_KVZ: a load of {len(pages)} pages does not fit the "
                    f"{self.ring_pages}-page ring beside its write reserve"
                )
            hit = self._page_in_ring(pages)
            held = self.page_ring[pages[hit]]
            need = pages[~hit]
            new_pins = len(need) + int(np.count_nonzero(self.ring_pin[held] == 0))
            if self.pinned_slots() + new_pins > self.ring_pages - WRITE_RESERVE_PAGES:
                self.stats["load_refused"] += 1
                return False
            self.ring_pin[held] += 1
            self._touch(held)
            st = self.stats
            st["load_ops"] += 1
            st["load_pages"] += len(pages)
            st["load_ring_hits"] += len(held)
            slots = held
            if len(need):
                st["load_fill_ops"] += 1
                st["load_fill_pages"] += len(need)
                fill = self._acquire(len(need), "load")
                self.ring_pin[fill] += 1
                self._fill(need, fill)
                slots = np.concatenate([held, fill])
            self._prepared.append(slots)
            return True

    @_sched("cancel")
    def cancel_load(self) -> None:
        """Undo the last ``prepare_load``: its load was not queued."""
        with self._sched_lock():
            np.subtract.at(self.ring_pin, self._prepared.pop(), 1)

    @_sched("pages_of")
    def pages_of(self, host_indices: torch.Tensor) -> np.ndarray:
        """The logical pages of a page-aligned span of host slots."""
        return self._pages(host_indices)

    @_sched("prefetch")
    def prefetch(self, pages: np.ndarray) -> bool:
        """Start decompressing those of ``pages`` that are not in the ring into reusable ring
        pages, unpinned, at most ``PREFETCH_PAGES`` in flight and never into the write
        reserve. False when the budget clipped it."""
        with self._sched_lock():
            in_ring = self._page_in_ring(pages)
            need = pages[(self.page_state[pages] == COMPRESSED) & ~in_ring]
            return self._prefetch(need, self.page_ring[pages[in_ring]])

    @_sched("load_ready")
    def load_ready(self, pages: np.ndarray) -> bool:
        """At admission (SGLANG_HICACHE_KVZ_DEFER): True when a load of ``pages`` needs no
        decompression; else the missing pages are queued behind admitted loads, and False.
        Vectorized over the pages, so the scheduler thread pays microseconds per call.
        """
        with self._sched_lock():
            in_ring = self._page_in_ring(pages)
            need = pages[(self.page_state[pages] == COMPRESSED) & ~in_ring]
            held = self.page_ring[pages[in_ring]]
            if not len(need) and not (self.ring_state[held] == FILLING).any():
                # admitted next: until prepare_load pins them, write-backs evict others first
                self._touch(held)
                return True
            self._prefetch(need, held)
            return False

    @_sched("missing")
    def missing(self, pages: np.ndarray) -> tuple:
        """Of ``pages``: how many are compressed outside the ring, and how many are still
        being decompressed into it."""
        with self._sched_lock():
            in_ring = self._page_in_ring(pages)
            need = (self.page_state[pages] == COMPRESSED) & ~in_ring
            held = self.page_ring[pages[in_ring]]
            return int(np.count_nonzero(need)), int(
                np.count_nonzero(self.ring_state[held] == FILLING)
            )

    def _prefetch(self, need: np.ndarray, held: np.ndarray) -> bool:
        # the hit's own ring pages become the most recent, so fills and writes evict others first
        self._touch(held)
        if not len(need):
            return True
        n = min(
            len(need),
            kvz.PREFETCH_PAGES - self._prefetching,
            self._n_reusable() - WRITE_RESERVE_PAGES,
        )
        self.stats["prefetch_calls"] += 1
        if n < len(need):
            self.stats["prefetch_clipped"] += 1
        if n > 0:
            self._fill(need[:n], self._take_slots(n), DEFERRED)
            self._prefetching += n
            self.stats["prefetch_pages"] += n
        return n == len(need)

    def _fill(self, pages: np.ndarray, slots: np.ndarray, prio: int = LOAD) -> None:
        self.page_ring[pages] = slots
        self.ring_page[slots] = pages
        self.ring_gen[slots] = self.page_gen[pages]
        self.ring_state[slots] = FILLING
        self._touch(slots)
        cols = (
            pages,
            self.ring_gen[slots],
            slots,
            self.page_segs[pages],
            self.page_ksize[pages],
            self.page_vsize[pages],
            self.page_codec[pages],
            self.page_crc[pages],
        )
        self._decompress_q.put((prio, next(self._job_seq), cols))

    @_sched("wait_ready")
    def wait_load_ready(self, host_indices: torch.Tensor) -> torch.Tensor:
        """In ``start_loading``: wait until every page of the queued loads is in the ring; the
        ring token ids that stand in for ``host_indices`` in the copy."""
        pages = self._pages(host_indices)
        t0 = time.perf_counter()
        with self._sched_lock():
            while True:
                self._raise_error()
                slots = self.page_ring[pages]
                if (slots < 0).any():
                    raise RuntimeError("HICACHE_KVZ: a queued load lost its ring page")
                if not (self.ring_state[slots] == FILLING).any():
                    break
                self._cv.wait(timeout=0.001)
            eids = np.unique(self.ring_evt[slots])
            events = [self._events[e] for e in eids[eids > 0]]
            ring = self._ring_tokens(host_indices)
            self._loading = np.concatenate([self._loading, *self._prepared])
            self._prepared = []
        # A dirty page's D2H was acked before its node was evicted: no wait in practice.
        for event in events:
            event.synchronize()
        wait_us = int((time.perf_counter() - t0) * 1e6)
        with self._sched_lock():
            self.stats["ready_wait_us"] += wait_us
            self.stats["ready_wait_max_us"] = max(
                self.stats["ready_wait_max_us"], wait_us
            )
            self.stats["ready_waits"] += 1
        return ring

    @_sched("loaded")
    def loaded(self, finish_event) -> None:
        """After the load's copies are queued: its ring pins go once ``finish_event`` passes."""
        with self._sched_lock():
            self._load_pins.append((finish_event, self._loading))
            self._loading = np.zeros(0, np.int32)
            ops = self.stats["ready_waits"]
            now = time.monotonic()
            if ops & (ops - 1) == 0 or now - self._stats_logged > 60:
                self._stats_logged = now
                self._log_stats()

    def _decompress_jobs(self) -> list:
        """Up to FILL_CHUNK_PAGES pages (rANS: RANS_FILL_GROUP per decompression thread), in
        priority order; the rest of a fill goes back under its own (priority, sequence), so a
        load queued meanwhile still goes first."""
        chunk = (
            RANS_FILL_GROUP * self._codec_d.threads if self._rans else FILL_CHUNK_PAGES
        )
        items, n = [], 0
        while n < chunk:
            try:
                item = self._decompress_q.get_nowait() if items else self._decompress_q.get()
            except queue.Empty:
                break
            prio, seq, job = item
            room = chunk - n
            if len(job[0]) > room:
                self._decompress_q.put((prio, seq, tuple(c[room:] for c in job)))
                job = tuple(c[:room] for c in job)
            items.append((prio, seq, job))
            n += len(job[0])
        return items

    def _decompress_loop(self) -> None:
        if kvz.CPUS:
            os.sched_setaffinity(0, kvz.CPUS)
        while True:
            items = self._decompress_jobs()
            cpu0 = time.thread_time_ns()
            jobs = [job for _, _, job in items]
            prefetched = sum(len(job[0]) for prio, _, job in items if prio != LOAD)
            pages, gens, slots, segs, ks, vs, codec, crc = (
                np.concatenate([j[i] for j in jobs]) for i in range(8)
            )
            t0 = time.perf_counter()
            c0 = time.thread_time_ns()
            bad = self._codec_d.decompress(
                self._ring_k[slots],
                self._ring_v[slots],
                self.frame_bytes,
                self.arena,
                self.seg_bytes,
                segs,
                ks,
                vs,
                codec,
                crc if self.verify else None,
                self._rans if self._rans and self._rans.dt is not None else None,
            )
            dt = time.perf_counter() - t0
            c_ns = time.thread_time_ns() - c0
            with self.lock:
                # Else a page freed while its (prefetch) fill was queued.
                fresh = self.page_gen[pages] == gens
                self._prefetching -= prefetched
                if np.count_nonzero(bad[fresh]):
                    self._error = (
                        f"decompression failed on {int(np.count_nonzero(bad[fresh] == 1))} pages, "
                        f"CRC mismatch on {int(np.count_nonzero(bad[fresh] == 2))}"
                    )
                self.ring_state[slots] = CLEAN
                self.fills_done += 1
                self.stats["decompress_us"] += int(dt * 1e6)
                self.stats["decompress_pages"] += len(pages)
                self._cv.notify_all()
            self.stats["decompress_py_us"] += (
                time.thread_time_ns() - cpu0 - c_ns
            ) // 1000

    def record_defer(self, wait_ms: float) -> None:
        """The admission gate's hold of one request, for the logged distribution."""
        self._defer_ms[self._n_defer % len(self._defer_ms)] = wait_ms
        self._n_defer += 1

    def record_inflight(self, since_ms: float) -> None:
        """A first gate miss whose prefetch was still decompressing: the time since it was
        queued, for the logged distribution."""
        self._inflight_ms[self._n_inflight % len(self._inflight_ms)] = since_ms
        self._n_inflight += 1

    def _sched_line(self) -> str:
        wall = time.monotonic() - self._t_first_write if self._t_first_write else 0.0
        top = self.sched_top_ns / 1e6
        own = top - self.sched_stock_ns / 1e6
        parts = ", ".join(
            f"{k} {self.sched_calls[k]} {v / 1e6:.1f}"
            for k, v in sorted(self.sched_ns.items(), key=lambda kv: -kv[1])
        )
        return (
            f"{top:.1f} ms in pool calls, {own:.1f} ms of it kvz (the rest stock_*), "
            f"{100 * own / 1e3 / max(wall, 1e-9):.3f}% of {wall:.0f} s since the first "
            f"write (calls ms: {parts})"
        )

    def _log_stats(self) -> None:
        st = self.stats
        n = min(self._n_ratios, len(self._ratios))
        r = self._ratios[:n] if n else np.ones(1, np.float32)
        d = min(self._n_defer, len(self._defer_ms))
        dq = (
            np.percentile(self._defer_ms[:d], (50, 90, 100)) if d else np.zeros(3)
        )
        f = min(self._n_inflight, len(self._inflight_ms))
        fq = (
            np.percentile(self._inflight_ms[:f], (50, 90)) if f else np.zeros(2)
        )
        page_gb = 2 * self.frame_bytes / 1e3
        logger.info(
            "HICACHE_KVZ stats: loads %d ops %d pages (%d already in the ring, %d ops refused; "
            "decompressed at admission %d ops %d pages; gate memo stale %d); "
            "wait_load_ready %d calls %.1f ms total %.2f ms max; load slot waits %d %.1f ms; writes %d "
            "pages, back-pressure %d waits %.1f ms; compressed %d pages at %.2f GB/s, ratio %.4f, "
            "%.4f with segment waste, per page p5 %.4f p50 %.4f min %.4f, %d stored raw, %d rANS; "
            "decompressed %d pages at %.2f GB/s; prefetch %d calls %d pages (%d clipped); admission deferred %d reqs "
            "%d rounds, %d ready %d timed out, %.1f ms total, p50 %.0f p90 %.0f max %.0f ms; first gate "
            "misses: %d no prefetch, %d anchor moved, %d span grew, %d clipped, %d evicted, %d in "
            "flight (%d pages, queued p50 %.0f p90 %.0f ms before); ring "
            "copies evicted %d; free segments %d of %d; ring pinned %d of %d; write jobs %d, "
            "compress batches %d; codec threads' Python CPU outside the C calls and D2H waits "
            "(GIL held) %.1f ms compress %.1f ms decompress; sched: %s",
            st["load_ops"],
            st["load_pages"],
            st["load_ring_hits"],
            st["load_refused"],
            st["load_fill_ops"],
            st["load_fill_pages"],
            st["gate_stale"],
            st["ready_waits"],
            st["ready_wait_us"] / 1e3,
            st["ready_wait_max_us"] / 1e3,
            st["load_slot_waits"],
            st["load_slot_wait_us"] / 1e3,
            st["write_pages"],
            st["write_slot_waits"],
            st["write_slot_wait_us"] / 1e3,
            st["compress_pages"],
            st["compress_pages"] * page_gb / max(st["compress_us"], 1),
            st["raw_bytes"] / max(st["stored_bytes"], 1),
            st["raw_bytes"] / max(st["segment_bytes"], 1),
            float(np.percentile(r, 5)),
            float(np.percentile(r, 50)),
            float(r.min()),
            st["raw_pages"],
            st["rans_pages"],
            st["decompress_pages"],
            st["decompress_pages"] * page_gb / max(st["decompress_us"], 1),
            st["prefetch_calls"],
            st["prefetch_pages"],
            st["prefetch_clipped"],
            st["defer_reqs"],
            st["defer_rounds"],
            st["defer_ready"],
            st["defer_timeouts"],
            st["defer_wait_us"] / 1e3,
            *dq,
            st["miss_no_prefetch"],
            st["miss_anchor_moved"],
            st["miss_span_grew"],
            st["miss_clipped"],
            st["miss_evicted"],
            st["miss_in_flight"],
            st["miss_in_flight_pages"],
            *fq,
            st["ring_evicted_copies"],
            self.seg_top,
            self.n_seg,
            self.pinned_slots(),
            self.ring_pages,
            st["write_jobs"],
            st["compress_batches"],
            st["compress_py_us"] / 1e3,
            st["decompress_py_us"] / 1e3,
            self._sched_line(),
        )

    # ------------------------------------------------------------ L3 pages
    def _storage_pages_unsupported(self) -> NotImplementedError:
        return NotImplementedError(
            f"{kvz.ENV}: the compressed host pool has no flat storage (L3) pages"
        )

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        raise self._storage_pages_unsupported()

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        raise self._storage_pages_unsupported()

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        raise self._storage_pages_unsupported()

    def get_page_buffer_meta(self, indices):
        raise self._storage_pages_unsupported()

    def get_split_heads_page_buffer_meta(
        self, indices: torch.Tensor, split_factor: int
    ):
        raise self._storage_pages_unsupported()
