"""HiCache host-pool prefault: populate the host pools' memory while the GPU boots.

SGLANG_HICACHE_HOST_PREFAULT=1 starts one background thread at "Memory pool end" that maps
and pre-faults an arena of --hicache-size GB (the host pools' total) while the main thread
runs JIT, autotune and graph capture. HostTensorAllocator.allocate then carves each pool
out of the arena at the pools' old place, where cudaHostRegister still runs on the main
thread. Whatever the pools leave unused is released when the KV cache build ends.

Only the default allocator (anonymous MAP_SHARED mmap) is served; storage allocators
(mooncake, shm, mori, tensorcast) own their memory and keep allocating at the old place.
"""

from __future__ import annotations

import ctypes
import logging
import math
import mmap
import os
import threading
import time
from typing import Optional

import torch

from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
    _MADV_HUGEPAGE,
    _MADV_POPULATE_WRITE,
    _PROT_RW,
    _THP_SIZE,
    _has_madv_populate_write,
    _libc,
    _numa_bound,
)

logger = logging.getLogger(__name__)

_GIB = 1 << 30
_MADV_REMOVE = 9
# Populate in chunks so the cgroup headroom can be checked between them.
_CHUNK_BYTES = 4 * _GIB
# While the boot still runs JIT and capture, leave this much of the tightest cgroup
# limit unclaimed (anon + shmem + kernel); dropped once the pools are being built.
_GUARD_BYTES = int(float(os.environ.get("SGLANG_HICACHE_HOST_PREFAULT_GUARD_GB", "16")) * _GIB)

_STORAGE_ALLOCATORS = ("mooncake", "mori", "shm", "tensorcast")


def _enabled() -> bool:
    return os.environ.get("SGLANG_HICACHE_HOST_PREFAULT", "0").lower() in ("1", "true")


class _HostPrefault:
    def __init__(self, nbytes: int, cgroup):
        self.nbytes = nbytes
        self.cgroup = cgroup  # (directory, memory.max) or None
        self.arena: Optional[torch.Tensor] = None
        self.base = 0
        self.offset = 0
        self.populated = 0
        self.served = 0
        self.error: Optional[BaseException] = None
        self.closed = False
        self.urgent = threading.Event()
        self.done = threading.Event()
        self.t_start = time.perf_counter()
        self.t_done = None
        self.wait_s = 0.0
        self.paused_s = 0.0
        self.thread = threading.Thread(
            target=self._run, name="hicache-host-prefault", daemon=True
        )

    def _headroom(self) -> Optional[int]:
        if self.cgroup is None:
            return None
        from sglang.srt.mem_cache.host_memory import _memory_stat

        directory, limit = self.cgroup
        stat = _memory_stat(directory)
        kernel = stat.get("kernel")
        if kernel is None:
            kernel = sum(
                stat.get(k, 0)
                for k in ("kernel_stack", "pagetables", "percpu", "slab_unreclaimable")
            )
        return limit - (stat["anon"] + stat["shmem"] + kernel)

    def _wait_for_headroom(self, size: int) -> None:
        t0 = None
        while not self.urgent.is_set():
            headroom = self._headroom()
            if headroom is None or headroom - size >= _GUARD_BYTES:
                break
            t0 = t0 or time.perf_counter()
            self.urgent.wait(0.5)
        if t0 is not None:
            self.paused_s += time.perf_counter() - t0

    def _run(self) -> None:
        n = self.nbytes
        try:
            mm = mmap.mmap(-1, n, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS, prot=_PROT_RW)
            self.arena = torch.frombuffer(mm, dtype=torch.uint8)
            self.base = self.arena.data_ptr()
            if os.environ.get("SGLANG_HICACHE_HOST_PREFAULT_THP", "0") == "1":
                _libc.madvise(self.base, n, _MADV_HUGEPAGE)
            populate = _has_madv_populate_write()
            with _numa_bound(self.base, n):
                off = 0
                while off < n:
                    size = min(_CHUNK_BYTES, n - off)
                    self._wait_for_headroom(size)
                    # ctypes drops the GIL, so the main thread keeps compiling meanwhile.
                    if populate:
                        if _libc.madvise(self.base + off, size, _MADV_POPULATE_WRITE):
                            errno = ctypes.get_errno()
                            raise OSError(errno, "madvise(MADV_POPULATE_WRITE): " + os.strerror(errno))
                    else:
                        _libc.memset(self.base + off, 0, size)
                    off += size
                    self.populated = off
        except BaseException as exc:
            self.error = exc
        finally:
            self.t_done = time.perf_counter()
            self.done.set()

    def wait(self) -> bool:
        """Finish populating now (no guard); False if the prefault failed."""
        self.urgent.set()
        if not self.done.is_set():
            t0 = time.perf_counter()
            self.done.wait()
            self.wait_s += time.perf_counter() - t0
        if self.error is not None and not self.closed:
            logger.warning(
                "HICACHE_PREFAULT: failed after %.2f GiB (%s); host pools allocate as before.",
                self.populated / _GIB,
                self.error,
            )
            self.close()
        return not self.closed

    def take(self, nbytes: int) -> Optional[torch.Tensor]:
        if self.closed or not self.wait():
            return None
        start = self.offset
        if start + nbytes > self.nbytes:
            return None
        self.offset = min(self.nbytes, -(-(start + nbytes) // _THP_SIZE) * _THP_SIZE)
        self.served += nbytes
        return self.arena[start : start + nbytes]

    def unconsumed(self) -> int:
        """Prefaulted bytes no pool has taken yet (they count as free host memory)."""
        if self.closed or not self.wait():
            return 0
        return self.nbytes - self.offset

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        tail = self.nbytes - self.offset
        if self.arena is not None and tail > 0:
            # Punch the unused shmem out; the carved pools keep the mapping alive.
            _libc.madvise(self.base + self.offset, tail, _MADV_REMOVE)
        self.arena = None


_prefault: Optional[_HostPrefault] = None


def maybe_start_host_prefault() -> None:
    """Start the background prefault once per process, right after the device pools exist."""
    global _prefault
    from sglang.srt.mem_cache.pool_host.base import (
        _start_host_memory_log,
        _tightest_memory_cgroup,
    )
    from sglang.srt.mem_cache.pool_host.common import get_allocator_type
    from sglang.srt.runtime_context import get_memory

    memory = get_memory()
    if _prefault is not None or not memory.enable_hierarchical_cache:
        return
    # Log host memory from here on, so the margin during JIT and capture is visible.
    _start_host_memory_log()
    if not _enabled():
        return
    allocator = get_allocator_type()
    gb = float(os.environ.get("SGLANG_HICACHE_HOST_PREFAULT_GB", "0") or 0) or memory.hicache_size
    if allocator in _STORAGE_ALLOCATORS or gb <= 0 or _libc is None:
        logger.info(
            "HICACHE_PREFAULT: off (allocator %s, %.1f GB, libc %s).",
            allocator,
            gb,
            _libc is not None,
        )
        return
    nbytes = int(gb * 1e9) // _THP_SIZE * _THP_SIZE
    _prefault = _HostPrefault(nbytes, _tightest_memory_cgroup())
    logger.info(
        "HICACHE_PREFAULT: populating %.2f GiB of host pool memory in the background "
        "(guard %.1f GiB below memory.max until the pools are built).",
        nbytes / _GIB,
        _GUARD_BYTES / _GIB,
    )
    _prefault.thread.start()


def take_prefaulted(dims: tuple, dtype: torch.dtype) -> Optional[torch.Tensor]:
    """A view of the prefaulted arena for one host-pool buffer, or None."""
    if _prefault is None or _prefault.closed:
        return None
    nbytes = math.prod(dims) * dtype.itemsize
    if nbytes == 0:
        return None
    buf = _prefault.take(nbytes)
    if buf is None:
        return None
    return buf.view(dtype).view(dims)


def prefaulted_unconsumed_bytes() -> int:
    if _prefault is None or _prefault.closed:
        return 0
    return _prefault.unconsumed()


def finish_host_prefault() -> None:
    """Release what the pools did not take; called when the KV cache build ends."""
    pf = _prefault
    if pf is None or pf.closed:
        return
    pf.wait()
    if pf.closed:
        return
    tail = pf.nbytes - pf.offset
    pf.close()
    t_ready = (pf.t_done or pf.t_start) - pf.t_start
    logger.info(
        "HICACHE_PREFAULT: %.2f GiB prefaulted in %.1f s (%.1f s paused by the guard); "
        "pools took %.2f GiB, %.2f GiB unused released; the pools waited %.1f s for it.",
        pf.nbytes / _GIB,
        t_ready,
        pf.paused_s,
        pf.served / _GIB,
        tail / _GIB,
        pf.wait_s,
    )
