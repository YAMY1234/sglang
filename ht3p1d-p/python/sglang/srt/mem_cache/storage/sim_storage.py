"""Deterministic no-IO storage simulator for HiCache benchmarking.

Stores KEYS ONLY (served KV is garbage — benchmark-only, for ignore_eos
workloads where nothing reads the generated text) and sleeps
``bytes / bandwidth + op latency`` on the calling backup/prefetch thread,
so pipeline dynamics are preserved while the medium is exactly
reproducible. Bandwidth is per scheduler rank (each rank ships its own
shard). extra_config knobs: ``sim_write_gbps`` (default 5.0; <=0 =
infinite), ``sim_read_gbps`` (default = write), ``sim_op_latency_us``
(default 100, applied to exists queries too).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, List, Optional

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)

logger = logging.getLogger(__name__)


class SimHiCacheStorage(HiCacheStorage):
    def __init__(self, storage_config: HiCacheStorageConfig):
        extra = storage_config.extra_config or {}
        self.write_gbps = float(extra.get("sim_write_gbps", 5.0))
        self.read_gbps = float(extra.get("sim_read_gbps", self.write_gbps))
        self.op_latency_s = float(extra.get("sim_op_latency_us", 100.0)) * 1e-6
        # Scoped key -> True. Keys only; there are no bytes to store.
        self._keys: set[str] = set()
        self._lock = threading.Lock()
        logger.info(
            "SimHiCacheStorage: write=%.2f GB/s read=%.2f GB/s latency=%.0fus "
            "(per rank; <=0 GB/s = infinite)",
            self.write_gbps,
            self.read_gbps,
            self.op_latency_s * 1e6,
        )

    # ---- timing model ----

    def _sleep_io(self, num_bytes: int, gbps: float) -> None:
        delay = self.op_latency_s
        if gbps > 0:
            delay += num_bytes / (gbps * 1e9)
        if delay > 0:
            time.sleep(delay)

    def _pool_bytes(self, name: PoolName, num_slots: int) -> int:
        return num_slots * self.registered_pools[name].size_per_token

    @staticmethod
    def _scoped(name: PoolName, key: str) -> str:
        return key if name == PoolName.KV else f"{key}.{name}"

    # ---- single-key surface (generic controller paths) ----

    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        with self._lock:
            present = key in self._keys
        return target_location if present else None

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        with self._lock:
            self._keys.add(key)
        return True

    def exists(self, key: str) -> bool:
        with self._lock:
            return key in self._keys

    # ---- batch v0/v1 (generic page funcs) ----

    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None]:
        locations = target_locations or [None] * len(keys)
        with self._lock:
            present = [k in self._keys for k in keys]
        num_bytes = sum(
            loc.numel() * loc.element_size()
            for loc, hit in zip(locations, present)
            if hit and loc is not None
        )
        self._sleep_io(num_bytes, self.read_gbps)
        return [loc if hit else None for loc, hit in zip(locations, present)]

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        num_bytes = sum(v.numel() * v.element_size() for v in values or ())
        self._sleep_io(num_bytes, self.write_gbps)
        with self._lock:
            self._keys.update(keys)
        return True

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        with self._lock:
            present = [k in self._keys for k in keys]
        hit_slots = (len(host_indices) // max(1, len(keys))) * sum(present)
        self._sleep_io(hit_slots * self.mem_pool_host.size_per_token, self.read_gbps)
        return present

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        self._sleep_io(
            len(host_indices) * self.mem_pool_host.size_per_token, self.write_gbps
        )
        with self._lock:
            self._keys.update(keys)
        return [True] * len(keys)

    # ---- batch v2 (hybrid multi-pool paths) ----

    def batch_exists(
        self,
        keys: List[str],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> int:
        self._sleep_io(0, self.read_gbps)
        with self._lock:
            for i, key in enumerate(keys):
                if key not in self._keys:
                    return i
        return len(keys)

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        """Same fold semantics as HiCacheFile.batch_exists_v2, over the
        in-memory key set."""
        self._sleep_io(0, self.read_gbps)
        with self._lock:
            snapshot = self._keys.copy()

        kv_pages = next(
            (i for i in range(len(keys)) if keys[i] not in snapshot), len(keys)
        )
        hit_count: dict[str, int] = {PoolName.KV: kv_pages} if kv_pages else {}
        final_pages = kv_pages

        for transfer in pool_transfers or []:
            if final_pages == 0:
                break
            name = transfer.name
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                boundary = next(
                    (
                        i
                        for i in range(kv_pages)
                        if self._scoped(name, keys[i]) not in snapshot
                    ),
                    kv_pages,
                )
            else:  # trailing_pages
                trailing = max(1, len(transfer.keys) if transfer.keys else 1)
                boundary = 0
                for prefix_len in range(kv_pages, 0, -1):
                    if all(
                        self._scoped(name, keys[i]) in snapshot
                        for i in range(max(0, prefix_len - trailing), prefix_len)
                    ):
                        boundary = prefix_len
                        break
            if boundary:
                hit_count[name] = boundary
            final_pages = min(final_pages, boundary)

        return PoolTransferResult(final_pages, hit_count)

    def _batch_v2(
        self, transfers: List[PoolTransfer], gbps: float, record: bool
    ) -> dict[str, List[bool]]:
        results: dict[str, List[bool]] = {}
        num_bytes = 0
        for t in transfers:
            t_keys = t.keys or []
            if t.host_indices is not None:
                num_bytes += self._pool_bytes(t.name, len(t.host_indices))
            scoped = [self._scoped(t.name, k) for k in t_keys]
            with self._lock:
                if record:
                    self._keys.update(scoped)
                    results[t.name] = [True] * len(t_keys)
                else:
                    results[t.name] = [k in self._keys for k in scoped]
        self._sleep_io(num_bytes, gbps)
        return results

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        return self._batch_v2(transfers, self.read_gbps, record=False)

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        return self._batch_v2(transfers, self.write_gbps, record=True)

    # ---- misc ----

    def clear(self) -> bool:
        with self._lock:
            self._keys.clear()
        return True

    def get_stats(self):
        return None


# =============================================================================
# Decode-node DRAM victim L3 tier, write-behind (SGLANG_K31_VICTIM_L3=1 with
# SGLANG_K31_VICTIM_L3_REV=13; default off).
#
# Prefill side (HiCache backend "dynamic" -> VictimL3Storage): every few passes
# the radix cache walks the next slice of host eviction and hands each cold
# chain to submit_op as one L3Op (its pages and the KDA states it holds). A
# per-rank writer thread RDMA-writes the op straight from the host pool, whose
# buffers are registered with the transport (Mooncake TransferEngine, one
# rail-matched device per rank, P2P handshake; pinned staging is the fallback),
# into this rank's 2 MiB blocks of decode-node DRAM and commits the whole op to
# an index kept off the cyclic GC. A host page freed between the walk and the
# end of its transfer voids the op (per-page epochs). HiCache's existing arrival prefetch (exists -> MIN over ranks -> get
# into host pages -> load-back) reads ops back. A miss, a transfer error or a
# fingerprint mismatch reads as a miss (recompute).
#
# Decode side (SGLANG_K31_VICTIM_L3_LENDER_GIB=G): one lender process per
# socket allocates G GiB bound to that socket, registers it on every listed
# RDMA device and publishes itself in a shared registry directory.
#
# It lives in this module because the overlay rule allows no new files.
# =============================================================================

import collections
import concurrent.futures
import contextlib
import ctypes
import glob
import json
import mmap
import os
import platform
import queue
import socket
import sys
import uuid
import zlib
import itertools

_V = "SGLANG_K31_VICTIM_L3"
_VLOG = logging.getLogger("sglang.k31.victim_l3")


def _venv(name: str, default: str) -> str:
    return os.environ.get(f"{_V}_{name}", default)


def victim_l3_requested() -> bool:
    """SGLANG_K31_VICTIM_L3=1 on this (prefill) process."""
    return os.environ.get(_V, "0") == "1"


_ACTIVE_VICTIM: Optional["VictimL3Storage"] = None

# Full (generation 2) cyclic GC collections in this process, counted for the window line
# only: n, total seconds, max seconds since the last window; never changes behaviour.
_GC2 = {"n": 0, "total": 0.0, "max": 0.0, "t0": 0.0, "installed": False}


# Cyclic-GC time of any generation on the current thread, read by the slow-hook breakdown.
_GC_TL = threading.local()


def _gc_thread_ms() -> float:
    return getattr(_GC_TL, "ms", 0.0)


def _gc2_callback(phase, info) -> None:
    if phase == "start":
        _GC_TL.t = time.perf_counter()
    elif getattr(_GC_TL, "t", 0.0):
        _GC_TL.ms = _gc_thread_ms() + (time.perf_counter() - _GC_TL.t) * 1e3
        _GC_TL.t = 0.0
    if info.get("generation") != 2:
        return
    if phase == "start":
        _GC2["t0"] = time.perf_counter()
    elif _GC2["t0"]:
        dt = time.perf_counter() - _GC2["t0"]
        _GC2["t0"] = 0.0
        _GC2["n"] += 1
        _GC2["total"] += dt
        _GC2["max"] = max(_GC2["max"], dt)


def _gc2_install() -> None:
    if not _GC2["installed"]:
        import gc

        gc.callbacks.append(_gc2_callback)
        _GC2["installed"] = True


def _gc2_take() -> tuple:
    """(n, total ms, max ms) since the last call."""
    out = (_GC2["n"], _GC2["total"] * 1e3, _GC2["max"] * 1e3)
    _GC2.update(n=0, total=0.0, max=0.0)
    return out


def victim_l3_backend() -> Optional["VictimL3Storage"]:
    """The process's attached victim tier, or None (flag off / not attached)."""
    return _ACTIVE_VICTIM


def _space_of(pool_name) -> str:
    """Index space a pool's host indices live in (KV-derived sidecars share KV's)."""
    name = str(getattr(pool_name, "value", pool_name))
    if name in ("kv", "indexer", "draft", "draft_indexer"):
        return "kv"
    return name


def _pool_str(pool_name) -> str:
    return str(getattr(pool_name, "value", pool_name))


def _parallel_copy(pairs, executor, min_split=8 << 20):
    """memmove every (dst, src, nbytes); ctypes releases the GIL, so big batches
    are split across the executor's threads."""
    total = sum(n for _, _, n in pairs)
    if executor is None or total < min_split or len(pairs) == 1 and total < 4 * min_split:
        for dst, src, n in pairs:
            ctypes.memmove(dst, src, n)
        return
    nworkers = executor._max_workers  # noqa: SLF001
    target = max(min_split, total // nworkers)
    chunks, cur, cur_b = [], [], 0
    for dst, src, n in pairs:
        # Split single huge objects (KDA state, ~56 MB) so they parallelize too.
        off = 0
        while off < n:
            take = min(n - off, target - cur_b)
            cur.append((dst + off, src + off, take))
            cur_b += take
            off += take
            if cur_b >= target:
                chunks.append(cur)
                cur, cur_b = [], 0
    if cur:
        chunks.append(cur)

    def run(chunk):
        for d, s, k in chunk:
            ctypes.memmove(d, s, k)

    list(executor.map(run, chunks))


# ---------------------------------------------------------------------------
# Transports
# ---------------------------------------------------------------------------


class _VictimTransport:
    """write/read return 0 on success, non-zero on any failure."""

    name = "base"

    def register(self, ptr: int, size: int) -> None:  # pragma: no cover
        raise NotImplementedError

    def write(self, session, local_ptrs, remote_ptrs, sizes) -> int:  # pragma: no cover
        raise NotImplementedError

    def read(self, session, local_ptrs, remote_ptrs, sizes) -> int:  # pragma: no cover
        raise NotImplementedError


_TE_ENV_LOCK = threading.Lock()


class _MooncakeVictimTransport(_VictimTransport):
    """One TransferEngine on one RDMA device (rail-matched to the lenders'
    engine on the same device). MC_FORCE_MNNVL is masked during init: host DRAM
    cannot ride Mooncake's NVLink transport."""

    name = "mooncake-rdma"

    def __init__(self, local_ip: str, device: str):
        from mooncake.engine import TransferEngine

        # A-165: Mooncake RDMA fails ("Warmup put failed") under MC_FORCE_MNNVL=1,
        # which the PD path needs. The mask covers only this engine's init (its
        # transport is chosen there), under a lock, and is restored at once.
        with _TE_ENV_LOCK:
            saved = {k: os.environ.pop(k) for k in ("MC_FORCE_MNNVL",) if k in os.environ}
            had_disc = "MC_MS_AUTO_DISC" in os.environ
            os.environ.setdefault("MC_MS_AUTO_DISC", "0")
            try:
                self.te = TransferEngine()
                rc = self.te.initialize(local_ip, "P2PHANDSHAKE", "rdma", device)
            finally:
                os.environ.update(saved)
                if not had_disc:
                    os.environ.pop("MC_MS_AUTO_DISC", None)
        self.masked_mnnvl = bool(saved)
        if rc != 0:
            raise RuntimeError(f"victim-L3 TransferEngine.initialize rc={rc} dev={device}")
        self.device = device
        self.session = f"{local_ip}:{self.te.get_rpc_port()}"

    def register(self, ptr: int, size: int) -> None:
        rc = self.te.register_memory(ptr, size)
        if rc != 0:
            raise RuntimeError(f"victim-L3 register_memory rc={rc}")

    def write(self, session, local_ptrs, remote_ptrs, sizes) -> int:
        return self.te.batch_transfer_sync_write(session, local_ptrs, remote_ptrs, sizes)

    def read(self, session, local_ptrs, remote_ptrs, sizes) -> int:
        return self.te.batch_transfer_sync_read(session, local_ptrs, remote_ptrs, sizes)


_IOV_MAX = 1024
_VM = {}


def _vm_copy(local_ptrs, remote_ptrs, sizes, write: bool) -> bool:
    """Copy a scatter list inside this process with one process_vm_writev/readv per 1024 entries:
    one GIL release per call, like one Mooncake batch transfer. False where unavailable."""
    if "fn" not in _VM:
        _VM["fn"] = None
        if sys.platform.startswith("linux"):
            try:
                libc = ctypes.CDLL(None, use_errno=True)
                fns = (libc.process_vm_readv, libc.process_vm_writev)
                for f in fns:
                    f.restype = ctypes.c_ssize_t
                    f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
                                  ctypes.c_ulong]
                _VM["fn"] = fns
            except (OSError, AttributeError):
                pass
    if _VM["fn"] is None:
        return False
    fn, pid = _VM["fn"][1 if write else 0], os.getpid()
    lp, rp, n = (np.asarray(x, np.uint64) for x in (local_ptrs, remote_ptrs, sizes))
    for a in range(0, n.size, _IOV_MAX):
        b = min(n.size, a + _IOV_MAX)
        liov = np.empty((b - a, 2), np.uint64)
        riov = np.empty((b - a, 2), np.uint64)
        liov[:, 0], liov[:, 1], riov[:, 0], riov[:, 1] = lp[a:b], n[a:b], rp[a:b], n[a:b]
        want = int(n[a:b].sum())
        got = fn(pid, liov.ctypes.data, b - a, riov.ctypes.data, b - a, 0)
        if got != want:
            if a == 0 and got < 0:
                _VM["fn"] = None  # not permitted here: memmove from now on
                return False
            raise OSError(ctypes.get_errno(), f"process_vm copy {got}/{want}")
    return True


class _LocalVictimTransport(_VictimTransport):
    """In-process stand-in for tests and CPU checks: a session is a local
    buffer; faults can be injected per session (dead store) or per call."""

    name = "local"

    def __init__(self):
        self.segments: dict[str, tuple[int, int]] = {}
        self.dead: set[str] = set()
        self.fail_next_ops = 0
        self.ops = 0

    def add_segment(self, session: str, base: int, size: int) -> None:
        self.segments[session] = (base, size)

    def register(self, ptr: int, size: int) -> None:
        return None

    def _io(self, session, local_ptrs, remote_ptrs, sizes, write: bool) -> int:
        self.ops += 1
        if session in self.dead or session not in self.segments:
            return -1
        if self.fail_next_ops > 0:
            self.fail_next_ops -= 1
            return -2
        base, size = self.segments[session]
        rp_a, n_a = np.asarray(remote_ptrs, np.int64), np.asarray(sizes, np.int64)
        if rp_a.size and (rp_a.min() < base or int((rp_a + n_a).max()) > base + size):
            return -3
        if _vm_copy(local_ptrs, remote_ptrs, sizes, write):
            return 0
        for lp, rp, n in zip(local_ptrs, remote_ptrs, sizes):
            if write:
                ctypes.memmove(rp, lp, n)
            else:
                ctypes.memmove(lp, rp, n)
        return 0

    def write(self, session, local_ptrs, remote_ptrs, sizes) -> int:
        return self._io(session, local_ptrs, remote_ptrs, sizes, True)

    def read(self, session, local_ptrs, remote_ptrs, sizes) -> int:
        return self._io(session, local_ptrs, remote_ptrs, sizes, False)


# ---------------------------------------------------------------------------
# Registry (lenders publish JSON files; prefill ranks claim partition slots)
# ---------------------------------------------------------------------------


def _atomic_write_json(path: str, obj: dict) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _read_lenders(registry: str) -> list[dict]:
    out = []
    for path in sorted(glob.glob(os.path.join(registry, "lender-*.json"))):
        try:
            with open(path) as f:
                out.append(json.load(f))
        except (OSError, ValueError):
            continue
    out.sort(key=lambda d: (d.get("host", ""), int(d.get("socket", 0))))
    return out


def _claim_slot(registry: str, sharers: int, ident: str) -> int:
    """Claim the lowest free partition slot (O_EXCL file create). One per
    process: prefill workers x PP stages x TP ranks share the lenders."""
    for slot in range(sharers):
        path = os.path.join(registry, f"claim-{slot:04d}")
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w") as f:
            f.write(ident)
        return slot
    raise RuntimeError(f"victim-L3: all {sharers} partition slots in {registry} are claimed")


# ---------------------------------------------------------------------------
# Remote arena: fixed-size object slots per pool, interleaved over segments
# ---------------------------------------------------------------------------


class _VSegment:
    __slots__ = ("idx", "lender", "session", "base", "length", "token_addr",
                 "token", "healthy", "errors", "down_t")

    def __init__(self, idx, lender, session, base, length, token_addr, token):
        self.idx, self.lender, self.session = idx, lender, session
        self.base, self.length = base, length
        self.token_addr, self.token = token_addr, token
        self.healthy, self.errors, self.down_t = True, 0, 0.0



# ---------------------------------------------------------------------------
# Write-behind tier: ops, epochs, pacing, block arena, op index
# ---------------------------------------------------------------------------

import numpy as np

_BLOCK = 2 << 20


def _as_np(indices) -> np.ndarray:
    if isinstance(indices, torch.Tensor):
        if indices.device.type == "cpu" and indices.dtype == torch.int64 and not indices.requires_grad:
            # No torch op: each one drops the GIL, and the epoch bump runs on the scheduler thread.
            return indices.numpy().reshape(-1)
        return indices.detach().reshape(-1).to("cpu", torch.int64).numpy()
    return np.asarray(indices, dtype=np.int64).reshape(-1)


def _thread_cpu() -> Optional[int]:
    """CPU the calling thread last ran on (Linux /proc field 39), else None."""
    try:
        with open("/proc/thread-self/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[36])
    except (OSError, ValueError, IndexError):
        return None


def _cpu_package(cpu: int) -> int:
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id") as f:
            return int(f.read())
    except (OSError, ValueError):
        return -1


def _cpu_siblings(cpu: int) -> list:
    """Hardware threads sharing `cpu`'s core (Linux topology list, e.g. "10,186" or "10-11")."""
    try:
        with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
            out = []
            for part in f.read().strip().split(","):
                lo, _, hi = part.partition("-")
                out.extend(range(int(lo), int(hi or lo) + 1))
            return out
    except (OSError, ValueError):
        return []


def _near_cpu(cpu: int, allowed: set) -> int:
    """`cpu`'s SMT sibling if allowed (shared L1/L2 across GIL hand-offs), else the allowed CPU on
    its package numerically closest to it, else the closest."""
    sib = [c for c in _cpu_siblings(cpu) if c != cpu and c in allowed]
    if sib:
        return sib[0]
    pkg = _cpu_package(cpu)
    same = [c for c in allowed if _cpu_package(c) == pkg] or list(allowed)
    return min(same, key=lambda c: (abs(c - cpu), c))


def _gil_yield() -> None:
    """Writer thread: let a waiting scheduler thread take the GIL between phases, so a forced
    switch costs it one short slice rather than the whole op's Python."""
    time.sleep(0)


_FENCE_LOCK = threading.Lock()


def _full_barrier() -> None:
    # A mutex acquire/release pair is a full fence on ARM (pthread); orders the
    # staged copy before the second epoch read.
    _FENCE_LOCK.acquire()
    _FENCE_LOCK.release()


def _coalesce(comps) -> list:
    """(ptr, size) runs with adjacent ones merged, so a page_first page is one memmove."""
    out = []
    for p, z in comps:
        p, z = int(p), int(z)
        if out and out[-1][0] + out[-1][1] == p:
            out[-1][1] += z
        else:
            out.append([p, z])
    return out


class L3Op:
    """One write-behind op: every page of a cold chain (path order, root-most first) with the
    KDA states its nodes hold. Built on the scheduler thread at the walk (walk mode) or on the
    writer from an eviction record (evict mode); the writer copies, writes and commits it whole."""

    __slots__ = ("walk_no", "op_seq", "source", "parent_key", "page_keys", "kv_host_indices",
                 "state_keys", "state_host_indices", "d2h_event", "t_enq", "page_epochs",
                 "state_epochs", "nbytes", "deferred", "fate", "shallow", "cold")

    def __init__(self, *, walk_no: int, op_seq: int, source: str, parent_key: Optional[str],
                 page_keys, kv_host_indices, state_keys=(), state_host_indices=None,
                 d2h_event=None):
        self.walk_no, self.op_seq, self.source = int(walk_no), int(op_seq), source
        self.parent_key = parent_key
        self.page_keys = list(page_keys)
        self.kv_host_indices = kv_host_indices
        self.state_keys = list(state_keys)
        self.state_host_indices = state_host_indices
        self.d2h_event = d2h_event
        self.t_enq = 0.0
        self.page_epochs: Optional[np.ndarray] = None
        self.state_epochs: Optional[np.ndarray] = None
        self.nbytes = 0
        self.deferred = False
        self.fate: Optional[str] = None  # why the writer ended it without a commit (lookup verdicts)
        self.shallow = isinstance(page_keys, L3ShallowKeys)
        self.cold = isinstance(page_keys, L3ColdKeys)


class L3ShallowKeys(list):
    """An evict record's page keys when its tip is under MIN_TIP_TOKENS from the root."""


class L3ColdKeys(list):
    """An evict record's page keys when a U2 sub-agent mark named its tip (U2_COLD): the op is
    committed at the LRU's cold end."""


class L3ShallowColdKeys(L3ShallowKeys, L3ColdKeys):
    """Both marks."""


class _ColdMark(tuple):
    """U2_COLD, evict queue item in a record's shape: (None, page keys, None, None, 0 bytes, 0, t,
    None). The writer demotes the ops holding these keys, after every record queued before it."""


class _HostEpochs:
    """Per-host-page counter of one index space; the writer compares a page's value before and
    after its copy. Walk mode: a uint32 bumped at the top of every host free on the freeing
    thread. Evict mode: an int64 allocation stamp, set to a global sequence number when the
    page is allocated (before any D2H can be issued into it). Only the allocating or freeing
    side grows the array; the writer reads a missing page as changed."""

    def __init__(self, n_pages: int, span: int, dtype=np.uint32):
        self.span = max(1, int(span))
        self.arr = np.zeros(max(1, int(n_pages)), dtype=dtype)
        self.grows = 0

    def page_ids(self, indices) -> np.ndarray:
        flat = _as_np(indices)
        if self.span == 1 or flat.size == 0:
            return flat
        if flat.size % self.span == 0:
            # First and last index of every page-sized stride: whole pages give one id twice,
            # a free that is not page-aligned still marks both pages a stride touches.
            return np.concatenate((flat[:: self.span], flat[self.span - 1:: self.span])) // self.span
        return flat // self.span

    def _fit(self, top: int) -> None:
        if top >= self.arr.size:
            grown = np.zeros(max(top + 1, 2 * self.arr.size), dtype=np.uint32)
            grown[: self.arr.size] = self.arr
            self.arr = grown
            self.grows += 1

    def bump(self, indices) -> None:
        ids = self.page_ids(indices)
        if ids.size:
            self._fit(int(ids.max()))
            self.arr[ids] += 1  # a repeated id bumps once; only a change is read

    def bump_all(self) -> None:
        self.arr += 1

    def stamp(self, indices, seq: int) -> None:
        """Evict mode: these pages were just allocated at sequence number seq."""
        ids = self.page_ids(indices)
        if ids.size:
            self._fit(int(ids.max()))
            self.arr[ids] = seq

    def stamp_all(self, seq: int) -> None:
        self.arr[:] = seq

    def read(self, ids: np.ndarray) -> Optional[np.ndarray]:
        """Writer thread: current values, or None if a page lies past the array (never grows it)."""
        arr = self.arr
        if ids.size and (int(ids.max()) >= arr.size or int(ids.min()) < 0):
            return None
        return arr[ids]

    def gather(self, ids: np.ndarray) -> np.ndarray:
        """Walk-time values (scheduler thread)."""
        if ids.size:
            self._fit(int(ids.max()))
        return self.arr[ids]

    def unchanged(self, ids: np.ndarray, want: np.ndarray) -> bool:
        """Writer thread: never grows the array."""
        arr = self.arr
        if ids.size and int(ids.max()) >= arr.size:
            return False
        return bool(np.array_equal(arr[ids], want))


class _Pacer:
    """Bytes/s pacing that delays and never refuses; up to burst_s of rate goes at once.
    Writer thread only."""

    def __init__(self, rate_bps: float, burst_s: float = 0.25):
        self.rate = float(rate_bps)
        self.burst = float(burst_s)
        self.t = 0.0

    def delay(self, nbytes: int, now: Optional[float] = None) -> float:
        if self.rate <= 0:
            return 0.0
        now = time.monotonic() if now is None else now
        self.t = max(self.t, now - self.burst) + nbytes / self.rate
        return max(0.0, self.t - now)


# ---------------------------------------------------------------------------
# Zero-copy writes and reads: registered host memory, numpy pointer math
# ---------------------------------------------------------------------------

_MAX_MR_BYTES = int(float(os.environ.get("SGLANG_K31_VICTIM_L3_MAX_MR_GIB", "1024")) * 2**30)
_FP_N = 64  # bytes hashed at each end of an object (an identity check; VERIFY=1 hashes all)
_FP_W = np.random.default_rng(0x5EED1E55).integers(1, 1 << 63, size=2 * _FP_N, dtype=np.uint64) | np.uint64(1)


def _pool_buffers(pool) -> list:
    """Host tensors behind a pool, as the Mooncake store registers them
    (get_hybrid_pool_buffer, else kv_buffer); any CPU tensor attribute otherwise."""
    get = getattr(pool, "get_hybrid_pool_buffer", None)
    bufs = get() if callable(get) else getattr(pool, "kv_buffer", None)
    if bufs is None:
        bufs = []
        for v in vars(pool).values():
            bufs.extend(v if isinstance(v, (list, tuple)) else [v])
    elif not isinstance(bufs, (list, tuple)):
        bufs = [bufs]
    return [t for t in bufs if isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.numel() > 0]


class _ByteViews:
    """numpy uint8 views over known address ranges (registered host buffers, staging), for
    reading object edges by absolute address without a Python call per object."""

    def __init__(self):
        self.starts = np.zeros(0, np.int64)
        self.ends = np.zeros(0, np.int64)
        self.views: list = []
        self.lo = 0
        self.span = np.zeros(0, np.uint8)

    def add(self, ptr: int, size: int) -> None:
        ptr, size = int(ptr), int(size)
        if size <= 0 or any(s <= ptr and ptr + size <= e for s, e in zip(self.starts, self.ends)):
            return
        view = np.frombuffer((ctypes.c_uint8 * size).from_address(ptr), dtype=np.uint8)
        order = np.argsort(np.append(self.starts, ptr), kind="stable")
        self.starts = np.append(self.starts, ptr)[order]
        self.ends = np.append(self.ends, ptr + size)[order]
        views = self.views + [view]
        self.views = [views[i] for i in order]
        # One view over [first start, last end): never read outside the added ranges.
        self.lo = int(self.starts[0])
        self.span = np.frombuffer((ctypes.c_uint8 * (int(self.ends.max()) - self.lo)).from_address(self.lo),
                                  dtype=np.uint8)

    def which(self, addrs: np.ndarray, lens: np.ndarray) -> Optional[np.ndarray]:
        """Index of the range holding each [addr, addr + len), or None if any is outside."""
        r = np.searchsorted(self.starts, addrs, side="right") - 1
        if r.size and (r.min() < 0 or bool((addrs + lens > self.ends[np.maximum(r, 0)]).any())):
            return None
        return r

    def gather_known(self, addrs: np.ndarray, k: int) -> np.ndarray:
        """(n, k) bytes at each address; the caller has proven every [addr, addr + k) lies in an
        added range (one view spans them all, so this is one fancy index)."""
        return self.span[(addrs - self.lo)[:, None] + np.arange(k, dtype=np.int64)]


def _key_hashes(keys, salt: int) -> np.ndarray:
    h = np.fromiter((hash(k) for k in keys), dtype=np.int64, count=len(keys)).view(np.uint64)
    return h ^ np.uint64(salt & 0xFFFFFFFFFFFFFFFF)


def _fp_batch(views: _ByteViews, objs: list) -> list:
    """uint32 fingerprints for several object groups at once; group g is (ptrs (n, k), sizes (k,),
    key hashes (n,), full keys or None): object i is components ptrs[i, :] in order. Hashes the
    first and last _FP_N bytes of each object's byte stream with its key hash and size, so writer
    and reader agree whatever the component split; full keys (VERIFY=1) hash every byte instead.
    Every address must lie in a range of `views` (the callers check coverage first)."""
    out: list = [None] * len(objs)
    fast, heads, tails, kh, tot = [], [], [], [], []
    for g, (ptrs, sizes, keyh, full_keys) in enumerate(objs):
        zl = sizes.tolist()
        total = sum(zl)
        if full_keys is not None:
            fp = np.empty(ptrs.shape[0], np.uint32)
            for i in range(ptrs.shape[0]):
                h = zlib.crc32(full_keys[i].encode())
                for p, z in zip(ptrs[i].tolist(), zl):
                    h = zlib.crc32((ctypes.c_char * z).from_address(p), h)
                fp[i] = h ^ (total & 0xFFFFFFFF)
            out[g] = fp
        elif zl[0] >= _FP_N and zl[-1] >= _FP_N:
            fast.append((g, ptrs.shape[0]))
            heads.append(ptrs[:, 0])
            tails.append(ptrs[:, -1] + (zl[-1] - _FP_N))
            kh.append(keyh)
            tot.append(np.full(ptrs.shape[0], total, np.uint64))
        else:  # an object or an end component under _FP_N bytes: walk its stream
            k, n = min(_FP_N, total), ptrs.shape[0]
            head, tail = np.zeros((n, _FP_N), np.uint8), np.zeros((n, _FP_N), np.uint8)
            for i in range(n):
                b = b"".join(ctypes.string_at(p, z) for p, z in zip(ptrs[i].tolist(), zl))
                head[i, :k] = np.frombuffer(b[:k], np.uint8)
                tail[i, :k] = np.frombuffer(b[-k:], np.uint8)
            out[g] = _fp_mix(head, tail, keyh, np.uint64(total))
    if fast:
        n = sum(m for _, m in fast)
        edges = views.gather_known(np.concatenate(heads + tails), _FP_N)
        fp = _fp_mix(edges[:n], edges[n:], np.concatenate(kh), np.concatenate(tot))
        at = 0
        for g, m in fast:
            out[g] = fp[at:at + m]
            at += m
    return out


def _fp_mix(head: np.ndarray, tail: np.ndarray, keyh: np.ndarray, total) -> np.ndarray:
    h = (head.astype(np.uint64) * _FP_W[:_FP_N]).sum(axis=1) + (tail.astype(np.uint64) * _FP_W[_FP_N:]).sum(axis=1)
    h ^= keyh ^ total
    h ^= h >> np.uint64(29)
    return (h & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def _fp_objects(views: _ByteViews, ptrs: np.ndarray, sizes: np.ndarray, keyh: np.ndarray,
                full_keys=None) -> np.ndarray:
    return _fp_batch(views, [(ptrs, sizes, keyh, full_keys)])[0]


class _HostLayout:
    """Component c of page (or slot) id lives at base[c] + id * stride[c], size[c] bytes: the
    page-first host pools' get_page_buffer_meta, learned from the pool itself at a spread of ids
    and spot-checked against it on every op. Lets the writer build an op's pointers with numpy
    instead of the pool's per-index Python (MLA's indices.tolist() over every logical index)."""

    __slots__ = ("base", "stride", "size", "n_ids", "span", "total", "coff")

    def __init__(self, base, stride, size, n_ids, span):
        self.base, self.stride, self.size, self.n_ids, self.span = base, stride, size, n_ids, span
        self.total = int(size.sum())
        self.coff = np.concatenate(([0], np.cumsum(size)[:-1])).astype(np.int64)  # component offsets

    @staticmethod
    def meta(pool, ids: np.ndarray, span: int) -> tuple:
        """The pool's own (ptrs (n, k), sizes (k,)) for whole pages (or slots) `ids`."""
        idx = torch.from_numpy((ids[:, None] * span + np.arange(span, dtype=np.int64)).reshape(-1))
        p, z = pool.get_page_buffer_meta(idx)
        p, z = np.asarray(p, np.int64), np.asarray(z, np.int64)
        k = p.size // max(1, ids.size)
        if k == 0 or p.size != k * ids.size:
            raise ValueError("pool meta is not a fixed number of components per page")
        z = z.reshape(ids.size, k)
        if not (z == z[0]).all():
            raise ValueError("component sizes differ between pages")
        return p.reshape(ids.size, k), z[0].copy()

    @classmethod
    def learn(cls, pool, span: int, n_ids: int) -> tuple:
        """(layout, None) or (None, why)."""
        if getattr(pool, "_shared_backing", None) is not None:
            return None, "translated"  # unified page envelopes move under compaction
        if n_ids < 2:
            return None, "too small"
        ids = np.unique(np.array([0, 1, 2, 3, n_ids // 3, n_ids // 2, n_ids - 2, n_ids - 1], np.int64))
        ids = ids[(ids >= 0) & (ids < n_ids)]
        try:
            P, z = cls.meta(pool, ids, span)
        except Exception as e:  # noqa: BLE001
            return None, f"meta: {e!r}"
        stride = P[1] - P[0]
        base = P[0] - ids[0] * stride
        if not (base[None, :] + ids[:, None] * stride[None, :] == P).all():
            return None, "not affine"
        return cls(base, stride, z, int(n_ids), int(span)), None

    def ptrs(self, ids: np.ndarray) -> np.ndarray:
        return self.base[None, :] + ids[:, None] * self.stride[None, :]

    def check(self, pool, i: int) -> bool:
        ids = np.array([i], np.int64)
        try:
            P, z = self.meta(pool, ids, self.span)
        except Exception:  # noqa: BLE001
            return False
        return bool(np.array_equal(P, self.ptrs(ids)) and np.array_equal(z, self.size))


def _split_pieces(blocks: np.ndarray, soff: np.ndarray, ln: np.ndarray, src: np.ndarray, addr: np.ndarray,
                  seg_of: np.ndarray, block: int = _BLOCK) -> tuple:
    """Cut component j (stream bytes [soff[j], soff[j] + ln[j]) at local address src[j]) at the
    2 MiB block boundaries of `blocks`: (component of each piece, segment, local, remote, bytes)."""
    first = soff // block
    cnt = (soff + ln - 1) // block - first + 1
    if int(cnt.max(initial=1)) == 1:
        rep = np.arange(soff.size)
        bi, ps, pe = first, soff, soff + ln
    else:
        rep = np.repeat(np.arange(soff.size), cnt)
        k = np.arange(rep.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        bi = first[rep] + k
        ps = np.maximum(soff[rep], bi * block)
        pe = np.minimum(soff[rep] + ln[rep], (bi + 1) * block)
    blk = blocks[bi]
    return rep, seg_of[blk], src[rep] + (ps - soff[rep]), addr[blk] + (ps - bi * block), pe - ps, ps


class _BlockArena:
    """Fixed 2 MiB blocks over this rank's lender slices. The free stack interleaves segments,
    so an op's blocks spread round-robin over the rails; blocks of a segment that is down are
    parked until it is back. Callers hold the index lock."""

    def __init__(self, segments, block: int = _BLOCK):
        self.block = block
        per = np.array([s.length // block for s in segments], dtype=np.int64)
        seg_of = np.repeat(np.array([s.idx for s in segments], dtype=np.int64), per)
        k = np.concatenate([np.arange(p, dtype=np.int64) for p in per]) if len(per) else np.zeros(0, np.int64)
        order = np.lexsort((seg_of, k))  # stride-major, segment-minor
        bases = np.zeros(max([s.idx for s in segments], default=-1) + 1, dtype=np.int64)
        for s in segments:
            bases[s.idx] = s.base
        self.seg = seg_of[order].astype(np.int32)
        self.addr = bases[self.seg] + k[order] * block
        self.n = int(self.seg.size)
        self.stack = np.arange(self.n - 1, -1, -1, dtype=np.int32)  # pops block 0 first
        self.top = self.n
        self.parked: dict = {}

    def alloc(self, count: int, seg_ok: np.ndarray) -> Optional[np.ndarray]:
        got: list = []
        have = 0
        while have < count and self.top > 0:
            take = min(count - have, self.top)
            cand = self.stack[self.top - take: self.top].copy()
            self.top -= take
            ok = seg_ok[self.seg[cand]]
            if not ok.all():
                for b in cand[~ok].tolist():
                    self.parked.setdefault(int(self.seg[b]), []).append(b)
                cand = cand[ok]
            got.append(cand)
            have += int(cand.size)
        blocks = np.concatenate(got) if got else np.zeros(0, np.int32)
        if have < count:
            self.release(blocks)
            return None
        return blocks[::-1].copy()  # ascending stack order: interleaved segments

    def release(self, blocks: np.ndarray) -> None:
        n = int(blocks.size)
        if n:
            self.stack[self.top: self.top + n] = blocks[::-1]
            self.top += n

    def unpark(self, seg: int) -> int:
        blocks = self.parked.pop(seg, [])
        self.release(np.array(blocks, dtype=np.int32))
        return len(blocks)

    def extents(self, blocks: np.ndarray, off: int, n: int) -> list:
        """(segment, remote addr, bytes) covering op-stream bytes [off, off + n)."""
        out = []
        b = self.block
        while n > 0:
            i, o = divmod(off, b)
            take = min(n, b - o)
            blk = int(blocks[i])
            out.append((int(self.seg[blk]), int(self.addr[blk]) + o, take))
            off += take
            n -= take
        return out


class _Rows:
    """Preallocated object records with a free stack; grows by doubling (writer thread, under
    the index lock)."""

    def __init__(self, cap: int, width: int):
        cap = max(16, int(cap))
        self.op = np.zeros(cap, np.int32)
        self.off = np.zeros(cap, np.int64)
        self.fp = np.zeros((cap, max(1, width)), np.uint32)
        self.stack = np.arange(cap - 1, -1, -1, dtype=np.int64)
        self.top = cap

    def take(self) -> int:
        if self.top == 0:
            cap = self.op.size
            self.op = np.concatenate((self.op, np.zeros(cap, np.int32)))
            self.off = np.concatenate((self.off, np.zeros(cap, np.int64)))
            self.fp = np.concatenate((self.fp, np.zeros_like(self.fp)))
            stack = np.empty(2 * cap, np.int64)
            stack[:cap] = np.arange(2 * cap - 1, cap - 1, -1)
            self.stack, self.top = stack, cap
        self.top -= 1
        return int(self.stack[self.top])

    def take_many(self, n: int) -> np.ndarray:
        """n rows, the same ones n take() calls would return, in that order."""
        while self.top < n:
            cap = self.op.size
            self.op = np.concatenate((self.op, np.zeros(cap, np.int32)))
            self.off = np.concatenate((self.off, np.zeros(cap, np.int64)))
            self.fp = np.concatenate((self.fp, np.zeros_like(self.fp)))
            stack = np.empty(2 * cap, np.int64)
            stack[:self.top] = self.stack[:self.top]
            stack[self.top:self.top + cap] = np.arange(2 * cap - 1, cap - 1, -1)
            self.stack, self.top = stack, self.top + cap
        self.top -= n
        return self.stack[self.top:self.top + n][::-1].copy()

    def give_many(self, rows: np.ndarray) -> None:
        """Same stack state as give() of each row in order."""
        n = int(rows.size)
        self.stack[self.top:self.top + n] = rows
        self.top += n

    def give(self, row: int) -> None:
        self.stack[self.top] = row
        self.top += 1


class _OpIndex:
    """What L3 holds, off the cyclic GC: page key -> row and state key -> row (dicts of str to
    int) over numpy records, op records in numpy arrays and an op-granular LRU (doubly linked,
    cold end first). Per op only a tuple of its keys and an int32 block array are kept.
    Callers hold the backend's index lock."""

    def __init__(self, max_ops: int, n_kv_pools: int, page_cap: int = 1 << 16, state_cap: int = 1 << 12):
        self.max_ops = m = max(1, int(max_ops))
        self.H = m  # LRU sentinel
        self.prev = np.full(m + 1, m, np.int32)
        self.next = np.full(m + 1, m, np.int32)
        self.live = np.zeros(m, np.uint8)
        self.bad = np.zeros(m, np.uint8)
        self.gen = np.zeros(m, np.uint32)
        self.nbytes = np.zeros(m, np.int64)
        self.commit_t = np.zeros(m, np.float64)
        self.reads = np.zeros(m, np.int32)
        self.nstate = np.zeros(m, np.int32)
        self.nchild = np.zeros(m, np.int32)
        self.parent = np.full(m, -1, np.int32)
        self.parent_gen = np.zeros(m, np.uint32)
        self.pins = np.zeros(m, np.int32)
        self.grace = np.zeros(m, np.float64)
        self.cold = np.zeros(m, np.uint8)  # U2_COLD: committed or demoted as a finished sub-agent's
        self.blocks: list = [None] * m
        self.keys: list = [None] * m
        self.skeys: list = [None] * m
        self.pkey: list = [None] * m
        self.free_ops = np.arange(m - 1, -1, -1, dtype=np.int32)
        self.free_top = m
        self.page: dict = {}
        self.state: dict = {}
        self.pages = _Rows(page_cap, n_kv_pools)
        self.states = _Rows(state_cap, 1)
        self.kids: dict = {}  # parent key -> op id, or a tuple of op ids
        self.n_live = 0
        self.n_cold_warmed = 0  # U2_COLD: cold ops promoted because a live op linked under them
        self.used_blocks = 0

    # ---- LRU ----

    def _unlink(self, o: int) -> None:
        p, n = int(self.prev[o]), int(self.next[o])
        self.next[p] = n
        self.prev[n] = p

    def _push_hot(self, o: int) -> None:
        last = int(self.prev[self.H])
        self.next[last] = o
        self.prev[o] = last
        self.next[o] = self.H
        self.prev[self.H] = o

    def _push_cold(self, o: int) -> None:
        first = int(self.next[self.H])
        self.prev[first] = o
        self.next[o] = first
        self.prev[o] = self.H
        self.next[self.H] = o

    def touch_hot(self, o: int) -> None:
        self._unlink(o)
        self._push_hot(o)
        self.cold[o] = 0

    def demote(self, o: int, grace_until: float) -> None:
        self._unlink(o)
        self._push_cold(o)
        self.grace[o] = grace_until

    def lru_order(self) -> list:
        out, o = [], int(self.next[self.H])
        while o != self.H:
            out.append(o)
            o = int(self.next[o])
        return out

    # ---- links ----

    def _kids_of(self, key) -> tuple:
        k = self.kids.get(key)
        if k is None:
            return ()
        return k if isinstance(k, tuple) else (k,)

    def _kid_add(self, key, o: int) -> None:
        k = self._kids_of(key)
        if o not in k:
            self.kids[key] = o if not k else k + (o,)

    def _kid_del(self, key, o: int) -> None:
        rest = tuple(c for c in self._kids_of(key) if c != o)
        if not rest:
            self.kids.pop(key, None)
        else:
            self.kids[key] = rest[0] if len(rest) == 1 else rest

    def has_kids(self, key) -> bool:
        return key in self.kids

    def has_live_kids(self, key) -> bool:
        """U2_COLD: a live non-cold op hangs under this key; a cold op must never parent one."""
        return any(self.live[c] and not self.cold[c] for c in self._kids_of(key))

    def _warm_cold_path(self, o: int) -> None:
        """U2_COLD: a live op linked under cold op o; promote o and its cold ancestors."""
        while o >= 0 and self.cold[o]:
            self.touch_hot(o)
            self.n_cold_warmed += 1
            o = int(self.parent[o]) if self._linked(o) else -1

    def _linked(self, o: int) -> bool:
        p = int(self.parent[o])
        return p >= 0 and bool(self.live[p]) and self.gen[p] == self.parent_gen[o]

    def _link(self, child: int, parent: int) -> None:
        self.parent[child] = parent
        self.parent_gen[child] = self.gen[parent]
        self.nchild[parent] += 1

    # ---- lookups ----

    def usable(self, o: int) -> bool:
        return bool(self.live[o]) and not self.bad[o]

    def page_ops_split(self, keys) -> tuple:
        """(positions of keys not held by a usable op, [], set of usable ops holding the others)."""
        rows = np.fromiter((self.page.get(k, -1) for k in keys), np.int64, len(keys))
        held = rows >= 0
        ops = np.full(rows.size, -1, np.int64)
        ops[held] = self.pages.op[rows[held]]
        held[held] = (self.live[ops[held]] == 1) & (self.bad[ops[held]] == 0)
        return np.flatnonzero(~held).tolist(), [], set(ops[held].tolist())

    def page_op(self, key) -> int:
        r = self.page.get(key)
        if r is None:
            return -1
        o = int(self.pages.op[r])
        return o if self.usable(o) else -1

    def state_op(self, key) -> int:
        r = self.state.get(key)
        if r is None:
            return -1
        o = int(self.states.op[r])
        return o if self.usable(o) else -1

    def is_dead(self, o: int) -> bool:
        """Holds no state and no stored op hangs below it: it can complete no restorable path."""
        return self.nstate[o] == 0 and self.nchild[o] == 0

    # ---- commit and evict ----

    def commit(self, *, now: float, blocks: np.ndarray, nbytes: int, pkey, keys: tuple, offs, fps,
               skeys: tuple, soffs, sfps, cold: bool = False) -> tuple:
        """Make an op visible whole; returns (op id, ops touched as its children). Everything
        that can fail (an op slot, page and state rows) is taken before any key is published, so
        a raise leaves the index unchanged."""
        if self.free_top <= 0:
            raise RuntimeError("no free op slot")
        rows = self.pages.take_many(len(keys)) if keys else None
        srows = []
        try:
            for _ in skeys:
                srows.append(self.states.take())
        except BaseException:
            for r in srows:
                self.states.give(r)
            if rows is not None:
                self.pages.give_many(rows)
            raise
        self.free_top -= 1
        o = int(self.free_ops[self.free_top])
        self.gen[o] += 1
        self.live[o], self.bad[o] = 1, 0
        self.nbytes[o], self.commit_t[o] = nbytes, now
        self.reads[o], self.nstate[o], self.nchild[o] = 0, len(skeys), 0
        self.pins[o], self.grace[o], self.parent[o] = 0, 0.0, -1
        self.cold[o] = int(cold)
        self.blocks[o], self.keys[o], self.skeys[o], self.pkey[o] = blocks, keys, skeys, pkey
        if keys:
            self.pages.op[rows], self.pages.off[rows], self.pages.fp[rows] = o, offs, fps
            self.page.update(zip(keys, rows.tolist()))
        for j, k in enumerate(skeys):
            r = srows[j]
            self.state[k] = r
            self.states.op[r], self.states.off[r] = o, soffs[j]
            self.states.fp[r, 0] = sfps[j]
        if pkey is not None:
            p = self.page_op(pkey)
            if p >= 0:
                self._link(o, p)
                if not cold and self.cold[p]:
                    self._warm_cold_path(p)
            self._kid_add(pkey, o)
        touched = 0
        kids = self.kids
        for k in [k for k in keys if k in kids]:
            for c in self._kids_of(k):
                if c == o or not self.live[c]:
                    continue
                if not self._linked(c):
                    self._link(c, o)
                if self.cold[c]:
                    continue  # U2_COLD: a finished sub-agent's op stays at the cold end
                self.touch_hot(c)  # a chain split across walks ages together
                touched += 1
        if cold:
            self._push_cold(o)
        else:
            self._push_hot(o)
        self.n_live += 1
        self.used_blocks += int(blocks.size)
        return o, touched

    def evict(self, o: int) -> np.ndarray:
        """Remove an op whole; returns its blocks for the arena."""
        keys = self.keys[o]
        rows = np.fromiter((self.page.get(k, -1) for k in keys), np.int64, len(keys))
        mine = rows >= 0
        mine[mine] = self.pages.op[rows[mine]] == o
        for i in np.flatnonzero(mine).tolist():
            del self.page[keys[i]]
        self.pages.give_many(rows[mine])
        for k in self.skeys[o]:
            r = self.state.get(k)
            if r is not None and int(self.states.op[r]) == o:
                del self.state[k]
                self.states.give(r)
        if self.pkey[o] is not None:
            self._kid_del(self.pkey[o], o)
        if self._linked(o):
            self.nchild[int(self.parent[o])] -= 1
        self._unlink(o)
        blocks = self.blocks[o]
        self.live[o], self.parent[o], self.pins[o] = 0, -1, 0
        self.blocks[o] = self.keys[o] = self.skeys[o] = self.pkey[o] = None
        self.free_ops[self.free_top] = o
        self.free_top += 1
        self.n_live -= 1
        self.used_blocks -= int(blocks.size)
        return blocks

    def pick_victim(self, now: float, scan: int) -> tuple:
        """(op, why): among the `scan` coldest unpinned ops a broken one, else a dead one, else
        the coldest out of its read grace, else the coldest in grace; past the window any
        unpinned op. (-1, None) when every op is pinned."""
        o, n, first, first_grace = int(self.next[self.H]), 0, -1, -1
        while o != self.H and n < scan:
            if self.pins[o] == 0:
                if self.bad[o]:
                    return o, "bad"
                if self.grace[o] <= now:
                    if self.is_dead(o):
                        return o, "dead"
                    if first < 0:
                        first = o
                elif first_grace < 0:
                    first_grace = o
            o, n = int(self.next[o]), n + 1
        if first >= 0:
            return first, "live"
        if first_grace >= 0:
            return first_grace, "grace"
        while o != self.H:
            if self.pins[o] == 0:
                return o, "live"
            o = int(self.next[o])
        return -1, None


class _WalkEnd:
    """Queue marker after a walk's last op: closes that walk's writer batch at the same point on
    every rank."""

    __slots__ = ("walk_no",)

    def __init__(self, walk_no: int):
        self.walk_no = int(walk_no)


class _OpPlan:
    """What the writer stores of one op after dedupe: new pages and states, their stream offsets."""

    __slots__ = ("pages", "states", "keys", "skeys", "pkey", "units", "nbytes", "kv", "slots",
                 "page_ids", "state_ids", "offs", "soffs", "fps", "sfps", "cold")


# ---- writer op stamps (SGLANG_K31_VICTIM_L3_OP_STAMPS=1, log-only) ----
# Writer-thread parts of one write pass (_write_ops: one evict record, or a deferred flush):
# take (pop the record, build the op), prepare (plan, D2H wait, block reserve), stage (copy into
# the put staging), fp (barrier, epoch re-check, fingerprints), pace (pacer sleep), put (transport
# write), ack (index commit). The scheduler thread's enqueue (evict_records) is kept apart.
_OS_PARTS = ("take", "prepare", "stage", "fp", "pace", "put", "ack")
_OS_TAKE, _OS_PREPARE, _OS_STAGE, _OS_FP, _OS_PACE, _OS_PUT, _OS_ACK = range(len(_OS_PARTS))


class _OpStamps:
    """perf_counter split of every writer pass plus its thread CPU, summed per window into
    ms per second held by part; with a directory, one CSV row per pass (epoch start)."""

    CSV_HEADER = "t0_epoch,wall_ms,cpu_ms,ops,bytes," + ",".join(f"{p}_ms" for p in _OS_PARTS) + "\n"

    def __init__(self, out_dir: str):
        n = len(_OS_PARTS)
        self.cur = [0.0] * n
        self.win = [0.0] * n
        self.take_s = 0.0  # take time since the last pass (its row carries it)
        self.t0 = 0.0
        self.c0 = 0.0
        self.e0 = 0.0
        self.passes = 0
        self.ops = 0
        self.bytes = 0
        self.wall_s = 0.0
        self.cpu_s = 0.0
        self.pass_ms: list = []
        # Scheduler thread (evict_records), cumulative; the writer reads deltas per window.
        self.enq_calls = 0
        self.enq_records = 0
        self.enq_s = 0.0
        self._enq_last = (0, 0, 0.0)
        self.file = None
        self.path = ""
        if out_dir:
            try:
                os.makedirs(out_dir, exist_ok=True)
                self.path = os.path.join(out_dir, f"l3ops-{os.getpid()}.csv")
                self.file = open(self.path, "a", buffering=1 << 20)
                self.file.write(self.CSV_HEADER)
            except OSError:
                self.file = None
                self.path = ""

    def note_take(self, dt: float) -> None:
        self.take_s += dt
        self.win[_OS_TAKE] += dt

    def lap(self, i: int, t: float) -> float:
        now = time.perf_counter()
        self.cur[i] += now - t
        return now

    def begin(self) -> None:
        cur = self.cur
        for i in range(len(cur)):
            cur[i] = 0.0
        self.e0 = time.time()
        self.c0 = time.thread_time()
        self.t0 = time.perf_counter()

    def end(self, ops: int, nbytes: int) -> None:
        wall = time.perf_counter() - self.t0
        cpu = time.thread_time() - self.c0
        cur, win = self.cur, self.win
        cur[_OS_TAKE], self.take_s = self.take_s, 0.0
        for i in range(1, len(cur)):
            win[i] += cur[i]
        self.passes += 1
        self.ops += ops
        self.bytes += nbytes
        self.wall_s += wall
        self.cpu_s += cpu
        if len(self.pass_ms) < 8192:
            self.pass_ms.append(wall * 1e3)
        if self.file is not None:
            try:
                self.file.write(
                    f"{self.e0:.4f},{wall * 1e3:.3f},{cpu * 1e3:.3f},{ops},{nbytes},"
                    + ",".join(f"{x * 1e3:.3f}" for x in cur)
                    + "\n"
                )
            except (OSError, ValueError):
                self.file = None

    def log_window(self, dt: float) -> None:
        dt = max(dt, 1e-9)
        calls, records, secs = self.enq_calls, self.enq_records, self.enq_s
        c0, r0, s0 = self._enq_last
        self._enq_last = (calls, records, secs)
        win, n = self.win, max(1, self.passes)
        xs = sorted(self.pass_ms)

        def pct(q: float) -> float:
            return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0.0

        parts = sum(win[1:])
        _VLOG.info(
            "K31 L3 rev13 op stamps %.0fs: enqueue calls=%d records=%d ms/s=%.3f | writer passes=%d "
            "ops=%d MB=%.0f held ms/s=%.1f (take + passes) pass cpu ms/s=%.1f pass offcpu ms/s=%.1f | "
            "ms/s %s other=%.1f | "
            "ms/pass %s | pass_ms p50/p99/max=%.1f/%.1f/%.1f%s",
            dt,
            calls - c0,
            records - r0,
            (secs - s0) * 1e3 / dt,
            self.passes,
            self.ops,
            self.bytes / 1e6,
            (self.wall_s + win[_OS_TAKE]) * 1e3 / dt,
            self.cpu_s * 1e3 / dt,
            (self.wall_s - self.cpu_s) * 1e3 / dt,
            " ".join(f"{p}={win[i] * 1e3 / dt:.1f}" for i, p in enumerate(_OS_PARTS)),
            max(0.0, self.wall_s - parts) * 1e3 / dt,
            " ".join(f"{p}={win[i] * 1e3 / n:.2f}" for i, p in enumerate(_OS_PARTS)),
            pct(0.5),
            pct(0.99),
            xs[-1] if xs else 0.0,
            f" csv={self.path}" if self.file is not None else "",
        )
        self.win = [0.0] * len(_OS_PARTS)
        self.passes = self.ops = self.bytes = 0
        self.wall_s = self.cpu_s = 0.0
        self.pass_ms = []
        if self.file is not None:
            try:
                self.file.flush()
            except (OSError, ValueError):
                self.file = None


class VictimL3Storage(HiCacheStorage):
    """HiCache storage backend for the decode-node DRAM victim tier (write-behind).

    HiCache's own storage writes are unused. The radix cache's walk hands cold chains to
    submit_op (scheduler thread, lock-free); this rank's writer thread stores each one whole.
    Reads are HiCache's normal v1 (KV) and v2 (sidecars, KDA state) prefetch calls."""

    _cold_evicted = None  # U2_COLD: hashes of keys whose op left L3 cold (bounded), else None
    _cold_on = False  # U2_COLD: set by the first mark or cold insert; prints the window's cold line

    def __init__(self, storage_config: HiCacheStorageConfig, kwargs=None, *,
                 transport: Optional[_VictimTransport] = None,
                 lenders: Optional[list] = None, slot: Optional[int] = None):
        global _ACTIVE_VICTIM
        extra = dict(storage_config.extra_config or {})
        self.cfg = storage_config
        self.verify_full = (extra.get("verify") or _venv("VERIFY", "0")) in (1, "1", True)
        self.registry = str(extra.get("registry") or _venv("REGISTRY", ""))
        self.window_s = float(extra.get("log_secs") or _venv("LOG_SECS", "60"))
        put_mib = int(extra.get("put_staging_mib") or _venv("PUT_STAGING_MIB", "256"))
        get_mib = int(extra.get("get_staging_mib") or _venv("GET_STAGING_MIB", "256"))
        threads = int(extra.get("copy_threads") or _venv("COPY_THREADS", "8"))
        self.retry_s = float(_venv("SEG_RETRY_S", "60"))
        self.pacer = _Pacer(float(_venv("PUT_MBPS_CAP", "1000")) * 1e6, float(_venv("PACE_BURST_S", "0.25")))
        self.chunk_bytes = max(_BLOCK, int(float(_venv("CHUNK_MIB", "32")) * 2**20))
        self.stale_s = float(_venv("STALE_S", "30"))
        self.reserve = float(_venv("RESERVE", "0.05"))
        self.queue_max = int(float(_venv("QUEUE_MAX_MIB", "0")) * 2**20)
        # A lookup that asks for the deepest resumable point (load_resumable, rev13 part A's
        # default) is served the deepest stop holding both its KV pages and a KDA state, with no
        # minimum. Any other lookup keeps the loaded-span minimum MIN_LOAD_TOKENS.
        self.min_load_tokens = int(_venv("MIN_LOAD_TOKENS", "4096"))
        # SGLANG_K31_VICTIM_L3_LOOKUP_GATE=1 (default off): before an arrival lookup is issued, the
        # radix cache asks this rank whether L3 can hold the lookup's first page
        # (k31_lookup_gate_peek): its index, or a write of that page handed to the writer within
        # LOOKUP_GATE_PENDING_S (default STALE_S + 30 s: an older queued write is dropped stale).
        # The peek never blocks the scheduler on the index lock (the writer holds it through its
        # reservation evictions and commits): busy issues the lookup as without the gate and counts
        # gate_lock_busy. LOOKUP_GATE_LOCK_MS > 0 opts in to waiting up to that long.
        self.lookup_gate = _venv("LOOKUP_GATE", "0") == "1"
        self.gate_pending_s = float(_venv("LOOKUP_GATE_PENDING_S", "0")) or self.stale_s + 30.0
        self.gate_lock_s = float(_venv("LOOKUP_GATE_LOCK_MS", "0")) / 1000.0
        self._gate_pending: collections.OrderedDict = collections.OrderedDict()  # scheduler-owned
        self.read_grace_s = float(_venv("READ_GRACE_S", "2"))
        self.evict_scan = int(_venv("EVICT_SCAN", "64"))
        self.writer_nice = int(_venv("WRITER_NICE", "5"))
        # Walk-batched writer pass: a walk's ops are planned, transferred and post-checked together
        # (commit stays per op, in queue order). BATCH_MIB caps one pass; 0 writes op by op.
        self.batch_bytes = int(float(_venv("BATCH_MIB", "1024")) * 2**20)
        self.batch_idle_s = float(_venv("BATCH_IDLE_S", "1.0"))
        # A failed Mooncake batch can return while its sibling transfers still land in the
        # destination: hold the reading thread before those pages go back to the pool.
        self.read_fail_hold_s = float(_venv("READ_FAIL_HOLD_S", "1.5"))
        # SGLANG_K31_VICTIM_L3_WRITE=evict (default): the radix cache evicts host nodes at a
        # watermark and appends one record per evicted chain to a bounded deque (evict_records);
        # their host slots are freed at once, and allocation stamps void any write whose pages
        # were reallocated before the copy finished. =walk keeps the write-behind walk (free
        # epochs). The same exact-string rule as unified_radix_cache.py.
        self.write_mode = "walk" if _venv("WRITE", "evict") == "walk" else "evict"
        self.evq_max = max(1, int(float(_venv("EVICT_QUEUE_MAX_MIB", "4096")) * 2**20))
        # SGLANG_K31_VICTIM_L3_EVICT_D2H_EVENT=1 (default off): evict_records records one CUDA event
        # on the write-back D2H stream per call (scheduler thread, at the eviction) and every record
        # of that call carries it; the writer waits on it instead of on an event it records when it
        # takes the record. Both cover every D2H enqueued before the eviction (a later D2H into
        # these pages needs a new allocation, which the stamps catch); in stream order the earlier
        # event completes no later, so the writer no longer waits behind forwards queued since.
        self.evict_d2h_event = _venv("EVICT_D2H_EVENT", "0") == "1"
        self._evq: collections.deque = collections.deque()
        self._evq_in = 0  # bytes appended (scheduler-owned)
        self._evq_cut = 0  # bytes dropped oldest-first on a full queue (scheduler-owned)
        self._evq_out = 0  # bytes taken by the writer (writer-owned)
        self._evq_busy = False  # writer: records taken but not yet turned into counted ops
        self._evq_pass = 0
        self._stamp_seq = itertools.count(1)  # next() is atomic under the GIL
        self._zc_reads = True  # off for good after a failed zero-copy read: staging reads
        self._pending: list = []
        self._pending_bytes = 0
        # "1": every CPU of the scheduler but its own; "near": one CPU on the scheduler's socket,
        # closest to its core (warm caches across GIL hand-offs); "0": leave it.
        self.writer_affinity = _venv("WRITER_AFFINITY", "1")
        # Zero-copy: host pool buffers registered with the transport; ops go host -> L3 and
        # L3 -> host pages in GIL-free transfer calls. Staging stays as the fallback.
        self.zero_copy_wanted = _venv("ZERO_COPY", "1") == "1"
        self.host_layout_wanted = _venv("HOST_LAYOUT", "1") == "1"
        self._zc = False
        self._zc_reason = "not set up"
        self._zc_reg_s = 0.0
        self._views = _ByteViews()
        self._layouts: dict = {}
        self._layout_why: dict = {}
        self._layout_rr = 0
        self._native_cpu_s = 0.0  # writer thread CPU inside GIL-free calls (transfers, staging copy)
        # OP_STAMPS=1 (default 0 = off): log-only split of the writer's passes (_OpStamps).
        self._op_stamps: Optional[_OpStamps] = (
            _OpStamps(_venv("OP_STAMPS_DIR", "")) if _venv("OP_STAMPS", "0") == "1" else None
        )

        # Index, arena and LRU: shared by the writer and the prefetch threads only.
        self._ix_lock = threading.Lock()
        self._ix: Optional[_OpIndex] = None
        self.arena: Optional[_BlockArena] = None
        self.registered_pools: dict = {}
        self._pool_bytes: dict[str, int] = {}
        self._wrapped: set[int] = set()
        self._epochs: dict[str, _HostEpochs] = {}
        self._epoch_broken = False
        self._kv_pools: list[str] = []  # stream order of a page's objects
        self._kv_pos: dict[str, int] = {}
        self._state_pool: Optional[str] = None
        self._obj_bytes: dict[str, int] = {}
        self._page_bytes = 0  # all KV-space objects of one page
        self._state_bytes = 0
        self._kv_span = 0
        self.page_tokens = int(_venv("PAGE_TOKENS", "0")) or int(storage_config.logical_page_size or 0)
        self._d2h_stream = None
        self._layout_lease = None
        self._test_after_stage = None  # tests only: runs between a chunk's copy and its epoch re-check

        # Scheduler-thread-owned (written only there, read racily by the writer for the line).
        self.sched_stats: dict = {}
        self._enq_ops = 0
        self._enq_bytes = 0
        # Writer-owned.
        self._deq_ops = 0
        self._deq_bytes = 0
        self._deferred: list = []
        self._deferred_walk = -1
        self._writer_cpu_s = 0.0
        self._sched_cpus = None
        self._writer_cpus: Optional[list] = None
        self._sched_cpu = _thread_cpu()
        try:
            self._sched_cpus = os.sched_getaffinity(0)
        except (AttributeError, OSError):
            pass

        self._stats = collections.Counter()
        self._lat = self._new_lat()
        # hash(key) -> its last fate without a live copy: "evicted", or why a write of it ended
        # without a commit ("stale", "no_room", "orphan", "epoch", "write", ...); bounded FIFO.
        # An OrderedDict: popping its oldest key is O(1), where deleting a dict's first key
        # rescans the deleted slots before it (milliseconds per op at 100k keys).
        self._evicted_recent: collections.OrderedDict = collections.OrderedDict()
        self._evicted_cap = int(_venv("EVICTED_KEYS", "100000"))
        self._win_t = time.time()
        self._gc_last = self._gc_counts()
        self._disabled_reason: Optional[str] = None
        self._errors_logged = 0
        self._get_executor = (concurrent.futures.ThreadPoolExecutor(max(1, threads // 2),
                                                                    thread_name_prefix="victim-l3-getcopy")
                              if threads > 1 else None)
        self.segments: list[_VSegment] = []
        self._seg_ok = np.zeros(0, dtype=bool)
        self._seg_up = 0
        self.transport = transport
        self.capacity = 0
        self.path_split = "off"

        if _venv("REV", "") != "13":
            self._disabled_reason = f"{_V}_REV is not 13"
        else:
            try:
                self._connect(lenders, slot, extra)
            except Exception as e:  # noqa: BLE001  (fail-soft: an empty tier)
                self._disabled_reason = f"connect failed: {e!r}"
            # P->D and this tier never share a path (PD rides MNNVL under MC_FORCE_MNNVL=1).
            self.path_split = self._check_path_split()
            if self._disabled_reason is None and self.path_split.startswith("SHARED"):
                self._disabled_reason = f"P->D and L3 would share a path ({self.path_split})"
        if self._disabled_reason is not None:
            _VLOG.error("K31 L3 rev13: DISABLED (%s); prefill runs without the tier", self._disabled_reason)

        # Staging (pinned when CUDA is present), registered with the transport after its init.
        on = self._disabled_reason is None
        self._put_stage = self._alloc_staging((put_mib << 20) if on else 4096)
        self._get_stage = self._alloc_staging((get_mib << 20) if on else 4096)
        self._get_lock = threading.Lock()
        for t in (self._put_stage, self._get_stage):
            self._views.add(t.data_ptr(), t.numel())
        if on:
            try:
                self.transport.register(self._put_stage.data_ptr(), self._put_stage.numel())
                self.transport.register(self._get_stage.data_ptr(), self._get_stage.numel())
            except Exception as e:  # noqa: BLE001
                self._disabled_reason = f"staging registration failed: {e!r}"
                _VLOG.error("K31 L3 rev13: DISABLED (%s)", self._disabled_reason)
        if self._disabled_reason is None:
            self.arena = _BlockArena(self.segments)
            self._seg_ok = np.ones(max(s.idx for s in self.segments) + 1, dtype=bool)
            self._seg_up = len(self.segments)

        self._opq: "queue.SimpleQueue" = queue.SimpleQueue()
        self._stop = threading.Event()
        if self._op_stamps is not None:
            _VLOG.info("K31 L3 rev13 op stamps: on (%s_OP_STAMPS=1): writer parts %s, ms/s held per "
                       "window (%.0f s) next to the window line; enqueue on the scheduler thread%s", _V,
                       ",".join(_OS_PARTS), self.window_s,
                       f"; one CSV row per writer pass: {self._op_stamps.path}" if self._op_stamps.path else "")
        if self.evict_d2h_event and self.write_mode == "evict":
            _VLOG.info("K31 L3 rev13 D2H event at eviction on (%s_EVICT_D2H_EVENT=1): the writer waits on the "
                       "event evict_records records (d2h_ev_evict in the window line)", _V)
        self._writer = threading.Thread(target=self._writer_loop, name="victim-l3-writer", daemon=True)
        self._writer.start()
        _ACTIVE_VICTIM = self
        _gc2_install()

    @property
    def enabled(self) -> bool:
        return self._disabled_reason is None

    # ---- setup ----

    @staticmethod
    def _alloc_staging(nbytes: int) -> torch.Tensor:
        try:
            if torch.cuda.is_available():
                return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        except Exception:  # noqa: BLE001
            pass
        return torch.empty(nbytes, dtype=torch.uint8)

    def _check_path_split(self) -> str:
        """'pd=mnnvl l3=rdma:<dev>', 'pd=rdma:<devs> l3=rdma:<dev>' when disjoint,
        or 'SHARED ...' (the tier then stays off unless ALLOW_SHARED_PATH=1)."""
        dev = getattr(self.transport, "device", None)
        if isinstance(self.transport, _LocalVictimTransport):
            return f"local (in-process test transport) l3={dev}"
        if os.environ.get("MC_FORCE_MNNVL", "0") == "1":
            return f"pd=mnnvl l3=rdma:{dev}"
        pd = [d for d in _venv("PD_DEVICES", "").split(",") if d]
        why = f"pd=rdma:{','.join(pd) or 'unnamed'} l3=rdma:{dev}"
        if pd and dev not in pd:
            return why
        if _venv("ALLOW_SHARED_PATH", "0") == "1":
            return f"{why} (shared, allowed)"
        return f"SHARED {why}"

    def _rank_ident(self) -> str:
        c = self.cfg
        return (f"{socket.gethostname()} pid={os.getpid()} tp={c.tp_rank}/{c.tp_size} "
                f"pp={c.pp_rank}/{c.pp_size} dp={c.dp_rank} cp={c.attn_cp_rank}")

    def _connect(self, lenders, slot, extra) -> None:
        sharers = int(extra.get("sharers") or _venv("SHARERS", "0")) or (
            self.cfg.tp_size * self.cfg.pp_size * max(1, self.cfg.attn_cp_size))
        if lenders is None:
            if not self.registry:
                raise RuntimeError("SGLANG_K31_VICTIM_L3_REGISTRY is not set")
            want = int(extra.get("lenders") or _venv("LENDERS", "1"))
            deadline = time.time() + float(_venv("WAIT_S", "1200"))
            lenders = _read_lenders(self.registry)
            while len(lenders) < want and time.time() < deadline:
                time.sleep(5)
                lenders = _read_lenders(self.registry)
            if len(lenders) < want:
                _VLOG.warning("K31 L3 rev13: %d of %d lenders registered after the wait; using those",
                              len(lenders), want)
            if not lenders:
                raise RuntimeError("no lender registered")
        if slot is None:
            slot = _claim_slot(self.registry, sharers, self._rank_ident())
        self.slot, self.sharers = slot, sharers

        if self.transport is None:
            local_gpu = 0
            try:
                local_gpu = torch.cuda.current_device() if torch.cuda.is_available() else 0
            except Exception:  # noqa: BLE001
                pass
            device = self._pick_device(local_gpu, lenders)
            local_ip = _venv("LOCAL_IP", "") or _route_ip(lenders[0].get("ip", "127.0.0.1"))
            self.transport = _MooncakeVictimTransport(local_ip, device)
        device = getattr(self.transport, "device", None)

        for lender in lenders:
            engines = lender.get("engines", {})
            session = engines.get(device) if device else lender.get("session")
            if session is None:
                _VLOG.warning("K31 L3 rev13: lender %s/%s has no engine on %s; skipped",
                              lender.get("host"), lender.get("socket"), device)
                continue
            reserved = int(lender.get("reserved", 4096))
            usable = int(lender["size"]) - reserved
            per = (usable // sharers) & ~4095
            start = int(lender["base"]) + reserved + slot * per
            self.segments.append(_VSegment(len(self.segments), f"{lender.get('host')}:{lender.get('socket')}",
                                           session, start, per, int(lender["base"]),
                                           bytes.fromhex(lender.get("token", ""))))
        if not self.segments:
            raise RuntimeError(f"no lender reachable on device {device}")
        self.capacity = sum(s.length for s in self.segments)

    def _pick_device(self, local_gpu: int, lenders) -> str:
        explicit = _venv("RANK_DEVICES", "")
        if explicit:
            devs = [d for d in explicit.split(",") if d]
            return devs[local_gpu % len(devs)]
        devs = sorted(lenders[0].get("engines", {}).keys())
        ngpu = int(_venv("GPUS_PER_NODE", "4"))
        return devs[(local_gpu * len(devs)) // max(1, ngpu)]

    @staticmethod
    def _pool_nbytes(pool) -> int:
        total = 0
        for v in vars(pool).values():
            if isinstance(v, torch.Tensor) and v.device.type == "cpu":
                total += v.numel() * v.element_size()
            elif isinstance(v, (list, tuple)):
                for t in v:
                    if isinstance(t, torch.Tensor) and t.device.type == "cpu":
                        total += t.numel() * t.element_size()
        return total

    @staticmethod
    def _pool_span(pool) -> int:
        # Under DCP a host page spans logical_page_size = page_size x dcp_size indices.
        return int(getattr(pool, "logical_page_size", None) or getattr(pool, "page_size", 1) or 1)

    def _space_epochs(self, space: str, pool) -> _HostEpochs:
        ep = self._epochs.get(space)
        if ep is None:
            span = self._pool_span(pool) if space == "kv" else 1
            # Host indices are logical slots (logical_size = size x dcp_size under DCP), so
            # size the array from that; pool.size counts physical rows.
            size = int(getattr(pool, "logical_size", None) or getattr(pool, "size", 0) or 0)
            ep = self._epochs[space] = _HostEpochs(size // span + 1 if size else 1 << 16, span,
                                                   np.int64 if self.write_mode == "evict" else np.uint32)
        return ep

    def _wrap_free(self, pool, space: str) -> None:
        """Walk mode: every host free (and pool clear) bumps its pages' epochs first, on the
        freeing thread. Evict mode: every host allocation stamps its pages with the next sequence
        number before returning them (and a clear stamps every page)."""
        self._space_epochs(space, pool)
        if id(pool) in self._wrapped or not hasattr(pool, "free"):
            return
        backend = self
        if self.write_mode == "evict":
            if not callable(getattr(pool, "alloc", None)) or \
                    getattr(pool, "shared_allocation_domain", None) is not None:
                # A pool whose allocations bypass its own alloc (a shared allocation domain) or
                # that has none could hand a reused page to a write: refuse to write at all.
                self._epoch_failed("alloc_unwrapped")
                return
            orig_alloc = pool.alloc

            def alloc(*args, **kwargs):
                out = orig_alloc(*args, **kwargs)
                if out is not None:
                    backend.stamp_alloc(space, out)
                return out

            pool.alloc = alloc
        else:
            orig = pool.free

            def free(indices, *args, **kwargs):
                backend.epoch_bump(space, indices)
                return orig(indices, *args, **kwargs)

            pool.free = free
        if hasattr(pool, "clear"):
            orig_clear = pool.clear

            def clear(*args, **kwargs):
                try:
                    if backend.write_mode == "evict":
                        backend._epochs[space].stamp_all(next(backend._stamp_seq))
                    else:
                        backend._epochs[space].bump_all()
                except Exception:  # noqa: BLE001
                    backend._epoch_failed("clear")
                return orig_clear(*args, **kwargs)

            pool.clear = clear
        self._wrapped.add(id(pool))

    def epoch_bump(self, space: str, indices) -> None:
        """Host pages in `indices` are being freed: any op that read them at the walk is void."""
        if indices is None:
            return
        try:
            self._epochs[space].bump(indices)
        except Exception:  # noqa: BLE001
            self._epoch_failed("free")

    def stamp_alloc(self, space: str, indices) -> None:
        """Evict mode, allocating thread: host pages in `indices` were just allocated."""
        try:
            self._epochs[space].stamp(indices, next(self._stamp_seq))
        except Exception:  # noqa: BLE001
            self._epoch_failed("alloc")

    def _epoch_failed(self, where: str) -> None:
        # A lost bump could commit a reused page: stop writing for good.
        self._epoch_broken = True
        self._stats[f"err_epoch_{where}"] += 1
        if self._disabled_reason is None:
            self._disabled_reason = f"epoch bump failed in {where}"
            _VLOG.exception("K31 L3 rev13: DISABLED (%s); no further writes", self._disabled_reason)

    def register_mem_pool_host(self, mem_pool_host):
        super().register_mem_pool_host(mem_pool_host)
        if getattr(mem_pool_host, "kv_buffer", None) is not None:
            self.registered_pools.setdefault("kv", mem_pool_host)
            self._pool_bytes.setdefault("kv", self._pool_nbytes(mem_pool_host))
            self._wrap_free(mem_pool_host, "kv")

    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        name = _pool_str(host_pool_name)
        if name == "kv" and "kv" in self.registered_pools:
            return  # the anchor came through register_mem_pool_host
        self.registered_pools[name] = host_pool
        self._pool_bytes.setdefault(name, self._pool_nbytes(host_pool))
        self._wrap_free(host_pool, _space_of(name))
        if self._ix is not None and name not in self._kv_pos and name != self._state_pool:
            _VLOG.warning("K31 L3 rev13: pool %s registered after layout is not stored; lookups that "
                          "include it miss", name)

    def _obj_size(self, name: str, indices: torch.Tensor) -> int:
        try:
            _, sizes = self.registered_pools[name].get_page_buffer_meta(indices)
            return int(sum(int(z) for z in sizes))
        except Exception:  # noqa: BLE001  (unknown until the writer sees a real page)
            return 0

    def _set_obj_sizes(self, sizes: dict) -> None:
        self._obj_bytes.update(sizes)
        self._page_bytes = sum(self._obj_bytes.get(n, 0) for n in self._kv_pools)
        self._state_bytes = self._obj_bytes.get(self._state_pool, 0) if self._state_pool else 0

    def on_host_pools_registered(self) -> None:
        kv_space = [n for n in self.registered_pools if _space_of(n) == "kv"]
        self._kv_pools = (["kv"] if "kv" in kv_space else []) + sorted(n for n in kv_space if n != "kv")
        self._kv_pos = {n: i for i, n in enumerate(self._kv_pools)}
        self._state_pool = "mamba" if "mamba" in self.registered_pools else None
        anchor = self.registered_pools.get("kv")
        self._kv_span = self._pool_span(anchor) if anchor is not None else 1
        self.page_tokens = self.page_tokens or self._kv_span
        sizes = {n: self._obj_size(n, torch.arange(self._kv_span, dtype=torch.int64)) for n in self._kv_pools}
        if self._state_pool:
            sizes[self._state_pool] = self._obj_size(self._state_pool, torch.zeros(1, dtype=torch.int64))
        self._set_obj_sizes(sizes)
        if not self.queue_max:
            host = sum(self._pool_bytes.get(n, 0) for n in self.registered_pools)
            self.queue_max = int(2 * self.reserve * host) or (8 << 30)
        if self.arena is not None:
            with self._ix_lock:
                self._ix = _OpIndex(self.arena.n, len(self._kv_pools))
        self._setup_zero_copy()
        c = self.cfg
        _VLOG.info(
            "K31 L3 rev13: engaged rank tp=%d/%d pp=%d/%d slot=%s/%s transport=%s device=%s segments=%d "
            "capacity=%.1fGiB blocks=%d block_MiB=%d walk_every=%s reserve=%s hooks=off pace_MBps=%.0f "
            "chunk_MiB=%d queue_max_GiB=%.1f stale_s=%.0f min_load_tokens=%d page_tokens=%d kv_pools=%s "
            "state_pool=%s obj_bytes=%s verify=%d zero_copy=%s reg_s=%.1f layouts=%s writer_affinity=%s paths=%s%s",
            c.tp_rank, c.tp_size, c.pp_rank, c.pp_size, getattr(self, "slot", None),
            getattr(self, "sharers", None), getattr(self.transport, "name", None),
            getattr(self.transport, "device", None), len(self.segments), self.capacity / 2**30,
            self.arena.n if self.arena is not None else 0, _BLOCK >> 20, _venv("WALK_EVERY", "16"),
            _venv("RESERVE", "0.05"), self.pacer.rate / 1e6, self.chunk_bytes >> 20, self.queue_max / 2**30,
            self.stale_s, self.min_load_tokens, self.page_tokens, self._kv_pools, self._state_pool,
            self._obj_bytes, int(self.verify_full), "on" if self._zc else f"off({self._zc_reason})",
            self._zc_reg_s, {n: "affine" if self._layouts.get(n) is not None else self._layout_why.get(n)
                             for n in self._stored_pools()}, self.writer_affinity, self.path_split,
            f" DISABLED: {self._disabled_reason}" if self._disabled_reason else "",
        )

    def _stored_pools(self) -> list:
        return self._kv_pools + ([self._state_pool] if self._state_pool else [])

    def _setup_zero_copy(self) -> None:
        """Register the stored pools' host buffers with the transport, as the Mooncake store backend
        does for its zero-copy batch_put_from / batch_get_into, and learn each pool's page layout."""
        if not self.zero_copy_wanted or self.arena is None or self._disabled_reason is not None:
            self._zc_reason = "disabled" if self.zero_copy_wanted else "ZERO_COPY=0"
            return
        t0, seen = time.perf_counter(), set()
        try:
            for name in self._stored_pools():
                for t in _pool_buffers(self.registered_pools[name]):
                    if t.is_contiguous():
                        ptr, size = t.data_ptr(), t.numel() * t.element_size()
                    else:
                        ptr, size = t.untyped_storage().data_ptr(), t.untyped_storage().nbytes()
                    if ptr in seen:
                        continue
                    seen.add(ptr)
                    if size > _MAX_MR_BYTES:
                        # Mooncake before kvcache-ai/Mooncake#2017 truncated an MR past max_mr_size
                        # (default 1 TiB); its failed writes would read as lender errors.
                        raise ValueError(f"{name} buffer of {size} bytes exceeds one memory region")
                    self.transport.register(ptr, size)
                    self._views.add(ptr, size)
        except Exception as e:  # noqa: BLE001  (fail-soft: the staging path)
            self._zc_reason = f"register failed: {e!r}"
            _VLOG.warning("K31 L3 rev13: zero-copy off (%s); writes go through staging", self._zc_reason)
            return
        self._zc_reg_s = time.perf_counter() - t0
        for name in self._stored_pools():
            pool = self.registered_pools[name]
            if not self.host_layout_wanted:
                self._layouts[name], self._layout_why[name] = None, "HOST_LAYOUT=0"
                continue
            span = self._kv_span if name in self._kv_pos else 1
            size = int(getattr(pool, "logical_size", None) or getattr(pool, "size", 0) or 0)
            with self._lease():
                self._layouts[name], self._layout_why[name] = _HostLayout.learn(pool, span, size // span)
        for name in self._stored_pools():  # every stored object must sit in a registered buffer
            span = self._kv_span if name in self._kv_pos else 1
            size = int(getattr(self.registered_pools[name], "logical_size", None)
                       or getattr(self.registered_pools[name], "size", 0) or 0)
            ids = np.unique(np.array([0, max(0, size // span - 1)], np.int64))
            try:
                with self._lease():
                    P, z = self._resolve(name, ids, span)
                r = self._views.which(P.reshape(-1), np.tile(z, ids.size))
                # Affine ids between the two ends then lie in the same buffer: no per-op check.
                covered = r is not None and bool((r.reshape(ids.size, -1) == r.reshape(ids.size, -1)[0]).all())
            except Exception as e:  # noqa: BLE001
                covered, name = False, f"{name} ({e!r})"
            if not covered:
                self._zc_reason = f"pool {name} lies outside its registered buffers"
                _VLOG.warning("K31 L3 rev13: zero-copy off (%s); writes go through staging", self._zc_reason)
                return
        self._zc, self._zc_reason = True, "on"

    def attach_tree(self, *, d2h_stream=None, layout_lease=None) -> None:
        """Scheduler thread, once: the write-back D2H stream and the host pool group's layout lease."""
        self._d2h_stream = d2h_stream
        self._layout_lease = layout_lease

    # ---- scheduler thread (lock-free, never blocks) ----

    def writer_healthy(self) -> int:
        """Health word for the walk's MIN all-reduce (plain reads only)."""
        return int(self._disabled_reason is None and self._ix is not None and self._writer.is_alive()
                   and self._seg_up > 0 and self._enq_bytes - self._deq_bytes < self.queue_max)

    def submit_op(self, op: L3Op) -> None:
        """Take the walk-time epochs and queue the op for the writer; never refuses."""
        if self._disabled_reason is not None or self._ix is None:
            return
        n = len(op.page_keys)
        ep = self._epochs.get("kv")
        if ep is not None and n:
            kv = _as_np(op.kv_host_indices)
            if kv.size == n * ep.span:
                op.page_epochs = ep.gather(kv[:: ep.span] // ep.span)
        if op.state_keys:
            se = self._epochs.get("mamba")
            slots = _as_np(op.state_host_indices) if op.state_host_indices is not None else None
            if se is not None and slots is not None and slots.size == len(op.state_keys):
                op.state_epochs = se.gather(slots)
        op.nbytes = n * self._page_bytes + len(op.state_keys) * self._state_bytes
        op.t_enq = time.monotonic()
        self._enq_ops += 1
        self._enq_bytes += op.nbytes
        if self.lookup_gate:
            self._gate_note_pending(op.page_keys, op.t_enq)
        self._opq.put(op)

    def end_walk(self, walk_no: int) -> None:
        """Scheduler thread, after a walk's last submit_op: closes its writer batch."""
        if self._disabled_reason is not None or self._ix is None:
            return
        self._opq.put(_WalkEnd(walk_no))

    # ---- evict mode, scheduler thread: plain deque appends (no numpy or shared lock; with
    # EVICT_D2H_EVENT one CUDA event record per evict_records call) ----

    def evict_seq(self) -> int:
        """Called before a watermark eviction frees its nodes: a number above every allocation
        stamp so far and below every later one. A record's write is void if any of its pages
        carries a larger stamp (the page was reallocated after the eviction)."""
        return next(self._stamp_seq)

    def evict_records(self, records: list, evict_seq: int, t_evict: float) -> None:
        """Append one record per evicted chain: (parent key, page keys in path order, host KV
        index tensors in path order, the tip's host state indices or None). Best effort: past
        EVICT_QUEUE_MAX_MIB the oldest records are dropped."""
        if self._disabled_reason is not None or self._ix is None:
            return
        osx = self._op_stamps
        t_os = time.perf_counter() if osx is not None else 0.0
        q, pb, sb = self._evq, self._page_bytes, self._state_bytes
        ev = self._evict_d2h_event() if records else None
        for parent_key, keys, kv, state in records:
            nbytes = len(keys) * pb + (sb if state is not None else 0)
            q.append((parent_key, keys, kv, state, nbytes, evict_seq, t_evict, ev))
            self._evq_in += nbytes
            if self.lookup_gate:
                self._gate_note_pending(keys, t_evict)
        while self._evq_in - self._evq_cut - self._evq_out > self.evq_max:
            try:
                old = q.popleft()
            except IndexError:  # the writer took the rest
                break
            self._evq_cut += old[4]
        if osx is not None:
            osx.enq_s += time.perf_counter() - t_os
            osx.enq_records += len(records)
            osx.enq_calls += 1

    def _evict_d2h_event(self):
        """EVICT_D2H_EVENT only: one event on the D2H stream for this eviction's records, else None
        (the writer then records its own when it takes the record, as without the word)."""
        if not self.evict_d2h_event or self._d2h_stream is None:
            return None
        try:
            ev = torch.cuda.Event()
            ev.record(self._d2h_stream)
        except Exception:  # noqa: BLE001  (never fails the eviction)
            self._stats["d2h_ev_error"] += 1
            return None
        self._stats["d2h_ev_evict"] += 1
        return ev

    def u2_cold_mark(self, keys: list, t: float) -> None:
        """U2_COLD, scheduler thread: a U2 mark named these written tips (each tip's last page
        key). One deque append, behind every record queued before it; the writer demotes."""
        if self._disabled_reason is not None or self._ix is None:
            return
        self._cold_on = True
        self._evq.append(_ColdMark((None, list(keys), None, None, 0, 0, t, None)))

    def _apply_cold_mark(self, keys: list) -> None:
        """U2_COLD, writer thread: move each op holding one of these keys to the cold end (grace
        0). An op read since its write (in read grace: re-admitted), a key no longer held and an
        op a live op hangs under (marked ops in this batch aside) are left alone (counted)."""
        st, now, cand = self._stats, time.monotonic(), {}
        with self._ix_lock:
            ix = self._ix
            for k in keys:
                o = ix.page_op(k)
                if o < 0:
                    st["l3_cold_demote_gone"] += 1
                elif ix.grace[o] > now:
                    st["l3_cold_demote_in_grace"] += 1
                elif not ix.cold[o]:
                    cand[o] = None
            for o in cand:
                ix.cold[o] = 1  # tentative: a sibling chain marked in the same batch is no live kid
            kept = True
            while kept:  # keeping one op hot can give its parent a live kid
                kept = False
                for o in cand:
                    if ix.cold[o] and any(ix.has_live_kids(k) for k in ix.keys[o]):
                        ix.cold[o] = 0
                        st["l3_cold_demote_has_kids"] += 1
                        kept = True
            n = 0
            for o in cand:
                if ix.cold[o]:
                    ix.demote(o, 0.0)
                    n += 1
        st["l3_cold_demote"] += n

    # ---- writer thread ----

    def _writer_setup(self) -> None:
        if not sys.platform.startswith("linux"):
            return
        try:
            if self.writer_affinity in ("1", "near") and self._sched_cpus:
                cpus = set(self._sched_cpus) - ({self._sched_cpu} if self._sched_cpu is not None else set())
                if cpus and self.writer_affinity == "near" and self._sched_cpu is not None:
                    cpus = {_near_cpu(self._sched_cpu, cpus)}
                if cpus:
                    os.sched_setaffinity(0, cpus)  # the calling thread on Linux
                    self._writer_cpus = sorted(cpus)
            if self.writer_nice:
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), self.writer_nice)
        except (AttributeError, OSError):
            self._stats["writer_setup_failed"] += 1

    def _writer_loop(self) -> None:
        self._writer_setup()
        evict = self.write_mode == "evict"
        while not self._stop.is_set():
            if evict and self._evq:
                try:
                    self._evict_pass()
                except Exception:  # noqa: BLE001
                    self._note_error("evict_pass")
                continue
            try:
                # Evict mode polls its deque (the scheduler never wakes the writer).
                wait = 0.01 if evict else (self.batch_idle_s if self._pending else 1.0)
                item = self._opq.get(timeout=wait)
            except queue.Empty:
                self._run_pending()
                self._flush_deferred()
                self._housekeeping()
                continue
            if item is None:
                self._run_pending()
                return
            if isinstance(item, _WalkEnd):
                if self._pending and self._pending[0].walk_no == item.walk_no:
                    self._run_pending()
                if item.walk_no == self._deferred_walk:
                    self._flush_deferred()
                self._housekeeping()
                continue
            op = item
            if self._pending and op.walk_no != self._pending[0].walk_no:
                self._run_pending()
            if op.walk_no != self._deferred_walk:
                self._flush_deferred()
            self._pending.append(op)
            self._pending_bytes += op.nbytes
            if self._pending_bytes >= self._batch_cap():
                self._run_pending()

    def _batch_cap(self) -> int:
        """Reserved but uncommitted blocks cannot be evicted: keep one pass to a quarter of L3."""
        cap = (self.arena.n * _BLOCK // 4) if self.arena is not None else 0
        return min(self.batch_bytes, cap) if self.batch_bytes > 0 else 0

    def _run_pending(self) -> None:
        ops, self._pending, self._pending_bytes = self._pending, [], 0
        if not ops:
            return
        c0, t0 = time.thread_time(), time.perf_counter()
        try:
            self._write_ops(ops, final=False)
        except Exception:  # noqa: BLE001
            self._note_error("write_op")
        finally:
            for op in ops:
                if not op.deferred:
                    self._op_done(op)
        self._writer_cpu_s += time.thread_time() - c0
        wall = time.perf_counter() - t0
        self._lat["op"].extend([wall] * len(ops))
        self._lat["batch_ops"].append(len(ops))
        self._housekeeping()

    def _op_done(self, op: L3Op) -> None:
        self._deq_ops += 1
        self._deq_bytes += op.nbytes

    # ---- evict mode, writer thread ----

    def _evict_pass(self) -> None:
        """Take the oldest queued record, turn it into an op and write it on its own (the
        per-op path: one batch transfer per record). Every op taken ends in _op_done."""
        osx = self._op_stamps
        t_os = time.perf_counter() if osx is not None else 0.0
        self._evq_busy = True
        try:
            try:
                rec = self._evq.popleft()
            except IndexError:
                return
            if type(rec) is _ColdMark:
                self._apply_cold_mark(rec[1])
                return
            self._evq_out += rec[4]
            self._evq_pass += 1
            op = self._evicted_op(rec, self._evq_pass, 0)
        finally:
            self._evq_busy = False
        if osx is not None:
            osx.note_take(time.perf_counter() - t_os)
        if op is None:
            return
        self._pending, self._pending_bytes = [op], op.nbytes
        self._run_pending()
        # A pages-only op deferred by the orphan rule gets its final look at once: its children
        # were evicted (and queued) before it, so a stored child is already linked.
        self._flush_deferred()

    def _evicted_op(self, rec: tuple, pass_no: int, seq: int) -> Optional[L3Op]:
        """An op for one eviction record with its current allocation stamps, or None (counted
        and ended) when a page or the state was already reallocated: l3_write_raced shows up as
        epoch_discard_pre, and the post-copy re-check as epoch_discard."""
        parent_key, keys, kv, state, nbytes, evict_seq, t_evict, evict_ev = rec
        kv_np = _as_np(kv[0]) if len(kv) == 1 else np.concatenate([_as_np(t) for t in kv])
        slots = None if state is None else _as_np(state)[:1]
        op = L3Op(walk_no=pass_no, op_seq=seq, source="evict", parent_key=parent_key,
                  page_keys=keys, kv_host_indices=kv_np,
                  state_keys=[keys[-1]] if slots is not None and slots.size and keys else (),
                  state_host_indices=slots if slots is not None and slots.size else None)
        op.nbytes = nbytes
        op.t_enq = t_evict
        self._enq_ops += 1
        self._enq_bytes += nbytes
        try:
            ep, span = self._epochs.get("kv"), self._kv_span or 1
            raced = ep is None or kv_np.size != len(keys) * span
            if not raced:
                cur = ep.read(kv_np[::span] // span)
                raced = cur is None or bool((cur > evict_seq).any())
                op.page_epochs = cur
            if not raced and op.state_keys:
                se = self._epochs.get(self._state_space())
                cur = None if se is None else se.read(op.state_host_indices)
                raced = cur is None or bool((cur > evict_seq).any())
                op.state_epochs = cur
        except Exception:  # noqa: BLE001  (fail closed: never written)
            self._note_error("evict_stamp")
            raced = True
        if raced:
            self._stats["epoch_discard_pre"] += 1
            self._note_fate(op, "epoch")
            self._op_done(op)
            return None
        if evict_ev is not None:
            op.d2h_event = evict_ev  # recorded at the eviction (EVICT_D2H_EVENT)
        elif self._d2h_stream is not None:
            # A D2H issued into these pages before the eviction may still be in flight: the copy
            # waits for every D2H enqueued so far (_prepare_op). One issued later needs a new
            # allocation, which the stamps catch.
            op.d2h_event = torch.cuda.Event()
            op.d2h_event.record(self._d2h_stream)
        return op

    def _flush_deferred(self) -> None:
        """Pages-only ops of the last walk get one more look once the rest of that walk is in:
        a state op later in the same walk may be the child that makes them useful."""
        ops, self._deferred, self._deferred_walk = self._deferred, [], -1
        if not ops:
            return
        for op in ops:
            op.deferred = False
        c0 = time.thread_time()
        try:
            self._write_ops(ops, final=True)
        except Exception:  # noqa: BLE001
            self._note_error("write_op")
        finally:
            for op in ops:
                self._op_done(op)
        self._writer_cpu_s += time.thread_time() - c0

    def _write_op(self, op: L3Op, final: bool = False) -> None:
        self._write_ops([op], final)

    def _write_ops(self, ops: list, final: bool) -> None:
        """Plan and reserve each op in queue order, write them together, commit each in order. A key
        already planned in this pass writes the pass first, so dedupe sees it committed."""
        osx = self._op_stamps
        if osx is not None:
            osx.begin()
        ready, keys = [], set()
        for n_op, op in enumerate(ops):
            if ready and (not keys.isdisjoint(op.page_keys) or not keys.isdisjoint(op.state_keys)):
                self._write_ready(ready)
                ready, keys = [], set()
            t_os = time.perf_counter() if osx is not None else 0.0
            try:
                prep = self._prepare_op(op, final)
            except Exception:  # noqa: BLE001
                # Only this op is lost, as with a per-op write: _prepare_op reserves last, so a
                # raise leaves no block of its own; the ops already in `ready` go on with the pass.
                self._note_error("write_op")
                op.fate = op.fate or "error"
                prep = None
            if osx is not None:
                osx.lap(_OS_PREPARE, t_os)
            if prep is None and op.fate is not None and not op.deferred:
                self._note_fate(op, op.fate)
            if prep is not None:
                ready.append((op, *prep))
                keys.update(op.page_keys)
                keys.update(op.state_keys)
            if n_op % 4 == 3:  # every yield is a GIL hand-off; 4 ops' Python stays well under the stall bar
                _gil_yield()
        if ready:
            self._write_ready(ready)
        if osx is not None:
            osx.end(len(ops), sum(op.nbytes for op in ops))

    def _prepare_op(self, op: L3Op, final: bool) -> Optional[tuple]:
        """(plan, blocks) for an op that has something to write, else None (counted)."""
        st = self._stats
        if self._disabled_reason is not None or self._ix is None:
            st["op_drop_disabled"] += 1
            op.fate = "disabled"
            return None
        age = time.monotonic() - op.t_enq
        if not final:
            st["ops_in"] += 1
            self._lat["queue"].append(age)
        if age > self.stale_s:
            st["op_drop_stale"] += 1
            op.fate = "stale"
            return None
        plan = self._plan_op(op, final)
        if plan is None:
            return None
        ev = op.d2h_event
        if ev is not None and not ev.query():
            t_w, c0 = time.perf_counter(), time.thread_time()
            ev.synchronize()
            self._native_cpu_s += time.thread_time() - c0
            self._lat["d2h_wait"].append(time.perf_counter() - t_w)
        blocks = self._reserve_blocks(plan.nbytes)
        if blocks is None:
            st["op_drop_no_room"] += 1
            op.fate = "no_room"
            return None
        return plan, blocks

    def _write_ready(self, ready: list) -> None:
        """Write the reserved ops, then commit each in queue order. Raises nothing: an op whose
        write fails releases its blocks and the rest of the pass carries on, so a failure never
        leaves reserved blocks behind or costs later ops."""
        oks = [False] * len(ready)
        osx = self._op_stamps
        try:
            if self._zc:
                t_os = time.perf_counter() if osx is not None else 0.0
                oks = self._zc_write_batch(ready)
                if osx is not None:
                    osx.lap(_OS_PUT, t_os)
            else:
                oks = []
                for op, plan, blocks in ready:
                    try:
                        oks.append(self._copy_and_write(op, plan, blocks))
                    except Exception:  # noqa: BLE001
                        self._note_error("write_op")
                        oks.append(False)
        except Exception:  # noqa: BLE001
            self._note_error("write_op")
            oks = [False] * len(ready)
        finally:
            for i, (op, plan, blocks) in enumerate(ready):
                try:
                    written = bool(oks[i])
                    t_os = time.perf_counter() if osx is not None else 0.0
                    ok = written and self._commit(plan, blocks)
                    if osx is not None:
                        osx.lap(_OS_ACK, t_os)
                except Exception:  # noqa: BLE001
                    # _OpIndex.commit publishes nothing until it cannot fail, so a raise leaves
                    # the index without this op: its blocks go back (counted); later ops commit.
                    self._note_error("commit")
                    with self._ix_lock:
                        if not self._ix_owns(plan, blocks):
                            self.arena.release(blocks)
                    self._note_fate(op, "error")
                    continue
                if not ok:
                    with self._ix_lock:
                        self.arena.release(blocks)
                    self._note_fate(op, op.fate or ("write" if not written else "commit"))
                if i % 8 == 7:
                    _gil_yield()

    def _ix_owns(self, plan: _OpPlan, blocks: np.ndarray) -> bool:
        """Whether the index holds an op with exactly these blocks for the plan's first key
        (caller holds the index lock): such blocks must never go back to the arena."""
        ix = self._ix
        if plan.keys:
            r, rows = ix.page.get(plan.keys[0]), ix.pages
        elif plan.skeys:
            r, rows = ix.state.get(plan.skeys[0]), ix.states
        else:
            return False
        return r is not None and ix.blocks[int(rows.op[r])] is blocks

    def _plan_op(self, op: L3Op, final: bool) -> Optional[_OpPlan]:
        """Dedupe against L3 (keys already stored are touched, not rewritten) and the orphan rule;
        None when nothing is to be written (counted)."""
        st = self._stats
        n, span = len(op.page_keys), self._kv_span
        kv = _as_np(op.kv_host_indices)
        if (n == 0 or kv.size != n * span or op.page_epochs is None
                or (op.state_keys and op.state_epochs is None)):
            st["op_bad_shape"] += 1
            op.fate = "bad_shape"
            return None
        pos = {k: i for i, k in enumerate(op.page_keys)}
        if len(pos) != n or any(k not in pos for k in op.state_keys) or (op.state_keys and not self._state_pool):
            st["op_bad_shape"] += 1  # a state without its node's pages is never written
            op.fate = "bad_shape"
            return None
        with self._ix_lock:
            ix = self._ix
            new_p, new_s, touched = ix.page_ops_split(op.page_keys)
            for j, k in enumerate(op.state_keys):
                o = ix.state_op(k)
                if o < 0:
                    new_s.append(j)
                else:
                    touched.add(o)
            cold = op.cold and not any(ix.has_live_kids(op.page_keys[i]) for i in new_p)
            if op.cold and not cold:
                st["l3_cold_parent_kept"] += 1  # U2_COLD: its pages parent a live op; stays hot
            if cold:
                st["l3_cold_touch_skip"] += len(touched)  # U2_COLD: a dead chain promotes nothing
            else:
                for o in touched:
                    ix.touch_hot(o)  # re-offered: promote, no rewrite
            if touched:
                st["op_reoffer_touch"] += len(touched)
            if not new_p and not new_s:
                st["op_touch_only"] += 1
                return None
            if not op.state_keys and not any(ix.has_kids(k) for k in op.page_keys):
                if not final:
                    op.deferred = True
                    self._deferred.append(op)
                    self._deferred_walk = op.walk_no
                    return None
                st["op_orphan_skip"] += 1
                st["op_orphan_skip_pages"] += n
                op.fate = "orphan"
                return None
            if op.shallow and not any(ix.has_kids(k) for k in op.page_keys):
                st["l3_skip_shallow"] += 1  # SGLANG_K31_VICTIM_L3_MIN_TIP_TOKENS
                op.fate = "shallow"
                return None
        if any(self._obj_bytes.get(p, 0) <= 0 for p in self._kv_pools) or \
                (self._state_pool and self._obj_bytes.get(self._state_pool, 0) <= 0):
            self._learn_sizes(kv, op)
        plan = _OpPlan()
        plan.pages, plan.states, plan.kv = new_p, new_s, kv
        plan.cold = cold
        plan.slots = _as_np(op.state_host_indices) if op.state_keys else np.zeros(0, np.int64)
        plan.keys = tuple(op.page_keys[i] for i in new_p)
        plan.skeys = tuple(op.state_keys[j] for j in new_s)
        first = new_p[0] if new_p else -1
        plan.pkey = (op.parent_key if first == 0 else op.page_keys[first - 1]) if first >= 0 else None
        plan.page_ids = (kv[:: span] // span)[new_p] if new_p else np.zeros(0, np.int64)
        plan.state_ids = plan.slots[new_s] if new_s else np.zeros(0, np.int64)
        plan.units, off, plan.offs, plan.soffs = [], 0, [], []
        for a, i in enumerate(new_p):
            plan.units.append(("p", a, off, self._page_bytes))
            plan.offs.append(off)
            off += self._page_bytes
        for b, j in enumerate(new_s):
            plan.units.append(("s", b, off, self._state_bytes))
            plan.soffs.append(off)
            off += self._state_bytes
        plan.nbytes = off
        if off <= 0:
            st["op_bad_shape"] += 1  # object sizes still unknown
            op.fate = "bad_shape"
            return None
        plan.fps = np.zeros((len(new_p), max(1, len(self._kv_pools))), np.uint32)
        plan.sfps = np.zeros(len(new_s), np.uint32)
        return plan

    def _learn_sizes(self, kv: np.ndarray, op: L3Op) -> None:
        span = self._kv_span
        with self._lease():
            idx = torch.from_numpy(kv[:span].copy())
            sizes = {p: self._obj_size(p, idx) for p in self._kv_pools}
            if self._state_pool and op.state_keys:
                sizes[self._state_pool] = self._obj_size(
                    self._state_pool, torch.from_numpy(_as_np(op.state_host_indices)[:1].copy()))
        self._set_obj_sizes({k: v for k, v in sizes.items() if v > 0})

    def _lease(self):
        return self._layout_lease() if self._layout_lease is not None else contextlib.nullcontext()

    def _reserve_blocks(self, nbytes: int) -> Optional[np.ndarray]:
        need = -(-nbytes // _BLOCK)
        if need > (self.arena.n if self.arena is not None else 0):
            return None
        now = time.monotonic()
        with self._ix_lock:
            for _ in range(self._ix.n_live + 2):
                blocks = self.arena.alloc(need, self._seg_ok)
                if blocks is not None:
                    return blocks
                o, why = self._ix.pick_victim(now, self.evict_scan)
                if o < 0:
                    return None
                self._evict_locked(o, why, now)
        return None

    def _evict_locked(self, o: int, why: str, now: float) -> None:
        ix = self._ix
        if ix.cold[o]:
            # U2_COLD: cold ops leave young by design; evict_age stays the live ops' gauge.
            self._lat.setdefault("evict_age_cold", []).append(now - float(ix.commit_t[o]))
            self._stats["l3_evict_cold"] += 1
            if self._cold_evicted is None:
                self._cold_evicted = collections.OrderedDict()
            self._cold_evicted.update(dict.fromkeys(map(hash, ix.keys[o])))
            while len(self._cold_evicted) > self._evicted_cap:
                self._cold_evicted.popitem(last=False)
        else:
            self._lat["evict_age"].append(now - float(ix.commit_t[o]))
        self._stats["l3_evict"] += 1
        self._stats[f"l3_evict_{why}"] += 1
        if ix.reads[o] == 0:
            self._stats["l3_evict_never_read"] += 1
        rec = self._evicted_recent
        rec.update(dict.fromkeys(map(hash, ix.keys[o]), "evicted"))
        while len(rec) > self._evicted_cap:
            rec.popitem(last=False)
        self.arena.release(ix.evict(o))

    def _note_fate(self, op: L3Op, fate: str) -> None:
        """Remember why the op's keys have no live copy (lookup verdicts); writer thread. Its
        state keys are among its page keys."""
        self.note_unwritten(op.page_keys, fate)

    def note_unwritten(self, keys, fate: str) -> None:
        """Record keys a write never reached L3 with, and why. Any thread; also called by the
        walk for nodes it could not queue. Keys already held are skipped (deduped writes)."""
        noted = 0
        with self._ix_lock:
            ix, rec = self._ix, self._evicted_recent
            for k in keys:
                if ix is not None and (ix.page_op(k) >= 0 or ix.state_op(k) >= 0):
                    continue
                rec[hash(k)] = fate
                noted += 1
            while len(rec) > self._evicted_cap:
                rec.popitem(last=False)
        if noted:
            self._stats["unwritten_" + fate] += 1

    def _copy_and_write(self, op: L3Op, plan: _OpPlan, blocks: np.ndarray) -> bool:
        st = self._stats
        osx = self._op_stamps
        stage, stage_n = self._put_stage.data_ptr(), self._put_stage.numel()
        ep_kv, ep_m = self._epochs.get("kv"), self._epochs.get(self._state_space())
        units, u = plan.units, 0
        while u < len(units):
            c0, size, v = units[u][2], 0, u
            while v < len(units) and (size == 0 or size + units[v][3] <= self.chunk_bytes) \
                    and size + units[v][3] <= stage_n:
                size += units[v][3]
                v += 1
            if v == u:
                st["op_bad_shape"] += 1  # one object larger than the staging
                return False
            chunk = units[u:v]
            pa = [x[1] for x in chunk if x[0] == "p"]
            sa = [x[1] for x in chunk if x[0] == "s"]
            pid, pw = plan.page_ids[pa], op.page_epochs[np.asarray(plan.pages, np.int64)[pa]] if pa else None
            sid, sw = plan.state_ids[sa], op.state_epochs[np.asarray(plan.states, np.int64)[sa]] if sa else None
            if not self._epochs_hold(ep_kv, pid, pw, ep_m, sid, sw):
                st["epoch_discard_pre"] += 1
                op.fate = "epoch"
                return False
            t_os = time.perf_counter() if osx is not None else 0.0
            if not self._stage_chunk(plan, chunk, stage, c0):
                st["op_bad_shape"] += 1
                return False
            if osx is not None:
                t_os = osx.lap(_OS_STAGE, t_os)
            _full_barrier()
            if self._test_after_stage is not None:
                self._test_after_stage(op, chunk)
            if not self._epochs_hold(ep_kv, pid, pw, ep_m, sid, sw):
                st["epoch_discard"] += 1
                op.fate = "epoch"
                return False
            self._fingerprint_chunk(plan, chunk, stage, c0)
            if osx is not None:
                t_os = osx.lap(_OS_FP, t_os)
            delay = self.pacer.delay(size)
            if delay > 0:
                self._lat["pace"].append(delay)
                time.sleep(delay)
            if osx is not None:
                t_os = osx.lap(_OS_PACE, t_os)
            if not self._write_range(blocks, c0, size, stage):
                return False
            if osx is not None:
                osx.lap(_OS_PUT, t_os)
            u = v
        return True

    def _state_space(self) -> str:
        return _space_of(self._state_pool) if self._state_pool else "mamba"

    # ---- zero-copy write: host pool -> L3 blocks, no staging ----

    def _resolve(self, name: str, ids: np.ndarray, span: int) -> Optional[tuple]:
        """(ptrs (n, k), sizes (k,)) of whole pages (or slots) of one stored pool."""
        pool, lay = self.registered_pools[name], self._layouts.get(name)
        if lay is None:
            return _HostLayout.meta(pool, ids, span)
        return lay.ptrs(ids), lay.size

    def _spot_check(self, ids_by_pool: dict) -> bool:
        """One pool per op (round robin): its learned layout must still match the pool's own meta."""
        names = [n for n in ids_by_pool if self._layouts.get(n) is not None and ids_by_pool[n].size]
        if not names:
            return True
        self._layout_rr += 1
        name = names[self._layout_rr % len(names)]
        lay = self._layouts[name]
        if lay.check(self.registered_pools[name], int(ids_by_pool[name][-1])):
            return True
        self._layouts[name], self._layout_why[name] = None, "spot check failed"
        self._stats["layout_mismatch"] += 1
        _VLOG.warning("K31 L3 rev13: pool %s no longer matches its learned layout; using its own meta", name)
        return False

    def _zc_comps(self, plans: list, bases: np.ndarray) -> Optional[tuple]:
        """Every component of the plans' new objects as (src, len, stream offset) arrays, plan j's
        stream starting at bases[j]; fills each plan's fps / sfps from host memory. None (counted)
        if a pointer is not provably inside the registered buffers."""
        span, st = self._kv_span, self._stats
        pp = [j for j, pl in enumerate(plans) if len(pl.pages)]
        sp_ = [j for j, pl in enumerate(plans) if len(pl.states)]
        page_ids = np.concatenate([plans[j].page_ids for j in pp]) if pp else None
        state_ids = np.concatenate([plans[j].state_ids for j in sp_]) if sp_ else None
        if pp and (np.concatenate([plans[j].kv[::span] for j in pp]) % span).any():
            st["zc_unaligned"] += 1  # pages are addressed by their first index // span
            return None
        groups = []
        if pp:
            keys = [k for j in pp for k in plans[j].keys]
            offs = np.concatenate([np.asarray(plans[j].offs, np.int64) + bases[j] for j in pp])
            groups += [(n, page_ids, span, keys, offs, False) for n in self._kv_pools]
        if sp_:
            skeys = [k for j in sp_ for k in plans[j].skeys]
            soffs = np.concatenate([np.asarray(plans[j].soffs, np.int64) + bases[j] for j in sp_])
            groups.append((self._state_pool, state_ids, 1, skeys, soffs, True))
        if not self._spot_check({g[0]: g[1] for g in groups}):
            return None
        rng = {False: (int(page_ids.min()), int(page_ids.max())) if pp else None,
               True: (int(state_ids.min()), int(state_ids.max())) if sp_ else None}
        kh = {False: _key_hashes(groups[0][3], 0) if pp else None,
              True: _key_hashes(groups[-1][3], 0) if sp_ else None}
        src, ln, soff, objs, pool_off = [], [], [], [], 0
        for name, ids, sp, keys, offs, is_state in groups:
            lay, (lo, hi) = self._layouts.get(name), rng[is_state]
            if lay is not None and lo >= 0 and hi < lay.n_ids:  # coverage proven at setup
                P, z, total, coff = lay.ptrs(ids), lay.size, lay.total, lay.coff
            else:
                P, z = self._resolve(name, ids, sp)
                total, coff = int(z.sum()), np.concatenate(([0], np.cumsum(z)[:-1]))
                if self._views.which(P.reshape(-1), np.tile(z, ids.size)) is None:
                    st["zc_unregistered"] += 1
                    return None
            if total != (self._state_bytes if is_state else self._obj_bytes[name]):
                st["zc_bad_size"] += 1
                return None
            objs.append((P, z, kh[is_state] ^ np.uint64(hash(name) & 0xFFFFFFFFFFFFFFFF),
                         [f"{k}|{name}" for k in keys] if self.verify_full else None))
            src.append(P.reshape(-1))
            ln.append(np.tile(z, ids.size))
            soff.append((offs[:, None] + ((0 if is_state else pool_off) + coff)).reshape(-1))
            if not is_state:
                pool_off += total
        _gil_yield()
        c0 = time.thread_time()
        fps = _fp_batch(self._views, objs)
        if self.verify_full:  # zlib.crc32 drops the GIL for buffers over 5 KiB
            self._native_cpu_s += time.thread_time() - c0
        for g, (name, *_, is_state) in enumerate(groups):
            at = 0
            for j in (sp_ if is_state else pp):
                pl = plans[j]
                m = len(pl.states) if is_state else len(pl.pages)
                if is_state:
                    pl.sfps[:] = fps[g][at:at + m]
                else:
                    pl.fps[:, self._kv_pos[name]] = fps[g][at:at + m]
                at += m
        return np.concatenate(src), np.concatenate(ln), np.concatenate(soff)

    def _epoch_checker(self, ready: list):
        """Vectorized epoch test over any subset of the pass's ops: check(mask) -> bool per op, True
        where every new page and state still has its walk-time epoch."""
        ep_kv, ep_m = self._epochs.get("kv"), self._epochs.get(self._state_space())
        parts = []
        for want_attr, idx_attr, ids_attr, ep in (("page_epochs", "pages", "page_ids", ep_kv),
                                                   ("state_epochs", "states", "state_ids", ep_m)):
            ids, want, own = [], [], []
            for i, (op, plan, _) in enumerate(ready):
                pos = getattr(plan, idx_attr)
                if len(pos):
                    ids.append(getattr(plan, ids_attr))
                    want.append(getattr(op, want_attr)[np.asarray(pos, np.int64)])
                    own.append(np.full(len(pos), i, np.int64))
            if ids:
                parts.append((np.concatenate(ids), np.concatenate(want), np.concatenate(own), ep))
        n = len(ready)

        def check(mask: np.ndarray) -> np.ndarray:
            bad = np.zeros(n, bool)
            for ids, want, own, ep in parts:
                sel = mask[own]
                if not sel.any():
                    continue
                if ep is None:
                    bad[own[sel]] = True
                    continue
                arr, i_s = ep.arr, ids[sel]
                inside = i_s < arr.size  # the writer never grows the array: a missing page changed
                changed = ~inside
                changed[inside] = arr[i_s[inside]] != want[sel][inside]
                bad[own[sel][changed]] = True
            return mask & ~bad

        return check

    def _zc_write_batch(self, ready: list) -> list:
        """RDMA-write a pass of ops straight from host memory into their blocks: their streams laid
        end to end, one transfer per segment per pacing chunk. An op counts only if its epochs
        still hold after the chunk that completes it: no free (hence no reuse) of its pages began
        before the NIC finished reading them."""
        st, n = self._stats, len(ready)
        check = self._epoch_checker(ready)
        ok = check(np.ones(n, bool))
        st["epoch_discard_pre"] += int(n - ok.sum())
        for i in np.flatnonzero(~ok).tolist():
            ready[i][0].fate = "epoch"
        live = np.flatnonzero(ok).tolist()
        if not live:
            return ok.tolist()
        _gil_yield()
        plans = [ready[i][1] for i in live]
        nblk = np.array([ready[i][2].size for i in live], np.int64)
        bases = (np.cumsum(nblk) - nblk) * _BLOCK
        blocks = np.concatenate([ready[i][2] for i in live])
        ends = bases + np.array([pl.nbytes for pl in plans], np.int64)
        cb = max(self.chunk_bytes, int(self.pacer.rate * self.pacer.burst))  # one burst per chunk
        affine = all(self._layouts.get(nm) is not None for nm in self._stored_pools())
        if not affine:  # the lease covers pointers and transfers of the whole pass: pace up front
            self._pace(int(ends[-1]))
        with contextlib.nullcontext() if affine else self._lease():
            comps = self._zc_comps(plans, bases)
            if comps is None:
                st["op_drop_zc"] += len(live)
                ok[live] = False
                for i in live:
                    ready[i][0].fate = "zc"
                return ok.tolist()
            _gil_yield()
            _, seg, local, remote, nb, ps = _split_pieces(blocks, comps[2], comps[1], comps[0], self.arena.addr,
                                                          self.arena.seg)
            chunk = ps // cb
            order = np.lexsort((seg, chunk))
            chunk, seg = chunk[order], seg[order]
            cut = [0] + (np.flatnonzero((chunk[1:] != chunk[:-1]) | (seg[1:] != seg[:-1])) + 1).tolist() + [seg.size]
            gch, gseg = chunk[cut[:-1]].tolist(), seg[cut[:-1]].tolist()
            lo, rl, zl = local[order].tolist(), remote[order].tolist(), nb[order].tolist()
            chunk_bytes = np.bincount(chunk, weights=nb[order]).tolist()
            end_chunk = ((ends - 1) // cb).tolist()
            pending = np.zeros(n, bool)
            pending[live] = True
            for g in range(len(gch)):
                c = gch[g]
                if affine and (g == 0 or gch[g - 1] != c):
                    self._pace(int(chunk_bytes[c]))
                if not self._xfer_write(gseg[g], lo[cut[g]:cut[g + 1]], rl[cut[g]:cut[g + 1]], zl[cut[g]:cut[g + 1]]):
                    ok[pending] = False
                    return ok.tolist()
                if g + 1 == len(gch) or gch[g + 1] != c:
                    done = np.zeros(n, bool)
                    done[[live[j] for j, e in enumerate(end_chunk) if e <= c and pending[live[j]]]] = True
                    if done.any():
                        _full_barrier()
                        if self._test_after_stage is not None:
                            for i in np.flatnonzero(done).tolist():
                                self._test_after_stage(ready[i][0], list(range(len(ready[i][1].pages))))
                        held = check(done)
                        st["epoch_discard"] += int(done.sum() - held.sum())
                        for i in np.flatnonzero(done & ~held).tolist():
                            ready[i][0].fate = "epoch"
                        ok[done & ~held] = False
                        pending[done] = False
        st["put_bytes"] += int(sum(ready[i][1].nbytes for i in np.flatnonzero(ok).tolist()))
        return ok.tolist()

    def _pace(self, nbytes: int) -> None:
        delay = self.pacer.delay(nbytes)
        if delay > 0:
            self._lat["pace"].append(delay)
            time.sleep(delay)

    def _xfer_write(self, seg: int, lp: list, rp: list, zz: list) -> bool:
        rc = -9
        if self._seg_ok[seg]:
            c0 = time.thread_time()
            try:
                rc = self.transport.write(self.segments[seg].session, lp, rp, zz)
            except Exception:  # noqa: BLE001
                self._note_error("write")
                rc = -8
            self._native_cpu_s += time.thread_time() - c0
        if rc != 0:
            self._stats["write_fail"] += 1
            self._segment_error(seg, f"write rc={rc}")
            return False
        return True

    @staticmethod
    def _epochs_hold(ep_kv, pid, pw, ep_m, sid, sw) -> bool:
        if pw is not None and (ep_kv is None or not ep_kv.unchanged(pid, pw)):
            return False
        if sw is not None and (ep_m is None or not ep_m.unchanged(sid, sw)):
            return False
        return True

    def _stage_chunk(self, plan: _OpPlan, chunk, stage: int, c0: int) -> bool:
        """Copy the chunk's host objects into staging at their stream offsets, under the layout
        lease; False if an object's size is not what the plan assumed."""
        span = self._kv_span
        pa = [x for x in chunk if x[0] == "p"]
        sa = [x for x in chunk if x[0] == "s"]
        moves = []
        with self._lease():
            if pa:
                idx = np.concatenate([plan.kv[plan.pages[x[1]] * span:(plan.pages[x[1]] + 1) * span] for x in pa])
                t = torch.from_numpy(idx)
                pool_off = 0
                for name in self._kv_pools:
                    ptrs, sizes = self.registered_pools[name].get_page_buffer_meta(t)
                    per = len(ptrs) // len(pa)
                    want = self._obj_bytes[name]
                    for m, x in enumerate(pa):
                        comps = list(zip(ptrs[m * per:(m + 1) * per], sizes[m * per:(m + 1) * per]))
                        if sum(int(z) for _, z in comps) != want:
                            return False
                        dst = stage + x[2] - c0 + pool_off
                        for p, z in _coalesce(comps):
                            moves.append((dst, p, z))
                            dst += z
                    pool_off += want
            if sa:
                pool = self.registered_pools[self._state_pool]
                t = torch.from_numpy(plan.slots[[plan.states[x[1]] for x in sa]].copy())
                ptrs, sizes = pool.get_page_buffer_meta(t)
                per = len(ptrs) // len(sa)
                for m, x in enumerate(sa):
                    comps = list(zip(ptrs[m * per:(m + 1) * per], sizes[m * per:(m + 1) * per]))
                    if sum(int(z) for _, z in comps) != self._state_bytes:
                        return False
                    dst = stage + x[2] - c0
                    for p, z in _coalesce(comps):
                        moves.append((dst, p, z))
                        dst += z
            return self._gather_into_stage(moves, stage, chunk[-1][2] + chunk[-1][3] - c0)

    def _gather_into_stage(self, moves, stage: int, size: int) -> bool:
        """One torch.cat into the staging: a single GIL release per chunk. A memmove per object
        re-takes the GIL each time, and with the scheduler thread busy every re-take waits the
        5 ms switch interval."""
        moves.sort()
        views, at = [], stage
        for d, s, z in moves:
            if d != at:
                return False  # the objects must tile the chunk exactly
            views.append(torch.frombuffer((ctypes.c_uint8 * z).from_address(s), dtype=torch.uint8))
            at += z
        if at != stage + size:
            return False
        base = self._put_stage.data_ptr()
        c0 = time.thread_time()
        torch.cat(views, out=self._put_stage[stage - base: stage - base + size])
        self._native_cpu_s += time.thread_time() - c0
        return True

    def _fingerprint_chunk(self, plan: _OpPlan, chunk, stage: int, c0: int) -> None:
        """Staged objects are contiguous: the same _fp_objects stream as the host components."""
        pa = [(a, stage + off - c0) for kind, a, off, _ in chunk if kind == "p"]
        sa = [(a, stage + off - c0) for kind, a, off, _ in chunk if kind == "s"]
        if pa:
            rows = np.asarray([a for a, _ in pa], np.int64)
            keys = [plan.keys[a] for a, _ in pa]
            o = np.asarray([b for _, b in pa], np.int64)
            for c, name in enumerate(self._kv_pools):
                z = self._obj_bytes[name]
                fk = [f"{k}|{name}" for k in keys] if self.verify_full else None
                plan.fps[rows, c] = _fp_objects(self._views, o[:, None], np.array([z], np.int64),
                                                _key_hashes(keys, hash(name)), fk)
                o = o + z
        if sa:
            keys = [plan.skeys[a] for a, _ in sa]
            fk = [f"{k}|{self._state_pool}" for k in keys] if self.verify_full else None
            plan.sfps[[a for a, _ in sa]] = _fp_objects(
                self._views, np.asarray([[b] for _, b in sa], np.int64), np.array([self._state_bytes], np.int64),
                _key_hashes(keys, hash(self._state_pool)), fk)

    def _write_range(self, blocks: np.ndarray, off: int, n: int, stage: int) -> bool:
        by_seg: dict = {}
        local = stage
        for seg, raddr, take in self.arena.extents(blocks, off, n):
            lp, rp, zz = by_seg.setdefault(seg, ([], [], []))
            lp.append(local)
            rp.append(raddr)
            zz.append(take)
            local += take
        for seg, (lp, rp, zz) in by_seg.items():
            rc = -9
            if self._seg_ok[seg]:
                c0 = time.thread_time()
                try:
                    rc = self.transport.write(self.segments[seg].session, lp, rp, zz)
                except Exception:  # noqa: BLE001
                    self._note_error("write")
                    rc = -8
                self._native_cpu_s += time.thread_time() - c0
            if rc != 0:
                self._stats["write_fail"] += 1
                self._segment_error(seg, f"write rc={rc}")
                return False
        self._stats["put_bytes"] += n
        return True

    def _commit(self, plan: _OpPlan, blocks: np.ndarray) -> bool:
        now = time.monotonic()
        with self._ix_lock:
            if not self._seg_ok[self.arena.seg[blocks]].all():
                self._stats["commit_seg_down"] += 1
                return False
            if self._disabled_reason is not None:
                self._stats["op_drop_disabled"] += 1
                return False
            _, touched = self._ix.commit(now=now, blocks=blocks, nbytes=plan.nbytes, pkey=plan.pkey,
                                         keys=plan.keys, offs=plan.offs, fps=plan.fps, skeys=plan.skeys,
                                         soffs=plan.soffs, sfps=plan.sfps, cold=plan.cold)
        st = self._stats
        if plan.cold:
            st["l3_cold_insert"] += 1
            self._cold_on = True
        st["commits"] += 1
        st["commit_pages"] += len(plan.keys)
        st["commit_states"] += len(plan.skeys)
        st["commit_bytes"] += plan.nbytes
        st["child_touch"] += touched
        return True

    def _segment_error(self, seg: int, what: str) -> None:
        """Fail-soft: a store that errors is taken out with every op that has a block on it
        (a restarted store must never serve stale bytes); re-probed later."""
        now = time.monotonic()
        with self._ix_lock:
            self.segments[seg].errors += 1
            self._stats["seg_errors"] += 1
            if not self._seg_ok[seg]:
                return
            self._seg_ok[seg] = False
            self.segments[seg].healthy, self.segments[seg].down_t = False, time.time()
            self._seg_up -= 1
            dropped = 0
            if self._ix is not None:
                for o in self._ix.lru_order():
                    if (self.arena.seg[self._ix.blocks[o]] == seg).any():
                        if self._ix.pins[o]:
                            self._ix.bad[o] = 1  # its reader fails on its own; evicted first later
                        else:
                            self._evict_locked(o, "seg_down", now)
                        dropped += 1
            self._stats["seg_dropped_ops"] += dropped
        _VLOG.warning("K31 L3 rev13: segment %s down (%s); %d ops dropped; recompute covers them",
                      self.segments[seg].lender, what, dropped)

    def _revive_segments(self) -> None:
        now = time.time()
        for seg in self.segments:
            if seg.healthy or now - seg.down_t < self.retry_s or not seg.token:
                continue
            seg.down_t = now
            with self._get_lock:
                dst = self._get_stage.data_ptr()
                rc = self.transport.read(seg.session, [dst], [seg.token_addr], [len(seg.token)])
                ok = rc == 0 and ctypes.string_at(dst, len(seg.token)) == seg.token
            if ok:
                with self._ix_lock:
                    seg.healthy = True
                    self._seg_ok[seg.idx] = True
                    self._seg_up += 1
                    self.arena.unpark(seg.idx)
                _VLOG.warning("K31 L3 rev13: segment %s back (token verified)", seg.lender)

    def _housekeeping(self) -> None:
        try:
            self._revive_segments()
        except Exception:  # noqa: BLE001
            self._note_error("revive")
        if time.time() - self._win_t >= self.window_s:
            try:
                self._log_window()
            except Exception:  # noqa: BLE001
                self._note_error("log")

    # ---- lookups and reads (prefetch threads) ----

    def _present_op(self, pool_name: str, key: str) -> int:
        """Op holding this pool's object for key, or -1 (caller holds the index lock)."""
        if pool_name in self._kv_pos:
            return self._ix.page_op(key)
        if pool_name == self._state_pool:
            return self._ix.state_op(key)
        return -1

    # ---- lookup gate (SGLANG_K31_VICTIM_L3_LOOKUP_GATE=1), scheduler thread ----

    def _gate_note_pending(self, keys, t: float) -> None:
        """Keys just handed to the writer (evict records or walk ops), stamped with the time the
        writer's stale check measures from; entries older than gate_pending_s are dropped."""
        d = self._gate_pending
        for k in keys:
            if k in d:
                d.move_to_end(k)
            d[k] = t
        horizon = t - self.gate_pending_s
        while d:
            k0 = next(iter(d))
            if d[k0] >= horizon:
                break
            del d[k0]

    def k31_lookup_gate_peek(self, key: str) -> Optional[bool]:
        """Can this rank's L3 hold `key` (an arrival lookup's first page) when a lookup would read
        it? True: the index holds it, or a write of it was queued within gate_pending_s. False:
        neither, so this rank's lookup reads 0 pages and the rank-agreed MIN of the lookup is 0.
        None: cannot tell (gate off, tier off, or the index lock busy: never waited for unless
        LOOKUP_GATE_LOCK_MS > 0)."""
        if not self.lookup_gate or self._disabled_reason is not None or self._ix is None:
            return None
        st = self._stats
        t = self._gate_pending.get(key)
        if t is not None and time.monotonic() - t <= self.gate_pending_s:
            st["gate_pending"] += 1
            return True
        if not (self._ix_lock.acquire(blocking=False) if self.gate_lock_s <= 0
                else self._ix_lock.acquire(timeout=self.gate_lock_s)):
            st["gate_lock_busy"] += 1
            return None
        try:
            held = self._ix.page_op(key) >= 0
        finally:
            self._ix_lock.release()
        st["gate_held" if held else "gate_absent"] += 1
        return held

    def k31_lookup_gate_stats(self) -> dict:
        st = self._stats
        out = {k: st.get(k, 0) for k in ("gate_held", "gate_pending", "gate_absent", "gate_lock_busy")}
        out["gate_pending_keys"] = len(self._gate_pending)
        return out

    def batch_exists(self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None) -> int:
        return self._exists_kv(keys)[0]

    def _exists_kv(self, keys: List[str]) -> tuple:
        """(leading KV pages held, why the next key is not: None when all are held, "evicted",
        a write fate from the memo, or "absent": never offered, uncovered, or memo overflow)."""
        if self._ix is None or not keys:
            return 0, None if not keys else "absent"
        n, why = 0, None
        with self._ix_lock:
            for k in keys:
                if self._ix.page_op(k) < 0:
                    break
                n += 1
            if n < len(keys):
                why = self._evicted_recent.get(hash(keys[n]), "absent")
        if why == "evicted":
            self._stats["miss_evicted"] += 1
            if self._cold_evicted is not None and hash(keys[n]) in self._cold_evicted:
                self._stats["l3_cold_miss"] += 1  # U2_COLD: a false mark's cost
        elif why is not None:
            self._stats["miss_" + ("absent" if why == "absent" else "unwritten")] += 1
        self._stats["exists_queries"] += 1
        self._stats["exists_kv_pages"] += n
        return n, why

    def exists(self, key: str) -> bool:
        if self._ix is None:
            return False
        with self._ix_lock:
            return self._ix.page_op(key) >= 0

    def batch_exists_v2(self, keys: List[str], pool_transfers: Optional[List[PoolTransfer]] = None,
                        extra_info: Optional[HiCacheStorageExtraInfo] = None) -> PoolTransferResult:
        meta = getattr(extra_info, "extra_info", None)
        meta = meta if isinstance(meta, dict) else None
        verdict = meta.get("lookup_verdict") if meta is not None else None
        kv_pages, why = self._exists_kv(keys)
        if isinstance(verdict, dict):
            verdict.update(kv_pages=kv_pages, miss=why, restorable=0, stop=0, gate=None)
        hit_count: dict = {PoolName.KV: kv_pages} if kv_pages else {}
        restorable = list(range(1, kv_pages + 1))
        if not restorable:
            return PoolTransferResult(0, hit_count, [])
        for transfer in pool_transfers or []:
            if not restorable:
                break
            name = _pool_str(transfer.name)
            with self._ix_lock:
                page_exists = [self._present_op(name, k) >= 0 for k in keys[:kv_pages]]
            boundary, pool_restorable = 0, []
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                boundary = page_exists.index(False) if False in page_exists else kv_pages
                pool_restorable = list(range(1, boundary + 1))
            elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                trailing = max(1, len(transfer.keys) if transfer.keys else 1)
                for prefix_len in range(kv_pages, 0, -1):
                    if all(page_exists[i] for i in range(max(0, prefix_len - trailing), prefix_len)):
                        pool_restorable.append(prefix_len)
                        if boundary == 0:
                            boundary = prefix_len
            if boundary:
                hit_count[transfer.name] = boundary
            allowed = set(pool_restorable)  # an unknown policy restores nothing (fail closed)
            restorable = [p for p in restorable if p in allowed]
        if isinstance(verdict, dict):
            verdict["restorable"] = restorable[-1] if restorable else 0
            if restorable and restorable[-1] < kv_pages:
                verdict["miss"] = "no_state"  # pages past the deepest stop hold no state
        if meta is not None and meta.get("load_resumable"):
            long_enough = restorable  # the deepest resumable point, whatever it loads
        else:
            # no restorable stop at all, or only stops under MIN_LOAD_TOKENS past the query start
            min_pages = -(-self.min_load_tokens // max(1, self.page_tokens))
            long_enough = [p for p in restorable if p >= min_pages]
        if not long_enough:
            if not restorable:
                self._stats["exists_no_stop"] += 1
            else:
                self._stats["exists_below_min"] += 1
                if meta is not None:
                    # A resumable stop declined for its length (the loaded-span control arm).
                    self._stats["declined_resumable"] += 1
                if isinstance(verdict, dict):
                    verdict["gate"] = "min_load"
            return PoolTransferResult(0, hit_count, [])
        restorable = long_enough
        final = restorable[-1]
        self._stats["exists_restorable_pages"] += final
        if isinstance(verdict, dict):
            verdict["stop"] = final
        return PoolTransferResult(final, hit_count, restorable)

    def batch_get_v1(self, keys: List[str], host_indices: torch.Tensor,
                     extra_info: Optional[HiCacheStorageExtraInfo] = None) -> List[bool]:
        return self._get_into("kv", keys, host_indices)

    def batch_get_v2(self, transfers: List[PoolTransfer],
                     extra_info: Optional[HiCacheStorageExtraInfo] = None) -> dict:
        out = {}
        for t in transfers:
            keys = list(t.keys or [])
            if t.host_indices is None or not keys:
                out[t.name] = [False] * len(keys)
                continue
            out[t.name] = self._get_into(_pool_str(t.name), keys, t.host_indices)
        return out

    def _d2h_fence(self) -> None:
        """A write-back D2H still in flight into a just-freed host page could land on top of the
        bytes this read writes there: wait for every D2H enqueued so far (prefetch IO thread)."""
        if self._d2h_stream is None:
            return
        t0 = time.perf_counter()
        ev = torch.cuda.Event()
        ev.record(self._d2h_stream)
        ev.synchronize()
        self._lat["d2h_fence"].append(time.perf_counter() - t0)

    def _locate(self, pool_name: str, keys: List[str]) -> list:
        """(key, op, stream offset, bytes, fp) for the leading run of keys; pins each op
        (caller holds the index lock)."""
        ix, plan = self._ix, []
        if pool_name in self._kv_pos:
            c = self._kv_pos[pool_name]
            pre = sum(self._obj_bytes[n] for n in self._kv_pools[:c])
            size = self._obj_bytes[pool_name]
            for k in keys:
                o = ix.page_op(k)
                if o < 0:
                    break
                r = ix.page[k]
                plan.append((k, o, int(ix.pages.off[r]) + pre, size, int(ix.pages.fp[r, c])))
        elif pool_name == self._state_pool:
            for k in keys:
                o = ix.state_op(k)
                if o < 0:
                    break
                r = ix.state[k]
                plan.append((k, o, int(ix.states.off[r]), self._state_bytes, int(ix.states.fp[r, 0])))
        for _, o, _, _, _ in plan:
            ix.pins[o] += 1
        return plan

    def _get_into(self, pool_name: str, keys: List[str], host_indices: torch.Tensor) -> List[bool]:
        """Fill the given host pages with keys from L3 (a leading run only). Every failure reads as
        a miss for that key and every key after it."""
        result = [False] * len(keys)
        pool = self.registered_pools.get(pool_name)
        if self._disabled_reason or self._ix is None or not keys or pool is None:
            return result
        t0 = time.perf_counter()
        with self._ix_lock:
            plan = self._locate(pool_name, keys)
        if not plan:
            self._stats["get_miss"] += 1
            return result
        ok = [False] * len(plan)
        bad_ops: set = set()
        try:
            self._d2h_fence()
            span = int(host_indices.numel()) // len(keys)
            if self._zc and self._zc_reads:
                self._zc_read(pool_name, plan, _as_np(host_indices)[: span * len(plan)], span, ok, bad_ops)
            else:
                ptrs, sizes = pool.get_page_buffer_meta(host_indices.reshape(-1)[: span * len(plan)])
                per = len(ptrs) // len(plan)
                self._read_plan(plan, ptrs, sizes, per, pool_name, ok, bad_ops)
        except Exception:  # noqa: BLE001
            self._note_error("get")
        ok_n = 0
        while ok_n < len(plan) and ok[ok_n]:
            ok_n += 1
        now = time.monotonic()
        with self._ix_lock:
            ix = self._ix
            for _, o, _, _, _ in plan:
                ix.pins[o] -= 1
            for o in {p[1] for p in plan[:ok_n]}:
                if ix.live[o]:
                    ix.reads[o] += 1
                    if ix.cold[o]:
                        self._stats["l3_cold_read"] += 1  # U2_COLD: a false mark, served
                        ix.cold[o] = 0
                    ix.demote(o, now + self.read_grace_s)  # exclusive tiering: read means re-admitted
            for o in bad_ops:
                if ix.live[o]:
                    ix.bad[o] = 1  # never served again; the writer evicts it first
        for i in range(ok_n):
            result[i] = True
        if ok_n:
            self._stats["hits"] += ok_n
            self._stats[f"hits_l3_{pool_name}"] += ok_n
        self._lat["get"].append(time.perf_counter() - t0)
        return result

    def _zc_read(self, pool_name: str, plan: list, hi: np.ndarray, span: int, ok: list, bad_ops: set) -> None:
        """RDMA-read the plan's objects straight into the given host pages (registered memory),
        then fingerprint them there; a mismatch ends the served run."""
        n, lay = len(plan), self._layouts.get(pool_name)
        first = hi[::span]
        if lay is not None and lay.span == span and not (first % span).any():
            P, z = lay.ptrs(first // span), lay.size
        else:
            p, zz = self.registered_pools[pool_name].get_page_buffer_meta(torch.from_numpy(hi.copy()))
            P = np.asarray(p, np.int64).reshape(n, -1)
            z = np.asarray(zz, np.int64).reshape(n, -1)[0]
        size = plan[0][3]
        if int(z.sum()) != size or self._views.which(P.reshape(-1), np.tile(z, n)) is None:
            self._stats["get_zc_unregistered"] += 1
            return
        soff = np.asarray([x[2] for x in plan], np.int64)
        ops = [x[1] for x in plan]
        cz = np.concatenate(([0], np.cumsum(z)[:-1]))
        coff = soff[:, None] + cz[None, :]
        parts, i = [], 0
        while i < n:  # runs of keys in the same op share its blocks
            j = i + 1
            while j < n and ops[j] == ops[i]:
                j += 1
            m = j - i
            parts.append(_split_pieces(self._ix.blocks[ops[i]], coff[i:j].reshape(-1), np.tile(z, m),
                                       P[i:j].reshape(-1), self.arena.addr, self.arena.seg)[1:5])
            i = j
        seg, local, remote, nb = (np.concatenate([q[k] for q in parts]) for k in range(4))
        order = np.argsort(seg, kind="stable")
        seg = seg[order]
        cut = [0] + (np.flatnonzero(seg[1:] != seg[:-1]) + 1).tolist() + [seg.size]
        lo, rl, zl = local[order].tolist(), remote[order].tolist(), nb[order].tolist()
        for g in range(len(cut) - 1):
            sg, a, b = int(seg[cut[g]]), cut[g], cut[g + 1]
            rc = -9
            if self._seg_ok[sg]:
                try:
                    rc = self.transport.read(self.segments[sg].session, lo[a:b], rl[a:b], zl[a:b])
                except Exception:  # noqa: BLE001
                    self._note_error("read")
                    rc = -8
            if rc != 0:
                self._read_failed(sg, rc, zero_copy=True)
                return
        keys = [x[0] for x in plan]
        fk = [f"{k}|{pool_name}" for k in keys] if self.verify_full else None
        fp = _fp_objects(self._views, P, z, _key_hashes(keys, hash(pool_name)), fk)
        good = fp == np.asarray([x[4] for x in plan], np.uint32)
        m = n if good.all() else int(np.argmin(good))
        for i in range(m):
            ok[i] = True
        if m < n:
            self._stats["get_fp_mismatch"] += 1
            bad_ops.add(ops[m])
        self._stats["hit_bytes"] += m * size

    def _read_failed(self, seg: int, rc: int, zero_copy: bool) -> None:
        """After a failed read the caller's destination (host pages, or the get staging) is reused at
        once: wait out any sibling transfer of the failed batch first; then read through staging."""
        self._stats["get_fail"] += 1
        self._segment_error(seg, f"read rc={rc}")
        if self.read_fail_hold_s > 0:
            self._stats["get_fail_hold"] += 1
            time.sleep(self.read_fail_hold_s)
        if zero_copy and self._zc_reads:
            self._zc_reads = False
            _VLOG.warning("K31 L3 rev13: zero-copy reads off after a failed read (rc=%s); staging reads from now",
                          rc)

    def _read_plan(self, plan, ptrs, sizes, per, pool_name, ok, bad_ops) -> None:
        stage_n, base = self._get_stage.numel(), self._get_stage.data_ptr()
        with self._get_lock:
            pos = 0
            while pos < len(plan):
                j, used = pos, 0
                while j < len(plan) and used + plan[j][3] <= stage_n:
                    used += plan[j][3]
                    j += 1
                if j == pos:
                    return  # object larger than the staging: miss
                by_seg: dict = {}
                off = 0
                for k, o, soff, size, _ in plan[pos:j]:
                    for seg, raddr, take in self.arena.extents(self._ix.blocks[o], soff, size):
                        lp, rp, zz = by_seg.setdefault(seg, ([], [], []))
                        lp.append(base + off)
                        rp.append(raddr)
                        zz.append(take)
                        off += take
                for seg, (lp, rp, zz) in by_seg.items():
                    rc = -9
                    if self._seg_ok[seg]:
                        try:
                            rc = self.transport.read(self.segments[seg].session, lp, rp, zz)
                        except Exception:  # noqa: BLE001
                            self._note_error("read")
                            rc = -8
                    if rc != 0:
                        self._read_failed(seg, rc, zero_copy=False)  # under the get lock: staging held too
                        return
                off, pairs = 0, []
                for i in range(pos, j):
                    k, o, _, size, fp = plan[i]
                    d = [(int(p), int(z)) for p, z in zip(ptrs[i * per:(i + 1) * per], sizes[i * per:(i + 1) * per])]
                    want = _fp_objects(self._views, np.array([[base + off]], np.int64), np.array([size], np.int64),
                                       _key_hashes([k], hash(pool_name)),
                                       [f"{k}|{pool_name}"] if self.verify_full else None)
                    if sum(z for _, z in d) != size or want is None or int(want[0]) != fp:
                        self._stats["get_fp_mismatch"] += 1
                        bad_ops.add(o)
                        break
                    src = base + off
                    for dp, z in d:
                        pairs.append((dp, src, z))
                        src += z
                    off += size
                    ok[i] = True
                _parallel_copy(pairs, self._get_executor)
                self._stats["hit_bytes"] += off
                if not all(ok[pos:j]):
                    return
                pos = j

    # ---- unused write path (HiCache's storage writes are bypassed in victim mode) ----

    def batch_set_v1(self, keys, host_indices, extra_info=None) -> List[bool]:
        return [False] * len(keys)

    def batch_set_v2(self, transfers, extra_info=None) -> dict:
        return {t.name: [False] * len(t.keys or []) for t in transfers}

    def get(self, key, target_location=None, target_sizes=None):
        return None

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        return [None] * len(keys)

    def set(self, key, value=None, target_location=None, target_sizes=None) -> bool:
        return False

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None) -> bool:
        return False

    def clear(self) -> bool:
        if self._ix is None:
            return True
        now = time.monotonic()
        with self._ix_lock:
            for o in self._ix.lru_order():
                if not self._ix.pins[o]:
                    self._evict_locked(o, "clear", now)
        return True

    def close(self) -> None:
        self._stop.set()
        self._opq.put(None)

    def drain(self, timeout: float = 30.0) -> bool:
        """Test and bench helper: wait until every submitted op (and queued record) is processed."""
        t = time.time()
        while time.time() - t < timeout:
            if (self._deq_ops >= self._enq_ops and not self._deferred and not self._pending
                    and not self._evq and not self._evq_busy):
                return True
            time.sleep(0.005)
        return False

    # ---- counters ----

    def _note_error(self, where: str) -> None:
        self._stats[f"err_{where}"] += 1
        if self._errors_logged < 20:
            self._errors_logged += 1
            _VLOG.exception("K31 L3 rev13: %s error (fail-soft, counted)", where)

    @staticmethod
    def _pct(xs, q):
        if not xs:
            return 0.0
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(q * len(xs)))]

    @staticmethod
    def _gc_counts() -> tuple:
        import gc

        return tuple(s.get("collections", 0) for s in gc.get_stats())

    def stats_snapshot(self) -> dict:
        snap = dict(self._stats)
        if self._ix is not None:
            with self._ix_lock:
                snap["l3_ops"] = self._ix.n_live
                snap["l3_pages"] = len(self._ix.page)
                snap["l3_states"] = len(self._ix.state)
                snap["l3_used_gib"] = round(self._ix.used_blocks * _BLOCK / 2**30, 2)
        snap["l3_cap_gib"] = round((self.arena.n if self.arena is not None else 0) * _BLOCK / 2**30, 2)
        snap["healthy_segments"] = self._seg_up
        return snap

    def get_stats(self):
        """check_hicache_events takes None or a StorageMetrics; tier counters: stats_snapshot()."""
        return None

    @staticmethod
    def _new_lat() -> dict:
        return {"queue": [], "op": [], "pace": [], "d2h_wait": [], "get": [], "d2h_fence": [], "evict_age": [],
                "batch_ops": []}

    def _log_window(self) -> None:
        now = time.time()
        dt, self._win_t = now - self._win_t, now
        old, self._lat = self._lat, self._new_lat()
        p = {k: (len(v), self._pct(list(v), 0.5), self._pct(list(v), 0.9), self._pct(list(v), 0.99))
             for k, v in old.items()}
        s = self.stats_snapshot()
        g = self._gc_counts()
        gd = [a - b for a, b in zip(g, self._gc_last)]
        self._gc_last = g
        cpu, self._writer_cpu_s = self._writer_cpu_s, 0.0
        native, self._native_cpu_s = self._native_cpu_s, 0.0
        _VLOG.info(
            "K31 L3 rev13 window %.0fs (counts cumulative): ops_in=%d commits=%d commit_GB=%.2f pages=%d states=%d "
            "reoffer_touch=%d touch_only=%d orphan_skip=%d l3_skip_shallow=%d drop(stale/disabled/no_room/bad_shape)=%d/%d/%d/%d "
            "epoch_discard(pre/post)=%d/%d write_fail=%d queue ops=%d MB=%.0f queue_s p50/p99=%.2f/%.2f "
            "op_ms p50/p99=%.1f/%.1f writer_cpu_ms=%.0f writer_gil_ms=%.1f zc=%s drop_zc=%d layout_mismatch=%d "
            "pace_ms=%.0f d2h_wait n=%d | "
            "used=%s/%s GiB ops=%s evict=%d (dead=%d live=%d grace=%d bad=%d) evict_age_s p50/p90=%.0f/%.0f "
            "never_read=%.2f | exists=%d exists_pages=%d restorable_pages=%d below_min=%d miss_evicted=%d "
            "hits=%d hit_GB=%.2f read/written=%.3f get_ms p50/p99=%.1f/%.1f get_fail=%d fp_mismatch=%d "
            "d2h_fence_ms p99=%.2f | seg_err=%d healthy=%d/%d per_pool=%s errs=%s | sched=%s | "
            "gc gen0/1/2=%d/%d/%d gc2 total_ms=%.1f max_ms=%.1f",
            dt, s.get("ops_in", 0), s.get("commits", 0), s.get("commit_bytes", 0) / 1e9, s.get("commit_pages", 0),
            s.get("commit_states", 0), s.get("op_reoffer_touch", 0), s.get("op_touch_only", 0),
            s.get("op_orphan_skip", 0), s.get("l3_skip_shallow", 0), s.get("op_drop_stale", 0), s.get("op_drop_disabled", 0),
            s.get("op_drop_no_room", 0), s.get("op_bad_shape", 0), s.get("epoch_discard_pre", 0),
            s.get("epoch_discard", 0), s.get("write_fail", 0), self._enq_ops - self._deq_ops,
            (self._enq_bytes - self._deq_bytes) / 1e6, p["queue"][1], p["queue"][3], p["op"][1] * 1e3,
            p["op"][3] * 1e3, cpu * 1e3, max(0.0, cpu - native) * 1e3,
            f"{int(self._zc)}/{int(self._zc and self._zc_reads)}", s.get("op_drop_zc", 0),
            s.get("layout_mismatch", 0), sum(old["pace"]) * 1e3, p["d2h_wait"][0],
            s.get("l3_used_gib"), s.get("l3_cap_gib"), s.get("l3_ops"), s.get("l3_evict", 0),
            s.get("l3_evict_dead", 0), s.get("l3_evict_live", 0), s.get("l3_evict_grace", 0),
            s.get("l3_evict_bad", 0), p["evict_age"][1], p["evict_age"][2],
            s.get("l3_evict_never_read", 0) / max(1, s.get("l3_evict", 0)),
            s.get("exists_queries", 0), s.get("exists_kv_pages", 0), s.get("exists_restorable_pages", 0),
            s.get("exists_below_min", 0), s.get("miss_evicted", 0), s.get("hits", 0), s.get("hit_bytes", 0) / 1e9,
            s.get("hit_bytes", 0) / max(1, s.get("commit_bytes", 0)), p["get"][1] * 1e3, p["get"][3] * 1e3,
            s.get("get_fail", 0), s.get("get_fp_mismatch", 0), p["d2h_fence"][3] * 1e3,
            s.get("seg_errors", 0), s.get("healthy_segments", 0), len(self.segments),
            {k: v for k, v in s.items() if k.startswith(("hits_l3_", "commit_seg", "child_touch", "seg_dropped",
                                                         "op_orphan_skip_pages", "exists_no_stop", "zc_", "get_zc_", "get_fail_hold",
                                                         "writer_setup", "declined_resumable",
                                                         "miss_absent", "miss_unwritten", "d2h_ev_",
                                                         "unwritten_"))},
            {k: v for k, v in s.items() if k.startswith("err_")}, dict(self.sched_stats),
            *(gd + [0, 0, 0])[:3], *_gc2_take()[1:],
        )
        if self._cold_on:
            self._log_cold_window(s, p)
        if self._op_stamps is not None:
            self._op_stamps.log_window(dt)

    def _log_cold_window(self, s: dict, p: dict) -> None:
        """U2_COLD: the cold split next to the window line. evict_age_live_s is the gate's gauge
        (the window's evict_age_s, live ops only under U2_COLD); cold ops leave young by design."""
        cold = p.get("evict_age_cold", (0, 0.0, 0.0, 0.0))
        _VLOG.info(
            "K31 L3 rev13 u2 cold (counts cumulative): l3_cold_insert=%d l3_cold_demote=%d "
            "l3_evict_cold=%d cold_read=%d cold_miss=%d touch_skip=%d demote_gone=%d "
            "demote_in_grace=%d demote_has_kids=%d parent_kept=%d parent_warmed=%d "
            "evict_age_live_s p50/p90=%.0f/%.0f n=%d "
            "evict_age_cold_s p50/p90=%.0f/%.0f n=%d hits=%d hit_GB=%.2f",
            s.get("l3_cold_insert", 0), s.get("l3_cold_demote", 0), s.get("l3_evict_cold", 0),
            s.get("l3_cold_read", 0), s.get("l3_cold_miss", 0), s.get("l3_cold_touch_skip", 0),
            s.get("l3_cold_demote_gone", 0), s.get("l3_cold_demote_in_grace", 0),
            s.get("l3_cold_demote_has_kids", 0), s.get("l3_cold_parent_kept", 0),
            self._ix.n_cold_warmed if self._ix is not None else 0, p["evict_age"][1], p["evict_age"][2], p["evict_age"][0], cold[1], cold[2], cold[0],
            s.get("hits", 0), s.get("hit_bytes", 0) / 1e9,
        )


def _route_ip(peer: str) -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((peer, 9))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


# ---------------------------------------------------------------------------
# Lender (decode nodes)
# ---------------------------------------------------------------------------


def _lender_ip() -> str:
    """The address prefill ranks reach this node on: SGLANG_K31_VICTIM_L3_IP,
    else the route toward SGLANG_K31_VICTIM_L3_PEER, else SGLang's own pick
    (the one its PD bootstrap advertises), else the hostname's address."""
    ip = _venv("IP", "")
    if ip:
        return ip
    peer = _venv("PEER", "")
    if peer:
        return _route_ip(peer)
    try:
        from sglang.srt.utils.network import get_local_ip_auto

        return get_local_ip_auto()
    except Exception:  # noqa: BLE001
        pass
    try:
        from sglang.srt.utils import get_local_ip_auto

        return get_local_ip_auto()
    except Exception:  # noqa: BLE001
        pass
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"

_MPOL_BIND = 2


def _mbind(addr: int, length: int, node: int) -> bool:
    nr = {"aarch64": 235, "x86_64": 237}.get(platform.machine())
    if nr is None:
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    mask = ctypes.c_ulong(1 << node)
    rc = libc.syscall(ctypes.c_long(nr), ctypes.c_void_p(addr), ctypes.c_ulong(length),
                      ctypes.c_int(_MPOL_BIND), ctypes.byref(mask), ctypes.c_ulong(64), ctypes.c_uint(0))
    return rc == 0


def _active_rdma_devices() -> list[str]:
    devs = []
    for d in sorted(glob.glob("/sys/class/infiniband/*")):
        try:
            state = open(os.path.join(d, "ports/1/state")).read()
        except OSError:
            continue
        if "ACTIVE" in state:
            devs.append(os.path.basename(d))
    return devs


def _socket_cpus(node: int) -> Optional[set]:
    try:
        text = open(f"/sys/devices/system/node/node{node}/cpulist").read().strip()
    except OSError:
        return None
    cpus = set()
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            cpus.update(range(int(a), int(b) + 1))
        elif part:
            cpus.add(int(part))
    return cpus


def victim_l3_lender_main(argv=None) -> int:
    """python3 -m sglang.srt.mem_cache.storage.sim_storage victim-lender
    --gib G --socket S --registry DIR [--devices auto|d1,d2] [--ip IP]"""
    import argparse

    ap = argparse.ArgumentParser(prog="victim-lender")
    ap.add_argument("--gib", type=float, required=True)
    ap.add_argument("--socket", type=int, default=0)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--devices", default="auto")
    ap.add_argument("--ip", default="")
    ap.add_argument("--parent-pid", type=int, default=0)
    ap.add_argument("--late", action="store_true",
                    help="allocate only after <registry>/go-<host> appears (decode ready)")
    ap.add_argument("--min-avail-gib", type=float, default=0.0,
                    help="memory guard: exit (fail-soft) when node MemAvailable stays below this")
    ap.add_argument("--max-swap-grow-mib", type=float, default=0.0,
                    help="memory guard: exit when node swap use grows by more than this after up")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s victim-lender %(message)s")
    os.environ.pop("MC_FORCE_MNNVL", None)
    os.environ.setdefault("MC_MS_AUTO_DISC", "0")
    # F1: any cgroup or NUMA OOM takes a lender (the tier fails soft), never a
    # decode rank. Raising one's own score needs no privilege.
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
        oom_adj = open("/proc/self/oom_score_adj").read().strip()
    except OSError as e:
        oom_adj = f"unset ({e})"
    cpus = _socket_cpus(a.socket)
    if cpus:
        try:
            os.sched_setaffinity(0, cpus)
        except OSError:
            pass
    parent = a.parent_pid or os.getppid()
    if a.late:
        # rev5: allocate after the decode weight-load peak (r4 swapped up to 19.6 GiB
        # there when the lend overlapped the load); the engine writes the go file.
        go = os.path.join(a.registry, f"go-{socket.gethostname()}")
        logging.info("K31 victim-L3 lender: late mode, waiting for %s", go)
        while not os.path.exists(go):
            if parent > 1 and not os.path.exists(f"/proc/{parent}"):
                logging.info("parent %d gone before go; exiting", parent)
                return 0
            time.sleep(1)
    size = int(a.gib * 2**30) & ~(2**21 - 1)
    t0 = time.time()
    mm = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    buf = ctypes.c_char.from_buffer(mm)
    base = ctypes.addressof(buf)
    bound = _mbind(base, size, a.socket)
    try:
        import mmap as _m

        mm.madvise(_m.MADV_HUGEPAGE)
    except Exception:  # noqa: BLE001
        pass
    # First touch, in parallel, on this socket.
    step = 1 << 30
    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda off: ctypes.memset(base + off, 0, min(step, size - off)), range(0, size, step)))
    token = os.urandom(16)
    ctypes.memmove(base, token, len(token))
    t_touch = time.time() - t0
    devices = _active_rdma_devices() if a.devices == "auto" else [d for d in a.devices.split(",") if d]
    ip = a.ip or _lender_ip()
    from mooncake.engine import TransferEngine

    engines, keep = {}, []
    for dev in devices:
        te = TransferEngine()
        rc = te.initialize(ip, "P2PHANDSHAKE", "rdma", dev)
        if rc != 0:
            logging.error("engine on %s failed rc=%d; skipped", dev, rc)
            continue
        rr = te.register_memory(base, size)
        if rr != 0:
            logging.error("register on %s failed rc=%d; skipped", dev, rr)
            continue
        engines[dev] = f"{ip}:{te.get_rpc_port()}"
        keep.append(te)
    if not engines:
        logging.error("no engine came up; exiting")
        return 3
    os.makedirs(a.registry, mode=0o700, exist_ok=True)
    host = socket.gethostname()
    info = {"host": host, "ip": ip, "socket": a.socket, "uuid": uuid.uuid4().hex, "base": base,
            "size": size, "reserved": 4096, "token": token.hex(), "engines": engines, "pid": os.getpid(),
            "numa_bound": bound, "oom_score_adj": oom_adj, "t": time.time()}
    path = os.path.join(a.registry, f"lender-{host}-s{a.socket}.json")
    _atomic_write_json(path, info)
    logging.info("K31 victim-L3 lender: up host=%s socket=%d GiB=%.1f mbind=%s oom_score_adj=%s touch_s=%.1f "
                 "engines=%s registry=%s late=%s guard(min_avail_gib=%.0f max_swap_grow_mib=%.0f)",
                 host, a.socket, size / 2**30, bound, oom_adj, t_touch, engines, path, a.late,
                 a.min_avail_gib, a.max_swap_grow_mib)
    swap0 = _meminfo_mib().get("SwapUsed", 0.0)
    low = 0
    try:
        while True:
            time.sleep(5)
            if parent > 1 and not os.path.exists(f"/proc/{parent}"):
                logging.info("parent %d gone; exiting", parent)
                break
            why = _lender_guard(a, swap0)
            low = low + 1 if why else 0
            if low >= 2:
                # Fail-soft: prefill ranks see transfer errors, drop this segment and recompute.
                logging.warning("K31 victim-L3 lender: memory guard tripped (%s); releasing %.1f GiB and exiting",
                                why, size / 2**30)
                break
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return 0


def _meminfo_mib() -> dict:
    out = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            out[k] = float(v.split()[0]) / 1024
        out["SwapUsed"] = out.get("SwapTotal", 0.0) - out.get("SwapFree", 0.0)
    except (OSError, ValueError):
        pass
    return out


def _lender_guard(a, swap0: float) -> Optional[str]:
    """Why this lender should give its memory back now, or None."""
    m = _meminfo_mib()
    if a.min_avail_gib > 0 and m.get("MemAvailable", 1e12) < a.min_avail_gib * 1024:
        return f"MemAvailable {m.get('MemAvailable', 0) / 1024:.1f} GiB < {a.min_avail_gib:.0f}"
    if a.max_swap_grow_mib > 0 and m.get("SwapUsed", 0.0) - swap0 > a.max_swap_grow_mib:
        return f"swap grew {m.get('SwapUsed', 0.0) - swap0:.0f} MiB since up"
    return None


def victim_l3_lenders_late() -> bool:
    """SGLANG_K31_VICTIM_L3_LENDER_LATE=1: lenders allocate after decode is ready."""
    return float(_venv("LENDER_GIB", "0") or 0) > 0 and _venv("LENDER_LATE", "0") == "1"


def victim_l3_lenders_go(procs) -> None:
    """Decode engine hook after its schedulers report ready (late mode): let this
    host's lenders allocate, and wait until they are registered so the lend is in
    place before the first request (the swap gate's baseline). Never raises."""
    try:
        registry = _venv("REGISTRY", "")
        host = socket.gethostname()
        if not registry or not procs:
            return
        t0 = time.time()
        _atomic_write_json(os.path.join(registry, f"go-{host}"), {"t": t0})
        want = {f"lender-{host}-s{s}.json" for s in _venv("LENDER_SOCKETS", "0,1").split(",") if s}
        deadline = t0 + float(_venv("LENDER_WAIT_S", "300"))
        have: set = set()
        while time.time() < deadline:
            have = {os.path.basename(p) for p in glob.glob(os.path.join(registry, f"lender-{host}-*.json"))}
            if want <= have or all(p.poll() is not None for p in procs):
                break
            time.sleep(1)
        _VLOG.info("K31 victim-L3 lender: late go on %s after decode ready; registered=%s in %.1f s",
                   host, sorted(want & have), time.time() - t0)
    except Exception:  # noqa: BLE001
        _VLOG.exception("K31 victim-L3 lender: late go failed; decode continues")


def victim_l3_spawn_lenders(server_args) -> list:
    """Decode engine hook: SGLANG_K31_VICTIM_L3_LENDER_GIB=G (per socket) starts
    one lender per socket in SGLANG_K31_VICTIM_L3_LENDER_SOCKETS (default 0,1)
    before the scheduler processes load weights. Default off."""
    gib = float(_venv("LENDER_GIB", "0") or 0)
    if gib <= 0:
        return []
    mode = str(getattr(server_args, "disaggregation_mode", "") or "")
    if mode != "decode" and _venv("LENDER_ANY_MODE", "0") != "1":
        return []
    registry = _venv("REGISTRY", "")
    if not registry:
        _VLOG.error("K31 victim-L3 lender: SGLANG_K31_VICTIM_L3_REGISTRY unset; no lender started")
        return []
    import subprocess

    procs = []
    for sock in [int(s) for s in _venv("LENDER_SOCKETS", "0,1").split(",") if s != ""]:
        cmd = [sys.executable, "-m", "sglang.srt.mem_cache.storage.sim_storage", "victim-lender",
               "--gib", str(gib), "--socket", str(sock), "--registry", registry,
               "--devices", _venv("LENDER_DEVICES", "auto"), "--parent-pid", str(os.getpid()),
               "--min-avail-gib", _venv("LENDER_MIN_AVAIL_GIB", "0"),
               "--max-swap-grow-mib", _venv("LENDER_MAX_SWAP_GROW_MIB", "0")]
        if victim_l3_lenders_late():
            cmd.append("--late")
        log = open(os.path.join(registry, f"lender-{socket.gethostname()}-s{sock}.log"), "a")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=False))
    if victim_l3_lenders_late():
        _VLOG.info("K31 victim-L3 lender: spawned %d lender(s) on %s in late mode (allocate after decode ready)",
                   len(procs), socket.gethostname())
        return procs
    wait_s = float(_venv("LENDER_WAIT_S", "300"))
    deadline = time.time() + wait_s
    want = {f"lender-{socket.gethostname()}-s{s}.json" for s in _venv("LENDER_SOCKETS", "0,1").split(",") if s}
    while time.time() < deadline:
        have = {os.path.basename(p) for p in glob.glob(os.path.join(registry, "lender-*.json"))}
        if want <= have or any(p.poll() is not None for p in procs):
            break
        time.sleep(2)
    _VLOG.info("K31 victim-L3 lender: spawned %d lender(s) on %s, registered=%s",
               len(procs), socket.gethostname(),
               sorted(want & {os.path.basename(p) for p in glob.glob(os.path.join(registry, "lender-*.json"))}))
    return procs


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "victim-lender":
    sys.exit(victim_l3_lender_main(sys.argv[2:]))
