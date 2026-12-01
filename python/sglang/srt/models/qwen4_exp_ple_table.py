"""Host-side storage for the offloaded Qwen4-Exp PLE n-gram table.

``--ple-offload-embedding`` keeps the PLE table (47.7 GiB in fp8 for
Qwen3.8-Flash-Next) out of device memory and lets the Triton gather kernel read
rows straight from a host pointer. Two backends provide that pointer:

``pinned`` (default)
    ``torch.empty(..., pin_memory=True)``. On a discrete GPU this frees VRAM.

``file``
    A file-backed, shared ``mmap`` of a sparse file under
    ``--ple-offload-dir``. Meant for unified-memory parts (GB10 / DGX Spark and
    similar), where pinned host memory comes out of the *same* pool as the
    model weights and ``pinned`` therefore frees nothing: Qwen3.8-Flash-Next is
    126.0 GiB of weights on a 121.63 GiB box and does not boot with ``pinned``.
    The kernel dereferences the pageable pointer directly, which only works on
    devices that report ``cudaDevAttrPageableMemoryAccessUsesHostPageTables``;
    rows are paged in from storage on demand, the file is sparse, deterministic
    in name and reused across restarts, and gathers of prefill size hint the
    page cache (``posix_fadvise(WILLNEED)``) so page faults are served
    concurrently instead of one at a time. A background trimmer keeps the
    mapping's resident set under a budget, because faulting rows in maps whole
    page-cache folios and the table would otherwise creep towards full
    residency (see ``PleFileRssTrimmer``).

This module has no Triton or CUDA-kernel imports so that its allocator and
prefetcher can be unit-tested on CPU.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Sequence

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_LIBC: Optional[ctypes.CDLL] = None
_SMAPS_HEADER = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) ")
_SMAPS_RSS = re.compile(r"^Rss:\s+(\d+) kB")

PLE_OFFLOAD_BACKENDS = ("pinned", "file")

# cudaDeviceAttr enum values (cuda_runtime_api.h).
_CUDA_DEV_ATTR_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 100
_MADV_RANDOM = 1
_MADV_HUGEPAGE = 14
# SGLANG_PLE_PINNED_HUGEPAGE (default off): back the pinned table with transparent huge pages
# (an anonymous mapping, MADV_HUGEPAGE, then cudaHostRegister) instead of cudaHostAlloc. The
# gather reads 160 B rows at random over the whole table, and on 64 KiB base pages it is bound
# by address translation: measured on VR200, 5.29 -> 1.14 ms for a 16K-token pass, same bytes.
_PINNED_HUGEPAGE = os.environ.get("SGLANG_PLE_PINNED_HUGEPAGE", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# A PMD huge page with 64 KiB base pages; mapping starts are aligned to it.
_HUGEPAGE_ALIGN = 512 << 20
# SGLANG_PLE_SHARED_NAME (default off): processes of one Slurm step (e.g. the ranks of a
# --dp-size N server) map one tmpfs copy of the pinned table instead of one each. tmpfs
# pages are charged to the memcg that faults them first, so sharers must share a cgroup.
_SHARED_NAME = os.environ.get("SGLANG_PLE_SHARED_NAME", "").strip()
_SHARED_DIR = os.environ.get("SGLANG_PLE_SHARED_DIR", "/dev/shm")
# Ranks expected to attach; the last one unlinks the file (0: leave it to the job's cleanup).
_SHARED_PEERS = int(os.environ.get("SGLANG_PLE_SHARED_PEERS", "0") or 0)
_SHARED_ALLOW_CROSS_CGROUP = os.environ.get(
    "SGLANG_PLE_SHARED_ALLOW_CROSS_CGROUP", "0"
).strip().lower() in ("1", "true", "yes", "on")
# One copy per NUMA node (the node this process is bound to) instead of one per step:
# a GPU gathering from the other socket's memory is 2x slower (64 KiB shmem pages).
_SHARED_PER_NUMA = os.environ.get("SGLANG_PLE_SHARED_PER_NUMA", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# Fail instead of falling back to a private table: a deployment that sizes its host pools
# on one shared copy would otherwise exceed its memory limit after a silent fallback.
_SHARED_REQUIRE = os.environ.get("SGLANG_PLE_SHARED_REQUIRE", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# address -> bytes of each shared mapping, for unmap_shared_pinned_table.
_SHARED_MAPPINGS: dict[int, int] = {}
_MADV_DONTNEED = 4
_PAGE_SHIFT = 12
# One MADV_DONTNEED call takes mmap_lock for its whole range; over the full
# 47.7 GiB table that is ~3.5 s during which every fault in the process --
# including the ones the gather kernel takes -- stalls. Trim in slices.
PLE_FILE_RSS_TRIM_CHUNK_BYTES = 1 << 30
# Below this many rows a gather is decode-sized (16 rows per token): the page
# faults are cheap and the host-side hint would cost more than it saves.
PLE_FILE_PREFETCH_MIN_ROWS = 2048


class PleFilePrefetcher:
    """Hint the page cache about the rows a prefill-sized gather is about to read.

    With the table on storage, a cold prefill chunk faults tens of thousands of
    4 KiB pages one at a time from inside the gather kernel. Advising them
    first (``posix_fadvise(WILLNEED)`` per distinct page, on one background
    thread) lets the block layer serve them concurrently. Measured on a GB10 /
    NVMe: cold prefill 650-750 tok/s -> 1,000-2,100 tok/s (warm: ~2,200-2,600).
    Decode-sized gathers are skipped; nothing runs during CUDA-graph capture.
    """

    def __init__(
        self,
        path: str,
        row_bytes: int,
        min_rows: int = PLE_FILE_PREFETCH_MIN_ROWS,
    ) -> None:
        self._fd = os.open(path, os.O_RDONLY)
        self._row_bytes = int(row_bytes)
        self._min_rows = int(min_rows)
        self._pool = ThreadPoolExecutor(max_workers=1)

    @staticmethod
    def pages_for_rows(row_ids: torch.Tensor, row_bytes: int) -> list[int]:
        start = row_ids.to(torch.int64) * row_bytes
        end = start + (row_bytes - 1)
        return (
            torch.cat([start >> _PAGE_SHIFT, end >> _PAGE_SHIFT])
            .unique(sorted=True)
            .tolist()
        )

    def _advise(self, pages: list[int]) -> None:
        for p in pages:
            try:
                os.posix_fadvise(
                    self._fd, p << _PAGE_SHIFT, 1 << _PAGE_SHIFT, os.POSIX_FADV_WILLNEED
                )
            except OSError:
                return

    def enqueue(
        self,
        flat_ids: torch.Tensor,
        *,
        vocab_start: int = 0,
        vocab_end: Optional[int] = None,
    ) -> bool:
        """Queue the hint for ``flat_ids``. Returns whether anything was queued."""
        if flat_ids.numel() < self._min_rows:
            return False
        if flat_ids.is_cuda and torch.cuda.is_current_stream_capturing():
            return False
        # The .cpu() syncs the stream; acceptable for prefill chunks (~1 s) and
        # it is what lets the page set be computed without touching the kernel.
        row_ids = flat_ids.detach().cpu()
        if vocab_end is not None:
            # The file contains only this rank's vocabulary shard.
            row_ids = row_ids[(row_ids >= vocab_start) & (row_ids < vocab_end)]
        row_ids = row_ids - vocab_start
        if row_ids.numel() == 0:
            return False
        pages = self.pages_for_rows(row_ids, self._row_bytes)
        self._pool.submit(self._advise, pages)
        return True

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        try:
            os.close(self._fd)
        except OSError:
            pass


class PleFileRssTrimmer:
    """Keep the mapped table's resident set under a budget.

    Every random row fault maps in a whole page-cache folio, so with large
    folios (Linux 6.x) the mapping's Rss climbs towards the table's full size
    while a generated token only reads a few KB of it: measured ~45 KB of Rss
    growth per token on a GB10. On a unified-memory part that is not a slow
    leak, it is a countdown -- the free-memory readings that size the KV pool
    come from the same pool the folios are accumulating in.

    ``MADV_RANDOM`` does not prevent it (it limits readahead I/O, not the
    mapping-in of folios already in cache) and ``posix_fadvise(DONTNEED)`` does
    not release them either. ``MADV_DONTNEED`` over the mapping does: the page
    table entries go, the pages stay in the page cache, and hot rows come back
    at minor-fault cost.

    Dropping entries under a running gather is the state this backend already
    handles: the file starts out entirely unfaulted and every cold row is
    faulted in from inside the kernel through the same host page tables. What
    must not happen is one ``madvise`` call over the whole table, so the trim
    is chunked (see ``PLE_FILE_RSS_TRIM_CHUNK_BYTES``) and runs on its own
    daemon thread -- decode replays a CUDA graph and executes no Python, so a
    hook in the gather would never fire in the phase that grows the table.
    """

    def __init__(
        self,
        addr: int,
        nbytes: int,
        budget_bytes: int,
        interval_s: float,
        chunk_bytes: int = PLE_FILE_RSS_TRIM_CHUNK_BYTES,
    ) -> None:
        self._addr = int(addr)
        self._nbytes = int(nbytes)
        self._budget = int(budget_bytes)
        self._interval = float(interval_s)
        self._chunk = int(chunk_bytes)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name="ple-file-rss-trim", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def mapping_rss_bytes(self) -> Optional[int]:
        """Resident bytes of the VMAs backing the table, or None off Linux."""
        return _mapping_rss_bytes(self._addr, self._nbytes)

    def trim_once(self) -> int:
        """Drop the mapping's resident pages if over budget. Returns bytes freed."""
        before = self.mapping_rss_bytes()
        if before is None or before <= self._budget:
            return 0
        for offset in range(0, self._nbytes, self._chunk):
            if self._stop.is_set():
                break
            length = min(self._chunk, self._nbytes - offset)
            if not _madvise(self._addr + offset, length, _MADV_DONTNEED):
                return 0
            # Let the faults that queued behind mmap_lock through.
            self._stop.wait(0.005)
        after = self.mapping_rss_bytes()
        freed = before - after if after is not None else 0
        logger.info(
            "PLE table: trimmed resident set %.1f -> %.1f GiB (budget %.1f GiB)",
            before / 2**30,
            (after if after is not None else 0) / 2**30,
            self._budget / 2**30,
        )
        return max(freed, 0)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.trim_once()
            except Exception as exc:  # advisory only; never fail a request
                logger.warning("PLE table: resident-set trim skipped (%s)", exc)

    def close(self) -> None:
        self._stop.set()


def allocate_ple_host_table(
    shape: Sequence[int],
    dtype: torch.dtype,
    backend: str = "pinned",
    table_dir: Optional[str] = None,
    tag: Optional[str] = None,
) -> torch.Tensor:
    """Return a host tensor of ``shape``/``dtype`` for the PLE table.

    For the file backend, ``table_dir`` should be private to one checkpoint
    (the server defaults it to ``$SGLANG_CACHE_DIR/ple/<model path>``): the
    file name only encodes shape, dtype and ``tag``, and every boot rewrites
    the whole table through the weight loader.
    """
    if backend not in PLE_OFFLOAD_BACKENDS:
        raise ValueError(
            f"unknown PLE offload backend {backend!r}; choose from {PLE_OFFLOAD_BACKENDS}"
        )
    if backend == "pinned":
        if _SHARED_NAME:
            table = _shared_pinned_table(shape, dtype, tag)
            if table is not None:
                return table
            if _SHARED_REQUIRE:
                raise RuntimeError(
                    "SGLANG_PLE_SHARED_REQUIRE: the PLE table could not be shared (see the warning above)"
                )
        if _PINNED_HUGEPAGE:
            table = _pinned_hugepage_table(shape, dtype)
            if table is not None:
                return table
        return torch.empty(tuple(shape), dtype=dtype, device="cpu", pin_memory=True)

    numel = 1
    for d in shape:
        numel *= int(d)
    nbytes = numel * torch.empty(0, dtype=dtype).element_size()
    table_dir = os.path.expanduser(table_dir or envs.SGLANG_QWEN4_PLE_FILE_DIR.get())
    os.makedirs(table_dir, exist_ok=True)
    path = os.path.join(table_dir, ple_table_file_name(shape, dtype, tag))
    if not os.path.exists(path) or os.path.getsize(path) != nbytes:
        # Sparse: only pages that get written take disk space.
        with open(path, "wb") as f:
            f.truncate(nbytes)
    logger.info(
        "PLE table: file-backed mmap %s (%.1f GiB, %s)", path, nbytes / 2**30, dtype
    )
    storage = torch.from_file(path, shared=True, size=nbytes, dtype=torch.uint8)
    _madvise_random(storage, nbytes)
    table = storage.view(dtype).view(*[int(d) for d in shape])
    table._sglang_ple_file_path = path  # consumed by PleFilePrefetcher
    return table


def make_ple_file_prefetcher(table: torch.Tensor) -> Optional[PleFilePrefetcher]:
    """A prefetcher for a table returned by ``allocate_ple_host_table(..., "file")``."""
    path = getattr(table, "_sglang_ple_file_path", None)
    if path is None or not envs.SGLANG_QWEN4_PLE_FILE_PREFETCH.get():
        return None
    row_bytes = (
        int(table.shape[-1]) * table.element_size()
        if table.dim() >= 2
        else table.element_size()
    )
    prefetcher = PleFilePrefetcher(path=path, row_bytes=row_bytes)
    logger.info(
        "PLE table: WILLNEED prefetch on for gathers of >= %d rows (row = %d B)",
        PLE_FILE_PREFETCH_MIN_ROWS,
        row_bytes,
    )
    return prefetcher


def make_ple_file_rss_trimmer(table: torch.Tensor) -> Optional[PleFileRssTrimmer]:
    """A started trimmer for a table from ``allocate_ple_host_table(..., "file")``.

    ``SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB=0`` turns it off; it is also absent
    where the resident set cannot be read (no ``/proc/self/smaps``).
    """
    path = getattr(table, "_sglang_ple_file_path", None)
    if path is None:
        return None
    budget_gb = float(envs.SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB.get())
    if budget_gb <= 0:
        return None
    nbytes = table.numel() * table.element_size()
    if _mapping_rss_bytes(table.data_ptr(), nbytes) is None:
        logger.warning(
            "PLE table: resident-set trim off, /proc/self/smaps is not readable; "
            "the mapping will creep towards %.1f GiB resident",
            nbytes / 2**30,
        )
        return None
    trimmer = PleFileRssTrimmer(
        addr=table.data_ptr(),
        nbytes=nbytes,
        budget_bytes=int(budget_gb * 2**30),
        interval_s=float(envs.SGLANG_QWEN4_PLE_FILE_RSS_INTERVAL_S.get()),
    )
    trimmer.start()
    logger.info(
        "PLE table: resident set capped at %.1f GiB, checked every %.0f s",
        budget_gb,
        float(envs.SGLANG_QWEN4_PLE_FILE_RSS_INTERVAL_S.get()),
    )
    return trimmer


def check_file_backend_supported(device_index: int = 0) -> None:
    """Fail fast at load time instead of silently reading garbage in the kernel."""
    if envs.SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK.get():
        logger.warning(
            "PLE table: file backend device check skipped by "
            "SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK"
        )
        return
    supported = device_uses_host_page_tables(device_index)
    if supported is None:
        raise RuntimeError(
            "--ple-offload-backend file: could not query "
            "cudaDevAttrPageableMemoryAccessUsesHostPageTables. Set "
            "SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK=1 only if you know the "
            "device reads pageable host memory through the host page tables."
        )
    if not supported:
        raise ValueError(
            "--ple-offload-backend file needs a device whose pageable host "
            "memory accesses go through the host page tables (unified-memory "
            "parts such as GB10). This device reports it does not; use "
            "--ple-offload-backend pinned."
        )


def default_ple_table_dir(model_path: str) -> str:
    """``$SGLANG_QWEN4_PLE_FILE_DIR/<model path>``, one directory per checkpoint."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(model_path).rstrip("/")).strip("_")
    return os.path.join(envs.SGLANG_QWEN4_PLE_FILE_DIR.get(), safe or "model")


def ple_table_file_name(
    shape: Sequence[int], dtype: torch.dtype, tag: Optional[str] = None
) -> str:
    """Deterministic file name so the sparse table is reused across restarts.

    ``tag`` distinguishes tables of the same shape that must not share a file,
    e.g. the vocabulary shards of different tensor-parallel ranks.
    """
    numel = 1
    for d in shape:
        numel *= int(d)
    elem = torch.empty(0, dtype=dtype).element_size()
    dims = "x".join(str(int(d)) for d in shape)
    suffix = f"_{tag}" if tag else ""
    return f"ple_table_{dims}_{str(dtype).replace('torch.', '')}_{numel * elem}B{suffix}.bin"


def device_uses_host_page_tables(device_index: int = 0) -> Optional[bool]:
    """Whether pageable host memory is directly addressable by the GPU.

    Returns None when the CUDA runtime library cannot be queried.
    """
    candidates = [ctypes.util.find_library("cudart")]
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(torch_lib):
        candidates += sorted(
            os.path.join(torch_lib, f)
            for f in os.listdir(torch_lib)
            if f.startswith("libcudart.so")
        )
    try:
        import nvidia.cuda_runtime  # type: ignore

        nv_lib = os.path.join(os.path.dirname(nvidia.cuda_runtime.__file__), "lib")
        if os.path.isdir(nv_lib):
            candidates += sorted(
                os.path.join(nv_lib, f)
                for f in os.listdir(nv_lib)
                if f.startswith("libcudart.so")
            )
    except Exception:
        pass
    for name in [c for c in candidates if c]:
        try:
            cudart = ctypes.CDLL(name)
            value = ctypes.c_int()
            rc = cudart.cudaDeviceGetAttribute(
                ctypes.byref(value),
                ctypes.c_int(
                    _CUDA_DEV_ATTR_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
                ),
                ctypes.c_int(device_index),
            )
            if rc == 0:
                return bool(value.value)
        except OSError:
            continue
    return None


def _madvise_random(storage: torch.Tensor, nbytes: int) -> None:
    """The table is pure random access (16 rows of 160 B per token). Without
    this the kernel's readahead pulls its whole window: measured 1.4 MB of disk
    per token, ~560x the bytes actually used.

    It bounds readahead I/O only. Folios that are already in the page cache are
    still mapped in whole on a fault, which is what ``PleFileRssTrimmer``
    exists for."""
    if not _madvise(storage.data_ptr(), nbytes, _MADV_RANDOM):
        logger.warning("PLE table: madvise(MADV_RANDOM) not applied")


def _pinned_hugepage_table(
    shape: Sequence[int], dtype: torch.dtype
) -> Optional[torch.Tensor]:
    """A page-locked, huge-page-backed host tensor of ``shape``/``dtype``; None (with a warning)
    when the mapping, the advice or the registration fails, so the caller takes cudaHostAlloc."""
    import mmap

    numel = 1
    for d in shape:
        numel *= int(d)
    nbytes = numel * torch.empty(0, dtype=dtype).element_size()
    try:
        mapping = mmap.mmap(
            -1, nbytes + _HUGEPAGE_ALIGN, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        )
        raw = (ctypes.c_char * (nbytes + _HUGEPAGE_ALIGN)).from_buffer(mapping)
        base = ctypes.addressof(raw)
        offset = -base % _HUGEPAGE_ALIGN
        if not _madvise(base + offset, nbytes, _MADV_HUGEPAGE):
            raise OSError("madvise(MADV_HUGEPAGE) failed")
        storage = torch.frombuffer(raw, dtype=torch.uint8, count=nbytes, offset=offset)
        rc = int(torch.cuda.cudart().cudaHostRegister(base + offset, nbytes, 0))
        if rc != 0:
            _clear_cuda_last_error()
            raise OSError(f"cudaHostRegister returned {rc}")
    except Exception as exc:  # noqa: BLE001 - fall back to cudaHostAlloc
        logger.warning(
            "SGLANG_PLE_PINNED_HUGEPAGE: kept cudaHostAlloc for the PLE table (%s)", exc
        )
        return None
    table = storage.view(dtype).view(*[int(d) for d in shape])
    # The mapping must outlive the tensor; it is never unregistered (one per process).
    table._sglang_ple_mapping = (mapping, raw)
    logger.info(
        "SGLANG_PLE_PINNED_HUGEPAGE: PLE table on transparent huge pages, page-locked "
        "(%.1f GiB, %s; process AnonHugePages %s)",
        nbytes / 2**30,
        dtype,
        _anon_huge_pages(),
    )
    return table


_PROT_NONE, _PROT_READ, _PROT_WRITE = 0, 1, 2
_MAP_SHARED, _MAP_PRIVATE, _MAP_FIXED = 0x01, 0x02, 0x10
_MAP_ANONYMOUS, _MAP_NORESERVE = 0x20, 0x4000


def memory_cgroup_scope(proc_cgroup: Optional[str] = None) -> str:
    """This process's memory cgroup at Slurm-step level ('' when unknown).

    Slurm puts each task of a step in its own leaf (v2 ``.../step_N/user/task_M``,
    v1 ``.../step_N/task_M``) under the step's memory limit, so the leaf is dropped."""
    if proc_cgroup is None:
        try:
            with open("/proc/self/cgroup") as f:
                proc_cgroup = f.read()
        except OSError:
            return ""
    path = ""
    for line in proc_cgroup.splitlines():
        parts = line.strip().split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, cgroup_path = parts
        if "memory" in controllers.split(","):
            path = cgroup_path
            break
        if hierarchy == "0" and controllers == "":
            path = cgroup_path
    return re.sub(r"(/user)?/task_\d+$", "", path.strip())


def bound_numa_node(
    cpus: Optional[set] = None, node_root: str = "/sys/devices/system/node"
) -> Optional[int]:
    """The NUMA node whose CPUs contain all of this process's allowed CPUs (None when
    the affinity spans nodes, e.g. before the scheduler's NUMA binding)."""
    cpus = set(os.sched_getaffinity(0)) if cpus is None else set(cpus)
    try:
        names = [n for n in os.listdir(node_root) if re.fullmatch(r"node\d+", n)]
    except OSError:
        return None
    for n in sorted(names, key=lambda x: int(x[4:])):
        try:
            with open(os.path.join(node_root, n, "cpulist")) as f:
                text = f.read().strip()
        except OSError:
            continue
        node_cpus = set()
        for part in filter(None, text.split(",")):
            a, _, b = part.partition("-")
            node_cpus.update(range(int(a), int(b or a) + 1))
        if cpus and cpus <= node_cpus:
            return int(n[4:])
    return None


def shared_ple_table_path(
    shape: Sequence[int],
    dtype: torch.dtype,
    tag: Optional[str] = None,
    *,
    name: Optional[str] = None,
    shm_dir: Optional[str] = None,
    env: Optional[dict] = None,
    numa_node: Optional[int] = None,
) -> str:
    """One file per Slurm job step (and per NUMA node when ``numa_node`` is given), so
    steps (and jobs sharing a node) never share."""
    env = os.environ if env is None else env
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name or _SHARED_NAME) or "ple"
    step = f"{env.get('SLURM_JOB_ID', 'nojob')}.{env.get('SLURM_STEP_ID', 'nostep')}"
    numa = "" if numa_node is None else f"-numa{int(numa_node)}"
    return os.path.join(
        shm_dir or _SHARED_DIR,
        f"sglang-ple-{safe}-{step}{numa}-{ple_table_file_name(shape, dtype, tag)}",
    )


def _attach_shared_file(
    path: str, nbytes: int, scope: str, *, peers: int, allow_cross_cgroup: bool
) -> Optional[tuple[int, int]]:
    """Open (creating and sizing on first attach) the shared table file under its lock.

    Returns ``(fd, attach_count)``, or None when this process must keep a private table:
    another cgroup owns the file, its size disagrees after someone attached, or tmpfs
    lacks room (a fault past it would SIGBUS). The attach that reaches ``peers``
    unlinks the file; every mapping stays valid."""
    import fcntl
    import json

    lock_path = path + ".lock"
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        raw = os.pread(lock_fd, 1 << 16, 0)
        ledger = json.loads(raw) if raw.strip() else {}
        owner = ledger.get("scope")
        attached = int(ledger.get("attached", 0))
        if owner is not None and owner != scope and not allow_cross_cgroup:
            logger.warning(
                "SGLANG_PLE_SHARED_NAME: %s belongs to cgroup %r, this process is in %r; "
                "keeping a private PLE table (tmpfs pages are charged to their first user)",
                path,
                owner,
                scope,
            )
            return None
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        size = os.fstat(fd).st_size
        if size != nbytes:
            vfs = os.statvfs(os.path.dirname(path) or ".")
            if attached > 0 or vfs.f_bavail * vfs.f_frsize < nbytes:
                logger.warning(
                    "SGLANG_PLE_SHARED_NAME: %s is %d B (want %d, %d attached, %.1f GiB "
                    "free on its filesystem); keeping a private PLE table",
                    path,
                    size,
                    nbytes,
                    attached,
                    vfs.f_bavail * vfs.f_frsize / 2**30,
                )
                os.close(fd)
                return None
            os.ftruncate(fd, nbytes)
            # Allocate every page now, under the lock and from this (NUMA-bound) process,
            # so the table lands on one known node instead of wherever each concurrently
            # loading rank first touches it.
            try:
                os.posix_fallocate(fd, 0, nbytes)
            except OSError as exc:
                logger.warning(
                    "SGLANG_PLE_SHARED_NAME: posix_fallocate(%s) failed (%s); keeping a "
                    "private PLE table",
                    path,
                    exc,
                )
                os.ftruncate(fd, 0)
                os.close(fd)
                return None
        attached += 1
        ledger = {
            "scope": scope if owner is None else owner,
            "attached": attached,
            "nbytes": nbytes,
            "pids": list(ledger.get("pids", ())) + [os.getpid()],
        }
        os.ftruncate(lock_fd, 0)
        os.pwrite(lock_fd, json.dumps(ledger).encode(), 0)
        if 0 < peers <= attached:
            for p in (path, lock_path):
                try:
                    os.unlink(p)
                except FileNotFoundError:
                    pass
        return fd, attached
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _map_shared_aligned(fd: int, nbytes: int, align: int) -> int:
    """MAP_SHARED ``fd`` at an ``align``-aligned address so tmpfs can map PMD huge pages."""
    libc = _libc()
    if libc is None:
        raise OSError("libc unavailable")
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    failed = ctypes.c_void_p(-1).value
    reserve = libc.mmap(
        None,
        nbytes + align,
        _PROT_NONE,
        _MAP_PRIVATE | _MAP_ANONYMOUS | _MAP_NORESERVE,
        -1,
        0,
    )
    if reserve in (None, failed):
        raise OSError(f"mmap reserve failed (errno {ctypes.get_errno()})")
    aligned = (reserve + align - 1) // align * align
    addr = libc.mmap(
        aligned, nbytes, _PROT_READ | _PROT_WRITE, _MAP_SHARED | _MAP_FIXED, fd, 0
    )
    if addr in (None, failed):
        raise OSError(f"mmap of the shared table failed (errno {ctypes.get_errno()})")
    return int(addr)


def _hpage_pmd_size() -> int:
    try:
        with open("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size") as f:
            return int(f.read().strip()) or _HUGEPAGE_ALIGN
    except (OSError, ValueError):
        return _HUGEPAGE_ALIGN


def _cuda_host_register(addr: int, nbytes: int) -> None:
    rc = int(torch.cuda.cudart().cudaHostRegister(addr, nbytes, 0))
    if rc != 0:
        _clear_cuda_last_error()
        raise OSError(f"cudaHostRegister returned {rc}")


def _shared_pinned_table(
    shape: Sequence[int],
    dtype: torch.dtype,
    tag: Optional[str] = None,
    *,
    name: Optional[str] = None,
    shm_dir: Optional[str] = None,
    peers: Optional[int] = None,
    allow_cross_cgroup: Optional[bool] = None,
    scope: Optional[str] = None,
    register=_cuda_host_register,
    env: Optional[dict] = None,
    per_numa: Optional[bool] = None,
    numa_node: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """A page-locked host table backed by one tmpfs file shared by the step's ranks
    (or by the ranks bound to one NUMA node, with SGLANG_PLE_SHARED_PER_NUMA).

    Every rank's weight loader writes the same bytes into it, so a rank that is
    already serving reads unchanged values while a slower one is still loading.
    None (with a warning) means keep a private table."""
    numel = 1
    for d in shape:
        numel *= int(d)
    nbytes = numel * torch.empty(0, dtype=dtype).element_size()
    if _SHARED_PER_NUMA if per_numa is None else per_numa:
        numa_node = bound_numa_node() if numa_node is None else numa_node
        if numa_node is None:
            logger.warning(
                "SGLANG_PLE_SHARED_PER_NUMA: this process is not bound to one NUMA node; "
                "sharing one copy across the step"
            )
    else:
        numa_node = None
    path = shared_ple_table_path(
        shape, dtype, tag, name=name, shm_dir=shm_dir, env=env, numa_node=numa_node
    )
    scope = memory_cgroup_scope() if scope is None else scope
    base = None
    try:
        attached = _attach_shared_file(
            path,
            nbytes,
            scope,
            peers=_SHARED_PEERS if peers is None else peers,
            allow_cross_cgroup=(
                _SHARED_ALLOW_CROSS_CGROUP
                if allow_cross_cgroup is None
                else allow_cross_cgroup
            ),
        )
        if attached is None:
            return None
        fd, count = attached
        try:
            base = _map_shared_aligned(fd, nbytes, _hpage_pmd_size())
        finally:
            os.close(fd)
        huge_advised = _madvise(base, nbytes, _MADV_HUGEPAGE)
        raw = (ctypes.c_char * nbytes).from_address(base)
        storage = torch.frombuffer(raw, dtype=torch.uint8, count=nbytes)
        if register is not None:
            register(base, nbytes)
    except Exception as exc:  # noqa: BLE001 - fall back to a private table
        if base is not None and _libc() is not None:
            _libc().munmap(ctypes.c_void_p(base), ctypes.c_size_t(nbytes))
        logger.warning(
            "SGLANG_PLE_SHARED_NAME: keeping a private PLE table (%s: %s)",
            type(exc).__name__,
            exc,
        )
        return None
    table = storage.view(dtype).view(*[int(d) for d in shape])
    # Kept for the process's life unless unmap_shared_pinned_table releases it.
    table._sglang_ple_mapping = (raw,)
    table._sglang_ple_shared_path = path
    _SHARED_MAPPINGS[base] = nbytes
    pmd = _mapping_smaps_bytes(base, nbytes, "ShmemPmdMapped")
    logger.info(
        "SGLANG_PLE_SHARED_NAME: PLE table shared through %s (%.1f GiB, %s; attach %d of "
        "%s; cgroup %s; MADV_HUGEPAGE %s; ShmemPmdMapped %s GiB)",
        path,
        nbytes / 2**30,
        dtype,
        count,
        _SHARED_PEERS if peers is None else peers,
        scope or "?",
        "ok" if huge_advised else "failed",
        "?" if pmd is None else f"{pmd / 2**30:.1f}",
    )
    return table


def unmap_shared_pinned_table(addr: int) -> bool:
    """Unmap a table from _shared_pinned_table once it is unregistered and no tensor uses it.

    The ctypes buffer behind the tensor does not own the mapping, so dropping the tensor
    leaves the tmpfs pages mapped; they are freed when the last sharer unmaps an unlinked file.
    False when ``addr`` is not a shared mapping of this process."""
    nbytes = _SHARED_MAPPINGS.pop(addr, None)
    if nbytes is None:
        return False
    libc = _libc()
    if libc is None or libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes)) != 0:
        raise OSError(f"munmap of the shared PLE table at {addr:#x} failed")
    return True


def _clear_cuda_last_error() -> None:
    """A failed cudaHostRegister leaves the runtime's last error set, and torch's next launch
    check would raise it; clear it in every libcudart this process loaded."""
    try:
        with open("/proc/self/maps") as f:
            paths = sorted({ln.split()[-1] for ln in f if "libcudart.so" in ln})
    except OSError:
        paths = []
    for path in paths:
        try:
            ctypes.CDLL(path).cudaGetLastError()
        except (OSError, AttributeError):
            continue


def _anon_huge_pages() -> str:
    try:
        with open("/proc/self/smaps_rollup") as f:
            for line in f:
                if line.startswith("AnonHugePages:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def _libc() -> Optional[ctypes.CDLL]:
    global _LIBC
    if _LIBC is None:
        try:
            _LIBC = ctypes.CDLL(
                ctypes.util.find_library("c") or "libc.so.6", use_errno=True
            )
        except OSError:
            return None
    return _LIBC


def _madvise(addr: int, length: int, advice: int) -> bool:
    """``madvise(2)`` on our own mapping. Advisory: never affects correctness."""
    libc = _libc()
    if libc is None:
        return False
    try:
        rc = libc.madvise(
            ctypes.c_void_p(addr), ctypes.c_size_t(length), ctypes.c_int(advice)
        )
    except Exception:
        return False
    if rc != 0:
        logger.warning(
            "PLE table: madvise(advice=%d) failed (errno %d)",
            advice,
            ctypes.get_errno(),
        )
        return False
    return True


def _mapping_smaps_bytes(
    addr: int, nbytes: int, field: str, smaps_path: str = "/proc/self/smaps"
) -> Optional[int]:
    """Sum of one smaps ``field`` (kB) over the VMAs overlapping the range, in bytes."""
    lo, hi = int(addr), int(addr) + int(nbytes)
    prefix = field + ":"
    total = 0
    overlapping = False
    try:
        with open(smaps_path, "r") as f:
            for line in f:
                header = _SMAPS_HEADER.match(line)
                if header is not None:
                    start = int(header.group(1), 16)
                    end = int(header.group(2), 16)
                    overlapping = start < hi and end > lo
                elif overlapping and line.startswith(prefix):
                    total += int(line[len(prefix) :].split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return total


def _mapping_rss_bytes(
    addr: int, nbytes: int, smaps_path: str = "/proc/self/smaps"
) -> Optional[int]:
    """Resident bytes of the VMAs overlapping ``[addr, addr + nbytes)``.

    Summed per mapping rather than taken from ``statm``/``smaps_rollup``: only
    the table's own residency should drive the trim, and on a unified-memory
    box the process RSS is dominated by everything else.
    """
    lo, hi = int(addr), int(addr) + int(nbytes)
    total = 0
    overlapping = False
    try:
        with open(smaps_path, "r") as f:
            for line in f:
                header = _SMAPS_HEADER.match(line)
                if header is not None:
                    start = int(header.group(1), 16)
                    end = int(header.group(2), 16)
                    overlapping = start < hi and end > lo
                elif overlapping:
                    rss = _SMAPS_RSS.match(line)
                    if rss is not None:
                        total += int(rss.group(1)) * 1024
    except OSError:
        return None
    return total
