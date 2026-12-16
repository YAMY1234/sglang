"""PHOR3: design B (Atrium form) on PD. D keeps each finished prompt (KV + indexer pages + prompt-end
recurrent state) as cache; P reads a session prefix from D at pick and keeps no cache of its own.

Off unless SGLANG_PHOR=1 on both roles (P and D must agree: QSA compressed pages go suffix-only on both);
off, nothing here is imported and every hook is a None check.

D (PhorD): at transfer success the prompt-end item state (Mamba slot + QSA pending ring) is copied into a
slab slot (one stream-ordered kernel). At finish the prompt pages stay (cache_protected_len covers them) and
become an entry {slab slot, gen, pages}; pages are refcounted (entries + requests that map them). Eviction is
LRU, lazy: only when free KV < LOW_WM of the pool, up to HIGH_WM. Evicting bumps the entry's generation
counter (D HBM, fabric-exported) on a side stream; its pages and slot are reused only after that bump has run
(quarantine, polled, never waited on). Entries are published to every P over the bootstrap ZMQ channel
(NOBLOCK). D never reads a request's prompt ids (decode prompt-id elision stays on): P directs it. P sends the
entry key with the transfer's aux data, and D retains the prompt under it. D preallocates every request at full length,
as native PD does; at pick P asks the destination D to pin the longest HBM entry the prompt extends (slot, generation,
pages), D pins it if the generation still matches and answers, and if the answer is there by P's first send P sends only
the suffix and says so in the aux data. At transfer D maps the pinned pages into the row (zero copy) and frees the
preallocated span they replace; otherwise it drops the pin. Nothing waits for the answer.
ATR c1 (SGLANG_PHOR_HOST_GB > 0): a D-host tier in HOST_NUMA fabric memory on D's own node. Below LOW_WM the
LRU unused entries move there instead of being dropped: one capped gather on the bump stream copies pages + slab
slot; the entry stays readable in HBM until the copy has landed, then D publishes the move, bumps the HBM
generation and quarantines the HBM pages. The host keeps a HOST_BUF_LO..HI free buffer by dropping its own LRU
(generation bump, quarantine). Host generations live in the same fabric array (ids SLAB_SLOTS + host slot), so
P's post-read check is the same for both tiers.
P (PhorP): an index of D entries (metadata only). At pick, the longest indexed prefix is read with one capped
gather kernel per index space on a side stream from D's mapped pages into the request's own pages, then the
entry's generation is read back; the forward waits on the read's CUDA event. At result time a changed
generation makes only that request recompute.
"""

from __future__ import annotations

import bisect
import collections
import concurrent.futures
import ctypes
import hashlib
import itertools
import logging
import os
import pickle
import queue
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

READ_CTAS = int(os.environ.get("SGLANG_PHOR_READ_CTAS", "64"))
SLAB_SLOTS = int(os.environ.get("SGLANG_PHOR_SLAB", "64"))
# Lazy slab buffer: maintain() keeps this share of slab slots free (or on their way back), evicting LRU entries.
SLAB_RESERVE_PCT = float(os.environ.get("SGLANG_PHOR_SLAB_RESERVE_PCT", "3"))
LOW_WM = float(os.environ.get("SGLANG_PHOR_LOW_WM", "0.10"))
HIGH_WM = float(os.environ.get("SGLANG_PHOR_HIGH_WM", "0.15"))
MIN_PREFIX = int(os.environ.get("SGLANG_PHOR_MIN_PREFIX", "64"))
# D's preallocations for requests P has not sent yet stay under this share of the pool (0: no cap). Length-blind:
# it counts prompt KV tokens only.
PREALLOC_CAP = float(os.environ.get("SGLANG_PHOR_PREALLOC_CAP", "0.10"))
# ATR c1: D-host tier per D rank (GiB of HOST_NUMA fabric memory; 0 = off), its slab slots (0 = 4x the HBM slab),
# its free buffer (drop host LRU below LO, up to HI) and the CTA cap of an HBM -> host move (D decode shares SMs).
HOST_GB = float(os.environ.get("SGLANG_PHOR_HOST_GB", "0"))
HOST_SLOTS = int(os.environ.get("SGLANG_PHOR_HOST_SLOTS", "0"))
HOST_BUF_LO = float(os.environ.get("SGLANG_PHOR_HOST_BUF_LO", "0.02"))
HOST_BUF_HI = float(os.environ.get("SGLANG_PHOR_HOST_BUF_HI", "0.04"))
MOVE_CTAS = int(os.environ.get("SGLANG_PHOR_MOVE_CTAS", "16"))
# ATR3 copy-engine read (SGLANG_PHOR_READ_CE=1): P reads into a staging partition of its KV pool taken once at init
# (not a cache: a request holds its pages only while it is on P), so the copy plan is known on the host; a helper
# thread issues it with cudaMemcpyBatchAsync and the forward waits on a flag it writes (no host wait anywhere).
READ_CE = os.environ.get("SGLANG_PHOR_READ_CE", "0") == "1"
READ_PART_TOK = int(os.environ.get("SGLANG_PHOR_READ_PART_TOK", str(2 << 20)))
# a read needing more copies than this (short page runs; ~0.45 us of host time per copy) uses the gather kernel
CE_MAX_COPIES = int(os.environ.get("SGLANG_PHOR_CE_MAX_COPIES", "16384"))
# Test only: pretend every Nth read failed its generation check (exercises the recompute path).
TEST_FAIL_EVERY = int(os.environ.get("SGLANG_PHOR_TEST_FAIL_EVERY", "0"))
MSG = b"PHOR"

# ----------------------------------------------------------------------------------------------- hashing
_W: Optional[np.ndarray] = None


def _weights(n: int) -> np.ndarray:
    global _W
    if _W is None or len(_W) < n:
        rng = np.random.default_rng(0x50484F52)
        _W = rng.integers(1, 2**63, size=max(n, 1 << 18), dtype=np.uint64) | np.uint64(1)
    return _W[:n]


def tokens_np(ids) -> np.ndarray:
    """Token ids (list, array('q') or ndarray) as int64 (array('q') without a copy)."""
    return np.asarray(ids, dtype=np.int64)


def page_hashes(tok: np.ndarray, page: int, n_pages: int) -> np.ndarray:
    """H[k] = linear hash of tok[:k*page] for k = 0..n_pages (position-weighted, mod 2^64)."""
    t = tok[: n_pages * page].astype(np.uint64)
    h = np.zeros(n_pages + 1, dtype=np.uint64)
    if n_pages:
        with np.errstate(over="ignore"):
            per = (t * _weights(n_pages * page)).reshape(n_pages, page).sum(axis=1, dtype=np.uint64)
            np.cumsum(per, dtype=np.uint64, out=h[1:])
    return h


def boundary_plan(L1: int, pre: int, end: int, page: int, chunk: int) -> Tuple[int, str, int]:
    """PHOR5, P: how a prefill chunk [pre, end) of an L1-token prompt yields the state at Lp = floor_page(L1 - 1).
    Returns (Lp, mode, seqlen): mode "none" (not the prompt's last chunk, Lp too short, or pre off the kernel chunk
    grid), "copy" (Lp == pre: the state before this forward), or "h" (a kernel-chunk state of this forward; seqlen is
    the track length to pass: the backend takes the chunk state at pre + floor((seqlen - pre) / chunk) * chunk, and
    an on-grid length would select the final state instead, so L1 on the grid passes Lp + 1)."""
    Lp = (L1 - 1) // page * page
    if end != L1 or Lp < max(MIN_PREFIX, page) or Lp < pre or (Lp - pre) % chunk:
        return 0, "none", end
    if Lp == pre:
        return Lp, "copy", end
    return Lp, "h", (L1 if (L1 - pre) % chunk else Lp + 1)


def digest(tok: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(tok, dtype=np.int64), digest_size=16).digest()


class Key:
    """An entry's lookup key: page-boundary hash at k = L1 // page, the tail tokens, a digest of the prompt."""

    __slots__ = ("L1", "k", "hk", "tail", "dig")

    def __init__(self, tok: np.ndarray, page: int):
        self.L1 = len(tok)
        self.k = self.L1 // page
        self.hk = int(page_hashes(tok, page, self.k)[-1])
        self.tail = tok[self.k * page :].tobytes()
        self.dig = digest(tok)


class Probe:
    """One request's lookup state: its page hashes (computed once), its best entry, the add seq it has seen."""

    __slots__ = ("tok", "H", "best", "seq")


class Index:
    """Longest-prefix lookup over prompt-end entries. A request pays one O(pages) pass when first probed; later
    probes check only its cached best (O(1)) and the entries added since (O(new entries))."""

    ADD_LOG = 8192

    def __init__(self, page: int):
        self.page = page
        self.by_hk: Dict[int, list] = {}
        self.seq = 0
        self.adds: collections.deque = collections.deque(maxlen=self.ADD_LOG)  # (seq, key, val)

    def add(self, key: Key, val) -> None:
        self.by_hk.setdefault(key.hk, []).append((key, val))
        self.seq += 1
        self.adds.append((self.seq, key, val))

    def remove(self, key: Key, val) -> None:
        lst = self.by_hk.get(key.hk)
        if lst is None:
            return
        lst[:] = [kv for kv in lst if kv[1] is not val]
        if not lst:
            del self.by_hk[key.hk]

    def __len__(self):
        return sum(len(v) for v in self.by_hk.values())

    def probe(self, tok: np.ndarray, accept=None, H: Optional[np.ndarray] = None):
        """Best (key, val) with key.L1 < len(tok), tok[:L1] == the entry's prompt; else None."""
        if not self.by_hk:
            return None
        L = len(tok)
        if H is None:
            H = page_hashes(tok, self.page, (L - 1) // self.page)
        for k in range(len(H) - 1, -1, -1):
            lst = self.by_hk.get(int(H[k]))
            if not lst:
                continue
            best = None
            for key, val in lst:
                if key.k != k or (best is not None and key.L1 <= best[0].L1) or not self._covers(tok, key):
                    continue
                if accept is not None and not accept(val):
                    continue
                best = (key, val)
            if best is not None:
                return best
        return None

    def _covers(self, tok: np.ndarray, key: Key) -> bool:
        return (
            key.L1 < len(tok)
            and tok[key.k * self.page : key.L1].tobytes() == key.tail
            and digest(tok[: key.L1]) == key.dig
        )

    def probe_cached(self, st: Optional[Probe], tok_of, accept, valid) -> Probe:
        """probe() for a request seen again: re-scan only if its best entry left the index or it missed more
        adds than ADD_LOG keeps; otherwise test just the entries added since its last probe."""
        if st is None:
            st = Probe()
            st.tok = tok_of()
            st.H = page_hashes(st.tok, self.page, (len(st.tok) - 1) // self.page)
            st.best, st.seq = None, -1
        oldest = self.adds[0][0] if self.adds else self.seq + 1
        if st.seq < 0 or st.seq + 1 < oldest or (st.best is not None and not valid(st.best)):
            st.best = self.probe(st.tok, accept, st.H)
        elif st.seq < self.seq:
            n = len(st.H) - 1
            for s, key, val in reversed(self.adds):
                if s <= st.seq:
                    break
                if key.k > n or int(st.H[key.k]) != key.hk:
                    continue
                if st.best is not None and key.L1 <= st.best[0].L1:
                    continue
                if self._covers(st.tok, key) and accept(val) and valid((key, val)):
                    st.best = (key, val)
        st.seq = self.seq
        return st


# ----------------------------------------------------------------------------------------------- fabric
def _ck(res):
    err = res[0]
    if int(err) != 0:
        raise RuntimeError(f"CUDA driver error {err}")
    return res[1:] if len(res) > 2 else (res[1] if len(res) == 2 else None)


def fab_export(ptr: int) -> dict:
    """Fabric handle of the VMM allocation holding ptr (Mooncake NVLinkAllocator memory)."""
    from cuda.bindings import driver as cu

    base, size = _ck(cu.cuMemGetAddressRange(cu.CUdeviceptr(ptr)))
    h = _ck(cu.cuMemRetainAllocationHandle(ptr))
    fh = _ck(cu.cuMemExportToShareableHandle(h, cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC, 0))
    return dict(base=int(base), size=int(size), fh=bytes(fh.data).hex())


def fab_import(entries: List[dict], dev_ord: int) -> Dict[int, int]:
    """Import + map each distinct remote segment once; returns {remote base: local va}."""
    from cuda.bindings import driver as cu

    out = {}
    for e in entries:
        if e["base"] in out:
            continue
        fh = cu.CUmemFabricHandle()
        fh.data = bytes.fromhex(e["fh"])
        try:
            h = _ck(cu.cuMemImportFromShareableHandle(fh, cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC))
        except Exception:
            h = _ck(cu.cuMemImportFromShareableHandle(fh.getPtr(), cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC))
        va = _ck(cu.cuMemAddressReserve(e["size"], 0, 0, 0))
        _ck(cu.cuMemMap(va, e["size"], 0, h, 0) + (None,))
        acc = cu.CUmemAccessDesc()
        acc.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        acc.location.id = dev_ord
        acc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _ck(cu.cuMemSetAccess(va, e["size"], [acc], 1) + (None,))
        out[e["base"]] = int(va)
    return out


def host_fabric_alloc(nbytes: int, dev_ord: int) -> Tuple[int, int, int, dict]:
    """ATR c1: one pinned host-DRAM allocation on the GPU's nearest NUMA node, fabric-exportable and mapped for this
    GPU (PHOR2: a P gather from it costs no D decode time). Returns (va, size, numa, export entry)."""
    from cuda.bindings import driver as cu

    try:
        numa = max(0, int(_ck(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
                                                       dev_ord))))
    except Exception:
        numa = 0
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
    prop.location.id = numa
    prop.requestedHandleTypes = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    gran = int(_ck(cu.cuMemGetAllocationGranularity(
        prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)))
    size = (nbytes + gran - 1) // gran * gran
    h = _ck(cu.cuMemCreate(size, prop, 0))
    va = _ck(cu.cuMemAddressReserve(size, 0, 0, 0))
    _ck(cu.cuMemMap(va, size, 0, h, 0) + (None,))
    acc = cu.CUmemAccessDesc()
    acc.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    acc.location.id = dev_ord
    acc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    _ck(cu.cuMemSetAccess(va, size, [acc], 1) + (None,))
    fh = _ck(cu.cuMemExportToShareableHandle(h, cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC, 0))
    return int(va), size, numa, dict(base=int(va), size=size, fh=bytes(fh.data).hex())


def fabric_mempool(device):
    """A torch MemPool whose segments are fabric-exportable (the allocator Mooncake MNNVL uses)."""
    from mooncake.allocator import NVLinkAllocator

    return torch.cuda.MemPool(NVLinkAllocator.get_allocator(device).allocator())


# ----------------------------------------------------------------------------------------------- kernels
_K = {}


def kernels():
    if _K:
        return _K
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["npages", "total"])
    def _pages(src_tab, dst_tab, words_tab, sp, dp, npages, total, BLOCK: tl.constexpr):
        # work item w = (buffer k, page i); 8-byte words; CTAs capped by the grid.
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        offs = tl.arange(0, BLOCK)
        for w in range(pid, total, nprog):
            k = w // npages
            i = w % npages
            nw = tl.load(words_tab + k)
            s = tl.load(src_tab + k).to(tl.pointer_type(tl.int64))
            d = tl.load(dst_tab + k).to(tl.pointer_type(tl.int64))
            so = tl.load(sp + i) * nw
            do = tl.load(dp + i) * nw
            for o in range(0, nw, BLOCK):
                m = o + offs < nw
                v = tl.load(s + so + o + offs, mask=m)
                tl.store(d + do + o + offs, v, mask=m)

    # pointer args whose alignment varies per call (a Mamba slot id view, a result scalar) are not specialized:
    # a new specialization would compile inside the first read's timed window (B6: 19 ms vs 1.3 ms)
    @triton.jit(do_not_specialize=["s_fix", "s_row", "s_dev", "d_fix", "d_row", "d_dev", "nbuf"])
    def _items(src_tab, dst_tab, words_tab, kind_tab, s_fix, s_row, s_dev, d_fix, d_row, d_dev, nbuf,
               NCH: tl.constexpr, BLOCK: tl.constexpr):
        # one item per buffer; index = fixed, or (kind 0: device scalar, kind 1: row); split in NCH chunks.
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        offs = tl.arange(0, BLOCK)
        sdv = tl.load(s_dev)
        ddv = tl.load(d_dev)
        for w in range(pid, nbuf * NCH, nprog):
            k = w // NCH
            c = w % NCH
            nw = tl.load(words_tab + k)
            kind = tl.load(kind_tab + k)
            si = tl.where(s_fix >= 0, s_fix, tl.where(kind == 0, sdv, s_row))
            di = tl.where(d_fix >= 0, d_fix, tl.where(kind == 0, ddv, d_row))
            s = tl.load(src_tab + k).to(tl.pointer_type(tl.int64)) + si * nw
            d = tl.load(dst_tab + k).to(tl.pointer_type(tl.int64)) + di * nw
            per = (nw + NCH - 1) // NCH
            lo = c * per
            hi = tl.minimum(lo + per, nw)
            for o in range(lo, hi, BLOCK):
                m = o + offs < hi
                v = tl.load(s + o + offs, mask=m)
                tl.store(d + o + offs, v, mask=m)

    @triton.jit(do_not_specialize=["slot", "out"])
    def _gen(gen_tab, slot, out):
        # after the gather on the same stream: the entry's current generation, bypassing caches.
        g = tl.load(gen_tab).to(tl.pointer_type(tl.int64))
        tl.store(out, tl.load(g + slot, volatile=True))

    _K.update(pages=_pages, items=_items, gen=_gen)
    return _K


def launch_pages(src_tab, dst_tab, words_tab, sp, dp, ctas=None):
    npages = int(sp.numel())
    total = int(src_tab.numel()) * npages
    if total:
        kernels()["pages"][(max(1, min(ctas or READ_CTAS, total)),)](
            src_tab, dst_tab, words_tab, sp, dp, npages, total, BLOCK=1024)


def launch_items(src_tab, dst_tab, words_tab, kind_tab, s_fix, s_row, s_dev, d_fix, d_row, d_dev, ctas=None):
    nbuf = int(src_tab.numel())
    if nbuf:
        kernels()["items"][(max(1, min(ctas or READ_CTAS, nbuf * 4)),)](
            src_tab, dst_tab, words_tab, kind_tab, s_fix, s_row, s_dev, d_fix, d_row, d_dev, nbuf, NCH=4, BLOCK=1024)


# ----------------------------------------------------------------------------------------------- copy engine
class Part:
    """ATR3: host run allocator over P's read-destination pages (sorted free runs, first fit, coalescing free).
    One request takes one run when a free run is long enough, so P-side runs are full length by construction."""

    def __init__(self, pages: np.ndarray):
        p = np.unique(np.asarray(pages, dtype=np.int64))
        cut = np.flatnonzero(np.diff(p) != 1) + 1
        lo = np.concatenate(([0], cut))
        hi = np.concatenate((cut, [len(p)]))
        self.starts = [int(p[a]) for a in lo]
        self.lens = [int(b - a) for a, b in zip(lo, hi)]
        self.total = self.free = len(p)

    def alloc(self, n: int) -> Optional[List[Tuple[int, int]]]:
        if n <= 0 or n > self.free:
            return None
        self.free -= n
        for i, ln in enumerate(self.lens):
            if ln >= n:
                s = self.starts[i]
                if ln == n:
                    del self.starts[i], self.lens[i]
                else:
                    self.starts[i] += n
                    self.lens[i] -= n
                return [(s, n)]
        out = []
        while n:  # no run is long enough: whole runs in address order
            s, ln = self.starts[0], self.lens[0]
            t = min(ln, n)
            out.append((s, t))
            if t == ln:
                del self.starts[0], self.lens[0]
            else:
                self.starts[0] += t
                self.lens[0] -= t
            n -= t
        return out

    def release(self, runs: List[Tuple[int, int]]) -> None:
        for s, n in runs:
            i = bisect.bisect_left(self.starts, s)
            if i > 0 and self.starts[i - 1] + self.lens[i - 1] == s:
                i -= 1
                self.lens[i] += n
            else:
                self.starts.insert(i, s)
                self.lens.insert(i, n)
            if i + 1 < len(self.starts) and self.starts[i] + self.lens[i] == self.starts[i + 1]:
                self.lens[i] += self.lens[i + 1]
                del self.starts[i + 1], self.lens[i + 1]
            self.free += n


def run_pages(runs: List[Tuple[int, int]]) -> np.ndarray:
    return np.concatenate([np.arange(s, s + n, dtype=np.int64) for s, n in runs])


def ce_plan(dpages: np.ndarray, ppages: np.ndarray, src: np.ndarray, dst: np.ndarray, nbytes: np.ndarray):
    """One copy per (maximal page run contiguous on both sides) x page buffer: (dsts, srcs, sizes) as uint64, and
    the run count. src / dst / nbytes are per buffer (base address, bytes per page)."""
    d = np.asarray(dpages, dtype=np.int64)
    n = len(d)
    cut = np.flatnonzero((np.diff(d) != 1) | (np.diff(ppages) != 1)) + 1
    lo = np.concatenate(([0], cut))
    ln = np.diff(np.concatenate((lo, [n]))).astype(np.uint64)
    ds, ps = d[lo].astype(np.uint64), ppages[lo].astype(np.uint64)
    return ((dst[:, None] + ps[None, :] * nbytes[:, None]).ravel(),
            (src[:, None] + ds[None, :] * nbytes[:, None]).ravel(),
            (ln[None, :] * nbytes[:, None]).ravel(), len(lo))


class _Attr(ctypes.Structure):  # cudaMemcpyAttributes (location hints apply to managed memory only)
    _fields_ = [("srcAccessOrder", ctypes.c_int), ("srcLocType", ctypes.c_int), ("srcLocId", ctypes.c_int),
                ("dstLocType", ctypes.c_int), ("dstLocId", ctypes.c_int), ("flags", ctypes.c_uint)]


def _cudart():
    with open("/proc/self/maps") as f:
        for line in f:
            if "libcudart.so" in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libcudart.so")


class CEJob:
    __slots__ = ("seq", "wait", "dpages", "ppages", "src", "dst", "nbytes", "pages", "items", "gen", "r")


class CE:
    """ATR3: the read's issuing thread and stream. The scheduler thread enqueues a job and returns; this thread
    waits the job's input event (GPU side), issues the page copies as one cudaMemcpyBatchAsync (ctypes drops the
    GIL), launches the item gather and the generation read, then writes the job's seq to a device flag that the
    forward waits on (cuStreamWaitValue32). A job whose plan needs more than CE_MAX_COPIES copies, or whose batch
    call fails, reads with the gather kernel instead; a job that cannot finish leaves its generation at -1, so
    its request recomputes. The flag is written for every job, in order."""

    def __init__(self, dev):
        self.dev = dev
        self.rt = _cudart()
        v = ctypes.c_int()
        self.rt.cudaRuntimeGetVersion(ctypes.byref(v))
        self.fail_arg = v.value < 13000  # 12.8-12.9 carry failIdx; 13.x dropped it
        self.attr = _Attr(1, 1, dev.index, 1, dev.index, 1)  # stream order; PreferOverlapWithCompute
        self.idx = (ctypes.c_size_t * 1)(0)
        self.failidx = ctypes.c_size_t(0)
        self.stream = torch.cuda.Stream(dev)
        self.flag = torch.zeros(1, dtype=torch.int32, device=dev)
        self.seq = 0  # last enqueued (scheduler thread)
        self.stats = collections.Counter()  # written by the helper only
        self.q: "queue.SimpleQueue[CEJob]" = queue.SimpleQueue()
        from cuda.bindings import driver as cu

        self.cu = cu
        self.fptr = cu.CUdeviceptr(self.flag.data_ptr())
        self._th = threading.Thread(target=self._run, name="phor-ce", daemon=True)
        self._th.start()

    def warm(self) -> None:
        """First calls at init (batch copy, flag write and wait), where a sync is allowed."""
        a = torch.arange(8, dtype=torch.int64, device=self.dev)
        b = torch.zeros_like(a)
        u = lambda x: np.array([x], dtype=np.uint64)  # noqa: E731
        self.batch(u(b.data_ptr()), u(a.data_ptr()), u(a.nbytes), self.stream)
        cu = self.cu
        _ck(cu.cuStreamWriteValue32(cu.CUstream(self.stream.cuda_stream), self.fptr, cu.cuuint32_t(0), 0) + (None,))
        self.wait(torch.cuda.current_stream(self.dev), 0)
        self.stream.synchronize()
        torch.cuda.current_stream(self.dev).synchronize()
        assert torch.equal(a, b), "PHOR P: copy-engine warm copy mismatch"

    def submit(self, job: CEJob) -> int:
        self.seq += 1
        job.seq = self.seq
        self.q.put(job)
        return job.seq

    def wait(self, stream, seq: int) -> None:
        """stream (the forward) waits on the GPU until jobs up to seq have finished (cyclic >=)."""
        cu = self.cu
        _ck(cu.cuStreamWaitValue32(cu.CUstream(stream.cuda_stream), self.fptr, cu.cuuint32_t(seq & 0xFFFFFFFF),
                                   int(cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ)) + (None,))

    def batch(self, dsts: np.ndarray, srcs: np.ndarray, sizes: np.ndarray, stream) -> None:
        P = ctypes.c_void_p
        args = [P(dsts.ctypes.data), P(srcs.ctypes.data), P(sizes.ctypes.data), ctypes.c_size_t(len(dsts)),
                ctypes.byref(self.attr), self.idx, ctypes.c_size_t(1)]
        if self.fail_arg:
            args.append(ctypes.byref(self.failidx))
        args.append(P(stream.cuda_stream))
        err = self.rt.cudaMemcpyBatchAsync(*args)
        if err:
            raise RuntimeError(f"cudaMemcpyBatchAsync error {err}")

    def _run(self) -> None:
        torch.cuda.set_device(self.dev)
        cu = self.cu
        cs = cu.CUstream(self.stream.cuda_stream)
        while True:
            j = self.q.get()
            if j is None:
                return
            try:
                self._issue(j)
            except Exception as e:  # its generation stays -1: that request recomputes
                self.stats["ce_error"] += 1
                logger.error("PHOR P: copy-engine read seq %d failed: %r", j.seq, e)
            finally:
                j.r.t1.record(self.stream)
                j.r.ev.record(self.stream)
                _ck(cu.cuStreamWriteValue32(cs, self.fptr, cu.cuuint32_t(j.seq & 0xFFFFFFFF), 0) + (None,))
                j.dpages = j.ppages = None

    def _issue(self, j: CEJob) -> None:
        s = self.stream
        r = j.r
        r.t0.record(s)
        dsts, srcs, sizes, nseg = ce_plan(j.dpages, j.ppages, j.src, j.dst, j.nbytes)
        r.nseg = nseg
        if len(dsts) <= CE_MAX_COPIES:
            self.batch(dsts, srcs, sizes, s)
            r.mode = "ce"
        else:
            self.stats["ce_gather"] += 1
            r.mode = "gather"
            with torch.cuda.stream(s):
                j.pages(_h2d(j.dpages, self.dev), _h2d(j.ppages, self.dev))
        if j.wait is not None:  # the items' destination slot id (the pages need no wait)
            s.wait_event(j.wait)
        with torch.cuda.stream(s):
            j.items()
            j.gen()
            r.host.copy_(r.out, non_blocking=True)


# ----------------------------------------------------------------------------------------------- layout
PAGE_STATES = ("qsa_compressed",)
ITEM_STATES = {"mamba": 0, "qsa_pending": 1}  # kind 0: index from a device scalar (Mamba slot); 1: request row


def layout_of(kv_args) -> dict:
    """The PD transfer's own buffers, split by index space: page-indexed (KV incl. draft, QSA compressed)
    and item-indexed (Mamba slot, QSA pending ring by request row). addr = ptr + index * item_len.
    group[space] lists (name, layer ids, count) runs in entry order, so P pairs its entries with D's by layer id
    the way the PD transfer does (D may hold entries P has not, e.g. its draft model's)."""
    page = [(int(p), int(n)) for p, n in zip(kv_args.kv_data_ptrs, kv_args.kv_item_lens)]
    item = []
    group = dict(page=[("kv", list(kv_args.kv_layer_ids or []), len(page))], item=[])
    for st, ptrs, lens, ids in zip(kv_args.state_types, kv_args.state_data_ptrs, kv_args.state_item_lens,
                                   kv_args.state_layer_ids):
        name = st.value
        if name in PAGE_STATES:
            page += [(int(p), int(n)) for p, n in zip(ptrs, lens)]
            group["page"].append((name, list(ids or []), len(ptrs)))
        elif name in ITEM_STATES:
            item += [(int(p), int(n), ITEM_STATES[name]) for p, n in zip(ptrs, lens)]
            group["item"].append((name, list(ids or []), len(ptrs)))
        else:
            raise RuntimeError(f"PHOR: state type {name} not supported")
    for p, n, *_ in page + item:
        if p % 8 or n % 8:
            raise RuntimeError(f"PHOR: buffer {p:#x} item {n} not 8-byte aligned")
    return dict(page=page, item=item, group=group)


def pair_entries(mine: list, theirs: list) -> List[Tuple[int, int]]:
    """(my entry, their entry) for every entry of mine: by name, then as the PD transfer pairs P's entries with D's
    (build_transfer_entry_pairs: by layer id, else positionally), so P reads what a native transfer writes there."""
    from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

    def runs(groups):
        out, off = collections.defaultdict(lambda: ([], [])), 0
        for name, ids, n in groups:
            pos, lids = out[name]
            pos += range(off, off + n)
            lids += ids if len(ids) == n else []
            off += n
        return out

    a, b = runs(mine), runs(theirs)
    pairs = []
    for name, (pos, ids) in a.items():
        tpos, tids = b.get(name, ([], []))
        ids = ids if len(ids) == len(pos) else []
        tids = tids if len(tids) == len(tpos) else []
        pairs += [(pos[i], tpos[j]) for i, j in build_transfer_entry_pairs(ids, tids, len(pos), len(tpos), True)]
    return sorted(pairs)


def _i64(vals, device) -> torch.Tensor:
    return torch.tensor(list(vals), dtype=torch.int64, device=device)


def _h2d(arr: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.int64)).pin_memory().to(device, non_blocking=True)


def warmup(dev, page: int, r2t_dtype) -> None:
    """Compile the three kernels at startup (a first-pick JIT costs ~0.7 s), and run the req_to_token writes of P's
    copy-engine read and D's prefix map once: cold, their first launch blocked the host 156 ms behind queued GEMMs,
    warm 0.2 ms (ATR3 cegpu3)."""
    buf = torch.zeros(64, dtype=torch.int64, device=dev)
    tab = _i64([buf.data_ptr()], dev)
    one = _i64([1], dev)
    zero = torch.zeros(1, dtype=torch.int64, device=dev)
    launch_pages(tab, tab, one, zero, zero)
    launch_items(tab, tab, one, zero, -1, 0, zero, -1, 0, zero)
    kernels()["gen"][(1,)](tab, 0, buf[1:2])
    r2t = torch.zeros((1, 2 * page), dtype=r2t_dtype, device=dev)
    ar = torch.arange(page, dtype=torch.int64, device=dev)
    r2t[0, : 2 * page] = (_h2d(np.zeros(2), dev)[:, None] * page + ar).reshape(-1)[: 2 * page].to(r2t_dtype)
    _ = (r2t[0, : 2 * page : page] // page).to(torch.int64)
    r2t[0, : 2 * page] = _h2d(np.zeros(2 * page), dev).to(r2t_dtype)
    torch.cuda.synchronize(dev)


def _same(a: torch.Tensor, b: Optional[torch.Tensor]) -> bool:
    return b is not None and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _state_slot(alloc, table, row_slice) -> torch.Tensor:
    """The request's Mamba slot id on device (the PD transfer's _mamba_payload, without .cpu())."""
    ids = alloc.state_ids(table.state_sub_pool).ids(table.req_index_to_mamba_index_mapping[row_slice])
    assert ids.numel() == 1, f"PHOR: {ids.numel()} state ids per request"
    return ids.reshape(1).to(torch.int64)


def _check_identity_translation(allocator) -> None:
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator

    f = type(allocator).translate_kv_indices_for_transfer
    if f is not BaseTokenToKVPoolAllocator.translate_kv_indices_for_transfer:
        raise RuntimeError("PHOR: virtual KV ids (unified pool) not supported")


# ----------------------------------------------------------------------------------------------- decode side
class _Entry:
    __slots__ = ("slot", "gen", "key", "pages", "uses", "superseded")

    def __init__(self, slot, gen, key, pages):
        self.slot, self.gen, self.key, self.pages, self.uses = slot, gen, key, pages, 0
        # ATR6: a newer retained entry extends it (all its pages are that entry's too). Lowest value: it lives in
        # PhorD.sup / hsup, is dropped first when its tier needs room and never moves down a tier (moving it would
        # copy pages another entry already holds).
        self.superseded = False


class _DReq:
    """Per-request D state: the slab slot holding its page-boundary state and that length, the entry pages it maps,
    the Mamba slot P's page-boundary state lands in, the KV tokens its preallocation took, and the entry P asked D to
    pin for it ((entry, pages) until the transfer lands)."""

    __slots__ = ("slot", "blen", "mapped", "entry", "bslot", "prealloc", "pin")

    def __init__(self):
        self.slot = None
        self.blen = 0
        self.mapped = None
        self.entry = None
        self.bslot = None
        self.prealloc = 0
        self.pin = None


def _key_of(L1: int, page: int, hk: int, dig: bytes) -> Key:
    """An entry key from P's aux data: entries end on a page boundary, so the tail is empty."""
    key = Key.__new__(Key)
    key.L1, key.k, key.hk, key.tail, key.dig = L1, L1 // page, hk, b"", dig
    return key


class PhorD:
    def __init__(self, scheduler):
        self.s = scheduler
        q = scheduler.disagg_decode_prealloc_queue
        self.kv_mgr = q.kv_manager
        self.alloc = scheduler.token_to_kv_pool_allocator
        _check_identity_translation(self.alloc)
        self.table = scheduler.req_to_token_pool
        self.page = self.alloc.page_size
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self.lay = layout_of(self.kv_mgr.kv_args)
        self.total_tokens = scheduler.max_total_num_tokens
        self.ref = np.zeros(self.alloc.size // self.page + 2, dtype=np.int32)
        self.lru: "collections.OrderedDict[int, _Entry]" = collections.OrderedDict()
        self.sup: "collections.OrderedDict[int, _Entry]" = collections.OrderedDict()  # ATR6: superseded HBM entries
        self.pending: collections.deque = collections.deque()  # (req info, key, host pages, event)
        self.quarantine: collections.deque = collections.deque()  # (event, page ids np, slot or None)
        self.quarantined_tokens = 0
        self.quarantined_slots = 0
        self.slab_reserve = max(1, int(round(SLAB_SLOTS * SLAB_RESERVE_PCT / 100)))
        self.pending_pages = 0  # pages of finished prompts kept but not yet refcounted (maintain() adds them)
        self.bump_stream = torch.cuda.Stream(priority=-1)
        self.stats = collections.Counter()
        self._last_log = time.monotonic()
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        self.storage = kv_storage_of(self.table, self.alloc)
        self.sub = self.table.state_sub_pool
        self.bfree: collections.deque = collections.deque()  # (event, boundary slot): free once its slab copy ran
        self.cap = int(PREALLOC_CAP * self.total_tokens)

        # Slab (retained item state) and generation counters, in fabric memory P can map.
        item = self.lay["item"]
        self.slab_off, off = [], 0
        for _, n, _ in item:
            self.slab_off.append(off)
            off += (SLAB_SLOTS * n + 255) // 256 * 256
        # ATR c1 sizing: host slab slots first, the rest of HOST_GB in host pages (all of D's page buffers).
        self.hslots = self.hpages = 0
        self.moving: collections.deque = collections.deque()  # c1: (event, HBM entry, host slot, host pages, tok, keep)
        self.moving_tokens = self.moving_slots = 0
        if HOST_GB > 0:
            self.hslots = HOST_SLOTS or 4 * SLAB_SLOTS
            page_b = sum(n for _, n in self.lay["page"])
            self.hpages = (int(HOST_GB * 2**30) - self.hslots * sum(n for _, n, _ in item)) // page_b
            assert self.hpages > 0, f"PHOR host tier: {HOST_GB} GiB holds no page beside {self.hslots} slab slots"
        pool = fabric_mempool(self.dev)
        with torch.cuda.use_mem_pool(pool):
            self.slab = torch.zeros(max(off, 8), dtype=torch.uint8, device=self.dev)
            self.gen = torch.zeros(SLAB_SLOTS + self.hslots, dtype=torch.int64, device=self.dev)
        self._pool = pool
        self.gen_cpu = np.zeros(SLAB_SLOTS + self.hslots, dtype=np.int64)
        self.free_slots = list(range(SLAB_SLOTS - 1, -1, -1))
        base = self.slab.data_ptr()
        # Admission copy: working item state -> slab slot.
        self.c_src = _i64([p for p, _, _ in item], self.dev)
        self.c_dst = _i64([base + o for o in self.slab_off], self.dev)
        self.c_words = _i64([n // 8 for _, n, _ in item], self.dev)
        self.c_kind = _i64([k for _, _, k in item], self.dev)
        self.zero = torch.zeros(1, dtype=torch.int64, device=self.dev)

        ptrs = [p for p, _ in self.lay["page"]] + [p for p, _, _ in item] + [base, self.gen.data_ptr()]
        fab = {}
        for p in ptrs:
            e = fab_export(p)
            fab[e["base"]] = e
        host = self._host_init(item, fab) if self.hslots else None
        self.sid = self.kv_mgr.get_session_id()
        msg = dict(
            sid=self.sid, page=self.lay["page"], item=self.lay["item"], group=self.lay["group"], fab=list(fab.values()),
            slab=[base + o for o in self.slab_off], gen=self.gen.data_ptr(), page_size=self.page,
            nslab=SLAB_SLOTS, host=host,
        )
        self.kv_mgr._phor_fab_msg = [MSG, b"fab", pickle.dumps(msg)]
        self.kv_mgr._phor_peers = {}
        self.inbox: collections.deque = collections.deque()  # P's pin requests (the KV manager's decode thread)
        self.kv_mgr._phor_inbox = self.inbox
        from sglang.srt.mem_cache import common as mc

        mc._PHOR_RELEASE_HOOK = self.on_release
        warmup(self.dev, self.page, self.table.req_to_token.dtype)
        logger.info(
            "PHOR D: %d page buffers, %d item buffers (%.1f MB/slot), slab %d slots, %d fabric segments, wm %.2f/%.2f, "
            "host tier %d pages (%d tok) + %d slots", len(self.lay["page"]), len(item), sum(n for _, n, _ in item) / 1e6,
            SLAB_SLOTS, len(fab), LOW_WM, HIGH_WM, self.hpages, self.hpages * self.page, self.hslots,
        )

    def _host_init(self, item, fab) -> dict:
        """ATR c1: the D-host tier, laid out as the HBM pool (one host page array per page buffer + a host slab)."""
        offs, o = [], 0
        for _, n in self.lay["page"]:
            offs.append(o)
            o += (self.hpages * n + 255) // 256 * 256
        ioffs = []
        for _, n, _ in item:
            ioffs.append(o)
            o += (self.hslots * n + 255) // 256 * 256
        t0 = time.monotonic()
        va, size, numa, exp = host_fabric_alloc(o, self.dev.index)
        fab[exp["base"]] = exp
        hp, hi = [va + x for x in offs], [va + x for x in ioffs]
        self.m_src = _i64([p for p, _ in self.lay["page"]], self.dev)  # HBM -> host move tables
        self.m_dst = _i64(hp, self.dev)
        self.m_words = _i64([n // 8 for _, n in self.lay["page"]], self.dev)
        self.mi_dst = _i64(hi, self.dev)
        self.hfree = np.arange(self.hpages, dtype=np.int64)[::-1].copy()  # stack of free host page ids
        self.nhfree = self.hpages
        self.hfree_slots = list(range(self.hslots - 1, -1, -1))
        self.hlru: "collections.OrderedDict[int, _Entry]" = collections.OrderedDict()  # gid -> entry (host pages)
        self.hsup: "collections.OrderedDict[int, _Entry]" = collections.OrderedDict()  # ATR6: superseded host entries
        # Host pages are shared like HBM pages: a session's entries form a chain whose prefixes share pages, so a
        # page already copied for one entry is reused by the next (h_of: HBM page -> host copy while both live).
        self.hpref = np.zeros(self.hpages, dtype=np.int32)
        self.h_of = np.full(self.ref.shape, -1, dtype=np.int64)
        self.h_rev = np.full(self.hpages, -1, dtype=np.int64)
        self.hquar: collections.deque = collections.deque()  # (event, host pages, host slot)
        self.hquar_pages = 0
        logger.info("PHOR D host tier: %.1f GiB HOST_NUMA %d (fabric) in %.1f s", size / 2**30, numa,
                    time.monotonic() - t0)
        return dict(page=hp, item=hi)

    # -- D -> P publication (NOBLOCK; P keeps it as an index)
    def _publish(self, kind: bytes, payload) -> None:
        import zmq

        from sglang.srt.disaggregation.common.conn import CommonKVReceiver

        body = pickle.dumps(payload)
        for info in list(self.kv_mgr._phor_peers.values()):
            try:
                sock, lock = CommonKVReceiver._connect_to_bootstrap_server(info)
                with lock:
                    sock.send_multipart([MSG, kind, body], flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                self.stats["pub_drop"] += 1

    # -- prealloc: a second Mamba slot for P's page-boundary state (PD transfer, Mamba index pair 2)
    def mamba_dst(self, req, ids: torch.Tensor) -> torch.Tensor:
        """The request's Mamba destination ids: its working slot, plus a boundary slot when its prompt can become
        an entry (P then sends the state at floor_page(L1 - 1) there and says so in the metadata)."""
        ids = ids.reshape(1).to(torch.int64)
        L1 = len(req.origin_input_ids)
        if (L1 - 1) // self.page * self.page < max(MIN_PREFIX, self.page):
            return ids
        info = req.phor_d or _DReq()
        req.phor_d = info
        if info.bslot is None:
            info.bslot = self.storage.take_state_slots(self.sub, 1)
            if info.bslot is None:
                self.stats["no_bslot"] += 1
                return ids
        b = self.alloc.state_ids(self.sub).ids(info.bslot).reshape(1).to(torch.int64)
        return torch.cat([ids, b])

    def prealloc_budget(self, transfer_queue) -> int:
        """KV tokens D may still preallocate: the cap minus what requests not yet transferred hold."""
        if not self.cap:
            return 1 << 62
        held = sum(dr.req.phor_d.prealloc for dr in transfer_queue if dr.req.phor_d is not None)
        return self.cap - held

    def admit_prealloc(self, req, need: int, budget: int, first: bool) -> bool:
        """Admit unless the cap is spent; with nothing in flight one request always goes (no stall)."""
        if need > budget and not (first and budget >= self.cap):
            self.stats["prealloc_capped"] += 1
            return False
        info = req.phor_d or _DReq()
        req.phor_d = info
        info.prealloc = need
        return True

    def _free_bslot(self, info, ev=None) -> None:
        if info.bslot is not None:
            if ev is None:
                self.storage.free_state_slots(self.sub, info.bslot)
            else:
                self.bfree.append((ev, info.bslot))
            info.bslot = None

    # -- admission: map the pinned prefix P relied on; P's page-boundary state into a slab slot
    def on_transferred(self, reqs) -> None:
        copied = False
        for req in reqs:
            info = req.phor_d
            if info is None:
                continue
            info.prealloc = 0
            if info.pin is not None:
                e, pages = info.pin
                info.pin = None
                if req.phor_mapped == len(pages):  # P sent only the suffix: the pinned pages become the row's prefix
                    self._map(req, info, e, pages)
                    copied = True
                else:
                    self._unpin(e, pages)
                    self.stats["pin_unused"] += 1
            assert not req.phor_mapped or info.mapped is not None, f"PHOR: P skipped {req.phor_mapped} pages D never pinned"
            blen = req.phor_blen
            if (info.bslot is None or blen < max(MIN_PREFIX, self.page) or blen % self.page
                    or req.phor_key is None):
                if info.bslot is not None:
                    self.stats["no_boundary"] += 1
                self._free_bslot(info)
                continue
            slot = self.free_slots.pop() if self.free_slots else self._slot_now()
            if slot is None:  # every slab entry is mapped by a running request
                self.stats["no_slot"] += 1
                self._free_bslot(info)
                continue
            info.slot, info.blen = slot, blen
            row = int(req.kv.req_pool_idx)
            ids = self.alloc.state_ids(self.sub).ids(info.bslot).reshape(1).to(torch.int64)
            launch_items(self.c_src, self.c_dst, self.c_words, self.c_kind, -1, row, ids, info.slot, 0, self.zero,
                         ctas=32)
            copied = True
            self.stats["slab_copy"] += 1
        if copied:  # the request's first decode step runs after the copy (GPU-side order only)
            ev = torch.cuda.Event()
            ev.record()
            self.s.forward_stream.wait_event(ev)
            for req in reqs:  # boundary slots go back once their copy ran (a later transfer may write them)
                if req.phor_d is not None and req.phor_d.bslot is not None:
                    self._free_bslot(req.phor_d, ev)

    # -- P directs the prefix map (D never reads prompt ids)
    @staticmethod
    def read_aux(req, row: torch.Tensor) -> None:
        """The transfer's aux row (PhorP.write_aux): P's tracked boundary length (0: none), the prefix pages P left to
        D's pin (0: whole context sent), and the entry key D retains the prompt under."""
        v = row[7:16].tolist()
        req.phor_blen, req.phor_mapped = int(v[8]), int(v[0])
        if req.phor_blen:
            b = np.array(v[2:8], dtype=np.int32).tobytes()
            req.phor_key = (int.from_bytes(b[:8], "little"), b[8:])

    def _pins(self) -> None:
        """P's pin requests: pin the named HBM entry for a request still waiting for its KV if the entry's generation
        still matches, and answer each P once per call (NOBLOCK). O(1) per request plus one pass over the transfer
        queue per call; a request that is gone, an evicted or moved entry, or a second request for a room is refused."""
        rooms = {dr.req.bootstrap_room: dr.req for dr in self.s.disagg_decode_transfer_queue.queue}
        out = collections.defaultdict(list)
        while self.inbox:
            kind, body = self.inbox.popleft()
            if kind != b"pin":
                continue
            room, slot, gen, k, ip, port = pickle.loads(body)
            req = rooms.get(room)
            e = self.lru.get(slot) or self.sup.get(slot)
            info = None if req is None else req.phor_d
            ok = (req is not None and e is not None and e.gen == gen and 0 < k <= len(e.pages)
                  and (info is None or (info.pin is None and info.mapped is None)))
            if ok:
                pages = e.pages[:k]
                self.ref[pages] += 1
                e.uses += 1
                (self.sup if e.superseded else self.lru).move_to_end(slot)
                if info is None:
                    info = req.phor_d = _DReq()
                info.pin = (e, pages)
            self.stats["pin" if ok else "pin_refused"] += 1
            out[(ip, port)].append((room, ok))
        for (ip, port), lst in out.items():
            self._reply(ip, port, lst)

    def _reply(self, ip: str, port: int, lst) -> None:
        import zmq

        from sglang.srt.disaggregation.common.conn import CommonKVReceiver

        try:
            sock, lock = CommonKVReceiver._connect_to_bootstrap_server(dict(rank_ip=ip, rank_port=port))
            with lock:
                sock.send_multipart([MSG, b"pinr", pickle.dumps(lst)], flags=zmq.NOBLOCK)
        except zmq.ZMQError:  # P sends the whole context; the pins drop when their transfers land
            self.stats["pinr_drop"] += 1

    def _unpin(self, e: _Entry, pages: np.ndarray) -> None:
        self._drop_refs(pages)
        e.uses -= 1

    def _map(self, req, info, e: _Entry, pages: np.ndarray) -> None:
        """The pinned entry pages replace the row's preallocated span [0, len(pages) * page), which P did not write;
        that span goes back to the allocator (device ids, no host sync)."""
        n = len(pages) * self.page
        row = int(req.kv.req_pool_idx)
        r2t = self.table.req_to_token
        old = (r2t[row, :n:self.page] // self.page).to(torch.int64)
        tok = (pages.astype(np.int64)[:, None] * self.page + np.arange(self.page)).reshape(-1)
        r2t[row, :n] = _h2d(tok, self.dev).to(r2t.dtype)
        self.alloc.free_page_ids(old)
        req.kv.cache_protected_len = max(req.kv.cache_protected_len, n)
        info.mapped, info.entry = pages, e
        self.stats["d_map"] += 1
        self.stats["d_map_tokens"] += n
        self.stats["d_map_superseded"] += e.superseded

    def on_no_fit(self, req, deficit: int) -> None:
        """Admission did not fit: evict (LRU) what the request was short of."""
        if deficit > 0 and (self.lru or self.sup):
            self.evict_until(self.alloc.available_size() + self.quarantined_tokens + deficit)

    # -- release (called from release_kv_cache before it frees the row)
    def on_release(self, req) -> None:
        info = req.phor_d
        req.phor_d = None
        from sglang.srt.managers.schedule_batch import FINISH_ABORT

        self._free_bslot(info)  # released before its transfer finished (abort)
        if info.pin is not None:  # ... with a pin P asked for
            self._unpin(*info.pin)
            info.pin = None
        keep = info.slot is not None and req.finished() and not isinstance(req.finished_reason, FINISH_ABORT)
        if keep:
            L1 = info.blen  # PHOR5: the entry ends at the page boundary P tracked, before the prompt's last token
            keep_end = L1
            if req.owned_kv_len() < keep_end:
                keep = False
        if not keep:
            if info.mapped is not None:
                # The mapped prefix is the entry's; the row only borrows it. init_next_round_input resets
                # cache_protected_len at transfer, so protect it again before the row is freed.
                req.kv.cache_protected_len = max(req.kv.cache_protected_len, len(info.mapped) * self.page)
                self._drop_refs(info.mapped)
                info.entry.uses -= 1
            if info.slot is not None:
                self.free_slots.append(info.slot)
            return
        req.kv.cache_protected_len = max(req.kv.cache_protected_len, keep_end)
        row = self.table.req_to_token[req.kv.req_pool_idx, :keep_end:self.page]
        host = torch.empty(row.shape, dtype=row.dtype, pin_memory=True)
        host.copy_(row, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        key = _key_of(L1, self.page, *req.phor_key)  # P's key: D never reads the prompt ids
        # pages of row[:keep_end] (the last one may be partial) that no entry refcounts yet
        own = -(-keep_end // self.page) - (0 if info.mapped is None else len(info.mapped))
        self.pending_pages += own
        self.pending.append((info, key, host, ev, own))

    def held_state_slots(self) -> int:
        """Mamba state slots held outside request rows: boundary slots whose slab copy has not run yet."""
        return len(self.bfree)

    def held_tokens(self) -> int:
        """Pool tokens held as cache outside the tree and request rows: refcounted entry pages (incl. those a
        running request maps), finished prompts not yet refcounted, and quarantined pages (pool leak check)."""
        return (int(np.count_nonzero(self.ref)) + self.pending_pages) * self.page + self.quarantined_tokens

    def _drop_refs(self, pages: np.ndarray) -> None:
        self.ref[pages] -= 1
        dead = pages[self.ref[pages] == 0]
        if len(dead):
            ev = torch.cuda.Event()
            ev.record(self.bump_stream)
            self._quarantine(ev, dead, None)

    def _quarantine(self, ev, pages, slot) -> None:
        if self.hslots and len(pages):  # a freed HBM page no longer names a host copy
            hh = self.h_of[pages]
            self.h_rev[hh[hh >= 0]] = -1
            self.h_of[pages] = -1
        self.quarantine.append((ev, pages, slot))
        self.quarantined_tokens += len(pages) * self.page
        self.quarantined_slots += slot is not None

    # -- every scheduler iteration: finalize entries, release quarantine, lazy watermark eviction
    def maintain(self) -> None:
        if self.inbox:
            self._pins()
        while self.pending and self.pending[0][3].query():
            info, key, host, _, own = self.pending.popleft()
            self.pending_pages -= own
            pages = (host.numpy() // self.page).astype(np.int64)
            if info.mapped is not None:
                self.ref[info.mapped] -= 1
                old = info.entry
                old.uses -= 1
                if self.lru.get(old.slot) is old:  # superseded: the new entry holds all its pages (O(1))
                    del self.lru[old.slot]
                    self.sup[old.slot] = old
                    old.superseded = True
                    self.stats["sup"] += 1
            self.ref[pages] += 1
            e = _Entry(info.slot, int(self.gen_cpu[info.slot]), key, pages)
            self.lru[e.slot] = e
            self.stats["retain"] += 1
            self._publish(b"pub", (self.sid, e.slot, e.gen, key.L1, key.k, key.hk, key.tail, key.dig,
                                   pages.astype(np.int32).tobytes()))
        while self.bfree and self.bfree[0][0].query():
            self.storage.free_state_slots(self.sub, self.bfree.popleft()[1])
        while self.quarantine and self.quarantine[0][0].query():
            _, pages, slot = self.quarantine.popleft()
            self.quarantined_tokens -= len(pages) * self.page
            if len(pages):
                self.alloc.free_page_ids(_h2d(pages, self.dev))
            if slot is not None:
                self.free_slots.append(slot)
                self.quarantined_slots -= 1
        if self.hslots:
            self._host_maintain()
        short = self.slab_reserve - len(self.free_slots) - self.quarantined_slots - self.moving_slots
        if short > 0:
            self._evict_lru(short)
        free = self.alloc.available_size() + self.quarantined_tokens + self.moving_tokens
        if free < LOW_WM * self.total_tokens:
            if self.hslots:
                self.offload_until(HIGH_WM * self.total_tokens)
            else:
                self.evict_until(HIGH_WM * self.total_tokens)
        if time.monotonic() - self._last_log > 30:
            self._last_log = time.monotonic()
            host = ""
            if self.hslots:
                host = ", host entries %d, host %d tok, host free %.3f, moving %d" % (
                    len(self.hlru) + len(self.hsup), int(np.count_nonzero(self.hpref)) * self.page,
                    self.nhfree / self.hpages,
                    len(self.moving))
            logger.info("PHOR D: entries %d, retained %d tok, free %.3f, quarantined %d tok%s, %s",
                        len(self.lru) + len(self.sup),
                        int(np.count_nonzero(self.ref)) * self.page, self.alloc.available_size() / self.total_tokens,
                        self.quarantined_tokens, host, dict(self.stats))

    def _victims(self):
        """Eviction order (ATR6): superseded entries first (lowest value, never moved), then the LRU."""
        return itertools.chain(list(self.sup.values()), list(self.lru.values()))

    def evict_until(self, target_free: float) -> None:
        evicted = []
        for e in self._victims():
            # pages of entries on their way to host count as free: they return within a few iterations
            if self.alloc.available_size() + self.quarantined_tokens + self.moving_tokens >= target_free:
                break
            if e.uses:
                continue
            self._evict(e)
            evicted.append((e.slot, e.gen))
        if evicted:
            self.stats["evict_urgent" if self.hslots else "evict_wm"] += len(evicted)
            self._publish(b"evict", (self.sid, evicted))

    def _evict_lru(self, n: int) -> None:
        """Evict the n least recently used entries no running request maps (the slab's lazy buffer); with the host
        tier they move there instead."""
        victims = []
        for e in itertools.chain(self.sup.values(), self.lru.values()):
            if len(victims) == n:
                break
            if not e.uses:
                victims.append(e)
        dropped = []
        for e in victims:
            if self.hslots and not e.superseded and self._move(e):
                continue
            self._evict(e)
            dropped.append((e.slot, e.gen))
        self.stats["evict_reserve"] += len(victims)
        if dropped:
            self._publish(b"evict", (self.sid, dropped))

    # -- ATR c1: HBM -> D-host tier
    def offload_until(self, target_free: float) -> None:
        """Below LOW_WM: LRU entries no running request maps move to the host tier. An entry is dropped instead only
        when the host has no room this iteration and HBM is under half the low watermark."""
        dropped = []
        for e in self._victims():
            free = self.alloc.available_size() + self.quarantined_tokens + self.moving_tokens
            if free >= target_free:
                break
            if e.uses:
                continue
            if not e.superseded:  # a superseded entry is dropped, never moved
                if self._move(e):
                    continue
                if free >= 0.5 * LOW_WM * self.total_tokens:
                    break
            self._evict(e)
            dropped.append((e.slot, e.gen))
        if dropped:
            self._publish(b"evict", (self.sid, dropped))

    def _move(self, e: _Entry, steal: bool = False) -> Optional[torch.cuda.Event]:
        """Copy an unused HBM entry to the host tier (pages not on host yet + its slab slot), one capped gather on the
        bump stream. It stays readable in HBM until the copy has landed (_host_maintain publishes the move then).
        steal: the caller takes the HBM slab slot now, so the HBM generation is bumped right after the copy and the
        caller's stream waits on the returned event before rewriting the slot. Returns None if the host has no room."""
        hh = self.h_of[e.pages]
        new = hh < 0
        n = int(np.count_nonzero(new))
        if not self.hfree_slots or self.nhfree < n:
            self.stats["move_noroom"] += 1
            return None
        hs = self.hfree_slots.pop()
        hp = hh.copy()
        hp[new] = self.hfree[self.nhfree - n : self.nhfree]
        self.nhfree -= n
        sh = new & (self.ref[e.pages] > 1)  # stays in HBM under another entry: later moves reuse this copy
        self.h_of[e.pages[sh]] = hp[sh]
        self.h_rev[hp[sh]] = e.pages[sh]
        self.hpref[hp] += 1
        del self.lru[e.slot]
        tok = int(np.count_nonzero(self.ref[e.pages] == 1)) * self.page
        with torch.cuda.stream(self.bump_stream):
            sp, dp = _h2d(e.pages[new], self.dev), _h2d(hp[new], self.dev)
            launch_pages(self.m_src, self.m_dst, self.m_words, sp, dp, ctas=MOVE_CTAS)
            launch_items(self.c_dst, self.mi_dst, self.c_words, self.c_kind, e.slot, 0, self.zero, hs, 0, self.zero,
                         ctas=MOVE_CTAS)
            if steal:
                self.gen_cpu[e.slot] += 1
                self.gen[e.slot : e.slot + 1].fill_(int(self.gen_cpu[e.slot]))
            ev = torch.cuda.Event()
            ev.record(self.bump_stream)
        self.moving.append((ev, e, hs, hp, tok, steal, (sp, dp)))
        self.moving_tokens += tok
        self.moving_slots += not steal
        self.stats["move_copy_tok"] += n * self.page
        return ev

    def _hdrop(self, he: _Entry) -> Tuple[int, int]:
        """Drop a host entry (host LRU buffer): bump its generation; its pages and slot are reused after the bump."""
        if self.hsup.get(he.slot) is he:
            del self.hsup[he.slot]
            self.stats["hdrop_sup"] += 1
        else:
            del self.hlru[he.slot]
        self.gen_cpu[he.slot] += 1
        with torch.cuda.stream(self.bump_stream):
            self.gen[he.slot : he.slot + 1].fill_(int(self.gen_cpu[he.slot]))
            ev = torch.cuda.Event()
            ev.record(self.bump_stream)
        self.hpref[he.pages] -= 1
        dead = he.pages[self.hpref[he.pages] == 0]
        hb = self.h_rev[dead]
        self.h_of[hb[hb >= 0]] = -1
        self.h_rev[dead] = -1
        self.hquar.append((ev, dead, he.slot - SLAB_SLOTS))
        self.hquar_pages += len(dead)
        self.stats["hdrop"] += 1
        return he.slot, he.gen

    def _host_maintain(self) -> None:
        """Land finished moves (publish, then invalidate and free the HBM copy), return dropped host pages, and keep
        the host's free buffer by dropping its LRU entries."""
        while self.moving and self.moving[0][0].query():
            ev, e, hs, hp, tok, steal, _ = self.moving.popleft()
            self.moving_tokens -= tok
            self.moving_slots -= not steal
            g = SLAB_SLOTS + hs
            he = _Entry(g, int(self.gen_cpu[g]), e.key, hp)
            self.hlru[g] = he
            k = e.key
            self._publish(b"move", (self.sid, e.slot, e.gen, g, he.gen, k.L1, k.k, k.hk, k.tail, k.dig,
                                    hp.astype(np.int32).tobytes()))
            if steal:  # generation already bumped and the slot already reused: only the pages it alone held go
                self.ref[e.pages] -= 1
                self._quarantine(ev, e.pages[self.ref[e.pages] == 0], None)
            else:
                self._bump_free(e)
            self.stats["move"] += 1
            self.stats["move_tok"] += len(hp) * self.page
        while self.hquar and self.hquar[0][0].query():
            _, hp, hs = self.hquar.popleft()
            self.hfree[self.nhfree : self.nhfree + len(hp)] = hp
            self.nhfree += len(hp)
            self.hquar_pages -= len(hp)
            self.hfree_slots.append(hs)

        def room(frac):
            return (self.nhfree + self.hquar_pages >= frac * self.hpages
                    and len(self.hfree_slots) + len(self.hquar) >= frac * self.hslots)

        if not room(HOST_BUF_LO):
            dropped = []
            for he in itertools.chain(list(self.hsup.values()), list(self.hlru.values())):
                if room(HOST_BUF_HI):
                    break
                dropped.append(self._hdrop(he))
            if dropped:
                self._publish(b"evict", (self.sid, dropped))

    def _slot_now(self) -> Optional[int]:
        """A slot for an admission arriving past the reserve (a burst): the LRU unused entry's. Its slab copy
        runs after the generation bump on the GPU (stream order); the host does not wait."""
        e = next((e for e in itertools.chain(self.sup.values(), self.lru.values()) if not e.uses), None)
        if e is None:
            return None
        if self.hslots and not e.superseded:  # c1: the victim moves to host; its slot is rewritten after the copy
            ev = self._move(e, steal=True)
            if ev is not None:
                torch.cuda.current_stream().wait_event(ev)
                self.stats["move_burst"] += 1
                return e.slot
        torch.cuda.current_stream().wait_event(self._evict(e, keep_slot=True))
        self._publish(b"evict", (self.sid, [(e.slot, e.gen)]))
        self.stats["evict_burst"] += 1
        return e.slot

    def _evict(self, e: _Entry, keep_slot: bool = False) -> torch.cuda.Event:
        if self.sup.get(e.slot) is e:
            del self.sup[e.slot]
            self.stats["evict_sup"] += 1
        else:
            del self.lru[e.slot]
        self.stats["evict"] += 1
        return self._bump_free(e, keep_slot)

    def _bump_free(self, e: _Entry, keep_slot: bool = False) -> torch.cuda.Event:
        """Invalidate an HBM entry (generation bump on the side stream) and quarantine what it alone held."""
        self.gen_cpu[e.slot] += 1
        with torch.cuda.stream(self.bump_stream):
            self.gen[e.slot : e.slot + 1].fill_(int(self.gen_cpu[e.slot]))
            ev = torch.cuda.Event()
            ev.record(self.bump_stream)
        self.ref[e.pages] -= 1
        dead = e.pages[self.ref[e.pages] == 0]
        self._quarantine(ev, dead, None if keep_slot else e.slot)
        return ev


# ----------------------------------------------------------------------------------------------- prefill side
class _DPeer:
    """One D as P sees it: its buffers mapped into P's address space."""

    def __init__(self, msg, mine, dev):
        self.sid = msg["sid"]
        pp = pair_entries(mine["group"]["page"], msg["group"]["page"])
        ip = pair_entries(mine["group"]["item"], msg["group"]["item"])
        if (len(pp) != len(mine["page"]) or len(ip) != len(mine["item"])
                or any(mine["page"][i][1] != msg["page"][j][1] for i, j in pp)
                or any(mine["item"][i][1:] != tuple(msg["item"][j][1:]) for i, j in ip)):
            raise RuntimeError(f"PHOR: D {self.sid} layout differs from this P's")
        read = {j for _, j in ip}
        self.unread = (len(msg["page"]) - len(pp), len(msg["item"]) - len(ip),
                       sum(n for j, (_, n, _) in enumerate(msg["item"]) if j not in read))
        vmap = fab_import(msg["fab"], dev.index)
        bases = sorted(vmap)

        def va(p):
            i = int(np.searchsorted(bases, p, side="right")) - 1
            b = bases[i]
            seg = next(e for e in msg["fab"] if e["base"] == b)
            assert b <= p < b + seg["size"], hex(p)
            return vmap[b] + (p - b)

        self.p_src = _i64([va(msg["page"][j][0]) for _, j in pp], dev)
        self.p_dst = _i64([mine["page"][i][0] for i, _ in pp], dev)
        self.p_words = _i64([mine["page"][i][1] // 8 for i, _ in pp], dev)
        self.i_src = _i64([va(msg["slab"][j]) for _, j in ip], dev)
        self.i_dst = _i64([mine["item"][i][0] for i, _ in ip], dev)
        self.i_words = _i64([mine["item"][i][1] // 8 for i, _ in ip], dev)
        self.i_kind = _i64([mine["item"][i][2] for i, _ in ip], dev)
        self.gen_tab = _i64([va(msg["gen"])], dev)
        # ATR c1: D's host tier, same buffer order as its HBM pool; generation ids >= nslab are host entries.
        self.nslab = msg.get("nslab", 1 << 62)
        host = msg.get("host")
        self.h_src = self.hi_src = None
        if host:
            self.h_src = _i64([va(host["page"][j]) for _, j in pp], dev)
            self.hi_src = _i64([va(host["item"][j]) for _, j in ip], dev)
        # ATR3: host copies for the copy-engine plan (per page buffer: source base per tier, destination base, bytes)
        u64 = lambda xs: np.array(list(xs), dtype=np.uint64)  # noqa: E731
        self.p_src_h = u64(va(msg["page"][j][0]) for _, j in pp)
        self.h_src_h = u64(va(host["page"][j]) for _, j in pp) if host else None
        self.p_dst_h = u64(mine["page"][i][0] for i, _ in pp)
        self.p_bytes_h = u64(mine["page"][i][1] for i, _ in pp)

    def tables(self, slot: int):
        """(page src, item src, item index) of the tier that holds generation id slot."""
        if slot < self.nslab:
            return self.p_src, self.i_src, slot
        return self.h_src, self.hi_src, slot - self.nslab

    def src_h(self, slot: int) -> np.ndarray:
        return self.p_src_h if slot < self.nslab else self.h_src_h


class _Read:
    __slots__ = ("peer", "slot", "gen", "L1", "ev", "t0", "t1", "out", "host", "keep", "failed", "fast", "prev_end",
                 "mode", "nseg")


class PhorP:
    def __init__(self, scheduler):
        self.s = scheduler
        self.kv_mgr = scheduler.disagg_prefill_bootstrap_queue.kv_manager
        self.alloc = scheduler.token_to_kv_pool_allocator
        _check_identity_translation(self.alloc)
        self.table = scheduler.req_to_token_pool
        self.page = self.alloc.page_size
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self.mine = layout_of(self.kv_mgr.kv_args)
        self.peers: Dict[str, _DPeer] = {}
        self.index = Index(self.page)
        self.by_slot: Dict[Tuple[str, int], tuple] = {}
        self.inbox: collections.deque = collections.deque()
        self.kv_mgr._phor_inbox = self.inbox
        # P directs D's prefix map: D answers each pin (room -> ok) to this P's bootstrap socket. Off with the staging
        # transfer (positional grid from decode_prefix_len); the prefix-dependent state lists are the page states.
        self.pin_on = not scheduler.enable_staging
        self.pin_sliced = [i for i, t in enumerate(self.kv_mgr.kv_args.state_types) if t.value in PAGE_STATES]
        self.reply_to = (self.kv_mgr.local_ip, self.kv_mgr.rank_port)
        self.verdicts: "collections.OrderedDict[int, bool]" = collections.OrderedDict()
        # entry keys are hashed here, during the forward, not on the scheduler thread (hashlib drops the GIL)
        self.keyer = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="phor-key")
        self.stream = torch.cuda.Stream()
        self.events: List[torch.cuda.Event] = []
        self.batch_reads: List[_Read] = []
        self.zero = torch.zeros(1, dtype=torch.int64, device=self.dev)
        self.stats = collections.Counter()
        self.n_reads = 0
        self._last_log = time.monotonic()
        scheduler.policy.prefix_probe = self.matched_len  # shortest-prefill-first sorts on the readable prefix
        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile

        # A prompt end inside a QSA compress group is read like any other: the suffix extend compresses the
        # straddling group from the pending ring it reads plus its own rows (QSA backend _qsa_head_plan).
        prof = parse_qsa_profile(scheduler.model_config.hf_config)
        self.group = prof.compress_ratio if prof is not None else 1
        # PHOR5: D keeps the state at Lp = floor_page(L1 - 1): the next turn of a chat re-tokenizes the generation
        # prompt's last token, so an entry at L1 would never match. P snapshots that state in the same forward
        # (the radix extra buffer's kernel-chunk track, without a radix) into a slot of its own sent to D.
        from sglang.srt.managers import schedule_batch as sb, schedule_policy as sp
        from sglang.srt.mem_cache import common as mc
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
        from sglang.srt.runtime_context import get_exec, mamba_cache_chunk_size

        self.chunk = mamba_cache_chunk_size()
        assert self.page % self.chunk == 0, f"PHOR: page {self.page} is not a multiple of the state chunk {self.chunk}"
        self.storage = kv_storage_of(self.table, self.alloc)
        self.sub = self.table.state_sub_pool
        self.pre_copies: List[Tuple[torch.Tensor, torch.Tensor]] = []  # (working slot, boundary slot), next join
        self.zero_slot = torch.zeros(1, dtype=torch.int64, device=self.dev)
        if not get_exec().mamba.enable_mamba_extra_buffer:
            sb._PHOR_TRACK_HOOK = self.track
            sp._PHOR_CHUNK_GRID = self.chunk
            mc._PHOR_P_RELEASE_HOOK = self.on_release
        # A read's own inputs are its fresh pages and its fresh state slot. Their ids are slices of the allocators'
        # free lists, which only change by reassignment (slice, cat, sort, arange; never in place). So if the free
        # list a read takes from is the storage that existed at the last mark (Scheduler._apply_war_barrier, before
        # the schedule stream waits on the forward just launched), its ids are produced once the mark event is.
        from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

        st = self.alloc.state
        self.slots = None if st is None else st.slots
        self.fast = (type(self.alloc).alloc is PagedTokenToKVPoolAllocator.alloc
                     and self.slots is not None and type(self.slots).alloc is MambaSlotAllocator.alloc
                     and self.alloc.state_ids(self.sub).write is None)
        if self.fast:
            # StateStorage.acquire writes these for a fresh row / slot on the schedule stream, behind the barrier;
            # the read (now unordered with them) must not write any of them.
            pool = st.pool
            acq = [pool.gdn_ucache.hist_len if pool.gdn_ucache is not None else None, pool.replayssm_write_pos]
            if pool.replayssm_spec_write_pos is not None:
                acq += [pool.replayssm_spec_write_pos, pool.replayssm_cache_base, pool.replayssm_is_flush]
            kv = self.kv_mgr.kv_args
            item = [(int(p), int(n)) for t, ptrs, lens in zip(kv.state_types, kv.state_data_ptrs, kv.state_data_lens)
                    if t.value in ITEM_STATES for p, n in zip(ptrs, lens)]
            hit = [a for a in acq if a is not None and any(
                p < a.data_ptr() + a.nbytes and a.data_ptr() < p + n for p, n in item)]
            self.fast = not hit
            if hit:
                logger.warning("PHOR P: read stays behind the forward: %d acquire-written tensors share read targets",
                               len(hit))
        self.mark_ev = self.mark_pages = self.mark_slots = None
        warmup(self.dev, self.page, self.table.req_to_token.dtype)
        # ATR3: the copy-engine read's destination partition (staging for reads in flight, not a cache) and helper.
        self.part = self.ce = None
        self.ce_wait = 0
        if READ_CE:
            if type(self.alloc).alloc is not PagedTokenToKVPoolAllocator.alloc:
                raise RuntimeError(f"PHOR P: copy-engine read needs the paged allocator, not {type(self.alloc).__name__}")
            n = max(1, READ_PART_TOK // self.page)
            loc = self.alloc.alloc(n * self.page)
            assert loc is not None, f"PHOR P: no room for a {n}-page read partition"
            self.part = Part((loc[:: self.page] // self.page).cpu().numpy())  # init: one sync allowed
            self.ce = CE(self.dev)
            self.ce.warm()
            self.ar_page = torch.arange(self.page, dtype=torch.int64, device=self.dev)
        logger.info("PHOR P: %d page buffers, %d item buffers, read CTAs %d, boundary chunk %d, read under the "
                    "previous forward %s, copy-engine read %s", len(self.mine["page"]), len(self.mine["item"]),
                    READ_CTAS, self.chunk, "on" if self.fast else "off (%s)" % type(self.alloc).__name__,
                    "off" if self.part is None else "on (partition %d pages in %d runs, max %d copies)" % (
                        self.part.total, len(self.part.starts), CE_MAX_COPIES))

    def held_tokens(self) -> int:
        """KV tokens outside the allocator and outside every request's own count: the read partition."""
        return 0 if self.part is None else self.part.total * self.page

    def mark(self) -> None:
        """Scheduler._apply_war_barrier, before the schedule stream waits on the forward just launched."""
        if not self.fast:
            return
        self.mark_ev = torch.cuda.Event()
        self.mark_ev.record(self.s.schedule_stream)
        self.mark_pages, self.mark_slots = self.alloc.free_pages, self.slots.free_slots

    def drain(self) -> None:
        while self.inbox:
            kind, body = self.inbox.popleft()
            msg = pickle.loads(body)
            if kind == b"fab":
                if msg["sid"] not in self.peers:
                    try:
                        self.peers[msg["sid"]] = _DPeer(msg, self.mine, self.dev)
                        logger.info("PHOR P: mapped D %s (%d segments); D entries P does not read: %d page, %d item "
                                    "(%.1f MB/slot)", msg["sid"], len(msg["fab"]), *self.peers[msg["sid"]].unread[:2],
                                    self.peers[msg["sid"]].unread[2] / 1e6)
                    except Exception as e:  # a D this P cannot read stays a plain PD peer
                        logger.error("PHOR P: D %s not mapped: %r", msg["sid"], e)
            elif kind == b"pub":
                sid, slot, gen, L1, k, hk, tail, dig, pages = msg
                key = Key.__new__(Key)
                key.L1, key.k, key.hk, key.tail, key.dig = L1, k, hk, tail, dig
                old = self.by_slot.pop((sid, slot), None)
                if old is not None:
                    self.index.remove(old[0], old[1])
                val = (sid, slot, gen, np.frombuffer(pages, dtype=np.int32))
                self.index.add(key, val)
                self.by_slot[(sid, slot)] = (key, val)
            elif kind == b"move":  # ATR c1: an entry left D HBM for D's host tier (same key, new location)
                sid, oslot, ogen, slot, gen, L1, k, hk, tail, dig, pages = msg
                old = self.by_slot.get((sid, oslot))
                if old is not None and old[1][2] == ogen:
                    del self.by_slot[(sid, oslot)]
                    self.index.remove(old[0], old[1])
                key = Key.__new__(Key)
                key.L1, key.k, key.hk, key.tail, key.dig = L1, k, hk, tail, dig
                stale = self.by_slot.pop((sid, slot), None)
                if stale is not None:
                    self.index.remove(stale[0], stale[1])
                val = (sid, slot, gen, np.frombuffer(pages, dtype=np.int32))
                self.index.add(key, val)
                self.by_slot[(sid, slot)] = (key, val)
                self.stats["moved_in"] += 1
            elif kind == b"evict":
                sid, lst = msg
                for slot, gen in lst:
                    old = self.by_slot.get((sid, slot))
                    if old is not None and old[1][2] == gen:
                        del self.by_slot[(sid, slot)]
                        self.index.remove(old[0], old[1])
            elif kind == b"pinr":  # D's answers to this P's pins; one a send never took ages out
                self.verdicts.update(msg)
                while len(self.verdicts) > 8192:
                    self.verdicts.popitem(last=False)

    def _valid(self, kv) -> bool:
        cur = self.by_slot.get((kv[1][0], kv[1][1]))
        return cur is not None and cur[1] is kv[1]

    def _hit(self, req):
        """The request's longest readable entry (cached per request; see Index.probe_cached), or None."""
        if self.inbox:
            self.drain()
        if req.phor_noread or not self.by_slot:
            return None
        req.phor_probe = self.index.probe_cached(
            req.phor_probe, lambda: tokens_np(req.origin_input_ids), lambda v: v[0] in self.peers, self._valid
        )
        hit = req.phor_probe.best
        return hit if hit is not None and hit[0].L1 >= MIN_PREFIX else None

    def matched_len(self, req) -> int:
        """Tokens a pick would read instead of computing: the prefix shortest-prefill-first sorts on."""
        hit = self._hit(req)
        return 0 if hit is None else hit[0].L1

    # -- pick: tentative prefix before the adder sees the request; the read starts once it is admitted
    def before_add(self, req, adder) -> None:
        req.phor_read = None
        req.phor_failed = False
        # Every request whose prompt extends an entry reads, whatever its sampling params; both adder paths
        # (add_one_req and its ignore_eos branch) budget only the suffix past req.prefix_len.
        # P reads [0, L1) whole: only for a request nothing local matched; not for one whose read from any source
        # failed (the scheduler's one read-at-pick path: dtier.failed_rids)
        if req.kv.holds_kv or req.prefix_len or req.host_hit_length:
            return
        dtier = self.s._dtier()
        if dtier is not None and req.rid in dtier.failed_rids:
            return
        hit = self._hit(req)
        self.stats["pick"] += 1
        if time.monotonic() - self._last_log > 30:
            self._last_log = time.monotonic()
            logger.info("PHOR P: index %d entries, %s%s", len(self.by_slot), dict(self.stats), "" if self.part is None
                        else ", partition free %d/%d pages, helper %s" % (self.part.free, self.part.total,
                                                                          dict(self.ce.stats)))
        if hit is None:
            return
        self.stats["pick_hit"] += 1
        key, val = hit
        req.num_matched_prefix_tokens = key.L1
        need = -(-key.L1 // self.page) * self.page
        # ATR3: a copy-engine read takes its prefix pages from the read partition, not from the adder's budget
        part = self.part is not None and self.part.free >= need // self.page
        if self.part is not None and not part:
            self.stats["part_full"] += 1
        if adder.rem_total_tokens < (0 if part else need) + len(req.origin_input_ids) - key.L1 + 4 * self.page:
            self.stats["no_room"] += 1
            return
        req.prefix_len = key.L1
        req.phor_read = (key, val, need, part)

    def after_add(self, req, admitted: bool) -> None:
        plan = req.phor_read
        if plan is None:
            return
        if not admitted:
            req.prefix_len = 0
            req.phor_read = None
            return
        key, (sid, slot, gen, dpages), need, part = plan
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        self._pin(req, key, plan[1])
        if part:
            self._read_ce(req, key, sid, slot, gen, dpages, need)
            return
        n = need // self.page
        fp = self.alloc.free_pages if self.fast else None
        fast = (fp is not None and self.mark_ev is not None and fp.dtype == torch.int64 and n <= len(fp)
                and _same(fp, self.mark_pages))
        loc = self.alloc.alloc(need)
        assert loc is not None, "PHOR: prefix pages not allocatable after the budget check"
        # alloc took exactly fp[:n] (no merge): its page ids are those of the marked storage
        fast = fast and self.alloc.free_pages.data_ptr() == fp.data_ptr() + n * fp.element_size()
        rows = kv_storage_of(self.table, self.alloc).acquire([req])
        assert rows is not None, "PHOR: no request row after the adder admitted the request"
        row = int(req.kv.req_pool_idx)
        req.kv.mamba_needs_clear = False  # the read fills the slot
        self.table.req_to_token[row, : key.L1] = loc[: key.L1].to(self.table.req_to_token.dtype)
        req.kv.kv_allocated_len = key.L1
        req.kv.kv_committed_len = key.L1
        ms = req.kv.mamba_pool_idx
        # a slot freed under a pending late-join commit is handed out behind a stream wait the read would skip
        fast = (fast and ms.dtype == torch.int64 and _same(ms, self.mark_slots)
                and self.slots._late_join_guard.marker is None)
        peer = self.peers[sid]
        r = _Read()
        r.peer, r.slot, r.gen, r.L1, r.failed, r.fast, r.prev_end = sid, slot, gen, key.L1, False, fast, None
        r.mode, r.nseg = "kernel", 0
        r.out = torch.empty(1, dtype=torch.int64, device=self.dev)
        r.host = torch.empty(1, dtype=torch.int64, pin_memory=True)
        r.t0, r.t1, r.ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event()
        p_src, i_src, islot = peer.tables(slot)
        if fast:
            # Race-free by construction: the pages and the slot were free at pick, so no forward in flight reads or
            # writes them, and P frees pages and slots only after the forward and the transfer that used them are
            # done. The read waits only for its ids (mark event), not for the forward in flight.
            self.stream.wait_event(self.mark_ev)
            with torch.cuda.stream(self.stream):
                sp = _h2d(dpages[:n], self.dev)
            dp = fp[:n]
            mslot = ms.reshape(1)
            self.stats["read_under_fwd"] += 1
        else:
            sp = _h2d(dpages[:n], self.dev)
            dp = (loc[:: self.page] // self.page).to(torch.int64)
            mslot = _state_slot(self.alloc, self.table, slice(row, row + 1))
            self.stream.wait_stream(torch.cuda.current_stream())  # the row/slot writes above, and the H2D
        with torch.cuda.stream(self.stream):
            r.t0.record()
            launch_pages(p_src, peer.p_dst, peer.p_words, sp, dp)
            launch_items(i_src, peer.i_dst, peer.i_words, peer.i_kind, islot, 0, self.zero, -1, row, mslot)
            kernels()["gen"][(1,)](peer.gen_tab, slot, r.out)
            r.host.copy_(r.out, non_blocking=True)
            r.t1.record()
            r.ev.record()
        r.keep = (sp, dp, mslot, loc)
        req.phor_read = r
        self.events.append(r.ev)
        self.batch_reads.append(r)
        self.stats["read"] += 1
        self.stats["read_tokens"] += key.L1
        if slot >= peer.nslab:
            self.stats["read_host"] += 1
        if key.L1 % self.group:
            self.stats["read_mid_group"] += 1

    # -- P directs D's zero-copy prefix map (D never reads prompt ids)
    def _pin(self, req, key, val) -> None:
        """Ask the request's destination D to pin its longest HBM entry this prompt extends (the read's own entry when
        it is there). One NOBLOCK message at pick, sent only for a request that reads; settle() uses the answer at
        the first send if it has arrived, else P sends the whole context as native PD does."""
        infos = self.kv_mgr.transfer_infos.get(req.bootstrap_room) if self.pin_on else None
        if not infos or len(infos) != 1:
            return
        (dsid, info), = infos.items()
        peer = self.peers.get(dsid)
        if info.is_dummy or peer is None:
            return
        if not (val[0] == dsid and val[1] < peer.nslab):
            st = req.phor_probe
            hit = self.index.probe(st.tok, lambda v: v[0] == dsid and v[1] < peer.nslab, st.H)
            if hit is None:
                return
            key, val = hit
        import zmq

        from sglang.srt.utils.network import NetworkAddress

        na = NetworkAddress(info.endpoint, info.dst_port)
        ep = na.to_tcp()
        try:
            sock = self.kv_mgr._connect(ep, is_ipv6=na.is_ipv6)
            with self.kv_mgr._socket_send_locks[ep]:
                sock.send_multipart([MSG, b"pin", pickle.dumps((req.bootstrap_room, val[1], val[2], key.k,
                                                                 *self.reply_to))], flags=zmq.NOBLOCK)
        except zmq.ZMQError:
            self.stats["pin_drop"] += 1
            return
        req.phor_pin = key.k
        self.stats["pin_sent"] += 1

    def settle(self, req) -> None:
        """First send of a request that asked for a pin: if D's yes is here and nothing was sent, send only the suffix
        (P's view of D's destination drops the pinned pages, as if D had preallocated after the prefix)."""
        k, req.phor_pin = req.phor_pin, None
        if self.inbox:
            self.drain()
        ok = self.verdicts.pop(req.bootstrap_room, None)
        sender = req.disagg_kv_sender
        if not ok or req.start_send_idx or sender.curr_idx:
            self.stats["pin_late" if ok is None else ("pin_no" if not ok else "pin_after_send")] += 1
            return
        (info,) = self.kv_mgr.transfer_infos[req.bootstrap_room].values()
        info.dst_kv_indices = info.dst_kv_indices[k:]
        for i in self.pin_sliced:
            info.dst_state_indices[i] = info.dst_state_indices[i][k:]
        sender.num_kv_indices -= k
        req.start_send_idx = req.disagg_decode_prefix_len = k * self.page
        req.phor_mapped = k
        self.stats["pin_used"] += 1

    def set_boundary(self, req, L: int) -> None:
        """D retains this prompt at L: its key is computed on the key thread while the forward runs; write_aux takes
        it after the forward."""
        req.phor_blen = L
        req.phor_keyf = self.keyer.submit(self.entry_key, req.phor_probe, req.origin_input_ids, L)

    def entry_key(self, st, ids, L: int) -> Tuple[int, bytes]:
        """(page hash at L, digest of the prompt's first L ids): the key D retains this prompt under. The hash is the
        probe's own when the request was probed."""
        k = L // self.page
        tok = st.tok if st is not None else tokens_np(ids)
        H = st.H if st is not None and len(st.H) > k else page_hashes(tok, self.page, k)
        return int(H[k]), digest(tok[:L])

    def write_aux(self, req, row: torch.Tensor) -> None:
        """Last send: the tracked boundary length (0: D keeps no entry), the prefix pages D maps instead of receiving
        (0: whole context sent), and the entry key."""
        row[15] = req.phor_blen
        row[7] = req.phor_mapped
        if req.phor_blen:
            hk, dig = req.phor_keyf.result()
            row[9:15] = torch.from_numpy(np.frombuffer(hk.to_bytes(8, "little") + dig, dtype=np.int32).copy())

    def _read_ce(self, req, key, sid, slot, gen, dpages, need) -> None:
        """ATR3: the read into partition pages, issued by the copy-engine helper. The page copies wait for nothing:
        partition pages are host-known and free (a request returns them only after its forward and transfer are
        done, and every write to them is on the helper's one stream). Only the item gather waits, for the request's
        state slot id: the mark event when the slot was free at the mark, else this point of the schedule stream."""
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        n = need // self.page
        runs = self.part.alloc(n)
        rows = kv_storage_of(self.table, self.alloc).acquire([req])
        assert rows is not None, "PHOR: no request row after the adder admitted the request"
        row = int(req.kv.req_pool_idx)
        req.kv.mamba_needs_clear = False  # the read fills the slot
        req.phor_part = runs
        pp = run_pages(runs)
        pid = _h2d(pp, self.dev)
        self.table.req_to_token[row, : key.L1] = (pid[:, None] * self.page + self.ar_page).reshape(-1)[
            : key.L1].to(self.table.req_to_token.dtype)
        req.kv.kv_allocated_len = key.L1
        req.kv.kv_committed_len = key.L1
        req.kv.cache_protected_len = need  # release returns [0, need) to the partition (on_release), not the allocator
        ms = req.kv.mamba_pool_idx
        fast = (self.fast and self.mark_ev is not None and ms.dtype == torch.int64 and _same(ms, self.mark_slots)
                and self.slots._late_join_guard.marker is None)
        peer = self.peers[sid]
        p_src, i_src, islot = peer.tables(slot)
        r = _Read()
        r.peer, r.slot, r.gen, r.L1, r.failed, r.fast, r.prev_end = sid, slot, gen, key.L1, False, fast, None
        r.mode, r.nseg = "ce", 0
        r.out = torch.empty(1, dtype=torch.int64, device=self.dev)
        r.host = torch.full((1,), -1, dtype=torch.int64, pin_memory=True)  # -1 until the read lands: recompute
        r.t0, r.t1, r.ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event()
        if fast:
            wait, mslot = self.mark_ev, ms.reshape(1)
            self.stats["read_under_fwd"] += 1
        else:
            mslot = _state_slot(self.alloc, self.table, slice(row, row + 1))
            wait = torch.cuda.Event()
            wait.record()  # the row / slot writes above
        out = r.out
        j = CEJob()
        j.wait, j.r = wait, r
        j.dpages, j.ppages = dpages[:n], pp
        j.src, j.dst, j.nbytes = peer.src_h(slot), peer.p_dst_h, peer.p_bytes_h
        j.pages = lambda sp, dp: launch_pages(p_src, peer.p_dst, peer.p_words, sp, dp)
        j.items = lambda: launch_items(i_src, peer.i_dst, peer.i_words, peer.i_kind, islot, 0, self.zero, -1, row,
                                       mslot)
        j.gen = lambda: kernels()["gen"][(1,)](peer.gen_tab, slot, out)
        r.keep = (mslot,)
        self.ce_wait = self.ce.submit(j)
        req.phor_read = r
        self.batch_reads.append(r)
        self.stats["read"] += 1
        self.stats["read_ce"] += 1
        self.stats["read_tokens"] += key.L1
        if slot >= peer.nslab:
            self.stats["read_host"] += 1
        if key.L1 % self.group:
            self.stats["read_mid_group"] += 1

    def join(self, stream) -> None:
        """Forward stream waits on this batch's reads (no host sync), then snapshots the boundary states that
        equal a request's state before this forward (Lp == its extend start)."""
        if self.batch_reads:
            # Done when everything queued before this forward on its stream is: the previous forward's end.
            end = torch.cuda.Event(enable_timing=True)
            end.record(stream)
            for r in self.batch_reads:
                r.prev_end = end
        for ev in self.events:
            stream.wait_event(ev)
        if self.ce_wait:  # copy-engine reads: their events may not be recorded yet; the flag orders them
            self.ce.wait(stream, self.ce_wait)
            self.ce_wait = 0
        self.events.clear()
        self.batch_reads.clear()
        if self.pre_copies:
            # track() made these indices on the scheduler stream, and the forward stream joins it only after this
            # call: order the copy behind it, and keep the inputs alive until the forward stream has read them.
            cur = torch.cuda.current_stream()
            if cur != stream:
                stream.wait_stream(cur)
            with torch.cuda.stream(stream):
                src = torch.cat([a for a, _ in self.pre_copies])
                dst = torch.cat([b for _, b in self.pre_copies])
                self.storage.copy_state(self.sub, src, dst)
            for a, b in self.pre_copies:
                a.record_stream(stream)
                b.record_stream(stream)
            self.pre_copies.clear()

    # -- PHOR5: the page-boundary state of each prompt this batch finishes
    def track(self, batch, reqs) -> None:
        """prepare_for_extend: rows finishing their prompt (extend_end == L1) snapshot the state at
        Lp = floor_page(L1 - 1) into req.phor_tslot. Lp > extend start: from the forward's kernel-chunk states
        (the radix extra buffer's track); Lp == extend start: copied before the forward (join)."""
        mask, lens, slots = [], [], []
        for req in reqs:
            L1, end = len(req.origin_input_ids), req.extend_end
            Lp, mode, seqlen = boundary_plan(L1, req.prefix_len, end, self.page, self.chunk)
            on = False
            if mode != "none":
                if req.phor_tslot is None:
                    req.phor_tslot = self.storage.take_state_slots(self.sub, 1)
                if req.phor_tslot is None:
                    self.stats["no_tslot"] += 1
                else:
                    self.set_boundary(req, Lp)
                    self.stats["track_" + mode] += 1
                    if mode == "copy":
                        row = int(req.kv.req_pool_idx)
                        self.pre_copies.append((self.table.req_index_to_mamba_index_mapping[row : row + 1].to(
                            torch.int64), req.phor_tslot.reshape(1).to(torch.int64)))
                    else:
                        on = True
            elif end == L1:
                req.phor_blen = 0
                self.stats["track_none"] += 1
            mask.append(on)
            lens.append(seqlen)
            slots.append(req.phor_tslot.reshape(1).to(torch.int64) if on else self.zero_slot)
        pin = torch.cuda.is_available()
        batch.mamba_prefill_track_mask_cpu = mask
        batch.mamba_track_seqlens_cpu = lens
        batch.mamba_track_indices = torch.cat(slots)
        batch.mamba_track_mask = torch.tensor(mask, dtype=torch.bool, pin_memory=pin).to(self.dev, non_blocking=True)
        batch.mamba_track_seqlens = torch.tensor(lens, dtype=torch.int64, pin_memory=pin).to(self.dev,
                                                                                             non_blocking=True)

    def on_release(self, req) -> None:
        """release_kv_cache (transfer done or failed, abort, recompute): the boundary slot and the read partition
        pages go back."""
        if req.phor_part is not None:
            self.part.release(req.phor_part)
            req.phor_part = None
        slot, req.phor_tslot = req.phor_tslot, None
        req.phor_blen, req.phor_keyf = 0, None
        if slot is not None:
            self.storage.free_state_slots(self.sub, slot)

    def check(self, req) -> bool:
        """At result time (the forward waited on the read, so the event is done): True = read is valid."""
        r = req.phor_read
        req.phor_read = None
        if not isinstance(r, _Read):
            return True
        if not r.ev.query():  # never expected: the forward whose result this is waited on the read
            self.stats["read_unready"] += 1
            r.ev.synchronize()
        self.n_reads += 1
        ok = int(r.host[0]) == r.gen
        if TEST_FAIL_EVERY and self.n_reads % TEST_FAIL_EVERY == 0:
            ok = False
        ms = r.t0.elapsed_time(r.t1)
        # under = read time before the previous forward ended (> 0: the read ran under it; = ms: fully hidden)
        under = -1.0 if r.prev_end is None else max(0.0, min(ms, r.t0.elapsed_time(r.prev_end)))
        self.stats["read_ok" if ok else "read_fail"] += 1
        logger.info("PHOR read rid=%s L1=%d slot=%d gen=%d/%d %.3f ms ok=%s under %.3f fast=%d mode=%s runs=%d",
                    req.rid, r.L1, r.slot, r.gen, int(r.host[0]), ms, ok, under, r.fast, r.mode, r.nseg)
        return ok
