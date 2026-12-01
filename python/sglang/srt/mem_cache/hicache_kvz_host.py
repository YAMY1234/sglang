"""Losslessly compressed HiCache host KV (default off).

Switch: ``SGLANG_HICACHE_KVZ_HOST=zstd`` or ``=rans`` (read once per process). It engages for an
MHA device pool whose HiCache uses ``io_backend=kernel``, the ``page_first`` host layout and the
staged write-back, with no L3 storage, and excludes ``SGLANG_HICACHE_FP4_HOST_KV``. The host KV pool
(``pool_host/mha_kvz.py``) keeps the slot ids, page size and allocator semantics the tree and the
controller see, but stores each page as two zstd frames (K, V) in an anonymous-memory arena of
fixed segments, behind a pinned ring of whole pages that the stock copy kernels address. With
``rans`` a page is one per-channel static rANS blob instead (context = byte position in the
token's K and V rows): the pool counts the bytes of the first
``SGLANG_HICACHE_KVZ_RANS_TRAIN_PAGES`` (2048) pages it writes, which it stores as zstd, then
builds the tables once (18 KB per context, 0.245 GB for Qwen3.8-Flash-Next, counted in the tier)
and codes every later page with them.

- write-back lands in ring pages and returns as before; a compression thread then moves the
  pages into the arena and leaves the ring copy clean for reuse;
- a load-back is prepared at admission (``prepare_load``: the pages not in the ring are
  decompressed into it on a decompression thread) and ``start_loading`` waits for them
  (``wait_load_ready``) and loads from the ring. The ring holds at least the longest request's
  pages (``--context-length``) beside the write reserve, so every load can be prepared.

Sizing: the KV + index share of ``--hicache-size`` holds the ring, the page metadata, the arena
and the index host pool. Logical KV slots are sized for the arena at
``SGLANG_HICACHE_KVZ_RATIO_CAP`` (default 1.20 for zstd, the measured 1.2155 less segment waste;
1.30 for rans, measured 1.3318 and 1.3156 with segment waste); a page
reserves its raw size in segments until it is compressed, so pages that compress worse only
lower ``available_size()`` (host eviction frees more), never fail a write.

Other switches: ``SGLANG_HICACHE_KVZ_RING_PAGES`` (4096, raised to fit the longest load),
``SGLANG_HICACHE_KVZ_THREADS`` (per direction;
16 for zstd, 32 for rans, whose coder runs at about half zstd's speed per thread),
``SGLANG_HICACHE_KVZ_DECODE_THREADS`` (decompression threads, default THREADS),
``SGLANG_HICACHE_KVZ_LEVEL`` (1), ``SGLANG_HICACHE_KVZ_SEGMENT_KB`` (16),
``SGLANG_HICACHE_KVZ_VERIFY=1`` (CRC32C per page, checked on every decompression; default 0),
``SGLANG_HICACHE_KVZ_PREFETCH_PAGES`` (4096 pages in flight at most for deferred requests;
below the longest hit, a deferred request gets its pages over several rounds),
``SGLANG_HICACHE_KVZ_LIBZSTD`` (a libzstd file to link instead of the system one),
``SGLANG_HICACHE_KVZ_DEFER`` (1: a request whose host hit is still decompressing stays in the
waiting queue, so the scheduler never waits in ``start_loading``; 0: it waits there) and
``SGLANG_HICACHE_KVZ_DEFER_MS`` (500: after this the request is admitted and waits as with 0)
``SGLANG_HICACHE_KVZ_DEFER_PER_ROUND`` (2: after this many deferred requests the round admits
no more, which bounds the gate's work per round; their unpinned ring pages compete with each
other, so a larger value wants a larger ring), ``SGLANG_HICACHE_KVZ_AHEAD`` (8: at each admission
pass the first this many waiting requests with a host hit start decompressing, once per hit, so
that they are in the ring when their turn comes; 0 = only at the gate),
``SGLANG_HICACHE_KVZ_GATE_WAIT_MS`` (30: while the GPU still runs a launched extend batch of at
least ``SGLANG_HICACHE_KVZ_GATE_WAIT_TOKENS`` (4096) tokens, the gate waits up to this long per
round for the decompressions it queued instead of deferring the request a whole round; only
with the overlap scheduler, where that wait hides behind the batch; 0 = never) and
``SGLANG_HICACHE_KVZ_CPUS`` (a CPU list such as ``0-79,176-255`` for the codec threads; default:
the process's, which ``SGLANG_PERFLL_HOST_PIN_MAIN`` keeps off the scheduler thread's pair).
The pool logs ``HICACHE_KVZ <key>: ...`` lines: sizing, the physical tier, and counters at 1, 2,
4, 8, ... load-backs and at the first load-back after 60 s without a line, with the scheduler
thread's time in each pool entry point (``sched`` key) against the wall time since the first write.
"""

import logging
import os
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

ENV = "SGLANG_HICACHE_KVZ_HOST"
MODE = os.environ.get(ENV, "")
if MODE not in ("", "zstd", "rans"):
    raise ValueError(f"{ENV}={MODE!r}: expected 'zstd', 'rans' or unset")
ENABLED = MODE in ("zstd", "rans")
RANS = MODE == "rans"
if ENABLED and os.environ.get("SGLANG_HICACHE_FP4_HOST_KV", "0") == "1":
    raise ValueError(f"{ENV} and SGLANG_HICACHE_FP4_HOST_KV are exclusive")


def _env(name: str, default, cast=int):
    value = cast(os.environ.get(name, "") or default)
    if value <= 0:
        raise ValueError(f"{name}={value}: expected a positive value")
    return value


RATIO_CAP = _env("SGLANG_HICACHE_KVZ_RATIO_CAP", 1.30 if RANS else 1.20, float)
if RATIO_CAP < 1.0:
    raise ValueError(f"SGLANG_HICACHE_KVZ_RATIO_CAP={RATIO_CAP}: expected >= 1")
RING_PAGES = _env("SGLANG_HICACHE_KVZ_RING_PAGES", 4096)
THREADS = _env("SGLANG_HICACHE_KVZ_THREADS", 32 if RANS else 16)
DECODE_THREADS = _env("SGLANG_HICACHE_KVZ_DECODE_THREADS", THREADS)
RANS_TRAIN_PAGES = _env("SGLANG_HICACHE_KVZ_RANS_TRAIN_PAGES", 2048)
LEVEL = _env("SGLANG_HICACHE_KVZ_LEVEL", 1)
SEGMENT_BYTES = _env("SGLANG_HICACHE_KVZ_SEGMENT_KB", 16) * 1024
PREFETCH_PAGES = _env("SGLANG_HICACHE_KVZ_PREFETCH_PAGES", 4096)
VERIFY = os.environ.get("SGLANG_HICACHE_KVZ_VERIFY", "0") == "1"
DEFER = os.environ.get("SGLANG_HICACHE_KVZ_DEFER", "1") == "1"
DEFER_MS = _env("SGLANG_HICACHE_KVZ_DEFER_MS", 500)
DEFER_PER_ROUND = _env("SGLANG_HICACHE_KVZ_DEFER_PER_ROUND", 2)
AHEAD = int(os.environ.get("SGLANG_HICACHE_KVZ_AHEAD", "") or 8)
GATE_WAIT_MS = int(os.environ.get("SGLANG_HICACHE_KVZ_GATE_WAIT_MS", "") or 30)
GATE_WAIT_TOKENS = _env("SGLANG_HICACHE_KVZ_GATE_WAIT_TOKENS", 4096)


def _cpu_list(spec: str) -> frozenset:
    cpus = set()
    for part in filter(None, spec.split(",")):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return frozenset(cpus)


CPUS = _cpu_list(os.environ.get("SGLANG_HICACHE_KVZ_CPUS", ""))

# Metadata bytes per page besides its segment table: state, codec, two frame sizes, CRC, ring
# slot, generation.
PAGE_META_BYTES = 20

_logged: set = set()


def log_once(key: str, fmt: str, *args) -> None:
    if key in _logged:
        return
    _logged.add(key)
    logger.info("HICACHE_KVZ %s: " + fmt, key, *args)


def segments_per_page(page_bytes: int) -> int:
    return -(-page_bytes // SEGMENT_BYTES)


def engaged(*, use_mla: bool, layout: str, io_backend: str, storage_backend) -> bool:
    if not ENABLED:
        return False
    if use_mla or layout != "page_first" or io_backend != "kernel" or storage_backend:
        raise ValueError(
            f"{ENV}: needs an MHA KV pool, --hicache-mem-layout page_first, "
            f"--hicache-io-backend kernel and no L3 storage; got mla={use_mla}, "
            f"layout={layout!r}, io_backend={io_backend!r}, storage={storage_backend!r}"
        )
    return True


def ring_pages(page_size: int, max_load_tokens: Optional[int]) -> int:
    """SGLANG_HICACHE_KVZ_RING_PAGES, raised so that a load of the longest request fits beside
    the write reserve: prepare_load refuses a larger one at every admission."""
    from sglang.srt.mem_cache.pool_host.mha_kvz import WRITE_RESERVE_PAGES

    if not max_load_tokens:
        raise ValueError(
            f"{ENV}: needs --context-length, the longest load the ring must hold"
        )
    return max(RING_PAGES, -(-max_load_tokens // page_size) + WRITE_RESERVE_PAGES)


def rans_table_bytes(kv_bytes_per_token: int) -> int:
    """The rANS tables' bytes (one context per byte of a token's K and V rows), else 0."""
    if not RANS:
        return 0
    from sglang.srt.mem_cache.pool_host.kvz_codec import RansTables

    return RansTables.nbytes(kv_bytes_per_token)


def size_host_tier(
    *,
    kv_share_gb: float,
    kv_bytes_per_token: int,
    index_bytes_per_token: float,
    page_size: int,
    max_load_tokens: Optional[int],
) -> float:
    """The GB the compressed pool sizes its logical KV slots from (slots x raw bytes per token):
    the KV + index share holds the ring, the metadata, the arena at RATIO_CAP and the index pool.
    """
    page_bytes = page_size * kv_bytes_per_token
    n_ring = ring_pages(page_size, max_load_tokens)
    ring = n_ring * page_bytes + rans_table_bytes(kv_bytes_per_token)
    per_token = (
        kv_bytes_per_token / RATIO_CAP
        + index_bytes_per_token
        + (segments_per_page(page_bytes) * 4 + PAGE_META_BYTES) / page_size
    )
    # The host pool rounds its slots up to whole pages plus one page (HostKVCache.__init__).
    tokens = (kv_share_gb * 1e9 - ring) / per_token - 2 * page_size
    if tokens <= 0:
        raise ValueError(
            f"{ENV}: the KV + index share {kv_share_gb:.2f} GB does not hold the "
            f"{ring / 1e9:.2f} GB ring and tables; lower SGLANG_HICACHE_KVZ_RING_PAGES"
        )
    log_once(
        "sizing",
        "KV + index share %.2f GB = ring %d pages (and rANS tables) %.2f GB + %.2fM logical KV "
        "tokens at %.4g B/token "
        "(arena %d B/token raw / ratio cap %.3g, index %.0f B/token, metadata); uncompressed this "
        "share would hold %.2fM",
        kv_share_gb,
        n_ring,
        ring / 1e9,
        tokens / 1e6,
        per_token,
        kv_bytes_per_token,
        RATIO_CAP,
        index_bytes_per_token,
        kv_share_gb * 1e9 / (kv_bytes_per_token + index_bytes_per_token) / 1e6,
    )
    return tokens * kv_bytes_per_token / 1e9


def kvz_host_pool(host_pool_group):
    """The compressed KV host pool anchoring a hybrid controller's host pool group, else None."""
    if not ENABLED:
        return None
    from sglang.srt.mem_cache.pool_host.mha_kvz import MHATokenToKVPoolZstdHost

    pool = host_pool_group.anchor_entry.host_pool
    return pool if isinstance(pool, MHATokenToKVPoolZstdHost) else None


def check_host_tier(
    *, pools: Sequence[tuple], hicache_size_gb: float, kv_share_gb: float
) -> int:
    """Log the physical host tier once, every (name, host pool) counted once, and refuse a
    KV side (every pool but mamba, whose share is sized as stock) over its share of
    hicache-size. Returns the tier's bytes."""
    from sglang.srt.mem_cache.hicache_fp4_host import host_pool_bytes
    from sglang.srt.mem_cache.pool_host.mha_kvz import MHATokenToKVPoolZstdHost

    parts = []
    total = kv_side = 0
    seen = set()
    for name, pool in pools:
        if id(pool) in seen:
            continue
        seen.add(id(pool))
        if isinstance(pool, MHATokenToKVPoolZstdHost):
            nbytes = pool.physical_bytes()
            detail = f" ({pool.host_bytes_detail()})"
        else:
            nbytes = host_pool_bytes(pool)
            detail = ""
        total += nbytes
        kv_side += nbytes if name != "mamba" else 0
        parts.append(f"{name} {nbytes / 1e9:.3f} GB{detail}")
    log_once(
        "tier",
        "physical host tier %.3f GB = %s; kv side %.3f GB of its %.2f GB share; "
        "hicache-size %.2f GB",
        total / 1e9,
        " + ".join(parts),
        kv_side / 1e9,
        kv_share_gb,
        hicache_size_gb,
    )
    if kv_side > kv_share_gb * 1e9:
        raise ValueError(
            f"HICACHE_KVZ: the host KV side is {kv_side / 1e9:.3f} GB, over its "
            f"{kv_share_gb:.2f} GB share; lower SGLANG_HICACHE_KVZ_RATIO_CAP or the ring"
        )
    return total
