"""SGLang-managed L3 eviction for the Mooncake HiCache backend.

With ``SGLANG_HICACHE_L3_MANAGED_EVICTION=1`` the Mooncake master is run with
eviction off (``--eviction_high_watermark_ratio=1.0 --eviction_ratio=0``) and
each rank evicts its own objects, least recently used page first, before a put
would exceed the rank's byte budget.

Why: the master evicts close to put order and a hit never refreshes an object,
so under a write rate W a prefix survives about capacity / W no matter how hot
it is. TensorRT-LLM's store tier runs the same Mooncake with eviction off and
evicts by its own priority LRU.

Recency: a page is the unit (all of a rank's objects for one page hash: KV
and every sidecar). A backup touches its whole prefix chain, a hit query
touches the pages it finds (the store leases them too), and a successful read
touches the pages read. A chain is touched leaf first, so its root ends most
recent and eviction trims chains from the tail, which keeps the surviving part
a usable prefix. A page the store will not remove (leased by a read) goes back
at the recent end instead of being retried by every later reserve.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Mooncake ErrorCode::OBJECT_NOT_FOUND: the object is already gone.
_OBJECT_NOT_FOUND = -704
_GIB = 1 << 30


def _obj_size(size) -> int:
    if isinstance(size, (list, tuple)):
        return int(sum(size))
    return int(size)


class ManagedL3Lru:
    """Per-rank byte-budgeted LRU over Mooncake pages. Thread safe."""

    # Recently evicted page ids kept for miss diagnostics (bounded).
    _EVICTED_TRACK = 400_000
    _AGE_SAMPLES = 20_000

    def __init__(
        self,
        budget_bytes: int,
        remove_fn: Callable[[List[str]], List[int]],
        evict_ratio: float = 0.01,
        log_interval_s: float = 60.0,
        name: str = "",
    ):
        if budget_bytes <= 0:
            raise ValueError(f"managed L3 budget must be positive, got {budget_bytes}")
        self.budget = int(budget_bytes)
        self._remove_fn = remove_fn
        # Evict down to budget * (1 - evict_ratio) so removes come in batches.
        self._slack = int(self.budget * max(0.0, evict_ratio))
        self._pages: "OrderedDict[str, Dict[str, int]]" = OrderedDict()
        self._page_bytes: Dict[str, int] = {}
        self._used = 0
        self._lock = threading.Lock()
        self._log_interval_s = log_interval_s
        self._last_log = time.monotonic()
        self._name = name
        self._evicted: "OrderedDict[str, float]" = OrderedDict()
        self._miss_ages: List[float] = []
        self.remove_codes: Dict[int, int] = {}
        self.stats = dict(
            put_bytes=0,
            put_objects=0,
            evicted_pages=0,
            evicted_bytes=0,
            remove_failed=0,
            requeued_pages=0,
            reserve_short=0,
            touched=0,
            query_touched=0,
            queries=0,
            query_full=0,
            miss_tracked=0,
            miss_evicted=0,
            miss_untracked=0,
        )

    # ------------------------------------------------------------------ state
    @property
    def used(self) -> int:
        return self._used

    def __len__(self) -> int:
        return len(self._pages)

    def __contains__(self, page_id: str) -> bool:
        return page_id in self._pages

    def order(self) -> List[str]:
        """Page ids, least recently used first (for tests and debugging)."""
        with self._lock:
            return list(self._pages)

    # ---------------------------------------------------------------- recency
    def touch_chain(self, page_ids: Sequence[str], stat: str = "touched") -> None:
        """Refresh a prefix chain given root first; the root ends most recent."""
        if not page_ids:
            return
        with self._lock:
            n = 0
            for pid in reversed(page_ids):
                if pid in self._pages:
                    self._pages.move_to_end(pid)
                    n += 1
            self.stats[stat] += n

    def note_query(self, page_ids: Sequence[str], hit_pages: int) -> None:
        """A hit query over ``page_ids`` (root first) found the first
        ``hit_pages`` present. The store leases what it reports present, so
        refresh those pages too; classify the first missing page."""
        self.touch_chain(page_ids[:hit_pages], stat="query_touched")
        with self._lock:
            self.stats["queries"] += 1
            if hit_pages >= len(page_ids):
                self.stats["query_full"] += 1
            else:
                pid = page_ids[hit_pages]
                if pid in self._pages:
                    # Accounted as stored but the store says missing.
                    self.stats["miss_tracked"] += 1
                elif pid in self._evicted:
                    self.stats["miss_evicted"] += 1
                    if len(self._miss_ages) < self._AGE_SAMPLES:
                        self._miss_ages.append(time.monotonic() - self._evicted[pid])
                else:
                    self.stats["miss_untracked"] += 1
        self._maybe_log()

    # ------------------------------------------------------------------ puts
    def reserve(self, nbytes: int, protect: Iterable[str] = ()) -> bool:
        """Evict LRU pages until ``nbytes`` more fit. False if they cannot."""
        if nbytes <= 0:
            return True
        with self._lock:
            if self._used + nbytes <= self.budget:
                return True
            target = max(0, self.budget - self._slack - nbytes)
        self._evict_to(target, protect)
        with self._lock:
            ok = self._used + nbytes <= self.budget
            if not ok:
                self.stats["reserve_short"] += 1
        self._maybe_log()
        return ok

    def force_evict(self, nbytes: int, protect: Iterable[str] = ()) -> None:
        """Evict at least ``nbytes`` of LRU pages whatever the budget says (the
        store can lack a contiguous allocation while under budget)."""
        with self._lock:
            target = max(0, self._used - max(0, nbytes))
        self._evict_to(target, protect)

    def _evict_to(self, target: int, protect: Iterable[str], rounds: int = 4) -> None:
        """Remove LRU pages until ``used <= target``. A page the store will not
        remove (a read holds its lease) goes back at the recent end and is not
        tried again in this call; later rounds evict further to make up for it."""
        protect = protect if isinstance(protect, (set, frozenset)) else set(protect)
        requeued: set = set()
        for _ in range(rounds):
            victims: List[Tuple[str, Dict[str, int]]] = []
            with self._lock:
                skipped: List[Tuple[str, Dict[str, int]]] = []
                while self._used > target and self._pages:
                    pid, objs = self._pages.popitem(last=False)
                    if pid in protect or pid in requeued:
                        skipped.append((pid, objs))
                        continue
                    self._used -= self._page_bytes.pop(pid)
                    victims.append((pid, objs))
                # Protected pages go back at the recent end, in their old order.
                for pid, objs in skipped:
                    self._pages[pid] = objs
            if not victims:
                return
            requeued |= self._remove(victims)
            with self._lock:
                if self._used <= target:
                    return

    def record_put(self, objects: Iterable[Tuple[str, str, int]]) -> None:
        """Account objects written: (page_id, object_key, bytes).

        New pages enter at the most recent end in the given order; callers then
        touch the chain so prefix order wins.
        """
        with self._lock:
            for pid, key, size in objects:
                objs = self._pages.get(pid)
                if objs is None:
                    objs = self._pages[pid] = {}
                    self._page_bytes[pid] = 0
                    self._evicted.pop(pid, None)
                else:
                    self._pages.move_to_end(pid)
                if key in objs:
                    continue
                objs[key] = size
                self._page_bytes[pid] += size
                self._used += size
                self.stats["put_bytes"] += size
                self.stats["put_objects"] += 1

    def reset(self) -> None:
        with self._lock:
            self._pages.clear()
            self._page_bytes.clear()
            self._evicted.clear()
            self._used = 0

    # --------------------------------------------------------------- removal
    def _remove(self, victims: List[Tuple[str, Dict[str, int]]]) -> set:
        """Remove victims' objects; returns the page ids that stayed stored."""
        keys = [k for _, objs in victims for k in objs]
        try:
            codes = list(self._remove_fn(keys))
        except Exception:
            logger.exception("managed L3%s: batch_remove raised", self._name)
            codes = [-1] * len(keys)
        if len(codes) != len(keys):
            codes = (codes + [-1] * len(keys))[: len(keys)]
        failed: Dict[str, Dict[str, int]] = {}
        gone: List[str] = []
        i = 0
        evicted_bytes = 0
        code_counts: Dict[int, int] = {}
        for pid, objs in victims:
            page_failed = {}
            for key, size in objs.items():
                code = codes[i]
                i += 1
                if code == 0 or code == _OBJECT_NOT_FOUND:
                    evicted_bytes += size
                else:
                    page_failed[key] = size
                    code_counts[code] = code_counts.get(code, 0) + 1
            if page_failed:
                failed[pid] = page_failed
            else:
                gone.append(pid)
        now = time.monotonic()
        with self._lock:
            self.stats["evicted_pages"] += len(gone)
            self.stats["evicted_bytes"] += evicted_bytes
            for pid in gone:
                self._evicted[pid] = now
                self._evicted.move_to_end(pid)
            while len(self._evicted) > self._EVICTED_TRACK:
                self._evicted.popitem(last=False)
            for code, n in code_counts.items():
                self.remove_codes[code] = self.remove_codes.get(code, 0) + n
            if failed:
                self.stats["remove_failed"] += sum(len(o) for o in failed.values())
                self.stats["requeued_pages"] += len(failed)
                # Still stored, most likely leased by a read in flight: the page
                # is in use, so it goes back at the recent end, not the LRU end
                # where every later reserve would retry it first.
                for pid, objs in failed.items():
                    cur = self._pages.get(pid)
                    if cur is None:
                        cur = self._pages[pid] = {}
                        self._page_bytes[pid] = 0
                    else:
                        self._pages.move_to_end(pid)
                    add = [(k, s) for k, s in objs.items() if k not in cur]
                    cur.update(add)
                    added = sum(s for _, s in add)
                    self._page_bytes[pid] += added
                    self._used += added
        return set(failed)

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last_log < self._log_interval_s:
            return
        with self._lock:
            if now - self._last_log < self._log_interval_s:
                return
            self._last_log = now
            s = dict(self.stats)
            ages = sorted(self._miss_ages)
            self._miss_ages = []
            codes = sorted(self.remove_codes.items(), key=lambda kv: -kv[1])[:3]
            used, npages = self._used, len(self._pages)

        def pct(q):
            return ages[min(len(ages) - 1, int(len(ages) * q))] if ages else -1.0

        logger.info(
            "managed L3%s: used %.1f / %.1f GiB, %d pages; put %.1f GiB, "
            "evicted %d pages %.1f GiB, remove failed %d (codes %s), requeued %d, "
            "reserve short %d; touched %d, query touched %d; queries %d full %d, "
            "miss tracked %d evicted %d untracked %d, evicted-miss age p10/p50/p90 "
            "%.0f/%.0f/%.0f s (n=%d)",
            self._name,
            used / _GIB,
            self.budget / _GIB,
            npages,
            s["put_bytes"] / _GIB,
            s["evicted_pages"],
            s["evicted_bytes"] / _GIB,
            s["remove_failed"],
            codes,
            s["requeued_pages"],
            s["reserve_short"],
            s["touched"],
            s["query_touched"],
            s["queries"],
            s["query_full"],
            s["miss_tracked"],
            s["miss_evicted"],
            s["miss_untracked"],
            pct(0.1),
            pct(0.5),
            pct(0.9),
            len(ages),
        )


def _pick(values: str, index: int, what: str) -> float:
    items = [v.strip() for v in values.split(",") if v.strip()]
    if not items:
        raise ValueError(f"{what} is empty")
    if len(items) == 1:
        return float(items[0])
    if index >= len(items):
        raise ValueError(f"{what}={values!r} has no entry for pp rank {index}")
    return float(items[index])


def resolve_managed_l3_budget(pp_rank: int, pp_size: int) -> Optional[int]:
    """This rank's L3 byte budget, or None when managed eviction is off.

    SGLANG_HICACHE_L3_MANAGED_BUDGET_GIB: GiB for this rank, one value or one
    per PP rank. Otherwise the total from SGLANG_HICACHE_L3_MANAGED_TOTAL_GIB_FILE
    (``{SLURM_JOB_ID}`` and ``$VARS`` are expanded; the file holds GiB) times this PP rank's
    share in SGLANG_HICACHE_L3_MANAGED_SHARES (default 1/pp_size), less
    SGLANG_HICACHE_L3_MANAGED_HEADROOM.
    """
    from sglang.srt.environ import envs

    if not envs.SGLANG_HICACHE_L3_MANAGED_EVICTION.get():
        return None
    explicit = envs.SGLANG_HICACHE_L3_MANAGED_BUDGET_GIB.get()
    if explicit:
        return int(_pick(explicit, pp_rank, "SGLANG_HICACHE_L3_MANAGED_BUDGET_GIB") * _GIB)
    path = envs.SGLANG_HICACHE_L3_MANAGED_TOTAL_GIB_FILE.get()
    if not path:
        raise ValueError(
            "SGLANG_HICACHE_L3_MANAGED_EVICTION needs "
            "SGLANG_HICACHE_L3_MANAGED_BUDGET_GIB or "
            "SGLANG_HICACHE_L3_MANAGED_TOTAL_GIB_FILE"
        )
    path = os.path.expandvars(
        path.replace("{SLURM_JOB_ID}", os.environ.get("SLURM_JOB_ID", ""))
    )
    with open(path) as f:
        total_gib = float(f.read().split()[0])
    shares = envs.SGLANG_HICACHE_L3_MANAGED_SHARES.get()
    share = (
        _pick(shares, pp_rank, "SGLANG_HICACHE_L3_MANAGED_SHARES")
        if shares
        else 1.0 / max(1, pp_size)
    )
    headroom = envs.SGLANG_HICACHE_L3_MANAGED_HEADROOM.get()
    return int(total_gib * share * (1.0 - headroom) * _GIB)


def page_objects(
    page_ids: Sequence[str],
    key_strs: Sequence[str],
    sizes: Sequence,
    key_multiplier: int,
    indices: Iterable[int],
) -> List[Tuple[str, str, int]]:
    """(page_id, key, bytes) for the object indices given."""
    return [
        (page_ids[i // key_multiplier], key_strs[i], _obj_size(sizes[i]))
        for i in indices
    ]
