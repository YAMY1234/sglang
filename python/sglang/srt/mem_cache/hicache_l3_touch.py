"""w20: refresh the L3 (Mooncake) recency of a prefix chain whenever the chain is reused.

Why: the Mooncake master evicts by object lease time (put / exist / get renew it). A
conversation that stays hot in device or host memory never touches its L3 objects, so its
oldest pages, the chain head, age out first. When the host copy is later evicted, the L3
lookup stops at the first missing page and returns 0 tokens, although most of the chain is
still stored. Every backup of a new node (each new turn) now also runs a leasing exist over
the node's prefix chain on this rank's KV keys, so the head ages with the conversation's
last use rather than its first write (TRT-LLM refreshes recency on reuse the same way).

v4 (w20f): the KV-only touch kept the chain's KV pages but not its sidecar objects (SWA
window, draft); the lookup needs the SWA window at the restore point (TRAILING_PAGES), so a
chain with every KV page present still returned 0. The touch now also leases every
registered non-KV pool's component keys for the found prefix (keys missing at non-endpoint
pages just return 0). SGLANG_HICACHE_L3_TOUCH_SIDECAR=0 restores the KV-only touch.

Env (default off, so the stock path is unchanged):
  SGLANG_HICACHE_L3_TOUCH=1       leasing touch (batch_exists, the lookup's own call)
  SGLANG_HICACHE_L3_TOUCH=probe   diagnostics only: non-leasing probe, logs how often the
                                  chain head is already missing in L3 at backup time
  SGLANG_HICACHE_L3_TOUCH_INTERVAL_S  per-page minimum interval between touches (default 120)
  SGLANG_HICACHE_L3_TOUCH_MAX_PAGES   per-rank dedupe table size (default 1000000)
  SGLANG_HICACHE_L3_TOUCH_LOG_S       stats log interval (default 60)

The touch runs on its own daemon thread (no collective, no scheduler-thread IO); a full
queue drops the touch and counts it. acc: not affected (no KV bytes or keys change).
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import OrderedDict
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


def mode_from_env() -> str:
    v = os.getenv("SGLANG_HICACHE_L3_TOUCH", "0").strip().lower()
    if v in ("1", "true", "yes", "on", "touch"):
        return "touch"
    if v == "probe":
        return "probe"
    return "off"


class L3PrefixToucher:
    def __init__(self, backend: Any, mode: str, tag: str = "") -> None:
        self.backend = backend
        self.mode = mode
        self.tag = tag
        self.interval = float(os.getenv("SGLANG_HICACHE_L3_TOUCH_INTERVAL_S", "120"))
        self.max_pages = int(os.getenv("SGLANG_HICACHE_L3_TOUCH_MAX_PAGES", "1000000"))
        self.log_s = float(os.getenv("SGLANG_HICACHE_L3_TOUCH_LOG_S", "60"))
        self.sidecar = os.getenv("SGLANG_HICACHE_L3_TOUCH_SIDECAR", "1") != "0"
        self._side_pools = []
        for name in list(getattr(backend, "registered_pools", {}) or {}):
            if str(getattr(name, "value", name)).lower() not in ("kv", "poolname.kv"):
                self._side_pools.append(name)
        self._q: "queue.Queue[List[str]]" = queue.Queue(maxsize=512)
        self._last: "OrderedDict[str, float]" = OrderedDict()
        self._probe = getattr(getattr(backend, "store", None), "batch_probe_key", None)
        if mode == "probe" and (
            getattr(backend, "unified_suffixes", None) is not None
            or getattr(backend, "is_mla_backend", False)
            or self._probe is None
        ):
            logger.warning("[w20] L3 touch probe unsupported for this key layout; disabled")
            self.mode = mode = "off"
        self.st = dict(sub=0, drop=0, calls=0, pages=0, skipped=0, full=0, broken=0,
                       head0=0, missing_pages=0, err=0, ms=0.0, side_keys=0, side_found=0,
                       side_err=0)
        self._t_log = time.monotonic()
        threading.Thread(target=self._run, name="hicache-l3-touch", daemon=True).start()
        logger.info("[w20] L3 prefix touch mode=%s interval=%.0fs max_pages=%d probe_api=%s "
                    "sidecar=%s pools=%s%s", mode, self.interval, self.max_pages,
                    self._probe is not None, self.sidecar, [str(n) for n in self._side_pools], tag)

    def submit(self, chain: Optional[List[str]]) -> None:
        if not chain or self.mode == "off":
            return
        try:
            self._q.put_nowait(chain)
            self.st["sub"] += 1
        except queue.Full:
            self.st["drop"] += 1

    def _query(self, pages: List[str]) -> int:
        """Prefix length found in L3 (this rank's KV keys)."""
        if self.mode == "touch" or self._probe is None:
            n = int(self.backend.batch_exists(pages))
            if n and self.sidecar and self._side_pools:
                self._touch_sidecars(pages[:n])
            return n
        keys = self.backend._tag_keys(pages)
        sfx = self.backend.mha_suffix
        if isinstance(sfx, list):
            sfx = sfx[0]
        res = self._probe([f"{k}_{sfx}_k" for k in keys])
        for i, r in enumerate(res):
            if r != 1:
                return i
        return len(pages)

    def _touch_sidecars(self, pages: List[str]) -> None:
        """Lease the sidecar objects (SWA window, draft, ...) of the found prefix."""

        class _T:  # _get_hybrid_page_component_keys only reads .name
            __slots__ = ("name",)

            def __init__(self, name):
                self.name = name

        keys: List[str] = []
        for name in self._side_pools:
            try:
                ck, _ = self.backend._get_hybrid_page_component_keys(pages, _T(name))
                keys.extend(self.backend._tag_keys(ck))
            except Exception as e:
                self.st["side_err"] += 1
                if self.st["side_err"] <= 3:
                    logger.warning("[w20] L3 touch sidecar %s keys: %r", name, e)
        for i in range(0, len(keys), 8192):
            res = self.backend._batch_exist(keys[i : i + 8192])
            self.st["side_found"] += sum(1 for r in res if r == 1)
        self.st["side_keys"] += len(keys)

    def _run(self) -> None:
        while True:
            chain = self._q.get()
            try:
                now = time.monotonic()
                # A page is touched only on reuse: its first sighting (usually the
                # same request's previous chunk, just written) only registers it, so
                # fresh one-shot prompts are not promoted in the master's eviction
                # order. Touch the whole chain when any registered page is due.
                due = False
                for k in chain:
                    t = self._last.get(k)
                    if t is None:
                        self._last[k] = now
                    elif now - t >= self.interval:
                        due = True
                if not due:
                    self.st["skipped"] += 1
                    continue
                for k in chain:
                    self._last[k] = now
                    self._last.move_to_end(k)
                while len(self._last) > self.max_pages:
                    self._last.popitem(last=False)
                t0 = time.perf_counter()
                found = 0
                for i in range(0, len(chain), 4096):
                    part = chain[i : i + 4096]
                    n = self._query(part)
                    found += n
                    if n < len(part):
                        break
                self.st["ms"] += (time.perf_counter() - t0) * 1e3
                self.st["calls"] += 1
                self.st["pages"] += len(chain)
                if found >= len(chain):
                    self.st["full"] += 1
                else:
                    self.st["broken"] += 1
                    self.st["missing_pages"] += len(chain) - found
                    if found == 0:
                        self.st["head0"] += 1
            except Exception as e:  # never kill the thread
                self.st["err"] += 1
                if self.st["err"] <= 5:
                    logger.warning("[w20] L3 touch error: %r", e)
            if time.monotonic() - self._t_log >= self.log_s:
                self._t_log = time.monotonic()
                s = self.st
                logger.info(
                    "[w20] L3 touch%s mode=%s sub=%d drop=%d calls=%d skipped=%d pages=%d "
                    "chain_full=%d chain_broken=%d head_missing=%d missing_pages=%d err=%d avg_ms=%.2f table=%d "
                    "side_keys=%d side_found=%d side_err=%d",
                    self.tag, self.mode, s["sub"], s["drop"], s["calls"], s["skipped"], s["pages"],
                    s["full"], s["broken"], s["head0"], s["missing_pages"], s["err"],
                    s["ms"] / max(1, s["calls"]), len(self._last),
                    s["side_keys"], s["side_found"], s["side_err"])
