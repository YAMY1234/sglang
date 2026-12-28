"""w19 Step 0: explain L3 lookups that come back short (diagnostics only).

When a rank's own L3 hit query returns less than 90% of a chain of at least
SGLANG_W19_L3_PROBE_MIN_PAGES pages, a daemon thread probes every KV key of the
chain on this rank, plus the sidecar keys (SWA window, draft, ...) at the last
page and at the last KV-present page, with the master's NON-leasing
batch_probe_key, so the probe does not change Mooncake's eviction order.
One log line per probed lookup:

  [w19-l3probe] pp=<rank> rid=<rid> pages=N hit=<this rank's hit pages>
     kv_present=<n>/N first_miss=<i> runs=<present runs> tail_present=<pages present after first miss>
     side_last=<found>/<keys> side_lastkv=<found>/<keys> ms=<probe ms>

Reading it: first_miss small with tail_present large = head eviction (order);
kv_present ~0 = the chain is gone (capacity); kv_present == N with
side_last == 0 = only the sidecar window is missing.

Env (default off): SGLANG_W19_L3_PROBE=1, SGLANG_W19_L3_PROBE_MIN_PAGES (16),
SGLANG_W19_L3_PROBE_MAX_PER_S (2, per rank). acc: not affected (reads only).
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from typing import Any, List

logger = logging.getLogger(__name__)


def enabled() -> bool:
    return os.getenv("SGLANG_W19_L3_PROBE", "0").strip().lower() in ("1", "true", "yes", "on")


class _T:  # _get_hybrid_page_component_keys only reads .name
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name


class L3ShortHitProbe:
    def __init__(self, backend: Any, pp_rank: int) -> None:
        self.backend = backend
        self.pp_rank = pp_rank
        self.min_pages = int(os.getenv("SGLANG_W19_L3_PROBE_MIN_PAGES", "16"))
        self.max_per_s = float(os.getenv("SGLANG_W19_L3_PROBE_MAX_PER_S", "2"))
        self._probe = getattr(getattr(backend, "store", None), "batch_probe_key", None)
        self._side = [
            n for n in list(getattr(backend, "registered_pools", {}) or {})
            if str(getattr(n, "value", n)).lower() not in ("kv", "poolname.kv")
        ]
        self._q: "queue.Queue" = queue.Queue(maxsize=64)
        self._tokens = self.max_per_s
        self._t_tok = time.monotonic()
        self.st = dict(sub=0, drop=0, rate=0, done=0, err=0)
        self.ok = (
            self._probe is not None
            and getattr(backend, "unified_suffixes", None) is None
            and not getattr(backend, "is_mla_backend", False)
        )
        if self.ok:
            threading.Thread(target=self._run, name="w19-l3probe", daemon=True).start()
        logger.info("[w19-l3probe] pp=%d enabled=%s min_pages=%d max_per_s=%.1f side=%s",
                    pp_rank, self.ok, self.min_pages, self.max_per_s, [str(n) for n in self._side])

    def maybe_submit(self, rid: str, pages: List[str], hit_pages: int) -> None:
        if not self.ok or len(pages) < self.min_pages or hit_pages >= 0.9 * len(pages):
            return
        now = time.monotonic()
        self._tokens = min(self.max_per_s, self._tokens + (now - self._t_tok) * self.max_per_s)
        self._t_tok = now
        if self._tokens < 1.0:
            self.st["rate"] += 1
            return
        self._tokens -= 1.0
        try:
            self._q.put_nowait((rid, list(pages), int(hit_pages)))
            self.st["sub"] += 1
        except queue.Full:
            self.st["drop"] += 1

    def _probe_keys(self, keys: List[str]) -> List[int]:
        out: List[int] = []
        for i in range(0, len(keys), 8192):
            out.extend(int(r == 1) for r in self._probe(keys[i : i + 8192]))
        return out

    def _side_found(self, pages: List[str]) -> tuple:
        keys: List[str] = []
        for name in self._side:
            try:
                ck, _ = self.backend._get_hybrid_page_component_keys(pages, _T(name))
                keys.extend(self.backend._tag_keys(ck))
            except Exception:
                pass
        if not keys:
            return 0, 0
        return sum(self._probe_keys(keys)), len(keys)

    def _run(self) -> None:
        while True:
            rid, pages, hit = self._q.get()
            try:
                t0 = time.perf_counter()
                sfx = self.backend.mha_suffix
                if isinstance(sfx, list):
                    sfx = sfx[0]
                keys = [f"{k}_{sfx}_k" for k in self.backend._tag_keys(pages)]
                pres = self._probe_keys(keys)
                n = len(pres)
                first_miss = next((i for i, p in enumerate(pres) if not p), n)
                runs = sum(1 for i, p in enumerate(pres) if p and (i == 0 or not pres[i - 1]))
                tail = sum(pres[first_miss:])
                last_kv = max((i for i, p in enumerate(pres) if p), default=-1)
                sl = self._side_found(pages[-1:])
                sk = self._side_found([pages[last_kv]]) if last_kv >= 0 else (0, 0)
                self.st["done"] += 1
                logger.info(
                    "[w19-l3probe] pp=%d rid=%s pages=%d hit=%d kv_present=%d/%d first_miss=%d "
                    "runs=%d tail_present=%d last_kv=%d side_last=%d/%d side_lastkv=%d/%d ms=%.1f "
                    "sub=%d drop=%d rate=%d err=%d",
                    self.pp_rank, rid, n, hit, sum(pres), n, first_miss, runs, tail, last_kv,
                    sl[0], sl[1], sk[0], sk[1], (time.perf_counter() - t0) * 1e3,
                    self.st["sub"], self.st["drop"], self.st["rate"], self.st["err"])
            except Exception as e:  # never kill the thread
                self.st["err"] += 1
                if self.st["err"] <= 5:
                    logger.warning("[w19-l3probe] error: %r", e)
