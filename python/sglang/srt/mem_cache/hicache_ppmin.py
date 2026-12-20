"""PP-min storage drain counts (non-blocking PP drain).

Stock PP behaviour: PP1+ drain exactly PP0's ready counts of the storage
control queues (prefetch_hit, ack_prefetch, ack_backup, host_mem_release,
extra releases) and block in Queue.get() until their own items arrive. A
downstream rank whose Mooncake puts/loads ack later than PP0's (PP3 carries
the draft sidecars) therefore stalls the pipeline on its own L3 latency.

With SGLANG_HICACHE_PP_MIN_DRAIN=1 every rank publishes, per queue, its
cumulative arrivals  arr_r = drained_total + qsize_r  into a small shared
memory table (all PP ranks of one prefill server share a host). arr_r only
grows, so any (stale) value PP0 reads is a lower bound of what rank r holds.
PP0 drains n = min_r(arr_r) - drained_total (clipped at 0, never more than its
own qsize) and the existing _pp_sync hands that n to every rank, so the
drained counts stay rank-agreed and no rank ever blocks in get().
Until every rank has stamped its slot PP0 keeps the stock count.

Diagnostics only change: [ppmin] line every 30 s. acc: drain order/semantics
unchanged (same rank-agreed counts, items only consumed later).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

_MAGIC = 0x5050_4D49_4E31  # "PPMIN1"
_K = 16  # queue slots


def enabled() -> bool:
    return os.environ.get("SGLANG_HICACHE_PP_MIN_DRAIN", "0") == "1"


class _PPMin:
    def __init__(self, cache) -> None:
        from multiprocessing import shared_memory

        self.pp_rank = int(cache.pp_rank)
        self.pp_size = int(cache.pp_size)
        tp = int(getattr(cache, "tp_rank", 0) or 0)
        self.name = "sglppmin_%d_%d" % (os.getppid(), tp)
        size = self.pp_size * (2 + _K) * 8
        self.shm = None
        if self.pp_rank == 0:
            try:
                old = shared_memory.SharedMemory(name=self.name)
                old.close(); old.unlink()
            except Exception:
                pass
            self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=size)
            mv = self.shm.buf.cast("q")
            for j in range(self.pp_size * (2 + _K)):
                mv[j] = 0
        self.tab = None
        self.drained = [0] * _K
        self.st = dict(steps=0, clamp=0, clamp_tok=0, legacy=0, n_sum=0, n_local=0, pub=0, attach_try=0)
        self.t_log = time.monotonic()
        self._bind()
        logger.info("[ppmin] pp%d enabled shm=%s pp_size=%d", self.pp_rank, self.name, self.pp_size)

    def _bind(self) -> None:
        if self.tab is not None:
            return
        if self.shm is None:
            from multiprocessing import shared_memory
            self.st["attach_try"] += 1
            try:
                self.shm = shared_memory.SharedMemory(name=self.name)
            except Exception:
                return
        self.tab = self.shm.buf.cast("q")  # row r: [magic, step, arr_0..arr_K-1]

    def note_drained(self, counts: Sequence[Optional[int]]) -> None:
        for i, n in enumerate(counts[:_K]):
            if n:
                self.drained[i] += int(n)

    def adjust(self, local: Sequence[int]) -> tuple:
        """local: this rank's qsizes. Returns the counts to feed the PP sync."""
        self._bind()
        self.st["steps"] += 1
        k = min(len(local), _K)
        W = 2 + _K
        if self.tab is not None:
            base = self.pp_rank * W
            for i in range(k):
                self.tab[base + 2 + i] = self.drained[i] + int(local[i])
            self.tab[base + 1] = self.st["steps"]
            self.tab[base] = _MAGIC
            self.st["pub"] += 1
        if self.pp_rank != 0:
            self._maybe_log(None)
            return tuple(local)
        out = list(local)
        if self.tab is None or any(int(self.tab[r * W]) != _MAGIC for r in range(self.pp_size)):
            self.st["legacy"] += 1
            self._maybe_log(out)
            return tuple(out)
        for i in range(k):
            arr = min(int(self.tab[r * W + 2 + i]) for r in range(1, self.pp_size))
            n = max(0, min(int(local[i]), arr - self.drained[i]))
            if n < local[i]:
                self.st["clamp"] += 1
                self.st["clamp_tok"] += int(local[i]) - n
            self.st["n_local"] += int(local[i])
            self.st["n_sum"] += n
            out[i] = n
        self._maybe_log(out)
        return tuple(out)

    def _maybe_log(self, out) -> None:
        now = time.monotonic()
        if now - self.t_log < 30.0:
            return
        self.t_log = now
        s = self.st
        logger.info(
            "[ppmin] pp%d steps=%d pub=%d legacy=%d clamp=%d clamp_items=%d drained_items=%d local_items=%d "
            "drained=%s attach_try=%d",
            self.pp_rank, s["steps"], s["pub"], s["legacy"], s["clamp"], s["clamp_tok"], s["n_sum"],
            s["n_local"], self.drained[:6], s["attach_try"])


def get(cache) -> Optional[_PPMin]:
    st = getattr(cache, "_ppmin", False)
    if st is False:
        st = None
        try:
            if enabled() and int(getattr(cache, "pp_size", 1)) > 1:
                st = _PPMin(cache)
        except Exception as e:  # never break the scheduler
            logger.warning("[ppmin] disabled: %r", e)
            st = None
        cache._ppmin = st
    return st
