"""Bounded admission wait for in-flight L3 (storage) prefetches (w15).

Enabled by SGLANG_HICACHE_HIT_WAIT=1 with --hicache-storage-prefetch-policy
best_effort. Default off.

Why: under best_effort a request is admitted at its first admission poll and
its storage prefetch is terminated there. On a hybrid (SWA) model the prefetch
is all-or-nothing, so a transfer cut short is discarded whole, and a request
polled before its L3 lookup returned is admitted with no L3 hit at all. In
8929 these two cases cost ~0.6 hit points (root-ins whose prefix was in L3).

What: while a request's prefetch is live (lookup pending, or a known hit still
transferring), the admission poll returns "not ready" so the request stays
queued and the scheduler admits others. The wait is bounded per request:
    budget = min(MAX_S, BASE_S + PER_KI_S * hit_tokens / 1024)
(hit_tokens = 0 while the lookup is pending). Once the budget is spent the
poll falls back to best_effort (terminate, keep what landed).

The policy is length-blind: it reads only cache state (lookup pending, hit
size, requested L3 span) and wall time, never output length.

w21 (hw2): minimum worth-waiting span, SGLANG_HICACHE_HIT_WAIT_MIN_TOKENS.
In E2E 8956 81% of admitted requests were held (~180 ms each), almost all of
them a host-resident prefix plus a short new tail whose L3 lookup was still
pending (it then found nothing). SPF ranks such a request ahead of the
continuing chunked request, so shortest_prefill_chunk_limit reserved chunk room
for it; held, it was not admitted, and the chunk ran short (PP0 avg 3.0K
tokens/batch vs 4.06K). A request now waits only while the L3 span it could
still gain (the known hit once the lookup returned, else the requested span)
is >= MIN_TOKENS. Its prefill work is then >= MIN_TOKENS too, so with
MIN_TOKENS >= chunked-prefill-size a held request never fits the chunk-limit
reservation (charge > budget - page) and never makes the chunk run short.
Below the threshold the poll is best_effort as before (terminate, keep what
landed). 8956: requests with a requested span >= 8192 held 99.8% of the L3
tokens loaded after a hold, and were 8.6% of the requests (vs 81% held).

Pipeline parallel: the budget is wall-clock, so only the scheduling stage
(PP0) decides. Under SGLANG_PP_EXECUTOR_MODE (or SGLANG_PP_REPLAY_SCHEDULE)
stage 0 sends the rids it kept waiting in this pass inside its schedule
decision, and stages k>0 wait on exactly that set (pp_schedule_replay.py).
Under the stock PP loop (no replay) the wait stays off, since stages would
decide on different clocks.

Knobs:
  SGLANG_HICACHE_HIT_WAIT          1 = on (default 0)
  SGLANG_HICACHE_HIT_WAIT_BASE_S   wait for a pending lookup / fixed part (2.0)
  SGLANG_HICACHE_HIT_WAIT_PER_KI_S extra seconds per 1024 hit tokens (0.03)
  SGLANG_HICACHE_HIT_WAIT_MAX_S    hard cap per request (30)
  SGLANG_HICACHE_HIT_WAIT_MIN_TOKENS  wait only if the L3 span still to gain is
                                   >= this (0 = always, the w15 behavior)
  SGLANG_HICACHE_HIT_WAIT_LOG_S    stats log period (60)
"""

from __future__ import annotations

import logging
import os
import time
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

_MAX_TRACKED = 65536


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def enabled_by_env() -> bool:
    return (os.environ.get("SGLANG_HICACHE_HIT_WAIT", "0") or "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class HitWait:
    def __init__(self, pp_rank: int, pp_size: int) -> None:
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.base_s = _env_float("SGLANG_HICACHE_HIT_WAIT_BASE_S", 2.0)
        self.per_ki_s = _env_float("SGLANG_HICACHE_HIT_WAIT_PER_KI_S", 0.03)
        self.max_s = _env_float("SGLANG_HICACHE_HIT_WAIT_MAX_S", 30.0)
        self.log_s = _env_float("SGLANG_HICACHE_HIT_WAIT_LOG_S", 60.0)
        self.min_tokens = int(_env_float("SGLANG_HICACHE_HIT_WAIT_MIN_TOKENS", 0.0))
        # PP>1 needs a replayed decision; PPScheduleReplay sets this.
        self.replay_ok = pp_size <= 1
        self._warned = False
        # Stage 0: rid -> first blocked poll time.
        self._first: dict[str, float] = {}
        # Stage 0: rids kept waiting in the current schedule pass.
        self.pass_waits: list[str] = []
        # Stage k>0: rids stage 0 kept waiting in the mirrored pass.
        self.remote_waits: Optional[frozenset] = None
        # Stats (stage 0).
        self.n_wait_polls = 0
        self.n_released_done = 0
        self.n_expired = 0
        self.n_remote_waits = 0
        self.n_small = 0
        self.wait_s_sum = 0.0
        self._last_log = time.monotonic()
        logger.info(
            "HiCache hit-wait on: pp_rank=%d pp_size=%d base=%.2fs per_ki=%.3fs max=%.1fs min_tokens=%d",
            pp_rank,
            pp_size,
            self.base_s,
            self.per_ki_s,
            self.max_s,
            self.min_tokens,
        )

    # ------------------------------------------------------------ PP replay
    def begin_pass(self) -> None:
        self.pass_waits = []

    def set_remote(self, rids: Optional[Iterable[str]]) -> None:
        self.remote_waits = frozenset(rids) if rids is not None else None

    def active(self) -> bool:
        if self.replay_ok:
            return True
        if not self._warned:
            self._warned = True
            logger.warning(
                "SGLANG_HICACHE_HIT_WAIT ignored: pp_size=%d without executor/"
                "replay scheduling (stages would decide on different clocks)",
                self.pp_size,
            )
        return False

    # ------------------------------------------------------------ decisions
    def remote_says_wait(self, rid: str) -> bool:
        """Stage k>0: wait iff stage 0 waited on rid in this pass."""
        if self.pp_rank == 0 or self.remote_waits is None:
            return False
        if rid in self.remote_waits:
            self.n_remote_waits += 1
            return True
        return False

    def should_wait(
        self,
        rid: str,
        hit_tokens: int,
        now: Optional[float] = None,
        gain_tokens: Optional[int] = None,
    ) -> bool:
        """Stage 0: called for a live, unterminated prefetch at an admission poll.
        gain_tokens: the L3 span the request can still gain (known hit, else the
        requested span); below min_tokens it does not wait (w21)."""
        if now is None:
            now = time.monotonic()
        if self.min_tokens > 0 and gain_tokens is not None and gain_tokens < self.min_tokens:
            self.n_small += 1
            t0 = self._first.pop(rid, None)
            if t0 is not None:
                # Waited while the lookup was pending; the hit came back small.
                self.n_released_done += 1
                self.wait_s_sum += now - t0
            self._maybe_log(now)
            return False
        t0 = self._first.get(rid)
        if t0 is None:
            if len(self._first) >= _MAX_TRACKED:
                self._first.pop(next(iter(self._first)))
            t0 = self._first[rid] = now
        budget = min(self.max_s, self.base_s + self.per_ki_s * max(0, hit_tokens) / 1024.0)
        if now - t0 < budget:
            self.n_wait_polls += 1
            self.pass_waits.append(rid)
            self._maybe_log(now)
            return True
        self.n_expired += 1
        self.wait_s_sum += now - t0
        self._first.pop(rid, None)
        self._maybe_log(now)
        return False

    def release(self, rid: str, now: Optional[float] = None) -> Optional[float]:
        """Stage 0: the prefetch finished (or left) while the request waited.
        Returns the waited seconds, or None if it never waited."""
        t0 = self._first.pop(rid, None)
        if t0 is None:
            return None
        waited = (now if now is not None else time.monotonic()) - t0
        self.n_released_done += 1
        self.wait_s_sum += waited
        return waited

    def _maybe_log(self, now: float) -> None:
        if now - self._last_log < self.log_s:
            return
        self._last_log = now
        n = self.n_released_done + self.n_expired
        logger.info(
            "[hit-wait] pp_rank=%d wait_polls=%d released_done=%d expired=%d "
            "mean_wait=%.2fs tracked=%d remote_waits=%d small_skip=%d",
            self.pp_rank,
            self.n_wait_polls,
            self.n_released_done,
            self.n_expired,
            self.wait_s_sum / n if n else 0.0,
            len(self._first),
            self.n_remote_waits,
            self.n_small,
        )
