"""PP prefill schedule replay (SGLANG_PP_REPLAY_SCHEDULE=1).

Under pipeline parallelism every stage runs get_new_batch_prefill on its own
copy of the queue and radix tree, and the copies agree because every stage
makes the same tree mutations in the same order. Under shortest-prefill-first
most of that host time is the ranking match (a radix walk per waiting request
per pass), which sits on the critical path of stages 1..pp-1 between the
blocking receive of the requests and the launch of their micro-batch.

With the flag on:
- Stage 0 ranks as before, but its ranking matches only the requests that were
  never matched; it sends its queue order (a permutation of its pre-rank queue)
  plus the admitted (rid, prefix_len, extend_end) to stage 1 on a dedicated
  gloo tag. Stage k forwards it to stage k+1.
- Stage k>0 does the same fresh matches (same requests, same order), adopts
  stage 0's order instead of sorting, then admits as usual (the adder still
  allocates its own KV) and checks its admitted batch against stage 0's.
- The ranking match is not read-only (radix splits, LRU clock, SWA LRU), so
  the periodic refresh of the waiting requests' matches (the mw2 throttle: queue
  head every pass, the rest every SGLANG_SPF_MATCH_REFRESH_PASSES) moves to the
  end of each loop iteration on every stage. All stages mutate their trees at
  the same points in the same order, so they stay mirrored. On stages > 0 the
  refresh lands in the idle wait before the next blocking request receive.

SGLANG_PP_REPLAY_STRICT=1 (default) raises on a mismatch; 0 logs it.
SGLANG_PP_SCHED_TIMING=1 (also without the replay flag) logs host time spent in
get_new_batch_prefill / the refresh per stage every 30 s.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

# Dedicated gloo tag for the decision messages (verdicts use tag 1).
PP_REPLAY_TAG = 0x5250


def _env_on(name: str, default: str = "0") -> bool:
    return (os.environ.get(name, default) or default).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class PPScheduleReplay:
    def __init__(
        self, sched: "Scheduler", replay: bool, timing: bool, ex: bool = False
    ):
        from sglang.srt.runtime_context import get_parallel

        self.replay = replay
        self.timing = timing
        # SGLANG_PP_EXECUTOR_MODE (w11, pp_executor.py): no radix mutation at
        # ranking time on any stage; new arrivals get their first match in
        # end_of_iteration (after launch), like the throttled refresh.
        self.ex = ex
        self.strict = _env_on("SGLANG_PP_REPLAY_STRICT", "1")
        self.is_first = sched.pp_group.is_first_rank
        self.is_last = sched.pp_group.is_last_rank
        self.pp_rank = get_parallel().pp_rank
        self._decision: Optional[Dict[str, Any]] = None
        self._perm: Optional[List[int]] = None
        self._reached_rank = False
        self._seq = 0
        # Executor mode: results stage 0 had processed when it scheduled (carried
        # as "done"), and a decision a stage k>0 received before its processing.
        self.done = 0
        self._early: Optional[Dict[str, Any]] = None
        # stats
        self.n_pass = 0
        self.n_checked = 0
        self.n_mismatch = 0
        self.t_sched = 0.0
        self.t_refresh = 0.0
        self.n_sched = 0
        self.n_refresh = 0
        self.t_wait = 0.0
        self._last_log = time.monotonic()
        if replay:
            sched.policy._pp_replay_active = True
        # w15 hit-wait: stage 0 decides, the decision carries its wait set.
        self._hit_wait = getattr(getattr(sched, "tree_cache", None), "_hit_wait", None)
        if replay and self._hit_wait is not None:
            self._hit_wait.replay_ok = True
        if ex:
            sched.policy._pp_ex_active = True
        logger.info(
            "PP schedule replay: replay=%s timing=%s strict=%s pp_rank=%d",
            replay,
            timing,
            self.strict,
            self.pp_rank,
        )

    # ---------------------------------------------------------------- setup
    @staticmethod
    def maybe_create(sched: "Scheduler") -> Optional["PPScheduleReplay"]:
        replay = _env_on("SGLANG_PP_REPLAY_SCHEDULE")
        timing = _env_on("SGLANG_PP_SCHED_TIMING")
        if not (replay or timing):
            return None
        if replay:
            reason = PPScheduleReplay._unsupported(sched)
            if reason:
                logger.warning("SGLANG_PP_REPLAY_SCHEDULE ignored: %s", reason)
                replay = False
        if not (replay or timing):
            return None
        return PPScheduleReplay(sched, replay, timing)

    @staticmethod
    def _unsupported(sched: "Scheduler") -> Optional[str]:
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.managers.schedule_policy import CacheAwarePolicy

        if get_parallel().pp_size <= 1:
            return "pp_size == 1"
        policy = sched.policy
        if policy.policy != CacheAwarePolicy.SHORTEST_PREFILL_FIRST:
            return f"schedule policy {policy.policy} (only shortest-prefill-first)"
        if policy.shortest_prefill_load_scaling is not None:
            return "shortest-prefill load scaling is on"
        if getattr(sched, "prefill_delayer", None):
            return "prefill delayer is on"
        if getattr(sched, "dllm_config", None) is not None:
            return "dllm"
        if get_parallel().attn_dp_enabled:
            return "attention DP"
        return None

    # ------------------------------------------------------------ messaging
    def _send(self, sched: "Scheduler", decision: Dict[str, Any]) -> None:
        if self.is_last:
            return
        works = sched._pp_send_pyobj_to_next_stage(
            [decision], async_send=True, tag=PP_REPLAY_TAG
        )
        # Join this iteration's request-send works (_pp_send_reqs_to_next_stage
        # folds _pp_verdict_send_work into send_req_work), so the decision is
        # committed with them, lazily under SGLANG_PP_LAZY_SEND_COMMIT. Gloo keeps
        # per-tag FIFO order and P2PWork holds the payload.
        sched._pp_verdict_send_work += works

    def _recv(self, sched: "Scheduler") -> Dict[str, Any]:
        t0 = time.perf_counter()
        (decision,) = sched._pp_recv_pyobj_from_prev_stage(tag=PP_REPLAY_TAG)
        self.t_wait += time.perf_counter() - t0
        return decision

    def recv_early(self, sched: "Scheduler") -> Dict[str, Any]:
        """Stage k>0, executor mode: take this iteration's decision before result
        processing (it says how many results to process) and forward it at once."""
        d = self._recv(sched)
        self._send(sched, d)
        self._early = d
        return d

    # ------------------------------------------------------------ hooks
    def before_schedule(self, sched: "Scheduler") -> None:
        self._t0 = time.perf_counter()
        if not self.replay:
            return
        self._reached_rank = False
        self._perm = None
        if self.is_first:
            self._decision = None
            if self._hit_wait is not None:
                self._hit_wait.begin_pass()
            return
        if self._early is not None:
            d, self._early = self._early, None
        else:
            d = self._recv(sched)
            # Forward at once: the next stage needs it before its own scheduling.
            self._send(sched, d)
        self._decision = d
        if self._hit_wait is not None:
            self._hit_wait.set_remote(d.get("pw"))

    def calc_priority(self, sched: "Scheduler", waiting, **kwargs):
        """Called in place of policy.calc_priority when replay is on."""
        self._reached_rank = True
        policy = sched.policy
        pre = list(waiting)
        if self.is_first:
            order = policy.calc_priority(pre, **kwargs)
            pos = {id(r): i for i, r in enumerate(pre)}
            self._perm = [pos[id(r)] for r in order]
            return order
        d = self._decision
        if d.get("perm") is None or d.get("qlen") != len(pre):
            self._mismatch(
                sched,
                f"stage 0 {'did not rank' if d.get('perm') is None else 'ranked a queue of ' + str(d.get('qlen'))}"
                f" but this stage ranks a queue of {len(pre)}",
            )
            # Fall back to a local ranking (only reached with strict off).
            return policy.calc_priority(pre, **kwargs)
        # Same tree mutations as stage 0's ranking: match the never-matched
        # (executor mode: none at ranking time; they run post-launch).
        if not self.ex:
            policy.pp_replay_match(pre, fresh_only=True)
        return [pre[i] for i in d["perm"]]

    def after_schedule(self, sched: "Scheduler", batch) -> None:
        if self.replay:
            adm = (
                [(r.rid, r.prefix_len, r.extend_end) for r in batch.reqs]
                if batch is not None
                else []
            )
            if self.is_first:
                self._seq += 1
                self._send(
                    sched,
                    {
                        "seq": self._seq,
                        "fct": sched.forward_ct,
                        "perm": self._perm,
                        "qlen": len(self._perm) if self._perm is not None else -1,
                        "adm": adm,
                        "done": self.done,
                        # w15 hit-wait: rids stage 0 kept waiting this pass.
                        "pw": (
                            list(self._hit_wait.pass_waits)
                            if self._hit_wait is not None
                            else None
                        ),
                    },
                )
            else:
                d = self._decision
                self.n_checked += 1
                if (d.get("perm") is not None) != self._reached_rank:
                    self._mismatch(
                        sched,
                        f"stage 0 ranked={d.get('perm') is not None}, "
                        f"this stage ranked={self._reached_rank}",
                    )
                elif d["adm"] != adm:
                    theirs, mine = d["adm"], adm
                    k = next(
                        (
                            i
                            for i in range(max(len(theirs), len(mine)))
                            if i >= len(theirs) or i >= len(mine) or theirs[i] != mine[i]
                        ),
                        0,
                    )
                    t = theirs[k] if k < len(theirs) else None
                    m = mine[k] if k < len(mine) else None
                    self._mismatch(
                        sched,
                        f"admitted batch differs at index {k}: first differing "
                        f"(rid, prefix_len, extend_end) stage0={t} here={m}; "
                        f"batch sizes stage0={len(theirs)} here={len(mine)}",
                    )
            self.n_pass += 1
        if self.timing:
            self.t_sched += time.perf_counter() - self._t0
            self.n_sched += 1
            self._maybe_log()

    def end_of_iteration(self, sched: "Scheduler") -> None:
        """Every stage, every loop iteration, after the iteration's sends."""
        if not self.replay:
            if self.timing:
                self._maybe_log()
            return
        t0 = time.perf_counter()
        sched.policy.pp_replay_match(list(sched.waiting_queue), fresh_only=False)
        if self.timing:
            self.t_refresh += time.perf_counter() - t0
            self.n_refresh += 1
            self._maybe_log()

    # ------------------------------------------------------------ misc
    def _mismatch(self, sched: "Scheduler", msg: str) -> None:
        self.n_mismatch += 1
        d = self._decision or {}
        full = (
            f"PP schedule replay MISMATCH #{self.n_mismatch} on pp_rank {self.pp_rank}: "
            f"stage-0 decision seq={d.get('seq')} stage-0 forward_ct={d.get('fct')} | "
            f"local pass={self.n_pass + 1} local forward_ct={sched.forward_ct} | {msg}"
        )
        if self.n_mismatch <= 20 or self.strict:
            logger.error(full)
        if self.strict:
            raise RuntimeError(full)

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last_log < 30.0:
            return
        self._last_log = now
        ns, nr = max(1, self.n_sched), max(1, self.n_refresh)
        logger.info(
            "[pp-sched] pp_rank=%d replay=%d passes=%d checked=%d mismatches=%d "
            "sched_ms=%.3f (n=%d) refresh_ms=%.3f (n=%d) decision_wait_ms=%.3f",
            self.pp_rank,
            int(self.replay),
            self.n_pass,
            self.n_checked,
            self.n_mismatch,
            1e3 * self.t_sched / ns,
            self.n_sched,
            1e3 * self.t_refresh / nr,
            self.n_refresh,
            1e3 * self.t_wait / ns,
        )
        self.t_sched = self.t_refresh = self.t_wait = 0.0
        self.n_sched = self.n_refresh = 0
