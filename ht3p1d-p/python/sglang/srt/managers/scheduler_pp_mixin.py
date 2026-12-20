from __future__ import annotations

import collections
import logging
import os
import sys
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch
import torch.distributed

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.utils import (
    poll_and_all_reduce_attn_cp_tp_group,
    poll_pp_consensus_and_all_reduce,
    pp_sync_polls,
    pp_sync_window,
)
from sglang.srt.distributed.communication_op import attn_cp_tp_broadcast_pyobj
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.parallel_state import P2PWork
from sglang.srt.environ import PPEarlySendLinkerLevel, envs
from sglang.srt.layers.attention.linear.utils import pp_spec_stable_rows_enabled
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.io_struct import PPAdmitPlanDiagReq, PPAdmitPlanReq
from sglang.srt.managers.overlap_utils import RelayPayload
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
from sglang.srt.managers.utils import (
    GenerationBatchResult,
    allocate_distinct_stream,
    get_logprob_dict_from_result,
    get_logprob_from_pp_outputs,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.managers import pp_bubble_diag, pp_ce_push, pp_decouple
from sglang.srt.managers.pp_decouple import PPRecvInbox, PPSendWindow, PPSendWindows
from sglang.srt.mem_cache.allocator.forward_safe_free import arm_forward_safe_frees
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_BUILD_BATCH,
    SCHEDULER_STAGE_DISAGG_BOOKKEEPING,
    SCHEDULER_STAGE_LAUNCH_BATCH,
    SCHEDULER_STAGE_PD_CONSENSUS,
    SCHEDULER_STAGE_PP_COMM_WAIT,
    SCHEDULER_STAGE_PP_OUTPUT_WAIT,
    SCHEDULER_STAGE_PP_RECV_PROXY,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import get_disagg, get_parallel, get_spec
from sglang.srt.sampling.sampling_observer_pp import (
    add_auxiliary_output_to_pp_tensors,
    pop_auxiliary_output_from_pp_tensors,
)
from sglang.srt.utils import DynamicGradMode, point_to_point_pyobj
from sglang.srt.utils.common import async_d2h, is_npu

_is_npu = is_npu()
# K31PF_PP_RECSTREAM (prefill-k PFKG357.24, ported from ym1203g): record received proxy tensors on the forward
# stream before the forward reads them. Default off.
_K31PF_PP_RECSTREAM = os.environ.get("K31PF_PP_RECSTREAM", "0") == "1"

# Victim-L3 rev13 (prefill): the eviction tick once per launched microbatch.
_K31_L3_WALK = (
    os.environ.get("SGLANG_K31_VICTIM_L3", "0") == "1"
    and os.environ.get("SGLANG_K31_VICTIM_L3_REV", "") == "13"
)
logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.observability.forward_pass_metrics import FpmTiming


def _pp_can_skip_output_comm(batch: ScheduleBatch) -> bool:
    """Check if output send/recv can be skipped for this batch."""
    return (
        envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.get()
        and batch is not None
        and batch.forward_mode == ForwardMode.EXTEND
        and len(batch.reqs) == 1
        and not batch.contains_last_prefill_chunk
        and not batch.return_logprob
    )


def _pp_snapshot_forward_batch(batch: ScheduleBatch) -> Optional[ScheduleBatch]:
    if batch.spec_algorithm.is_none():
        return None
    fwd_batch = batch.copy()
    fwd_batch.req_pool_indices = batch.req_pool_indices.clone()
    return fwd_batch


def _pp_exchange_outputs_before_forward(
    cur_batch: Optional[ScheduleBatch],
    spec_relay: bool,
    is_last_rank: bool,
    async_batch_depth: int,
) -> bool:
    """Extend microbatches launch first: they need nothing from the relay, and
    exchanging first caps every stage at (pp_size - 1) / pp_size. A verify round
    must exchange first or the ring deadlocks on its tree rebuild."""
    if async_batch_depth > 0:
        return True
    if not spec_relay or is_last_rank or cur_batch is None:
        return False
    return not (cur_batch.forward_mode.is_extend() or cur_batch.is_extend_in_batch)


class PPDiverged(RuntimeError):
    """A PP stage's state differs from PP0's where every stage must have the same."""


def pp_admit_diag() -> Optional["PPAdmitDiag"]:
    """SGLANG_PP_ADMIT_DIAG=1: a PP prefill stage's Mamba books (a diagnostic, never scored); None when off."""
    return PPAdmitDiag() if os.environ.get("SGLANG_PP_ADMIT_DIAG", "0") == "1" else None


class PPAdmitDiag:
    """One PP prefill stage's Mamba slot books under the admission relay, so a PPDiverged names its cause.

    ``parts(sched)``: named ints at one point of a pass. The identity with what ``_pp_admit_caps`` compares:
        mamba = free + hold + tree_ev + tier_ev
    free: the allocator's free list; hold: its forward-safe held frees (FreeHold.n, counted in available_size);
    tree_ev: the native tree's evictable states (``mamba_evictable_size()`` minus tier_ev); tier_ev: the Atrium
    P tier's evictable states (install_reclaim adds them to ``mamba_evictable_size``). Read-only parts: group (the
    open alloc group's unused slots), takeable / available (the allocator's), tree_prot (the native tree's locked
    states), tier_states / tier_pinned / tier_held (all the tier's states, those of landed pinned entries, those
    held out of the tree), detached (tree_cache.detached_mamba_slots: kv_detached states, kv_fork slots and
    tier_held), tracks (Atrium TrackHolds end-state slots), held_disagg (disagg_held_mamba), req_state / req_pp /
    req_fork (state, ping-pong and fork slots of the waiting, inflight, running and chunked requests), size, and
    other = size - free - hold - group - tree_ev - tree_prot - tier_states - tracks - held_disagg - req_state
    - req_pp - (detached - tier_held): 0 when every owner is named.

    ``n``: Mamba slots moved since the last cut, by (kind, call site): "+" handed out by the allocator's alloc,
    "-" given to its free (or _free_now from outside it); "tree.<m>" / "tier.<m>": the change the outermost call
    of that tree or tier method made to tree_ev / tier_ev. PP0 cuts at its admission's entry and sends parts and
    counts in its word; a stage 1..n-1 cuts at the same point of the same pass and keeps the last 32 in ``ring``."""

    PARTS = ("free", "hold", "tree_ev", "tier_ev", "group", "takeable", "available", "tree_prot", "tier_states",
             "tier_pinned", "tier_held", "detached", "tracks", "held_disagg", "req_state", "req_pp", "req_fork",
             "size", "other")
    TREE = ("match_prefix", "insert", "cache_finished_req", "cache_unfinished_req", "inc_lock_ref", "dec_lock_ref",
            "evict", "_evict")
    TIER = ("pass_", "replay", "sync", "pin", "unpin", "take")

    def __init__(self):
        self.n = collections.Counter()
        self.ring = deque(maxlen=32)
        self.sites: Dict[tuple, str] = {}
        self.al = self.tree = self.tier = self.agent = None
        self.pending = None
        self.depth = {"tree": 0, "tier": 0}

    def _site(self, kind: str, k: int) -> None:
        f = sys._getframe(2)  # (the caller of the wrapper)
        g = f.f_back
        self.n[(kind, f.f_code, f.f_lineno, None if g is None else g.f_code)] += k

    def _name(self, key: tuple) -> str:
        s = self.sites.get(key)
        if s is None:
            kind, code, line, up = key
            s = self.sites[key] = "%s %s:%d %s<%s" % (
                kind, os.path.basename(code.co_filename), line, code.co_name, "-" if up is None else up.co_name)
        return s

    def _wrap_allocator(self, al) -> None:
        alloc, free, free_now = al.alloc, al.free, al._free_now
        own = type(al).alloc.__code__.co_filename
        site = self._site

        def counted_alloc(need_size):
            out = alloc(need_size)
            if out is not None and need_size > 0:
                site("+", need_size)
            return out

        def counted_free(free_index):
            if free_index.numel():
                site("-", free_index.numel())
            return free(free_index)

        def counted_free_now(*free_index):
            if sys._getframe(1).f_code.co_filename != own:  # (the allocator's own: group give-back, hold -> free)
                site("-", sum(x.numel() for x in free_index))
            return free_now(*free_index)

        al.alloc, al.free, al._free_now = counted_alloc, counted_free, counted_free_now

    def _wrap_delta(self, obj, names, what: str, measure) -> None:
        depth, n, sites = self.depth, self.n, self.sites

        def wrap(name, fn):
            def counted(*a, **kw):
                if depth[what]:
                    return fn(*a, **kw)
                before = measure()
                depth[what] += 1
                try:
                    return fn(*a, **kw)
                finally:
                    depth[what] -= 1
                    d = measure() - before
                    if d:
                        f = sys._getframe(1)
                        n[(f"{what}.{name}", f.f_code, f.f_lineno, None if f.f_back is None else f.f_back.f_code)] += d

            return counted

        for name in names:
            fn = getattr(obj, name, None)
            if callable(fn):
                setattr(obj, name, wrap(name, fn))

    def _tier_ev(self) -> int:
        return 0 if self.tier is None else self.tier.evictable()[1]

    def _tree_ev(self) -> int:
        return self.tree.mamba_evictable_size() - self._tier_ev()

    def bind(self, sched) -> None:
        """Wrap the allocator, the tree and (once Atrium made it) the P tier's methods: counting starts here."""
        if self.al is None:
            self.al = sched.req_to_token_pool.mamba_allocator
            self._wrap_allocator(self.al)
        if self.tree is None and sched.tree_cache.supports_mamba():
            self.tree = sched.tree_cache
            self._wrap_delta(self.tree, self.TREE, "tree", self._tree_ev)
        if self.agent is None:
            mod = sys.modules.get("atrium.adapters.sglang.prefill")
            self.agent = None if mod is None else getattr(mod, "_AGENT", None)
        if self.tier is None and self.agent is not None and getattr(self.agent, "tier", None) is not None:
            self.tier = self.agent.tier
            self._wrap_delta(self.tier, self.TIER, "tier", self._tier_ev)

    def parts(self, sched) -> Tuple[int, ...]:
        self.bind(sched)
        al, tier = self.al, self.tier
        free, hold, group = len(al.free_slots), 0 if al.hold is None else al.hold.n, al._group_left()
        tier_ev = self._tier_ev()
        tree_ev = 0 if self.tree is None else self._tree_ev()
        tree_prot = 0 if self.tree is None else self.tree.mamba_protected_size()
        tier_states = tier_pinned = tier_held = 0
        if tier is not None:
            tier_states, tier_held = tier.nstates, tier.held[1]
            tier_pinned = sum(len(e.states) for i, e in tier.order.items() if tier.pinned[i])
        tracks = getattr(getattr(self.agent, "tracks", None), "nslots", 0)
        detached = getattr(sched.tree_cache, "detached_mamba_slots", 0)
        reqs = {}
        batches = [getattr(sched, a, None) for a in ("running_batch", "last_batch", "cur_batch")]
        batches += list(getattr(sched, "mbs", None) or ()) + list(getattr(sched, "running_mbs", None) or ())
        for q in [sched.waiting_queue, getattr(sched, "disagg_prefill_inflight_queue", ()), [sched.chunked_req]] + [
            b.reqs for b in batches if b is not None
        ]:
            for r in q:
                if r is not None:
                    reqs[id(r)] = r
        held_disagg = req_state = req_pp = req_fork = 0
        for r in reqs.values():
            held_disagg += len(getattr(r, "disagg_held_mamba", None) or ())
            req_fork += getattr(r, "kv_fork", None) is not None
            kv = r.kv
            req_state += getattr(kv, "mamba_pool_idx", None) is not None
            if getattr(kv, "mamba_ping_pong_track_buffer", None) is not None:
                req_pp += sum(not e for e in getattr(kv, "mamba_ping_pong_empty", None) or ())
        size = al.size
        other = size - free - hold - group - tree_ev - tree_prot - tier_states - tracks - held_disagg - req_state
        other -= req_pp + detached - tier_held
        return (free, hold, tree_ev, tier_ev, group, al.takeable_size(), al.available_size(), tree_prot,
                tier_states, tier_pinned, tier_held, detached, tracks, held_disagg, req_state, req_pp, req_fork,
                size, other)

    def counts(self, take_all: bool) -> Dict[str, int]:
        out = {self._name(k): v for k, v in self.n.items() if v}
        if take_all:
            self.n.clear()
        return out

    def mark(self, sched) -> None:
        """PP0 at its admission's entry: this pass's parts and counts, sent only if its word reaches a stage's check."""
        self.pending = (self.parts(sched), dict(self.n))

    def take_pending(self) -> Optional[tuple]:
        """PP0, its word carries the mark: the counts it sends leave its books (later moves stay for the next)."""
        if self.pending is None:
            return None
        (parts, raw), self.pending = self.pending, None
        out = {}
        for k, v in raw.items():
            if v:
                out[self._name(k)] = v
                self.n[k] -= v
                if not self.n[k]:
                    del self.n[k]
        return parts, out

    def cut(self, sched, seq: int, pp0: tuple) -> None:
        """Stage 1..n-1 at its admission's entry of pass ``seq``; ``pp0``: PP0's (parts, counts) of that pass."""
        self.ring.append((seq, pp0[0], self.parts(sched), pp0[1], self.counts(True)))

    def report(self, sched, at: str, seq: int, pp0_parts: Optional[tuple]) -> None:
        """Before a PPDiverged: the parts here and on PP0, then the ring, passes whose counts differ first."""
        rank = get_parallel().pp_rank
        here = self.parts(sched)
        if pp0_parts is not None:
            logger.error(
                "PPDIAG PP rank %d pass %d at %s: Mamba parts here/PP0 (delta): %s", rank, seq, at,
                ", ".join(f"{k} {h}/{c} ({h - c:+d})" if h != c else f"{k} {h}"
                          for k, h, c in zip(self.PARTS, here, pp0_parts)))
        rows = []
        for s, p0, p, c0, c in self.ring:
            dc = {k: (c.get(k, 0), c0.get(k, 0)) for k in sorted(set(c) | set(c0)) if c.get(k, 0) != c0.get(k, 0)}
            dp = [f"{k} {h - q:+d}" for k, h, q in zip(self.PARTS, p, p0) if h != q]
            t, t0 = self._totals(c), self._totals(c0)
            dt = [f"{k} {t.get(k, 0)}/{t0.get(k, 0)}" for k in sorted(set(t) | set(t0)) if t.get(k, 0) != t0.get(k, 0)]
            rows.append((not dt, not dc, s, dt, dc, dp, c))
        rows.sort(key=lambda r: r[:3])
        logger.error(
            "PPDIAG PP rank %d ring: %d passes; first those whose totals per kind differ from PP0's, then those whose "
            "counts per site differ (PP0 and the stages build a batch on different paths)", rank, len(rows))
        for _, same, s, dt, dc, dp, c in rows:
            logger.error(
                "PPDIAG PP rank %d pass %d: totals here/PP0 %s; counts %s; parts delta at entry %s", rank, s,
                ", ".join(dt) or "same",
                "same as PP0 " + (", ".join(f"{k}={v}" for k, v in sorted(c.items())) or "(none)")
                if same else ", ".join(f"{k} here {h} PP0 {q} ({h - q:+d})" for k, (h, q) in dc.items()),
                ", ".join(dp) or "none")

    @staticmethod
    def _totals(c: Dict[str, int]) -> Dict[str, int]:
        """Counts summed per kind ("+", "-", "tree.<m>", "tier.<m>")."""
        out = collections.Counter()
        for k, v in c.items():
            out[k.split(" ", 1)[0]] += v
        return {k: v for k, v in out.items() if v}


class _PPNameVote:
    """PP0's vote (0/1) to name an inflight request, reduced as a poll (MIN over ranks)."""

    __slots__ = ("vote",)

    def __init__(self, vote: int):
        self.vote = vote

    def poll_pp_consensus(self) -> int:
        return self.vote


@dataclass
class PPBatchMetadata:
    can_run_cuda_graph: bool
    # PP+spec: forward-time snapshot of the microbatch (ScheduleBatch.copy()).
    # The live mb object can be merged/filtered in place before its relayed
    # result arrives, so relayed tensors must be applied against the
    # composition that actually ran the forward.
    fwd_batch: Optional[ScheduleBatch] = None
    verify_out_cache_loc: Optional[torch.Tensor] = None
    # Rank-local; never sent over the wire.
    fpm_timing: Optional[FpmTiming] = None
    # SGLANG_PP_PD_LOCAL_RESULT: decided at launch, identically on every stage. The mb
    # skips the output ring; an earlier stage waits on forward_event before using it.
    pd_local_result: bool = False
    forward_event: Optional[torch.Event] = None


class SchedulerPPMixin:
    # Gated PP+spec relay flow. Class-level default so schedulers that never
    # ran init_pp_loop_state (plain TP, unit-test doubles) read False;
    # init_pp_loop_state overwrites it per instance.
    _pp_spec_relay: bool = False
    # Scheduler.__init__ sets it under SGLANG_HICACHE_WB_EVICT_RELAXED_FENCE.
    _hicache_fence_controller = None
    _pp_pd_local_result_enabled: bool = False
    # True while an earlier stage processes a local-result placeholder: no aux.
    _pp_pd_local_placeholder: bool = False
    # SGLANG_PP_DECOUPLE_HOST; the PD prefill loop replaces both when it is on.
    pp_send_windows: PPSendWindows = PPSendWindows()
    _pp_dict_inbox: Optional[PPRecvInbox] = None
    # PP PD prefill admission relay (_pp_admit_init): PP0 records each pass's admission
    # (_pp_admit_rec); stages 1..n-1 build their batch from it (_pp_admit_replaying).
    _pp_admit_rec: bool = False
    _pp_admit_replaying: bool = False
    _pp_admit_cur: Optional[PPAdmitPlanReq] = None
    _pp_admit_word: Optional[PPAdmitPlanReq] = None
    _pp_admit_cap0: Optional[Tuple[int, int, int]] = None
    # SGLANG_PP_ADMIT_DIAG=1 (pp_admit_diag): this stage's Mamba books; None when off.
    _pp_diag: Optional[PPAdmitDiag] = None
    _pp_late_recv: bool = False
    # SGLANG_PP_CHECK_PROXY_BATCH: proxy messages carry their batch's identity.
    _pp_check_proxy_batch: bool = False
    # SGLANG_PP_CE_PUSH: the ring endpoints, and the input slot the last forward read (released after the
    # stage's own push of that batch, which may read the slot in place).
    _pp_ce: Optional[pp_ce_push.PPCEPush] = None
    _pp_ce_in_use: Optional[Tuple[int, int]] = None
    # SGLANG_PP_LAUNCH_CREDIT: the bound in force (0: none), and the micro-batches the first stage launched or the
    # last stage finished, counted whenever the credit word exists so a bound switched on later starts aligned.
    _pp_launch_credit: int = 0
    _pp_credit_count: int = 0
    # SGLANG_PP_SEND_POOL: the stage's send pool (AttnBankPool) the model runner allocated before the KV plan.
    _pp_send_pool = None

    @DynamicGradMode()
    def event_loop_pp(self: Scheduler):
        """
        A scheduler loop for pipeline parallelism.
        Notes:
        1. Each stage runs in the same order and is notified by the previous stage.
        2. We use async send but sync recv to avoid desynchronization while minimizing the communication overhead.
        3. We can use async batch depth to buffer the outputs in the last stage for to allow overlapping the GPU computation and CPU processing and avoid last PP rank staggler.

        Unified Schedule:
        ====================================================================
        Stage P
        recv ith req from previous stage
        recv ith proxy from previous stage
        run ith batch
        recv prev (i+1)% mb_size th outputs
        process batch result of prev (i+1)% mb_size th batch (can be run in parallel with the curr batch GPU computation)
        send ith req to next stage
        send ith proxy to next stage
        send current stage's outputs to next stage(can be stashed and delayed to send later)

        the above order can be optimized and reordered to minimize communication-related CPU stall and overhead bubbles.

        ====================================================================
        """
        self.init_pp_loop_state()
        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                next_first_rank_mb_id = (
                    mb_id + get_parallel().pp_size
                ) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size
                with torch.profiler.record_function("recv_requests"):
                    recv_reqs = self.ingest_requests()
                if not self.pp_group.is_last_rank:
                    self._pp_commit_comm_work(self.send_req_work)
                    with torch.profiler.record_function("send_reqs_to_next_stage"):
                        self.send_req_work = self._pp_send_reqs_to_next_stage(
                            recv_reqs
                        )
                with torch.profiler.record_function("get_next_batch_to_run"):
                    plan = self.get_next_batch_to_run(
                        running_batch=self.running_batch, last_batch=self.last_batch
                    )
                    self.running_batch = plan.running_batch
                    self.mbs[mb_id] = plan.batch_to_run
                self.running_mbs[mb_id] = self.running_batch
                cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                self.cur_batch_for_debug = cur_batch
                if cur_batch:
                    server_is_idle = False
                    pp_proxy_tensors = self._pp_recv_proxy_tensors()
                next_pp_outputs = None
                next_batch_result = None
                d2h_event = None
                exchange_outputs_before_forward = _pp_exchange_outputs_before_forward(
                    cur_batch=cur_batch,
                    spec_relay=self._pp_spec_relay,
                    is_last_rank=self.pp_group.is_last_rank,
                    async_batch_depth=get_parallel().pp_async_batch_depth,
                )
                if exchange_outputs_before_forward:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                self._pp_commit_proxy_send_work()
                if cur_batch:
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        cur_batch,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )
                if not exchange_outputs_before_forward:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                if self.mbs[next_mb_id] is not None:
                    d2h_event.synchronize()
                    process_target = self.mbs[next_mb_id]
                    next_md = self.mb_metadata[next_mb_id]
                    if next_md is not None and next_md.fwd_batch is not None:
                        # PP+spec: process against the forward-time snapshot;
                        # the live mb may have been recomposed since launch.
                        process_target = next_md.fwd_batch
                    with torch.profiler.record_function("process_batch_result"):
                        self._pp_process_batch_result(
                            process_target,
                            next_batch_result,
                        )
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]
                if not self.pp_group.is_last_rank:
                    if cur_batch:
                        self._pp_send_proxy_to_next_stage(result)

                self.pp_outputs = next_pp_outputs

            # When the server is idle, self-check and re-init some states
            if server_is_idle:
                self._sched_idled = True
                self.on_idle()

    @DynamicGradMode()
    def event_loop_pp_disagg_prefill(self: Scheduler):
        """
        This is the prefill server event loop for pipeline parallelism.

        Notes:
        1. Following the same rules as the event_loop_pp.
        2. Adds extra steps for KV transfer process: bootstrap + release.

        Prefill Server Schedule:
        ====================================================================
        Stage P
        recv ith req from previous stage
        pop bootstrapped reqs (PPConsensusStore + pp_sync polls)
        recv ith transferred req from previous stage
        recv ith proxy from previous stage
        run ith batch
        recv prev (i+1) % mb_size th release req from previous stage
        local consensus on release req
        recv prev (i+1) % mb_size th outputs
        process batch result of prev (i+1)% mb_size th batch (can be run in parallel with the curr batch GPU computation)
        send ith req to next stage
        send ith transferred req to next stage
        send ith proxy to next stage
        send current stage's outputs to next stage (can be stashed and delayed to send later)

        the above order can be optimized and reordered to minimize communication-related CPU stall and overhead bubbles.
        ====================================================================

        Release Requests still use the two-pass PP consensus. Bootstrap uses
        PPConsensusStore instead of the legacy two-round RID sync.

        """
        self.init_pp_loop_state()

        # PD additional state initialization
        tmbs = [None] * self.pp_loop_size
        transferred_rids: List[str] = []
        release_rids: Optional[List[str]] = None
        send_transfer_work = []
        send_release_work = []
        # tmbs stays None under the relay, so the two-pass ring below never sends.
        release_relay = envs.SGLANG_PP_PD_PREFILL_RELEASE_RELAY.get()
        if release_relay or pp_sync_window() > 1:
            logger.info(
                "PP PD prefill: release relayed from PP0 in one pass: %s "
                "(SGLANG_PP_PD_PREFILL_RELEASE_RELAY); relay window %d rounds "
                "(SGLANG_PP_SYNC_WINDOW).",
                release_relay,
                pp_sync_window(),
            )
        early_send = self._pp_pd_init_ready_at_admit(release_relay=release_relay)
        if early_send:
            self.disagg_prefill_early_sent_rids = set()
            self.disagg_prefill_early_send_pending = deque()
            self.disagg_prefill_early_send_stats = {"early": 0, "deferred": 0}
            self._pp_early_send_when_ready = envs.SGLANG_PP_PD_EARLY_SEND_WHEN_READY.get()
            self._pp_early_send_hold_loaded = (
                self.enable_unified_cache_external_linker
                and envs.SGLANG_PP_PD_EARLY_SEND_EXTERNAL_LINKER.get()
                < PPEarlySendLinkerLevel.LANDED
            )
            logger.info(
                "PP PD prefill: each stage sends a request's last KV chunk when its "
                "own forward of it completes; the last stage sends the first-token "
                "metadata (SGLANG_PP_PD_PREFILL_EARLY_SEND)."
            )
        self._pp_pd_init_local_release(
            early_send=early_send, release_relay=release_relay
        )
        self._wd_init(release_relay=release_relay)
        if self._wd_on:
            # A load is judged PP-wide (_wd_judge), so loaded requests early-send too.
            self._pp_early_send_hold_loaded = False
        self._pp_pd_send_on_arrival = (
            release_relay
            and get_disagg().disaggregation_decode_allocation_policy
            == "prefill_complete"
            # The consensus insert must hold its dedup frees while a stage sends.
            and hasattr(self.tree_cache, "defer_device_frees")
        )
        fence_reads = self._pp_fence_init()
        # An external linker whose loads write allocated slots off-stream: frees held until safe, no load fence.
        fsf = arm_forward_safe_frees(self)
        decoupled = self._pp_maybe_init_decouple()
        self._pp_check_proxy_batch = envs.SGLANG_PP_CHECK_PROXY_BATCH.get()
        admit_out = self._pp_admit_init()
        self._pp_admit_require(release_relay)
        overlap_input_wait = (
            decoupled and early_send and not self.pp_group.is_first_rank
        )
        windows = self.pp_send_windows
        digest_every = self._pp_state_digest_interval()
        batch_log = pp_decouple.PPBatchLog() if digest_every else None
        epoch = 0

        diag = self.pp_bubble_diag
        if _K31_L3_WALK:
            # Victim-L3 rev13: the engage vote spans every stage, so it runs here, before
            # any stage waits on a peer's send.
            self.tree_cache.k31_l3_walk_engage_now()
        evict_stamps = self._pp_prefill_evict_ahead_init()
        # SGLANG_PP_PREFILL_EVICT_AHEAD_AT=ingest (voted with the other words): the mark
        # pass runs at the loop top instead of after the launch.
        evict_at_top = evict_stamps and self.tree_cache.evict_ahead_at_loop_top()
        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                next_first_rank_mb_id = (
                    mb_id + get_parallel().pp_size
                ) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size

                next_pp_outputs = None
                next_release_rids = None
                d2h_event = None
                next_batch_result = None

                if diag is not None:
                    diag.maybe_log()
                    diag.phase("ingest")
                if self._pp_host_lead_file is not None:
                    self._pp_reread_host_lead_max()
                if self._pp_host_lead_max:
                    # First, so the requests and bootstraps that land meanwhile join this batch.
                    self._pp_bound_host_lead()
                    if early_send:
                        self._pp_pd_flush_early_sends()
                if evict_at_top:
                    # Before the first stage waits for its launch credit and the others
                    # for their relay input, so the eviction falls in that wait. Every
                    # stage reaches this point after the same previous pass (its result,
                    # releases and sends done), so the pool sizes and the tree agree.
                    self.tree_cache.evict_ahead_loop_top()
                if self._pp_launch_credit and self.pp_group.is_first_rank:
                    # Before ingest too, so what lands while it waits joins this batch.
                    self._pp_wait_launch_credit(early_send)
                if overlap_input_wait:
                    self._pp_overlap_input_wait(pp_decouple.relay_inbox())
                recv_reqs = self.ingest_requests()

                if not self.pp_group.is_last_rank:
                    self._pp_commit_comm_work(self.send_req_work, window=windows.req)

                if diag is not None:
                    diag.phase("bootstrap")
                self.process_bootstrapped_queue()

                if not release_relay:
                    transferred_rids = self._pp_pd_get_prefill_transferred_ids()
                    self._pp_commit_comm_work(
                        send_transfer_work, window=windows.transfer
                    )
                    tmbs[mb_id] = transferred_rids

                # The pipeline loop builds its own batch instead of calling
                # get_next_batch_to_run, so label the same work here.
                if diag is not None:
                    diag.phase("build")
                with self.scheduler_stage_metrics.record(SCHEDULER_STAGE_BUILD_BATCH):
                    self.process_prefill_chunk(
                        last_batch=self.last_batch, running_batch=self.running_batch
                    )
                    self._process_hicache_events()
                    if diag is not None:
                        diag.phase("admit")
                        diag.begin_pass(len(self.waiting_queue))
                    if evict_stamps:
                        self.tree_cache.evict_site_enter("admit")
                        admit_t0 = time.perf_counter()
                        try:
                            prefill_plan = self.get_new_batch_prefill(self.running_batch)
                        finally:
                            self.tree_cache.evict_site_exit(
                                time.perf_counter() - admit_t0
                            )
                    else:
                        prefill_plan = self.get_new_batch_prefill(self.running_batch)
                    batch = prefill_plan.batch_to_run
                    if admit_out is not None:
                        self._pp_admit_emit(admit_out)
                    if self._pp_ready_at_admit:
                        self._pp_pd_note_admitted(batch)
                    if diag is not None:
                        diag.end_pass((batch.extend_num_tokens or 0) if batch else 0)
                        diag.phase("build")
                    self.running_batch = prefill_plan.running_batch
                    batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)
                self.mbs[mb_id] = batch
                self.running_mbs[mb_id] = self.running_batch
                if batch_log is not None:
                    batch_log.add(batch)

                cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                self.cur_batch_for_debug = cur_batch
                if diag is not None:
                    diag.phase("launch")
                if cur_batch:
                    server_is_idle = False
                    if overlap_input_wait:
                        self._pp_overlap_input_wait(self._pp_dict_inbox)
                    pp_proxy_tensors = self._pp_recv_proxy_tensors()
                    if self._pp_check_proxy_batch:
                        self._pp_assert_proxy_batch(pp_proxy_tensors, cur_batch)

                if get_parallel().pp_async_batch_depth > 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                self._pp_commit_proxy_send_work()
                if cur_batch:
                    if self.enable_staging:
                        self.maybe_prefetch_staging_for_batch(cur_batch)
                    if fsf is not None:
                        fsf.begin_launch()
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        cur_batch,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )
                    if fsf is not None:
                        fsf.launched(cur_batch.reqs, self.launch_event)
                    if fence_reads:
                        # SGLANG_PP_PD_FENCE_TRANSFER_READS: the forward-end event every later
                        # KV read of these rows waits for (before the early send takes it).
                        self._pp_fence_stamp(cur_batch, self.launch_event)
                    if _K31_L3_WALK:
                        # Same microbatch on every stage: the tree and host pools are
                        # rank-identical here, so each stage evicts the same nodes.
                        self.tree_cache.k31_l3_walk_tick()
                    if early_send:
                        self._pp_pd_early_send_last_chunks(
                            cur_batch, result, self.launch_event
                        )
                if early_send:
                    self._pp_pd_flush_early_sends()
                if diag is not None:
                    diag.phase("output")
                if get_parallel().pp_async_batch_depth == 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                send_release_work, release_rids = (
                    self._pp_pd_send_consensus_release_ids(
                        tmbs, next_first_rank_mb_id, release_rids, transferred_rids
                    )
                )

                if tmbs[next_mb_id] is not None:
                    next_release_rids = self._pp_recv_pyobj_from_prev_stage()
                self._pp_commit_comm_work(send_release_work, window=windows.release)
                if evict_stamps:
                    # SGLANG_PP_PREFILL_EVICT_AHEAD: the next admission's device eviction,
                    # here, while this pass's forward runs, at the same point on every
                    # stage. The tree, pools and waiting queue are the same on every
                    # stage at this point (the batches above are), so is the eviction.
                    # With SGLANG_PP_PREFILL_EVICT_AHEAD_AT=ingest the eviction runs at
                    # the loop top instead; this call keeps the counters and stats line.
                    self.tree_cache.evict_ahead_pass(
                        self.waiting_queue, self.chunked_req, cur_batch is not None
                    )
                # post-process the coming microbatch
                if self.mbs[next_mb_id] is not None:
                    with self.scheduler_stage_metrics.record(
                        SCHEDULER_STAGE_PP_OUTPUT_WAIT
                    ), pp_bubble_diag.wait("d2h"):
                        d2h_event.synchronize()
                    if self._wd_on:
                        # Its forward passed every layer wait: its loads are judged
                        # here at the latest, before anything of them is sent.
                        self._wd_judge(self.mbs[next_mb_id].forward_iter)
                    if early_send:
                        # This result must find its early sends made and ended. Forwards
                        # before the one just launched are done by now or nearly, and
                        # that one is queued, so waiting on them leaves the GPU busy.
                        # Decoupled, the host runs ahead of its GPU: wait only for this
                        # mb's own forward; the per-iteration flush sends the rest.
                        self._pp_pd_flush_early_sends(
                            self.mbs[next_mb_id].forward_iter
                            if decoupled
                            else max(
                                self.mbs[next_mb_id].forward_iter, self.forward_ct - 1
                            )
                        )
                        self._pp_pd_settle_early_sends(self.mbs[next_mb_id])
                    next_md = self.mb_metadata[next_mb_id]
                    self._pp_pd_local_placeholder = (
                        next_md is not None
                        and next_md.pd_local_result
                        and not self.pp_group.is_last_rank
                    )
                    self._pp_process_batch_result(
                        self.mbs[next_mb_id],
                        next_batch_result,
                    )
                    self._pp_pd_local_placeholder = False
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]

                if diag is not None:
                    diag.phase("release")
                if release_relay:
                    polls, named = self._pp_pd_relay_prefill_release_polls()
                    self.process_disagg_prefill_inflight_queue(pp_consensus_polls=polls)
                    if self._wd_on:
                        self._wd_requeue_voided(named)
                    if self._pp_pd_send_on_arrival:
                        self.send_parked_on_arrival()
                    if named:
                        # After the consensus, which concludes what it can first.
                        self._pp_pd_release_named(named)
                    if self._pp_se_store is not None and not self.pp_group.is_first_rank:
                        self._pp_pd_publish_ended()
                elif tmbs[next_mb_id] is not None:
                    self.process_disagg_prefill_inflight_queue(next_release_rids)
                if diag is not None:
                    diag.phase("send")
                if not self.pp_group.is_last_rank:
                    if admit_out:
                        recv_reqs = recv_reqs + admit_out
                        admit_out.clear()
                    if self._wd_on:
                        recv_reqs = self._wd_relay_out(recv_reqs)
                    self.send_req_work = self._pp_send_reqs_to_next_stage(recv_reqs)
                    if not release_relay:
                        send_transfer_work = self._pp_send_pyobj_to_next_stage(
                            transferred_rids, async_send=True
                        )
                    if cur_batch:
                        self._pp_send_proxy_to_next_stage(result)
                elif cur_batch:
                    self._pp_ce_release_input()
                if cur_batch:
                    self._pp_count_launch_credit()
                if cur_batch and self._pp_host_lead_max:
                    self._pp_launch_events.append(self._pp_handoff_event())

                self.pp_outputs = next_pp_outputs
                release_rids = next_release_rids

                self.running_batch.batch_is_full = False
                if digest_every:
                    epoch += 1
                    if epoch % digest_every == 0:
                        self._pp_log_state_digest(epoch, batch_log)

            # When the server is idle, self-check and re-init some states
            if server_is_idle:
                if diag is not None:
                    diag.phase("idle")
                self._sched_idled = True
                if len(self.disagg_prefill_inflight_queue) == 0:
                    self.on_idle()

    @DynamicGradMode()
    def event_loop_pp_disagg_decode(self: Scheduler):
        self.init_pp_loop_state()

        # PD additional state initialization
        rmbs = [None] * self.pp_loop_size
        pmbs = [None] * self.pp_loop_size
        tmbs = [None] * self.pp_loop_size
        consensus_retract_rids: Optional[List[str]] = None
        consensus_prealloc_rids: Optional[List[str]] = None
        release_rids: Optional[List[str]] = None  # consensus transferred rids
        send_retract_work = []
        send_prealloc_work = []
        send_transfer_work = []
        send_consensus_retract_work = []
        send_consensus_prealloc_work = []
        send_release_work = []

        while True:
            server_is_idle = True
            for mb_id in range(self.pp_loop_size):
                self.running_batch = self.running_mbs[mb_id]
                self.last_batch = self.last_mbs[mb_id]
                next_first_rank_mb_id = (
                    mb_id + get_parallel().pp_size
                ) % self.pp_loop_size
                next_mb_id = (mb_id + 1) % self.pp_loop_size

                next_pp_outputs = None
                next_consensus_retract_rids = None
                next_consensus_prealloc_rids = None
                next_release_rids = None
                d2h_event = None
                next_batch_result = None

                recv_reqs = self.ingest_requests()

                if not self.pp_group.is_last_rank:
                    self._pp_commit_comm_work(self.send_req_work)

                # reaching consensus through PP ranks
                retract_rids = self._pp_pd_get_retract_ids(mb_id)
                rmbs[mb_id] = retract_rids
                self._pp_commit_comm_work(send_retract_work)

                prealloc_rids = self._pp_pd_get_prealloc_ids()
                pmbs[mb_id] = prealloc_rids
                self._pp_commit_comm_work(send_prealloc_work)

                transferred_rids = self._pp_pd_get_decode_transferred_ids()
                tmbs[mb_id] = transferred_rids
                self._pp_commit_comm_work(send_transfer_work)

                # get batch to run and proxy tensors if needed
                plan = self.get_next_disagg_decode_batch_to_run(
                    running_batch=self.running_batch
                )
                self.running_batch = plan.running_batch
                batch = plan.batch_to_run
                self.mbs[mb_id] = batch
                self.running_mbs[mb_id] = self.running_batch

                cur_batch: Optional[ScheduleBatch] = self.mbs[mb_id]
                self.cur_batch_for_debug = cur_batch
                if cur_batch:
                    server_is_idle = False
                    pp_proxy_tensors = None
                    if not cur_batch.forward_mode.is_prebuilt():
                        pp_proxy_tensors = self._pp_recv_proxy_tensors()

                # early send output if possible
                if get_parallel().pp_async_batch_depth > 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )
                self._pp_commit_proxy_send_work()

                if cur_batch:
                    result, self.launch_event = self._pp_launch_batch(
                        mb_id,
                        cur_batch,
                        pp_proxy_tensors,
                        self.mb_metadata,
                        self.last_rank_comm_queue,
                    )

                if get_parallel().pp_async_batch_depth == 0:
                    next_pp_outputs, next_batch_result, d2h_event = (
                        self._pp_commit_send_output_work_and_preprocess_output_tensors(
                            next_first_rank_mb_id,
                            next_mb_id,
                        )
                    )

                # reach consensus on last rank and send to PP=0
                # otherwise, just pass along previous consensus
                send_consensus_retract_work, consensus_retract_rids = (
                    self._pp_pd_send_consensus_bootstrapped_ids(
                        rmbs,
                        next_first_rank_mb_id,
                        consensus_retract_rids,
                        retract_rids,
                    )
                )

                send_consensus_prealloc_work, consensus_prealloc_rids = (
                    self._pp_pd_send_consensus_bootstrapped_ids(
                        pmbs,
                        next_first_rank_mb_id,
                        consensus_prealloc_rids,
                        prealloc_rids,
                    )
                )

                send_release_work, release_rids = (
                    self._pp_pd_send_consensus_release_ids(
                        tmbs, next_first_rank_mb_id, release_rids, transferred_rids
                    )
                )

                if get_disagg().disaggregation_decode_enable_offload_kvcache:
                    self.decode_offload_manager.check_offload_progress()

                if rmbs[next_mb_id] is not None:
                    next_consensus_retract_rids = self._pp_recv_pyobj_from_prev_stage()
                    next_consensus_retract_rids = self.process_retract_queue(
                        next_consensus_retract_rids
                    )
                self._pp_commit_comm_work(send_consensus_retract_work)

                if pmbs[next_mb_id] is not None:
                    next_consensus_prealloc_rids = self._pp_recv_pyobj_from_prev_stage()
                    next_consensus_prealloc_rids = self.process_prealloc_queue(
                        next_consensus_prealloc_rids
                    )
                self._pp_commit_comm_work(send_consensus_prealloc_work)

                if tmbs[next_mb_id] is not None:
                    next_release_rids = self._pp_recv_pyobj_from_prev_stage()
                    next_release_rids = self.process_decode_transfer_queue(
                        next_release_rids
                    )
                self._pp_commit_comm_work(send_release_work)

                # post-process the coming microbatch
                if self.mbs[next_mb_id] is not None:
                    if not self.mbs[next_mb_id].forward_mode.is_prebuilt():
                        d2h_event.synchronize()
                        self._pp_process_batch_result(
                            self.mbs[next_mb_id],
                            next_batch_result,
                        )
                    self.last_mbs[next_mb_id] = self.mbs[next_mb_id]

                if not self.pp_group.is_last_rank:
                    self.send_req_work = self._pp_send_reqs_to_next_stage(recv_reqs)
                    send_retract_work = self._pp_send_pyobj_to_next_stage(
                        retract_rids, async_send=True
                    )
                    send_prealloc_work = self._pp_send_pyobj_to_next_stage(
                        prealloc_rids, async_send=True
                    )
                    send_transfer_work = self._pp_send_pyobj_to_next_stage(
                        transferred_rids, async_send=True
                    )
                    if cur_batch and not cur_batch.forward_mode.is_prebuilt():
                        self._pp_send_proxy_to_next_stage(result)

                self.pp_outputs = next_pp_outputs
                release_rids = next_release_rids
                consensus_retract_rids = next_consensus_retract_rids
                consensus_prealloc_rids = next_consensus_prealloc_rids

                self.running_batch.batch_is_full = False

            # When the server is idle, self-check and re-init some states
            queue_size = (
                len(self.waiting_queue)
                + len(self.disagg_decode_transfer_queue.queue)
                + len(self.disagg_decode_prealloc_queue.queue)
            )
            if get_disagg().disaggregation_decode_enable_offload_kvcache:
                queue_size += len(self.decode_offload_manager.ongoing_offload)

            if server_is_idle:
                self._sched_idled = True
                if queue_size == 0:
                    self.on_idle()

    def init_pp_loop_state(self: Scheduler):
        self.pp_loop_size: int = (
            get_parallel().pp_size + get_parallel().pp_async_batch_depth
        )
        self.mbs = [None] * self.pp_loop_size
        self.last_mbs = [None] * self.pp_loop_size
        self.running_mbs = [
            ScheduleBatch(reqs=[], batch_is_full=False)
            for _ in range(self.pp_loop_size)
        ]
        self.mb_metadata: List[Optional[PPBatchMetadata]] = [None] * self.pp_loop_size
        self.pp_outputs: Optional[PPProxyTensors] = None
        self.last_rank_comm_queue: deque[Tuple[torch.Event, PPProxyTensors]] = deque()
        self._pp_spec_relay = (
            pp_spec_stable_rows_enabled()
            and get_parallel().pp_size > 1
            and not self.spec_algorithm.is_none()
        )

        self.pp_bubble_diag = pp_bubble_diag.init(
            pp_rank=get_parallel().pp_rank,
            event_factory=self.device_module.Event,
            chunk_budget=self.chunked_prefill_size,
        )
        # Last stage, PD local result: own outputs held until the mb is processed.
        self._pp_local_outputs: Dict[int, Tuple[torch.Event, PPProxyTensors]] = {}
        self._pp_pd_local_result_enabled = (
            envs.SGLANG_PP_PD_LOCAL_RESULT.get()
            and get_disagg().disaggregation_mode == "prefill"
            and get_parallel().pp_size > 1
            and get_disagg().disaggregation_transfer_backend == "mooncake"
            and not _is_npu
            and not self._pp_spec_relay
            # Auxiliary sampling outputs reach the first stage only over the ring.
            and self.tp_worker.model_runner.sampling_observer is None
        )
        if envs.SGLANG_PP_PD_LOCAL_RESULT.get():
            logger.info(
                "PP PD prefill local result (SGLANG_PP_PD_LOCAL_RESULT): %s",
                self._pp_pd_local_result_enabled,
            )

        self.send_req_work = []
        self.send_proxy_work = []
        self.send_output_work = []
        self.send_proxy_requires_forward_fence = False
        self.launch_event = None
        self.pp_proxy_recv_event = None
        self.pp_send_done_event = None
        # With SGLANG_PP_COMM_OVERLAP, PP tensor sends/recvs run on a dedicated
        # stream so async sends do not fence the next forward through the
        # scheduler stream. Otherwise they stay on the current stream.
        self.pp_comm_stream = None
        self.pp_comm_stream_ctx = nullcontext()
        if (
            envs.SGLANG_PP_COMM_OVERLAP.get()
            and torch.cuda.is_available()
            and str(self.device).startswith("cuda")
        ):
            self.pp_comm_stream = allocate_distinct_stream(
                self.device_module,
                (self.schedule_stream, self.forward_stream, self.copy_stream),
            )
            self.pp_comm_stream_ctx = self.device_module.stream(self.pp_comm_stream)
            logger.info(
                "PP tensor communication overlap enabled on a dedicated CUDA stream"
            )

        self._pp_host_lead_max = envs.SGLANG_PP_HOST_LEAD_MAX.get()
        self._pp_launch_events: deque[torch.Event] = deque()
        self._pp_host_lead_file = envs.SGLANG_DEBUG_PP_HOST_LEAD_MAX_FILE.get()
        self._pp_host_lead_read_at = 0.0
        self._pp_tensor_dict_inbox: Dict[
            str, deque[Tuple[Dict[str, torch.Tensor], Optional[torch.Event]]]
        ] = defaultdict(deque)
        self.pp_release_sync_work_list: List[P2PWork] = []
        runner = self.tp_worker.model_runner
        self._pp_send_pool = runner.pp_send_pool
        if self._pp_send_pool is not None:
            logger.info(
                "PP send pool on PP%d: %s; sends %d bytes/token of the model's %d",
                get_parallel().pp_rank,
                self._pp_send_pool.stats(),
                self._pp_send_pool.send_bytes_per_token,
                runner.model.pp_proxy_bytes_per_token(runner.model_config.dtype.itemsize),
            )

    def _pp_maybe_init_decouple(self: Scheduler) -> bool:
        """SGLANG_PP_DECOUPLE_HOST (PD prefill): window the sends and receive the
        host relays of the previous stage on background threads."""
        if not (
            envs.SGLANG_PP_DECOUPLE_HOST.get()
            and get_parallel().pp_size > 1
            # NPU PP2 exchanges outputs with batch_isend_irecv, which receives
            # the metadata itself.
            and not _is_npu
        ):
            return False
        bound, tensor_bound = pp_ce_push.send_windows(self.pp_loop_size)
        self.pp_send_windows = PPSendWindows.create(bound, tensor_bound)
        if (
            pp_ce_push.ring_planned(self.attn_tp_group.world_size)
            and self.pp_comm_stream is not None
        ):
            # Collective over the PP group; must run before the relay receive threads start.
            self._pp_ce = pp_ce_push.setup_ce_push(
                pp_group=self.pp_group,
                device_id=self.device_module.current_device(),
                slots=pp_ce_push.ring_slots(tensor_bound),
                slot_mb=self._pp_ce_slot_mb(),
                credit_k=self._pp_launch_credit_bound(envs.SGLANG_PP_LAUNCH_CREDIT.get()),
            )
            if self._pp_ce is not None:
                self._pp_ce.log_extra = self._pp_mem_stats
                self._pp_launch_credit = self._pp_ce.credit_k
        pp_rank = get_parallel().pp_rank
        # Proxy and output dicts from the previous stage (PP0: outputs from the last);
        # the thread takes their CPU-group part, the loop the device tensors.
        self._pp_dict_inbox = PPRecvInbox(
            recv_one=partial(
                self.pp_group.recv_tensor_dict_host_part,
                src=(self.pp_group.rank_in_group - 1) % self.pp_group.world_size,
                all_gather_group=self.attn_tp_group,
            ),
            depth=bound,
            name=f"pp{pp_rank}-dict-recv",
        )
        if (
            not self.pp_group.is_first_rank
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        ):
            dp_offset = (
                get_parallel().attn_dp_rank
                * get_parallel().attn_cp_size
                * get_parallel().attn_tp_size
            )
            own_rank = pp_rank * get_parallel().tp_size + dp_offset
            # Request relay and two-pass transfer / release rids share this channel.
            pp_decouple.set_relay_inbox(
                PPRecvInbox(
                    recv_one=partial(
                        point_to_point_pyobj,
                        data=[],
                        rank=own_rank,
                        group=self.world_group.cpu_group,
                        src=(pp_rank - 1) * get_parallel().tp_size + dp_offset,
                        dst=own_rank,
                    ),
                    depth=bound,
                    name=f"pp{pp_rank}-relay-recv",
                )
            )
        self._pp_late_recv = (
            envs.SGLANG_PP_DECOUPLE_LATE_RECV.get() and self.pp_comm_stream is not None
        )
        if self.pp_bubble_diag is not None:
            self.pp_bubble_diag.extra_stats = self._pp_decouple_stats
        logger.info(
            "PP PD prefill: stages decoupled (SGLANG_PP_DECOUPLE_HOST); %d send "
            "rounds per channel un-waited, relay window %d, late receive %s.",
            bound,
            pp_sync_window(),
            self._pp_late_recv,
        )
        return True

    def _pp_ce_slot_mb(self: Scheduler) -> List[int]:
        """SGLANG_PP_CE_PUSH_SLOT_MB, or with "auto" one slot per stage sized for the largest proxy its previous
        stage sends at the prefill token budget (stages all-gather their own size; PP0's entry is unused)."""
        runner = self.tp_worker.model_runner
        tokens = pp_ce_push.send_token_budget(self.max_prefill_tokens, self.chunked_prefill_size)
        out_bytes = tokens * runner.model.pp_proxy_bytes_per_token(runner.model_config.dtype.itemsize)
        return pp_ce_push.slot_mb_plan(self.pp_group, out_bytes)

    def _pp_decouple_stats(self: Scheduler) -> dict:
        """Per-interval proof the decoupled path runs: peak un-waited send rounds per
        channel, and inbox pops that found their message already received."""
        inboxes = {"dict": self._pp_dict_inbox, "relay": pp_decouple.relay_inbox()}
        stats = {
            "win_peak": self.pp_send_windows.take_peaks(),
            "inbox_pops_ready": {
                name: inbox.take_counts()
                for name, inbox in inboxes.items()
                if inbox is not None
            },
        }
        if self._pp_ce is not None:
            stats["ce_push"] = self._pp_ce.take_stats()
        stats["mem"] = self._pp_mem_stats()
        return {"decouple": stats}

    def _pp_mem_stats(self: Scheduler) -> dict:
        """Free device memory now, the least since boot (free now less the caching allocator's reserved peak above
        its current reservation), the indexer-logits budget that must fit in it, and the send pool's counters."""
        from sglang.srt.layers.attention.mqa_logits_utils import (
            mqa_logits_static_budget_bytes,
        )

        device = torch.cuda.current_device()
        free, _ = torch.cuda.mem_get_info(device)
        peak_extra = torch.cuda.max_memory_reserved(device) - torch.cuda.memory_reserved(device)
        stats = {
            "free_mib": free >> 20,
            "min_free_mib": (free - peak_extra) >> 20,
            "logits_budget_mib": mqa_logits_static_budget_bytes(device_index=device) >> 20,
        }
        if self._pp_send_pool is not None:
            stats["send_pool"] = self._pp_send_pool.stats()
        return stats

    def _pp_handoff_event(self: Scheduler) -> torch.Event:
        """When this iteration's forward is handed on: its copy-engine push into the next stage's ring
        (which waits for a free slot) if it went that way, else the forward's end."""
        for work in self.send_proxy_work:
            if isinstance(work, pp_ce_push.PushWork):
                return work.work.event
        return self.launch_event

    def _pp_reread_host_lead_max(self: Scheduler) -> None:
        now = time.monotonic()
        if now - self._pp_host_lead_read_at < 5.0:
            return
        self._pp_host_lead_read_at = now
        try:
            with open(self._pp_host_lead_file) as f:
                fields = [int(v) for v in f.read().split()]
        except (OSError, ValueError):
            return
        bound = fields[0] if fields else 0
        if bound != self._pp_host_lead_max:
            logger.info("PP host lead bound %d -> %d (%s)", self._pp_host_lead_max, bound, self._pp_host_lead_file)
            self._pp_host_lead_max = bound
            self._pp_launch_events.clear()
        # An optional second field switches the CE push gate (SGLANG_PP_CE_PUSH_GATED), a third
        # SGLANG_PP_PD_EARLY_SEND_WHEN_READY.
        if len(fields) > 1 and self._pp_ce is not None and fields[1] != self._pp_ce.gated:
            logger.info("PP CE push gate -> %s (%s)", fields[1], self._pp_host_lead_file)
            self._pp_ce.gated = fields[1]
        if len(fields) > 2 and bool(fields[2]) != self._pp_early_send_when_ready:
            logger.info("PP early send when ready -> %s (%s)", bool(fields[2]), self._pp_host_lead_file)
            self._pp_early_send_when_ready = bool(fields[2])
        # A fourth switches the launch credit bound; it needs the credit word set up at boot.
        if len(fields) > 3 and self._pp_ce is not None and self._pp_ce.credit_k:
            bound = self._pp_launch_credit_bound(fields[3])
            if bound != self._pp_launch_credit:
                logger.info("PP launch credit %d -> %d (%s)", self._pp_launch_credit, bound, self._pp_host_lead_file)
                self._pp_launch_credit = bound
        # A fifth switches SGLANG_ATTN_RES_FAST_INHERIT (the K3 attention-residual bank's inherit copy).
        if len(fields) > 4 and bool(fields[4]) != envs.SGLANG_ATTN_RES_FAST_INHERIT.get():
            logger.info("K3 attn-res fast inherit -> %s (%s)", bool(fields[4]), self._pp_host_lead_file)
            envs.SGLANG_ATTN_RES_FAST_INHERIT.set(bool(fields[4]))

    def _pp_bound_host_lead(self: Scheduler) -> None:
        """SGLANG_PP_HOST_LEAD_MAX: wait until fewer than that many of this stage's forwards are not yet
        handed on (_pp_handoff_event). Requests admitted before their forward can run only hold their
        request row and KV longer; a host nothing holds back gets pp_loop_size forwards ahead."""
        events = self._pp_launch_events
        while events and events[0].query():
            events.popleft()
        if len(events) < self._pp_host_lead_max:
            return
        with pp_bubble_diag.wait("host_lead"):
            while len(events) >= self._pp_host_lead_max:
                events.popleft().synchronize()

    @staticmethod
    def _pp_launch_credit_bound(value: int) -> int:
        return get_parallel().pp_size + 1 if value < 0 else value

    def _pp_wait_launch_credit(self: Scheduler, early_send: bool) -> None:
        """SGLANG_PP_LAUNCH_CREDIT (first stage): build the next micro-batch only once fewer than the bound of those
        launched have not finished on the last stage. Early KV sends whose forward ended go out meanwhile."""
        ce = self._pp_ce
        if self._pp_credit_count - ce.credit_seen < self._pp_launch_credit:
            return
        with pp_bubble_diag.wait("launch_credit"):
            ce.credit_wait(
                launched=self._pp_credit_count,
                k=self._pp_launch_credit,
                between=self._pp_pd_flush_early_sends if early_send else None,
            )

    def _pp_prefill_evict_ahead_init(self: Scheduler) -> bool:
        """SGLANG_PP_PREFILL_EVICT_AHEAD=1: device eviction for the next admission at
        a fixed post-launch point of the PD prefill loop (stamps included);
        SGLANG_PP_PREFILL_EVICT_STAMPS=1: the stamps alone. Default off: the loop is
        unchanged. Every stage must set the same words (they shape its tree)."""
        ahead = os.environ.get("SGLANG_PP_PREFILL_EVICT_AHEAD", "0") == "1"
        stamps = os.environ.get("SGLANG_PP_PREFILL_EVICT_STAMPS", "0") == "1"
        if not (ahead or stamps):
            return False
        cache = self.tree_cache
        init = getattr(cache, "init_evict_ahead", None)
        ok = init is not None and getattr(cache, "cache_controller", None) is not None
        vote_min = getattr(cache, "_k31_all_stage_min", None)
        if vote_min is not None:
            # One decision for every stage and rank, taken where no stage waits on a
            # peer's send (the top of the loop, as the victim-L3 engage vote).
            # The words that shape the tree ride the same collective (fixed shape):
            # ahead, the mark, its cap and the loop-top site. MIN and -MAX of each;
            # equal on every rank when min == max, else evict-ahead is off everywhere.
            words_of = getattr(cache, "evict_ahead_words", None)
            w = words_of(ahead) if (ok and words_of is not None) else [0, 0, 0, 0]
            n = len(w)
            vote = torch.tensor([int(ok)] + w + [-x for x in w], dtype=torch.int64)
            vote_min(vote)
            ok = bool(vote[0].item())
            vals = [int(x) for x in vote.tolist()]
            lo, hi = vals[1 : 1 + n], [-x for x in vals[1 + n :]]
            if ok and lo != hi:
                logger.warning(
                    "SGLANG_PP_PREFILL_EVICT_AHEAD/MARK/MARK_MAX_TOKENS words differ across "
                    "ranks (with SGLANG_PP_PREFILL_EVICT_AHEAD_AT; ahead, mark*2**53, "
                    "mark_max_tokens, at_loop_top: min %s max %s): evict-ahead off on every "
                    "rank",
                    lo,
                    hi,
                )
                return False
        if not ok:
            logger.warning(
                "SGLANG_PP_PREFILL_EVICT_AHEAD/STAMPS set but off on every rank: needs "
                "the unified radix cache with HiCache on all ranks (tree cache here %s)",
                type(cache).__name__,
            )
            return False
        return init(
            ahead=ahead,
            chunk_tokens=self.chunked_prefill_size or self.max_prefill_tokens,
        )

    def _pp_count_launch_credit(self: Scheduler) -> None:
        """After a stage launched a micro-batch (and on the last stage released its input slot): the first stage
        counts it; the last stage counts it and stores the count into the first stage's word after the forward."""
        ce = self._pp_ce
        if ce is None or not ce.credit_k:
            return
        if self.pp_group.is_first_rank:
            self._pp_credit_count += 1
        elif self.pp_group.is_last_rank:
            self._pp_credit_count += 1
            ce.credit_return(self.forward_stream, self._pp_credit_count)

    def _pp_overlap_input_wait(self: Scheduler, inbox: Optional[PPRecvInbox]) -> None:
        """While the next input is still upstream, send the early KV chunks whose
        forward finished; this changes no state that scheduling reads."""
        if inbox is not None and not inbox.ready():
            self._pp_pd_flush_early_sends()

    def _pp_state_digest_interval(self: Scheduler) -> int:
        """SGLANG_DEBUG_PP_STATE_DIGEST_EVERY, or 0 where it cannot be computed."""
        every = envs.SGLANG_DEBUG_PP_STATE_DIGEST_EVERY.get()
        # Attention TP / CP ranks hold the same state; one line per stage and DP rank.
        if (
            not every
            or get_parallel().attn_tp_rank != 0
            or get_parallel().attn_cp_rank != 0
        ):
            return 0
        from sglang.srt.mem_cache.radix_cache import RadixCache
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        if not isinstance(self.tree_cache, (RadixCache, UnifiedRadixCache)):
            logger.warning(
                "SGLANG_DEBUG_PP_STATE_DIGEST_EVERY needs a radix tree cache, not %s.",
                type(self.tree_cache).__name__,
            )
            return 0
        return every

    def _pp_log_state_digest(
        self: Scheduler, epoch: int, batch_log: pp_decouple.PPBatchLog
    ) -> None:
        sizes, tensors = pp_decouple.collect_pp_state(
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
            tree_cache=self.tree_cache,
        )
        live_reqs = [
            req for batch in self.mbs if batch is not None for req in batch.reqs
        ]
        live_reqs += [req for batch in self.running_mbs for req in batch.reqs]
        live_reqs += self.disagg_prefill_inflight_queue
        if self.chunked_req is not None:
            live_reqs.append(self.chunked_req)
        parts = {
            "batches": batch_log.hexdigest(),
            "slots": pp_decouple.slot_map_digest(live_reqs),
            # Free-page order and tree values: these differ across stages on the
            # lockstep loop too once load is heavy, so they are informational.
            "device": pp_decouple.pp_state_digest(sizes=sizes, tensors=tensors),
            # Pool and tree sizes in the clear: a stage-local tree change shows here
            # beats before a request's prefix match differs and the batches split.
            "sizes": ",".join(map(str, sizes)),
            "flags": pp_decouple.parked_flags_digest(self.disagg_prefill_inflight_queue),
        }
        record = pp_decouple.PPStateDigest(
            pp_rank=get_parallel().pp_rank,
            dp_rank=get_parallel().attn_dp_rank,
            epoch=epoch,
            digest=pp_decouple.combine_parts(parts, ("batches", "slots")),
            parts=parts,
        )
        logger.info(pp_decouple.format_digest_line(record))

    @scheduler_stage_method(SCHEDULER_STAGE_DISAGG_BOOKKEEPING)
    def _pp_pd_local_result(self: Scheduler, batch: ScheduleBatch) -> bool:
        """Whether this PD prefill batch skips the output ring: its results feed
        no consumer on the earlier stages (logprobs, grammar, masks, experts)."""
        return (
            self._pp_pd_local_result_enabled
            and batch.forward_mode == ForwardMode.EXTEND
            and not batch.return_logprob
            and not any(
                req.grammar is not None
                or req.return_sampling_mask
                or req.return_routed_experts
                for req in batch.reqs
            )
        )

    def _pp_make_local_result(
        self: Scheduler,
        batch: ScheduleBatch,
        md: PPBatchMetadata,
        mb_id: int,
    ) -> Tuple[None, GenerationBatchResult, torch.Event]:
        if not self.pp_group.is_last_rank:
            # The last stage owns the sampled token and draft state decode needs.
            batch.spec_info = None
            batch_result = GenerationBatchResult(
                logits_output=None,
                pp_hidden_states_proxy_tensors=None,
                # On the host, so reading it never waits on the device.
                next_token_ids=torch.zeros(len(batch.reqs), dtype=torch.int64),
                can_run_cuda_graph=md.can_run_cuda_graph,
                fpm_timing=md.fpm_timing,
            )
            # The mb's KV must be written before it is checkpointed or sent.
            return None, batch_result, md.forward_event
        ready_event, local_outputs = self._pp_local_outputs.pop(mb_id)
        with self.copy_stream_ctx:
            self.copy_stream.wait_stream(self.schedule_stream)
            self.copy_stream.wait_event(ready_event)
            batch_result = self._pp_prep_batch_result(batch, md, local_outputs)
            batch_result.next_token_ids = async_d2h(batch_result.next_token_ids)
            d2h_event = self.device_module.Event()
            d2h_event.record(self.device_module.current_stream())
        return None, batch_result, d2h_event

    def process_bootstrapped_queue(self: Scheduler):
        reqs = self.disagg_prefill_bootstrap_queue.pop_bootstrapped()
        self.waiting_queue.extend(reqs)
        if self._pp_ready_at_admit:
            self._pp_pd_send_bound()

    @scheduler_stage_method(SCHEDULER_STAGE_PD_CONSENSUS)
    def _pp_pd_get_prefill_transferred_ids(self: Scheduler):
        # get the current stage transfer success
        if self.pp_group.is_first_rank:
            transferred_rids = self.get_rids(
                self.disagg_prefill_inflight_queue,
                True,
                [KVPoll.Success, KVPoll.Failed],
            )
        # if other ranks, do intersection with the previous rank's transferred rids
        else:
            # 2 (Release): Receive the transferred rids from the previous rank
            # 1. recv previous stage's transferred reqs info
            prev_transferred_rids = self._pp_recv_pyobj_from_prev_stage()
            # 2. get the current stage's transferred reqs info
            curr_transferred_rids = self.get_rids(
                self.disagg_prefill_inflight_queue,
                True,
                [KVPoll.Success, KVPoll.Failed],
            )
            # 3. new consensus rids = intersection(previous consensus rids, transfer finished rids)
            transferred_rids = list(
                set(prev_transferred_rids) & set(curr_transferred_rids)
            )
        return transferred_rids

    @scheduler_stage_method(SCHEDULER_STAGE_PD_CONSENSUS)
    def _pp_pd_relay_prefill_release_polls(
        self: Scheduler,
    ) -> Tuple[List[int], List[Req]]:
        """PP0 polls the inflight queue against every stage's transfer status and names
        the requests whose frees waited for every stage's send to end (prefill.py
        _pp_pd_name_ready); it relays both, so all stages release the same requests now.
        The word is (rids, polls, load verdicts or None, named positions)."""
        queue = self.disagg_prefill_inflight_queue
        rids = [req.rid for req in queue]
        self._pp_release_pass += 1
        data = None
        if self.pp_group.is_first_rank:
            votes = self._pp_pd_name_ready() if self._pp_se_store is not None else []
            # The votes ride the polls' MIN reduce over attention TP/CP: no collective added.
            reduced = poll_pp_consensus_and_all_reduce(
                [req.disagg_kv_sender for req in queue] + [_PPNameVote(v) for v in votes],
                self.attn_cp_cpu_group,
                self.attn_tp_cpu_group,
            )
            n = len(queue)
            data = [rids, reduced[:n], None, [i for i, v in enumerate(reduced[n:]) if v]]
        # External load verdicts ride along, read after the polls (prefill.py _wd_*).
        wd = self._wd_relay_word() if self._wd_on else None
        if data is not None:
            data[2] = wd
            data = tuple(data)
        relayed_rids, polls, wd, named = pp_sync_polls(
            data,
            self.pp_group,
            get_parallel().pp_rank,
            get_parallel().pp_size,
            self.pp_release_sync_work_list,
            tag=P2PTag.DISAGG_RELEASE_PP_SYNC,
            window=pp_sync_window(),
        )
        assert (
            relayed_rids == rids
        ), f"PP rank {get_parallel().pp_rank}: inflight queue differs from PP0's"
        if wd is not None:
            self._wd_apply(*wd)
        return polls, [queue[i] for i in named]

    def _pp_pd_send_consensus_bootstrapped_ids(
        self: Scheduler,
        bmbs: List[List[str]],
        next_first_rank_mb_id: int,
        consensus_bootstrapped_rids: List[str],
        bootstrapped_rids: List[str],
    ):
        # 3 (Release): send the release rids from last stage to the first stage
        send_consensus_bootstrapped_work = []
        if self.pp_group.is_last_rank:
            if bmbs[next_first_rank_mb_id] is not None:
                consensus_bootstrapped_rids = bootstrapped_rids
                send_consensus_bootstrapped_work = self._pp_send_pyobj_to_next_stage(
                    consensus_bootstrapped_rids, async_send=True
                )
        # 4 (Release): send the release rids from non last rank to the next rank
        else:
            if consensus_bootstrapped_rids is not None:
                send_consensus_bootstrapped_work = self._pp_send_pyobj_to_next_stage(
                    consensus_bootstrapped_rids, async_send=True
                )
        return send_consensus_bootstrapped_work, consensus_bootstrapped_rids

    @scheduler_stage_method(SCHEDULER_STAGE_PD_CONSENSUS)
    def _pp_pd_send_consensus_release_ids(
        self: Scheduler,
        tmbs: List[List[str]],
        next_first_rank_mb_id: int,
        release_rids: List[str],
        transferred_rids: List[str],
    ):
        send_release_work = []
        if self.pp_group.is_last_rank:
            if tmbs[next_first_rank_mb_id] is not None:
                release_rids = transferred_rids
                send_release_work = self._pp_send_pyobj_to_next_stage(
                    release_rids, async_send=True
                )
        # 4 (Release): send the release rids from non last rank to the next rank
        else:
            if release_rids is not None:
                send_release_work = self._pp_send_pyobj_to_next_stage(
                    release_rids, async_send=True
                )
        return send_release_work, release_rids

    def _pp_record_comm_event(self: Scheduler) -> Optional[torch.Event]:
        """Mark the tail of the PP comm stream; None when not overlapping."""
        if self.pp_comm_stream is None:
            return None
        event = self.device_module.Event()
        event.record(self.pp_comm_stream)
        return event

    @scheduler_stage_method(SCHEDULER_STAGE_PP_COMM_WAIT)
    def _pp_commit_comm_work(
        self: Scheduler,
        work: List[P2PWork],
        fence_next_forward: bool = False,
        window: Optional[PPSendWindow] = None,
    ) -> None:
        """Wait for `work`; with a window, only for rounds that fall out of it."""
        with self.pp_comm_stream_ctx, pp_bubble_diag.wait_in_phase("send_commit"):
            if window is not None:
                window.push(works=work)
            else:
                for p2p_work in work:
                    p2p_work.work.wait()
        if fence_next_forward and work:
            # CUDA Graph outputs are views of replay-owned static buffers. Do not
            # replay the next forward until NCCL has stopped reading the previous
            # proxy tensors. Eager prefill remains overlapped.
            self.pp_send_done_event = self._pp_record_comm_event()
        work.clear()

    @scheduler_stage_method(SCHEDULER_STAGE_PP_COMM_WAIT)
    def _pp_commit_proxy_send_work(self: Scheduler) -> None:
        fence = self.send_proxy_requires_forward_fence
        self._pp_commit_comm_work(
            self.send_proxy_work,
            fence_next_forward=fence,
            # A fenced send is waited now; earlier rounds are ahead of it on its stream.
            window=None if fence else self.pp_send_windows.proxy,
        )
        self.send_proxy_requires_forward_fence = False

    def _pp_wait_forward_dependencies(self: Scheduler) -> None:
        self.forward_stream.wait_stream(self.schedule_stream)
        if self.pp_send_done_event is not None:
            self.forward_stream.wait_event(self.pp_send_done_event)
            self.pp_send_done_event = None
        if isinstance(self.pp_proxy_recv_event, pp_ce_push.CEWait):
            self._pp_ce.wait_full(self.forward_stream, self.pp_proxy_recv_event.slot_seq)
            self._pp_ce_in_use = self.pp_proxy_recv_event.slot_seq
            self.pp_proxy_recv_event = None
        elif self.pp_proxy_recv_event is not None:
            self.forward_stream.wait_event(self.pp_proxy_recv_event)
            self.pp_proxy_recv_event = None

    def _pp_ce_release_input(
        self: Scheduler, nccl_send_work: Optional[List[P2PWork]] = None
    ) -> None:
        """Hand the ring slot the last forward read back to the previous stage. A non-last stage calls this
        after enqueuing its own proxy send, which may read the slot in place (an in-place residual)."""
        if self._pp_ce is None or self._pp_ce_in_use is None:
            return
        if self.pp_group.is_last_rank or self._pp_ce.gated >= 2:
            # Gate-every-stage: right after the forward, before any later forward's wait on its input.
            stream = self.forward_stream
        else:
            stream = self._pp_ce.stream
        if nccl_send_work is not None:
            # An NCCL fallback send reads on NCCL's stream: fence the release behind it. Its gloo
            # sends read no device memory and are left to the send window, which waits each once:
            # a second wait of a gloo send never returns.
            with self.pp_comm_stream_ctx:
                for work in nccl_send_work:
                    if not work.payload.is_cpu:
                        work.work.wait()
                stream.wait_event(self._pp_record_comm_event())
        self._pp_ce.release(stream, self._pp_ce_in_use)
        self._pp_ce_in_use = None

    @scheduler_stage_method(SCHEDULER_STAGE_PP_OUTPUT_WAIT)
    def _pp_commit_send_output_work_and_preprocess_output_tensors(
        self: Scheduler,
        next_first_rank_mb_id: int,
        next_mb_id: int,
    ) -> Tuple[
        Optional[PPProxyTensors],
        Optional[GenerationBatchResult],
        Optional[torch.Event],
    ]:
        self._pp_commit_comm_work(
            work=self.send_output_work, window=self.pp_send_windows.output
        )
        (
            next_pp_outputs,
            next_batch_result,
            d2h_event,
            self.send_output_work,
        ) = self._pp_send_recv_and_preprocess_output_tensors(
            next_first_rank_mb_id,
            next_mb_id,
            self.mbs,
            self.mb_metadata,
            self.last_rank_comm_queue,
            self.pp_outputs,
        )
        return next_pp_outputs, next_batch_result, d2h_event

    def _pp_send_reqs_to_next_stage(self: Scheduler, recv_reqs: List):
        """Send this iteration's request list on; plugins hook this name."""
        return self._pp_send_pyobj_to_next_stage(recv_reqs, async_send=True)

    @scheduler_stage_method(SCHEDULER_STAGE_PP_COMM_WAIT)
    def _pp_send_pyobj_to_next_stage(self: Scheduler, data, async_send: bool = False):
        p2p_work = []
        if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
            dp_offset = (
                get_parallel().attn_dp_rank
                * get_parallel().attn_cp_size
                * get_parallel().attn_tp_size
            )
            p2p_work = point_to_point_pyobj(
                data,
                get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                self.world_group.cpu_group,
                get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                ((get_parallel().pp_rank + 1) % get_parallel().pp_size)
                * get_parallel().tp_size
                + dp_offset,
                async_send=async_send,
            )
        return p2p_work

    @scheduler_stage_method(SCHEDULER_STAGE_PP_COMM_WAIT)
    def _pp_recv_pyobj_from_prev_stage(self: Scheduler):
        if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
            dp_offset = (
                get_parallel().attn_dp_rank
                * get_parallel().attn_cp_size
                * get_parallel().attn_tp_size
            )
            inbox = pp_decouple.relay_inbox()
            with pp_bubble_diag.wait_in_phase("pyobj_recv"):
                if inbox is not None:
                    data = inbox.pop()
                else:
                    data = point_to_point_pyobj(
                        [],
                        get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                        self.world_group.cpu_group,
                        ((get_parallel().pp_rank - 1) % get_parallel().pp_size)
                        * get_parallel().tp_size
                        + dp_offset,
                        get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                    )
        else:
            data = None

        data = attn_cp_tp_broadcast_pyobj(data)
        return data

    def _pp_prepare_tensor_dict(
        self: Scheduler, result: GenerationBatchResult, batch: ScheduleBatch
    ) -> Dict[str, torch.Tensor]:
        tensor_dict = {
            "next_token_ids": result.next_token_ids,
        }

        if self._pp_spec_relay and result.accept_lens is not None:
            # PP+spec verify round: earlier stages need the accept results to
            # mirror seq_lens/KV bookkeeping and the bonus token to root the
            # next round's verify chain.
            tensor_dict["spec_accept_lens"] = result.accept_lens
            tensor_dict["spec_new_seq_lens"] = result.new_seq_lens
            tensor_dict["spec_bonus_tokens"] = result.next_draft_input.bonus_tokens
            if result.accept_index is not None:
                # Relayed recurrent commits also need chain accept indices.
                tensor_dict["spec_accept_index"] = result.accept_index
            if result.next_verify_chain is not None:
                # Tail-drafted tree for the next verify round (root = bonus),
                # with the topology its tokens were arranged by.
                tensor_dict["spec_next_chain"] = result.next_verify_chain
                tensor_dict["spec_next_parents"] = result.next_verify_parent_list
                tensor_dict["spec_next_top_scores"] = (
                    result.next_verify_top_scores_index
                )

        # Draft extend runs only on the last stage, but every rank needs its relayed
        # output to fill PD auxiliary buffers.
        draft_input = result.next_draft_input
        if (
            draft_input is not None
            and not batch.spec_algorithm.is_dflash_family()
            and draft_input.topk_p is not None
        ):
            tensor_dict["draft_topk_p"] = draft_input.topk_p.contiguous()
            tensor_dict["draft_topk_index"] = draft_input.topk_index.contiguous()
            tensor_dict["draft_hidden_states"] = draft_input.hidden_states.contiguous()
            # Preserve the DSA IndexShare seed when rebuilding spec_info on each rank.
            if draft_input.dsa_topk_indices is not None:
                tensor_dict["draft_dsa_topk_indices"] = (
                    draft_input.dsa_topk_indices.contiguous()
                )

        has_sampling_mask_output = (
            result.logits_output is not None
            and result.logits_output.sampling_mask_output is not None
        )
        if batch.return_logprob or has_sampling_mask_output:
            logits_output_dict = get_logprob_dict_from_result(result)
            tensor_dict = {
                **tensor_dict,
                **logits_output_dict,
            }
        auxiliary_output = (
            result.logits_output.auxiliary_device_output
            if result.logits_output is not None
            else None
        )
        add_auxiliary_output_to_pp_tensors(tensor_dict, auxiliary_output)
        return tensor_dict

    def _pp_send_dict_to_next_stage(
        self: Scheduler,
        tensor_dict: Dict[str, torch.Tensor],
        async_send: bool = True,
        msg_type: str = "default",
        ready_event: Optional[torch.Event] = None,
    ):
        # Warn once if using default untyped messages
        if msg_type == "default":
            logger.warning_once(
                "PP send: using default untyped message. "
                "Consider adding msg_type='proxy' or 'output' to avoid recv conflicts."
            )
        tensor_dict["__msg_type__"] = msg_type
        p2p_work = []
        with self.pp_comm_stream_ctx:
            if ready_event is not None:
                self.device_module.current_stream().wait_event(ready_event)
            p2p_work.extend(
                self.pp_group.send_tensor_dict(
                    tensor_dict=tensor_dict,
                    all_gather_group=(self.attn_tp_group),
                    async_send=async_send,
                )
            )
        return p2p_work

    @scheduler_stage_method(SCHEDULER_STAGE_PP_COMM_WAIT)
    def _pp_send_proxy_to_next_stage(
        self: Scheduler, result: GenerationBatchResult
    ) -> None:
        tensors = result.pp_hidden_states_proxy_tensors.tensors
        ce_push = self._pp_ce is not None and self._pp_ce.fits(tensors)
        with torch.profiler.record_function("send_proxy_dict_to_next_stage"):
            if ce_push:
                meta, push = self._pp_ce.push(tensors, ready_event=self.launch_event)
                meta.append(("__msg_type__", "proxy"))
                self.send_proxy_work = self.pp_group.send_object(
                    meta,
                    dst=(self.pp_group.rank_in_group + 1) % self.pp_group.world_size,
                    async_send=True,
                ) + [push]
            else:
                self.send_proxy_work = self._pp_send_dict_to_next_stage(
                    tensors,
                    async_send=True,
                    msg_type="proxy",
                    ready_event=self.launch_event,
                )
        if self._pp_send_pool is not None and "attn_res_bank" in tensors:
            # The forward that takes this bank's pool slot next orders its stream after the sends that read it
            # (not the gloo metadata sends, whose second wait never returns).
            self._pp_send_pool.retire(
                tensors["attn_res_bank"],
                [
                    w.work
                    for w in self.send_proxy_work
                    if isinstance(w, pp_ce_push.PushWork) or not w.payload.is_cpu
                ],
            )
        self.send_proxy_requires_forward_fence = result.can_run_cuda_graph
        self._pp_ce_release_input(nccl_send_work=None if ce_push else self.send_proxy_work)

    def _pp_recv_typed_dict(
        self: Scheduler,
        expected_kind: str = "default",
        all_gather_group: Optional = None,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Event]]:
        """Receive a typed tensor dict, demultiplexing by msg_type.

        If a message of the wrong kind is received, it's stashed in the queue
        and we continue receiving until we get the expected kind. The returned
        event marks receive completion on the PP comm stream (None otherwise).
        """
        if expected_kind in self._pp_tensor_dict_inbox:
            inbox_queue = self._pp_tensor_dict_inbox[expected_kind]
            if inbox_queue:
                return inbox_queue.popleft()

        while True:
            with self.pp_comm_stream_ctx:
                if self._pp_late_recv and self.launch_event is not None:
                    self.pp_comm_stream.wait_event(self.launch_event)
                with pp_bubble_diag.wait("dict_recv." + expected_kind):
                    host_part = None
                    if self._pp_dict_inbox is not None:
                        # The inbox thread sliced CPU tensors for this group's all-gather.
                        assert all_gather_group is self.attn_tp_group
                        host_part = self._pp_dict_inbox.pop()
                    tensor_dict = self.pp_group.recv_tensor_dict(
                        all_gather_group=all_gather_group,
                        host_part=host_part,
                    )
                if pp_ce_push.CE_KEY in tensor_dict:
                    tensor_dict, slot_seq = self._pp_ce.views(tensor_dict)
                    recv_event = pp_ce_push.CEWait(slot_seq)
                else:
                    recv_event = self._pp_record_comm_event()
            received_kind = tensor_dict.get("__msg_type__", "default")
            if received_kind == expected_kind:
                if received_kind == "default":
                    logger.warning_once(
                        f"PP recv: got default untyped message. Content keys: {tensor_dict.keys()}"
                        "Consider adding msg_type='proxy' or 'output' to avoid recv conflicts."
                    )
                return tensor_dict, recv_event
            else:
                logger.debug(
                    f"PP recv: expected {expected_kind}, got {received_kind}, stashing"
                )
                self._pp_tensor_dict_inbox[received_kind].append(
                    (tensor_dict, recv_event)
                )

    @scheduler_stage_method(SCHEDULER_STAGE_PP_RECV_PROXY)
    def _pp_recv_proxy_tensors(self: Scheduler) -> Optional[PPProxyTensors]:
        pp_proxy_tensors = None
        if not self.pp_group.is_first_rank:
            tensor_dict, self.pp_proxy_recv_event = self._pp_recv_typed_dict(
                expected_kind="proxy",
                all_gather_group=(self.attn_tp_group),
            )
            pp_proxy_tensors = PPProxyTensors(tensor_dict)
        return pp_proxy_tensors

    def _pp_admit_init(self: Scheduler) -> Optional[List[PPAdmitPlanReq]]:
        """event_loop_pp_disagg_prefill entry. PP0 alone runs admission; its pass's
        decisions ride that pass's request relay, and stages 1..n-1 build the same batch
        from them instead of admitting against their own pool counts, which differ between
        stages. Returns PP0's outbox (None elsewhere)."""
        self._pp_admit_seq = 0
        if get_parallel().pp_size <= 1:
            return None
        off = [
            why
            for why, on in (
                ("hicache storage", self.enable_hicache_storage),
                ("lmcache", self.enable_lmcache),
                ("priority preemption", self.enable_priority_preemption),
                ("prefill delayer", self.prefill_delayer is not None),
                ("lora", self.enable_lora),
                ("dllm", self.dllm_config is not None),
                ("mixed chunk", self.is_mixed_chunk),
            )
            if on
        ]
        if off:
            logger.warning(
                "PP PD prefill: every stage admits on its own (%s).", ", ".join(off)
            )
            return None
        self._pp_diag = pp_admit_diag()
        if self._pp_diag is not None:
            self._pp_diag.bind(self)  # (every stage counts from here)
        if self.pp_group.is_first_rank:
            self._pp_admit_rec = True
            self.policy.match_log = []
            return []
        self._pp_admit_replaying = True
        return None

    def _pp_admit_require(self: Scheduler, release_relay: bool) -> None:
        """Under the admission relay every stage's capacity follows PP0's word, so a free
        that waits on the stages' sends must reach that word (prefill.py
        _pp_pd_name_ready): the release relay and the PP consensus store; and a failed
        external load is voided PP-wide, not settled per stage."""
        if not (self._pp_admit_rec or self._pp_admit_replaying):
            return
        missing = [
            why
            for why, bad in (
                ("SGLANG_PP_PD_PREFILL_RELEASE_RELAY off", not release_relay),
                (
                    "no PP consensus store",
                    not isinstance(
                        self.disagg_prefill_bootstrap_queue.kv_manager.request_status,
                        PPConsensusStore,
                    ),
                ),
                (
                    "an external linker without void recompute "
                    "(SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE and its needs)",
                    self.enable_unified_cache_external_linker and not self._wd_on,
                ),
            )
            if bad
        ]
        if missing:
            raise ValueError(
                "PP PD prefill: PP0 admits for every stage, which needs "
                + "; ".join(missing)
            )

    def _pp_admit_note(
        self: Scheduler,
        adder: PrefillAdder,
        matched: List[Req],
        prior_chunked_req: Optional[Req],
    ) -> PPAdmitPlanReq:
        """PP0, after its admission loop: what it committed, before any undo."""
        admitted = {id(r) for r in adder.can_run_list}
        diag = self._pp_diag
        word = self._pp_admit_cur = (PPAdmitPlanReq if diag is None else PPAdmitPlanDiagReq)(
            chunk_end=(
                None
                if prior_chunked_req is None
                else prior_chunked_req.extend_end
                if id(prior_chunked_req) in admitted
                else -1
            ),
            reqs=[
                (
                    r.rid,
                    r.extend_end if id(r) in admitted else -1,
                    r.prefix_len,
                    r.rid in adder.loads_tried,
                )
                for r in matched
            ],
            cap0=self._pp_admit_cap0,
        )
        if diag is not None and (word.reqs or word.chunk_end is not None):  # (a stage checks this word)
            word.diag0 = diag.take_pending()
        return word

    def _pp_admit_caps(self: Scheduler) -> Tuple[int, int, int]:
        """(free request rows, Mamba free + takeable, KV free + takeable). Every
        capacity change of a stage follows PP0's word, so at the same point of the
        same pass every stage has PP0's. Takeable, because a take PP0 makes while it
        builds the batch reaches the others at their ingest, before theirs (held
        forward-safe frees count as free; no launch is being built here)."""
        tree = self.tree_cache
        pool = self.req_to_token_pool
        mamba = 0
        if isinstance(pool, HybridReqToTokenPool):
            mamba = pool.mamba_allocator.available_size()
            if tree.supports_mamba():
                mamba += tree.mamba_evictable_size()
        return (
            pool.available_size(),
            mamba,
            self.token_to_kv_pool_allocator.available_size() + tree.evictable_size(),
        )

    def _pp_admit_check(
        self: Scheduler,
        cap0: Optional[Tuple[int, int, int]],
        at: str,
        seq: int,
        pp0_parts: Optional[tuple] = None,
    ) -> None:
        """Stages 1..n-1: this stage's capacity equals PP0's at ``at`` of pass ``seq``,
        before anything of the pass is allocated here. ``pp0_parts``: PP0's
        PPAdmitDiag parts at that point (SGLANG_PP_ADMIT_DIAG=1)."""
        if cap0 is None:
            return
        here = self._pp_admit_caps()
        if tuple(here) == tuple(cap0):
            return
        if self._pp_diag is not None:
            try:
                self._pp_diag.report(self, at, seq, pp0_parts)
            except Exception:  # (the books must not hide the divergence)
                logger.exception("PPDIAG report failed")
        diff = ", ".join(
            f"{name} {h - c:+d} ({h} here, {c} on PP0)"
            for name, h, c in zip(("rows", "mamba", "kv"), here, cap0)
            if h != c
        )
        raise PPDiverged(
            f"PP rank {get_parallel().pp_rank}: capacity differs from PP0's at {at} "
            f"of pass {seq}: {diff}"
        )

    def _pp_admit_emit(self: Scheduler, out: List[PPAdmitPlanReq]) -> None:
        """PP0, after get_new_batch_prefill: queue this pass's word for the relay."""
        word, self._pp_admit_cur = self._pp_admit_cur, None
        prio = self.policy.match_log
        if prio:
            self.policy.match_log = []
        if word is not None or prio:
            if word is None:
                word = PPAdmitPlanReq()
            word.prio = prio or None
            word.seq = self._pp_admit_seq
            out.append(word)
        self._pp_admit_seq += 1

    def handle_pp_admit_plan(self: Scheduler, recv_req: PPAdmitPlanReq) -> None:
        if self._pp_admit_word is not None:
            raise RuntimeError(
                f"PP rank {get_parallel().pp_rank}: PP0's admission {recv_req.seq} arrived "
                f"before {self._pp_admit_word.seq} was built"
            )
        self._pp_admit_word = recv_req

    def _pp_admit_replay(
        self: Scheduler, running_batch: ScheduleBatch
    ) -> Tuple[Optional[ScheduleBatch], ScheduleBatch]:
        """Stages 1..n-1: PP0's batch of this pass, with the same matches, loads,
        commits and undos in the same order, so every allocation and every relayed
        Atrium word is the same as PP0's; no budget of this stage is read."""
        word, self._pp_admit_word = self._pp_admit_word, None
        seq = self._pp_admit_seq
        self._pp_admit_seq += 1
        if word is None:
            return None, running_batch
        if word.seq != seq:
            raise RuntimeError(
                f"PP rank {get_parallel().pp_rank}: PP0's admission {word.seq} at pass {seq}"
            )
        waiting = {r.rid: r for r in self.waiting_queue}

        def waiting_req(rid: str) -> Req:
            req = waiting.get(rid)
            if req is None:
                raise RuntimeError(
                    f"PP rank {get_parallel().pp_rank}: PP0 matched {rid} in pass {seq}; "
                    "it is not waiting here"
                )
            return req

        if word.prio:
            self.policy.replay_prefix_matches([waiting_req(rid) for rid in word.prio])
        if word.chunk_end is None and not word.reqs:
            return None, running_batch
        if (word.chunk_end is None) != (self.chunked_req is None):
            raise RuntimeError(
                f"PP rank {get_parallel().pp_rank}: chunked request here "
                f"{getattr(self.chunked_req, 'rid', None)}, PP0's chunk end {word.chunk_end}"
            )
        diag0 = getattr(word, "diag0", None)
        if diag0 is not None and self._pp_diag is not None:
            self._pp_diag.cut(self, seq, diag0)
        self._pp_admit_check(
            word.cap0, "the admission's entry", seq, None if diag0 is None else diag0[0]
        )
        adder = self._new_prefill_adder(running_batch, self.chunked_prefill_size, None)
        prior_chunked_req = self.chunked_req
        prior_chunk_end = None
        if prior_chunked_req is not None:
            prior_chunk_end = prior_chunked_req.extend_end
            prior_chunked_req.init_next_round_input()
            if word.chunk_end >= 0:
                self.chunked_req = adder.replay_chunked_req(
                    prior_chunked_req, word.chunk_end
                )
        mamba_allocator = getattr(self.req_to_token_pool, "mamba_allocator", None)
        if mamba_allocator is not None:
            mamba_allocator.alloc_group_begin(len(self.waiting_queue))
        for rid, extend_end, prefix_len, loaded in word.reqs:
            req = waiting_req(rid)
            req.init_next_round_input(self.tree_cache)
            if extend_end >= 0:
                adder.replay_one_req(req, extend_end, prefix_len, loaded)
                continue
            if loaded:
                adder.replay_load(req)
            self._revert_unadmitted_mamba(req)
        if mamba_allocator is not None:
            mamba_allocator.alloc_group_end()
        if word.kv_deferred:
            self._defer_unallocatable_prefill(adder, prior_chunked_req, prior_chunk_end)
            return None, running_batch
        if word.deferred:
            deferred = set(word.deferred)
            for req in adder.can_run_list:
                if req.rid in deferred:
                    self._undo_prefill_admission(adder, req)
            adder.can_run_list[:] = [
                r for r in adder.can_run_list if r.rid not in deferred
            ]
        if word.fork_skip:  # (PP0's decision, never this stage's: its tier gives back nothing)
            skip = set(word.fork_skip)
            for req in adder.can_run_list:
                if req.rid in skip:
                    req.kv_fork_at = None
            self.fork_skipped_no_slot += len(skip)
        if not adder.can_run_list:
            return None, running_batch
        self._pp_admit_check(word.cap1, "the commit", seq, getattr(word, "diag1", None))
        return self._commit_new_batch_prefill(adder, running_batch)

    def _pp_assert_proxy_batch(
        self: Scheduler, pp_proxy_tensors: Optional[PPProxyTensors], batch: ScheduleBatch
    ) -> None:
        """A proxy that belongs to another micro-batch must stop the server, not feed a forward."""
        if pp_proxy_tensors is None:
            return
        got = pp_proxy_tensors.tensors.pop(pp_decouple.PROXY_BATCH_KEY)
        want = pp_decouple.proxy_batch_tag(batch)
        if tuple(got) != want:
            raise RuntimeError(
                f"PP rank {get_parallel().pp_rank}: proxy for batch {tuple(got)} arrived for batch "
                f"{want} (forward {self.forward_ct})"
            )

    def _pp_recv_dict_from_prev_stage(
        self: Scheduler,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Event]]:
        return self._pp_recv_typed_dict(
            expected_kind="output",
            all_gather_group=(self.attn_tp_group),
        )

    def _pp_make_skip_output_result(
        self: Scheduler,
        batch: ScheduleBatch,
        mb_metadata: Optional[PPBatchMetadata],
    ):
        bs = len(batch.reqs)
        placeholder = torch.zeros(
            bs,
            dtype=torch.int64,
            device=(
                "cpu" if get_disagg().disaggregation_mode == "prefill" else self.device
            ),
        )
        # next_pp_outputs = None so non-last ranks skip forwarding
        # (pp_outputs is None gate). Placeholder carried in
        # batch_result.next_token_ids for process_batch_result_prefill.
        batch_result = GenerationBatchResult(
            logits_output=None,
            pp_hidden_states_proxy_tensors=None,
            next_token_ids=placeholder,
            can_run_cuda_graph=(
                mb_metadata.can_run_cuda_graph if mb_metadata else False
            ),
            skipped_output_comm=True,
            fpm_timing=mb_metadata.fpm_timing if mb_metadata else None,
        )
        d2h_event = self.device_module.Event()
        d2h_event.record(self.device_module.current_stream())
        return None, batch_result, d2h_event

    def _pp_prep_batch_result(
        self: Scheduler,
        batch: ScheduleBatch,
        mb_metadata: PPBatchMetadata,
        pp_outputs: PPProxyTensors,
    ):
        logits_output = None
        extend_input_len_per_req = None
        extend_logprob_start_len_per_req = None

        if (
            batch.return_logprob
            or pp_outputs.tensors.get("sampling_mask_token_ids") is not None
        ):
            (
                logits_output,
                extend_input_len_per_req,
                extend_logprob_start_len_per_req,
            ) = get_logprob_from_pp_outputs(pp_outputs)
        if self.pp_group.is_first_rank:
            observer = self.tp_worker.model_runner.sampling_observer
            auxiliary_output = pop_auxiliary_output_from_pp_tensors(
                pp_outputs.tensors,
                observer,
            )
            if auxiliary_output is not None:
                if logits_output is None:
                    logits_output = LogitsProcessorOutput(next_token_logits=None)
                logits_output.auxiliary_device_output = auxiliary_output

        if self._pp_spec_relay and "spec_accept_lens" in pp_outputs.tensors:
            # PP+spec verify round. Relayed tensors align with the composition
            # that ran the forward (mb_metadata.fwd_batch snapshot); the live
            # mb object may have been merged/filtered in place since. Mirror
            # the seq state per-rid onto the live batch, stash the bonus
            # tokens that root the next verify chain, and rebuild a result the
            # spec output processor can consume (CPU tensors).
            fwd_batch = (
                mb_metadata.fwd_batch if mb_metadata.fwd_batch is not None else batch
            )
            new_seq_lens = pp_outputs["spec_new_seq_lens"]
            fwd_rids = [req.rid for req in fwd_batch.reqs]
            live_rids = [req.rid for req in batch.reqs]
            self._pp_spec_commit_relayed_accept(
                batch,
                fwd_batch,
                fwd_rids,
                live_rids,
                mb_metadata.verify_out_cache_loc,
                pp_outputs,
            )
            if live_rids == fwd_rids:
                batch.seq_lens = new_seq_lens
                if batch.seq_lens_cpu is not None:
                    batch.seq_lens_cpu = new_seq_lens.to("cpu")
                    batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            else:
                row_by_rid = {rid: i for i, rid in enumerate(fwd_rids)}
                new_cpu = new_seq_lens.tolist()
                cur_cpu = batch.seq_lens.tolist()
                merged = [
                    new_cpu[row_by_rid[rid]] if rid in row_by_rid else cur_cpu[j]
                    for j, rid in enumerate(live_rids)
                ]
                batch.seq_lens = torch.tensor(
                    merged, dtype=batch.seq_lens.dtype, device=batch.seq_lens.device
                )
                if batch.seq_lens_cpu is not None:
                    batch.seq_lens_cpu = torch.tensor(
                        merged, dtype=batch.seq_lens_cpu.dtype
                    )
                    batch.seq_lens_sum = int(sum(merged))
            self._pp_spec_adopt_relayed_tree(batch, fwd_rids, pp_outputs)
            output_result = GenerationBatchResult(
                logits_output=logits_output,
                pp_hidden_states_proxy_tensors=None,
                next_token_ids=pp_outputs["next_token_ids"].cpu(),
                accept_lens=pp_outputs["spec_accept_lens"].cpu(),
                new_seq_lens=new_seq_lens,
                speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
                extend_input_len_per_req=extend_input_len_per_req,
                extend_logprob_start_len_per_req=extend_logprob_start_len_per_req,
                can_run_cuda_graph=mb_metadata.can_run_cuda_graph,
                fpm_timing=mb_metadata.fpm_timing,
            )
            return output_result

        next_token_ids = pp_outputs["next_token_ids"].to(torch.int64)

        # Rebind the last stage's ring proposal as batch.spec_info so the PD result
        # processor sees the same object on every rank.
        next_draft_input = None
        if "draft_topk_p" in pp_outputs.tensors:
            from sglang.srt.speculative.eagle_info import EagleDraftInput

            next_draft_input = EagleDraftInput(
                topk_p=pp_outputs["draft_topk_p"],
                topk_index=pp_outputs["draft_topk_index"],
                hidden_states=pp_outputs["draft_hidden_states"],
                bonus_tokens=next_token_ids,
                num_tokens_per_req=1,
                num_tokens_for_logprob_per_req=1,
                dsa_topk_indices=pp_outputs.tensors.get("draft_dsa_topk_indices"),
            )
            batch.spec_info = next_draft_input
        elif batch.spec_algorithm.is_dspark():
            from sglang.srt.speculative.dspark_components.dspark_draft import (
                make_next_draft_input,
            )

            next_draft_input = make_next_draft_input(
                bonus_tokens=next_token_ids,
                new_seq_lens=batch.seq_lens,
            )
            batch.spec_info = next_draft_input
        elif batch.spec_algorithm.is_dflash():
            from sglang.srt.speculative.draft_worker_common import (
                make_draft_input_v2,
            )

            # Same as the PD decode's first draft input: the bonus token only.
            next_draft_input = make_draft_input_v2(
                bonus_tokens=next_token_ids,
                new_seq_lens=batch.seq_lens,
            )
            batch.spec_info = next_draft_input

        if self._pp_spec_relay:
            # Gated single-instance PP+spec: the sampled first token roots
            # round 1's tree. Only the chunk that finishes the prompt samples
            # a real token; a middle chunk's next_token_ids is a placeholder
            # no consumer reads, and storing it would seed the next verify
            # round with a token the model never emitted. The decode rounds
            # relay their own state, so the future_map stash is skipped.
            if batch.contains_last_prefill_chunk:
                from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

                fwd_batch = (
                    mb_metadata.fwd_batch
                    if mb_metadata.fwd_batch is not None
                    else batch
                )
                self._pp_spec_set_relay(
                    batch,
                    PPSpecRelayInput.degenerate(
                        rids=[req.rid for req in fwd_batch.reqs],
                        bonus_tokens=next_token_ids,
                        num_draft_tokens=get_spec().speculative_num_draft_tokens,
                    ),
                )
        else:
            # PP rank 0 also relays into output_tokens_buf so the next iter's
            # resolve_forward_inputs finds these tokens for the decode portion
            # of mixed-chunk batches (which gather via mix_running_indices).
            self.future_map.stash(
                batch.req_pool_indices,
                RelayPayload(
                    bonus_tokens=next_token_ids,
                    topk_p=(
                        None if next_draft_input is None else next_draft_input.topk_p
                    ),
                    topk_index=(
                        None
                        if next_draft_input is None
                        else next_draft_input.topk_index
                    ),
                    hidden_states=(
                        None
                        if next_draft_input is None
                        else next_draft_input.hidden_states
                    ),
                ),
            )
        batch.input_ids = None
        output_result = GenerationBatchResult(
            logits_output=logits_output,
            pp_hidden_states_proxy_tensors=None,
            next_token_ids=pp_outputs["next_token_ids"],
            next_draft_input=next_draft_input,
            extend_input_len_per_req=extend_input_len_per_req,
            extend_logprob_start_len_per_req=extend_logprob_start_len_per_req,
            can_run_cuda_graph=mb_metadata.can_run_cuda_graph,
            fpm_timing=mb_metadata.fpm_timing,
        )
        output_result.copy_auxiliary_output_to_cpu()
        return output_result

    def _pp_process_batch_result(
        self: Scheduler, batch: ScheduleBatch, output_result: GenerationBatchResult
    ):
        self.process_batch_result(batch, output_result)

    def _pp_spec_commit_relayed_accept(
        self: Scheduler,
        batch: ScheduleBatch,
        fwd_batch: ScheduleBatch,
        fwd_rids: List[str],
        live_rids: List[str],
        verify_out_cache_loc: Optional[torch.Tensor],
        pp_outputs,
    ) -> None:
        """Commit relayed recurrent state, then compact tree KV when present.

        Must run before the live batch advances ``seq_lens``.
        """
        accept_index = pp_outputs.tensors.get("spec_accept_index")
        if accept_index is None or fwd_batch.forward_mode.is_idle():
            return
        from sglang.srt.speculative.spec_utils import (
            commit_mamba_states_after_verify,
            move_accept_tokens_to_target_kvcache,
        )

        # Preserve the forward batch's row order after live-batch recomposition.
        device = (
            verify_out_cache_loc.device
            if verify_out_cache_loc is not None
            else batch.seq_lens.device
        )
        if fwd_batch.seq_lens_cpu is not None:
            seq_lens = fwd_batch.seq_lens_cpu.to(device=device, dtype=torch.int64)
        elif live_rids == fwd_rids:
            seq_lens = batch.seq_lens
        else:
            raise RuntimeError(
                "PP-spec delayed relay cannot commit a recomposed micro-batch "
                "without its forward-time seq_lens_cpu snapshot"
            )
        fwd_batch.seq_lens = seq_lens
        # copy() drops tree_cache, which the tracking-grid commit needs.
        fwd_batch.tree_cache = batch.tree_cache
        accept_index = accept_index.to(device)
        accept_lens = pp_outputs["spec_accept_lens"].to(device)

        # The last stage already commits inside run_eagle_verify.
        if not self.pp_group.is_last_rank:
            commit_mamba_states_after_verify(
                self.tp_worker,
                fwd_batch,
                accept_lens,
                accept_index,
                get_spec().speculative_num_draft_tokens,
            )

        if verify_out_cache_loc is None:
            return
        fwd_batch.out_cache_loc = verify_out_cache_loc

        if get_spec().speculative_eagle_topk > 1:
            move_accept_tokens_to_target_kvcache(
                fwd_batch,
                accept_index,
                accept_lens - 1,
                self.token_to_kv_pool_allocator,
            )

    def _pp_spec_adopt_relayed_tree(
        self: Scheduler,
        batch: ScheduleBatch,
        fwd_rids: List[str],
        pp_outputs: PPProxyTensors,
    ) -> None:
        """Fold the tree the last stage drafted into the live batch.

        The relayed rows are labelled with the composition that ran the
        forward; the live microbatch may have been recomposed since, so they
        are folded in by rid rather than by position."""
        from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

        num_draft_tokens = get_spec().speculative_num_draft_tokens
        chain = pp_outputs.tensors.get("spec_next_chain")
        if chain is None:
            # The last stage verified but skipped drafting (num_steps == 0
            # keeps draft KV warm without proposing). The bonus token it
            # sampled must still become the next round's root: keeping the
            # old row would re-verify a token that was already accepted.
            relayed = PPSpecRelayInput.degenerate(
                rids=fwd_rids,
                bonus_tokens=pp_outputs["spec_bonus_tokens"],
                num_draft_tokens=num_draft_tokens,
            )
        else:
            relayed = PPSpecRelayInput(
                rids=fwd_rids,
                tokens=chain.to(torch.int64).reshape(len(fwd_rids), num_draft_tokens),
                parents=pp_outputs.tensors.get("spec_next_parents"),
                top_scores=pp_outputs.tensors.get("spec_next_top_scores"),
            )
        self._pp_spec_set_relay(batch, relayed)

    def _pp_spec_set_relay(self: Scheduler, batch: ScheduleBatch, relayed) -> None:
        """Attach rows labelled with the forward-time composition to the live
        batch: fold them into what the requests already carry, or relabel them
        into the live order when the batch carries nothing yet."""
        from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

        if isinstance(batch.spec_info, PPSpecRelayInput):
            batch.spec_info.adopt(relayed)
            return
        live_rids = [req.rid for req in batch.reqs]
        batch.spec_info = (
            relayed if live_rids == relayed.rids else relayed.reindex(live_rids)
        )

    def _pp_spec_chain_topology(
        self: Scheduler, bs: int, device: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build valid fallback topology using the tree kernel's row strides.

        A not-yet-drafted row still uses the configured topk and token count.
        Consecutive selected indices and earlier parents give an acyclic tree;
        topk=1 reduces to a chain. Single-step drafts need no parent entries.
        """
        spec = get_spec()
        num_steps = spec.speculative_num_steps
        parent_width = (
            spec.speculative_eagle_topk * (num_steps - 1) + 1 if num_steps > 1 else 0
        )
        parent_list = torch.arange(
            -1, parent_width - 1, dtype=torch.long, device=device
        ).repeat(bs, 1)
        top_scores_index = torch.arange(
            spec.speculative_num_draft_tokens - 1, dtype=torch.long, device=device
        ).repeat(bs, 1)
        return parent_list, top_scores_index

    def _pp_spec_rebuild_verify_input(self: Scheduler, batch: ScheduleBatch) -> None:
        """Rebuild batch.spec_info (EagleVerifyInput) from relayed per-request
        state, without a draft model.

        Runs on every stage, including the last one, so all stages verify the
        exact same tree. The tokens and the topology both come from the last
        stage's tail draft; a request that has not been drafted for yet (its
        first decode after prefill) carries a degenerate row -- bonus token
        plus zero drafts over a chain topology -- whose drafts simply get
        rejected, costing acceptance rate, not correctness."""
        from sglang.srt.speculative.eagle_info import EagleVerifyInput
        from sglang.srt.speculative.eagle_utils import (
            TreeMaskMode,
            build_tree_kernel_efficient,
            default_tree_mask_mode,
        )
        from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

        spec = get_spec()
        steps = spec.speculative_num_steps
        num_draft_tokens = spec.speculative_num_draft_tokens
        bs = batch.batch_size()
        device = self.device

        if batch.forward_mode.is_idle() or bs == 0:
            batch.spec_info = EagleVerifyInput.create_idle_input(
                topk=spec.speculative_eagle_topk,
                spec_steps=steps,
                num_verify_tokens=num_draft_tokens,
                device=device,
            )
            return

        relay: PPSpecRelayInput = batch.spec_info
        # The rows track the batch through filter / merge, but a recomposition
        # that bypasses those hooks would leave them labelled for a different
        # order, and the rebuild reads them positionally. Relabel rather than
        # hand the verify kernel another request's bonus token.
        live_rids = [req.rid for req in batch.reqs]
        if relay.rids != live_rids:
            relay = relay.reindex(live_rids)
            batch.spec_info = relay
        tree_rows = relay.tokens.to(device=device, dtype=torch.int64)
        bonus_tokens = tree_rows[:, 0].contiguous()
        draft_tokens = tree_rows[:, 1:].contiguous()
        # Topology as drafted on the last stage. It is data-dependent once
        # topk > 1, so it rides the relay rather than being re-derived here;
        # requests that have not been drafted for yet fall back to the chain
        # constants, and their zero drafts get rejected either way.
        parent_list, top_scores_index = relay.topology(
            fallback=lambda: self._pp_spec_chain_topology(bs, device)
        )
        parent_list = parent_list.to(device=device, dtype=torch.long)
        top_scores_index = top_scores_index.to(device=device, dtype=torch.long)

        # Mask selection mirrors the last stage's draft() tail
        # (build_eagle_verify_input) so every stage builds the same mask.
        verify_mask = self.tp_worker.model_runner.attn_backend.verify_mask
        if verify_mask is None:
            tree_mask_buf, mask_mode, fill_mask = None, default_tree_mask_mode(), True
        else:
            mask_mode, fill_mask = verify_mask.mode, verify_mask.is_read
            tree_mask_buf = verify_mask.buffer if verify_mask.fits(bs) else None

        seq_lens_sum = batch.seq_lens_sum
        if seq_lens_sum is None:
            if tree_mask_buf is not None or mask_mode == TreeMaskMode.QLEN_ONLY:
                seq_lens_sum = 0  # preallocated / bs-sized -> kernel ignores it
            else:
                # Conservative upper bound; backend-agnostic (not every
                # attention backend exposes max_context_len).
                seq_lens_sum = bs * self.tp_worker.model_runner.model_config.context_len

        (
            tree_mask,
            positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            flat_draft_tokens,
        ) = build_tree_kernel_efficient(
            bonus_tokens,
            parent_list,
            top_scores_index,
            draft_tokens,
            batch.seq_lens,
            seq_lens_sum,
            spec.speculative_eagle_topk,
            steps,
            num_draft_tokens,
            mask_mode,
            tree_mask_buf,
            fill_prefix_mask=fill_mask,
        )
        batch.spec_info = EagleVerifyInput(
            draft_token=flat_draft_tokens,
            custom_mask=tree_mask,
            positions=positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_cum_len=None,
            spec_steps=steps,
            topk=spec.speculative_eagle_topk,
            draft_token_num=num_draft_tokens,
            capture_hidden_mode=None,
            seq_lens_sum=batch.seq_lens_sum,
            seq_lens_cpu=batch.seq_lens_cpu,
        )

    def _pp_send_output_to_next_stage(
        self: Scheduler,
        next_first_rank_mb_id: int,
        mbs: List[ScheduleBatch],
        last_rank_comm_queue: deque,
        pp_outputs: PPProxyTensors | None,
    ) -> List[P2PWork]:
        send_output_work = []
        if self.pp_group.is_last_rank:
            # send ready PP output to rank 0
            target = mbs[next_first_rank_mb_id]
            if target is not None:
                q_event, pp_outputs_to_send = last_rank_comm_queue.popleft()
                target_md = self.mb_metadata[next_first_rank_mb_id]
                if target_md is not None and target_md.pd_local_result:
                    # Processed on this stage from its own output; nothing to send.
                    self._pp_local_outputs[next_first_rank_mb_id] = (
                        q_event,
                        pp_outputs_to_send,
                    )
                elif (
                    not target.forward_mode.is_prebuilt()
                    and not _pp_can_skip_output_comm(target)
                ):
                    with torch.profiler.record_function("send_res_dict_to_next_stage"):
                        send_output_work = self._pp_send_dict_to_next_stage(
                            pp_outputs_to_send.tensors,
                            async_send=True,
                            msg_type="output",
                            ready_event=q_event,
                        )
        # send the outputs from the last round to let the next stage worker run post processing
        if not self.pp_group.is_last_rank:
            if pp_outputs:
                with torch.profiler.record_function("send_res_dict_to_next_stage"):
                    send_output_work = self._pp_send_dict_to_next_stage(
                        pp_outputs.tensors,
                        async_send=True,
                        msg_type="output",
                    )
        return send_output_work

    def _pp_send_recv_and_preprocess_output_tensors(
        self: Scheduler,
        next_first_rank_mb_id: int,
        next_mb_id: int,
        mbs: List[ScheduleBatch],
        mb_metadata: List[PPBatchMetadata],
        last_rank_comm_queue: deque[Tuple[torch.Event, PPProxyTensors]],
        pp_outputs: PPProxyTensors | None,
    ) -> Tuple[
        Optional[PPProxyTensors],
        Optional[GenerationBatchResult],
        Optional[torch.Event],
        List[P2PWork],
    ]:
        next_pp_outputs = None
        d2h_event = None
        batch_result = None
        send_output_work = []

        # On NPU (HCCL), isend/irecv may block until a matching peer op is
        # posted, so the parity-based send-first/recv-first ordering used
        # for NPU is replaced by batch_isend_irecv which submits all
        # send/recv operations atomically.
        if _is_npu and get_parallel().pp_size == 2:
            return self._pp2_only_send_recv_output_tensors_npu(
                next_first_rank_mb_id,
                next_mb_id,
                mbs,
                mb_metadata,
                last_rank_comm_queue,
                pp_outputs,
            )

        # Order send/recv by pp_rank parity (even: send->recv, odd: recv->send)
        # on every backend. A device send only completes on its own while the
        # peer's per-connection NCCL buffer has free slots (~8 ops over NVLink,
        # ~2 over NET/IB, i.e. any cross-node PP); beyond that it waits for the
        # peer's matching recv, and P2P ops are serialized on one stream per
        # peer pair. With two microbatches in flight, if every rank sends first
        # each rank's output sends queue ahead of the recv its peer's sends
        # need, and the ring deadlocks. Parity gives each adjacent pair one
        # rank that posts its recv first, which breaks the cycle for any
        # pp_size > 1 (an odd ring still has at least one recv-first rank).
        send_first = (get_parallel().pp_rank % 2) == 0

        def _do_send():
            return self._pp_send_output_to_next_stage(
                next_first_rank_mb_id,
                mbs,
                last_rank_comm_queue,
                pp_outputs,
            )

        def _do_recv():
            nonlocal next_pp_outputs, batch_result, d2h_event
            target = mbs[next_mb_id]
            if target is None or target.forward_mode.is_prebuilt():
                return
            target_md = mb_metadata[next_mb_id]
            if target_md is not None and target_md.pd_local_result:
                next_pp_outputs, batch_result, d2h_event = self._pp_make_local_result(
                    target, target_md, next_mb_id
                )
                return
            if _pp_can_skip_output_comm(target):
                next_pp_outputs, batch_result, d2h_event = (
                    self._pp_make_skip_output_result(target, mb_metadata[next_mb_id])
                )
                return
            with torch.profiler.record_function("recv_res_dict_from_prev_stage"):
                tensor_dict, output_recv_event = self._pp_recv_dict_from_prev_stage()
                next_pp_outputs = PPProxyTensors(tensor_dict)
            with self.copy_stream_ctx:
                self.copy_stream.wait_stream(self.schedule_stream)
                if output_recv_event is not None:
                    self.copy_stream.wait_event(output_recv_event)
                batch_result = self._pp_prep_batch_result(
                    target, mb_metadata[next_mb_id], next_pp_outputs
                )
                if get_disagg().disaggregation_mode == "prefill":
                    # Keep the output ring on device, but make the result's
                    # tokens host-readable under the existing d2h_event. A
                    # GPU .tolist() in PD result processing adds a stream sync
                    # even after the output receive has already completed.
                    batch_result.next_token_ids = async_d2h(batch_result.next_token_ids)
                d2h_event = self.device_module.Event()
                if (
                    batch_result.logits_output is not None
                    and batch_result.logits_output.sampling_mask_output is not None
                ):
                    batch_result.copy_done = d2h_event
                    batch_result.copy_to_cpu(
                        return_logprob=target.return_logprob,
                        return_hidden_states=False,
                    )
                else:
                    d2h_event.record(self.device_module.current_stream())

        if send_first:
            send_output_work = _do_send()
            _do_recv()
        else:
            _do_recv()
            send_output_work = _do_send()

        return next_pp_outputs, batch_result, d2h_event, send_output_work

    def _pp2_only_send_recv_output_tensors_npu(
        self: Scheduler,
        next_first_rank_mb_id: int,
        next_mb_id: int,
        mbs: List[ScheduleBatch],
        mb_metadata: List[PPBatchMetadata],
        last_rank_comm_queue: deque[Tuple[torch.Event, PPProxyTensors]],
        pp_outputs: PPProxyTensors | None,
    ) -> Tuple[
        Optional[PPProxyTensors],
        Optional[GenerationBatchResult],
        Optional[torch.Event],
        List[P2PWork],
    ]:
        """NPU-specific output tensor send/recv using batch_isend_irecv.

        Pairs the send of output tensors to the next stage with the recv
        of output tensors from the previous stage in a single
        ``batch_isend_irecv`` call, avoiding the deadlock that can occur
        on HCCL when separate isend/irecv calls block waiting for each
        other.
        """
        next_pp_outputs = None
        d2h_event = None
        batch_result = None
        send_output_work = []

        all_gather_group = self.attn_tp_group

        # ---- Prepare send dict ----
        # On NPU, always send something (full output or a lightweight skip
        # marker) so the peer's recv in batch_isend_irecv always has a
        # matching send.  Without this, SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM
        # would cause asymmetric skip decisions between adjacent ranks
        # (send target and recv target are different micro-batches), leading
        # to deadlock or forcing the user to disable the optimisation
        # entirely (≈10 % throughput loss).
        send_dict: Optional[Dict[str, torch.Tensor]] = None
        if self.pp_group.is_last_rank:
            target_send = mbs[next_first_rank_mb_id]
            if target_send is not None:
                q_event, pp_outputs_to_send = last_rank_comm_queue.popleft()
                if not target_send.forward_mode.is_prebuilt():
                    if _pp_can_skip_output_comm(target_send):
                        send_dict = {"__msg_type__": "output", "__skip__": True}
                    else:
                        self.device_module.current_stream().wait_event(q_event)
                        send_dict = dict(pp_outputs_to_send.tensors)
                        send_dict["__msg_type__"] = "output"
        elif pp_outputs:
            if pp_outputs.tensors.get("__skip__"):
                send_dict = {"__msg_type__": "output", "__skip__": True}
            else:
                send_dict = dict(pp_outputs.tensors)
                send_dict["__msg_type__"] = "output"

        # ---- Determine recv conditions ----
        # NOTE: skip_recv is NOT computed here.  The skip decision is made
        # by the sender (last rank) and communicated via the __skip__
        # marker.  The receiver always participates in the
        # batch_isend_irecv and inspects the marker after recv.
        target_recv = mbs[next_mb_id]
        should_recv = (
            target_recv is not None and not target_recv.forward_mode.is_prebuilt()
        )

        def _handle_recv_dict(recv_dict):
            nonlocal next_pp_outputs, batch_result, d2h_event
            if recv_dict.get("__skip__"):
                # _pp_make_skip_output_result returns next_pp_outputs=None
                # (correct for the non-NPU path where the skip propagates
                # via pp_outputs=None).  On NPU we must propagate the skip
                # marker through the ring, so override it here.
                _, batch_result, d2h_event = self._pp_make_skip_output_result(
                    target_recv, mb_metadata[next_mb_id]
                )
                next_pp_outputs = PPProxyTensors(recv_dict)
            else:
                next_pp_outputs = PPProxyTensors(recv_dict)
                with self.copy_stream_ctx:
                    self.copy_stream.wait_stream(self.schedule_stream)
                    batch_result = self._pp_prep_batch_result(
                        target_recv, mb_metadata[next_mb_id], next_pp_outputs
                    )
                    d2h_event = self.device_module.Event()
                    d2h_event.record(self.device_module.current_stream())

        # ---- Execute communication ----
        if send_dict is not None and should_recv:
            # Paired send + recv via batch_isend_irecv
            with torch.profiler.record_function("send_recv_res_dict"):
                recv_dict = self.pp_group.send_recv_tensor_dict(
                    send_tensor_dict=send_dict,
                    send_all_gather_group=all_gather_group,
                    recv_all_gather_group=all_gather_group,
                )
            _handle_recv_dict(recv_dict)
        elif send_dict is not None:
            # Send only (recv not needed — target is None or prebuilt)
            send_output_work = self._pp_send_dict_to_next_stage(
                send_dict, async_send=True, msg_type="output"
            )
        elif should_recv:
            # Recv only (no send needed)
            with torch.profiler.record_function("recv_res_dict_from_prev_stage"):
                recv_dict, _ = self._pp_recv_dict_from_prev_stage()
            _handle_recv_dict(recv_dict)

        return next_pp_outputs, batch_result, d2h_event, send_output_work

    @scheduler_stage_method(SCHEDULER_STAGE_LAUNCH_BATCH)
    def _pp_launch_batch(
        self: Scheduler,
        mb_id: int,
        cur_batch: ScheduleBatch,
        pp_proxy_tensors: PPProxyTensors,
        mb_metadata: List[Optional[PPBatchMetadata]],
        last_rank_comm_queue: deque,
    ):
        diag = self.pp_bubble_diag
        with torch.profiler.record_function("run_batch"):
            with self.forward_stream_ctx:
                if diag is not None:
                    diag_pre = diag.forward_event()
                self._pp_wait_forward_dependencies()
                if diag is not None:
                    diag_start = diag.forward_event()
                if self._hicache_fence_controller is not None:
                    # Write-back eviction fence (SGLANG_HICACHE_WB_EVICT_RELAXED_FENCE):
                    # covers earlier forwards and the schedule work this one waited on.
                    self._hicache_fence_controller.record_forward_start(
                        self.forward_stream.record_event()
                    )
                set_time_batch(
                    cur_batch.reqs,
                    "set_run_batch_cpu_start_time",
                    trace_only=True,
                )
                if _K31PF_PP_RECSTREAM and pp_proxy_tensors is not None:
                    # Received on the PP comm (or schedule) stream: keep the allocator from
                    # reusing them there before this forward read them. A no-op on CE push ring views.
                    for tensor in pp_proxy_tensors.tensors.values():
                        if isinstance(tensor, torch.Tensor) and not tensor.is_cpu:
                            tensor.record_stream(self.forward_stream)
                result = self.run_batch(cur_batch, pp_proxy_tensors)
                set_time_batch(
                    cur_batch.reqs,
                    "set_run_batch_cpu_end_time",
                    trace_only=True,
                    attrs={"pp_mb_id": mb_id},
                )
                if self._pp_check_proxy_batch and not self.pp_group.is_last_rank:
                    result.pp_hidden_states_proxy_tensors.tensors[
                        pp_decouple.PROXY_BATCH_KEY
                    ] = pp_decouple.proxy_batch_tag(cur_batch)
                pd_local_result = self._pp_pd_local_result(cur_batch)
                mb_metadata[mb_id] = PPBatchMetadata(
                    can_run_cuda_graph=result.can_run_cuda_graph,
                    fwd_batch=_pp_snapshot_forward_batch(cur_batch),
                    verify_out_cache_loc=result.spec_verify_out_cache_loc,
                    fpm_timing=result.fpm_timing,
                    pd_local_result=pd_local_result,
                )
                event = self.device_module.Event()
                event.record(self.device_module.current_stream())
                if pd_local_result:
                    mb_metadata[mb_id].forward_event = event
                if diag is not None:
                    diag.on_forward(
                        pre=diag_pre,
                        start=diag_start,
                        end=diag.forward_event(),
                        new_tokens=cur_batch.extend_num_tokens or 0,
                        cached_tokens=sum(cur_batch.prefix_lens or ()),
                        has_load=cur_batch.hicache_consumer_index >= 0,
                    )
                if self.pp_group.is_last_rank:
                    tensor_dict = self._pp_prepare_tensor_dict(result, cur_batch)
                    ready_event = event
                    if pd_local_result:
                        # Held pp_loop_size - 1 iterations: copy out of buffers a
                        # later forward (a draft CUDA graph replay) reuses.
                        tensor_dict = {
                            key: (
                                value.clone()
                                if isinstance(value, torch.Tensor)
                                else value
                            )
                            for key, value in tensor_dict.items()
                        }
                        ready_event = self.device_module.Event()
                        ready_event.record(self.device_module.current_stream())
                    # (last rank) buffer the outputs for async batch depth
                    last_rank_comm_queue.append(
                        (ready_event, PPProxyTensors(tensor_dict))
                    )
        if self._hicache_fence_controller is not None:
            # The PP loop has no WAR barrier; its proxy or output send makes the
            # schedule stream wait on this forward, so mark that point here.
            self._hicache_fence_controller.record_war_barrier(
                self.schedule_stream.record_event()
            )
        return result, event

    def get_rids(
        self: Scheduler, req_queue: List[Req], is_send: bool, *poll_statuses_group
    ):
        """
        Used by PP, get the required rids with the given poll statuses.
        """
        polls = poll_and_all_reduce_attn_cp_tp_group(
            [req.disagg_kv_sender if is_send else req.kv_receiver for req in req_queue],
            self.attn_cp_cpu_group,
            self.attn_tp_cpu_group,
        )
        rids: List = []
        for poll_statuses in poll_statuses_group:
            rids.append(
                [
                    req.rid if is_send else req.req.rid
                    for req, poll in zip(req_queue, polls)
                    if poll in poll_statuses
                ]
            )
        return tuple(rids) if len(rids) > 1 else rids[0]

    def _pp_pd_get_retract_ids(self: Scheduler, mb_id: int):
        # communicate pre-consensus retracted reqs
        for req in self.disagg_decode_prealloc_queue.retracted_queue:
            # assign retracted reqs to the current microbatch
            if req.retraction_mb_id is None:
                req.retraction_mb_id = mb_id
        curr_retract_rids = [
            req.rid
            for req in self.disagg_decode_prealloc_queue.retracted_queue
            if req.retraction_mb_id == mb_id
        ]
        if self.pp_group.is_first_rank:
            # First rank, get all retracted req ids for the microbatch
            return curr_retract_rids
        else:
            # Other ranks, receive the retracted reqs info from the previous rank and ensure the consensus
            prev_retract_rids = self._pp_recv_pyobj_from_prev_stage()
            return list(set(prev_retract_rids) & set(curr_retract_rids))

    def _pp_pd_get_prealloc_ids(self: Scheduler):
        # communicate pre-consensus prealloc reqs
        if self.pp_group.is_first_rank:
            # First rank, pop the preallocated reqs from the prealloc queue
            good_prealloc_rids, bad_prealloc_rids = self.get_rids(
                self.disagg_decode_prealloc_queue.queue,
                False,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
        else:
            # Other ranks, receive the preallocated reqs info from the previous rank and ensure the consensus
            prev_prealloc_rids = self._pp_recv_pyobj_from_prev_stage()
            prev_good_prealloc_rids, prev_bad_prealloc_rids = prev_prealloc_rids
            curr_good_prealloc_rids, curr_bad_prealloc_rids = self.get_rids(
                self.disagg_decode_prealloc_queue.queue,
                False,
                [KVPoll.WaitingForInput],
                [KVPoll.Failed],
            )
            good_prealloc_rids = list(
                set(prev_good_prealloc_rids) & set(curr_good_prealloc_rids)
            )
            bad_prealloc_rids = list(
                set(prev_bad_prealloc_rids) | set(curr_bad_prealloc_rids)
            )
        # Same abort routing as the prefill bootstrap consensus above.
        aborted_rids = {
            decode_req.req.rid
            for decode_req in self.disagg_decode_prealloc_queue.queue
            if isinstance(decode_req.req.finished_reason, FINISH_ABORT)
        }
        good_prealloc_rids, bad_prealloc_rids = self._route_aborts_to_bad(
            good_prealloc_rids, bad_prealloc_rids, aborted_rids
        )
        return [good_prealloc_rids, bad_prealloc_rids]

    @staticmethod
    def _route_aborts_to_bad(good_rids, bad_rids, aborted_rids):
        """Move aborted rids out of the good (intersection) set and into the
        bad (union) set, so PP consensus fails them uniformly on every rank.

        This also flushes aborted reqs that never reached good/bad consensus
        (e.g. stuck in Bootstrapping with a sender that has no working abort()).
        """
        if not aborted_rids:
            return good_rids, bad_rids
        good_rids = [rid for rid in good_rids if rid not in aborted_rids]
        bad_rids = list(set(bad_rids) | set(aborted_rids))
        return good_rids, bad_rids

    def _pp_pd_get_decode_transferred_ids(self: Scheduler):
        # get the current stage transfer success
        if self.pp_group.is_first_rank:
            transferred_rids = self.get_rids(
                self.disagg_decode_transfer_queue.queue,
                False,
                [KVPoll.Success, KVPoll.Failed],
            )
        # if other ranks, do intersection with the previous rank's transferred rids
        else:
            # 2 (Release): Receive the transferred rids from the previous rank
            # 1. recv previous stage's transferred reqs info
            prev_transferred_rids = self._pp_recv_pyobj_from_prev_stage()
            # 2. get the current stage's transferred reqs info
            curr_transferred_rids = self.get_rids(
                self.disagg_decode_transfer_queue.queue,
                False,
                [KVPoll.Success, KVPoll.Failed],
            )
            # 3. new consensus rids = intersection(previous consensus rids, transfer finished rids)
            transferred_rids = list(
                set(prev_transferred_rids) & set(curr_transferred_rids)
            )
        return transferred_rids

    def process_retract_queue(self: Scheduler, retract_rids: Optional[List[str]]):
        if retract_rids is not None:
            # try to resume retracted requests if there are enough space for another `num_reserved_decode_tokens` decode steps
            resumed_reqs = self.disagg_decode_prealloc_queue.resume_retracted_reqs(
                retract_rids
            )
            self.waiting_queue.extend(resumed_reqs)
            return [req.rid for req in resumed_reqs]
        return None

    def process_prealloc_queue(self: Scheduler, prealloc_rids: Optional[List[str]]):
        if len(self.disagg_decode_prealloc_queue.retracted_queue) > 0:
            # if there are still retracted requests, we do not allocate new requests
            return [[], []]

        if prealloc_rids is not None:
            (
                good_consensus_prealloc_rids,
                bad_consensus_prealloc_rids,
            ) = prealloc_rids
            good_reqs, failed_reqs = self.disagg_decode_prealloc_queue.pop_preallocated(
                pp_good_rids=good_consensus_prealloc_rids,
                pp_bad_rids=bad_consensus_prealloc_rids,
            )
            self.disagg_decode_transfer_queue.extend(good_reqs)
            return [
                [req.req.rid for req in good_reqs],
                [req.req.rid for req in failed_reqs],
            ]
        return None

    def process_decode_transfer_queue(
        self: Scheduler, release_rids: Optional[List[str]]
    ):
        # Resolve held deferred releases every call, independent of release_rids,
        # so ack/timeout-driven releases still fire when no rids are being polled.
        self.disagg_decode_transfer_queue.resolve_deferred_releases()
        if release_rids is not None:
            released_reqs = self.disagg_decode_transfer_queue.pop_transferred(
                release_rids
            )
            if self.enable_hisparse:
                for req in released_reqs:
                    self.hisparse_coordinator.admit_request_direct(req)
            self.waiting_queue.extend(released_reqs)
            return [req.rid for req in released_reqs]
        return None
