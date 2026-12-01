"""S9b two-lane scheduler loop (SGLANG_S9_TWOLANE=1; see sglang.srt.utils.s9_lanes).

Lane A (decode) keeps the overlap loop's round structure: launch round t+1, then process round t once its copy is
done; at most two rounds are in flight. Lane B (prefill) plans, launches and processes one prefill batch at a time.
Both lanes are driven from the scheduler thread; lane A is also served from checkpoints inside the prefill launch.
A prefilled request reaches lane A after lane B processed its result: it is merged into the running batch at the
next round boundary, and lane A's schedule stream waits on lane B's events first. No prefill-decode interval.
"""

from __future__ import annotations

import logging
import os
import time
from collections import deque

import torch

from sglang.srt.observability.req_time_stats import set_schedule_time_batch
from sglang.srt.speculative import post_verify_late_join
from sglang.srt.utils import DynamicGradMode
from sglang.srt.utils import s9_lanes as L

logger = logging.getLogger(__name__)

_LANE_ATTRS = ("result_queue", "batch_record_buf", "batch_record_ct", "last_batch", "_sched_idled")


def _done(item) -> bool:
    cd = getattr(item[1], "copy_done", None)
    return cd is None or cd.query()


# FutureMap attributes that are per forward stream: publish_ready is one event re-recorded by every publish, and the
# next decode round waits on it (resolve_seq_lens_cpu) -- shared, lane A would wait for lane B's prefill forward.
_FM_ATTRS = ("publish_ready", "_publish_fresh")


class _LaneScope:
    def __init__(self, sched, name):
        self.s, self.name = sched, name

    def __enter__(self):
        s = self.s
        self.prev = {k: getattr(s, k) for k in _LANE_ATTRS}
        fm = s.future_map
        self.prev_fm = {k: getattr(fm, k, None) for k in _FM_ATTRS}
        for k, v in s._tl_fm[self.name].items():
            setattr(fm, k, v)
        for k, v in s._tl_ls[self.name].items():
            setattr(s, k, v)
        self.cm = L.lane(self.name, base_stream=s.schedule_stream)
        self.cm.__enter__()
        return self

    def __exit__(self, *exc):
        s = self.s
        try:
            self.cm.__exit__(*exc)
        finally:
            s._tl_ls[self.name] = {k: getattr(s, k) for k in _LANE_ATTRS}
            for k, v in self.prev.items():
                setattr(s, k, v)
            fm = s.future_map
            s._tl_fm[self.name] = {k: getattr(fm, k, None) for k in _FM_ATTRS}
            for k, v in self.prev_fm.items():
                setattr(fm, k, v)
        return False


def _setup(self):
    assert not self.require_mlp_sync, "S9b two-lane: DP attention / MLP sync not supported"
    self._tl_ls = {
        n: {"result_queue": deque(), "batch_record_buf": [None] * 2, "batch_record_ct": 0, "last_batch": None,
            "_sched_idled": False}
        for n in ("A", "B")
    }
    self._tl_fm = {n: {"publish_ready": None, "_publish_fresh": False} for n in ("A", "B")}
    self._tl_handoff = []  # (prefill batch, [events], t_enqueue)
    self._tl_pf_q = deque()  # in-flight prefill batches: (batch, batch.copy(), result)
    # Like the stock overlap loop with consecutive prefills: the next prefill batch is planned and launched while the
    # previous one runs, so lane B has no host gap between batches.
    self._tl_pf_depth = int(os.environ.get("SGLANG_S9_PF_DEPTH", "2"))
    # S9d (S9c 2.3 (a)+(b)): lane B without the WAR barrier on its schedule stream (its forwards are ordered on its
    # own forward stream; a plan of batch N+1 writes no tensor forward N reads) and the handoff's forward event taken
    # at launch: then two prefill batches can be in flight without lane A waiting on a whole prefill
    self._tl_b_nowar = os.environ.get("SGLANG_S9D_B_NOWAR", "0") == "1"
    self._tl_last_A_ev = None
    # S9d: lane A released rows / pages / slots since lane B last planned: (A's latest forward event, the pending
    # post-verify commit marker) at the first release after each A launch; B waits on them before it binds anything
    self._tl_freed = None
    self._tl_freed_at = -1
    self._tl_a_launches = 0
    self._tl_gate_blk_at = -1
    # S9d: pdi-style pacing of the prefill lane (no gate): a new prefill batch only after lane A launched
    # SGLANG_S9_PF_ROUNDS rounds since the previous prefill launch, while the running batch is at least the
    # interval's min bs (the whole-GPU pdi rhythm: same B, rounds per prefill batch = max(N, P_B / D_A))
    self._tl_pf_rounds = int(os.environ.get("SGLANG_S9_PF_ROUNDS", "0"))
    self._tl_pf_launch_at = -(1 << 30)
    self._tl_pf_idle_t = None  # host time lane B's queue went empty (no batch in flight)
    self._tl_n = {"xrec_handoff": 0, "xrec_retract": 0, "a_free_marks": 0, "b_free_waits": 0,
                  "gate_blocked": 0, "reap_deferred": 0}
    _assert_supported(self)
    self._tl_instr = L.LaneInstr(os.environ.get("SGLANG_S9_LANE_INSTR_OUT") or os.environ.get("H2_INSTR_OUT"))
    self._tl_host = {"dec": 0.0, "dec_nested": 0.0, "pf_plan": 0.0, "pf_launch": 0.0, "pf_proc": 0.0, "idle": 0.0,
                     "n_nested": 0, "n_dec": 0, "n_pf": 0}
    self._tl_last_stats = time.time()
    self._tl_in_nested = False

    # Target prefill forward: checkpoints on, and the per-forward host attributes it sets are learned.
    mr = self.tp_worker.model_runner
    roots = [mr, mr.attn_backend, mr.model]
    orig_fwd = mr.forward

    def fwd(forward_batch, *a, **k):
        fm = forward_batch.forward_mode
        if L.current_lane() == "B" and fm.is_extend() and not fm.is_target_verify():
            L.S.ckpt_ok = True
            L.checkpoint()  # before the forward sets any per-forward state
            before = L.learn_begin(roots)
            try:
                out = orig_fwd(forward_batch, *a, **k)
            finally:
                L.learn_end(before, roots)
            L.checkpoint()  # after it (the draft extend and sampling of this prefill launch come next)
            L.S.ckpt_ok = False
            return out
        return orig_fwd(forward_batch, *a, **k)

    mr.forward = fwd
    L.S.ckpt_fn = lambda: _nested_decode(self)

    # The unified pool settles "the in-flight forward" before it relocates pages (urgent flush, float make_room,
    # hole compaction). Two lanes have two in-flight forwards: hand it an event that fires when both lanes' latest
    # forwards have (a join on a primary-context stream), so a relocation never races the other lane.
    alloc = self.token_to_kv_pool_allocator
    if hasattr(alloc, "set_latest_forward_done_event"):
        orig_set = alloc.set_latest_forward_done_event
        last = {"A": None, "B": None}
        join = torch.cuda.Stream()

        def set_latest(ev):
            ln = L.current_lane()
            if ln in last and ev is not None:
                last[ln] = ev
            evs = [e for e in last.values() if e is not None]
            if ev is None or len(evs) <= 1:
                return orig_set(ev)
            for e in evs:
                L.raw_wait_event(e, join)
            je = torch.cuda.Event()
            L.raw_record(je, join)
            return orig_set(je)

        alloc.set_latest_forward_done_event = set_latest

    # The token / state allocators keep their free lists as device tensors (alloc slices them, free concatenates on
    # the current stream): one lane's op must not read a list the other lane's stream has not produced yet. Every
    # allocator call waits (on device) for the other lane's last allocator call. The calls are cheap schedule-stream
    # work; a lane's schedule stream is never behind a whole forward when it allocates or frees.
    for obj in {id(o): o for o in (self.token_to_kv_pool_allocator,
                                   getattr(self.token_to_kv_pool_allocator, "state_slots", None)) if o is not None}.values():
        _order_allocator(obj, lambda: _note_a_free(self))
    # S9d: row frees on lane A count as releases (finish, retract, abort all reach free_rows)
    rt = self.req_to_token_pool
    for tbl in {id(o): o for o in (rt, getattr(rt, "requests", None)) if o is not None and hasattr(o, "free_rows")}.values():
        orig_fr = tbl.free_rows

        def free_rows(rows, _f=orig_fr):
            _note_a_free(self)
            return _f(rows)

        tbl.free_rows = free_rows
    _patch_reap()

    # Cross-lane couplings of the late-joined post-verify commit: lane B binds rows / slots that only lane B freed
    # unless lane A freed some since the last prefill (then the prefill plan waits on lane A first, see _pf_plan).
    orig_wait = post_verify_late_join.wait

    def lj_wait(site, stream=None):
        if L.current_lane() == "B" and site in ("row_bind", "slot_alloc"):
            return False
        return orig_wait(site, stream)

    post_verify_late_join.wait = lj_wait
    G = post_verify_late_join.FreeListGuard
    orig_freed = G.freed

    def freed(self_, *, free_len_before):
        if L.current_lane() == "B":
            return
        return orig_freed(self_, free_len_before=free_len_before)

    G.freed = freed

    # A prefill joins the decode's pending mamba commit (stock: same stream, so the next decode round needs no join of
    # its own). Two lanes: the join would stall lane B by up to a round AND clear the flag lane A's next round joins on.
    from sglang.srt.speculative.eagle_post_verify_graphs import EaglePostVerifyGraphs

    orig_join = EaglePostVerifyGraphs.join

    def pv_join(self_):
        if L.current_lane() == "B":
            return
        return orig_join(self_)

    EaglePostVerifyGraphs.join = pv_join
    logger.info("S9b two-lane scheduler loop: lanes %s", L.S.sm or L._SMS)
    L._log(L.input_pool_report())


_ALLOC_OPS = ("alloc", "alloc_extend", "alloc_decode", "free", "free_segment", "free_page_ids", "free_group_end",
              "merge_and_sort_free", "clear")
_SYNC_CKPT = os.environ.get("SGLANG_S9D_SYNC_CKPT", "0") == "1"
_FREE_OPS = ("free", "free_segment", "free_page_ids", "free_group_end", "merge_and_sort_free")


def _assert_supported(self):
    """S9c T5-9: single-slot structures the two lanes would break must be off."""
    bad = [k for k in ("SGLANG_Q35MF_SPEC_RELAY_BYPASS", "SGLANG_PERFLL_HOST_WAIT_EVENTS", "SGLANG_PERFLL_HOST_OUT_POOL",
                       "SGLANG_ENABLE_OVERLAP_PLAN_STREAM") if os.environ.get(k, "0").lower() not in ("", "0", "false")]
    assert not bad, f"S9b two-lane: unsupported with {bad}"
    assert not getattr(self, "enable_unified_memory", False), "S9b two-lane: unified memory pool unsupported"
    assert self._tl_pf_depth == 1 or self._tl_b_nowar, "S9b two-lane: SGLANG_S9_PF_DEPTH > 1 needs SGLANG_S9D_B_NOWAR=1"


def _note_a_free(self):
    """Lane A released something (rows, pages, state slots): its in-flight round may still read / write it and a
    pending post-verify commit may still write its state. Lane B waits on these before it next binds (_pf_plan)."""
    if L.current_lane() != "A" or self._tl_freed_at == self._tl_a_launches:
        return
    self._tl_freed_at = self._tl_a_launches
    self._tl_freed = (self._tl_last_A_ev, post_verify_late_join._pending_marker())
    self._tl_n["a_free_marks"] += 1


def _patch_reap():
    """S9c T5-1 (2): free a parked Mamba tracking slot only once its D2H completed (query), never synchronize the host
    on it: the copy may be queued behind lane A's in-flight round, and 'two steps later' counts lane-B steps only."""
    try:
        from sglang.srt.mem_cache.unified_cache.components import mamba as M
    except Exception:
        return
    C = getattr(M, "MambaComponent", None)
    if C is None or getattr(C, "_s9d_reap", False) or not hasattr(C, "reap_parked_slots"):
        return
    orig = C.reap_parked_slots

    def reap(self_, *, force: bool = False):
        if force or not self_._parked:
            return orig(self_, force=force)
        self_._step += 1
        keep = []
        storage, sub_pool = self_._state()
        for step, slot, done in self_._parked:
            if step <= self_._step - 2 and done.query():
                storage.free_state_slots(sub_pool, slot)
            else:
                keep.append((step, slot, done))
        self_._parked = keep

    C.reap_parked_slots = reap
    C._s9d_reap = True


def _order_allocator(obj, on_free=None) -> None:
    last = {"ev": None, "lane": None}

    def wrap(f, name):
        def w(*a, **k):
            ln = L.current_lane()
            if ln is not None and last["ev"] is not None and last["lane"] not in (None, ln):
                L.raw_wait_event(last["ev"], torch.cuda.current_stream())
            if ln is not None:
                # the free-list tensors the other lane built must not return to their stream's cache while this
                # lane's stream still reads them (caching-allocator reuse); same for the ids handed in (S9d: a tree
                # value the other lane made, freed here and dropped right after)
                cur = torch.cuda.current_stream()
                for nm in ("free_pages", "release_pages", "staged_pages", "free_slots"):
                    t = obj.__dict__.get(nm)
                    if isinstance(t, torch.Tensor) and t.is_cuda:
                        t.record_stream(cur)
                    elif isinstance(t, (list, tuple)):
                        for x in t:
                            if isinstance(x, torch.Tensor) and x.is_cuda:
                                x.record_stream(cur)
                for x in a:
                    if isinstance(x, torch.Tensor) and x.is_cuda:
                        x.record_stream(cur)
                if on_free is not None and name in _FREE_OPS:
                    on_free()
            try:
                return f(*a, **k)
            finally:
                if ln is not None:
                    ev = torch.cuda.Event()
                    L.raw_record(ev, torch.cuda.current_stream())
                    last["ev"], last["lane"] = ev, ln

        return w

    for n in _ALLOC_OPS:
        f = getattr(obj, n, None)
        if callable(f):
            setattr(obj, n, wrap(f, n))


def _dec_has_work(self) -> bool:
    rb = self.running_batch
    return bool(self._tl_handoff) or (rb is not None and not rb.is_empty() and not rb.is_prefill_only)


def _dec_queue(self):
    return self.result_queue if L.current_lane() == "A" else self._tl_ls["A"]["result_queue"]


def _dec_ready(self) -> bool:
    q = _dec_queue(self)
    if len(q) >= 2:
        return _done(q[0])
    if len(q) == 1:
        return _dec_has_work(self) or _done(q[0])
    return _dec_has_work(self)


def _merge_handoff(self):
    if not self._tl_handoff:
        return
    cur = torch.cuda.current_stream()
    now = time.perf_counter()
    a_streams = [cur, L.twin(self.forward_stream)]
    for batch, evs, t_enq in self._tl_handoff:
        for ev in evs:
            L.raw_wait_event(ev, cur)
        # S9d: lane B allocated these tensors; lane A reads them (merge cat now, later rounds if adopted). Mark the
        # blocks used by lane A's streams, or the host free right after the merge hands them back to lane B's cache
        # while lane A's reads are still queued (behind its WAR barrier) and B's next allocation overwrites them.
        self._tl_n["xrec_handoff"] += L.record_on(L.cuda_tensors(batch), a_streams)
        rb = self.running_batch
        if rb.is_empty():
            self.running_batch = batch
        else:
            rb.merge_batch(batch)
        self._tl_instr.note({"handoff": batch.batch_size(), "wait_ms": round((now - t_enq) * 1e3, 3), "t": round(time.time(), 4)})
    self._tl_handoff = []


def _dec_launch(self) -> bool:
    _merge_handoff(self)
    rb = self.running_batch
    n0 = rb.batch_size()
    rb.filter_batch()
    if rb.batch_size() < n0:
        rb.batch_is_full = False
    batch = None
    if not rb.is_empty() and not rb.is_prefill_only:
        before = {id(r) for r in rb.reqs}
        b = self.update_running_batch(rb)
        batch = b if b is not None and not b.is_empty() else None
        back = [r for r in self.waiting_queue if id(r) in before]
        if back:  # retracted: lane B reads (and drops) what lane A left on them
            bst = [L.twin(self.schedule_stream, "B"), L.twin(self.forward_stream, "B")]
            self._tl_n["xrec_retract"] += L.record_on(L.cuda_tensors(back), bst)
    if batch is None:
        return False
    batch = self.ngram_embedding_manager.prepare_for_forward(batch, chunked_req=None)
    set_schedule_time_batch(batch)
    fwd = L.twin(self.forward_stream)
    tok = self._tl_instr.begin(fwd)
    result = self.run_batch(batch)
    self._apply_war_barrier()
    ev = torch.cuda.Event()
    L.raw_record(ev, fwd)
    self._tl_last_A_ev = ev
    self._tl_a_launches += 1
    self._tl_instr.end(tok, fwd, "A", batch, nested=int(self._tl_in_nested))
    self.result_queue.append((batch.copy(), result))
    self.launch_batch_sample_if_needed(result, batch)
    self.last_batch = batch
    self._tl_host["n_dec"] += 1
    if getattr(self, "_s10_gate", None) is not None:
        self._arm_prefill_decode_interval(batch)  # S10 window stats
    return True


def _dec_process(self):
    b, r = self.result_queue.popleft()
    self.process_batch_result(b, r)


def _decode_service(self) -> bool:
    did = False
    with _LaneScope(self, "A"):
        for _ in range(4):
            q = self.result_queue
            if q and (len(q) >= 2 or not _dec_has_work(self)):
                if not _done(q[0]):
                    break
                if len(q) == 1 and not _dec_has_work(self):
                    # no round carries the late join: finish the commit before the results free its rows
                    post_verify_late_join.sync("idle_pass")
                _dec_process(self)
                did = True
                continue
            if len(q) <= 1 and _dec_has_work(self):
                if _dec_launch(self):
                    did = True
                    continue
                if q and _done(q[0]):
                    _dec_process(self)
                    did = True
                    continue
            break
    return did


def _nested_decode(self) -> bool:
    """Checkpoint inside a lane-B prefill launch: serve lane A if it is ready, keeping lane B's host state."""
    if not _dec_ready(self):
        return False
    if _SYNC_CKPT:  # debug: lane B's GPU idle while the nested lane-A work runs
        torch.cuda.current_stream().synchronize()
    t0 = time.perf_counter()
    saved = L.save_transient()
    runners = [self.tp_worker.model_runner]
    dw = getattr(self.model_worker, "_draft_worker", None)
    dr = getattr(dw, "draft_runner", None) if dw is not None else None
    if dr is not None:
        runners.append(dr)
    ev_saved = [(r_, getattr(r_, "shared_read_done_event", None)) for r_ in runners]
    ldc = getattr(self.tp_worker, "hicache_layer_transfer_counter", None)
    ci = getattr(ldc, "consumer_index", None)
    for r_, _ in ev_saved:
        r_.shared_read_done_event = None
    self._tl_in_nested = True
    try:
        did = _decode_service(self)
    finally:
        self._tl_in_nested = False
        for r_, e_ in ev_saved:
            r_.shared_read_done_event = e_
        if ldc is not None and ldc.consumer_index != ci:
            ldc.consumer_index = ci  # S9c #5: a nested lane-A forward must not move lane B's layer-load consumer
        L.restore_transient(saved)
        self._tl_host["dec_nested"] += time.perf_counter() - t0
        self._tl_host["n_nested"] += 1
    return did


def _pf_plan(self):
    self.process_pending_chunked_abort()
    self._process_hicache_events()
    if self.chunked_req is not None and self.chunked_req.extend_end > self.chunked_req.prefix_len:
        self.stash_chunked_request(self.chunked_req)
    if not self.waiting_queue and self.chunked_req is None:
        return None
    gate = getattr(self, "_s10_gate", None)
    if (gate is not None and gate.gate and (not self.running_batch.is_empty() or self._tl_handoff)
            and gate.usage_fn() >= gate.threshold):
        # S10 memory-gated admission, as on the whole GPU (MemGatedPrefillAdmission.should_defer): no prefill while
        # device KV usage is at the gate, continuations of a chunked request included (S9b let those run: usage
        # reached 0.99 vs <= 0.94 whole-GPU)
        if self._tl_gate_blk_at != self._tl_a_launches:  # count once per decode round, like the whole-GPU loop
            self._tl_gate_blk_at = self._tl_a_launches
            gate._win["blocked"] += 1
            gate.totals["blocked"] += 1
            self._tl_n["gate_blocked"] += 1
        return None
    if self._tl_pf_rounds > 0 and not (gate is not None and gate.gate):
        rb = self.running_batch
        n_run = rb.batch_size() + sum(b.batch_size() for b, _, _ in self._tl_handoff)
        if (n_run >= (self.prefill_decode_interval_min_bs or 0)
                and self._tl_a_launches - self._tl_pf_launch_at < self._tl_pf_rounds):
            return None
    f = self._tl_freed
    if f is not None:
        # rows / slots / pages lane A released may still be read by the round in flight then or written by the
        # commit pending then (free-time events, S9d: retract / abort included, not only finished requests)
        cur = torch.cuda.current_stream()
        for ev in f:
            if ev is not None and not ev.query():
                L.raw_wait_event(ev, cur)
                self._tl_n["b_free_waits"] += 1
        self._tl_freed = None
    plan = self.get_new_batch_prefill(self.running_batch)
    self.running_batch = plan.running_batch
    batch = plan.batch_to_run
    if batch is None:
        return None
    batch = self.ngram_embedding_manager.prepare_for_forward(batch, chunked_req=self.chunked_req)
    if batch is not None:
        set_schedule_time_batch(batch)
    return batch


def _pf_launch(self, batch):
    fwd = L.twin(self.forward_stream)
    tok = self._tl_instr.begin(fwd)
    t0 = time.perf_counter()
    n0 = self._tl_host["dec_nested"]
    self._tl_pf_launch_at = self._tl_a_launches
    result = self.run_batch(batch)
    if self._tl_b_nowar:
        r_ = self.model_worker.last_shared_read_runner
        if r_ is not None:
            r_.shared_read_done_event = None  # never left for lane A's next barrier
    else:
        self._apply_war_barrier()
    self._tl_instr.end(tok, fwd, "B", batch)
    cp = batch.copy()
    self.launch_batch_sample_if_needed(result, batch)
    fev = None
    if self._tl_b_nowar:  # handoff: this batch's forward + sampling, not a later batch's queued behind it
        fev = torch.cuda.Event()
        L.raw_record(fev, fwd)
    self._tl_pf_q.append((batch, cp, result, fev))
    self.last_batch = batch
    if getattr(self, "_s10_gate", None) is not None:
        self._arm_prefill_decode_interval(batch)  # S10 window stats
    self._tl_host["pf_launch"] += (time.perf_counter() - t0) - (self._tl_host["dec_nested"] - n0)
    self._tl_host["n_pf"] += 1


def _pf_process(self, batch, cp, result, fev=None):
    self.process_batch_result(cp, result)
    early = [r for r in batch.reqs if r.finished() and len(r.output_ids) < r.sampling_params.max_new_tokens
             and not isinstance(r.finished_reason, type(None)) and "ABORT" not in type(r.finished_reason).__name__
             and len(r.output_ids) <= 1 < r.sampling_params.max_new_tokens]
    if early:  # a request with more tokens to go finished at its prefill: a lane bug, never expected
        self._tl_instr.note({"pf_early_finish": len(early), "reasons": sorted({repr(r.finished_reason)[:80] for r in early}),
                             "t": round(time.time(), 4)})
        logger.warning("[s9b] %d requests finished at prefill with max_new_tokens > 1: %s", len(early),
                       sorted({repr(r.finished_reason)[:80] for r in early})[:3])
    excl = [r for r in (self.chunked_req, batch.chunked_req) if r is not None]
    n0 = batch.batch_size()
    batch.filter_batch(reqs_to_exclude=excl)
    if batch.batch_size() < n0:
        self.running_batch.batch_is_full = False
    if not batch.is_empty():
        evs = [] if fev is None else [fev]
        for st in ((L.twin(self.forward_stream),) if fev is None else ()) + (torch.cuda.current_stream(),):
            ev = torch.cuda.Event()
            L.raw_record(ev, st)
            evs.append(ev)
        self._tl_handoff.append((batch, evs, time.perf_counter()))


def _prefill_service(self) -> bool:
    did = False
    q = self._tl_pf_q
    t_proc = None
    while q and _done((q[0][1], q[0][2])):
        t0 = time.perf_counter()
        with _LaneScope(self, "B"):
            _pf_process(self, *q.popleft())
        t_proc = time.perf_counter() - t0
        self._tl_host["pf_proc"] += t_proc
        did = True
    if len(q) >= self._tl_pf_depth:
        return did
    t0 = time.perf_counter()
    with _LaneScope(self, "B"):
        batch = _pf_plan(self)
        t_plan = time.perf_counter() - t0
        self._tl_host["pf_plan"] += t_plan
        if batch is not None:
            # S9d: host time from noticing the previous batch done to this launch (lane B's GPU idles meanwhile)
            self._tl_instr.note({"pfh": [round(1e3 * (t_proc or 0.0), 2), round(1e3 * t_plan, 2),
                                         round(1e3 * (time.perf_counter() - self._tl_pf_idle_t), 2)
                                         if self._tl_pf_idle_t else None], "t": round(time.time(), 4)})
            _pf_launch(self, batch)
            did = True
    if not q:
        if self._tl_pf_idle_t is None:
            self._tl_pf_idle_t = time.perf_counter()
    else:
        self._tl_pf_idle_t = None
    return did


def _stats(self):
    now = time.time()
    if now - self._tl_last_stats < 5.0:
        return
    self._tl_last_stats = now
    rec = {"host": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self._tl_host.items()},
           "lanes": dict(L.S.stats), "t": round(now, 3), "n_learned": len(L.S.learned), "xlane": dict(L.S.xlane),
           "s9d": dict(self._tl_n)}
    self._tl_instr.note(rec)


@DynamicGradMode()
def event_loop_twolane(self):
    _setup(self)
    self.enable_skip_finishing_decode = True
    instr = self._tl_instr
    while True:
        if self.gracefully_exit:
            break
        self.ingest_requests()
        if self._engine_paused:
            self._record_scheduler_state_for_paused_engine()
            continue
        t0 = time.perf_counter()
        busy = False
        q = self._tl_pf_q
        # S9d: a finished prefill batch is processed and the next one planned / launched first: lane B's GPU is idle
        # until then (one batch in flight), lane A has up to two rounds queued
        pf_first = bool(q) and _done((q[0][1], q[0][2]))
        if pf_first:
            busy |= _prefill_service(self)
            t0 = time.perf_counter()
        if _dec_ready(self):
            busy |= _decode_service(self)
            self._tl_host["dec"] += time.perf_counter() - t0
        if not pf_first:
            busy |= _prefill_service(self)
        instr.harvest()
        _stats(self)
        idle = (not self._tl_pf_q and not _dec_has_work(self)
                and not self._tl_ls["A"]["result_queue"] and not self.waiting_queue and self.chunked_req is None)
        if idle:
            post_verify_late_join.sync("idle_pass")
            self._sched_idled = True
            self.on_idle()
        elif not busy:
            t1 = time.perf_counter()
            time.sleep(0.00005)
            self._tl_host["idle"] += time.perf_counter() - t1
