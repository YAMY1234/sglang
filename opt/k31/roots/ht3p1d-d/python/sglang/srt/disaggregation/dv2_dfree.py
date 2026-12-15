# dv2 DFREE v0.4 (v0.1 DV2R339.2 refuted in LWAW1 try 3; v0.2 DV2R340.2, 12-06 PST; v0.3 DV2R346.1, 12-07 PST: page ids cloned
# (REVIEW_DFREE R3) and decode-retraction frees pass through (REVIEW_DFREE_VERIFY NEW-1 / R4); v0.4 DV2R346.2, 12-07 PST: fail
# closed (REVIEW_DFREE N2 / N3, LEAD 12-07 00:02:05); Claude Code; VR200 internal; default off; plain ASCII; host code only).
"""H-LAND-WAW ordering fix candidate for the PD decode side: hold freed rows, KDA / mamba slots and KV pages until the
forward stream has passed the point where they were freed.

Hazard (NOTE_LWAW1): in the overlap loop, a request A that finished in batch N is freed while batch N+1, which still holds A,
is queued or running on the forward stream. The next preallocation can hand A's request row, mamba slot or KV pages to a new
request B and send them to the prefill, whose RDMA writes for B are not ordered behind N+1's writes for A.

Why v0.1 failed (M, LWAW1 try 3 B1): it released a hold when its event's query() was True, checked at each rank's own wall
time (at every free, available_size() and pop_preallocated). The two TP ranks' free lists drifted apart, rank 1 allocated a
room rank 0 never did, and the TP poll all-reduce aborted.

v0.2 rule: every decision is taken at a point every TP rank reaches in the same order with the same state.
  * A free is held (not returned to its allocator) and tagged with the number of process_batch_result calls started so far.
    A CUDA event is recorded on the forward stream at the free, after every batch queued before it (leg A; in the overlap order
    that includes the stale N+1, in the grammar order the stale N+1 is launched after the free and only leg B covers it).
  * Holds are released only (a) at the exit of a process_batch_result call n: every hold tagged <= n - 1, i.e. made before
    call n began, when the batch that was in flight at its free has been processed (leg B: that call host-synced the batch's
    copy_done, which joins the forward stream and side_stream_done, the aux BSIDE stream); and (b) at on_idle (no batch launched and
    none in flight): every hold. Before each release the host waits on the hold's event (ev.synchronize(), never query()), so
    the result does not depend on GPU progress; normally the event is already complete and the wait is zero.
  * The rig toggle is the request id, not a file: with K31_DV2_DFREE_RID=<p1>[,<p2>..] set, frees are held only while the
    newest request added to the prealloc queue (DecodePreallocQueue.add, fed by the broadcast input every rank receives in the
    same order) has a rid starting with one of the prefixes. Unset: always hold.
  * Frees made inside sched.update_running_batch (decode retraction) pass through (v0.3): retract_decode loops until
    check_decode_mem sees the space, so a held free would retract up to all but one request. The next preallocation comes only in
    the next loop iteration, after this iteration's result processing synced the in-flight batch (both legs); before that the only
    taker is prepare_for_decode, whose writes queue on the forward stream behind the in-flight batch; decode never reallocates rows
    or slots. Every TP rank runs update_running_batch at the same point.
  * Fail closed (v0.4): any exception inside DFREE (a failed event wait at a release, a failed copy or hold at a free, a failed
    toggle read) prints one ERROR line and propagates; every later wrapped free and release point raises too. No rank passes
    frees through on its own while its peers hold (that splits the TP ranks' free lists, the v0.1 failure shape), and no id whose
    event wait failed goes back to its allocator (the GPU may not have passed the free; a CUDA error is sticky anyway).
  * No collective, no query(), no file read, no clock in any decision. Clocks feed only the printed timings.
Known gaps: writes on a stream that neither the forward stream nor the copy_done join covers (none found on the r32fg D, REVIEW_DFREE
Q2; hisparse / offload / HiCache unread, the ARMED class check refuses them); a retracted request
re-added with an older phase's rid flips the toggle back (rank-identically); holds wait one extra result-processing step, so
at full slots fewer rows / slots are free at each preallocation (the price this rig measures).

Words (environment):
  K31_DV2_DFREE=1              arm (wrap the allocators and the two release points)
  K31_DV2_DFREE_RID=<p,..>     rig toggle by rid prefix (above); unset = always hold
  K31_DV2_DFREE_SEC=<s>        summary period (default 30)
Wrapped (instance attributes): req_to_token_pool.free_rows (rows), its mamba_allocator.free (slots; the index tensor is
cloned when held, since callers pass views of the ping-pong mapping), the token allocator's _release_page_ids (pages) or else
its free (index cloned; v0.3 clones page ids too), sched.process_batch_result and sched.on_idle (release points),
sched.update_running_batch (retraction pass-through, v0.3), disagg_decode_prealloc_queue.add (the
toggle), disagg_decode_transfer_queue.has_pending_deferred_releases (True while holds exist; the stock contract for held
releases, so the idle leak check waits).
Lines: 'DV2_DFREE ARMED v0.3 ...' once per rank; 'DV2_DFREE TOGGLE v0.3 r=.. on=.. calls=.. pend=.. rid=..' at each flip; 'DV2_DFREE v0.3 r=.. on=.. calls=.. def_row=.. def_slot=.. def_page=..
rel=.. pass=.. pend=.. pend_max=.. hold_ms_max=.. sync_ms_max=.. sync_ms_sum=.. rpass=..' per period (rpass: the pass-throughs made
inside update_running_batch, a subset of pass); 'DV2_DFREE ERROR ...' once, then the exception propagates (v0.4 fail closed; v0.3
and older let new frees pass through on the failing rank). A keyword argument to a wrapped free raises TypeError (N4, unchanged).
"""

import os
import time
from collections import deque

VERSION = "v0.4"
ENABLED = os.environ.get("K31_DV2_DFREE", "0") == "1"


class _State:
    def __init__(self):
        self.q = deque()  # (tag, event, kind, release_fn, payload, t_free)
        self.n = {"def_row": 0, "def_slot": 0, "def_page": 0, "rel": 0, "pass": 0, "pend_max": 0, "rpass": 0}
        self.passthru = 0  # > 0 while inside update_running_batch (decode retraction): frees pass through
        self.hold_ms_max = 0.0
        self.sync_ms_max = 0.0
        self.sync_ms_sum = 0.0
        rid = os.environ.get("K31_DV2_DFREE_RID", "")
        self.rid_pfx = tuple(p for p in rid.split(",") if p) or None
        self.on = self.rid_pfx is None  # with a rid toggle: off until a matching request is added
        self.started = 0  # process_batch_result calls started
        self.period = float(os.environ.get("K31_DV2_DFREE_SEC", "30"))
        self.last = time.monotonic()
        self.rank = -1
        self.stream = None
        self.new_event = None
        self.out = None
        self.dead = False  # install-time only (a release point or the toggle hook missing: rank-identical pass-through)
        self.err = None  # v0.4: first failure; once set, every wrapped free and release point raises
        self.clone = None


S = None


def _release(max_tag):
    """Return every hold tagged <= max_tag to its allocator, in hold order, each after its event is complete."""
    _alive()  # v0.4 sticky release
    q = S.q
    while q and q[0][0] <= max_tag:
        tag, ev, kind, fn, payload, t = q.popleft()
        t0 = time.monotonic()
        try:
            ev.synchronize()
        except Exception as e:  # noqa: BLE001
            _fail("sync." + kind, e)
            raise  # N2 fail closed: these ids are never returned (the wait failed)
        t1 = time.monotonic()
        fn(payload)  # the allocator's own free; an exception here is the stock path's exception
        S.n["rel"] += 1
        s_ms = (t1 - t0) * 1000.0
        S.sync_ms_sum += s_ms
        if s_ms > S.sync_ms_max:
            S.sync_ms_max = s_ms
        h_ms = (t1 - t) * 1000.0
        if h_ms > S.hold_ms_max:
            S.hold_ms_max = h_ms


def _tick():
    now = time.monotonic()
    if now - S.last < S.period:
        return
    S.last = now
    S.out("DV2_DFREE %s r=%d on=%d calls=%d def_row=%d def_slot=%d def_page=%d rel=%d pass=%d pend=%d pend_max=%d hold_ms_max=%.1f "
          "sync_ms_max=%.3f sync_ms_sum=%.1f rpass=%d" % (
              VERSION, S.rank, int(S.on and not S.dead), S.started, S.n["def_row"], S.n["def_slot"], S.n["def_page"], S.n["rel"],
              S.n["pass"], len(S.q), S.n["pend_max"], S.hold_ms_max, S.sync_ms_max, S.sync_ms_sum, S.n["rpass"]))


def _hold(kind, fn, payload):
    ev = S.new_event()
    if S.stream is not None:
        ev.record(S.stream)
    else:
        ev.record()
    S.q.append((S.started, ev, kind, fn, payload, time.monotonic()))
    S.n["def_" + kind] += 1
    if len(S.q) > S.n["pend_max"]:
        S.n["pend_max"] = len(S.q)


def _fail(where, e):
    if S.err is None:
        S.err = "%s %s: %s" % (where, type(e).__name__, str(e)[:200])
        S.out("DV2_DFREE ERROR " + S.err)


def _alive():
    if S.err is not None:
        raise RuntimeError("DV2_DFREE %s failed earlier, fail closed: %s" % (VERSION, S.err))


def _free_wrapper(kind, orig, copy):
    """kind row / slot / page; copy(payload) -> what to keep (list copy or tensor clone)."""

    def wrapped(*args):
        _alive()  # v0.4 sticky free
        if S.on and not S.dead and not S.passthru:
            try:
                payload = tuple(copy(a) for a in args)
                _hold(kind, lambda p: orig(*p), payload)
                return None
            except Exception as e:  # noqa: BLE001
                _fail("free." + kind, e)
                raise  # N3 fail closed: no pass-through on this rank alone
        S.n["pass"] += 1
        if S.passthru:
            S.n["rpass"] += 1
        return orig(*args)

    return wrapped


def _pbr_wrapper(orig):
    def process_batch_result(*a, **k):
        S.started += 1
        n = S.started
        try:
            return orig(*a, **k)
        finally:
            _release(n - 1)  # holds made before call n began: the batch in flight at their free is processed now
            _tick()

    return process_batch_result


def _urb_wrapper(orig):
    def update_running_batch(*a, **k):
        S.passthru += 1  # decode retraction needs its frees at once (check_decode_mem loop)
        try:
            return orig(*a, **k)
        finally:
            S.passthru -= 1

    return update_running_batch


def _idle_wrapper(orig):
    def on_idle(*a, **k):
        _release(float("inf"))  # no batch launched and none in flight
        _tick()
        return orig(*a, **k)

    return on_idle


def _add_wrapper(orig):
    def add(req, *a, **k):
        try:
            rid = str(getattr(req, "rid", ""))
            on = rid.startswith(S.rid_pfx)
            if on != S.on:
                S.out("DV2_DFREE TOGGLE %s r=%d on=%d calls=%d pend=%d rid=%s" % (VERSION, S.rank, int(on), S.started, len(S.q), rid[:64]))
            S.on = on
        except Exception as e:  # noqa: BLE001
            _fail("add", e)
            raise  # v0.4 fail closed: a toggle state lost on one rank splits the ranks
        return orig(req, *a, **k)

    return add


def _rank_of(sched):
    r = getattr(sched, "tp_rank", None)
    if r is not None:
        return int(r)
    try:
        from sglang.srt.runtime_context import get_parallel
        return int(get_parallel().tp_rank)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:  # noqa: BLE001
        pass
    return -1


def install(sched, new_event=None, clone=None, out=None, period=None):
    """Wrap the D scheduler's allocators, its two release points and the toggle. Returns the state."""
    global S
    S = _State()
    S.out = out if out is not None else (lambda s: print(s, flush=True))
    if period is not None:
        S.period = float(period)
    if new_event is None or clone is None:
        import torch
        new_event = new_event or torch.cuda.Event
        clone = clone or (lambda t: t.clone())
    S.new_event, S.clone = new_event, clone
    S.stream = getattr(sched, "forward_stream", None)
    S.rank = _rank_of(sched)
    parts = []
    if not callable(getattr(sched, "process_batch_result", None)) or not callable(getattr(sched, "on_idle", None)):
        S.dead = True  # no release point: never hold
        parts.append("release=MISSING(pass-through)")
    else:
        sched.process_batch_result = _pbr_wrapper(sched.process_batch_result)
        sched.on_idle = _idle_wrapper(sched.on_idle)
        parts.append("release=pbr+idle")
    pool = getattr(sched, "req_to_token_pool", None)
    if pool is not None and callable(getattr(pool, "free_rows", None)):
        pool.free_rows = _free_wrapper("row", pool.free_rows, lambda x: list(x))
        parts.append("rows=%s" % type(pool).__name__)
    else:
        parts.append("rows=SKIP")
    ma = getattr(pool, "mamba_allocator", None)
    if ma is not None and callable(getattr(ma, "free", None)):
        ma.free = _free_wrapper("slot", ma.free, lambda t: S.clone(t))
        parts.append("slots=%s" % type(ma).__name__)
    else:
        parts.append("slots=SKIP")
    ta = getattr(sched, "token_to_kv_pool_allocator", None)
    if ta is not None and callable(getattr(ta, "_release_page_ids", None)):
        ta._release_page_ids = _free_wrapper("page", ta._release_page_ids, lambda t: S.clone(t))  # R3: cloned (r32fg callers pass fresh temporaries, CR)
        parts.append("pages=%s._release_page_ids" % type(ta).__name__)
    elif ta is not None and callable(getattr(ta, "free", None)):
        ta.free = _free_wrapper("page", ta.free, lambda t: S.clone(t))
        parts.append("pages=%s.free" % type(ta).__name__)
    else:
        parts.append("pages=SKIP")
    pq = getattr(sched, "disagg_decode_prealloc_queue", None)
    if S.rid_pfx is not None:
        if pq is not None and callable(getattr(pq, "add", None)):
            pq.add = _add_wrapper(pq.add)
            parts.append("toggle=rid:%s" % ",".join(S.rid_pfx))
        else:
            S.dead = True
            parts.append("toggle=MISSING(pass-through)")
    else:
        parts.append("toggle=always")
    tq = getattr(sched, "disagg_decode_transfer_queue", None)
    if tq is not None and callable(getattr(tq, "has_pending_deferred_releases", None)):
        o_has = tq.has_pending_deferred_releases

        def has_pending(*a, **k):
            if S.q:
                return True
            return o_has(*a, **k)

        tq.has_pending_deferred_releases = has_pending
        parts.append("idle=held")
    if callable(getattr(sched, "update_running_batch", None)):
        sched.update_running_batch = _urb_wrapper(sched.update_running_batch)
        parts.append("retract=pass")
    else:
        parts.append("retract=SKIP")
    S.out("DV2_DFREE ARMED %s r=%d stream=%s %s" % (VERSION, S.rank, "fwd" if S.stream is not None else "current", " ".join(parts)))
    return S
