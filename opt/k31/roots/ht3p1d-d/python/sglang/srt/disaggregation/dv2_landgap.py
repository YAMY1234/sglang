# dv2 LANDGAP v0.2 (v0.1 DV2R337.5; v0.2 DV2R339.2: the rank tag reads get_parallel(), r32fg has no Scheduler.tp_rank; 12-06 PST,
# Claude Code; VR200 internal; DIAGNOSTIC; plain ASCII; host code only).
"""Slot-reuse counter for H-LAND-WAW on the PD decode side. Default off; K31_DV2_LANDGAP=1 arms it.

Question it answers: in the overlap decode loop, a request that finishes in batch N is freed while batch N+1,
which still holds that request, is queued or running on the forward stream. The next preallocation can hand the
freed request row (rows are LIFO, so at any load) or KDA / mamba slot (slots are FIFO, so only when the free list is
nearly empty) to a new request and send its indices to the prefill, whose RDMA writes are not ordered behind N+1.

Counted per D rank (scheduler process); every key is printed for the last window and cumulatively:
  freed_row, freed_pend_row      request-row frees; those made while the forward stream still had work queued
                                 (an event recorded on the forward stream at the free was not done)
  freed_mamba, freed_pend_mamba  the same for mamba slots, in slots
  alloc_row, early_row           fresh request rows handed out; those whose free-time event was still not done
  alloc_mamba, early_mamba       mamba slots handed out; those taken while their free-time event was still not done
  land, land_early_row, land_early_mamba
                                 transfers the D committed (the prefill's data landed); those whose early row / slot
                                 event was still not done when the D saw the landing. Then the prefill's writes
                                 certainly overlapped forward-stream work that was queued before the free.
  land_min_ms                    smallest free-to-landing time among the land_early_* landings (-1: none)
  model_ok, resync               mamba slot ids are device tensors and are never read here: the slot side is a FIFO
                                 segment model of MambaSlotAllocator's free list (counts only), checked against
                                 available_size() at every print and re-synced (resync += 1) when they differ.
Host only: one event record on the forward stream per free, plus event queries; no device sync, no tensor read.
Known gaps: KV pages are not tracked; forward-stream work queued after the free is not covered (undercount); frees
outside result processing (aborts, retractions) are counted like any other (overcount); a multi-request alloc
attributes mamba slots to fresh rows in call order.
A hook error disables the counter (one 'DV2_LANDGAP ERROR' line) and never reaches the server.
Print: one 'DV2_LANDGAP v0.1' line per K31_DV2_LANDGAP_SEC seconds (default 60) per rank, from inside a hook.
"""

import os
import time
from collections import deque

VERSION = "v0.2"
ENABLED = os.environ.get("K31_DV2_LANDGAP", "0") == "1"
PERIOD = float(os.environ.get("K31_DV2_LANDGAP_SEC", "60"))

KEYS = (
    "alloc_row", "early_row", "alloc_mamba", "early_mamba",
    "land", "land_early_row", "land_early_mamba",
    "freed_row", "freed_pend_row", "freed_mamba", "freed_pend_mamba",
)


class SegFifo:
    """Counts-only mirror of a FIFO free list: segments [event_or_None, count, t_free]; head is handed out first."""

    def __init__(self, n):
        self.segs = deque()
        if n > 0:
            self.segs.append([None, n, 0.0])
        self.short = 0  # slots handed out beyond the model's total (model out of step)

    def total(self):
        return sum(s[1] for s in self.segs)

    def on_free(self, n, ev, t):
        if n <= 0:
            return
        tail = self.segs[-1] if self.segs else None
        if tail is not None and tail[0] is not None and tail[0].query():
            tail[0] = None  # its event is done: the tail is plain free slots now
        if tail is not None and ev is None and tail[0] is None:
            tail[1] += n
        else:
            self.segs.append([ev, n, t])

    def on_alloc(self, n):
        """Take n from the head; return (event, t_free) for each slot taken while its event is not done."""
        pend = []
        while n > 0 and self.segs:
            seg = self.segs[0]
            k = min(n, seg[1])
            if seg[0] is not None and not seg[0].query():
                pend.extend([(seg[0], seg[2])] * k)
            seg[1] -= k
            n -= k
            if seg[1] == 0:
                self.segs.popleft()
        self.short += n
        return pend


class _State:
    def __init__(self):
        self.c = dict.fromkeys(KEYS, 0)
        self.w = dict.fromkeys(KEYS, 0)
        self.row_freed = {}  # row -> (event, t_free) for rows freed while their event was not done
        self.watch = {}  # row -> (row_ev, row_t, m_ev, m_t) for rows handed out with an early row or slot
        self.model = None
        self.mamba_alloc = None
        self.cur = None  # (event, t) or None per mamba alloc(1) inside one pool.alloc call
        self.resync = 0
        self.land_min_ms = -1.0
        self.t0 = self.t_last = time.monotonic()
        self.period = PERIOD
        self.stream = None
        self.new_event = None
        self.tag = ""
        self.out = None
        self.dead = False

    def add(self, k, n=1):
        self.c[k] += n
        self.w[k] += n


S = None


def _pending_event():
    """Record an event on the forward stream now; return it if it is not done yet, else None."""
    ev = S.new_event()
    if S.stream is not None:
        ev.record(S.stream)
    else:
        ev.record()
    return None if ev.query() else ev


def _row_early(rec):
    """rec = (event, t_free) from row_freed, or None: early when the free-time event is still not done."""
    return rec is not None and not rec[0].query()


def _min_ms(dt):
    ms = dt * 1000.0
    if S.land_min_ms < 0 or ms < S.land_min_ms:
        S.land_min_ms = ms


def _fail(where, e):
    if not S.dead:
        S.dead = True
        S.out("DV2_LANDGAP ERROR %s %s in %s: %r; counter disabled" % (VERSION, S.tag, where, e))


def _kv(d):
    return " ".join("%s=%d" % (k, d[k]) for k in KEYS)


def emit(now=None):
    """Print one line (window + cumulative) and start a new window."""
    now = time.monotonic() if now is None else now
    ok, avail, model_n, short = 1, -1, -1, 0
    if S.mamba_alloc is not None and S.model is not None:
        avail = int(S.mamba_alloc.available_size())
        model_n = S.model.total()
        short = S.model.short
        if avail != model_n or short:
            ok = 0
            S.resync += 1
            S.model = SegFifo(avail)
    S.out(
        "DV2_LANDGAP %s %s t=%.0f win=%.0f %s | cum %s | land_min_ms=%.1f model_ok=%d avail=%d model=%d resync=%d"
        " rows_marked=%d watch=%d"
        % (VERSION, S.tag, now - S.t0, now - S.t_last, _kv(S.w), _kv(S.c), S.land_min_ms, ok, avail, model_n,
           S.resync, len(S.row_freed), len(S.watch))
    )
    S.w = dict.fromkeys(KEYS, 0)
    S.t_last = now


def _tick():
    now = time.monotonic()
    if now - S.t_last >= S.period:
        emit(now)


def snapshot():
    return dict(S.c)


# ---- hook bodies (guarded by the wrappers) ----

def _after_alloc(fresh, cur):
    for j, r in enumerate(fresh):
        row = r.kv.req_pool_idx
        S.add("alloc_row")
        rec = S.row_freed.pop(row, None)
        row_ev = row_t = None
        if _row_early(rec):
            row_ev, row_t = rec
            S.add("early_row")
        m = cur[j] if j < len(cur) else None
        m_ev, m_t = m if m is not None else (None, None)
        if row_ev is not None or m_ev is not None:
            S.watch[row] = (row_ev, row_t, m_ev, m_t)
        else:
            S.watch.pop(row, None)


def _after_row_free(row, ev, t):
    S.add("freed_row")
    if row is None:
        return
    if ev is not None:
        S.row_freed[row] = (ev, t)
        S.add("freed_pend_row")
    else:
        S.row_freed.pop(row, None)


def _on_land(row):
    S.add("land")
    rec = S.watch.pop(row, None)
    if rec is None:
        return
    now = time.monotonic()
    row_ev, row_t, m_ev, m_t = rec
    if row_ev is not None and not row_ev.query():
        S.add("land_early_row")
        _min_ms(now - row_t)
    if m_ev is not None and not m_ev.query():
        S.add("land_early_mamba")
        _min_ms(now - m_t)


# ---- wrappers (instance attributes, so the classes' own self.<method>() calls reach them) ----

def _wrap_pool(pool):
    o_alloc, o_free = pool.alloc, pool.free

    def alloc(reqs, *a, **k):
        if S.dead:
            return o_alloc(reqs, *a, **k)
        try:
            fresh = [r for r in reqs if r.kv.req_pool_idx is None]
        except Exception as e:  # noqa: BLE001
            _fail("alloc.pre", e)
            return o_alloc(reqs, *a, **k)
        S.cur = []
        try:
            out = o_alloc(reqs, *a, **k)
        finally:
            cur, S.cur = S.cur, None
        if out is not None:
            try:
                _after_alloc(fresh, cur)
                _tick()
            except Exception as e:  # noqa: BLE001
                _fail("alloc", e)
        return out

    def free(req, *a, **k):
        if S.dead:
            return o_free(req, *a, **k)
        try:
            row = req.kv.req_pool_idx
            ev = _pending_event()
        except Exception as e:  # noqa: BLE001
            _fail("free.pre", e)
            return o_free(req, *a, **k)
        out = o_free(req, *a, **k)
        try:
            _after_row_free(row, ev, time.monotonic())
            _tick()
        except Exception as e:  # noqa: BLE001
            _fail("free", e)
        return out

    pool.alloc, pool.free = alloc, free


def _wrap_mamba(ma):
    S.mamba_alloc = ma
    S.model = SegFifo(int(ma.available_size()))
    o_do, o_free, o_clear = ma._do_alloc, ma.free, getattr(ma, "clear", None)

    def _do_alloc(n, *a, **k):
        out = o_do(n, *a, **k)
        if out is None or S.dead:
            return out
        try:
            if n > 0:
                pend = S.model.on_alloc(n)
                S.add("alloc_mamba", n)
                if pend:
                    S.add("early_mamba", len(pend))
                if S.cur is not None and n == 1:
                    S.cur.append(pend[0] if pend else None)
        except Exception as e:  # noqa: BLE001
            _fail("mamba.alloc", e)
        return out

    def free(idx, *a, **k):
        if S.dead:
            return o_free(idx, *a, **k)
        try:
            n = int(idx.numel())
            ev = _pending_event() if n > 0 else None
        except Exception as e:  # noqa: BLE001
            _fail("mamba.free.pre", e)
            return o_free(idx, *a, **k)
        out = o_free(idx, *a, **k)
        try:
            if n > 0:
                S.model.on_free(n, ev, time.monotonic())
                S.add("freed_mamba", n)
                if ev is not None:
                    S.add("freed_pend_mamba", n)
            _tick()
        except Exception as e:  # noqa: BLE001
            _fail("mamba.free", e)
        return out

    ma._do_alloc, ma.free = _do_alloc, free
    if o_clear is not None:
        def clear(*a, **k):
            out = o_clear(*a, **k)
            if not S.dead:
                try:
                    S.model = SegFifo(int(ma.available_size()))
                except Exception as e:  # noqa: BLE001
                    _fail("mamba.clear", e)
            return out

        ma.clear = clear


def _wrap_commit(tq):
    o = tq._commit_transfer_to_req

    def commit(decode_req, *a, **k):
        if not S.dead:
            try:
                _on_land(decode_req.req.kv.req_pool_idx)
            except Exception as e:  # noqa: BLE001
                _fail("land", e)
        out = o(decode_req, *a, **k)
        if not S.dead:
            try:
                _tick()
            except Exception as e:  # noqa: BLE001
                _fail("land.tick", e)
        return out

    tq._commit_transfer_to_req = commit


def _rank_of(sched):
    """v0.2: the scheduler's tp_rank, else runtime_context.get_parallel().tp_rank, else torch.distributed, else '?'."""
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
    return "?"


def install(sched, new_event=None, out=None, period=None):
    """Wrap the D scheduler's request pool, mamba slot allocator and transfer commit. Returns the state."""
    global S
    S = _State()
    S.out = out if out is not None else (lambda s: print(s, flush=True))
    if period is not None:
        S.period = float(period)
    if new_event is None:
        import torch

        new_event = torch.cuda.Event
    S.new_event = new_event
    S.stream = getattr(sched, "forward_stream", None)
    S.tag = "tp=%s dp=%s" % (_rank_of(sched), getattr(sched, "dp_rank", "?"))
    pool = getattr(sched, "req_to_token_pool", None)
    ma = getattr(pool, "mamba_allocator", None)
    tq = getattr(sched, "disagg_decode_transfer_queue", None)
    parts = []
    if pool is not None and callable(getattr(pool, "alloc", None)) and callable(getattr(pool, "free", None)):
        _wrap_pool(pool)
        parts.append("rows=%s" % type(pool).__name__)
        tpool = getattr(getattr(sched, "tree_cache", None), "req_to_token_pool", pool)
        if tpool is not pool:
            parts.append("WARN_tree_pool_differs=%s" % type(tpool).__name__)
    else:
        parts.append("rows=SKIP")
    if ma is not None and all(callable(getattr(ma, m, None)) for m in ("_do_alloc", "free", "available_size")):
        _wrap_mamba(ma)
        parts.append("mamba=%s avail=%d" % (type(ma).__name__, S.model.total()))
    else:
        parts.append("mamba=SKIP")
    if tq is not None and callable(getattr(tq, "_commit_transfer_to_req", None)):
        _wrap_commit(tq)
        parts.append("land=%s" % type(tq).__name__)
    else:
        parts.append("land=SKIP")
    S.out(
        "DV2_LANDGAP ARMED %s %s overlap=%s stream=%s sec=%g %s"
        % (VERSION, S.tag, getattr(sched, "enable_overlap", "?"), "fwd" if S.stream is not None else "current",
           S.period, " ".join(parts))
    )
    return S
