"""Per-stage split of the PP prefill GPU gap (SGLANG_PP_BUBBLE_DIAG, default off).

The GPU gap is the time between two consecutive forwards that the device timer
(SGLANG_ENABLE_METRICS_DEVICE_TIMER) already brackets with CUDA events. Each gap
is split by what the scheduler thread was doing while it lasted:

  a  host work before launch: intake / admission / match, batch build, launch
  b  blocked receiving a neighbour stage's data (requests, ids, tensors)
  q  forward enqueued, stream not yet at it (waits on received tensors,
     pre-forward copies); GPU-side part of b
  c  blocked on an old result with fewer than pp_loop_size batches in flight
  d  blocked on an old result with the ring full
  e  waiting for cached KV (prefetch gate, layer-load counter)
  f  an iteration with nothing queued and nothing launched
  s  blocked until a send to the next stage completed
  o  other host work (result processing, release / transfer bookkeeping)
  x  this module's own window processing
  u  not covered by the host timeline

Each host period also carries its call site, as ``<letter>.<site>``; the line adds
``gap_site`` and ``host_site`` (ms per site), and ``gap`` / ``host`` stay per letter:

  a.in intake, a.chunk chunk step, a.hic HiCache events, a.pick admission,
  a.launch batch build and launch
  b.req request relay, b.boot bootstrap poll relay, b.tid transferred ids,
  b.rel release ids, b.proxy proxy tensors (host half), b.out output tensors
  s.req / s.tid / s.rel / s.proxy / s.out the wait for that send to complete
  e.prefetch prefetch gate, e.wait / e.finish layer-load counter
  o.boot bootstrap step (its own send drain), o.tid transfer polls,
  o.xfer release / transfer queue, o.res result processing

GPU times reach the host clock through one offset per window: an event cannot
run before it is recorded, so offset = max(host record time - GPU time) over the
window's forward-start events. Nothing waits or synchronizes: events are read
only once the device timer has seen them complete; the host side is clock reads
around existing calls. One ``PP bubble diag: {json}`` line per stage per window.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from bisect import bisect_right
from collections import defaultdict, deque

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

LABELS = "abqcdefsoxu"
_MAX_TRANSITIONS = 1 << 18
_MAX_READY = 1 << 12


class PPBubbleDiag:
    """Scheduler-thread accumulator for one PP stage; a DeviceTimer observer."""

    def __init__(self, pp_rank: int, loop_size: int, interval_s: float, clock=None):
        self.pp_rank = pp_rank
        self.loop_size = loop_size
        self.clock = clock or time.perf_counter_ns
        self.interval_ns = int(interval_s * 1e9)
        now = self.clock()
        self._t = [now]  # host timeline: label self._l[i] from self._t[i]
        self._l = ["o"]
        self.label = "o"
        self._idle = False
        self._iter_i = 0
        self._iter_launch = 0
        self._rec = deque()  # host record times of started device-timer intervals
        self._ready = []  # (record ns, start event, end event)
        self._last_end = None
        self._keep_end = None  # host time of the last forward end already split
        self._win_t0 = now
        self._reset()

    def _reset(self):
        self.gap = defaultdict(float)
        self.n_gap = 0
        self.n_iv = 0
        self.fwd_ms = 0.0
        self.n_launch = 0
        self.iters = 0
        self.idle_iters = 0

    # ---- host timeline ----

    def switch(self, label: str) -> str:
        prev, self.label = self.label, label
        rec = "f" if self._idle else label
        if rec != self._l[-1]:
            self._t.append(self.clock())
            self._l.append(rec)
        return prev

    def wrap(self, fn, label, after=None):
        tid = threading.get_ident()

        def run(*args, **kwargs):
            if threading.get_ident() != tid:
                return fn(*args, **kwargs)
            prev = self.switch(label(*args, **kwargs) if callable(label) else label)
            try:
                out = fn(*args, **kwargs)
            finally:
                self.switch(prev)
            if after is not None:
                after(out)
            return out

        return run

    def begin_iteration(self):
        self._idle = False
        self.iters += 1
        if self.clock() - self._win_t0 >= self.interval_ns:
            self.flush()
        self._iter_i = len(self._t)
        self._iter_launch = self.n_launch

    def mark_idle(self):
        """Nothing queued: book the iteration as f, unless it launched a batch
        (pp_pick_ahead then found none for the next slot; the next one decides)."""
        if self._idle or self.n_launch != self._iter_launch:
            return
        self._idle = True
        self.idle_iters += 1
        i = max(self._iter_i, 1)
        t0 = self._t[i] if i < len(self._t) else self.clock()
        del self._t[i:], self._l[i:]
        if self._l[-1] != "f":
            self._t.append(t0)
            self._l.append("f")

    # ---- DeviceTimer observer ----

    def on_interval_start(self, interval):
        self._rec.append(self.clock())

    def on_interval_ready(self, interval):
        if not self._rec:
            return
        if len(self._ready) >= _MAX_READY:
            self._ready.clear()
            self._last_end = None
        self._ready.append(
            (self._rec.popleft(), interval.start_event, interval.end_event)
        )

    # ---- window ----

    def _overlap(self, x0: float, x1: float):
        t, l, gap = self._t, self._l, self.gap
        if x1 <= x0:
            return
        i = bisect_right(t, x0) - 1
        if i < 0:
            y = min(x1, t[0])
            gap["u"] += y - x0
            x0, i = y, 0
        n = len(t)
        while x0 < x1:
            y = min(t[i + 1], x1) if i + 1 < n else x1
            gap[l[i]] += y - x0
            x0, i = y, i + 1

    def _process(self):
        ready, self._ready = self._ready, []
        if not ready:
            return None
        ref = self._last_end if self._last_end is not None else ready[0][1]
        rows = []
        offset = None
        for rec, start, end in ready:
            ps = ref.elapsed_time(start) * 1e6
            pe = ref.elapsed_time(end) * 1e6
            rows.append((rec, ps, pe))
            offset = rec - ps if offset is None else max(offset, rec - ps)
        prev = 0.0 if self._last_end is not None else None
        for rec, ps, pe in rows:
            self.n_iv += 1
            self.fwd_ms += (pe - ps) / 1e6
            if prev is not None and ps > prev:
                h0, h1 = offset + prev, offset + ps
                launched = min(max(rec, h0), h1)
                self._overlap(h0, launched)
                self.gap["q"] += h1 - launched
                self.n_gap += 1
            prev = pe if prev is None else max(prev, pe)
        self._last_end = ready[-1][2]
        return offset + prev

    def _host_totals(self, t0, t1):
        tot = defaultdict(float)
        t, l = self._t, self._l
        i = max(bisect_right(t, t0) - 1, 0)
        while i < len(t) and t[i] < t1:
            y = min(t[i + 1], t1) if i + 1 < len(t) else t1
            tot[l[i]] += y - max(t[i], t0)
            i += 1
        return tot

    def flush(self):
        prev = self.switch("x")
        now = self.clock()
        last_end = self._process()
        host_site = self._host_totals(self._win_t0, now)
        gap, host = _by_letter(self.gap), _by_letter(host_site)
        r = lambda ns: round(ns / 1e6, 3)
        stats = {
            "pp_rank": self.pp_rank,
            "win_s": round((now - self._win_t0) / 1e9, 3),
            "iters": self.iters,
            "idle_iters": self.idle_iters,
            "n_launch": self.n_launch,
            "n_iv": self.n_iv,
            "n_gap": self.n_gap,
            "fwd_ms": round(self.fwd_ms, 3),
            "gap_ms": r(sum(self.gap.values())),
            "gap": {k: r(gap[k]) for k in LABELS},
            "host": {k: r(host[k]) for k in LABELS if k in host},
            "gap_site": {k: r(v) for k, v in sorted(self.gap.items()) if "." in k},
            "host_site": {k: r(v) for k, v in sorted(host_site.items()) if "." in k},
        }
        logger.info("PP bubble diag: %s", json.dumps(stats, separators=(",", ":")))
        if last_end is not None:
            self._keep_end = last_end
        keep = now if self._keep_end is None else min(now, self._keep_end - 1e9)
        i = max(bisect_right(self._t, keep) - 1, 0)
        if len(self._t) - i > _MAX_TRANSITIONS:
            i = len(self._t) - _MAX_TRANSITIONS
        del self._t[:i], self._l[:i]
        self._iter_i = max(self._iter_i - i, 0)
        self._win_t0 = now
        self._reset()
        self.switch(prev)
        return stats


def _by_letter(totals):
    out = defaultdict(float)
    for k, v in totals.items():
        out[k[0]] += v
    return out


def _tagging(fn, tags, kind_of):
    """``fn`` with the work list it returns tagged by send kind (for the s.* sites)."""

    def run(*args, **kwargs):
        out = fn(*args, **kwargs)
        work = out[0] if isinstance(out, tuple) else out
        if len(tags) > 4096:
            tags.clear()
        tags[id(work)] = kind_of(kwargs)
        return out

    return run


class _TimedReceiver:
    """The request receiver (a frozen, slotted dataclass) with recv_requests timed."""

    def __init__(self, receiver, recv_requests):
        self._receiver = receiver
        self.recv_requests = recv_requests

    def __getattr__(self, name):
        return getattr(self._receiver, name)


def install(sched):
    """Attach the diag to a PD prefill PP scheduler; does nothing when the flag is off."""
    if not envs.SGLANG_PP_BUBBLE_DIAG.get():
        return None
    d = PPBubbleDiag(
        sched.pp_group.rank_in_group,
        sched.pp_loop_size,
        envs.SGLANG_PP_BUBBLE_DIAG_INTERVAL_S.get(),
    )

    def ingest(fn):
        def run(*args, **kwargs):
            d.begin_iteration()
            return wrapped(*args, **kwargs)

        wrapped = d.wrap(fn, "a.in")
        return run

    def admitted(plan):
        if (
            plan.batch_to_run is None
            and len(sched.waiting_queue) == 0
            and sched.chunked_req is None
        ):
            d.mark_idle()

    def launched(_):
        d.n_launch += 1

    def result_label(*args, **kwargs):
        inflight = sum(mb is not None for mb in sched.mbs)
        return "d" if inflight >= d.loop_size else "c"

    def pyobj_label(*args, **kwargs):
        return "b.tid" if d.label == "o.tid" else "b.rel"

    def dict_label(expected_kind="default", *args, **kwargs):
        return "b.proxy" if expected_kind == "proxy" else "b.out"

    def object_label(*args, **kwargs):
        # recv_tensor_dict receives its metadata through recv_object
        return d.label if d.label.startswith("b.") else "b.boot"

    tags = {}

    def sent_label(*args, **kwargs):
        work = args[0] if args else kwargs.get("work")
        return "s." + tags.pop(id(work), "other")

    sched._pp_ingest_requests = ingest(sched._pp_ingest_requests)
    for name, label in (
        ("process_prefill_chunk", "a.chunk"),
        ("_process_hicache_events", "a.hic"),
        ("process_bootstrapped_queue", "o.boot"),
        ("_pp_pd_get_prefill_transferred_ids", "o.tid"),
        ("process_disagg_prefill_transfer_queue", "o.xfer"),
        ("_pp_process_batch_result", "o.res"),
        ("_pp_recv_pyobj_from_prev_stage", pyobj_label),
        ("_pp_recv_typed_dict", dict_label),
        ("_pp_commit_comm_work", sent_label),
    ):
        setattr(sched, name, d.wrap(getattr(sched, name), label))
    for name, kind_of in (
        ("_pp_send_reqs_to_next_stage", lambda kw: "req"),
        ("_pp_send_pyobj_to_next_stage", lambda kw: "tid"),
        ("_pp_pd_send_consensus_release_ids", lambda kw: "rel"),
        (
            "_pp_send_dict_to_next_stage",
            lambda kw: "out" if kw.get("msg_type") == "output" else "proxy",
        ),
    ):
        setattr(sched, name, _tagging(getattr(sched, name), tags, kind_of))
    sched.pp_group.recv_object = d.wrap(sched.pp_group.recv_object, object_label)
    sched.get_new_batch_prefill = d.wrap(
        sched.get_new_batch_prefill, "a.pick", admitted
    )
    sched._pp_launch_batch = d.wrap(sched._pp_launch_batch, "a.launch", launched)
    sched._pp_prefill_output_d2h_sync = d.wrap(
        sched._pp_prefill_output_d2h_sync, result_label
    )
    if not sched.pp_group.is_first_rank:
        rr = sched.request_receiver
        sched.request_receiver = _TimedReceiver(rr, d.wrap(rr.recv_requests, "b.req"))
    tc = sched.tree_cache
    tc.check_prefetch_progress = d.wrap(tc.check_prefetch_progress, "e.prefetch")
    linker = getattr(tc, "linker", None)
    counter = None if linker is None else linker.layer_done_counter
    if counter is not None:
        counter.wait_until = d.wrap(counter.wait_until, "e.wait")
        counter.finish = d.wrap(counter.finish, "e.finish")

    timer = sched.metrics_reporter.forward_pass_device_timer
    gpu = timer is not None and not sched.enable_fpm and timer._observer is None
    if gpu:
        timer._observer = d
    logger.info(
        "PP bubble diag on (SGLANG_PP_BUBBLE_DIAG), stage %d, loop size %d, "
        "window %.1f s, GPU gap %s, KV counter %s",
        d.pp_rank,
        d.loop_size,
        d.interval_ns / 1e9,
        "on" if gpu else "off (needs SGLANG_ENABLE_METRICS_DEVICE_TIMER=1, no FPM)",
        "on" if counter is not None else "none",
    )
    return d
