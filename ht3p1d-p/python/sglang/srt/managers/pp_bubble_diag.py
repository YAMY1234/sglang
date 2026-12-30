"""Per-stage PP bubble diagnostics (SGLANG_PP_BUBBLE_DIAG, default off).

On every PP rank, partitions the scheduler thread's wall time into host work per
loop phase and blocking waits per primitive (exclusive: nested waits pause their
parent), times each forward and the stream gap before it with CUDA events (no
synchronization), and counts admission passes: queue length, prefetch-readiness
skips by reason, passes that left budget unused while requests waited, and per
reason the requests the admission loop skipped and how each pass ended.
One ``PP bubble diag: {json}`` line is logged per rank per interval; with
SGLANG_PP_BUBBLE_DIAG_FWD_DIR set, each forward is also appended to a per-rank CSV.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import sys
import threading
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from typing import Dict, List, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Lower edges of the waiting-queue bins that per-pass relay waits are split by.
QUEUE_BINS = (0, 1, 16, 32, 60)
# Relay callers whose per-pass cost is binned by queue length.
VOTE_CALLER = "_can_terminate_prefetch"
TICKET_CALLER = "_check_pp_prefetch_progress"
_MAX_PENDING_FORWARDS = 256
# A forward counts as full when it carries this share of the chunk budget.
_FULL_SHARE = 0.95
FWD_CSV_HEADER = "wall_s,fwd_ms,gap_cpu_ms,gap_dep_ms,new_tokens,cached_tokens,has_load,queue_len\n"
_NULL = nullcontext()
# SGLANG_PP_BUBBLE_DIAG_ADMIT_SPANS=1 (default off; needs SGLANG_PP_BUBBLE_DIAG): split
# host.admit into host.sub.admit_<site> spans, plus host.sub.load_back and
# host.sub.l3_gate_peek.<phase>. Off, the admission labels are unchanged.
_ADMIT_SPANS = os.environ.get("SGLANG_PP_BUBBLE_DIAG_ADMIT_SPANS", "0") == "1"
# SGLANG_PP_BUBBLE_DIAG_THREAD_CPU=1 (default off; needs SGLANG_PP_BUBBLE_DIAG): the
# scheduler thread's CPU time (time.thread_time_ns, a syscall on some hosts) is read at
# each phase mark and at each switch into or out of a wait.* label only, so per phase the
# host work's wall and CPU (host_wall_ms, host_cpu_ms; off-CPU = wall minus CPU: GIL
# waits, preemption, faults) stand apart from the waits (wait_cpu_ms per wait label).
# The interval line and the slow-iteration line carry them. Logging only.
_THREAD_CPU = os.environ.get("SGLANG_PP_BUBBLE_DIAG_THREAD_CPU", "0") == "1"
# Forwards in one interval before the stamp cost is measured again under load.
_LOADED_COST_MIN_FWD = 32

# K31_ONCPU v0.3 (prefill-k PFKG414.2, 12-13 PST, Claude Code; VR200 internal; default off; Grace G-961). SGLANG_K31_PPDIAG_ONCPU=1
# (with SGLANG_PP_BUBBLE_DIAG on) adds on-CPU time to the diag, so off-CPU = wall - on-CPU:
#   oncpu.ms         per label, the scheduler thread's CPU time (time.thread_time_ns read at every label switch, beside the wall clock);
#   oncpu.host_cpu_ms / host_off_ms  the host.* labels' on-CPU and wall minus on-CPU;
#   oncpu.threads_ms per interval every Python thread's CPU time (its kernel TID's CPU clock), grouped by name ('Thread-N (fn)' -> fn,
#                    'X_k' -> X): the transfer workers and executor threads included;
#   oncpu.proc_cpu_ms the process CPU time (time.process_time_ns); native_other_ms = proc - Python threads (native threads, and Python
#                    threads that ended within the interval);
#   oncpu.cost_ms    switch_n x call_ns: the time the rider adds (call_ns = one tick, calibrated at init on a throwaway instance);
#   oncpu.sched_runq_ms / threads_runq_ms  run-queue wait (runnable but not running: waiting for a CPU) of the scheduler thread /
#                    each Python thread group, from /proc/self/task/<tid>/schedstat (-1: unreadable); sched_off_ms = the interval's
#                    wall minus sched_cpu_ms (run-queue wait + GIL and blocking waits + sleeps);
#   forwards CSV     two more columns host_wall_ms,host_cpu_ms: the scheduler thread's wall and CPU from the previous forward's launch.
# Unset, or any value but 1: the diag as before (no oncpu key, the CSV header unchanged).
_K31_ONCPU = os.environ.get("SGLANG_K31_PPDIAG_ONCPU", "0").strip() == "1"
_K31_ONCPU_CSV = ",host_wall_ms,host_cpu_ms"
_K31_THREAD_RE = re.compile(r"Thread-\d+ \((.+)\)$")
_K31_WORKER_RE = re.compile(r"_\d+$")


def _k31_calibrate_ns() -> float:
    """Median ns that one _k31_tick call adds to a label switch, timed on a throwaway instance (a loop of ticks minus an empty
    loop). v0.1 timed only get_ident + thread_time_ns, which read 351 ns where the switch cost 747 ns more (desktop, test_oncpu T5)."""
    d = PPBubbleDiag.__new__(PPBubbleDiag)
    d._owner, d._label, d._k31_c = threading.get_ident(), "host.other", time.thread_time_ns()
    d.cpu_ns, d.oncpu_switch_n, d.oncpu_foreign_n = defaultdict(int), 0, 0
    runs = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        for _ in range(2000):
            d._k31_tick()
        t1 = time.perf_counter_ns()
        for _ in range(2000):
            pass
        runs.append((2 * t1 - t0 - time.perf_counter_ns()) / 2000)
    return sorted(runs)[2]


def _k31_thread_group(name: str) -> str:
    m = _K31_THREAD_RE.match(name)
    return m.group(1) if m else _K31_WORKER_RE.sub("", name)


def _k31_tid_clock(tid: int) -> int:
    """Clock id of kernel thread tid's CPU time (glibc MAKE_THREAD_CPUCLOCK(tid, CPUCLOCK_SCHED)). The kernel serves it only for a
    live thread of this process (else EINVAL); a pthread handle (Thread.ident) is reused by later threads and its descriptor is not
    valid after the thread ends, so it is not used here."""
    return ((~tid) << 3) | 6


def _k31_runq_ns(tid: int) -> int:
    """run_delay of kernel thread tid: ns it waited runnable on a run queue (field 2 of /proc/self/task/<tid>/schedstat); -1 if
    unreadable (thread ended, or a kernel without schedstat)."""
    try:
        with open("/proc/self/task/%d/schedstat" % tid, "rb") as f:
            return int(f.read().split()[1])
    except (OSError, ValueError, IndexError):
        return -1


def _bin(queue_len: int) -> int:
    i = 0
    while i + 1 < len(QUEUE_BINS) and queue_len >= QUEUE_BINS[i + 1]:
        i += 1
    return i


class _Span:
    __slots__ = ("diag", "label", "prev", "t0")

    def __init__(self, diag: "PPBubbleDiag", label: str):
        self.diag = diag
        self.label = label

    def __enter__(self):
        self.prev = self.diag._switch(self.label)
        self.diag.calls[self.label] += 1
        self.t0 = self.diag._t

    def __exit__(self, *exc):
        self.diag._switch(self.prev)
        if self.diag.slow_ns and self.diag._t - self.t0 >= self.diag.slow_ns:
            logger.info(
                "PP slow span rank %d: %s ms=%.1f wall=%.3f",
                self.diag.pp_rank,
                self.label,
                (self.diag._t - self.t0) / 1e6,
                time.time(),
            )
        return False


def _stamp_cost_ns(n: int = 2000) -> dict:
    """This node's cost, on a scratch diag, of one host label switch, one host sub-span
    (two switches included), one wait span (two switches and two thread CPU reads
    included) and one thread CPU read (a phase mark)."""
    scratch = PPBubbleDiag(pp_rank=-1)
    scratch._cpu_on = True
    out = {}
    t = time.perf_counter_ns()
    for _ in range(n):
        scratch._switch("host.sub.calibrate")
    out["switch"] = (time.perf_counter_ns() - t) / n
    t = time.perf_counter_ns()
    for _ in range(n):
        with _Span(scratch, "host.sub.calibrate"):
            pass
    out["span"] = (time.perf_counter_ns() - t) / n
    t = time.perf_counter_ns()
    for _ in range(n):
        with _Span(scratch, "wait.calibrate"):
            pass
    out["wait_span"] = (time.perf_counter_ns() - t) / n
    t = time.perf_counter_ns()
    for _ in range(n):
        scratch._cpu_read(time.perf_counter_ns())
    out["read"] = (time.perf_counter_ns() - t) / n
    return out


def _stamp_ns(cost: dict, switches: int, spans: int, reads: int) -> float:
    """The stamps' own cost for these counts: every label switch, each span's cost
    beyond its two switches, and each thread CPU read."""
    return (
        switches * cost["switch"]
        + spans * max(0.0, cost["span"] - 2 * cost["switch"])
        + reads * cost["read"]
    )


def _fold_stack(frame, max_depth: int = 96) -> str:
    """Root-to-leaf frames below the scheduler's event loop. The loop frame and the
    leaf keep their line numbers (which call, which line); frames between do not."""
    names = []
    while frame is not None and len(names) < max_depth:
        code = frame.f_code
        name = f"{code.co_name}@{os.path.basename(code.co_filename)}"
        if not names or code.co_name.startswith("event_loop"):
            name += f":{frame.f_lineno}"
        names.append(name)
        if code.co_name.startswith("event_loop"):
            break
        frame = frame.f_back
    return ";".join(reversed(names))


class _StackSampler:
    """Samples one thread's Python stack from a daemon thread and counts it under the
    diag's current label. Each sample holds the GIL for one stack walk, and is taken
    when the sampled thread next releases the GIL (long GIL-holding C calls show up
    on the line after them)."""

    def __init__(self, diag: "PPBubbleDiag", thread_id: int, hz: float, path: str):
        self._diag = diag
        self._thread_id = thread_id
        self._period = 1.0 / hz
        self._counts: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()
        self._file = open(path, "a", buffering=1 << 20)
        threading.Thread(target=self._run, name="pp-stack-sampler", daemon=True).start()

    def _run(self) -> None:
        while True:
            time.sleep(self._period)
            frame = sys._current_frames().get(self._thread_id)
            if frame is None:
                continue
            key = self._diag._label + ";" + _fold_stack(frame)
            with self._lock:
                self._counts[key] += 1

    def flush(self) -> None:
        with self._lock:
            counts, self._counts = self._counts, defaultdict(int)
        self._file.write(f"# {time.time():.3f}\n")
        for key, n in counts.items():
            self._file.write(f"{key} {n}\n")
        self._file.flush()


class _GCTimer:
    """gc.callbacks timer: per-generation collections, total and max ms per interval, and
    one log line (with wall time) for every collection over long_ms."""

    def __init__(self, pp_rank: int, long_ms: float = 50.0):
        self._pp_rank = pp_rank
        self._long_ms = long_ms
        self._t0 = 0.0
        self.it_ms = 0.0
        self._reset()
        logger.info(
            "PP GC rank %d: enabled=%s threshold=%s freeze_count=%d counts=%s",
            pp_rank,
            gc.isenabled(),
            gc.get_threshold(),
            gc.get_freeze_count(),
            gc.get_count(),
        )
        gc.callbacks.append(self._callback)

    def take_iteration_ms(self) -> float:
        ms, self.it_ms = self.it_ms, 0.0
        return ms

    def _reset(self) -> None:
        self.n = [0, 0, 0]
        self.ms = [0.0, 0.0, 0.0]
        self.max_ms = [0.0, 0.0, 0.0]
        self.collected = [0, 0, 0]

    def _callback(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._t0 = time.perf_counter()
            return
        ms = (time.perf_counter() - self._t0) * 1e3
        self.it_ms += ms
        gen = info.get("generation", 0)
        self.n[gen] += 1
        self.ms[gen] += ms
        self.max_ms[gen] = max(self.max_ms[gen], ms)
        self.collected[gen] += info.get("collected", 0)
        if ms > self._long_ms:
            logger.info(
                "PP GC long rank %d: gen=%d ms=%.1f wall=%.3f collected=%d uncollectable=%d",
                self._pp_rank,
                gen,
                ms,
                time.time(),
                info.get("collected", 0),
                info.get("uncollectable", 0),
            )

    def snapshot(self) -> dict:
        stats = {
            "n": self.n,
            "ms": [round(x, 1) for x in self.ms],
            "max_ms": [round(x, 1) for x in self.max_ms],
            "collected": self.collected,
        }
        self._reset()
        return stats


class PPBubbleDiag:
    """Scheduler-thread accumulator for one PP rank."""

    def __init__(
        self,
        pp_rank: int,
        event_factory=None,
        interval_s: float = 60.0,
        chunk_budget: int = 0,
        fwd_file=None,
    ):
        self.pp_rank = pp_rank
        self._fwd_file = fwd_file
        self._event_factory = event_factory
        self.interval_s = interval_s
        self.chunk_budget = chunk_budget
        self._phase = "other"
        self._label = "host.other"
        self._t = time.perf_counter_ns()
        # SGLANG_PP_BUBBLE_DIAG_THREAD_CPU: thread CPU and wall at the last read.
        self._cpu_on = _THREAD_CPU
        self._tid = threading.get_ident()
        self._c = time.thread_time_ns() if self._cpu_on else 0
        self._pt = self._t
        self._it_cpu_ns: dict[str, int] = defaultdict(int)
        self._it_wall_ns: dict[str, int] = defaultdict(int)
        self._loaded_cost_done = False
        self._logged_at = time.monotonic()
        self._pending: deque = deque()
        self._prev_end = None
        self._admit_lead = ()
        self._pass_queue = 0
        self._pass_skips = 0
        self._pass_relay0 = (0, 0, 0)
        self.stack_sampler: Optional[_StackSampler] = None
        self.gc_timer: Optional[_GCTimer] = None
        # Extra per-interval counters from the loop (PP decouple liveness), or None.
        self.extra_stats = None
        # Slow-event log (SGLANG_PP_DIAG_SLOW_MS): per-iteration label time and walls.
        self.slow_ns = 0
        self._it_ns: dict[str, int] = defaultdict(int)
        self._it_t0 = self._t
        self._it_walls: deque = deque(maxlen=64)
        self._oncpu = _K31_ONCPU  # K31_ONCPU v0.3
        if self._oncpu:
            self._owner = threading.get_ident()
            self._oncpu_call_ns = _k31_calibrate_ns()
            self._t = self._it_t0 = time.perf_counter_ns()  # keeps the calibration out of the first interval's wall
            if self._cpu_on:  # SGLANG_PP_BUBBLE_DIAG_THREAD_CPU shares this read point: re-base it past the calibration too
                self._c, self._pt = time.thread_time_ns(), self._t
            self._k31_c = time.thread_time_ns()
            self._fwd_t, self._fwd_c = self._t, self._k31_c
            self._owner_tid = threading.get_native_id()
            self._thr_prev: dict[int, int] = {}
            self._rq_prev: dict[int, int] = {}
            self._k31_thread_delta()  # baseline for the first interval
            self._proc_prev = time.process_time_ns()
        self._reset()

    def _reset(self) -> None:
        self.ns: dict[str, int] = defaultdict(int)
        # SGLANG_PP_BUBBLE_DIAG_THREAD_CPU: host work's CPU and wall per phase, each wait
        # label's CPU, label switches, thread CPU reads, reads from another thread.
        self.host_cpu_ns: dict[str, int] = defaultdict(int)
        self.host_wall_ns: dict[str, int] = defaultdict(int)
        self.wait_cpu_ns: dict[str, int] = defaultdict(int)
        self.switches = 0
        self.reads = 0
        self.cpu_offthread = 0
        self.calls: dict[str, int] = defaultdict(int)
        self.passes = 0
        self.queued_passes = 0
        self.queue_sum = 0
        self.queue_max = 0
        self.skips: dict[str, int] = defaultdict(int)
        self.skip_passes = 0
        self.under_budget_queued = 0
        self.lost_tokens_skip_passes = 0
        # Admission loop outcomes (scheduler._get_new_batch_prefill_raw): queued requests it
        # reached, requests it skipped per reason, how each pass ended, and passes that then
        # returned no batch.
        self.admit_scanned = 0
        self.admit_skip: dict[str, int] = defaultdict(int)
        self.admit_stop: dict[str, int] = defaultdict(int)
        self.admit_nobatch: dict[str, int] = defaultdict(int)
        self.admitted_tokens = 0
        self.admit_to_launch_ms = 0.0
        self.admit_credit_ms = 0.0
        self.fwd_n = 0
        self.fwd_ms = 0.0
        self.gap_n = 0
        self.gap_cpu_ms = 0.0
        self.gap_dep_ms = 0.0
        self.qgap_n = 0
        self.qgap_cpu_ms = 0.0
        self.qgap_dep_ms = 0.0
        # Forwards launched but not complete on this stage's GPU, sampled at each launch
        # (the launched one included): how far the host runs ahead of its GPU.
        self.lead_n = 0
        self.lead_sum = 0
        self.lead_max = 0
        # Full forwards split by whether a host load-back overlapped them.
        self.full_load_n = 0
        self.full_load_ms = 0.0
        self.full_load_cached = 0
        self.full_noload_n = 0
        self.full_noload_ms = 0.0
        self.full_noload_cached = 0
        n = len(QUEUE_BINS)
        self.bin_passes = [0] * n
        self.bin_vote_ms = [0.0] * n
        self.bin_vote_calls = [0] * n
        self.bin_ticket_ms = [0.0] * n
        self.cpu_ns: dict[str, int] = defaultdict(int)  # K31_ONCPU v0.3
        self.oncpu_switch_n = 0
        self.oncpu_foreign_n = 0

    # ---- wall-time partition ----

    def _switch(self, label: str) -> str:
        now = time.perf_counter_ns()
        self.ns[self._label] += now - self._t
        if self._oncpu:
            self._k31_tick()
        if self.slow_ns:
            self._it_ns[self._label] += now - self._t
        self._t = now
        if self._cpu_on:
            self.switches += 1
            if label.startswith("wait.") or self._label.startswith("wait."):
                self._cpu_read(now)
        prev = self._label
        self._label = label
        return prev

    def _cpu_read(self, now: int) -> None:
        """SGLANG_PP_BUBBLE_DIAG_THREAD_CPU: book the thread CPU and wall since the last
        read to the current wait label, else to the current phase's host work."""
        if threading.get_ident() != self._tid:
            self.cpu_offthread += 1
            return
        cpu = time.thread_time_ns()
        dc = cpu - self._c
        label = self._label
        if label.startswith("wait."):
            self.wait_cpu_ns[label] += dc
        else:
            dw = now - self._pt
            self.host_cpu_ns[self._phase] += dc
            self.host_wall_ns[self._phase] += dw
            if self.slow_ns:
                self._it_cpu_ns[self._phase] += dc
                self._it_wall_ns[self._phase] += dw
        self._c = cpu
        self._pt = now
        self.reads += 1

    def _k31_tick(self) -> None:
        """K31_ONCPU v0.3: the scheduler thread's CPU time since the last switch, booked to the label being left. A switch from
        another thread is only counted (its CPU clock is not the scheduler's)."""
        if threading.get_ident() != self._owner:
            self.oncpu_foreign_n += 1
            return
        c = time.thread_time_ns()
        self.cpu_ns[self._label] += c - self._k31_c
        self._k31_c = c
        self.oncpu_switch_n += 1

    def _k31_thread_delta(self) -> dict:
        """K31_ONCPU v0.3: CPU ms of every live Python thread since the previous call, summed by thread group. Keyed by kernel TID
        (a new thread can reuse an ended thread's pthread handle, which would subtract the old thread's total)."""
        out: dict[str, float] = defaultdict(float)
        rq_out: dict[str, float] = defaultdict(float)
        cur, rq_cur, self._sched_rq_ms = {}, {}, -1.0
        for t in threading.enumerate():
            tid = t.native_id
            if tid is None:
                continue
            try:
                ns = time.clock_gettime_ns(_k31_tid_clock(tid))
            except (OSError, OverflowError, ValueError, TypeError):  # ended between enumerate and the read (EINVAL); never raises
                continue
            cur[tid] = ns
            out[_k31_thread_group(t.name)] += (ns - self._thr_prev.get(tid, 0)) / 1e6
            rq = _k31_runq_ns(tid)
            if rq >= 0:
                rq_cur[tid] = rq
                d = (rq - self._rq_prev.get(tid, 0)) / 1e6
                rq_out[_k31_thread_group(t.name)] += d
                if tid == self._owner_tid:
                    self._sched_rq_ms = d
        self._thr_prev, self._rq_prev, self._rq_delta = cur, rq_cur, rq_out
        return out

    def _k31_oncpu_stats(self) -> dict:
        r = lambda x: round(x, 2)
        thr = self._k31_thread_delta()
        p = time.process_time_ns()
        proc = (p - self._proc_prev) / 1e6
        self._proc_prev = p
        host_cpu = sum(v for k, v in self.cpu_ns.items() if k.startswith("host.")) / 1e6
        host_wall = sum(v for k, v in self.ns.items() if k.startswith("host.")) / 1e6
        return {
            "ms": {k: r(v / 1e6) for k, v in sorted(self.cpu_ns.items())},
            "sched_cpu_ms": r(sum(self.cpu_ns.values()) / 1e6),
            "host_cpu_ms": r(host_cpu),
            "host_off_ms": r(host_wall - host_cpu),
            "sched_off_ms": r(sum(self.ns.values()) / 1e6 - sum(self.cpu_ns.values()) / 1e6),
            "sched_runq_ms": r(self._sched_rq_ms),
            "threads_ms": {k: r(v) for k, v in sorted(thr.items())},
            "threads_runq_ms": {k: r(v) for k, v in sorted(self._rq_delta.items())},
            "proc_cpu_ms": r(proc),
            "native_other_ms": r(proc - sum(thr.values())),
            "switch_n": self.oncpu_switch_n,
            "foreign_n": self.oncpu_foreign_n,
            "call_ns": r(self._oncpu_call_ns),
            "cost_ms": r(self.oncpu_switch_n * self._oncpu_call_ns / 1e6),
        }

    def phase(self, name: str) -> None:
        """Mark the loop phase; host time from here on is booked to it."""
        if self._cpu_on:
            self._cpu_read(time.perf_counter_ns())
        self._phase = name
        if self._label.startswith("host."):
            self._switch("host." + name)
        if self.slow_ns and name == "ingest":
            self._end_iteration()

    def _end_iteration(self) -> None:
        """At each loop start: log the previous iteration if it ran slow_ns over the
        rolling median of recent iterations, with its time per label and its GC time."""
        self._switch(self._label)
        wall = self._t - self._it_t0
        gc_ms = self.gc_timer.take_iteration_ms() if self.gc_timer is not None else -1.0
        if len(self._it_walls) >= 16:
            median = sorted(self._it_walls)[len(self._it_walls) // 2]
            if wall - median >= self.slow_ns:
                labels = {
                    k: round(v / 1e6, 1)
                    for k, v in self._it_ns.items()
                    if v >= 2_000_000
                }
                cpu = ""
                if self._cpu_on:
                    # Host work per phase in this iteration: wall and thread CPU.
                    cpu = " host_wall=%s host_cpu=%s" % (
                        json.dumps(
                            {k: round(v / 1e6, 1) for k, v in self._it_wall_ns.items()},
                            separators=(",", ":"),
                        ),
                        json.dumps(
                            {k: round(v / 1e6, 1) for k, v in self._it_cpu_ns.items()},
                            separators=(",", ":"),
                        ),
                    )
                logger.info(
                    "PP slow iter rank %d: wall_ms=%.1f median_ms=%.1f gc_ms=%.1f end=%.3f labels=%s%s",
                    self.pp_rank,
                    wall / 1e6,
                    median / 1e6,
                    gc_ms,
                    time.time(),
                    json.dumps(labels, separators=(",", ":")),
                    cpu,
                )
        self._it_walls.append(wall)
        self._it_ns.clear()
        self._it_cpu_ns.clear()
        self._it_wall_ns.clear()
        self._it_t0 = self._t

    def span(self, label: str) -> _Span:
        return _Span(self, "wait." + label)

    def span_in_phase(self, prefix: str) -> _Span:
        return _Span(self, f"wait.{prefix}.{self._phase}")

    # ---- admission passes ----

    def _relay_totals(self) -> tuple[int, int, int]:
        vote = "wait.relay." + VOTE_CALLER
        return (
            self.ns[vote],
            self.calls[vote],
            self.ns["wait.relay." + TICKET_CALLER],
        )

    def begin_pass(self, queue_len: int) -> None:
        self._pass_queue = queue_len
        self._pass_skips = 0
        self._pass_relay0 = self._relay_totals()

    def note_skip(self, reason: str) -> None:
        self.skips[reason] += 1
        self._pass_skips += 1

    def note_admit_stop(self, reason: str, scanned: int) -> None:
        """How one admission pass ended, and how many queued requests its loop reached."""
        self.admit_stop[reason] += 1
        self.admit_scanned += scanned

    def end_pass(self, admitted_tokens: int) -> None:
        q = self._pass_queue
        self.passes += 1
        b = _bin(q)
        vote_ns, vote_calls, ticket_ns = self._relay_totals()
        v0, c0, t0 = self._pass_relay0
        self.bin_passes[b] += 1
        self.bin_vote_ms[b] += (vote_ns - v0) / 1e6
        self.bin_vote_calls[b] += vote_calls - c0
        self.bin_ticket_ms[b] += (ticket_ns - t0) / 1e6
        if q == 0:
            return
        self.queued_passes += 1
        self.queue_sum += q
        self.queue_max = max(self.queue_max, q)
        self.admitted_tokens += admitted_tokens
        if self.chunk_budget and admitted_tokens < self.chunk_budget:
            self.under_budget_queued += 1
            if self._pass_skips:
                self.lost_tokens_skip_passes += self.chunk_budget - admitted_tokens
        if self._pass_skips:
            self.skip_passes += 1

    def mark_admitted(self) -> None:
        self._admitted_ns = time.perf_counter_ns()
        self._credit_ns = self.ns.get("wait.launch_credit", 0)

    def mark_launch(self) -> None:
        # Reuse the exclusive credit span. Empty passes never reach this point.
        elapsed = time.perf_counter_ns() - self._admitted_ns
        credit = self.ns.get("wait.launch_credit", 0) - self._credit_ns
        self._admit_lead = (elapsed / 1e6, credit / 1e6)
        self.admit_to_launch_ms += self._admit_lead[0]
        self.admit_credit_ms += self._admit_lead[1]

    # ---- GPU forward timing ----

    def forward_event(self):
        """A timing event recorded on the current (forward) stream."""
        event = self._event_factory(enable_timing=True)
        event.record()
        return event

    def on_forward(
        self, pre, start, end, new_tokens: int, cached_tokens: int, has_load: bool
    ) -> None:
        """pre: before the forward's stream waits; start: after them; end: after
        the forward. Gaps are read only once the later event has completed."""
        if len(self._pending) >= _MAX_PENDING_FORWARDS:
            self._pending.popleft()
        k31 = ()
        if self._oncpu:  # K31_ONCPU v0.3: host wall / CPU since the previous forward's launch (scheduler thread only)
            if threading.get_ident() == self._owner:
                t, c = time.perf_counter_ns(), time.thread_time_ns()
                k31 = ((t - self._fwd_t) / 1e6, (c - self._fwd_c) / 1e6)
                self._fwd_t, self._fwd_c = t, c
            else:
                k31 = (-1.0, -1.0)
        self._pending.append(
            (
                self._prev_end,
                pre,
                start,
                end,
                self._pass_queue,
                new_tokens,
                cached_tokens,
                has_load,
                time.time(),
            )
            + (k31 + self._admit_lead)
        )
        self._prev_end = end
        self._drain_events()
        lead = len(self._pending)
        self.lead_n += 1
        self.lead_sum += lead
        self.lead_max = max(self.lead_max, lead)

    def _drain_events(self) -> None:
        while self._pending and self._pending[0][3].query():
            item = self._pending.popleft()
            prev_end, pre, start, end, q, new, cached, has_load, wall = item[:9]
            fwd = start.elapsed_time(end)
            self.fwd_n += 1
            self.fwd_ms += fwd
            if self.chunk_budget and new >= _FULL_SHARE * self.chunk_budget:
                if has_load:
                    self.full_load_n += 1
                    self.full_load_ms += fwd
                    self.full_load_cached += cached
                else:
                    self.full_noload_n += 1
                    self.full_noload_ms += fwd
                    self.full_noload_cached += cached
            cpu = dep = -1.0
            if prev_end is not None:
                cpu = max(0.0, prev_end.elapsed_time(pre))
                dep = max(0.0, pre.elapsed_time(start))
                self.gap_n += 1
                self.gap_cpu_ms += cpu
                self.gap_dep_ms += dep
                if q > 0:
                    self.qgap_n += 1
                    self.qgap_cpu_ms += cpu
                    self.qgap_dep_ms += dep
            if self._fwd_file is not None:
                self._fwd_file.write(
                    f"{wall:.3f},{fwd:.3f},{cpu:.3f},{dep:.3f},{new},{cached},"
                    f"{int(has_load)},{q}"
                    + ("".join(f",{x:.3f}" for x in item[9:]))
                    + "\n"
                )

    # ---- interval log ----

    def snapshot(self, interval_s: float) -> dict:
        self._switch(self._label)
        if self._cpu_on:
            self._cpu_read(self._t)
        r = lambda x: round(x, 2)
        stats = {
            "pp_rank": self.pp_rank,
            "interval_s": r(interval_s),
            "wall_ms": r(sum(self.ns.values()) / 1e6),
            "ms": {k: r(v / 1e6) for k, v in sorted(self.ns.items())},
            "calls": {k: v for k, v in sorted(self.calls.items())},
            "fwd_n": self.fwd_n,
            "fwd_ms": r(self.fwd_ms),
            "gap_n": self.gap_n,
            "gap_cpu_ms": r(self.gap_cpu_ms),
            "gap_dep_ms": r(self.gap_dep_ms),
            "qgap_n": self.qgap_n,
            "qgap_cpu_ms": r(self.qgap_cpu_ms),
            "qgap_dep_ms": r(self.qgap_dep_ms),
            "lead_mean": r(self.lead_sum / max(1, self.lead_n)),
            "lead_max": self.lead_max,
            "full_load_n": self.full_load_n,
            "full_load_ms": r(self.full_load_ms),
            "full_load_cached": self.full_load_cached,
            "full_noload_n": self.full_noload_n,
            "full_noload_ms": r(self.full_noload_ms),
            "full_noload_cached": self.full_noload_cached,
            "passes": self.passes,
            "queued_passes": self.queued_passes,
            "queue_sum": self.queue_sum,
            "queue_max": self.queue_max,
            "skips": dict(self.skips),
            "skip_passes": self.skip_passes,
            "under_budget_queued": self.under_budget_queued,
            "lost_tokens_skip_passes": self.lost_tokens_skip_passes,
            "admit_scanned": self.admit_scanned,
            "admit_skip": dict(self.admit_skip),
            "admit_stop": dict(self.admit_stop),
            "admit_nobatch": dict(self.admit_nobatch),
            "admitted_tokens": self.admitted_tokens,
            "queue_bins": list(QUEUE_BINS),
            "bin_passes": self.bin_passes,
            "bin_vote_ms": [r(x) for x in self.bin_vote_ms],
            "bin_vote_calls": self.bin_vote_calls,
            "bin_ticket_ms": [r(x) for x in self.bin_ticket_ms],
        }
        if self._admit_lead and self.lead_n:
            # lead_n counts launches here, fwd_n counts asynchronously drained events.
            stats["admit_to_launch_ms"] = r(self.admit_to_launch_ms / self.lead_n)
            stats["admit_credit_ms"] = r(self.admit_credit_ms / self.lead_n)
        if self._cpu_on:
            # Per phase, host work only (the phase's waits are apart): wall, thread CPU and
            # wall minus CPU (off CPU: GIL waits, preemption, faults); per wait label its CPU.
            stats["host_wall_ms"] = {k: r(v / 1e6) for k, v in sorted(self.host_wall_ns.items())}
            stats["host_cpu_ms"] = {k: r(v / 1e6) for k, v in sorted(self.host_cpu_ns.items())}
            stats["host_offcpu_ms"] = {
                k: r((v - self.host_cpu_ns.get(k, 0)) / 1e6)
                for k, v in sorted(self.host_wall_ns.items())
            }
            stats["wait_cpu_ms"] = {k: r(v / 1e6) for k, v in sorted(self.wait_cpu_ns.items())}
            stats["switches"] = self.switches
            stats["cpu_reads"] = self.reads
            stats["cpu_offthread"] = self.cpu_offthread
        if self.gc_timer is not None:
            stats["gc"] = self.gc_timer.snapshot()
        if self._oncpu:
            stats["oncpu"] = self._k31_oncpu_stats()
        if self.extra_stats is not None:
            stats.update(self.extra_stats())
        if torch.cuda.is_available():
            # Allocator counters, no device sync; the peak is reset every interval.
            gib = 1 << 30
            stats["mem_gib"] = {
                "max_alloc": r(torch.cuda.max_memory_allocated() / gib),
                "alloc": r(torch.cuda.memory_allocated() / gib),
                "reserved": r(torch.cuda.memory_reserved() / gib),
            }
        return stats

    def _log_loaded_cost(self) -> None:
        """SGLANG_PP_BUBBLE_DIAG_THREAD_CPU, once, after the first interval with serving
        load: measure the stamp cost again (the boot line is measured before load) and log
        it as an effective cost per label switch for this interval's mix of switches,
        spans and thread CPU reads, so that x switches per forward prices the stamps. The
        measurement is booked to host.sub.calibrate in phase calibrate."""
        self._loaded_cost_done = True
        switches, reads = self.switches, self.reads
        spans = sum(self.calls.values())
        phase = self._phase
        self._cpu_read(time.perf_counter_ns())
        self._phase = "calibrate"
        prev = self._switch("host.sub.calibrate")
        cost = _stamp_cost_ns(500)
        self._switch(prev)
        self._cpu_read(self._t)
        self._phase = phase
        total = _stamp_ns(cost, switches, spans, reads)
        logger.info(
            "PP bubble diag thread CPU per label on, rank %d: %.0f ns per label switch, "
            "%.0f ns per sub-span (under load, after %d forwards: effective per switch "
            "for %d switches, %d spans, %d CPU reads; %.1f us per forward; switch %.0f, "
            "wait span %.0f, CPU read %.0f ns)",
            self.pp_rank,
            total / max(1, switches),
            cost["span"],
            self.fwd_n,
            switches,
            spans,
            reads,
            total / max(1, self.fwd_n) / 1e3,
            cost["switch"],
            cost["wait_span"],
            cost["read"],
        )

    def maybe_log(self, now: Optional[float] = None) -> Optional[dict]:
        now = time.monotonic() if now is None else now
        if now - self._logged_at < self.interval_s:
            return None
        self._drain_events()
        if (
            self._cpu_on
            and not self._loaded_cost_done
            and self.fwd_n >= _LOADED_COST_MIN_FWD
        ):
            self._log_loaded_cost()
        stats = self.snapshot(now - self._logged_at)
        logger.info("PP bubble diag: %s", json.dumps(stats, separators=(",", ":")))
        if self._fwd_file is not None:
            self._fwd_file.flush()
        if self.stack_sampler is not None:
            self.stack_sampler.flush()
        self._logged_at = now
        self._reset()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return stats


_diag: Optional[PPBubbleDiag] = None


def init(
    pp_rank: int, event_factory, chunk_budget: int, admit_before_credit: bool = False
) -> Optional[PPBubbleDiag]:
    """Create this process's diag when SGLANG_PP_BUBBLE_DIAG is on."""
    global _diag
    if envs.SGLANG_PP_BUBBLE_DIAG.get():
        fwd_file = None
        fwd_dir = envs.SGLANG_PP_BUBBLE_DIAG_FWD_DIR.get()
        if fwd_dir:
            os.makedirs(fwd_dir, exist_ok=True)
            path = os.path.join(fwd_dir, f"fwd-pp{pp_rank}-{os.getpid()}.csv")
            fwd_file = open(path, "a", buffering=1 << 20)
            header = FWD_CSV_HEADER[:-1]
            if _K31_ONCPU:
                header += _K31_ONCPU_CSV
            if admit_before_credit:
                header += ",admit_to_launch_ms,admit_credit_ms"
            fwd_file.write(header + "\n")
        _diag = PPBubbleDiag(
            pp_rank,
            event_factory,
            envs.SGLANG_PP_BUBBLE_DIAG_INTERVAL_S.get(),
            chunk_budget,
            fwd_file,
        )
        logger.info("PP bubble diag on (SGLANG_PP_BUBBLE_DIAG), rank %d", pp_rank)
        if _THREAD_CPU:
            cost = _stamp_cost_ns()
            logger.info(
                "PP bubble diag thread CPU per label on, rank %d: %.0f ns per label switch, "
                "%.0f ns per sub-span (before load; wait span %.0f, CPU read %.0f ns; "
                "SGLANG_PP_BUBBLE_DIAG_THREAD_CPU: host_wall_ms, host_cpu_ms, host_offcpu_ms "
                "per phase, wait_cpu_ms per wait label, switches, cpu_reads)",
                pp_rank,
                cost["switch"],
                cost["span"],
                cost["wait_span"],
                cost["read"],
            )
        if _ADMIT_SPANS:
            logger.info(
                "PP bubble diag admission sub-spans on "
                "(SGLANG_PP_BUBBLE_DIAG_ADMIT_SPANS), rank %d: host.sub.admit_<site>, "
                "host.sub.load_back, host.sub.l3_gate_peek.<phase>",
                pp_rank,
            )
        if _K31_ONCPU:
            logger.info(
                "K31_ONCPU v0.3 on (SGLANG_K31_PPDIAG_ONCPU), rank %d, %.0f ns a label switch",
                pp_rank,
                _diag._oncpu_call_ns,
            )
        slow_ms = envs.SGLANG_PP_DIAG_SLOW_MS.get()
        if slow_ms > 0:
            _diag.slow_ns = int(slow_ms * 1e6)
            _diag.gc_timer = _GCTimer(pp_rank)
            logger.info("PP slow-event log on, rank %d, %.0f ms", pp_rank, slow_ms)
        hz = envs.SGLANG_PP_STACK_SAMPLE_HZ.get()
        ranks = envs.SGLANG_PP_STACK_SAMPLE_RANKS.get().split(",")
        if fwd_dir and hz > 0 and str(pp_rank) in ranks:
            path = os.path.join(fwd_dir, f"stacks-pp{pp_rank}-{os.getpid()}.txt")
            _diag.stack_sampler = _StackSampler(_diag, threading.get_ident(), hz, path)
            if _diag.gc_timer is None:
                _diag.gc_timer = _GCTimer(pp_rank)
            logger.info(
                "PP stack sampler on, rank %d, %.1f Hz -> %s", pp_rank, hz, path
            )
    elif _ADMIT_SPANS:
        logger.warning(
            "SGLANG_PP_BUBBLE_DIAG_ADMIT_SPANS is set without SGLANG_PP_BUBBLE_DIAG; "
            "no admission sub-spans, rank %d",
            pp_rank,
        )
    if _THREAD_CPU and _diag is None:
        logger.warning(
            "SGLANG_PP_BUBBLE_DIAG_THREAD_CPU is set without SGLANG_PP_BUBBLE_DIAG; "
            "no thread CPU stamps, rank %d",
            pp_rank,
        )
    return _diag


def get() -> Optional[PPBubbleDiag]:
    return _diag


def wait(label: str):
    """Context for a blocking wait; a no-op when the diag is off."""
    return _NULL if _diag is None else _diag.span(label)


def sub(name: str):
    """Context for a named piece of host work, booked as host.sub.<name>."""
    return _NULL if _diag is None else _Span(_diag, "host.sub." + name)


def admit_sub(name: str):
    """sub(name) under SGLANG_PP_BUBBLE_DIAG_ADMIT_SPANS, else a no-op."""
    return _NULL if _diag is None or not _ADMIT_SPANS else _Span(_diag, "host.sub." + name)


def admit_sub_in_phase(name: str):
    """admit_sub, labelled with the loop phase it runs in."""
    if _diag is None or not _ADMIT_SPANS:
        return _NULL
    return _Span(_diag, f"host.sub.{name}.{_diag._phase}")


def wait_in_phase(prefix: str):
    return _NULL if _diag is None else _diag.span_in_phase(prefix)


def relay_wait():
    """Context for a HiCache PP relay receive, labelled by the function that
    called _all_reduce (frames: relay_wait <- _pp_sync <- _all_reduce <- caller)."""
    if _diag is None:
        return _NULL
    frame = sys._getframe(3)
    if frame.f_code.co_name == "agree_on_all_ranks":
        frame = frame.f_back
    return _diag.span("relay." + frame.f_code.co_name)


# SGLANG_LOG_PREFILL_SKIPS (default off; created on PP rank 0, attention TP rank 0): why
# prefill admission passes over waiting requests. Each pass (Scheduler.get_new_batch_prefill)
# gives every waiting request it does not admit exactly one reason, the first one it met:
# - a `continue` site of the scan names the request it passed over;
# - the site that ended the scan names the request it stopped at. A pass-wide limit
#   (PREFILL_SKIP_WIDE) also names every request behind it; after any other stop the
#   requests the scan never reached count as order_stop (behind[<stop>] splits them);
# - requests the scan admitted that the pass then undid count as p_kv_shortfall or
#   p_mamba_short.
# So per pass sum(skip) = waiting - admitted. fit[<reason>] counts the requests of that
# reason whose uncached tokens fit the room the pass left (budget - pass new tokens).
# One "Prefill skips: {json}" line per SGLANG_LOG_PREFILL_SKIPS_INTERVAL_S, summed over its
# passes. Logging only.

# Stops that refuse every remaining request alike, whatever its size.
PREFILL_SKIP_WIDE = frozenset(
    {
        "micro_batch",  # pp_max_micro_batch_size requests in the micro-batch
        "req_rows",  # no free req_to_token row (max-running-requests, rows held in flight)
        "batch_full",  # batch_is_full set before the count
        "delay",  # min_free_slots_delayer
        "test_retract",
        "chunk_parked",  # a parked chunk found no budget
        "budget_spent",  # token budget (chunk / input) used up by the admitted requests
        "p_kv_full",  # P KV budget used up by the admitted requests
        "p_mamba_full",  # P Mamba / state slots used up by the admitted requests
        "prefill_max_reqs",  # --prefill-max-requests per pass
        "prefill_delayer",
    }
)
# Scheduler._admit_full_reason's names.
PREFILL_SKIP_FULL_REASON = {"full_seq": "micro_batch", "full_rows": "req_rows", "full_flag": "batch_full"}


class PrefillSkipLog:
    def __init__(
        self, pp_rank: int, budget: int, interval_s: float, work, clock=time.monotonic
    ):
        """work(req): the request's uncached prefill tokens (SchedulePolicy._shortest_prefill_work)."""
        self.pp_rank = pp_rank
        self.budget = budget
        self.interval_s = interval_s
        self._work = work
        self._clock = clock
        self._logged_at = clock()
        self._reset()
        self.begin_pass([], None, rows_free=0)

    def _reset(self) -> None:
        self.passes = self.batches = self.idle = self.full = 0
        self.new_tokens = self.reqs = self.admitted = self.waiting = 0
        self.rows_free = self.inflight = self.bootstrap = self.meta_full = 0
        self.skip: Dict[str, int] = defaultdict(int)
        self.fit: Dict[str, int] = defaultdict(int)
        self.stops: Dict[str, int] = defaultdict(int)
        self.behind: Dict[str, int] = defaultdict(int)

    def begin_pass(
        self,
        waiting_queue: List,
        chunked_req,
        *,
        rows_free: int,
        inflight: int = 0,
        bootstrap: int = 0,
        meta_free: Optional[int] = None,
    ) -> None:
        self._n = len(waiting_queue)
        self._prior = chunked_req
        self._noted: List[tuple] = []  # (reason, uncached tokens) per request passed over
        self._closed = set()  # decode DPs whose credit closed in this pass
        self._ctx = (rows_free, inflight, bootstrap, meta_free == 0)

    def skip_req(self, req, reason: str) -> None:
        """A `continue` site passed req over."""
        self._noted.append((reason, self._work(req)))

    def decode_skip(self, req, credits: Dict) -> None:
        """_pp_pd_decode_room refused req: its decode DP is not known yet, its own credit
        does not fit (the first refusal on that DP this pass), or an earlier one closed it."""
        dst = req.disagg_dst_dp
        if dst is None or dst not in credits:
            reason = "decode_dst_unknown"
        elif dst in self._closed:
            reason = "decode_dp_closed"
        else:
            self._closed.add(dst)
            reason = "decode_credit"
        self.skip_req(req, reason)

    def stop(self, waiting_queue: List, reason: str, start: int) -> None:
        """The scan ended at waiting_queue[start]; it and the requests behind it are not admitted."""
        rest = waiting_queue[start:]
        if not rest:
            return
        self.stops[reason] += 1
        if reason in PREFILL_SKIP_WIDE:
            for req in rest:
                self.skip_req(req, reason)
            return
        self.skip_req(rest[0], reason)
        if len(rest) > 1:
            for req in rest[1:]:
                self.skip_req(req, "order_stop")
            self.behind[reason] += len(rest) - 1

    def refused(self, waiting_queue: List, req, added: bool, no_token: bool, adder) -> None:
        """add_one_req's verdict (no_token: NO_TOKEN, else OTHER) ended the scan at req. added:
        req went in, and the verdict is the budget left after it; else adder.refused names the
        site that turned req away."""
        start = waiting_queue.index(req)
        if added:
            if not no_token:
                reason = "budget_spent"
            elif adder.memory_budget.has_capacity():
                reason = "p_mamba_full"
            else:
                reason = "p_kv_full"
            self.stop(waiting_queue, reason, start + 1)
        else:
            reason = adder.refused or ("p_kv" if no_token else "other")
            self.stop(waiting_queue, reason, start)

    def defer(self, reqs: List, reason: str) -> None:
        """The scan admitted reqs, then the pass undid them."""
        for req in reqs:
            if req is not self._prior:
                self.skip_req(req, reason)

    def end_pass(self, batch) -> Optional[dict]:
        reqs = batch.reqs if batch is not None else []
        if self._n == 0 and not reqs:
            self.idle += 1
            return self._maybe_log()
        new = batch.extend_num_tokens if batch is not None else 0
        admitted = sum(r is not self._prior for r in reqs)
        room = self.budget - new
        for reason, work in self._noted:
            self.skip[reason] += 1
            self.fit[reason] += work <= room
        # A request no site named (a gap in the sites above); 0 when they are complete.
        unnamed = self._n - admitted - len(self._noted)
        if unnamed:
            self.skip["unnamed"] += unnamed
        rows_free, inflight, bootstrap, meta_full = self._ctx
        self.passes += 1
        self.batches += batch is not None
        self.full += new >= self.budget
        self.new_tokens += new
        self.reqs += len(reqs)
        self.admitted += admitted
        self.waiting += self._n
        self.rows_free += rows_free
        self.inflight += inflight
        self.bootstrap += bootstrap
        self.meta_full += meta_full
        return self._maybe_log()

    def snapshot(self, interval_s: float) -> dict:
        n = max(self.passes, 1)
        return {
            "pp_rank": self.pp_rank,
            "interval_s": round(interval_s, 2),
            "budget": self.budget,
            "passes": self.passes,
            "batches": self.batches,
            "idle": self.idle,
            "full": self.full,
            "new_tokens": self.new_tokens,
            "reqs": self.reqs,
            "admitted": self.admitted,
            "waiting": self.waiting,
            "rows_free_mean": round(self.rows_free / n, 1),
            "inflight_mean": round(self.inflight / n, 1),
            "bootstrap_mean": round(self.bootstrap / n, 1),
            "meta_full": self.meta_full,
            "skip": dict(sorted(self.skip.items())),
            "fit": {k: v for k, v in sorted(self.fit.items()) if v},
            "stop": dict(sorted(self.stops.items())),
            "behind": dict(sorted(self.behind.items())),
        }

    def _maybe_log(self) -> Optional[dict]:
        now = self._clock()
        if now - self._logged_at < self.interval_s:
            return None
        stats = self.snapshot(now - self._logged_at)
        logger.info("Prefill skips: %s", json.dumps(stats, separators=(",", ":")))
        self._logged_at = now
        self._reset()
        return stats
