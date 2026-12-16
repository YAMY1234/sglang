"""PD prefill loop timing (SGLANG_PSOVH_PSTAT=<dir>, default off).

One row per prefill batch launched by event_loop_overlap_disagg_prefill: host time by
loop stage since the previous launch, the batch's shape (sequences, new tokens, true
prefix tokens incl. continuation chunks, waiting and inflight queues), and two
forward-stream CUDA events around run_batch: GPU gap before the batch, span, period.
Events are harvested once complete (no sync). Per-thread CPU time every 10 s.

Diagnosis only (default off): SGLANG_PSOVH_SAMPLE=<period_us>:<first_fct>:<last_fct>
samples the scheduler thread's Python stack from a daemon thread over those batches
(time between samples is charged to the stack seen); SGLANG_PSOVH_SYNCDBG=<first_fct>:<last_fct> turns on torch sync-debug
warnings for those batches and counts each synchronizing call by stack;
SGLANG_PSOVH_HOST_SPIN_MS=<ms> busy-spins (GIL held) after each launch, standing in for
the served P's post-launch host work on a rig. SGLANG_PSOVH_KINETO=<first_fct>:<n> records a
CPU+CUDA torch profiler trace over n batches (<base>.kineto.json.gz; the stop and export stall
the loop for seconds, so unscored runs only).
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import traceback
import warnings
from typing import List, Optional

import torch

_now = time.perf_counter_ns

_HOST = ("in", "boot", "sched", "launch", "wait", "sync", "res", "infl", "tail")
_COLS = ("fct", "t_ms", "bs", "new", "prefix", "nq", "ninfl") + _HOST


class PrefillStat:
    def __init__(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        base = f"{out_dir}/{socket.gethostname()}-{os.getpid()}"
        self.f = open(base + ".csv", "a", buffering=1 << 20)
        self.fg = open(base + ".gpu.csv", "a", buffering=1 << 20)
        self.ft = open(base + ".thr.csv", "a")
        self.f.write(",".join(_COLS) + "\n")
        self.fg.write("fct,gap_us,span_us,period_us\n")
        self.ft.write("t_ms,tid,name,cpu_s\n")
        self.t0 = self.last = self.last_flush = _now()
        self.row = dict.fromkeys(_HOST, 0)
        self.rows: List[str] = []
        self.grows: List[str] = []
        self.pending = []
        self.prev_b = None
        self.free_ev: List[torch.cuda.Event] = []
        self.thr_prev = {}
        self.base = base
        self.spin_ns = int(float(os.environ.get("SGLANG_PSOVH_HOST_SPIN_MS", "0") or 0) * 1e6)
        sp = os.environ.get("SGLANG_PSOVH_SAMPLE", "")
        self.sp_range = tuple(int(x) for x in sp.split(":")[1:]) if sp else None
        self.sampler = None
        if sp:
            self.sampler = _Sampler(base, int(sp.split(":")[0]) * 1e-6, threading.get_ident())
            self.sampler.start()
        kt = os.environ.get("SGLANG_PSOVH_KINETO", "")
        self.kt_range = None
        if kt:
            first, n = (int(x) for x in kt.split(":"))
            self.kt_range = (first, first + n)
        self.kt = None
        sd = os.environ.get("SGLANG_PSOVH_SYNCDBG", "")
        self.sd_range = tuple(int(x) for x in sd.split(":")) if sd else None
        self.sd_on = False
        self.sd_acc = {}
        if self.sd_range:
            warnings.filterwarnings("always", message=".*synchroniz.*")
            orig = warnings.showwarning

            def show(message, category, filename, lineno, file=None, line=None):
                if "synchroniz" not in str(message):
                    return orig(message, category, filename, lineno, file, line)
                st = traceback.StackSummary.extract(
                    traceback.walk_stack(sys._getframe(1)), limit=40, lookup_lines=False
                )
                key = _key(reversed(st))
                self.sd_acc[key] = self.sd_acc.get(key, 0) + 1

            warnings.showwarning = show

    def mark(self, key: str) -> None:
        t = _now()
        self.row[key] += t - self.last
        self.last = t

    def _ev(self) -> torch.cuda.Event:
        return self.free_ev.pop() if self.free_ev else torch.cuda.Event(enable_timing=True)

    def gpu_a(self, stream, fct: int) -> None:
        ev = self._ev()
        ev.record(stream)
        self.pending.append([fct, ev, None])

    def gpu_b(self, stream) -> None:
        ev = self._ev()
        ev.record(stream)
        self.pending[-1][2] = ev

    def launched(self, sched, batch) -> None:
        """After run_batch: one row with the host time accumulated since the previous launch."""
        self.mark("launch")
        r = self.row
        self.rows.append(
            f"{sched.forward_ct},{(_now() - self.t0) / 1e6:.3f},{batch.batch_size()},{batch.extend_num_tokens},"
            f"{sum(batch.prefix_lens)},"
            f"{len(sched.waiting_queue)},{len(sched.disagg_prefill_inflight_queue)},"
            + ",".join(str(r[k] // 1000) for k in _HOST)
        )
        for k in r:
            r[k] = 0
        if self.sampler is not None:
            self.sampler.on = self.sp_range[0] <= sched.forward_ct < self.sp_range[1]
        if self.sd_range:
            on = self.sd_range[0] <= sched.forward_ct < self.sd_range[1]
            if on != self.sd_on:
                self.sd_on = on
                torch.cuda.set_sync_debug_mode(1 if on else 0)
                if not on:
                    with open(self.base + ".sync.txt", "w") as fh:
                        for k, n in sorted(self.sd_acc.items(), key=lambda x: -x[1]):
                            fh.write(f"{n} {k}\n")
        if self.kt_range:
            self._kineto(sched.forward_ct)
        self._harvest()
        now = _now()
        if now - self.last_flush > 10_000_000_000:
            self.last_flush = now
            self._flush(now)
        if self.spin_ns:
            end = _now() + self.spin_ns
            while _now() < end:
                pass

    def _kineto(self, fct: int) -> None:
        if self.kt is None and self.kt_range[0] <= fct < self.kt_range[1]:
            from torch.profiler import ProfilerActivity, profile

            self.kt = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            self.kt.start()
        elif self.kt is not None and fct >= self.kt_range[1]:
            self.kt.stop()
            self.kt.export_chrome_trace(self.base + ".kineto.json.gz")
            self.kt, self.kt_range = None, None

    def _harvest(self) -> None:
        while self.pending and self.pending[0][2] is not None and self.pending[0][2].query():
            fct, a, b = self.pending.pop(0)
            if self.prev_b is not None:
                pb = self.prev_b
                self.grows.append(
                    f"{fct},{pb.elapsed_time(a) * 1e3:.1f},{a.elapsed_time(b) * 1e3:.1f},{pb.elapsed_time(b) * 1e3:.1f}"
                )
                self.free_ev.append(pb)
            self.free_ev.append(a)
            self.prev_b = b

    def _flush(self, now: int) -> None:
        if self.rows:
            self.f.write("\n".join(self.rows) + "\n")
            self.rows = []
        if self.grows:
            self.fg.write("\n".join(self.grows) + "\n")
            self.grows = []
        self.f.flush()
        self.fg.flush()
        names = {t.native_id: t.name for t in threading.enumerate()}
        tck = os.sysconf("SC_CLK_TCK")
        out = []
        for tid in os.listdir("/proc/self/task"):
            try:
                with open(f"/proc/self/task/{tid}/stat") as fh:
                    s = fh.read()
            except OSError:
                continue
            rp = s.rfind(")")
            fields = s[rp + 2 :].split()
            cpu = (int(fields[11]) + int(fields[12])) / tck
            d = cpu - self.thr_prev.get(tid, 0.0)
            self.thr_prev[tid] = cpu
            if d > 0.05:
                name = names.get(int(tid), s[s.find("(") + 1 : rp]).replace(",", ";")
                out.append(f"{(now - self.t0) / 1e6:.0f},{tid},{name},{d:.2f}")
        if out:
            self.ft.write("\n".join(out) + "\n")
            self.ft.flush()


def _key(frames) -> str:
    return ";".join(
        f"{f.filename.rsplit('/sglang/', 1)[-1]}:{f.lineno}:{f.name}" for f in frames
    )


class _Sampler(threading.Thread):
    """Charge wall time between samples to the scheduler thread's stack (root..leaf)."""

    def __init__(self, base: str, period: float, ident: int):
        super().__init__(daemon=True, name="psovh-sampler")
        self.base, self.period, self.main = base, period, ident
        self.acc = {}
        self.on = False

    def run(self) -> None:
        last = last_dump = _now()
        stop = ("run_batch", "event_loop_overlap_disagg_prefill")
        while True:
            time.sleep(self.period)
            now = _now()
            dt, last = now - last, now
            if not self.on:
                if now - last_dump > 30_000_000_000 and self.acc:
                    last_dump = now
                    self.dump(now)
                continue
            f = sys._current_frames().get(self.main)
            stk = []
            while f is not None and len(stk) < 48:
                c = f.f_code
                stk.append(
                    f"{c.co_filename.rsplit('/sglang/', 1)[-1]}:{f.f_lineno}:{c.co_name}"
                )
                if c.co_name in stop:
                    break
                f = f.f_back
            f = None
            key = ";".join(reversed(stk))
            a = self.acc.get(key)
            if a is None:
                self.acc[key] = [dt, 1]
            else:
                a[0] += dt
                a[1] += 1
            if now - last_dump > 30_000_000_000:
                last_dump = now
                self.dump(now)

    def dump(self, now: int) -> None:
        items = sorted(self.acc.items(), key=lambda x: -x[1][0])
        leaf = {}
        for k, (ns, n) in items:
            rb = k.split(";", 1)[0].endswith(":run_batch")
            v = leaf.setdefault(("RB|" if rb else "LP|") + k.rsplit(";", 1)[-1], [0, 0])
            v[0] += ns
            v[1] += n
        tmp = self.base + ".stk.tmp"
        with open(tmp, "w") as fh:
            fh.write(f"# t_ms {(now - _T0) / 1e6:.0f} keys {len(items)}\n")
            fh.write("# by leaf: ms samples leaf\n")
            for lk, (ns, n) in sorted(leaf.items(), key=lambda x: -x[1][0])[:200]:
                fh.write(f"L {ns / 1e6:.1f} {n} {lk}\n")
            fh.write("# by stack: ms samples stack(root..leaf)\n")
            for k, (ns, n) in items[:600]:
                fh.write(f"S {ns / 1e6:.1f} {n} {k}\n")
        os.replace(tmp, self.base + ".stk.txt")


_T0 = _now()


def init() -> Optional[PrefillStat]:
    out_dir = os.environ.get("SGLANG_PSOVH_PSTAT", "")
    return PrefillStat(out_dir) if out_dir else None
