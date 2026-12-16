"""PD prefill loop timing (SGLANG_PSOVH_PSTAT=<dir>, default off).

One row per prefill batch launched by event_loop_overlap_disagg_prefill: host time by
loop stage since the previous launch, the batch's shape (sequences, new tokens, true
prefix tokens incl. continuation chunks, waiting and inflight queues), and two
forward-stream CUDA events around run_batch: GPU gap before the batch, span, period.
Events are harvested once complete (no sync). Per-thread CPU time every 10 s.
"""

from __future__ import annotations

import os
import socket
import threading
import time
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
        self._harvest()
        now = _now()
        if now - self.last_flush > 10_000_000_000:
            self.last_flush = now
            self._flush(now)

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


def init() -> Optional[PrefillStat]:
    out_dir = os.environ.get("SGLANG_PSOVH_PSTAT", "")
    return PrefillStat(out_dir) if out_dir else None
