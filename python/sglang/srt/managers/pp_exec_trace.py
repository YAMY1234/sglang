"""Per-iteration host phase + GPU forward timeline for the PP prefill loop (w11).

SGLANG_PP_PHASE_TRACE=1 turns it on; files go to SGLANG_PP_TRACE_DIR (default
/tmp/pp-trace), one per PP rank: pp<rank>.trace. Off = every hook is a None
check. Each iteration line:
  I <it> <mb> <ntok> <nreq> <name>=<ns> ...   (CLOCK_MONOTONIC ns, same node clock)
Each launched forward (resolved later, lazily, from CUDA events):
  G <it> <gpu_start_ns> <gpu_end_ns>
GPU times are mapped to the host clock through one reference event recorded
on an idle device right after a synchronize (drift is < 0.1 ms over minutes).
"""

from __future__ import annotations

import os
import time
from collections import deque
from typing import List, Optional, Tuple

import torch


class PPPhaseTrace:
    def __init__(self, pp_rank: int, device):
        self.pp_rank = pp_rank
        d = os.environ.get("SGLANG_PP_TRACE_DIR", "/tmp/pp-trace")
        os.makedirs(d, exist_ok=True)
        self.path = os.path.join(d, f"pp{pp_rank}.trace")
        self.f = open(self.path, "w", buffering=1 << 20)
        self.max_iters = int(os.environ.get("SGLANG_PP_TRACE_MAX_ITERS", "2000000"))
        # Idle spins (no forward, < 2 ms) are not written.
        self.min_idle_ns = int(os.environ.get("SGLANG_PP_TRACE_MIN_IDLE_US", "2000")) * 1000
        self.it = -1
        self.marks: List[Tuple[str, int]] = []
        self.ntok = 0
        self.nreq = 0
        self.mb = -1
        self.pending: deque = deque()
        self.subs = {}
        self._ev_start = None
        torch.cuda.synchronize(device)
        self.ref = torch.cuda.Event(enable_timing=True)
        self.ref.record(torch.cuda.current_stream(device))
        self.ref.synchronize()
        self.t_ref = time.monotonic_ns()
        self._last_flush = time.monotonic()
        self.f.write(
            f"# rank {pp_rank} t_ref {self.t_ref} wall_ns {time.time_ns()} mono_ns {time.monotonic_ns()}\n"
        )

    @staticmethod
    def maybe_create(pp_rank: int, device) -> Optional["PPPhaseTrace"]:
        if os.environ.get("SGLANG_PP_PHASE_TRACE", "0") not in ("1", "true", "on"):
            return None
        return PPPhaseTrace(pp_rank, device)

    # ---- host phases
    def begin(self, mb: int) -> None:
        self.it += 1
        self.mb = mb
        self.ntok = 0
        self.nreq = 0
        self.marks = [("b", time.monotonic_ns())]
        self.subs = {}

    def mark(self, name: str) -> None:
        self.marks.append((name, time.monotonic_ns()))

    def sub(self, name: str, ns: int) -> None:
        self.subs[name] = self.subs.get(name, 0) + ns

    def set_batch(self, batch) -> None:
        if batch is None:
            return
        try:
            self.nreq = len(batch.reqs)
            self.ntok = int(getattr(batch, "extend_num_tokens", 0) or 0)
        except Exception:
            pass

    def end(self) -> None:
        self.marks.append(("e", time.monotonic_ns()))
        keep = self.ntok > 0 or (self.marks[-1][1] - self.marks[0][1]) >= self.min_idle_ns
        if keep and self.it < self.max_iters:
            s = " ".join(f"{n}={t}" for n, t in self.marks)
            self.f.write(f"I {self.it} {self.mb} {self.ntok} {self.nreq} {s}\n")
            if self.subs and keep:
                self.f.write(
                    f"S {self.it} "
                    + " ".join(f"{k}={v}" for k, v in self.subs.items())
                    + "\n"
                )
        self._resolve()
        now = time.monotonic()
        if now - self._last_flush > 5.0:
            self.f.flush()
            self._last_flush = now

    # ---- GPU forward span (call on the forward stream)
    def gpu_start(self) -> None:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self._ev_start = ev

    def gpu_end(self) -> None:
        if self._ev_start is None:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self.pending.append((self.it, self._ev_start, ev))
        self._ev_start = None

    def _resolve(self) -> None:
        while self.pending and self.pending[0][2].query():
            it, s, e = self.pending.popleft()
            gs = self.t_ref + int(self.ref.elapsed_time(s) * 1e6)
            ge = self.t_ref + int(self.ref.elapsed_time(e) * 1e6)
            if it < self.max_iters:
                self.f.write(f"G {it} {gs} {ge}\n")
