"""Per-round GPU stamps of the DFLASH decode step (SGLANG_DFLASH_STEP_STAMPS=N).

Each decode round records CUDA events on the current stream at its phase boundaries. A round
is resolved only once its last event has completed (``Event.query``), so the hot loop never
synchronizes. Every N resolved rounds, p50 / p90 of each phase in ms are logged.

Phases: prep (round start to draft launch), draft (draft forward and proposal), gap (draft
end to verify launch), verify (target verify forward), post (accept, commit and appends),
step (round start to round end) and idle (previous round end to this round start).
"""

import logging
from collections import deque
from typing import Dict, List, Optional

import msgspec
import torch

logger = logging.getLogger(__name__)

_MARKS = ("start", "draft_start", "draft_end", "verify_start", "verify_end", "end")
_PHASES = (
    ("prep", "start", "draft_start"),
    ("draft", "draft_start", "draft_end"),
    ("gap", "draft_end", "verify_start"),
    ("verify", "verify_start", "verify_end"),
    ("post", "verify_end", "end"),
    ("step", "start", "end"),
)
# Rounds whose events have not completed yet; beyond this, new rounds go unstamped.
_MAX_PENDING = 256


class _Round(msgspec.Struct):
    events: Dict[str, torch.cuda.Event]
    bs: int = 0


class DFlashStepStamps:
    def __init__(self, *, every: int, label: str):
        self._every = every
        self._label = label
        self._free: List[Dict[str, torch.cuda.Event]] = []
        self._pending: deque = deque()
        self._current: Optional[_Round] = None
        self._last_end: Optional[torch.cuda.Event] = None
        self._last_round_events: Optional[Dict[str, torch.cuda.Event]] = None
        self._samples: Dict[str, List[float]] = {}
        self._bs: List[int] = []
        self._resolved = 0
        self._skipped = 0
        logger.info(
            "DFLASH step stamps ON (%s): CUDA events per decode round, p50/p90 every %d rounds",
            label,
            every,
        )

    def begin(self) -> None:
        self._drain()
        if len(self._pending) >= _MAX_PENDING:
            self._current = None
            self._skipped += 1
            return
        events = self._free.pop() if self._free else {
            m: torch.cuda.Event(enable_timing=True) for m in _MARKS
        }
        self._current = _Round(events=events)
        events["start"].record()

    def mark(self, name: str) -> None:
        if self._current is not None:
            self._current.events[name].record()

    def end(self, *, bs: int) -> None:
        if self._current is None:
            return
        self._current.events["end"].record()
        self._current.bs = bs
        self._pending.append(self._current)
        self._current = None

    def _drain(self) -> None:
        while self._pending and self._pending[0].events["end"].query():
            done = self._pending.popleft()
            ev = done.events
            for phase, a, b in _PHASES:
                self._samples.setdefault(phase, []).append(ev[a].elapsed_time(ev[b]))
            if self._last_end is not None:
                self._samples.setdefault("idle", []).append(
                    self._last_end.elapsed_time(ev["start"])
                )
            self._bs.append(done.bs)
            # The previous round's events go back to the pool; keep this round's end
            # alive as the next round's idle reference.
            if self._last_round_events is not None:
                self._free.append(self._last_round_events)
            self._last_end = ev["end"]
            self._last_round_events = ev
            self._resolved += 1
            if self._resolved % self._every == 0:
                self._log()

    def _log(self) -> None:
        parts = []
        for phase in ("draft", "gap", "verify", "post", "prep", "idle", "step"):
            xs = sorted(self._samples.get(phase, ()))
            if xs:
                parts.append(
                    f"{phase} {xs[len(xs) // 2]:.3f}/{xs[min(len(xs) - 1, (len(xs) * 9) // 10)]:.3f}"
                )
        bs = sorted(self._bs)
        logger.info(
            "DFLASH step stamps (%s) rounds=%d bs p50 %d: %s ms p50/p90 (skipped %d)",
            self._label,
            len(bs),
            bs[len(bs) // 2] if bs else 0,
            ", ".join(parts),
            self._skipped,
        )
        self._samples = {}
        self._bs = []
