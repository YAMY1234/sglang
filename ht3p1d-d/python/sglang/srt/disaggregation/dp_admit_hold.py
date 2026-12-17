"""DP admission hold for PD decode under DP attention (default off; pdep PDEP178.1).

With PD disaggregation the decode DP rank is chosen when a request arrives, about one TTFT before its KV lands, so the
running-row balance at landing is left to chance: on rhea:185603 the owned counts that load_balance_method=total_requests
balances stay within 1.02-1.03 (busiest / mean) while the running rows reach 1.10-1.11, and decode step time follows the
busiest rank's rows. With SGLANG_DP_ADMIT_HOLD=H (H >= 0) a decode rank admits a landed request into its running batch
only while its rows stay below mean_load + H, where mean_load is the mean over DP ranks of (running + landed waiting)
gathered on the previous step; a request held SGLANG_DP_ADMIT_HOLD_MAX_STEPS steps (default 40) is admitted anyway.
Decisions use only state that is the same on every rank of a DP group (gathered loads, forward counter), so the TP / CP
ranks of one group admit the same requests. Unset or negative H = off (no extra gather column, no cap).

v0.2 (trtht TRTHTR121.4): SGLANG_DP_ADMIT_HOLD_CTL=<file> arms a control-file mode for an off / on A/B on one server. The file
holds an integer N: N >= 1 -> H = N; 0 or any other text -> off; missing or blank -> the env value (unset = off). Each rank
reads it at most once per CTL_PERIOD_S and publishes its read in one more gathered column (0 = off, else milli-rows + 1); every rank
applies max() of that column from the same all-gathered tensor, so all ranks of all DP groups switch on the same step. When
armed, the load column is gathered even while H is off. CTL unset = v0.1 behaviour.
"""

import logging
import math
import os
import time
from typing import Optional, Sequence

_LAST_GLOBAL_LOADS: Optional[list] = None
logger = logging.getLogger(__name__)
CTL_WORD = "SGLANG_DP_ADMIT_HOLD_CTL"
CTL_PERIOD_S = 1.0
CTL_OFF = 0  # off encodes as 0, so an off row adds nothing to the all-reduce path's all-zero 'missing' test


def _parse_ctl(raw: Optional[str], default: Optional[float]) -> Optional[float]:
    """Control-file text -> H or None (off). Missing / blank -> default; integer N >= 1 -> N; anything else -> off."""
    if raw is None or raw.strip() == "":
        return default
    try:
        n = int(raw.strip())
    except ValueError:
        return None
    return float(n) if n >= 1 else None


def _enc(hold: Optional[float]) -> int:
    return CTL_OFF if hold is None else int(round(hold * 1000)) + 1


def _dec(v: int) -> Optional[float]:
    v = int(v)
    return None if v <= 0 else (v - 1) / 1000.0


def _parse_hold(raw: Optional[str]) -> Optional[float]:
    if raw is None or raw.strip() == "":
        return None
    value = float(raw)
    return value if value >= 0 else None


class DPAdmitHold:
    def __init__(self, hold: Optional[float], max_steps: int = 40, ctl: Optional[str] = None):
        self.hold = hold
        self.env_hold = hold
        self.max_steps = max(0, int(max_steps))
        self.ctl = ctl or None
        self._ctl_next = float("-inf")
        self._ctl_local = _enc(hold)

    @classmethod
    def from_env(cls) -> "DPAdmitHold":
        return cls(
            _parse_hold(os.environ.get("SGLANG_DP_ADMIT_HOLD")),
            int(os.environ.get("SGLANG_DP_ADMIT_HOLD_MAX_STEPS", "40")),
            os.environ.get(CTL_WORD) or None,
        )

    @property
    def ctl_armed(self) -> bool:
        return self.ctl is not None

    @property
    def enabled(self) -> bool:
        """Gather the load column and run the hook (v0.1: H set; v0.2: also whenever the control file is armed)."""
        return self.hold is not None or self.ctl is not None

    def local_ctl(self, now: Optional[float] = None) -> int:
        """This rank's read of the control file for the gathered column (0 = off, else milli-rows + 1); cached CTL_PERIOD_S."""
        if self.ctl is None:
            return CTL_OFF
        now = time.monotonic() if now is None else now
        if now >= self._ctl_next:
            self._ctl_next = now + CTL_PERIOD_S
            try:
                with open(self.ctl) as f:
                    raw = f.read(64)
            except OSError:
                raw = None
            self._ctl_local = _enc(_parse_ctl(raw, self.env_hold))
        return self._ctl_local

    def set_effective(self, gathered: Optional[Sequence[int]]) -> None:
        """Apply max() of the gathered control column (same tensor on every rank, so every rank switches on the same step)."""
        if self.ctl is None or not gathered:
            return
        new = _dec(max(int(v) for v in gathered))
        if new != self.hold:
            logger.info("DP_ADMIT_HOLD_CTL effective H %s -> %s (max_steps %d)", self.hold, new, self.max_steps)
            self.hold = new

    def cap_rows(self, global_loads: Optional[Sequence[int]]) -> Optional[int]:
        """Largest running-row count this rank may reach by admitting held requests; None = no cap."""
        if self.hold is None or not global_loads or len(global_loads) < 2:
            return None
        target = sum(global_loads) / len(global_loads)
        # admit while rows < target + H  <=>  rows after admission <= ceil(target + H)
        return math.ceil(target + self.hold - 1e-9)

    def expired(self, enter_ct: int, now_ct: int) -> bool:
        return now_ct - enter_ct >= self.max_steps

    def may_admit(self, rows_now: int, cap_rows: Optional[int], expired: bool) -> bool:
        return cap_rows is None or expired or rows_now < cap_rows


_HOLD: Optional[DPAdmitHold] = None


def get_dp_admit_hold() -> DPAdmitHold:
    global _HOLD
    if _HOLD is None:
        _HOLD = DPAdmitHold.from_env()
        if _HOLD.ctl_armed:
            logger.info("DP_ADMIT_HOLD_CTL armed ctl=%s env_hold=%s max_steps=%d", _HOLD.ctl, _HOLD.env_hold, _HOLD.max_steps)
    return _HOLD


def record_global_loads(loads: Optional[list]) -> None:
    global _LAST_GLOBAL_LOADS
    _LAST_GLOBAL_LOADS = loads


def last_global_loads() -> Optional[list]:
    return _LAST_GLOBAL_LOADS


_LOCAL_LOAD = 0


def set_local_load(n: int) -> None:
    """This rank's running + landed-waiting requests, gathered with the next MLP sync."""
    global _LOCAL_LOAD
    _LOCAL_LOAD = int(n)


def local_load() -> int:
    return _LOCAL_LOAD
