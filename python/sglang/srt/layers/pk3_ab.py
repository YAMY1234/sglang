"""Same-server prefill A/B (PKERN3, default off). SGLANG_PK3_AB_CTL=<file> holding 0 or 1 picks the arm, and
SGLANG_PK3_AB_KEYS="KEY=a/b|..." sets each KEY to a (arm 0) or b (arm 1) in os.environ. ModelRunner.forward calls
refresh() once per batch (the file is read at most every 0.25 s); toggled paths read os.environ per call, so the
A/B needs an eager prefill (no captured prefill graph)."""

import os
import time

_CTL = os.environ.get("SGLANG_PK3_AB_CTL", "")
_KEYS = [
    (k, v.split("/", 1))
    for k, v in (x.split("=", 1) for x in os.environ.get("SGLANG_PK3_AB_KEYS", "").split("|") if x)
]
_state = {"t": 0.0, "arm": -1}


def refresh() -> None:
    if not _CTL:
        return
    now = time.monotonic()
    if now - _state["t"] < 0.25:
        return
    _state["t"] = now
    try:
        with open(_CTL) as f:
            arm = 1 if f.read().strip() == "1" else 0
    except OSError:
        arm = 0
    if arm != _state["arm"]:
        _state["arm"] = arm
        for k, (a, b) in _KEYS:
            os.environ[k] = b if arm else a
