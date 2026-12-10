"""L70: one log line per (flag, shape) when a gated path actually runs (arm engage gates)."""
import logging

_log = logging.getLogger(__name__)
_seen = set()


def mark(flag, **kv):
    key = (flag,) + tuple(sorted(kv.items()))
    if key in _seen:
        return
    _seen.add(key)
    _log.info("L70 %s engaged %s", flag, " ".join(f"{k}={v}" for k, v in sorted(kv.items())))
