"""Per-request HiCache miss trace, one JSONL record per admitted request.

Enabled by SGLANG_HICACHE_MISS_TRACE_DIR on one rank (attn-TP 0, PP 0).

This is the F0 miss-trace idea from Benjamin Chislett's msfp_miss27 plugin,
which classifies each Mooncake availability hole by its last put/evict/get.
Here it is reduced to one record per request, deduplicated by rid. The record
carries the tier split at admission plus every L3 prefetch decision the
request went through:
  rate_limited  passes the host prefetch limiter declined (no L3 lookup ran)
  issued        L3 lookups that were issued, with the requested tokens
  l3_no_hit     lookups that came back with no hit
  l3_loaded     completed lookups, with the tokens loaded into host
  reissue       counted re-issues (budget), reissue_free = limiter re-issues

A client export joins on (input_len, admit time). A root-in admitted with
rate_limited > 0 and reissue >= cap is a limiter loss, not a capacity loss.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

_MAX_PENDING = 65536
_MAX_EMITTED = 65536
_FLUSH_EVERY = 64


class _MissTrace:
    def __init__(self) -> None:
        self.enabled = False
        self._fh = None
        self._pending: dict[str, dict[str, int]] = {}
        self._emitted: dict[str, None] = {}
        self._unflushed = 0

    def configure(self, enabled: bool, tag: str, directory: Optional[str]) -> None:
        self.close()
        self.enabled = bool(enabled and directory)
        if not self.enabled:
            return
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"hicache_miss_{tag}_{os.getpid()}.jsonl")
        self._fh = open(path, "a", buffering=1 << 16)
        logger.info("HiCache miss trace -> %s", path)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
        self._fh = None
        self.enabled = False
        self._pending.clear()
        self._emitted.clear()
        self._unflushed = 0

    def note(self, rid: str, event: str, tokens: Optional[int] = None) -> None:
        if not self.enabled:
            return
        counts = self._pending.get(rid)
        if counts is None:
            if len(self._pending) >= _MAX_PENDING:
                # Aborted requests never emit; drop the oldest.
                self._pending.pop(next(iter(self._pending)))
            counts = self._pending[rid] = {}
        counts[event] = counts.get(event, 0) + 1
        if tokens is not None:
            key = f"{event}_tokens"
            counts[key] = counts.get(key, 0) + int(tokens)

    def emit(self, rid: str, record: dict[str, Any]) -> bool:
        """Write one record for ``rid``; later calls for the same rid are no-ops."""
        if not self.enabled or rid in self._emitted:
            return False
        if len(self._emitted) >= _MAX_EMITTED:
            self._emitted.pop(next(iter(self._emitted)))
        self._emitted[rid] = None
        out = {"rid": rid, "t": round(time.time(), 3)}
        out.update(record)
        out.update(self._pending.pop(rid, {}))
        self._fh.write(json.dumps(out, separators=(",", ":")) + "\n")
        self._unflushed += 1
        if self._unflushed >= _FLUSH_EVERY:
            self._fh.flush()
            self._unflushed = 0
        return True


_TRACE = _MissTrace()


def configure(enabled: bool, tag: str = "r0", directory: Optional[str] = None) -> None:
    if directory is None:
        directory = os.getenv("SGLANG_HICACHE_MISS_TRACE_DIR") or None
    _TRACE.configure(enabled, tag, directory)


def enabled() -> bool:
    return _TRACE.enabled


def note(rid: str, event: str, tokens: Optional[int] = None) -> None:
    if _TRACE.enabled:
        _TRACE.note(rid, event, tokens)


def emit_admission(req: Any) -> bool:
    """Record ``req``'s tier split at its first prefill chunk."""
    if not _TRACE.enabled:
        return False
    return _TRACE.emit(
        req.rid,
        {
            "input_len": len(req.origin_input_ids),
            "prefix_len": int(req.prefix_len),
            "host_hit": int(getattr(req, "host_hit_length", 0)),
            "host_loaded": int(getattr(req, "host_loaded_length", 0)),
            "storage_hit": int(getattr(req, "storage_hit_length", 0)),
            "cached_device": int(getattr(req, "cached_tokens_device", 0)),
            "cached_host": int(getattr(req, "cached_tokens_host", 0)),
            "cached_storage": int(getattr(req, "cached_tokens_storage", 0)),
            "retry_attempts": int(getattr(req, "storage_prefetch_retry_attempts", 0)),
            "last_lookup_match": getattr(req, "storage_prefetch_last_match_len", None),
        },
    )


def flush() -> None:
    if _TRACE.enabled and _TRACE._fh is not None:
        _TRACE._fh.flush()
        _TRACE._unflushed = 0
