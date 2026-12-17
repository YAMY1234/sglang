"""Engagement lines: per-variant site counts per CUDA graph capture (TOOLS20, AUDIT35 F4; was ENG1 / AUDIT34 F2).

``site(NAME, *labels, ctx=...)`` counts one call made under graph capture for each label. When the capture ends, one
INFO line per NAME whose counts differ from the last line printed for it (same q38_ab arm):

    <NAME>_ENGAGED rank=<r> sites <label>=<n> ... (graph <g>[, ab <i>][: <ctx>])

so a key that engages at 47 of 48 sites reads ``pub=47 nonpub=1``, not whatever the first captured call did. engaged.py
reads the label=count set as the variant. Callers gate the call on their key; eager calls pay one bool check, replay none.
"""

import logging
import sys
from collections import Counter

import torch

logger = logging.getLogger(__name__)
_AB = "sglang.srt.model_executor.runner_backend.q38_ab"
_ON = [False]  # inside a torch.cuda.CUDAGraph capture (begin .. end)
_CNT: dict = {}  # NAME -> Counter(label -> captured calls) for the capture in progress
_CTX: dict = {}  # NAME -> ctx of its first captured call in this capture
_LAST: dict = {}  # (NAME, ab) -> last printed counts
_GRAPH = [0]


def site(name: str, *labels: str, ctx: str = "") -> None:
    if not _ON[0]:
        return
    c = _CNT.get(name)
    if c is None:
        c = _CNT[name] = Counter()
        _CTX[name] = ctx
    for lb in labels:
        c[lb] += 1


def log_captured(name: str, tag, fmt: str = "", *args) -> None:
    """ENG1 form: the rendered detail is the label (spaces -> ',', '=' -> ':'); tag is no longer needed."""
    if _ON[0]:
        site(name, (fmt % args).strip().replace(" ", ",").replace("=", ":") or "on")


def _flush() -> None:
    _GRAPH[0] += 1
    if not _CNT:
        return
    ab = getattr(sys.modules.get(_AB), "_cur", None) if getattr(sys.modules.get(_AB), "ACTIVE", False) else None
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    for name in sorted(_CNT):
        c = _CNT[name]
        if _LAST.get((name, ab)) == c:
            continue
        _LAST[(name, ab)] = c
        where = "graph %d" % _GRAPH[0] + (", ab %d" % ab if ab is not None else "")
        logger.info("%s_ENGAGED rank=%d sites %s (%s%s)", name, rank, " ".join("%s=%d" % kv for kv in sorted(c.items())),
                    where, ": " + _CTX[name] if _CTX.get(name) else "")
    _CNT.clear()
    _CTX.clear()


def _install() -> None:
    g = torch.cuda.CUDAGraph
    if getattr(g, "_q38_engaged", False):
        return
    begin, end = g.capture_begin, g.capture_end

    def capture_begin(self, *a, **k):
        _CNT.clear()
        _CTX.clear()
        _ON[0] = True
        return begin(self, *a, **k)

    def capture_end(self, *a, **k):
        try:
            return end(self, *a, **k)
        finally:
            _ON[0] = False
            _flush()

    g.capture_begin, g.capture_end, g._q38_engaged = capture_begin, capture_end, True


_install()
