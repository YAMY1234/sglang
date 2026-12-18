"""K3.1 P: count and (optionally) trace driver-level allocations after READY.

After READY (the first request with a real bootstrap host) P must not grow or
release the CUDA caching allocator, the pinned host cache, or load modules:
a free or a module load waits for the device while a stream may be parked on
host progress (zeroalloc/hazard, GB300 580.178 and R37 620.70.10).

SGLANG_K31_P_ALLOC_TRACE=1 additionally names the sites: every pinned-host
request with the calling frame, and every batch that grew the device pool with
its shape; =2 also records the CUDA allocator history and logs the Python stack
of each segment map/unmap after READY. Diagnostic only (it slows P down).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from collections import defaultdict

import torch

logger = logging.getLogger(__name__)

_DEVICE_KEYS = ("num_device_alloc", "num_device_free", "num_alloc_retries")
_HOST_KEYS = ("num_host_alloc", "num_host_free")


def counts(dev) -> dict:
    d, h = torch.cuda.memory_stats(dev), torch.cuda.host_memory_stats()
    out = {k: d.get(k, 0) for k in _DEVICE_KEYS}
    out.update({k: h.get(k, 0) for k in _HOST_KEYS})
    out["reserved"] = d.get("reserved_bytes.all.current", 0)
    out["missing"] = [k for k in _DEVICE_KEYS if k not in d] + [k for k in _HOST_KEYS if k not in h]
    return out


def _segments(dev) -> list:
    idx = dev.index if isinstance(dev, torch.device) and dev.index is not None else torch.cuda.current_device()
    return [seg for seg in torch.cuda.memory_snapshot() if seg["device"] == idx]


def stream_usage(segs) -> dict:
    """(stream, pool) -> [reserved, allocated] bytes."""
    out = defaultdict(lambda: [0, 0])
    for seg in segs:
        r = out[(seg["stream"], seg["segment_type"])]
        r[0] += seg["total_size"]
        r[1] += seg["allocated_size"]
    return out


def format_usage(usage) -> str:
    return ", ".join(
        f"{st}/{pool} {r >> 20}/{a >> 20}"
        for (st, pool), (r, a) in sorted(usage.items(), key=lambda kv: -kv[1][0])
    )


_STATE = {"active_allocated": "A", "active_pending_free": "P", "inactive": "f"}


def layout(segs, stream, pool, big: int = 8 << 20, n: int = 160) -> str:
    """Blocks of one stream's pool in address order: A allocated, P freed but waiting on a
    stream event, f free; blocks under 8 MiB are summed per state, and (trace level 2) the
    allocated ones also per allocating frame."""
    parts, small, sites = [], defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    free_max = 0
    for seg in sorted((s for s in segs if s["stream"] == stream and s["segment_type"] == pool), key=lambda s: s["address"]):
        for b in seg["blocks"]:
            st = _STATE.get(b["state"], "?")
            if st == "f":
                free_max = max(free_max, b["size"])
            if b["size"] < big:
                small[st][0] += 1
                small[st][1] += b["size"]
                if st == "A" and b.get("frames"):
                    site = sites[_stack(b["frames"], 1)]
                    site[0] += 1
                    site[1] += b["size"]
                continue
            where = _stack(b.get("frames", []), 1) if st != "f" else ""
            parts.append(f"{st}{b['size'] >> 20}" + (f"@{where}" if where else ""))
    more = f" ... +{len(parts) - n}" if len(parts) > n else ""
    return (
        f"largest free {free_max >> 20} MiB; under 8 MiB "
        + " ".join(f"{st} {c}/{sz >> 20} MiB" for st, (c, sz) in sorted(small.items()))
        + "; blocks MiB: " + " ".join(parts[:n]) + more
        + "".join(
            f"; under 8 MiB A at {site} {c}/{sz >> 10} KiB"
            for site, (c, sz) in sorted(sites.items(), key=lambda kv: -kv[1][1])[:4]
        )
    )


def _site(depth: int = 2) -> str:
    f = sys._getframe(depth)
    while f is not None and ("/torch/" in f.f_code.co_filename or f.f_code.co_filename.endswith(__file__)):
        f = f.f_back
    if f is None:
        return "?"
    fn = f.f_code.co_filename
    fn = fn.split("/sglang/", 1)[-1] if "/sglang/" in fn else fn
    return f"{fn}:{f.f_lineno}:{f.f_code.co_name}"


def _stack(frames, n: int = 10) -> str:
    out = []
    for fr in frames:
        fn = fr.get("filename", "")
        if "/torch/" in fn or fn.endswith(__file__):
            continue
        fn = fn.split("/sglang/", 1)[-1] if "/sglang/" in fn else fn
        out.append(f"{fn}:{fr.get('line')}:{fr.get('name')}")
        if len(out) >= n:
            break
    return " < ".join(out)


class AllocTrace:
    """Trace mode (diagnostic). Installed at READY by the scheduler thread."""

    _PIN_FNS = ("tensor", "empty", "zeros", "ones", "full", "empty_like", "zeros_like", "full_like", "empty_strided")

    def __init__(self, sched, dev, level: int):
        self.sched, self.dev, self.level = sched, dev, level
        self.pin = defaultdict(lambda: [0, 0, 0])  # (site, thread) -> calls, misses, max bytes
        self.grow = []  # batch-shape lines for device growth
        self.trace_t = 0
        self.usage = stream_usage(_segments(dev))
        self.tree = [0, 0]  # device-resident tree tokens: now, max
        if level >= 2:
            torch.cuda.memory._record_memory_history(
                enabled="all", context="all", stacks="python", max_entries=200_000
            )
        self._wrap_pinned()
        self._wrap_run_batch()

    # ---- pinned host requests
    def _note_pin(self, nbytes_fn, call):
        h0 = torch.cuda.host_memory_stats().get("num_host_alloc", 0)
        out = call()
        miss = torch.cuda.host_memory_stats().get("num_host_alloc", 0) - h0
        rec = self.pin[(_site(3), threading.current_thread().name)]
        rec[0] += 1
        rec[1] += miss
        try:
            rec[2] = max(rec[2], nbytes_fn(out))
        except Exception:  # noqa: BLE001 - size is informative only
            pass
        return out

    def _wrap_pinned(self):
        nb = lambda t: t.numel() * t.element_size()  # noqa: E731
        for name in self._PIN_FNS:
            orig = getattr(torch, name)

            def fn(*a, _orig_fn=orig, **k):
                if k.get("pin_memory"):
                    return self._note_pin(nb, lambda: _orig_fn(*a, **k))
                return _orig_fn(*a, **k)

            setattr(torch, name, fn)
        pin_orig, to_orig = torch.Tensor.pin_memory, torch.Tensor.to

        def pin_memory(t, *a, **k):
            return self._note_pin(nb, lambda: pin_orig(t, *a, **k))

        def to(t, *a, **k):
            if k.get("non_blocking") and t.is_cuda and any(
                (isinstance(x, str) and x == "cpu") or (isinstance(x, torch.device) and x.type == "cpu")
                for x in (*a, k.get("device"))
            ):
                return self._note_pin(nb, lambda: to_orig(t, *a, **k))
            return to_orig(t, *a, **k)

        torch.Tensor.pin_memory, torch.Tensor.to = pin_memory, to

    # ---- device growth per batch
    def _wrap_run_batch(self):
        orig = self.sched.run_batch
        last = {"n": counts(self.dev)["num_device_alloc"]}

        tree = self.sched.tree_cache

        def run_batch(batch, *a, **k):
            self.tree[0] = tree.evictable_size() + tree.protected_size()
            self.tree[1] = max(self.tree)
            n0 = torch.cuda.memory_stats(self.dev).get("num_device_alloc", 0)
            if n0 != last["n"]:
                self.grow.append(f"between batches +{n0 - last['n']}")
                self._log_layout("between batches")
                if self.level >= 2:
                    self._log_segments()
            out = orig(batch, *a, **k)
            n1 = torch.cuda.memory_stats(self.dev).get("num_device_alloc", 0)
            last["n"] = n1
            if n1 != n0:
                prefix = getattr(batch, "prefix_lens", None) or [0]
                self.grow.append(
                    f"run_batch +{n1 - n0}: mode {getattr(batch.forward_mode, 'name', batch.forward_mode)} "
                    f"bs {batch.batch_size()} extend_tokens {getattr(batch, 'extend_num_tokens', None)} "
                    f"prefix max {max(prefix)} sum {sum(prefix)} seq_sum {getattr(batch, 'seq_lens_sum', None)}"
                )
                self._log_layout("run_batch")
                if self.level >= 2:
                    self._log_segments()
            return out

        self.sched.run_batch = run_batch

    def _log_layout(self, when: str):
        """Each stream pool that grew: its block layout after the growth."""
        segs = _segments(self.dev)
        usage = stream_usage(segs)
        for key, (r, a) in usage.items():
            grew = r - self.usage.get(key, (0, 0))[0]
            if grew > 0:
                logger.info(
                    "K31 P alloc layout (%s): stream %s %s pool +%d MiB to %d MiB reserved, %d MiB allocated; %s",
                    when, key[0], key[1], grew >> 20, r >> 20, a >> 20, layout(segs, *key),
                )
        self.usage = usage

    def _log_segments(self):
        idx = self.dev.index if isinstance(self.dev, torch.device) and self.dev.index is not None else torch.cuda.current_device()
        traces = torch.cuda.memory._snapshot()["device_traces"][idx]
        for e in traces:
            t = e.get("time_us", 0)
            if t <= self.trace_t or not e.get("action", "").startswith("segment"):
                continue
            logger.info(
                "K31 P alloc trace: %s %.1f MiB stream %s: %s",
                e["action"], e.get("size", 0) / 2**20, e.get("stream"), _stack(e.get("frames", [])),
            )
        if traces:
            self.trace_t = max(e.get("time_us", 0) for e in traces)

    def report(self, secs: int, final: bool):
        rows = sorted(self.pin.items(), key=lambda kv: (-kv[1][1], -kv[1][0]))
        miss = [r for r in rows if r[1][1]]
        logger.info(
            "K31 P pinned trace %d s: %d sites, %d with misses: %s",
            secs, len(rows), len(miss),
            "; ".join(f"{s} [{th}] calls {c} miss {m} max {b} B" for (s, th), (c, m, b) in miss[:30]),
        )
        if final:
            logger.info(
                "K31 P pinned trace %d s, all sites by calls: %s", secs,
                "; ".join(f"{s} [{th}] calls {c} miss {m} max {b} B"
                          for (s, th), (c, m, b) in sorted(rows, key=lambda kv: -kv[1][0])[:60]),
            )
        if self.grow:
            logger.info("K31 P device growth %d s: %s", secs, " | ".join(self.grow[:40]))
            self.grow.clear()
        logger.info(
            "K31 P memory by stream %d s (reserved/allocated MiB): %s; device tree tokens %d (max %d)",
            secs, format_usage(stream_usage(_segments(self.dev))), *self.tree,
        )


def trace_level() -> int:
    return int(os.environ.get("SGLANG_K31_P_ALLOC_TRACE", "0") or 0)
