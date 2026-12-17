"""GLUE6 probe: the eager glue between the draft and the verify graph, op by op, with the profiler off.

SGLANG_GLUE6_STAMP=<dir> (boot, TP rank 0 only) loads it; SGLANG_GLUE6_STAMP_ON (q38_ab key, read per round) = 1
launches a 1-thread %globaltimer stamp kernel at each point below, 2 also a second stamp right after point 0 (column 7:
the back-to-back stamp cost). Points: 0 before build_eagle_verify_input, 1 after it, 2 after the verify registry's
grouped copy, 3 after its post-fill hooks, 4 / 5 after the first / second backend's out-of-graph metadata, 6 right
before the verify graph replay. One ring row per round ([_N rows x _C cols] + counter, bumped at point 6), copied to
<dir> every _EVERY rows with no sync on the hot path.
"""

from __future__ import annotations

import os
import time

import torch
import triton
import triton.language as tl

ACTIVE = bool(os.environ.get("SGLANG_GLUE6_STAMP", ""))
_N, _C, _EVERY = 1024, 8, 256
_st = {"ring": None, "host": None, "pend": None, "rows": 0, "armed": False, "off": False, "tag": ""}


@triton.jit
def _g6_stamp_kernel(ring, N: tl.constexpr, C: tl.constexpr, COL: tl.constexpr, BUMP: tl.constexpr):
    z = tl.zeros([1], dtype=tl.int64)
    t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,l", [z], dtype=tl.int64, is_pure=False, pack=1)
    i = tl.load(ring + C * N)
    tl.store(ring + C * (i % N) + COL + tl.arange(0, 1), t)
    if BUMP:
        tl.store(ring + C * N, i + 1)


def _launch(col: int) -> None:
    _g6_stamp_kernel[(1,)](_st["ring"], N=_N, C=_C, COL=col, BUMP=col == 6, num_warps=1)


def _init() -> bool:
    if _st["off"]:
        return False
    if _st["ring"] is None:
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() != 0:
            _st["off"] = True
            return False
        d = os.environ["SGLANG_GLUE6_STAMP"]
        os.makedirs(d, exist_ok=True)
        _st["tag"] = os.path.join(d, f"g6s-pid{os.getpid()}")
        _st["ring"] = torch.zeros(_C * _N + 1, dtype=torch.int64, device=torch.cuda.current_device())
        _st["host"] = [torch.empty(_C * _N + 1, dtype=torch.int64, pin_memory=True) for _ in range(2)]
        try:
            for col in (7, 6):  # JIT both variants now; then clear the ring
                _launch(col)
        except Exception as e:  # noqa: BLE001 - the probe must not take the boot down
            _st["off"] = True
            print(f"GLUE6 STAMP refused: {e!r}", flush=True)
            return False
        _st["ring"].zero_()
        print(f"GLUE6 STAMP ready: {_st['tag']}", flush=True)
    return True


def mark(col: int) -> None:
    """Stamp point col of this round (0 arms the round; 1-5 only while armed; 6 ends it)."""
    if col == 0:
        # the first eager round JITs the kernel (outside the stamp arms' timed blocks)
        if torch.cuda.is_current_stream_capturing() or not _init():
            return
        on = os.environ.get("SGLANG_GLUE6_STAMP_ON", "0")
        if on not in ("1", "2"):
            return
        _st["armed"] = True
        _launch(0)
        if on == "2":
            _launch(7)
        return
    if not _st["armed"]:
        return
    _launch(col)
    if col == 6:
        _st["armed"] = False
        _st["rows"] += 1
        if _st["rows"] % _EVERY == 0:
            _dump()


def _dump() -> None:
    # write the copy queued at the previous dump (long finished), then queue a copy of the ring as it is now
    if _st["pend"] is not None:
        ev, buf, seq, t = _st["pend"]
        ev.synchronize()
        buf.numpy().tofile(f"{_st['tag']}-{seq:05d}-{t:.3f}.bin")
    seq = _st["rows"] // _EVERY
    buf = _st["host"][seq % 2]
    buf.copy_(_st["ring"], non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    _st["pend"] = (ev, buf, seq, time.time())
