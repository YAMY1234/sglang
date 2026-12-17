# SPDX-License-Identifier: Apache-2.0
"""KAUD1 in-server per-launch stamps (diagnostic; SGLANG_KAUD1_STAMP=<dir>, boot-only; off = no code in any kernel).

A stamped kernel gets a site id at compile time (``site(name)``). Each recording thread takes a ring slot early (before
the PDL wait) with one atomic on its own (site, CTA, role) counter, so the roles of one launch agree on the slot, and
later writes u32 words to ring[site][slot % SLOTS][cta][word]:
  0 entry %globaltimer lo, 1 entry %globaltimer hi, 2 after the PDL wait (lo), 3 end of the CTA's work (lo), 4 %smid.
The scheduler thread dumps the rings of SGLANG_KAUD1_RANKS (default 0,2) at the first target-verify round after an
idle gap, once the busiest site has wrapped twice, at most SGLANG_KAUD1_DUMPS times (an1.py reads them).
"""

from __future__ import annotations

import json
import os
import time

from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

DIR = os.environ.get("SGLANG_KAUD1_STAMP", "")
ON = bool(DIR)
SLOTS = int(os.environ.get("SGLANG_KAUD1_SLOTS", "256"))  # power of two
DUMPS = int(os.environ.get("SGLANG_KAUD1_DUMPS", "2"))
RANKS = {int(r) for r in os.environ.get("SGLANG_KAUD1_RANKS", "0,2").split(",") if r}
SITES = 32
CTAS = 192
WORDS = 8
ROLES = 4
assert SLOTS & (SLOTS - 1) == 0

_bufs: dict = {}  # device index -> (ring, ctr)
_sites: dict = {}  # name -> (id, ctas)


def _asm(res, operands, text, constraints, loc, ip):
    return llvm.inline_asm(res, operands, text, constraints, has_side_effects=True, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def gt(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "{\n.reg .u64 ka1t;\nmov.u64 ka1t, %globaltimer;\ncvt.u32.u64 $0, ka1t;\n}",
                      "=r", loc, ip))


@dsl_user_op
def gth(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "{\n.reg .u64 ka1h;\nmov.u64 ka1h, %globaltimer;\nshr.u64 ka1h, ka1h, 32;\n"
                      "cvt.u32.u64 $0, ka1h;\n}", "=r", loc, ip))


@dsl_user_op
def smid(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %smid;", "=r", loc, ip))


@dsl_user_op
def _atom_inc_if(addr: Int64, sel: Int32, cta: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [addr.ir_value(loc=loc, ip=ip), sel.ir_value(loc=loc, ip=ip),
                                cta.ir_value(loc=loc, ip=ip)],
                      "{\n.reg .pred ka1p;\n.reg .pred ka1c;\nsetp.eq.u32 ka1p, $2, 0;\n"
                      f"setp.lt.u32 ka1c, $3, {CTAS};\nand.pred ka1p, ka1p, ka1c;\nmov.u32 $0, 0;\n"
                      "@ka1p atom.global.add.u32 $0, [$1], 1;\n}", "=r,l,r,r", loc, ip))


@dsl_user_op
def _put_if(addr: Int64, v: Int32, sel: Int32, cta: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip), sel.ir_value(loc=loc, ip=ip),
                cta.ir_value(loc=loc, ip=ip)],
         "{\n.reg .pred ka1q;\n.reg .pred ka1d;\nsetp.eq.u32 ka1q, $2, 0;\n"
         f"setp.lt.u32 ka1d, $3, {CTAS};\nand.pred ka1q, ka1q, ka1d;\n"
         "@ka1q st.global.u32 [$0], $1;\n}", "l,r,r,r", loc, ip)


def take(st, cta, role: int, sel):
    """Ring slot of this launch for (cta, role); the thread with sel == 0 takes it (issue before the PDL wait).
    CTAs at or past CTAS record nothing."""
    sid, ring, ctr = st
    cta = Int32(cta)
    return _atom_inc_if(Int64(ctr) + ((Int64(sid) * CTAS + Int64(cta)) * ROLES + role) * 4, Int32(sel), cta)


def put(st, cta, slot, words: dict, sel) -> None:
    sid, ring, ctr = st
    cta = Int32(cta)
    base = Int64(ring) + (((Int64(sid) * SLOTS + Int64(slot & Int32(SLOTS - 1))) * CTAS + Int64(cta)) * WORDS) * 4
    for i, v in words.items():
        _put_if(base + i * 4, Int32(v), Int32(sel), cta)


def alloc() -> None:
    """Allocate this device's ring and counters (outside graph capture; the graph runner calls it before warmup)."""
    import torch

    dev = torch.cuda.current_device()
    if ON and dev not in _bufs:
        ring = torch.zeros((SITES, SLOTS, CTAS, WORDS), dtype=torch.int32, device=f"cuda:{dev}")
        ctr = torch.zeros((SITES, CTAS, ROLES), dtype=torch.int32, device=f"cuda:{dev}")
        _bufs[dev] = (ring, ctr)
        print(f"KAUD1_STAMP alloc dev={dev} ring={ring.numel() * 4 >> 20}MB dir={DIR}", flush=True)


def site(name: str, ctas: int):
    """(site id, ring address, counter address) for a kernel compiled at this call, or None (off / full / grid too big /
    buffers not yet allocated while a graph is being captured)."""
    if not ON or ctas > CTAS:
        return None
    import torch

    dev = torch.cuda.current_device()
    if dev not in _bufs:
        if torch.cuda.is_current_stream_capturing():
            return None
        alloc()
    if name not in _sites:
        if len(_sites) >= SITES:
            return None
        _sites[name] = (len(_sites), ctas)
        print(f"KAUD1_STAMP site {_sites[name][0]} {name} ctas={ctas}", flush=True)
    ring, ctr = _bufs[dev]
    return (_sites[name][0], ring.data_ptr(), ctr.data_ptr())


_t = [0.0]
_n = [0]


def _write(rank: int, n: int, c, r, sites: dict) -> None:
    import numpy as np

    os.makedirs(DIR, exist_ok=True)
    np.save(f"{DIR}/r{rank}_d{n}_ctr.npy", c)
    np.save(f"{DIR}/r{rank}_d{n}_ring.npy", r)
    with open(f"{DIR}/r{rank}_d{n}_sites.json", "w") as f:
        json.dump(sites, f)
    print(f"KAUD1_STAMP_DUMP rank={rank} n={n} sites={len(sites)} dir={DIR}", flush=True)


def tick() -> None:
    """Scheduler thread, before each target-verify replay: after an idle gap >= 0.25 s, once the busiest site has wrapped
    twice, copy the used sites' rings to the host (a few ms, GPU idle) and write them from a thread."""
    t = time.perf_counter()
    gap, _t[0] = t - _t[0], t
    if gap < 0.25 or _n[0] >= DUMPS or not _bufs:
        return
    import threading

    import torch
    import torch.distributed as dist

    if torch.cuda.is_current_stream_capturing():
        return
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank not in RANKS:
        return
    ring, ctr = _bufs[torch.cuda.current_device()]
    k = len(_sites)
    c = ctr[:k].cpu().numpy()
    if k == 0 or int(c[:, 0, 0].max()) < 2 * SLOTS:
        return
    r = ring[:k].cpu().numpy()
    threading.Thread(target=_write, args=(rank, _n[0], c, r, {a: list(b) for a, b in _sites.items()}),
                     daemon=True).start()
    _n[0] += 1
