# SPDX-License-Identifier: Apache-2.0
"""GDN3 in-server phase stamps (diagnostic, SGLANG_GDN3_STAMP=1, boot-only; off = no code in any kernel).

Stamped kernels (compile-time, only at their C1 shape): the GDN out_proj split-K publish GEMM (family 0, K 1536,
N 2560) and the GDN in_proj front (family 1, rows 4, channels 2560). Each recording warp takes a ring slot with one
atomic on its own (family, CTA, role) counter, so the roles of one launch agree on the slot, and writes its u32
words (clock deltas share the SM's %clock; %globaltimer low 32 bits for cross-CTA alignment) to
ring[family][slot % SLOTS][cta][word]. The scheduler thread dumps the ring of the listed ranks at the first
target-verify round after an idle gap (tick()), once the ring has wrapped, at most SGLANG_GDN3_STAMP_DUMPS times.
"""

from __future__ import annotations

import os
import time

from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

ON = os.environ.get("SGLANG_GDN3_STAMP", "0") == "1"
DIR = os.environ.get("SGLANG_GDN3_STAMP_DIR", "/tmp")
SLOTS = int(os.environ.get("SGLANG_GDN3_STAMP_SLOTS", "4096"))  # power of two
DUMPS = int(os.environ.get("SGLANG_GDN3_STAMP_DUMPS", "2"))
RANKS = {int(r) for r in os.environ.get("SGLANG_GDN3_STAMP_RANKS", "0,2").split(",") if r}
WORDS = 16
ROLES = 4
CTAS = (80, 130)  # family 0 out_proj [40,2], family 1 front [65,2]
assert SLOTS & (SLOTS - 1) == 0

_bufs: dict = {}  # device index -> (ring tensors per family, counter tensor)


def _asm(res, operands, text, constraints, loc, ip):
    return llvm.inline_asm(res, operands, text, constraints, has_side_effects=True, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def clk(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %clock;", "=r", loc, ip))


@dsl_user_op
def gt(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "{\n.reg .u64 g3t;\nmov.u64 g3t, %globaltimer;\ncvt.u32.u64 $0, g3t;\n}",
                      "=r", loc, ip))


@dsl_user_op
def _atom_inc_if(addr: Int64, sel: Int32, *, loc=None, ip=None) -> Int32:
    """atom.add 1 on the thread with sel == 0 (others get 0)."""
    return Int32(_asm(T.i32(), [addr.ir_value(loc=loc, ip=ip), sel.ir_value(loc=loc, ip=ip)],
                      "{\n.reg .pred g3p;\nsetp.eq.u32 g3p, $2, 0;\nmov.u32 $0, 0;\n"
                      "@g3p atom.global.add.u32 $0, [$1], 1;\n}", "=r,l,r", loc, ip))


@dsl_user_op
def _put_if(addr: Int64, v: Int32, sel: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip), sel.ir_value(loc=loc, ip=ip)],
         "{\n.reg .pred g3q;\nsetp.eq.u32 g3q, $2, 0;\n@g3q st.global.u32 [$0], $1;\n}", "l,r,r", loc, ip)


def take(addrs, cta, role: int, sel):
    """Ring slot of this launch for (cta, role), taken by the thread with sel == 0 (issue early, use at the end)."""
    return _atom_inc_if(Int64(addrs[1]) + (Int64(cta) * ROLES + role) * 4, sel)


def put_row(addrs, fam: int, cta, s, words: dict, sel) -> None:
    base = Int64(addrs[0]) + ((Int64(s & Int32(SLOTS - 1)) * CTAS[fam] + Int64(cta)) * WORDS) * 4
    for i, v in words.items():
        _put_if(base + i * 4, v, sel)


def addrs(device_index: int, fam: int):
    """(ring base, counter base) device addresses for `fam` on `device_index`; allocates outside capture."""
    import torch

    if device_index not in _bufs:
        assert not torch.cuda.is_current_stream_capturing(), "GDN3 stamp buffers must exist before graph capture"
        with torch.cuda.device(device_index):
            rings = [torch.zeros((SLOTS, c, WORDS), dtype=torch.int32, device="cuda") for c in CTAS]
            ctr = torch.zeros((len(CTAS), max(CTAS), ROLES), dtype=torch.int32, device="cuda")
        _bufs[device_index] = (rings, ctr)
    rings, ctr = _bufs[device_index]
    return rings[fam].data_ptr(), ctr[fam].data_ptr()


_t = [0.0]
_n = [0]


def tick() -> None:
    """Scheduler thread, before each target-verify replay: dump after an idle gap once the rings have wrapped."""
    t = time.perf_counter()
    gap, _t[0] = t - _t[0], t
    if gap < 0.25 or _n[0] >= DUMPS or not _bufs:
        return
    import numpy as np
    import torch
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank not in RANKS:
        return
    for dev, (rings, ctr) in _bufs.items():
        c = ctr.cpu().numpy()
        if int(c[:, :, 2].max()) < SLOTS:
            return
        os.makedirs(DIR, exist_ok=True)
        np.save(f"{DIR}/r{rank}_d{_n[0]}_ctr.npy", c)
        for fam, ring in enumerate(rings):
            np.save(f"{DIR}/r{rank}_d{_n[0]}_f{fam}.npy", ring.cpu().numpy())
    print(f"GDN3_STAMP_DUMP rank={rank} n={_n[0]} dir={DIR}", flush=True)
    _n[0] += 1
