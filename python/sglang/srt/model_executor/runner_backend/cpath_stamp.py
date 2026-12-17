"""CPATH1 profiler-off per-launch stamps for CuTe DSL kernels (measurement only; off unless SGLANG_CPATH1_STAMP=<dir>).

install() wraps cute.arch.griddepcontrol_wait / griddepcontrol_launch_dependents at trace time. Lane 0 of every warp
that executes one records %globaltimer into a device ring slot picked by %gridid (slot = gridid mod N, 16 x u64):
  0 gridid | 1 epoch<<40 | cid | 2/3 PRE min/max (arrival at the wait) | 4/5 RET min/max (return from the wait) |
  6/7 TRIG min/max (launch_dependents) | 8/9 ENTRY | 10/11 EXIT | 12/13 X1 | 14/15 X2 (the last four: NVRTC kernels
  built with cuda_defs(), e.g. q38_mkgdn_core: X1 = prologue loads landed, X2 = first activation data used).
Times are globaltimer ns mod 2^40; max fields hold epoch<<40 | t and min fields epoch<<40 | (2^40-1-t), with
epoch = (gridid >> log2 N) mod 2^24, so red.max keeps the newest launch's extreme over its CTAs and warps.
The ring address is baked into every traced kernel: boot with the CuTe DSL disk cache off (tep4ab MB_DSLCC=0).
q38_ab.tick() calls on_switch() at each arm switch: the ring (holding the finished block) is copied to pinned host
memory in stream order, and the copy is written at the next switch to <dir>/d-r<rank>-p<pid>-<n>.npz.
Kernel identities (cid) go to <dir>/cid-p<pid>.tsv at trace time.
"""

from __future__ import annotations

import json
import logging
import os
import sys

logger = logging.getLogger(__name__)

DIR = os.environ.get("SGLANG_CPATH1_STAMP", "")
LOG2N = int(os.environ.get("SGLANG_CPATH1_RING_LOG2") or 16)
N = 1 << LOG2N
MAXV = int(os.environ.get("SGLANG_CPATH1_VISITS") or 3)  # dumps per arm: block visits 1..MAXV (visit 0 skipped)
M40 = (1 << 40) - 1

_ring = None
_base = 0
_cids: dict = {}
_pending: list = []
_visits: dict = {}
_ndump = [0]
_nsites = [0]
_installed = [False]
# CPATH1 DLYK delay probe. Boot env SGLANG_CPATH1_DLYK="REGEX@POS;..." (read at trace time, at most NT rules) puts a
# spin at POS (pre: before griddepcontrol.wait, post: after it, trig: before launch_dependents) in every warp that
# reaches it, in each kernel whose cid description matches REGEX (re.search). Rule r spins table[r] SM clocks, read
# at run time from the ring tail, so a q38_ab arm sets it with SGLANG_CPATH1_DLYV="c0,c1,..." (set_dlyv; default 0).
NT = 16
_DLYK = [(r.rsplit("@", 1)[0], r.rsplit("@", 1)[1]) for r in (os.environ.get("SGLANG_CPATH1_DLYK") or "").split(";")
         if r.strip()][:NT]
_DESC: dict = {}
_nspin = [0]
_dlyv_seen: set = set()


def _rank() -> int:
    try:
        import torch.distributed as dist

        return dist.get_rank() if dist.is_initialized() else -1
    except Exception:
        return -1


def alloc() -> int:
    """Allocate the ring on the current device (outside graph capture); idempotent."""
    global _ring, _base
    if _ring is None:
        import torch

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CPATH1 stamp ring must be allocated before graph capture")
        _ring = torch.zeros(N * 16 + NT, dtype=torch.int64, device="cuda")  # tail: DLYK rule table
        _base = _ring.data_ptr()
        logger.info("CPATH1_STAMP ENGAGED rank=%d pid=%d dev=%d base=0x%x slots=%d dir=%s", _rank(), os.getpid(),
                    torch.cuda.current_device(), _base, N, DIR)
    return _base


def _user(fn: str) -> bool:
    return "cutlass" not in fn and not fn.endswith("cpath_stamp.py")


def _register(key, obj, desc_extra: str = "") -> int:
    c = _cids.get(key)
    if c is None:
        c = _cids[key] = len(_cids) + 1
        attrs = {}
        for a in ("tactic", "fold", "epilogue_mode", "split_k", "rows", "mma_tiler_mn", "cluster_shape_mn"):
            v = getattr(obj, a, None) if obj is not None else None
            if v is not None and len(repr(v)) < 200:
                attrs[a] = repr(v)
        desc = "%s:%s:%d %s %s%s" % (key[0], key[1], key[2], type(obj).__name__ if obj is not None else "-",
                                     json.dumps(attrs, sort_keys=True), desc_extra)
        _DESC[c] = desc
        logger.info("CPATH1_STAMP cid=%d rank=%d %s", c, _rank(), desc)
        if DIR:
            try:
                os.makedirs(DIR, exist_ok=True)
                with open(os.path.join(DIR, "cid-p%d.tsv" % os.getpid()), "a") as fh:
                    fh.write("%d\t%d\t%s\n" % (c, _rank(), desc))
            except OSError:
                pass
    return c


def cuda_defs(name: str, extra: str = "") -> dict:
    """NVRTC defines for a CUDA kernel's CP1 stamps (empty when the probe is off); call outside graph capture."""
    if not DIR:
        return {}
    base = alloc()
    c = _register((name, "nvrtc", 0, hash(extra) & 0xFFFFFFFF), None, " " + extra)
    return dict(CPATH1_BASE="%dull" % base, CPATH1_LOG2N=LOG2N, CPATH1_CID=c)


def _cid() -> int:
    """Compiled-kernel identity at trace time: the outermost frame of the first run of non-DSL frames (the kernel body)."""
    f, body = sys._getframe(1), None
    while f is not None:
        if _user(f.f_code.co_filename):
            body = f
        elif body is not None:
            break
        f = f.f_back
    if body is None:
        key, obj = ("?", "?", 0, 0), None
    else:
        obj = body.f_locals.get("self")
        key = (os.path.basename(body.f_code.co_filename), body.f_code.co_name, body.f_code.co_firstlineno, id(obj))
    return _register(key, obj)


def _asm(fmin: int, fmax: int, cid: int) -> str:
    return ("{\n.reg .pred cp1p;\n.reg .u32 cp1l;\n.reg .u64 cp1g, cp1e, cp1s, cp1t, cp1a, cp1v;\n"
            "mov.u32 cp1l, %laneid;\nsetp.eq.u32 cp1p, cp1l, 0;\nmov.u64 cp1g, %gridid;\nmov.u64 cp1t, %globaltimer;\n"
            f"and.b64 cp1t, cp1t, {M40};\nshr.u64 cp1e, cp1g, {LOG2N};\nand.b64 cp1e, cp1e, 16777215;\n"
            f"shl.b64 cp1e, cp1e, 40;\nand.b64 cp1s, cp1g, {N - 1};\nshl.b64 cp1s, cp1s, 7;\n"
            f"mov.u64 cp1a, {_base};\nadd.u64 cp1a, cp1a, cp1s;\n"
            f"or.b64 cp1v, cp1e, cp1t;\n@cp1p red.global.max.u64 [cp1a+{8 * fmax}], cp1v;\n"
            f"sub.u64 cp1v, {M40}, cp1t;\nor.b64 cp1v, cp1e, cp1v;\n@cp1p red.global.max.u64 [cp1a+{8 * fmin}], cp1v;\n"
            f"or.b64 cp1v, cp1e, {cid};\n@cp1p red.global.max.u64 [cp1a+8], cp1v;\n"
            "@cp1p red.global.max.u64 [cp1a], cp1g;\n}\n")


def _rules(cid: int, pos: str) -> list:
    import re

    rs = [r for r, (rx, p) in enumerate(_DLYK) if p == pos and re.search(rx, _DESC.get(cid, ""))]
    for r in rs:
        logger.info("SGLANG_CPATH1_DLYK ENGAGED rank=%d rule=%d cid=%d pos=%s %s", _rank(), r, cid, pos,
                    _DESC.get(cid, "")[:160])
    return rs


def _load(r: int, loc=None, ip=None):
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T

    alloc()
    return llvm.inline_asm(T.i64(), [], "ld.global.cg.u64 $0, [%d];" % (_base + N * 128 + 8 * r), "=l,~{memory}",
                           has_side_effects=True, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def _spin(v, loc=None, ip=None) -> None:
    from cutlass._mlir.dialects import llvm

    _nspin[0] += 1
    lab = "CP1SPIN%d" % _nspin[0]
    llvm.inline_asm(None, [v], "{\n.reg .u64 cp1a, cp1b;\n.reg .pred cp1q;\nmov.u64 cp1a, %clock64;\n" + lab + ":\n"
                    "mov.u64 cp1b, %clock64;\nsub.u64 cp1b, cp1b, cp1a;\nsetp.lt.u64 cp1q, cp1b, $0;\n@cp1q bra "
                    + lab + ";\n}\n", "l,~{memory}", has_side_effects=True, asm_dialect=llvm.AsmDialect.AD_ATT,
                    loc=loc, ip=ip)


def set_dlyv(value) -> None:
    """q38_ab arm switch (outside capture): rule clocks for the next replays, written in current-stream order."""
    if not DIR:
        return
    import torch

    alloc()
    v = [int(x) for x in (value or "").split(",") if x.strip()][:NT]
    _ring[N * 16:].copy_(torch.tensor(v + [0] * (NT - len(v)), dtype=torch.int64))
    if tuple(v) not in _dlyv_seen:
        _dlyv_seen.add(tuple(v))
        logger.info("SGLANG_CPATH1_DLYV ENGAGED rank=%d clocks=%s rules=%s", _rank(), v, _DLYK)


def _emit(fmin: int, fmax: int, cid: int, loc=None, ip=None) -> None:
    from cutlass._mlir.dialects import llvm

    alloc()
    _nsites[0] += 1
    llvm.inline_asm(res=None, operands_=[], asm_string=_asm(fmin, fmax, cid), constraints="~{memory}",
                    has_side_effects=True, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def install() -> None:
    if _installed[0] or not DIR:
        return
    import cutlass.cute.arch as A
    import cutlass.cute.arch.nvvm_wrappers as W
    from cutlass.cutlass_dsl import dsl_user_op

    ow, ol = W.griddepcontrol_wait, W.griddepcontrol_launch_dependents

    @dsl_user_op
    def griddepcontrol_wait(*, loc=None, ip=None) -> None:
        c = _cid()
        for r in _rules(c, "pre"):
            _spin(_load(r, loc, ip), loc, ip)
        vs = [_load(r, loc, ip) for r in _rules(c, "post")]  # issued before the wait: its latency stays hidden
        _emit(2, 3, c, loc, ip)
        ow(loc=loc, ip=ip)
        _emit(4, 5, c, loc, ip)
        for v in vs:
            _spin(v, loc, ip)

    @dsl_user_op
    def griddepcontrol_launch_dependents(*, loc=None, ip=None) -> None:
        c = _cid()
        for r in _rules(c, "trig"):
            _spin(_load(r, loc, ip), loc, ip)
        _emit(6, 7, c, loc, ip)
        ol(loc=loc, ip=ip)

    for m in (A, W):
        m.griddepcontrol_wait = griddepcontrol_wait
        m.griddepcontrol_launch_dependents = griddepcontrol_launch_dependents
    _installed[0] = True
    logger.info("CPATH1_STAMP installed pid=%d dir=%s slots=%d", os.getpid(), DIR, N)


def _flush(wait: bool = False) -> None:
    import numpy as np

    keep = []
    for ev, hb, meta in _pending:
        if not (wait or ev.query()):
            keep.append((ev, hb, meta))
            continue
        ev.synchronize()
        a = hb.numpy().reshape(N, 16)
        rows = a[a[:, 0] != 0].copy()
        try:
            np.savez(os.path.join(DIR, "d-r%d-p%d-%03d.npz" % (meta["rank"], os.getpid(), meta["n"])), rows=rows,
                     meta=np.array(json.dumps(meta)))
        except OSError as e:
            logger.warning("CPATH1_STAMP dump failed: %s", e)
    _pending[:] = keep


def on_switch(arm: int, bs: int, rnd: int) -> None:
    """Arm `arm` just finished a block (q38_ab.tick, before the next arm is applied): copy the ring in stream order."""
    if _ring is None or not DIR:
        return
    import torch

    _flush()
    v = _visits.get(arm, 0)
    _visits[arm] = v + 1
    if not 1 <= v <= MAXV:
        return
    hb = torch.empty(N * 16, dtype=torch.int64, pin_memory=True)
    hb.copy_(_ring, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    _ndump[0] += 1
    _pending.append((ev, hb, dict(arm=arm, visit=v, bs=bs, round=rnd, rank=_rank(), n=_ndump[0], sites=_nsites[0],
                                  cids=len(_cids), log2n=LOG2N)))
