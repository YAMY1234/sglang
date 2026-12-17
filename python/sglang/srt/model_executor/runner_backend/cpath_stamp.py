"""CPATH1 profiler-off per-launch stamps for CuTe DSL kernels (measurement only; off unless SGLANG_CPATH1_STAMP=<dir>).

install() wraps cute.arch.griddepcontrol_wait / griddepcontrol_launch_dependents at trace time. Lane 0 of every warp
of the first and the last CTA of a launch records %globaltimer into line 0 / 1 of the launch's ring slot (slot =
%gridid mod N, 2 lines x 16 u64; one line per sampled CTA keeps red contention at ~warps x stamps per line):
  0 gridid | 1 epoch<<40 | cid | 2/3 PRE min/max (arrival at the wait) | 4/5 RET min/max (return from the wait) |
  6/7 TRIG min/max (launch_dependents) | 8/9 ENTRY | 10/11 EXIT | 12/13 X1 | 14/15 X2 (the last four: NVRTC kernels
  built with cuda_defs(), e.g. q38_mkgdn_core: X1 = prologue loads landed, X2 = first activation data used).
Times are globaltimer ns mod 2^40; max fields hold epoch<<40 | t and min fields epoch<<40 | (2^40-1-t), with
epoch = (gridid >> log2 N) mod 2^24. A CUDA graph node keeps its %gridid on every replay, so the ring is sampled one
round at a time: q38_ab.tick() calls sample() every round; at block position SGLANG_CPATH1_SAMPLE_AT it zeroes the
ring before that round's replay, and at the next round it copies the ring (that one round: verify + draft island)
to pinned memory in stream order; the copy is written later to <dir>/d-r<rank>-p<pid>-<n>.npz.
The ring address is baked into every traced kernel: boot with the CuTe DSL disk cache off (tep4ab MB_DSLCC=0).
Kernel identities (cid) go to <dir>/cid-p<pid>.tsv at trace time.
"""

from __future__ import annotations

import json
import logging
import os
import sys

logger = logging.getLogger(__name__)

DIR = os.environ.get("SGLANG_CPATH1_STAMP", "")
LOG2N = int(os.environ.get("SGLANG_CPATH1_RING_LOG2") or 14)
N = 1 << LOG2N
MAXV = int(os.environ.get("SGLANG_CPATH1_VISITS") or 40)  # sampled rounds per arm (block visit 0 skipped)
SAMPLE_AT = int(os.environ.get("SGLANG_CPATH1_SAMPLE_AT") or 20)  # block position of the sampled round
W = N * 32  # ring words (2 lines x 16 u64 per slot); the DLYK table follows
M40 = (1 << 40) - 1

_ring = None
_base = 0
_cids: dict = {}
_pending: list = []
_visits: dict = {}
_ndump = [0]
_nsites = [0]
_installed = [False]
_inwrap = [False]  # inside a cute.arch wrapper: its own inline asm is not stamped twice
# CPATH1 DLYK delay probe. Boot env SGLANG_CPATH1_DLYK="REGEX@POS|..." (read at trace time, at most NT rules) puts a
# spin at POS (pre: before griddepcontrol.wait, post: after it, trig: before launch_dependents) in every warp that
# reaches it, in each kernel whose cid description matches REGEX (re.search). Rule r spins table[r] SM clocks, read
# at run time from the ring tail, so a q38_ab arm sets it with SGLANG_CPATH1_DLYV="c0,c1,..." (set_dlyv; default 0).
NT = 16
_DLYK = [(r.rsplit("@", 1)[0], r.rsplit("@", 1)[1]) for r in (os.environ.get("SGLANG_CPATH1_DLYK") or "").split("|")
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
        _ring = torch.zeros(W + NT, dtype=torch.int64, device="cuda")  # tail: DLYK rule table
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


def _cid(deep: bool = False) -> int:
    """Compiled-kernel identity at trace time: the outermost frame of the first run of non-DSL frames (the kernel body).
    deep (raw-asm sites, usually inside a @dsl_user_op helper): when that frame has no self, the next run's outermost
    frame is the body and the helper is kept in the key."""
    f, runs, cur = sys._getframe(1), [], None
    while f is not None and len(runs) < 2:
        if _user(f.f_code.co_filename):
            cur = f
        elif cur is not None:
            runs.append(cur)
            cur = None
        f = f.f_back
    if cur is not None and len(runs) < 2:
        runs.append(cur)
    if not runs:
        return _register(("?", "?", 0, 0), None)
    body, via = runs[0], ""
    if deep and "self" not in body.f_locals and len(runs) > 1:
        via, body = " via %s:%s" % (os.path.basename(body.f_code.co_filename), body.f_code.co_name), runs[1]
    obj = body.f_locals.get("self")
    key = (os.path.basename(body.f_code.co_filename), body.f_code.co_name, body.f_code.co_firstlineno, id(obj), via)
    return _register(key, obj, via)


def _asm(fmin: int, fmax: int, cid: int, k: int) -> str:
    go, end = "CP1G%d" % k, "CP1E%d" % k
    return ("{\n.reg .pred cp1p;\n.reg .u32 cp1l, cp1x, cp1y, cp1z, cp1n, cp1m, cp1k, cp1i;\n"
            ".reg .u64 cp1g, cp1e, cp1s, cp1t, cp1a, cp1v;\n"
            "mov.u32 cp1l, %laneid;\nsetp.ne.u32 cp1p, cp1l, 0;\n@cp1p bra " + end + ";\n"
            "mov.u32 cp1x, %ctaid.x;\nmov.u32 cp1y, %ctaid.y;\nmov.u32 cp1z, %ctaid.z;\n"
            "mov.u32 cp1n, %nctaid.x;\nmov.u32 cp1m, %nctaid.y;\nmov.u32 cp1k, %nctaid.z;\n"
            "mad.lo.u32 cp1i, cp1z, cp1m, cp1y;\nmad.lo.u32 cp1i, cp1i, cp1n, cp1x;\n"
            "mul.lo.u32 cp1m, cp1m, cp1n;\nmul.lo.u32 cp1k, cp1k, cp1m;\nsub.u32 cp1k, cp1k, 1;\n"
            "mov.u64 cp1s, 0;\nsetp.eq.u32 cp1p, cp1i, 0;\n@cp1p bra " + go + ";\n"
            "mov.u64 cp1s, 128;\nsetp.ne.u32 cp1p, cp1i, cp1k;\n@cp1p bra " + end + ";\n" + go + ":\n"
            f"mov.u64 cp1g, %gridid;\nmov.u64 cp1t, %globaltimer;\n"
            f"and.b64 cp1t, cp1t, {M40};\nshr.u64 cp1e, cp1g, {LOG2N};\nand.b64 cp1e, cp1e, 16777215;\n"
            f"shl.b64 cp1e, cp1e, 40;\nand.b64 cp1a, cp1g, {N - 1};\nshl.b64 cp1a, cp1a, 8;\nadd.u64 cp1a, cp1a, cp1s;\n"
            f"mov.u64 cp1v, {_base};\nadd.u64 cp1a, cp1a, cp1v;\n"
            f"or.b64 cp1v, cp1e, cp1t;\nred.global.max.u64 [cp1a+{8 * fmax}], cp1v;\n"
            f"sub.u64 cp1v, {M40}, cp1t;\nor.b64 cp1v, cp1e, cp1v;\nred.global.max.u64 [cp1a+{8 * fmin}], cp1v;\n"
            f"or.b64 cp1v, cp1e, {cid};\nred.global.max.u64 [cp1a+8], cp1v;\n"
            "red.global.max.u64 [cp1a], cp1g;\n" + end + ":\n}\n")


def _asm_any(fmin: int, fmax: int, k: int) -> str:
    """GDN9: min / max stamp from the calling thread of ANY CTA into line 0 of the launch's slot (2 reds, no cid or
    gridid words: the first / last CTA's PRE / RET / TRIG stamps of the same launch write those). Call it from one
    thread per CTA (the call site predicates), so a launch issues 2 x CTAs reds."""
    return ("{\n.reg .u64 cp1g, cp1e, cp1t, cp1a, cp1v;\n"
            f"mov.u64 cp1g, %gridid;\nmov.u64 cp1t, %globaltimer;\n"
            f"and.b64 cp1t, cp1t, {M40};\nshr.u64 cp1e, cp1g, {LOG2N};\nand.b64 cp1e, cp1e, 16777215;\n"
            f"shl.b64 cp1e, cp1e, 40;\nand.b64 cp1a, cp1g, {N - 1};\nshl.b64 cp1a, cp1a, 8;\n"
            f"mov.u64 cp1v, {_base};\nadd.u64 cp1a, cp1a, cp1v;\n"
            f"or.b64 cp1v, cp1e, cp1t;\nred.global.max.u64 [cp1a+{8 * fmax}], cp1v;\n"
            f"sub.u64 cp1v, {M40}, cp1t;\nor.b64 cp1v, cp1e, cp1v;\nred.global.max.u64 [cp1a+{8 * fmin}], cp1v;\n}}\n")


def on() -> bool:
    """Trace-time switch for call-site stamps (GDN9 front data-store stamps)."""
    return bool(DIR) and _installed[0]


def emit_any(fmin: int, fmax: int, loc=None, ip=None) -> None:
    """GDN9: stamp fields fmin / fmax (min / max over CTAs) of the current launch from the calling thread."""
    from cutlass._mlir.dialects import llvm

    alloc()
    _nsites[0] += 1
    llvm.inline_asm(res=None, operands_=[], asm_string=_asm_any(fmin, fmax, _nsites[0]), constraints="~{memory}",
                    has_side_effects=True, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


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
    return llvm.inline_asm(T.i64(), [], "{\n.reg .u64 cp1d;\nmov.u64 cp1d, %d;\nld.global.cg.u64 $0, [cp1d];\n}\n"
                           % (_base + 8 * W + 8 * r), "=l,~{memory}",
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
    _ring[W:].copy_(torch.tensor(v + [0] * (NT - len(v)), dtype=torch.int64))
    if tuple(v) not in _dlyv_seen:
        _dlyv_seen.add(tuple(v))
        logger.info("SGLANG_CPATH1_DLYV ENGAGED rank=%d clocks=%s rules=%s", _rank(), v, _DLYK)


def _emit(fmin: int, fmax: int, cid: int, loc=None, ip=None) -> None:
    from cutlass._mlir.dialects import llvm

    alloc()
    _nsites[0] += 1
    llvm.inline_asm(res=None, operands_=[], asm_string=_asm(fmin, fmax, cid, _nsites[0]), constraints="~{memory}",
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
        _inwrap[0] = True
        try:
            ow(loc=loc, ip=ip)
        finally:
            _inwrap[0] = False
        _emit(4, 5, c, loc, ip)
        for v in vs:
            _spin(v, loc, ip)

    @dsl_user_op
    def griddepcontrol_launch_dependents(*, loc=None, ip=None) -> None:
        c = _cid()
        for r in _rules(c, "trig"):
            _spin(_load(r, loc, ip), loc, ip)
        _emit(6, 7, c, loc, ip)
        _inwrap[0] = True
        try:
            ol(loc=loc, ip=ip)
        finally:
            _inwrap[0] = False

    for m in (A, W):
        m.griddepcontrol_wait = griddepcontrol_wait
        m.griddepcontrol_launch_dependents = griddepcontrol_launch_dependents
    if os.environ.get("SGLANG_CPATH1_RAWASM", "1") == "1":
        from cutlass._mlir.dialects import llvm as LL

        oasm = LL.inline_asm

        def inline_asm(*a, **k):
            """Raw `griddepcontrol.*` inline asm (kernels that bypass cute.arch): same stamps and DLYK spins."""
            txt = a[2] if len(a) > 2 else k.get("asm_string", "")
            if _inwrap[0] or not isinstance(txt, str) or "griddepcontrol" not in txt:
                return oasm(*a, **k)
            loc, ip = k.get("loc"), k.get("ip")
            c = _cid(deep=True)
            if "griddepcontrol.wait" in txt:
                for r in _rules(c, "pre"):
                    _spin(_load(r, loc, ip), loc, ip)
                vs = [_load(r, loc, ip) for r in _rules(c, "post")]
                _emit(2, 3, c, loc, ip)
                res = oasm(*a, **k)
                _emit(4, 5, c, loc, ip)
                for v in vs:
                    _spin(v, loc, ip)
                return res
            for r in _rules(c, "trig"):
                _spin(_load(r, loc, ip), loc, ip)
            _emit(6, 7, c, loc, ip)
            return oasm(*a, **k)

        LL.inline_asm = inline_asm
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
        a = hb.numpy().reshape(2 * N, 16)
        nz = np.nonzero(a[:, 0])[0]
        try:
            np.savez(os.path.join(DIR, "d-r%d-p%d-%03d.npz" % (meta["rank"], os.getpid(), meta["n"])), rows=a[nz].copy(),
                     line=nz.astype(np.int32), meta=np.array(json.dumps(meta)))
        except OSError as e:
            logger.warning("CPATH1_STAMP dump failed: %s", e)
        _free.append(hb)
    _pending[:] = keep


_armed: list = []  # [arm, bs, round, visit] of the round whose replay the cleared ring is recording
_free: list = []


def sample(arm: int, bs: int, rnd: int, pos: int) -> None:
    """Every q38_ab round, after its arm is applied and before its replay (current stream)."""
    if _ring is None or not DIR:
        return
    import torch

    if _armed:
        a, b, r, v = _armed.pop()
        hb = _free.pop() if _free else torch.empty(W, dtype=torch.int64, pin_memory=True)
        hb.copy_(_ring[:W], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        _ndump[0] += 1
        _pending.append((ev, hb, dict(arm=a, visit=v, bs=b, round=r, rank=_rank(), n=_ndump[0], sites=_nsites[0],
                                      cids=len(_cids), log2n=LOG2N, lines=2)))
        return
    _flush()
    if pos != SAMPLE_AT:
        return
    v = _visits.get(arm, 0)
    _visits[arm] = v + 1
    if not 1 <= v <= MAXV:
        return
    _ring[:W].zero_()
    _armed.append([arm, bs, rnd, v])
