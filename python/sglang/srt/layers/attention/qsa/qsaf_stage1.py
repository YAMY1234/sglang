"""QSAF2 stage 1: fused QSA verify indexer score + exact top-512 in one launch (CuTe DSL, tcgen05, SM10x).

In-server arm (target verify, FP8 index cache, 4 rows per request, SGLANG_QSA_VERIFY_TOPK=sampled):
  SGLANG_Q38_QSAF_STAGE1=1                 replace K21 scoring + verify_topk.select with this kernel (default off)
  SGLANG_Q38_QSAF_STAGE1_MIN_REQUESTS=13   ... for verify batches of MIN..MAX requests per rank
  SGLANG_Q38_QSAF_STAGE1_MAX_REQUESTS=64
  SGLANG_Q38_QSAF_STAGE1_STATS=1           count round-2 rows / scored rows; logged every 60 s per workspace
  SGLANG_Q38_QSAF_STAGE1_KC_MULT=3          per-row candidates kept over the G CTAs = KC_MULT x 512 (KC per CTA, max 256)
The selected set equals fast_topk's on the K21 logits in every row, ties included (positions in a different order).

Kernel (v4: histogram radix select, deterministic round 2): fused QSA verify indexer score + exact top-512, one launch (CuTe DSL, tcgen05, SM10x).

Same inputs/outputs as qsaf_st.py (K21 logits bit-identical, output = fast_topk's set, block ids [rows, 512]).
Selections use 256-bin shared-memory histograms (radix select, one barrier per pass, three rotating buffers),
then rank the <= 32 entries of the final bin in one warp. Round 2 places each CTA's entries at an offset fixed by
CTA order, so the output is deterministic.
Structure after the K21 mainloop (unchanged; epilogue also keeps per-row max / min / valid count):
  1. local list (4 warps per row): approximate cut L_c with count in [kcl, KC] by smem-resident bisection, all
     entries >= L_c published with (n, L_c, D_c = largest dropped key, max);
  2. barrier 1: every CTA arrives; only the request's owners (CTA r owns row r) wait;
  3. owner (16 warps): loads the row's G lists, exact (T, ptie) of the 512th entry (key desc, pos asc), overflow
     check (a truncated list with D_c >= T), posts status, arrives at barrier 2, writes the row's 512 outputs;
  4. barrier 2: everyone waits for the owners' status; flagged rows run round 2 (every CTA publishes all its entries
     >= T_list, barrier 3, the owner selects exactly from global memory).
Barriers: one monotonic u64 counter per request (red.release arrivals, ld.acquire polling); each launch starts at a
multiple of 2^20, and CTA 0 tops the counter up to the next multiple at the end, so G may change between launches.
"""

from __future__ import annotations

import logging
import math
import os
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import cute, pipeline, utils
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from sglang.srt.layers.attention.qsa.verify_score_k21 import _cp_async_16, _head_sum, _relu

_M = 128
_ROWS = 4
_HEADS = 4
_N = _ROWS * _HEADS
_D = 128
_PAGE = 16
_PAGES_PER_TILE = _M // _PAGE
_TMA_WARP = 4
_MMA_WARP = 5
_WARPS = 16
_THREADS = _WARPS * 32
_ACC_STAGES = 4
_STAGE_BYTES = _M * _D
_TOPK = 512
_KMIN = -2147483648
_IMAX = 2147483647
_NS = 32  # stamp slots per CTA
_EPOCH = 1 << 20
_OWN_BAR = 5  # named barrier of the owner phase (all threads); 1..4 = the row groups of the local phase


def _asm(ret, args, text, cons, side=False, loc=None, ip=None):
    args = [cutlass.Int32(a) if isinstance(a, int) else a for a in args]
    return _llvm.inline_asm(ret, [a.ir_value(loc=loc, ip=ip) for a in args], text, cons, has_side_effects=side,
                            is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _skey(value: cutlass.Float32, *, loc=None, ip=None):
    """Signed-order int32 key of an fp32 (deterministic_topk's ordered_key with the top bit flipped; -0 -> +0)."""
    return cutlass.Int32(_asm(
        cutlass.Int32.mlir_type, [value],
        "{ .reg .b32 b, f; .reg .pred z, n; mov.b32 b, $1; and.b32 f, b, 0x7fffffff; setp.eq.u32 z, f, 0; "
        "selp.b32 b, 0, b, z; setp.lt.s32 n, b, 0; xor.b32 f, b, 0x7fffffff; selp.b32 $0, f, b, n; }",
        "=r,f", loc=loc, ip=ip))


@dsl_user_op
def _wsum(x: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], "redux.sync.add.s32 $0, $1, 0xffffffff;", "=r,r",
                              side=True, loc=loc, ip=ip))


@dsl_user_op
def _wmax(x: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], "redux.sync.max.s32 $0, $1, 0xffffffff;", "=r,r",
                              side=True, loc=loc, ip=ip))


@dsl_user_op
def _wmin(x: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], "redux.sync.min.s32 $0, $1, 0xffffffff;", "=r,r",
                              side=True, loc=loc, ip=ip))


@dsl_user_op
def _wscan(x: cutlass.Int32, *, loc=None, ip=None):
    """Inclusive warp prefix sum."""
    body = "{ .reg .s32 t; .reg .pred p; .reg .u32 l; mov.u32 l, %laneid; mov.b32 $0, $1; "
    for d in (1, 2, 4, 8, 16):
        body += f"shfl.sync.up.b32 t, $0, {d}, 0, 0xffffffff; setp.ge.u32 p, l, {d}; @p add.s32 $0, $0, t; "
    body += "}"
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], body, "=&r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _first_lane(pred: cutlass.Int32, *, loc=None, ip=None):
    """Lowest lane with pred != 0, or -1."""
    return cutlass.Int32(_asm(
        cutlass.Int32.mlir_type, [pred],
        "{ .reg .pred p; .reg .b32 m, n; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 m, p, 0xffffffff; "
        "neg.s32 n, m; and.b32 m, m, n; bfind.u32 $0, m; }",
        "=r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _ld_relaxed(addr: cutlass.Int64, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [addr], "ld.relaxed.gpu.global.s32 $0, [$1];", "=r,l",
                              side=True, loc=loc, ip=ip))


@dsl_user_op
def _ld_relaxed64(addr: cutlass.Int64, *, loc=None, ip=None):
    return cutlass.Int64(_asm(cutlass.Int64.mlir_type, [addr], "ld.relaxed.gpu.global.s64 $0, [$1];", "=l,l",
                              side=True, loc=loc, ip=ip))


@dsl_user_op
def _bar_arrive(addr: cutlass.Int64, n: cutlass.Int64, *, loc=None, ip=None):
    _asm(None, [addr, n], "red.release.gpu.global.add.u64 [$0], $1;", "l,l", side=True, loc=loc, ip=ip)


@dsl_user_op
def _bar_wait(addr: cutlass.Int64, target: cutlass.Int64, *, loc=None, ip=None):
    _asm(None, [addr, target],
         "{ .reg .s64 v; .reg .pred p; QSAF_W: ld.acquire.gpu.global.s64 v, [$0]; setp.lt.s64 p, v, $1; "
         "@p bra QSAF_W; }", "l,l", side=True, loc=loc, ip=ip)


@dsl_user_op
def _gtime(*, loc=None, ip=None):
    return cutlass.Int64(_asm(cutlass.Int64.mlir_type, [], "mov.u64 $0, %globaltimer;", "=l", side=True, loc=loc, ip=ip))


@dsl_user_op
def _clk(*, loc=None, ip=None):
    return cutlass.Int64(_asm(cutlass.Int64.mlir_type, [], "mov.u64 $0, %clock64;", "=l", side=True, loc=loc, ip=ip))


@dsl_user_op
def _cnt4s(base: cutlass.Int64, boff: cutlass.Int32, mid: cutlass.Int32, acc: cutlass.Int32, *, loc=None, ip=None):
    """acc + #(v >= mid) over the 4 int32 at shared address base + boff (16 B aligned)."""
    return cutlass.Int32(_asm(
        cutlass.Int32.mlir_type, [base, boff, mid, acc],
        "{ .reg .u32 a; .reg .s32 x, y, z, w; cvt.u32.u64 a, $1; add.u32 a, a, $2; "
        "ld.shared.v4.s32 {x, y, z, w}, [a]; set.ge.s32.s32 x, x, $3; set.ge.s32.s32 y, y, $3; "
        "set.ge.s32.s32 z, z, $3; set.ge.s32.s32 w, w, $3; add.s32 x, x, y; add.s32 z, z, w; add.s32 x, x, z; "
        "sub.s32 $0, $4, x; }",
        "=r,l,r,r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _cnt4g(base: cutlass.Int64, boff: cutlass.Int32, mid: cutlass.Int32, acc: cutlass.Int32, *, loc=None, ip=None):
    """acc + #(v >= mid) over the 4 int32 at global address base + boff (L2, .cg)."""
    return cutlass.Int32(_asm(
        cutlass.Int32.mlir_type, [base, boff, mid, acc],
        "{ .reg .s64 o; .reg .u64 g; .reg .s32 x, y, z, w; cvt.s64.s32 o, $2; add.s64 g, $1, o; "
        "ld.global.cg.v4.s32 {x, y, z, w}, [g]; set.ge.s32.s32 x, x, $3; set.ge.s32.s32 y, y, $3; "
        "set.ge.s32.s32 z, z, $3; set.ge.s32.s32 w, w, $3; add.s32 x, x, y; add.s32 z, z, w; add.s32 x, x, z; "
        "sub.s32 $0, $4, x; }",
        "=r,l,r,r,r", side=True, loc=loc, ip=ip))


def _inr4_body(load):
    return ("{ .reg .s32 x, y, z, w; .reg .pred p; .reg .b32 m; " + load +
            "mov.b32 m, 0; "
            "setp.ge.s32 p, x, $3; setp.le.and.s32 p, x, $4, p; @p or.b32 m, m, 1; "
            "setp.ge.s32 p, y, $3; setp.le.and.s32 p, y, $4, p; @p or.b32 m, m, 2; "
            "setp.ge.s32 p, z, $3; setp.le.and.s32 p, z, $4, p; @p or.b32 m, m, 4; "
            "setp.ge.s32 p, w, $3; setp.le.and.s32 p, w, $4, p; @p or.b32 m, m, 8; mov.b32 $0, m; }")


@dsl_user_op
def _inr4s(base: cutlass.Int64, boff: cutlass.Int32, lo: cutlass.Int32, hi: cutlass.Int32, *, loc=None, ip=None):
    """4-bit mask of lo <= v <= hi over the 4 int32 at shared address base + boff."""
    return cutlass.Int32(_asm(
        cutlass.Int32.mlir_type, [base, boff, lo, hi],
        _inr4_body("{ .reg .u32 a; cvt.u32.u64 a, $1; add.u32 a, a, $2; ld.shared.v4.s32 {x, y, z, w}, [a]; } "),
        "=r,l,r,r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _inr4g(base: cutlass.Int64, boff: cutlass.Int32, lo: cutlass.Int32, hi: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(
        cutlass.Int32.mlir_type, [base, boff, lo, hi],
        _inr4_body("{ .reg .s64 o; .reg .u64 g; cvt.s64.s32 o, $2; add.s64 g, $1, o; "
                   "ld.global.cg.v4.s32 {x, y, z, w}, [g]; } "),
        "=r,l,r,r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _lds(base: cutlass.Int64, boff: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [base, boff],
                              "{ .reg .u32 a; cvt.u32.u64 a, $1; add.u32 a, a, $2; ld.shared.s32 $0, [a]; }",
                              "=r,l,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _ldg(base: cutlass.Int64, boff: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [base, boff],
                              "{ .reg .s64 o; .reg .u64 g; cvt.s64.s32 o, $2; add.s64 g, $1, o; "
                              "ld.global.cg.s32 $0, [g]; }", "=r,l,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _pstg(base: cutlass.Int64, boff: cutlass.Int32, val: cutlass.Int32, pred: cutlass.Int32, *, loc=None, ip=None):
    """if pred: global int32 at base + boff = val."""
    _asm(None, [base, boff, val, pred],
         "{ .reg .pred p; .reg .s64 o; .reg .u64 g; setp.ne.s32 p, $3, 0; cvt.s64.s32 o, $1; add.s64 g, $0, o; "
         "@p st.global.s32 [g], $2; }", "l,r,r,r", side=True, loc=loc, ip=ip)


@dsl_user_op
def _atoms(base: cutlass.Int64, val: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [base, val],
                              "{ .reg .u32 a; cvt.u32.u64 a, $1; atom.shared.add.u32 $0, [a], $2; }",
                              "=r,l,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _atomg(addr: cutlass.Int64, val: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [addr, val], "atom.relaxed.gpu.global.add.u32 $0, [$1], $2;",
                              "=r,l,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _st_relaxed(addr: cutlass.Int64, val: cutlass.Int32, *, loc=None, ip=None):
    _asm(None, [addr, val], "st.relaxed.gpu.global.s32 [$0], $1;", "l,r", side=True, loc=loc, ip=ip)



_PMAX = (1 << 22) - 1  # positions are < 2^22; position mode ranks PMAX - pos


def _ld4(space, b, o, regs):
    if space == "s":
        return f"{{ .reg .u32 a_; cvt.u32.u64 a_, {b}; add.u32 a_, a_, {o}; ld.shared.v4.s32 {{{regs}}}, [a_]; }} "
    return (f"{{ .reg .s64 o_; .reg .u64 g_; cvt.s64.s32 o_, {o}; add.s64 g_, {b}, o_; "
            f"ld.global.cg.v4.s32 {{{regs}}}, [g_]; }} ")


def _sel_pred(i, posm):
    """p = entry i lies in the current range [$4, $5]: its key (key mode), or PMAX - pos for key == $3 (position
    mode); d = that value."""
    if posm:
        return (f"setp.eq.s32 q, k{i}, $3; not.b32 d, p{i}; add.s32 d, d, {_PMAX + 1}; "
                f"setp.ge.and.s32 p, d, $4, q; setp.le.and.s32 p, d, $5, p; ")
    return f"mov.b32 d, k{i}; setp.ge.s32 p, d, $4; setp.le.and.s32 p, d, $5, p; "


def _hist_body(space, posm):
    """$0 keys, $1 positions, $2 byte offset, $3 T, $4 lo, $5 hi, $6 shift, $7 histogram (smem): bin (d - lo) >> s."""
    t = "{ .reg .s32 k0, k1, k2, k3, p0, p1, p2, p3, d; .reg .u32 h, e; .reg .pred p, q; "
    t += _ld4(space, "$0", "$2", "k0, k1, k2, k3")
    if posm:
        t += _ld4(space, "$1", "$2", "p0, p1, p2, p3")
    t += "cvt.u32.u64 h, $7; "
    for i in range(4):
        t += _sel_pred(i, posm)
        t += "sub.s32 d, d, $4; shr.u32 d, d, $6; shl.b32 d, d, 2; add.u32 e, h, d; @p red.shared.add.u32 [e], 1; "
    return t + "}"


def _gath_body(space, posm):
    """$0 keys, $1 positions, $2 byte offset, $3 T, $4 lo, $5 hi, $6 counter, $7 / $8 candidate keys / positions."""
    t = "{ .reg .s32 k0, k1, k2, k3, p0, p1, p2, p3, d; .reg .u32 c, e, f, sl; .reg .pred p, q; "
    t += _ld4(space, "$0", "$2", "k0, k1, k2, k3") + _ld4(space, "$1", "$2", "p0, p1, p2, p3")
    t += "cvt.u32.u64 c, $6; "
    for i in range(4):
        t += _sel_pred(i, posm)
        t += (f"mov.u32 sl, 0; @p atom.shared.add.u32 sl, [c], 1; shl.b32 sl, sl, 2; cvt.u32.u64 e, $7; "
              f"add.u32 e, e, sl; @p st.shared.s32 [e], k{i}; cvt.u32.u64 f, $8; add.u32 f, f, sl; "
              f"@p st.shared.s32 [f], p{i}; ")
    return t + "}"


def _mk_hist(space, posm):
    body = _hist_body(space, posm)

    @dsl_user_op
    def f(kb: cutlass.Int64, pb: cutlass.Int64, boff: cutlass.Int32, T: cutlass.Int32, lo: cutlass.Int32,
          hi: cutlass.Int32, s: cutlass.Int32, hb: cutlass.Int64, *, loc=None, ip=None):
        _asm(None, [kb, pb, boff, T, lo, hi, s, hb], body, "l,l,r,r,r,r,r,l", side=True, loc=loc, ip=ip)
    return f


def _mk_gath(space, posm):
    body = _gath_body(space, posm)

    @dsl_user_op
    def f(kb: cutlass.Int64, pb: cutlass.Int64, boff: cutlass.Int32, T: cutlass.Int32, lo: cutlass.Int32,
          hi: cutlass.Int32, cnt: cutlass.Int64, ck: cutlass.Int64, cp: cutlass.Int64, *, loc=None, ip=None):
        _asm(None, [kb, pb, boff, T, lo, hi, cnt, ck, cp], body, "l,l,r,r,r,r,l,l,l", side=True, loc=loc, ip=ip)
    return f


_hist_ks, _hist_kg, _hist_ps, _hist_pg = (_mk_hist("s", False), _mk_hist("g", False), _mk_hist("s", True),
                                          _mk_hist("g", True))
_gath_ks, _gath_kg, _gath_ps, _gath_pg = (_mk_gath("s", False), _mk_gath("g", False), _mk_gath("s", True),
                                          _mk_gath("g", True))


@dsl_user_op
def _clz(x: cutlass.Int32, *, loc=None, ip=None):
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], "clz.b32 $0, $1;", "=r,r", loc=loc, ip=ip))


@dsl_user_op
def _wsuf(x: cutlass.Int32, *, loc=None, ip=None):
    """Inclusive warp suffix sum (lanes >= this one)."""
    body = "{ .reg .s32 t; .reg .pred p; mov.b32 $0, $1; "
    for d in (1, 2, 4, 8, 16):
        body += f"shfl.sync.down.b32 t|p, $0, {d}, 31, 0xffffffff; @p add.s32 $0, $0, t; "
    body += "}"
    return cutlass.Int32(_asm(cutlass.Int32.mlir_type, [x], body, "=&r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _last_lane(pred: cutlass.Int32, *, loc=None, ip=None):
    """Highest lane with pred != 0, or -1."""
    return cutlass.Int32(_asm(
        cutlass.Int32.mlir_type, [pred],
        "{ .reg .pred p; .reg .b32 m; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 m, p, 0xffffffff; "
        "bfind.u32 $0, m; }", "=r,r", side=True, loc=loc, ip=ip))


@dsl_user_op
def _beats(km: cutlass.Int32, pm: cutlass.Int32, ki: cutlass.Int32, pi: cutlass.Int32, m: cutlass.Int32,
           nb: cutlass.Int32, *, loc=None, ip=None):
    """1 if candidate m (< nb) ranks before (ki, pi) in (key desc, pos asc) order."""
    return cutlass.Int32(_asm(
        cutlass.Int32.mlir_type, [km, pm, ki, pi, m, nb],
        "{ .reg .pred a, b; setp.gt.s32 a, $1, $3; setp.eq.s32 b, $1, $3; setp.lt.and.s32 b, $2, $4, b; "
        "or.pred a, a, b; setp.lt.and.s32 a, $5, $6, a; selp.s32 $0, 1, 0, a; }",
        "=r,r,r,r,r,r,r", loc=loc, ip=ip))


def alias_bytes(G: int, KC: int) -> int:
    return (_ROWS * 3 * 256 + 3 * 256 + 2 * G * KC) * 4


class FusedScoreTopK4:
    def __init__(self, k_stages: int, epi: int, kc: int, max_tiles: int, gmax: int, ur: int = 4, kcl_num: int = 3,
                 stats: bool = False):
        assert alias_bytes(gmax, kc) <= k_stages * _STAGE_BYTES, "histograms and lists must fit in the K stages"
        self.stats = stats  # count round-2 rows, scored rows and tile clamps in overflow[-4:]
        self.k_stages = k_stages
        self.epi = epi
        self.kc = kc  # list capacity per CTA and row
        self.kcl = (kc * kcl_num) // 4  # local bisection stops once the list holds >= kcl entries
        self.max_tiles = max_tiles  # tiles per CTA kept in shared memory
        self.gmax = gmax  # CTAs per request
        self.ur = ur  # unroll of the counting loops

    @cute.jit
    def __call__(self, query: cute.Tensor, keys: cute.Tensor, page_table: cute.Tensor, context_lens: cute.Tensor,
                 out_idx: cute.Tensor, lkey: cute.Tensor, lpos: cute.Tensor, lmeta: cute.Tensor, sync: cute.Tensor,
                 status: cute.Tensor, r2key: cute.Tensor, r2pos: cute.Tensor, r2n: cute.Tensor,
                 overflow: cute.Tensor, stamps: cute.Tensor, scale: cutlass.Float32, inv_scale: cutlass.Float32,
                 min_scored: cutlass.Int32, ctas: cutlass.Int32, requests: cutlass.Int32, stream: cuda.CUstream):
        e4 = cutlass.Float8E4M3FN
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            e4, e4, OperandMajorMode.K, OperandMajorMode.K, cutlass.Float32, tcgen05.CtaGroup.ONE, (_M, _N),
            tcgen05.OperandSource.SMEM,
        )
        smem_layout_k = sm100_utils.make_smem_layout_a(tiled_mma, (_M, _N, _D), e4, self.k_stages)
        smem_layout_q = sm100_utils.make_smem_layout_b(tiled_mma, (_M, _N, _D), e4, 1)
        k_source = cute.make_tensor(
            cute.recast_ptr(keys.iterator, dtype=e4), cute.make_layout((keys.shape[0], _D), stride=(_D, 1))
        )
        page_layout = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, e4), (_PAGE, _D), order=(1, 0)
        )
        k_tma_atom, k_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_source, page_layout, (_PAGE, _D)
        )
        self._kernel(
            tiled_mma, smem_layout_k, smem_layout_q, k_tma_atom, k_tma_tensor, page_layout, query, page_table,
            context_lens, out_idx, lkey, lpos, lmeta, sync, status, r2key, r2pos, r2n, overflow, stamps, scale,
            inv_scale, min_scored, ctas,
        ).launch(grid=(requests, ctas, 1), block=(_THREADS, 1, 1), stream=stream, min_blocks_per_mp=1)
    # ---------------------------------------------------------------- radix select over 256-bin shared histograms
    def _hload(self, hb, lane):  # plain Python: 8 bins per lane
        return [_lds(hb, (lane * 8 + j) * 4) for j in range(8)]

    @cute.jit
    def _hscan_top(self, hb: cutlass.Int64, above: cutlass.Int32, Kt: cutlass.Int32, lane: cutlass.Int32):
        """Largest bin b with above + #(bins >= b) >= Kt: (b, its count, count above it). Same result in every warp."""
        h = self._hload(hb, lane)
        sl = h[0] + h[1] + h[2] + h[3] + h[4] + h[5] + h[6] + h[7]
        S = _wsuf(sl)
        ok = cutlass.Int32(0)
        if above + S >= Kt:
            ok = cutlass.Int32(1)
        L = _last_lane(ok)
        run = above + S - sl
        b = cutlass.Int32(0)
        cb = cutlass.Int32(0)
        ab = cutlass.Int32(0)
        found = cutlass.Int32(0)
        for jj in cutlass.range_constexpr(8):
            run2 = run + h[7 - jj]
            if found == 0:
                if run2 >= Kt:
                    b = lane * 8 + (7 - jj)
                    cb = h[7 - jj]
                    ab = run
                    found = cutlass.Int32(1)
            run = run2
        b = cute.arch.shuffle_sync(b, L)
        cb = cute.arch.shuffle_sync(cb, L)
        ab = cute.arch.shuffle_sync(ab, L)
        return b, cb, ab

    @cute.jit
    def _hscan_cut(self, hb: cutlass.Int64, above: cutlass.Int32, cap: cutlass.Int32, lane: cutlass.Int32):
        """Smallest bin boundary b (0..256) with above + #(bins >= b) <= cap: (b, that count)."""
        h = self._hload(hb, lane)
        sl = h[0] + h[1] + h[2] + h[3] + h[4] + h[5] + h[6] + h[7]
        S = _wsuf(sl)
        nxt = above + S - sl
        ok = cutlass.Int32(0)
        if nxt <= cap:
            ok = cutlass.Int32(1)
        l0 = _first_lane(ok)
        run = nxt
        b = lane * 8 + 8
        cnt = nxt
        for jj in cutlass.range_constexpr(8):
            run = run + h[7 - jj]
            if run <= cap:
                b = lane * 8 + (7 - jj)
                cnt = run
        b = cute.arch.shuffle_sync(b, l0)
        cnt = cute.arch.shuffle_sync(cnt, l0)
        return b, cnt

    @cute.jit
    def _rank(self, sCK: cute.Tensor, sCP: cute.Tensor, nb: cutlass.Int32, need: cutlass.Int32,
              lane: cutlass.Int32):
        """The need-th of nb (<= 32) candidates in (key desc, pos asc) order. Same result in every warp."""
        ki = cutlass.Int32(_KMIN)
        pi = cutlass.Int32(_IMAX)
        if lane < nb:
            ki = sCK[lane]
            pi = sCP[lane]
        r = cutlass.Int32(0)
        for m in cutlass.range_constexpr(32):
            r = r + _beats(sCK[m], sCP[m], ki, pi, cutlass.Int32(m), nb)
        hit = cutlass.Int32(0)
        if lane < nb:
            if r == need - 1:
                hit = cutlass.Int32(1)
        fl = _first_lane(hit)
        return cute.arch.shuffle_sync(ki, fl), cute.arch.shuffle_sync(pi, fl)

    @cute.jit
    def _hsel(self, kb: cutlass.Int64, pb: cutlass.Int64, n4: cutlass.Int32, lo: cutlass.Int32, hi: cutlass.Int32,
              glob: cutlass.Constexpr, t: cutlass.Int32, lane: cutlass.Int32, sHO: cute.Tensor,
              sMisc: cute.Tensor, sCK: cute.Tensor, sCP: cute.Tensor, stamps: cute.Tensor, sid: cutlass.Int32):
        """Exact (T, ptie) of the 512th entry (key desc, pos asc) among n4*4 entries; entries below lo are invalid,
        #(key >= lo) >= 512, no key > hi. All threads call; sHO[0:256] and sMisc[0] are zero on entry."""
        Kt = cutlass.Int32(_TOPK)
        above = cutlass.Int32(0)
        mode = cutlass.Int32(0)
        T = cutlass.Int32(0)
        done = cutlass.Int32(0)
        cnt = cutlass.Int32(0)
        it = cutlass.Int32(0)
        hb0 = sHO.iterator.toint()
        c0k = _clk()
        while done == 0:
            buf = it % 3
            s = cutlass.max(cutlass.Int32(0), 24 - _clz(hi - lo))
            if t < 256:
                sHO[((it + 1) % 3) * 256 + t] = cutlass.Int32(0)
            hb = hb0 + cutlass.Int64(buf * 1024)
            for x in cutlass.range(t, n4, _THREADS, unroll=1):
                if mode == 0:
                    if cutlass.const_expr(glob):
                        _hist_kg(kb, pb, x * 16, T, lo, hi, s, hb)
                    else:
                        _hist_ks(kb, pb, x * 16, T, lo, hi, s, hb)
                else:
                    if cutlass.const_expr(glob):
                        _hist_pg(kb, pb, x * 16, T, lo, hi, s, hb)
                    else:
                        _hist_ps(kb, pb, x * 16, T, lo, hi, s, hb)
            cute.arch.barrier(barrier_id=_OWN_BAR, number_of_threads=_THREADS)
            b, cb, ab = self._hscan_top(hb, above, Kt, lane)
            it = it + 1
            nlo = lo + b * (cutlass.Int32(1) << s)
            hi = cutlass.Int32(cutlass.min(cutlass.Int64(hi),
                                           cutlass.Int64(nlo) + cutlass.Int64((cutlass.Int32(1) << s) - 1)))
            lo = nlo
            above = ab
            cnt = cb
            if cnt <= 32:
                done = cutlass.Int32(1)
            else:
                if s == 0:  # one key value holds more than 32 entries: rank its positions
                    T = lo
                    Kt = Kt - above
                    above = cutlass.Int32(0)
                    mode = cutlass.Int32(1)
                    lo = cutlass.Int32(0)
                    hi = cutlass.Int32(_PMAX)
        c1k = _clk()
        if t == 0:
            stamps[sid, 12] = _gtime()
            stamps[sid, 18] = c1k - c0k
        cnt_ptr = sMisc.iterator.toint()
        ckb = sCK.iterator.toint()
        cpb = sCP.iterator.toint()
        for x in cutlass.range(t, n4, _THREADS, unroll=1):
            if mode == 0:
                if cutlass.const_expr(glob):
                    _gath_kg(kb, pb, x * 16, T, lo, hi, cnt_ptr, ckb, cpb)
                else:
                    _gath_ks(kb, pb, x * 16, T, lo, hi, cnt_ptr, ckb, cpb)
            else:
                if cutlass.const_expr(glob):
                    _gath_pg(kb, pb, x * 16, T, lo, hi, cnt_ptr, ckb, cpb)
                else:
                    _gath_ps(kb, pb, x * 16, T, lo, hi, cnt_ptr, ckb, cpb)
        cute.arch.barrier(barrier_id=_OWN_BAR, number_of_threads=_THREADS)
        c2k = _clk()
        Tsel, ptie = self._rank(sCK, sCP, cnt, Kt - above, lane)
        if t == 0:
            stamps[sid, 13] = _gtime()
            stamps[sid, 19] = c2k - c1k
            stamps[sid, 20] = _clk() - c2k
        return Tsel, ptie, it

    @cute.jit
    def _lsel(self, kb: cutlass.Int64, n4: cutlass.Int32, M: cutlass.Int32, vmin: cutlass.Int32,
              t0: cutlass.Int32, w: cutlass.Int32, lane: cutlass.Int32, sHL: cute.Tensor):
        """Local cut of row w (its 4 warps call): L with n = #(key >= L) <= KC, n >= kcl unless a tie block at the
        cut prevents it. sHL[w, 0, :] is zero on entry."""
        cap = cutlass.Int32(self.kc)
        lo = cutlass.Int32(cutlass.max(cutlass.Int64(M) - (4 << 23), cutlass.Int64(vmin)))
        hi = M
        above = cutlass.Int32(0)
        done = cutlass.Int32(0)
        it = cutlass.Int32(0)
        L = vmin
        n = cutlass.Int32(0)
        hb0 = sHL.iterator.toint() + cutlass.Int64(w * 3 * 1024)
        while done == 0:
            buf = it % 3
            s = cutlass.max(cutlass.Int32(0), 24 - _clz(hi - lo))
            nb0 = w * 768 + ((it + 1) % 3) * 256
            sHL[nb0 + t0] = cutlass.Int32(0)
            sHL[nb0 + t0 + 128] = cutlass.Int32(0)
            hb = hb0 + cutlass.Int64(buf * 1024)
            for x in cutlass.range(t0, n4, 128, unroll=2):
                _hist_ks(kb, kb, x * 16, cutlass.Int32(0), lo, hi, s, hb)
            cute.arch.barrier(barrier_id=1 + w, number_of_threads=128)
            b, c = self._hscan_cut(hb, above, cap, lane)
            it = it + 1
            step = cutlass.Int32(1) << s
            L = cutlass.Int32(cutlass.min(cutlass.Int64(lo) + cutlass.Int64(b) * cutlass.Int64(step),
                                          cutlass.Int64(hi) + 1))
            n = c
            if c >= self.kcl:
                done = cutlass.Int32(1)
            else:
                if b == 0:  # the whole range fits: extend it downwards
                    if lo <= vmin:
                        done = cutlass.Int32(1)
                    else:
                        hi = lo - 1
                        lo = vmin
                        above = c
                else:
                    if s == 0:  # a tie block sits just below the cut
                        done = cutlass.Int32(1)
                    else:
                        nlo = lo + (b - 1) * step
                        hi = cutlass.Int32(cutlass.min(cutlass.Int64(hi), cutlass.Int64(nlo) + cutlass.Int64(step - 1)))
                        lo = nlo
                        above = c
        return L, n, it

    @cute.jit
    def _ld(self, base: cutlass.Int64, boff: cutlass.Int32, glob: cutlass.Constexpr):
        v = cutlass.Int32(0)
        if cutlass.const_expr(glob):
            v = _ldg(base, boff)
        else:
            v = _lds(base, boff)
        return v

    @cute.jit
    def _bout(self, kb: cutlass.Int64, pb: cutlass.Int64, n4: cutlass.Int32, T: cutlass.Int32,
              ptie: cutlass.Int32, ob: cutlass.Int64, glob: cutlass.Constexpr, t: cutlass.Int32,
              warp: cutlass.Int32, lane: cutlass.Int32, sScan: cute.Tensor):
        """Write the positions of entries with key > T or (key == T and pos <= ptie) to ob[0..512)."""
        cnt = cutlass.Int32(0)
        for x in cutlass.range(t, n4, _THREADS, unroll=1):
            m = cutlass.Int32(0)
            if cutlass.const_expr(glob):
                cnt = _cnt4g(kb, x * 16, T + 1, cnt)
                m = _inr4g(kb, x * 16, T, T)
            else:
                cnt = _cnt4s(kb, x * 16, T + 1, cnt)
                m = _inr4s(kb, x * 16, T, T)
            if m != 0:
                for e in cutlass.range_constexpr(4):
                    if (m >> e) & 1 != 0:
                        if self._ld(pb, (x * 4 + e) * 4, glob) <= ptie:
                            cnt = cnt + 1
        incl = _wscan(cnt)
        if lane == 31:
            sScan[warp] = incl
        cute.arch.barrier(barrier_id=_OWN_BAR, number_of_threads=_THREADS)
        off = incl - cnt
        for w2 in cutlass.range_constexpr(_WARPS - 1):
            if w2 < warp:
                off = off + sScan[w2]
        for x in cutlass.range(t, n4, _THREADS, unroll=1):
            for e in cutlass.range_constexpr(4):
                k = self._ld(kb, (x * 4 + e) * 4, glob)
                p = self._ld(pb, (x * 4 + e) * 4, glob)
                c = cutlass.Int32(0)
                if k > T:
                    c = cutlass.Int32(1)
                if k == T:
                    if p <= ptie:
                        c = cutlass.Int32(1)
                _pstg(ob, off * 4, p, c)
                off = off + c

    @cute.kernel
    def _kernel(self, tiled_mma: cute.TiledMma, smem_layout_k: cute.ComposedLayout,
                smem_layout_q: cute.ComposedLayout, k_tma_atom: cute.CopyAtom, k_tma_tensor: cute.Tensor,
                page_layout: cute.ComposedLayout, query: cute.Tensor, page_table: cute.Tensor,
                context_lens: cute.Tensor, out_idx: cute.Tensor, lkey: cute.Tensor, lpos: cute.Tensor,
                lmeta: cute.Tensor, sync: cute.Tensor, status: cute.Tensor, r2key: cute.Tensor, r2pos: cute.Tensor,
                r2n: cute.Tensor, overflow: cute.Tensor, stamps: cute.Tensor, scale: cutlass.Float32,
                inv_scale: cutlass.Float32, min_scored: cutlass.Int32, ctas: cutlass.Int32):
        e4 = cutlass.Float8E4M3FN
        KC = self.kc
        CAP = self.max_tiles * _M
        LCAP = self.gmax * self.kc
        R2CAP = self.gmax * CAP + 4
        request, cta, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(tidx // 32)
        lane = cute.arch.lane_idx()

        sid = request * ctas + cta
        k0k = _clk()
        bar_addr = (sync.iterator + cutlass.Int64(request)).toint()
        base = cutlass.Int64(0)
        if tidx == 0:
            stamps[sid, 0] = _gtime()
            base = _ld_relaxed64(bar_addr)
            base = (base >> 20) << 20
        smem = utils.SmemAllocator()
        tmem_ptr_smem = smem.allocate_array(cutlass.Int32)
        k_pipeline_ptr = smem.allocate_array(cutlass.Int64, self.k_stages * 2)
        acc_pipeline_ptr = smem.allocate_array(cutlass.Int64, _ACC_STAGES * 2)
        sK = smem.allocate_tensor(e4, smem_layout_k.outer, 1024, smem_layout_k.inner)
        sQ = smem.allocate_tensor(e4, smem_layout_q.outer, 1024, smem_layout_q.inner)
        sKey = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_ROWS, CAP), stride=(CAP, 1)), 16)
        sMeta = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.gmax * 4,)), 16)
        sSt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_ROWS, 16), stride=(16, 1)), 16)
        # histograms and the owner's lists alias the K stages, which are dead once the mainloop has drained
        kst = cute.recast_ptr(sK.iterator, dtype=cutlass.Int32)
        sHL = cute.make_tensor(kst, cute.make_layout((_ROWS * 3 * 256,)))
        sHO = cute.make_tensor(kst + _ROWS * 3 * 256, cute.make_layout((3 * 256,)))
        sLK = cute.make_tensor(kst + _ROWS * 3 * 256 + 768, cute.make_layout((LCAP,)))
        sLP = cute.make_tensor(kst + _ROWS * 3 * 256 + 768 + LCAP, cute.make_layout((LCAP,)))
        sScanL = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_ROWS, 4), stride=(4, 1)), 16)
        sDL = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_ROWS, 4), stride=(4, 1)), 16)
        sCK = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), 16)
        sCP = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), 16)
        sMisc = smem.allocate_tensor(cutlass.Int32, cute.make_layout((16,)), 16)
        sScan = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_WARPS,)), 16)
        if tidx < 64:  # epilogue stats defaults (CTAs without tiles keep them)
            j = tidx % 16
            v = cutlass.Int32(0)
            if j % 4 == 0:
                v = cutlass.Int32(_KMIN)
            if j % 4 == 1:
                v = cutlass.Int32(_IMAX)
            sSt[tidx // 16, j] = v
        if tidx < 16:
            sMisc[tidx] = cutlass.Int32(0)

        rows = context_lens.shape[0]
        row_base = request * _ROWS
        table_row = cutlass.min(row_base + _ROWS - 1, rows - 1)
        if warp_idx == _TMA_WARP:  # Q first: its round trip overlaps the length and page-table loads
            q_base = cute.recast_ptr(sQ.iterator, dtype=e4).toint()
            for it in cutlass.range_constexpr(_N * _D // 16 // 32):
                vec = lane + it * 32
                qh = vec // (_D // 16)
                col = (vec - qh * (_D // 16)) * 16
                qr = qh // _HEADS
                head = qh - qr * _HEADS
                source = query.iterator + cutlass.Int64(row_base + qr) * query.layout.stride[0] + head * _D + col
                logical = q_base + qh * _D + col
                dest = cute.make_ptr(e4, logical ^ ((logical >> 3) & 0x70), cute.AddressSpace.smem, assumed_align=16)
                _cp_async_16(dest, source)
            cute.arch.cp_async_commit_group()
        group_len = context_lens[table_row]
        n_mine = cutlass.Int32(0)
        n_tiles = (group_len + _M - 1) // _M
        if cta < n_tiles:
            n_mine = (n_tiles - cta + ctas - 1) // ctas
        if group_len <= min_scored:
            n_mine = cutlass.Int32(0)
        if n_mine > self.max_tiles:  # guard: shared memory holds max_tiles tiles per CTA (flagged below)
            n_mine = cutlass.Int32(self.max_tiles)
            if tidx == 0:
                overflow[row_base] = -1
                if cutlass.const_expr(self.stats):
                    _atomg((overflow.iterator + (overflow.shape[0] - 2)).toint(), cutlass.Int32(1))

        if n_mine > 0:
            k_producer, k_consumer = pipeline.PipelineTmaUmma.create(
                num_stages=self.k_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                tx_count=_STAGE_BYTES,
                barrier_storage=k_pipeline_ptr,
                defer_sync=True,
            ).make_participants()
            acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
                num_stages=_ACC_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                barrier_storage=acc_pipeline_ptr,
                defer_sync=True,
            ).make_participants()
            cute.arch.mbarrier_init_fence()
            if warp_idx == _MMA_WARP:
                cute.arch.alloc_tmem(_N * _ACC_STAGES * 2, tmem_ptr_smem)
            last_page = (cutlass.max(group_len, 1) - 1) // _PAGE
            jl = lane // _PAGES_PER_TILE
            pl = lane - jl * _PAGES_PER_TILE
            pidx = (cta + jl * ctas) * _PAGES_PER_TILE + pl
            pstep = 4 * ctas * _PAGES_PER_TILE
            pg_cur = cutlass.Int32(0)
            if warp_idx == _TMA_WARP:
                pg_cur = page_table[table_row, cutlass.min(pidx, last_page)]
                cute.arch.cp_async_wait_group(0)
                cute.arch.fence_view_async_shared()
            cute.arch.sync_threads()

            thr_mma = tiled_mma.get_slice(0)
            k_fragment = thr_mma.make_fragment_A(sK)
            q_desc = thr_mma.make_fragment_B(sQ)
            acc_shape = tiled_mma.partition_shape_C((_M, _N, _ACC_STAGES))
            acc_fragment = thr_mma.make_fragment_C(acc_shape)
            tmem_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Int32, 16, tmem_ptr_smem)
            tAcc = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=cutlass.Float32), acc_fragment.layout)

            if warp_idx == _TMA_WARP:
                k_base = cute.recast_ptr(sK.iterator, dtype=e4).toint()
                n_groups = (n_mine + 3) // 4
                for g in cutlass.range(n_groups):
                    pg_next = page_table[table_row, cutlass.min(pidx + (g + 1) * pstep, last_page)]
                    for j in cutlass.range_constexpr(4):
                        if g * 4 + j < n_mine:
                            handle = k_producer.acquire_and_advance()
                            for p in cutlass.range_constexpr(_PAGES_PER_TILE):
                                page = cute.arch.shuffle_sync(pg_cur, j * _PAGES_PER_TILE + p)
                                dest = cute.make_tensor(
                                    cute.make_ptr(e4, k_base + handle.index * _STAGE_BYTES + p * (_PAGE * _D),
                                                  cute.AddressSpace.smem, assumed_align=128),
                                    page_layout,
                                )
                                src = cute.local_tile(k_tma_tensor, (_PAGE, _D), (page, 0))
                                tS, tG = cpasync.tma_partition(
                                    k_tma_atom, 0, cute.make_layout(1), cute.group_modes(dest, 0, 2),
                                    cute.group_modes(src, 0, 2)
                                )
                                cute.copy(k_tma_atom, tG, tS, tma_bar_ptr=handle.barrier)
                    pg_cur = pg_next
            elif warp_idx == _MMA_WARP:
                for i in cutlass.range(n_mine):
                    k_handle = k_consumer.wait_and_advance()
                    acc_handle = acc_producer.acquire_and_advance()
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kk in cutlass.range_constexpr(cute.size(k_fragment, mode=[2])):
                        cute.gemm(
                            tiled_mma,
                            tAcc[None, None, None, acc_handle.index],
                            k_fragment[None, None, kk, k_handle.index],
                            q_desc[None, None, kk, 0],
                            tAcc[None, None, None, acc_handle.index],
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    acc_handle.commit()
                    k_handle.release()
                acc_producer.tail()
            elif warp_idx < 4:
                tmem_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(_N)), cutlass.Float32)
                tmem_copy = tcgen05.make_tmem_copy(tmem_atom, tAcc[None, None, None, 0])
                thread_copy = tmem_copy.get_slice(tidx)
                tSrc = thread_copy.partition_S(tAcc)
                identity = cute.make_identity_tensor((_M, _N))
                tCoord = thread_copy.partition_D(thr_mma.partition_C(identity))
                regs = cute.make_rmem_tensor(tCoord.shape, cutlass.Float32)
                key_row = tCoord[0][0]
                lens = cute.make_rmem_tensor((_ROWS,), cutlass.Int32)
                mx = cute.make_rmem_tensor((_ROWS,), cutlass.Int32)
                mn = cute.make_rmem_tensor((_ROWS,), cutlass.Int32)
                nv = cute.make_rmem_tensor((_ROWS,), cutlass.Int32)
                for qr in cutlass.range_constexpr(_ROWS):
                    ln = context_lens[row_base + qr]
                    if ln <= min_scored:
                        ln = cutlass.Int32(0)
                    lens[qr] = ln
                    mx[qr] = cutlass.Int32(_KMIN)
                    mn[qr] = cutlass.Int32(_IMAX)
                    nv[qr] = cutlass.Int32(0)
                for i in cutlass.range(n_mine):
                    acc_handle = acc_consumer.wait_and_advance()
                    cute.copy(tmem_copy, tSrc[None, None, None, None, acc_handle.index], regs)
                    cute.arch.fence_view_async_tmem_load()
                    pos = (cta + i * ctas) * _M + key_row
                    for qr in cutlass.range_constexpr(_ROWS):
                        b = cutlass.const_expr(qr * _HEADS)
                        value = _head_sum(
                            _relu(regs[b]), _relu(regs[b + 1]), _relu(regs[b + 2]), _relu(regs[b + 3]),
                            scale, inv_scale, self.epi,
                        )
                        kv = cutlass.Int32(_KMIN)
                        kn = cutlass.Int32(_IMAX)
                        if pos < lens[qr]:
                            kv = _skey(value)
                            kn = kv
                            nv[qr] = nv[qr] + 1
                        mx[qr] = cutlass.max(mx[qr], kv)
                        mn[qr] = cutlass.min(mn[qr], kn)
                        sKey[qr, i * _M + key_row] = kv
                    acc_handle.release()
                for qr in cutlass.range_constexpr(_ROWS):
                    a = _wmax(mx[qr])
                    b2 = _wmin(mn[qr])
                    c2 = _wsum(nv[qr])
                    if lane == 0:
                        sSt[qr, warp_idx * 4 + 0] = a
                        sSt[qr, warp_idx * 4 + 1] = b2
                        sSt[qr, warp_idx * 4 + 2] = c2
            cute.arch.sync_threads()
            if warp_idx == _MMA_WARP:
                cute.arch.relinquish_tmem_alloc_permit()
                cute.arch.dealloc_tmem(tmem_ptr, _N * _ACC_STAGES * 2)
        else:
            if warp_idx == _TMA_WARP:
                cute.arch.cp_async_wait_group(0)


        n4 = n_mine * (_M // 4)
        for j in cutlass.range_constexpr(2):  # first local histogram buffer of each row (the K stages are free now)
            sHL[((tidx + j * _THREADS) // 256) * 768 + (tidx + j * _THREADS) % 256] = cutlass.Int32(0)
        nown = cutlass.min(ctas, cutlass.Int32(_ROWS))
        if group_len > min_scored:
            cute.arch.sync_threads()
            if tidx == 0:
                stamps[sid, 1] = _gtime()
            # ---- 1. local list per row: warps w, w+4, w+8, w+12 share row w; all entries >= L (count in [kcl, KC])
            w = warp_idx % _ROWS
            q = warp_idx // _ROWS
            t0 = q * 32 + lane
            M = cutlass.Int32(_KMIN)
            vmin = cutlass.Int32(_IMAX)
            nvalid = cutlass.Int32(0)
            for j in cutlass.range_constexpr(4):
                M = cutlass.max(M, sSt[w, j * 4])
                vmin = cutlass.min(vmin, sSt[w, j * 4 + 1])
                nvalid = nvalid + sSt[w, j * 4 + 2]
            kb = (sKey.iterator + w * CAP).toint()
            L = vmin
            n = nvalid
            steps = cutlass.Int32(0)
            l0k = _clk()
            if nvalid > KC:
                L, n, steps = self._lsel(kb, n4, M, vmin, t0, w, lane, sHL)
            l1k = _clk()
            if warp_idx == 0:
                if lane == 0:
                    stamps[sid, 14] = _gtime()
                    stamps[sid, 15] = l1k - l0k
            # publish: entries >= L, contiguous per lane in (q, lane) order
            cnt = cutlass.Int32(0)
            for x in cutlass.range(t0, n4, 128, unroll=self.ur):
                cnt = _cnt4s(kb, x * 16, L, cnt)
            incl = _wscan(cnt)
            if lane == 31:
                sScanL[w, q] = incl
            cute.arch.barrier(barrier_id=1 + w, number_of_threads=128)
            off = incl - cnt
            for q2 in cutlass.range_constexpr(3):
                if q2 < q:
                    off = off + sScanL[w, q2]
            lbase = ((cutlass.Int64(request) * _ROWS + w) * ctas + cta) * KC
            kg = (lkey.iterator + lbase).toint()
            pg = (lpos.iterator + lbase).toint()
            D = cutlass.Int32(_KMIN)
            for x in cutlass.range(t0, n4, 128, unroll=1):
                for e in cutlass.range_constexpr(4):
                    idx = x * 4 + e
                    k = sKey[w, idx]
                    c = cutlass.Int32(0)
                    if k >= L:
                        c = cutlass.Int32(1)
                    else:
                        D = cutlass.max(D, k)
                    _pstg(kg, off * 4, k, c)
                    _pstg(pg, off * 4, (cta + (idx >> 7) * ctas) * _M + (idx & (_M - 1)), c)
                    off = off + c
            D = _wmax(D)
            if lane == 0:
                sDL[w, q] = D
            if q == 0:
                for j in cutlass.range(n + lane, KC, 32, unroll=1):
                    _pstg(kg, j * 4, cutlass.Int32(_KMIN), cutlass.Int32(1))
            cute.arch.barrier(barrier_id=1 + w, number_of_threads=128)
            if q == 0:
                if lane == 0:
                    Dall = cutlass.max(cutlass.max(sDL[w, 0], sDL[w, 1]), cutlass.max(sDL[w, 2], sDL[w, 3]))
                    lmeta[request, w, cta, 0] = n
                    lmeta[request, w, cta, 1] = L
                    lmeta[request, w, cta, 2] = Dall
                    lmeta[request, w, cta, 3] = M
                    if w == 0:
                        stamps[sid, 8] = cutlass.Int64(steps)
                        stamps[sid, 10] = cutlass.Int64(n)
                        stamps[sid, 16] = _clk() - l1k
            # ---- 2. barrier 1: every CTA arrives; owners wait
            cute.arch.sync_threads()
            if tidx == 0:
                stamps[sid, 2] = _gtime()
                _bar_arrive(bar_addr, cutlass.Int64(1))
                if cta < nown:
                    b0k = _clk()
                    _bar_wait(bar_addr, base + cutlass.Int64(ctas))
                    stamps[sid, 22] = _clk() - b0k
                stamps[sid, 3] = _gtime()
            cute.arch.sync_threads()
            # ---- 3. owner CTA r: exact (T, ptie) of row r from the G lists, overflow check, status, the 512 outputs
            for r in cutlass.range(cta, _ROWS, ctas, unroll=1):
                row = row_base + r
                rlen = context_lens[cutlass.min(row, rows - 1)]
                ob = (out_idx.iterator + cutlass.Int64(row) * out_idx.layout.stride[0]).toint()
                if rlen > min_scored:
                    if tidx < 256:
                        sHO[tidx] = cutlass.Int32(0)
                    if tidx == 0:
                        sMisc[0] = cutlass.Int32(0)
                    src0 = (cutlass.Int64(request) * _ROWS + r) * ctas * KC
                    nvec = ctas * (KC // 4)
                    for v in cutlass.range(tidx, nvec, _THREADS, unroll=1):
                        _cp_async_16(sLK.iterator + v * 4, lkey.iterator + (src0 + v * 4))
                        _cp_async_16(sLP.iterator + v * 4, lpos.iterator + (src0 + v * 4))
                    msrc = (cutlass.Int64(request) * _ROWS + r) * ctas * 4
                    for v in cutlass.range(tidx, ctas, _THREADS, unroll=1):
                        _cp_async_16(sMeta.iterator + v * 4, lmeta.iterator + (msrc + v * 4))
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.barrier(barrier_id=_OWN_BAR, number_of_threads=_THREADS)
                    if tidx == 0:
                        stamps[sid, 11] = _gtime()
                    tot = cutlass.Int32(0)
                    lo0 = cutlass.Int32(_IMAX)
                    hi0 = cutlass.Int32(_KMIN)
                    for c in cutlass.range(lane, ctas, 32, unroll=1):
                        nc = sMeta[c * 4]
                        tot = tot + nc
                        if nc > 0:
                            lo0 = cutlass.min(lo0, sMeta[c * 4 + 1])
                            hi0 = cutlass.max(hi0, sMeta[c * 4 + 3])
                    tot = _wsum(tot)
                    lo0 = _wmin(lo0)
                    hi0 = _wmax(hi0)
                    T = cutlass.Int32(_KMIN + 1)
                    ptie = cutlass.Int32(_IMAX)
                    flag = cutlass.Int32(1)
                    if tot >= _TOPK:
                        T, ptie, gsteps = self._hsel(sLK.iterator.toint(), sLP.iterator.toint(), nvec,
                                                     cutlass.max(lo0, cutlass.Int32(0)), hi0, False, tidx, lane,
                                                     sHO, sMisc, sCK, sCP, stamps, sid)
                        bad = cutlass.Int32(0)
                        for c in cutlass.range(lane, ctas, 32, unroll=1):
                            if sMeta[c * 4 + 2] >= T:
                                bad = bad + 1
                        flag = _wsum(bad)
                        if tidx == 0:
                            stamps[sid, 4] = _gtime()
                            stamps[sid, 9] = cutlass.Int64(gsteps)
                    if tidx == 0:  # post the status and arrive before writing the output
                        status[(request * _ROWS + r) * 4 + 1] = T
                        status[(request * _ROWS + r) * 4 + 2] = ptie
                        status[(request * _ROWS + r) * 4 + 3] = hi0
                        status[(request * _ROWS + r) * 4 + 0] = flag
                        if flag != 0:
                            overflow[row] = flag
                        if cutlass.const_expr(self.stats):
                            fl1 = cutlass.Int32(0)
                            if flag != 0:
                                fl1 = cutlass.Int32(1)
                            _atomg((overflow.iterator + (overflow.shape[0] - 4)).toint(), fl1)
                            _atomg((overflow.iterator + (overflow.shape[0] - 3)).toint(), cutlass.Int32(1))
                        if r + ctas >= _ROWS:
                            _bar_arrive(bar_addr, cutlass.Int64(1))
                    o0k = _clk()
                    if flag == 0:
                        self._bout(sLK.iterator.toint(), sLP.iterator.toint(), nvec, T, ptie, ob, False, tidx,
                                   warp_idx, lane, sScan)
                    if tidx == 0:
                        stamps[sid, 21] = _clk() - o0k
                        stamps[sid, 5] = _gtime()
                else:
                    for j in cutlass.range(tidx, _TOPK, _THREADS, unroll=1):
                        v = cutlass.Int32(-1)
                        if j < rlen:
                            v = j
                        out_idx[row, j] = v
                    if tidx == 0:
                        status[(request * _ROWS + r) * 4] = cutlass.Int32(0)
                        if r + ctas >= _ROWS:
                            _bar_arrive(bar_addr, cutlass.Int64(1))
                cute.arch.barrier(barrier_id=_OWN_BAR, number_of_threads=_THREADS)
            # ---- 4. barrier 2: every CTA waits for the owners' status
            arrivals = cutlass.Int64(ctas) + cutlass.Int64(nown)
            if tidx == 0:
                _bar_wait(bar_addr, base + arrivals)
                stamps[sid, 6] = _gtime()
            cute.arch.sync_threads()
            if tidx < 4:
                st1 = (request * _ROWS + tidx) * 4
                sMisc[4 + tidx] = _ld_relaxed((status.iterator + st1).toint())
                sMisc[8 + tidx] = _ld_relaxed((status.iterator + st1 + 1).toint())
                sMisc[12 + tidx] = _ld_relaxed((status.iterator + st1 + 3).toint())
            cute.arch.sync_threads()
            anyf = sMisc[4] | sMisc[5] | sMisc[6] | sMisc[7]
            if anyf != 0:
                # ---- 5. (rare) second exchange round for flagged rows: every CTA contributes all its entries >= T_list
                # at an offset fixed by the CTA order (counts first, then entries), then the owner selects exactly
                cnt2 = cutlass.Int32(0)
                if warp_idx < _ROWS:
                    if sMisc[4 + warp_idx] != 0:
                        Tl = cutlass.max(sMisc[8 + warp_idx], cutlass.Int32(0))
                        kbr = (sKey.iterator + warp_idx * CAP).toint()
                        for x in cutlass.range(lane, n4, 32, unroll=1):
                            cnt2 = _cnt4s(kbr, x * 16, Tl, cnt2)
                        tot2 = _wsum(cnt2)
                        if lane == 0:
                            r2n[(request * _ROWS + warp_idx) * ctas + cta] = tot2
                cute.arch.sync_threads()
                arrivals = arrivals + cutlass.Int64(ctas)
                if tidx == 0:
                    _bar_arrive(bar_addr, cutlass.Int64(1))
                    _bar_wait(bar_addr, base + arrivals)
                cute.arch.sync_threads()
                if warp_idx < _ROWS:
                    if sMisc[4 + warp_idx] != 0:
                        wr = warp_idx
                        Tl = cutlass.max(sMisc[8 + wr], cutlass.Int32(0))
                        nb_ = (r2n.iterator + (request * _ROWS + wr) * ctas).toint()
                        gb = cutlass.Int32(0)
                        for c in cutlass.range(lane, cta, 32, unroll=1):
                            gb = gb + _ldg(nb_, c * 4)
                        gb = _wsum(gb)
                        off2 = gb + _wscan(cnt2) - cnt2
                        rb = (cutlass.Int64(request) * _ROWS + wr) * R2CAP
                        kg2 = (r2key.iterator + rb).toint()
                        pg2 = (r2pos.iterator + rb).toint()
                        kbr = (sKey.iterator + wr * CAP).toint()
                        for x in cutlass.range(lane, n4, 32, unroll=1):
                            for e in cutlass.range_constexpr(4):
                                idx = x * 4 + e
                                k = sKey[wr, idx]
                                c = cutlass.Int32(0)
                                if k >= Tl:
                                    c = cutlass.Int32(1)
                                _pstg(kg2, off2 * 4, k, c)
                                _pstg(pg2, off2 * 4, (cta + (idx >> 7) * ctas) * _M + (idx & (_M - 1)), c)
                                off2 = off2 + c
                cute.arch.sync_threads()
                arrivals = arrivals + cutlass.Int64(ctas)
                if tidx == 0:
                    _bar_arrive(bar_addr, cutlass.Int64(1))
                    if cta < nown:
                        _bar_wait(bar_addr, base + arrivals)
                cute.arch.sync_threads()
                for r in cutlass.range(cta, _ROWS, ctas, unroll=1):
                    if sMisc[4 + r] != 0:
                        row = row_base + r
                        ob = (out_idx.iterator + cutlass.Int64(row) * out_idx.layout.stride[0]).toint()
                        nb_ = (r2n.iterator + (request * _ROWS + r) * ctas).toint()
                        N2 = cutlass.Int32(0)
                        for c in cutlass.range(lane, ctas, 32, unroll=1):
                            N2 = N2 + _ldg(nb_, c * 4)
                        N2 = _wsum(N2)
                        rb = (cutlass.Int64(request) * _ROWS + r) * R2CAP
                        kg2 = (r2key.iterator + rb).toint()
                        pg2 = (r2pos.iterator + rb).toint()
                        n4b = (N2 + 3) // 4
                        if tidx < 4:
                            if N2 + tidx < n4b * 4:
                                _pstg(kg2, (N2 + tidx) * 4, cutlass.Int32(_KMIN), cutlass.Int32(1))
                        if tidx < 256:
                            sHO[tidx] = cutlass.Int32(0)
                        if tidx == 0:
                            sMisc[0] = cutlass.Int32(0)
                        cute.arch.barrier(barrier_id=_OWN_BAR, number_of_threads=_THREADS)
                        T2, ptie2, s2 = self._hsel(kg2, pg2, n4b, cutlass.max(sMisc[8 + r], cutlass.Int32(0)),
                                                   sMisc[12 + r], True, tidx, lane, sHO, sMisc, sCK, sCP, stamps,
                                                   sid)
                        self._bout(kg2, pg2, n4b, T2, ptie2, ob, True, tidx, warp_idx, lane, sScan)
                        cute.arch.barrier(barrier_id=_OWN_BAR, number_of_threads=_THREADS)
            # epoch top-up: after its last barrier, CTA 0 moves the counter to the next multiple of 2^20
            if cta == 0:
                if tidx == 0:
                    _bar_arrive(bar_addr, cutlass.Int64(_EPOCH) - arrivals)
        cute.arch.sync_threads()
        if tidx == 0:
            stamps[sid, 7] = _gtime()
            stamps[sid, 23] = _clk() - k0k
        # requests at or below min_scored: fast_topk's identity output, written by CTA 0
        if cta == 0:
            if group_len <= min_scored:
                if warp_idx < _ROWS:
                    w = warp_idx
                    row = row_base + w
                    if row < rows:
                        row_len = context_lens[row]
                        for j in cutlass.range(_TOPK // 32, unroll=1):
                            x = j * 32 + lane
                            v = cutlass.Int32(-1)
                            if x < row_len:
                                v = x
                            out_idx[row, x] = v


_COMPILED: dict = {}


def _meta(tensor: torch.Tensor, leading_dim: int):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(tensor, assumed_align=16).mark_layout_dynamic(leading_dim=leading_dim)


class Workspace:
    """Global lists, metas, barrier counters, per-row status, round-2 buffers and overflow flags."""

    def __init__(self, requests: int, gmax: int, kc: int, max_tiles: int, device):
        cap = max_tiles * _M
        self.lkey = torch.empty(requests, _ROWS, gmax, kc, dtype=torch.int32, device=device)
        self.lpos = torch.empty_like(self.lkey)
        self.lmeta = torch.zeros(requests, _ROWS, gmax, 4, dtype=torch.int32, device=device)
        self.sync = torch.zeros(requests, dtype=torch.int64, device=device)
        self.status = torch.zeros(requests * _ROWS * 4, dtype=torch.int32, device=device)
        self.r2key = torch.empty(requests * _ROWS * (gmax * cap + 4), dtype=torch.int32, device=device)
        self.r2pos = torch.empty_like(self.r2key)
        self.r2n = torch.zeros(requests * _ROWS * gmax, dtype=torch.int32, device=device)
        # per-row round-2 flags, then 4 counters: round-2 rows, scored rows, tile clamps, spare
        self.overflow = torch.zeros(requests * _ROWS + 4, dtype=torch.int32, device=device)
        self.stamps = torch.zeros(requests * gmax, _NS, dtype=torch.int64, device=device)
        self.gmax, self.kc, self.max_tiles = gmax, kc, max_tiles


def score_topk(q, k_cache, page_table, context_lens, out_idx, ws: Workspace, scale, min_scored_len, ctas,
               k_stages=4, epi=1, ur=4, kcl_num=3, stats=False):
    """out_idx int32 [rows, 512] <- top-512 block ids per row (set-equal to K21 logits + fast_topk)."""
    rows = q.shape[0]
    requests = rows // _ROWS
    q8 = q.contiguous().view(torch.uint8).view(rows, -1)
    keys = k_cache.view(torch.uint8).view(-1, _D)
    assert ctas == ws.gmax
    key = (q.device.index, k_stages, epi, ws.kc, ws.max_tiles, ctas, ur, kcl_num, stats)
    compiled = _COMPILED.get(key)
    sync = ws.sync
    args = (q8, keys, page_table, context_lens, out_idx, ws.lkey, ws.lpos, ws.lmeta, sync, ws.status, ws.r2key,
            ws.r2pos, ws.r2n, ws.overflow, ws.stamps)
    if compiled is None:
        op = FusedScoreTopK4(k_stages, epi, ws.kc, ws.max_tiles, ctas, ur, kcl_num, stats)
        compiled = cute.compile(
            op, _meta(q8, 1), _meta(keys, 1), _meta(page_table, 1), _meta(context_lens, 0), _meta(out_idx, 1),
            _meta(ws.lkey, 3), _meta(ws.lpos, 3), _meta(ws.lmeta, 3), _meta(sync, 0), _meta(ws.status, 0),
            _meta(ws.r2key, 0), _meta(ws.r2pos, 0), _meta(ws.r2n, 0), _meta(ws.overflow, 0), _meta(ws.stamps, 1),
            1.0, 1.0, 0, 1, 1, cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --opt-level 3",
        )
        _COMPILED[key] = compiled
    compiled(*args, float(scale), float(1.0 / scale), int(min_scored_len), int(ctas), int(requests))
    return out_idx


# ---------------------------------------------------------------------------------------------- in-server arm
logger = logging.getLogger(__name__)
ENABLED = os.environ.get("SGLANG_Q38_QSAF_STAGE1", "0") == "1"
MIN_REQUESTS = int(os.environ.get("SGLANG_Q38_QSAF_STAGE1_MIN_REQUESTS", "13") or 13)
MAX_REQUESTS = int(os.environ.get("SGLANG_Q38_QSAF_STAGE1_MAX_REQUESTS", "64") or 64)
STATS = os.environ.get("SGLANG_Q38_QSAF_STAGE1_STATS", "0") == "1"
KC_MULT = float(os.environ.get("SGLANG_Q38_QSAF_STAGE1_KC_MULT", "3") or 3)
_SMEM_LIMIT = 227 * 1024  # opt-in dynamic shared memory per CTA on SM10x
_PLANS: dict = {}
_WS: dict = {}
_FAILED: set = set()
_LOGGED: set = set()


def kc_for(G: int) -> int:
    # G * KC >= KC_MULT * 512 candidates per row; a CTA whose list overflows sends its row to round 2
    return min(256, max(16, 2 ** math.ceil(math.log2(KC_MULT * _TOPK / G))))


def plan(requests: int, width: int, sms: int):
    """(G, KC, max_tiles, k_stages) covering rows up to `width` compressed positions, or None if the keys of
    the longest possible row do not fit in shared memory."""
    G = sms // requests
    if G < 1:
        return None
    KC = kc_for(G)
    mt = -(-(-(-width // _M)) // G)
    for ks in (4, 3, 2):
        # barriers + 1 KiB alignment, K stages, Q tile, keys, metas, then < 1 KiB of small buffers
        smem = 1024 + ks * _STAGE_BYTES + _N * _D + _ROWS * mt * _M * 4 + G * 16 + 1024
        if smem <= _SMEM_LIMIT and alias_bytes(G, KC) <= ks * _STAGE_BYTES:
            return G, KC, mt, ks
    return None


def _stats_loop():
    import time

    side = None
    while True:
        time.sleep(60)
        try:
            if side is None:
                side = torch.cuda.Stream()
            with torch.cuda.stream(side):  # no dependency on the compute stream: a racy but cheap snapshot
                for key, ws in list(_WS.items()):
                    c = ws.overflow[-4:].tolist()
                    logger.info("QSAF stage1 stats requests=%d G=%d round2_rows=%d scored_rows=%d tile_clamps=%d",
                                key[1], key[2], c[0], c[1], c[2])
        except Exception as e:  # noqa: BLE001 (stats only)
            logger.warning("QSAF stage1 stats failed: %r", e)
            return


def select(q, k_cache, page_table, context_lens, width: int, min_scored_len: int, epi: int):
    """Block ids int32 [rows, 512] (fast_topk's set on the K21 logits), or None when the arm does not apply."""
    rows = q.shape[0]
    requests = rows // _ROWS
    if not (
        MIN_REQUESTS <= requests <= MAX_REQUESTS
        and rows % _ROWS == 0
        and q.dim() == 3
        and q.shape[1] in (4, 8)
        and q.shape[2] == _D
        and k_cache.dtype == torch.float8_e4m3fn
        and k_cache.is_contiguous()
        and k_cache.shape[1] == _PAGE
        and width > 0
        and torch.cuda.get_device_capability(q.device)[0] == 10
    ):
        return None
    dev = q.device.index
    pk = (dev, requests, width)
    p = _PLANS.get(pk, False)
    if p is False:
        p = plan(requests, width, torch.cuda.get_device_properties(q.device).multi_processor_count)
        _PLANS[pk] = p
        logger.info("QSAF stage1 plan requests=%d width=%d -> %s", requests, width, p)
    if p is None or pk in _FAILED:
        return None
    G, KC, mt, ks = p
    key = (dev, requests, G, KC, mt)
    ws = _WS.get(key)
    if ws is None:
        ws = Workspace(requests, G, KC, mt, q.device)
        _WS[key] = ws
        if STATS and len(_WS) == 1:
            threading.Thread(target=_stats_loop, daemon=True).start()
    q8 = q if q.dtype == torch.float8_e4m3fn else q.to(torch.float8_e4m3fn)
    out = torch.empty((rows, _TOPK), dtype=torch.int32, device=q.device)
    try:
        score_topk(q8, k_cache, page_table.to(torch.int32).contiguous(), context_lens.to(torch.int32).contiguous(),
                   out, ws, math.sqrt(_D), min_scored_len, G, k_stages=ks, epi=epi, stats=STATS)
    except Exception as e:  # compile failure (e.g. shared memory): fall back to the chain for this shape
        logger.warning("QSAF stage1 disabled for requests=%d width=%d: %r", requests, width, e)
        _FAILED.add(pk)
        return None
    if pk not in _LOGGED:
        _LOGGED.add(pk)
        logger.info("QSAF stage1 engaged rows=%d G=%d KC=%d max_tiles=%d k_stages=%d stats=%d", rows, G, KC, mt,
                    ks, int(STATS))
    return out
