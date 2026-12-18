# SPDX-License-Identifier: Apache-2.0
# MOEC5 (MOEC4 prologue item 2b): FC engine E4 (q38fce_tep.FceTep, opts tmpf.w2mid.xu) as the PDL dependent of the
# served MoeDecodeFront on a TEP4 rank (Qwen3.8-Flash-Next decode, VR200, M <= 6 verify rows).
"""Per CTA (one per SM, 256 threads). Reads the front's tables after griddepcontrol.wait instead of routing itself:
nct (tiles), cta -> local expert, cta -> row limit, p2t (token order inside a tile, as the front writes it), the
front's NVFP4 x (linear scales). FC2 rows go to g2 at the front's permuted positions (8 y + rank of the token in
tile y), so the served finalize all-reduce reads them through the front's e2p.

Shared expert (this rank's TP4 shard): gate_up pairs on warps 0-3 of CTAs 0-39 (one pair per warp; x copied to those
40 CTAs only), act -> global, counter S; every CTA runs its shared-down rows between its FC1 and FC2 epilogues
(sh only feeds the finalize). The shared gate (sigmoid(x . wg)) stays the served kernel.
Roles otherwise as FceTep: warps 4 UMMA, 5 x staging + poll, 6 poll, 7 TMA producer. Spins bounded (trap).

MOEC8 opt pub (finalize F form, with ll): instead of g2 / sh, every FC2 value and every shared-down value goes straight
into the four ranks' finalize rings (hcpf_finred: [slot][src = top-k slot k, or 10 + rank for the shared partial]
[row][2560] bf16, -0.0 = not ready, so -0.0 is written as +0.0); the reduce-only finred folds. A row's top-k slot k
comes from the LL tile word ((k + 1) nibbles). The g2 argument then points at the pub table (int64 [5]: the four
rings' slot bases in rank order, the byte offset of this rank's shared source)."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cute_math
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from . import q38fce_tcg_moe as d3
from . import q38fce_tep as fe
from .q38fce_isl_tep import C_ERR, C_S, DCH_T, IS, NLOC, NPT, PMAX_T
from . import q38fce_island as isl
from .q38fce_island import (CPL, _RT_BAR, _TAB_BAR, bar_arrive, bar_sync, ld_global_v4, sel_eq, shfl_bfly,
                            st_global_u16, st_global_v2)
from .q38fce_tcg_moe import (E, EPI_WARPS, H, MMA_WARP, PROD_WARP, STG_WARP, THREADS, TMEM_COLS, TS_SLOTS,
                             _fence_after, _fence_before, _ldg, _smem, _smid, gptr, sptr)
from .q38fce_tep import (BAC1, BAC2, BB2, J1E, J2E, NBAR, NBLK, TS_FC2W, prefetch_tmap)
from .q38fce_isl_tep import _trap
from .q38fce_island import SPIN_NS
from .q38fce_tcg_moe import _asm, _gtimer
from ..trtllm_cute.moe_decode_front import (_SORT16, _key1, _max_u32, _min_u32, _popc, _redux_max_u32, _scan_add,
                                            _sel_eq, _sel_lt, _st_v4)

# MOEC7 2a-LL: the front's LL words (sglang.kernels.ops.trtllm_cute.moe_decode_front LL_*), at the table buffer's
# aux offset: [0] tiles | V, [1] launch tag | V, [2 + y] local expert | (k + 1) of token m << (7 + 4 m) | V (0: not
# routed; M <= 6), [62 + q] quant CTA q done.
LL_TILE, LL_QF, LL_WORDS = 2, 62, 64
RELP_OFF, RELP_N = 128, 80     # MOEC17 relp: HC up' per-CTA x-ready flags at aux + 128 (rig buffers only)
_QX_BAR = 5                   # MOEC11 tq: warp 0 (quant acquired, tag, x copy) -> warps 4-7 (160 threads)
_SHW_BAR = 6                  # MOEC14 shw: warps 4-7's pair partials -> warps 0-3's sums (256 threads)
TK_REPS = 8                   # MOEC11 tr: staging replicas (rows 4 r + m of the front's [32, 512] buffer; 0 = router)
C_LL = 112                    # ctrl word: CTAs done reading the LL words (the last one clears them)
# MOEC19 hs (head-span mock, rig only): the first CTAs to claim ctrl word C_HS run one HC up' fold tile each (tile t:
# permuted up rows [128 t, 128 t + 128), x columns [32 t, 32 t + 32)), then set relp flag t; claim word in misc[_M_HS]
C_HS, _M_HS = 120, 7
HS_TILES, HS_K, HS_KP, HS_ROW = 80, 320, 384, 10240   # tiles, real K, padded row length (elements), y_w row
HS_COL, HS_GT = 496, 9        # TMEM accumulator columns 496..503 (unused by the engine); gate tile pitch (f32)
HS_IDESC = (1 << 4) | (1 << 7) | (1 << 10) | ((8 >> 3) << 17) | ((128 >> 4) << 24)   # kind::f16 bf16 -> f32, M128 N8
# MOER1 SX (opt sx): the shared gate_up on tensor cores in SX_D dedicated CTAs. CTA c owns pairs [16 c, 16 c + 16) over
# all of K: A rows 32 q + r = K quarter q (640) of gate row 16 c + r (r < 16) / up row IS + 16 c + r - 16, B rows 4 q + n
# = token n's K quarter q, so D[32 q + r, 4 q + n] is quarter q's partial (block diagonal, N16); warps sum the four
# quarters in K order in smem. No cross-CTA reduction. Routed jobs on CTAs SX_D .. G - 1 (FceTep.D).
SX_D, SX_P = 10, 16           # shared CTAs, pairs per CTA
SX_KQ = H // 4                # K quarter (640)
SX_A = 128 * SX_KQ * 2        # A slab per CTA: [80 kc][128 rows][16 B] = 163840 B at smem 0 (b1 .. sfa2, routed only)
SX_B = 16 * SX_KQ * 2         # B: [80 kc][16 rows][16 B] = 20480 B in the xs region (no pair x copy under sx)
SX_COL = 496                  # TMEM accumulator columns 496..511 (unused by the engine)
SX_IDESC = (1 << 4) | (1 << 7) | (1 << 10) | ((16 >> 3) << 17) | ((128 >> 4) << 24)  # kind::f16 bf16 -> f32, M128 N16
SX_ERR_A, SX_ERR_M = 0x5301, 0x5302   # ctrl[C_ERR] before the trap: A slab wait / UMMA commit wait timed out


@dsl_user_op
def pub_u16x4(a0, a1, a2, a3, v, *, loc=None, ip=None):
    """The bf16 bits v (low 16) to four addresses, -0.0 (0x8000) as +0.0 (the rings' not-ready marker)."""
    _asm(None, [Int64(a).ir_value(loc=loc, ip=ip) for a in (a0, a1, a2, a3)] + [Int32(v).ir_value(loc=loc, ip=ip)],
         "{ .reg .b32 w; .reg .b16 t; .reg .pred p;\n and.b32 w, $4, 0xffff;\n setp.eq.u32 p, w, 0x8000;\n"
         " selp.b32 w, 0, w, p;\n cvt.u16.u32 t, w;\n st.global.u16 [$0], t;\n st.global.u16 [$1], t;\n"
         " st.global.u16 [$2], t;\n st.global.u16 [$3], t; }", "l,l,l,l,r,~{memory}", loc, ip)


@dsl_user_op
def san16(v, *, loc=None, ip=None):
    """The bf16 bits v (low 16), -0.0 (0x8000) as +0.0 (the rings' not-ready marker)."""
    return Int32(_asm(T.i32(), [Int32(v).ir_value(loc=loc, ip=ip)],
                      "{ .reg .b32 w; .reg .pred p;\n and.b32 w, $1, 0xffff;\n setp.eq.u32 p, w, 0x8000;\n"
                      " selp.b32 $0, 0, w, p; }", "=r,r", loc, ip, side=False))


@dsl_user_op
def _fence_acq_rel(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.gpu;", "~{memory}", loc, ip)


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.global;", "~{memory}", loc, ip)


@dsl_user_op
def _shfl0(x, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [Int32(x).ir_value(loc=loc, ip=ip)], "shfl.sync.idx.b32 $0, $1, 0, 0x1f, 0xffffffff;",
                      "=r,r", loc, ip))


@dsl_user_op
def _ll_poll(addr, y0, y1, *, loc=None, ip=None):
    """Warp 5's LL poll in one asm loop (the exit is a vote.all, so ptxas sees a uniform branch and the MMA warp's
    tcgen05 operands stay provably uniform): this lane's words 2 l, 2 l + 1 at addr until every lane holds a valid
    word or one it does not need (word index y >= the header's tile count; y0 / y1 < 0: always needed, > 64: never).
    Bounded: trap after SPIN_NS."""
    res = _asm(llvm.StructType.get_literal([T.i32(), T.i32()]),
               [Int64(addr).ir_value(loc=loc, ip=ip), Int32(y0).ir_value(loc=loc, ip=ip),
                Int32(y1).ir_value(loc=loc, ip=ip)],
               "{ .reg .pred p, q; .reg .b32 nh, t0, t1;\n"
               "mov.u32 t0, %globaltimer_lo;\n"
               "LLP_${:uid}:\n"
               "ld.relaxed.gpu.global.b32 $0, [$2];\n"
               "ld.relaxed.gpu.global.b32 $1, [$2+4];\n"
               "shfl.sync.idx.b32 nh, $0, 0, 0x1f, 0xffffffff;\n"
               "and.b32 nh, nh, 0x7f;\n"
               "setp.lt.s32 p, $0, 0;\n"
               "setp.ge.s32 q, $3, nh;\n"
               "or.pred p, p, q;\n"
               "setp.ge.s32 q, $4, nh;\n"
               "@!q setp.lt.and.s32 p, $1, 0, p;\n"
               "vote.sync.all.pred p, p, 0xffffffff;\n"
               "@p bra.uni LLD_${:uid};\n"
               "mov.u32 t1, %globaltimer_lo;\n"
               "sub.u32 t1, t1, t0;\n"
               f"setp.gt.u32 q, t1, {SPIN_NS};\n"
               "@q trap;\n"
               "bra.uni LLP_${:uid};\n"
               "LLD_${:uid}:\n"
               "}", "=r,=r,l,r,r,~{memory}", loc, ip)
    return (Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def _tk_poll16(addr, backoff=0, *, loc=None, ip=None):
    """MOEC10 TKE: this lane's 16 staging words at addr (4 x v4, ld.volatile as the front's router CTA) until bit 16
    of every word in the warp is set. One asm loop that exits on vote.all with bra.uni, so ptxas keeps the MMA warp's
    later tcgen05 operands provably uniform (MOEC7). Bounded: trap after SPIN_NS."""
    text = ("{ .reg .pred p, q; .reg .b32 a, t0, t1;\n"
            "mov.u32 t0, %globaltimer_lo;\n"
            "TKP_${:uid}:\n"
            "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$16];\n"
            "ld.volatile.global.v4.b32 {$4, $5, $6, $7}, [$16+16];\n"
            "ld.volatile.global.v4.b32 {$8, $9, $10, $11}, [$16+32];\n"
            "ld.volatile.global.v4.b32 {$12, $13, $14, $15}, [$16+48];\n"
            "and.b32 a, $0, $1;\n" + "".join(f"and.b32 a, a, ${i};\n" for i in range(2, 16)) +
            "and.b32 a, a, 65536;\n"
            "setp.ne.u32 p, a, 0;\n"
            "vote.sync.all.pred p, p, 0xffffffff;\n"
            "@p bra.uni TKD_${:uid};\n"
            "mov.u32 t1, %globaltimer_lo;\n"
            "sub.u32 t1, t1, t0;\n"
            f"setp.gt.u32 q, t1, {SPIN_NS};\n"
            "@q trap;\n" + (f"nanosleep.u32 {backoff};\n" if backoff else "") +
            "bra.uni TKP_${:uid};\n"
            "TKD_${:uid}:\n"
            "}")
    res = _asm(llvm.StructType.get_literal([T.i32()] * 16), [Int64(addr).ir_value(loc=loc, ip=ip)], text,
               ",".join(["=r"] * 16) + ",l,~{memory}", loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(16)]


@dsl_user_op
def _tk_poll16p(addr, gap, *, loc=None, ip=None):
    """D3B1 tkp: _tk_poll16 with two polls in flight, the second set issued `gap` SM clocks after the first, so a landed
    row is seen about half a poll round trip sooner on average (each word still validates on its tag; bitwise).
    Branches stay warp-uniform (vote + bra.uni) as in _tk_poll16."""
    def ld(r):
        return "".join(f"ld.volatile.global.v4.b32 {{{r}{o}, {r}{o + 1}, {r}{o + 2}, {r}{o + 3}}}, [$16+{o * 4}];\n"
                       for o in (0, 4, 8, 12))

    def chk(r, done):
        return (f"and.b32 m, {r}0, {r}1;\n" + "".join(f"and.b32 m, m, {r}{i};\n" for i in range(2, 16)) +
                "and.b32 m, m, 65536;\nsetp.ne.u32 p, m, 0;\nvote.sync.all.pred p, p, 0xffffffff;\n"
                f"@p bra.uni {done}_${{:uid}};\n")
    text = ("{ .reg .pred p, q; .reg .b32 m, t0, t1, c0, c1; .reg .b32 a<16>, b<16>;\n"
            "mov.u32 t0, %globaltimer_lo;\n" + ld("a") +
            "mov.u32 c0, %clock;\n"
            "TPG_${:uid}:\n"
            "mov.u32 c1, %clock;\nsub.u32 c1, c1, c0;\n"
            f"setp.lt.u32 p, c1, {int(gap)};\nvote.sync.any.pred p, p, 0xffffffff;\n"
            "@p bra.uni TPG_${:uid};\n"
            "TPL_${:uid}:\n" + ld("b") + chk("a", "TPA") + ld("a") + chk("b", "TPB") +
            "mov.u32 t1, %globaltimer_lo;\nsub.u32 t1, t1, t0;\n"
            f"setp.gt.u32 q, t1, {SPIN_NS};\n"
            "@q trap;\n"
            "bra.uni TPL_${:uid};\n"
            "TPA_${:uid}:\n" + "".join(f"mov.b32 ${i}, a{i};\n" for i in range(16)) +
            "bra.uni TPE_${:uid};\n"
            "TPB_${:uid}:\n" + "".join(f"mov.b32 ${i}, b{i};\n" for i in range(16)) +
            "TPE_${:uid}:\n"
            "}")
    res = _asm(llvm.StructType.get_literal([T.i32()] * 16), [Int64(addr).ir_value(loc=loc, ip=ip)], text,
               ",".join(["=r"] * 16) + ",l,~{memory}", loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(16)]


@dsl_user_op
def _tk_poll_v(addr, need, *, loc=None, ip=None):
    """MOEC10 TKE: this lane's word at addr (ld.relaxed.gpu) until every lane that needs one (need != 0) holds a
    valid word (bit 31). One asm loop, exit on vote.all with bra.uni. Bounded: trap after SPIN_NS."""
    return Int32(_asm(T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip), Int32(need).ir_value(loc=loc, ip=ip)],
                      "{ .reg .pred p, q; .reg .b32 t0, t1;\n"
                      "mov.u32 t0, %globaltimer_lo;\n"
                      "TKV_${:uid}:\n"
                      "ld.relaxed.gpu.global.b32 $0, [$1];\n"
                      "setp.lt.s32 p, $0, 0;\n"
                      "setp.eq.u32 q, $2, 0;\n"
                      "or.pred p, p, q;\n"
                      "vote.sync.all.pred p, p, 0xffffffff;\n"
                      "@p bra.uni TKW_${:uid};\n"
                      "mov.u32 t1, %globaltimer_lo;\n"
                      "sub.u32 t1, t1, t0;\n"
                      f"setp.gt.u32 q, t1, {SPIN_NS};\n"
                      "@q trap;\n"
                      "bra.uni TKV_${:uid};\n"
                      "TKW_${:uid}:\n"
                      "}", "=r,l,r,~{memory}", loc, ip))


@dsl_user_op
def _tk_poll_va(addr, need, *, loc=None, ip=None):
    """D3B1 tqa: _tk_poll_v with ld.acquire.gpu (the acquire replaces the fence.acq_rel.gpu after the poll)."""
    return Int32(_asm(T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip), Int32(need).ir_value(loc=loc, ip=ip)],
                      "{ .reg .pred p, q; .reg .b32 t0, t1;\n"
                      "mov.u32 t0, %globaltimer_lo;\n"
                      "TKA_${:uid}:\n"
                      "ld.acquire.gpu.global.b32 $0, [$1];\n"
                      "setp.lt.s32 p, $0, 0;\n"
                      "setp.eq.u32 q, $2, 0;\n"
                      "or.pred p, p, q;\n"
                      "vote.sync.all.pred p, p, 0xffffffff;\n"
                      "@p bra.uni TKB_${:uid};\n"
                      "mov.u32 t1, %globaltimer_lo;\n"
                      "sub.u32 t1, t1, t0;\n"
                      f"setp.gt.u32 q, t1, {SPIN_NS};\n"
                      "@q trap;\n"
                      "bra.uni TKA_${:uid};\n"
                      "TKB_${:uid}:\n"
                      "}", "=r,l,r,~{memory}", loc, ip))


@dsl_user_op
def _ld_nc(addr, *, loc=None, ip=None):
    """D3B1 tko: one read-only word (ordered as asm, so it issues before the row poll)."""
    return Int32(_asm(T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip)], "ld.global.nc.b32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def _tk_poll_relp(addr, need3, *, loc=None, ip=None):
    """MOEC17 relp: this lane's flag words at addr, addr + 128 and (need3 != 0) addr + 256 (ld.relaxed.gpu, all three
    per pass) until every one in the warp is valid (bit 31). One asm loop, exit on vote.all with bra.uni. Bounded."""
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(need3).ir_value(loc=loc, ip=ip)],
         "{ .reg .pred p, q, r; .reg .b32 v0, v1, v2, t0, t1;\n"
         "mov.u32 t0, %globaltimer_lo;\n"
         "setp.ne.u32 r, $1, 0;\n"
         "TKR_${:uid}:\n"
         "ld.relaxed.gpu.global.b32 v0, [$0];\n"
         "ld.relaxed.gpu.global.b32 v1, [$0+128];\n"
         "mov.b32 v2, -1;\n"
         "@r ld.relaxed.gpu.global.b32 v2, [$0+256];\n"
         "and.b32 v0, v0, v1;\n"
         "and.b32 v0, v0, v2;\n"
         "setp.lt.s32 p, v0, 0;\n"
         "vote.sync.all.pred p, p, 0xffffffff;\n"
         "@p bra.uni TKS_${:uid};\n"
         "mov.u32 t1, %globaltimer_lo;\n"
         "sub.u32 t1, t1, t0;\n"
         f"setp.gt.u32 q, t1, {SPIN_NS};\n"
         "@q trap;\n"
         "bra.uni TKR_${:uid};\n"
         "TKS_${:uid}:\n"
         "}", "l,r,~{memory}", loc, ip)


@dsl_user_op
def _tk_poll_ge(addr, target, backoff, *, loc=None, ip=None):
    """MOEC10 tkc: the word at addr (ld.relaxed.gpu, every lane the same address) until >= target; vote.all + bra.uni
    exit, nanosleep backoff between polls. Bounded: trap after SPIN_NS."""
    _asm(None, [Int64(addr).ir_value(loc=loc, ip=ip)],
         "{ .reg .pred p, q; .reg .b32 v, t0, t1;\n"
         "mov.u32 t0, %globaltimer_lo;\n"
         "TKG_${:uid}:\n"
         "ld.relaxed.gpu.global.b32 v, [$0];\n"
         f"setp.ge.s32 p, v, {target};\n"
         "vote.sync.all.pred p, p, 0xffffffff;\n"
         "@p bra.uni TKH_${:uid};\n"
         "mov.u32 t1, %globaltimer_lo;\n"
         "sub.u32 t1, t1, t0;\n"
         f"setp.gt.u32 q, t1, {SPIN_NS};\n"
         "@q trap;\n"
         f"nanosleep.u32 {backoff};\n"
         "bra.uni TKG_${:uid};\n"
         "TKH_${:uid}:\n"
         "}", "l,~{memory}", loc, ip)


@dsl_user_op
def _tk_pick(tkm, lid, lane, v, *, loc=None, ip=None):
    """MOEC10 TKE: predicated red.shared.or of v into tkm[lid] when lid is local (unsigned < 128) and lane < 10 (one
    top-k slot per lane); no branch in the warp (the MMA warp runs this)."""
    _asm(None, [Int32(x).ir_value(loc=loc, ip=ip) for x in (tkm, lid, lane, v)],
         "{ .reg .pred q, r; .reg .b32 a;\n setp.lt.u32 q, $1, 128;\n setp.lt.u32 r, $2, 10;\n and.pred q, q, r;\n"
         " shl.b32 a, $1, 2;\n add.u32 a, a, $0;\n @q red.shared.or.b32 [a], $3; }", "r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def _tk_pick_ub(tkm, bm, sel, lane, v, *, loc=None, ip=None):
    """MOEC17 ub: every pick (lane < 10) ORs v into tkm[sel] (512 global experts) and sets bit sel of the 512-bit union
    bitmap bm[16]."""
    _asm(None, [Int32(x).ir_value(loc=loc, ip=ip) for x in (tkm, bm, sel, lane, v)],
         "{ .reg .pred q; .reg .b32 a, w, b, one;\n setp.lt.u32 q, $3, 10;\n shl.b32 a, $2, 2;\n add.u32 a, a, $0;\n"
         " @q red.shared.or.b32 [a], $4;\n shr.u32 w, $2, 5;\n shl.b32 w, w, 2;\n add.u32 w, w, $1;\n"
         " and.b32 b, $2, 31;\n mov.b32 one, 1;\n shl.b32 b, one, b;\n @q red.shared.or.b32 [w], b; }",
         "r,r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def _lsb(x, *, loc=None, ip=None):
    """Index of the lowest set bit of x (x != 0)."""
    return Int32(_asm(T.i32(), [Int32(x).ir_value(loc=loc, ip=ip)],
                      "{ .reg .b32 n, t;\n neg.s32 n, $1;\n and.b32 t, $1, n;\n bfind.u32 $0, t; }", "=r,r", loc, ip,
                      side=False))


@dsl_user_op
def _gdc_wait_asm(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", loc, ip)


@dsl_user_op
def _cp_async16(dst, src, *, loc=None, ip=None):
    _asm(None, [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
         "cp.async.cg.shared.global [$0], [$1], 16;", "r,l,~{memory}", loc, ip)


@dsl_user_op
def _cp_async_wait_all(*, loc=None, ip=None):
    _asm(None, [], "cp.async.wait_all;", "~{memory}", loc, ip)


@dsl_user_op
def _fence_proxy_async_smem(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}", loc, ip)


def _hs_ptx() -> str:
    """MOEC19 hs: the up' tile's 20 K16 UMMAs (kind::f16, M128 N8, K order as the served HC up' fold) and the commit;
    one elected thread. A / B no-swizzle K-major: A [kc][128 rows][16 B] (LBO 2048, SBO 128), B [kc][8 rows][16 B]
    (LBO 128). Operands: A smem, B smem, accumulator TMEM, instruction descriptor, commit mbarrier."""
    ab = d3.desc_bits(2048, 128, d3.SW_NONE)
    bb = d3.desc_bits(128, 128, d3.SW_NONE)
    t = ["{ .reg .pred e, p, q; .reg .b32 l; .reg .b64 dA, dB, da, db;",
         "elect.sync l|e, 0xffffffff; setp.ne.b32 p, $3, $3; setp.eq.b32 q, $3, $3;",
         "cvt.u64.u32 dA, $0; shr.u64 dA, dA, 4; cvt.u64.u32 dB, $1; shr.u64 dB, dB, 4;"]
    for kb in range(HS_K // 16):
        t.append(f"add.s64 da, dA, {ab + kb * 4096 // 16}; add.s64 db, dB, {bb + kb * 256 // 16};"
                 f" @e tcgen05.mma.cta_group::1.kind::f16 [$2], da, db, $3, {'p' if kb == 0 else 'q'};")
    t.append("@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$4]; }")
    return " ".join(t)


_HS_PTX = _hs_ptx()


def _sx_ptx() -> str:
    """MOER1 SX: 40 K16 UMMAs (kind::f16, M128 N16, K order) and the commit; one elected thread. No-swizzle K-major:
    A [kc][128 rows][16 B] (LBO 2048, SBO 128), B [kc][16 rows][16 B] (LBO 256, SBO 128); start addresses masked to 14
    bits (MOEC19 d31c51f0). Operands: A smem, B smem, accumulator TMEM, instruction descriptor, commit mbarrier."""
    ab = d3.desc_bits(2048, 128, d3.SW_NONE)
    bb = d3.desc_bits(256, 128, d3.SW_NONE)
    t = ["{ .reg .pred e, p, q; .reg .b32 l; .reg .b64 dA, dB, da, db;",
         "elect.sync l|e, 0xffffffff; setp.ne.b32 p, $3, $3; setp.eq.b32 q, $3, $3;",
         "cvt.u64.u32 dA, $0; shr.u64 dA, dA, 4; and.b64 dA, dA, 16383;",
         "cvt.u64.u32 dB, $1; shr.u64 dB, dB, 4; and.b64 dB, dB, 16383;"]
    for kb in range(SX_KQ // 16):
        t.append(f"add.s64 da, dA, {ab + kb * 4096 // 16}; add.s64 db, dB, {bb + kb * 512 // 16};"
                 f" @e tcgen05.mma.cta_group::1.kind::f16 [$2], da, db, $3, {'p' if kb == 0 else 'q'};")
    t.append("@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$4]; }")
    return " ".join(t)


_SX_PTX = _sx_ptx()


@dsl_user_op
def _sx_issue(a, b, acc, idesc, bar, *, loc=None, ip=None):
    _asm(None, [Int32(v).ir_value(loc=loc, ip=ip) for v in (a, b, acc, idesc, bar)], _SX_PTX, "r,r,r,r,r,~{memory}",
         loc, ip)


@dsl_user_op
def _hs_issue(a, b, acc, idesc, bar, *, loc=None, ip=None):
    _asm(None, [Int32(v).ir_value(loc=loc, ip=ip) for v in (a, b, acc, idesc, bar)], _HS_PTX, "r,r,r,r,r,~{memory}",
         loc, ip)


def _hs_sig(v):
    return cute_math.rcp(cute_math.exp(v * -1.0) + 1.0)   # hcpf_splitk._sigmoid_f32 (the served gate epilogue)

NPC = NPT // EPI_WARPS        # CTAs holding the shared gate_up pairs (40)
TILE = 8                      # the front's tile (trtllm-gen t128x8: one tile per present local expert at M <= 8)
OPTS = ("tmpf", "w2mid", "xu")
XOPTS = ("pl", "np", "ph", "pq", "ll", "llw", "wu",
         "pub", "tk", "tkb", "tkc", "tq", "tr", "g1", "vp", "vs", "shd", "shw", "sbo", "tkw", "ub", "relp", "pdl",
         "hs", "sx", "tko", "tqa", "tkp", "tkp2", "rb", "pe")   # ll: MOEC7 2a-LL hand-off (poll the front's LL words, PDL wait
                              # at exit; implies wu); rig probes: llw = ll + the entry PDL wait kept, wu = warp-uniform
                              # role index without ll; pl: pairs after this CTA's FC1 epilogues; np: no shared expert (timing probe);
                              # ph: pairs on the last NPC CTAs; pq: one pair per CTA (0..159), K split over its 4
                              # epilogue warps (a warp's dot chain is ~4x shorter; partials summed in smem);
                              # pub: MOEC8 F form (see the module docstring); tk: MOEC10 TKE (top-k in the engine,
                              # see _front_tables_tk; needs ll, M == 4)
RING_MAXR = 8                 # hcpf_finred ring: rows per source
M12OPTS = ("pg", "sfh", "sf4", "sfb", "sbx", "sbxn", "s2a", "fs", "fsw", "fsn", "ps", "sb4", "sbr", "k128",  # MOEC12 rig opts handled by q38fce_tep.FceTep (pass through to it)
           "xsd", "xpb",      # MOEC12 timing probes (outputs not valid): xsd = no shared down at all (no S spin, act
                              # load, dot or store); xpb = shared down computed, its stores skipped
           "xnx", "xnc",      # xnx = pair CTAs skip the x bulk copy (stale smem x); xnc = pairs skip the gate_up dot
           "xg")              # xg (bitwise): pair warps read their x chunks with ld.global.cg (no bulk copy into smem)
KQ = H * 2 // 16 // EPI_WARPS  # 16 B chunks of a pair row per warp in pq (80)
QPL = (KQ + 31) // 32         # chunk slots per lane in pq (3)
BDL_LATE = 66                 # MOEC20 bdl point 4: the last 66 blocks (they enter after the front's 66 CTAs leave)
SHD = 12                      # MOEC14 shd: CTAs holding the shared gate_up pairs (routed jobs on SHD .. G - 1: 200 at G 212)
SHD_P = -(-NPT // SHD)        # pairs per shd CTA, at most (14)


class FceFront(fe.FceTep):
    """Engine E4 behind the served front. maxt: the front's table capacity (cta -> expert / limit entries)."""

    def __init__(self, grid, M, maxt, ts=False, opts=OPTS, bdl=None):
        super().__init__(grid, 232448, M, nb=TILE, ts=ts, opts=[o for o in opts if o not in XOPTS])
        assert NPC * EPI_WARPS == NPT and NPC <= grid and maxt <= NLOC and maxt * TILE <= PMAX_T * TILE
        self.maxt = maxt
        # MOEC18 / MOEC20 body-delay probe (timing only; None = codegen unchanged): bdl = (point, SM clocks). 0: token
        # warps after their logit row is seen, before the top-k (tables later); 1: warp 7 before its first FC1 TMA; 2:
        # FC1 epilogue warps before the first job's LL lines; 3: epilogue warps before the first FC2 unit's pub stores;
        # 4: as 3, only on the last BDL_LATE blocks (the late-entry band); 5: thread 0 after the final barrier (exit)
        self.bdl = tuple(bdl) if bdl is not None else None
        if bdl is not None:
            assert bdl[0] in range(6) and 0 < bdl[1] <= 20000, bdl
        self.bd0, self.bd1, self.bd2, self.bd3, self.bd4, self.bd5 = (
            (bdl[1] if bdl is not None and bdl[0] == p else 0) for p in range(6))
        self.opts = frozenset(opts)
        self.pl = "pl" in self.opts
        self.np = "np" in self.opts
        self.pq = "pq" in self.opts
        self.npc = NPT if self.pq else NPC                  # pair CTAs
        self.p0 = grid - self.npc if "ph" in self.opts else 0   # first pair CTA
        assert self.p0 >= 0
        self.ll = "ll" in self.opts
        self.llw = self.ll and "llw" in self.opts
        self.wu = "wu" in self.opts
        self.xsd = "xsd" in self.opts
        self.xpb = "xpb" in self.opts
        self.xnx = "xnx" in self.opts
        self.xnc = "xnc" in self.opts
        self.xg = "xg" in self.opts
        # LL words: the front's aux area, (maxt + 1) * TILE + 2 maxt + 2 + 64 words past p2t; its quant CTAs
        self.aux_off = ((maxt + 1) * TILE + 2 * maxt + 2 + 64) * 4
        self.nq = -(-(M * (H // 16)) // 640)
        assert not self.ll or (M <= 6 and maxt <= LL_QF - LL_TILE and self.nq <= LL_WORDS - LL_QF)
        # MOEC23 rb (port of release c2de1f07 RB): tiles carry global expert ids (9 bits), pub k nibbles at bit 9
        self.rb = "rb" in self.opts
        # MOEC23 pe: warp 7 issues its first FC1 job right at the tables barrier (inline, before the tables stamp and the
        # warp-role branches), not at _e_produce entry: rb1 put tables -> entry 0.3-0.5 us and entry -> issue 0.58 us
        self.pe = "pe" in self.opts
        self.esh = 9 if self.rb else 7  # LL word: token m's (k + 1) nibble at bit esh + 4 m
        self.pub = "pub" in self.opts
        if self.pub:  # smem: the LL tile words (k of each row) and the pub table
            assert self.ll and not self.np and M <= RING_MAXR
            self.L.kw = self.L.smem
            self.L.pubt = d3._round_up(self.L.kw + NLOC * 4, 8)
            self.L.smem = d3._round_up(self.L.pubt + 5 * 8, 16)
            assert self.L.smem <= 232448, self.L.smem
        # TEP8H vectorized pub (same ring bits): vp = FC2 rows by a 4x4 lane-group transpose, one 8 B store per lane
        # per ring; vs = shared-down values staged in smem, then coalesced 2 B stores (one warp per ring)
        self.vp, self.vs = "vp" in self.opts, "vs" in self.opts
        assert self.pub or not (self.vp or self.vs)
        if self.vs:  # stage [RING_MAXR][16] int32: a CTA's shared-down columns (h1 - h0 <= 16) per row
            assert -(-H // grid) <= 16
            self.L.shst = self.L.smem
            self.L.smem = d3._round_up(self.L.shst + RING_MAXR * 16 * 4, 16)
            assert self.L.smem <= 232448, self.L.smem
        self.kw_off = self.L.kw if self.pub else self.L.vinfo  # _front_tables_ll's kws tensor (unused without pub)
        self.tk = "tk" in self.opts
        # MOEC17 ub (S2 union-front rig for MOETP1 / RB, bitwise vs tk): the token warps OR every pick into a 512-entry
        # mask array and a 512-bit union bitmap; warp 5 popc-scans the 16 bitmap words, walks every set bit (the whole
        # union, as the TP front must) and keeps the union segment of this rank's id range, so the tables equal tk's
        self.ub = "ub" in self.opts or self.rb   # MOEC23: rb uses ub's pick + bitmap, cut by count (_tables_rb)
        self.ntk = 4 * NLOC if self.ub else NLOC
        if self.tk:  # smem: the raw local-expert masks the four token warps OR their picks into
            assert self.ll and not self.llw and M == 4
            self.L.tkm = d3._round_up(self.L.smem, 16)
            self.L.tkt = self.L.tkm + self.ntk * 4   # stamped builds: 8 globaltimer words of the tk phase
            self.L.smem = d3._round_up(self.L.tkt + 8 * 4, 16)
            if self.ub:
                self.L.tkb = self.L.smem
                self.L.smem = d3._round_up(self.L.tkb + 16 * 4, 16)
            assert self.L.smem <= 232448, self.L.smem
        assert self.tk or not self.ub, "ub needs tk"
        assert not self.rb or (self.tk and self.pub), "rb needs tk and pub"
        # MOEC14 shd (bitwise vs pq): the 160 gate_up pairs only on CTAs 0 .. SHD - 1 (pairs bidx NPT / SHD ..), with pq's
        # per-pair arithmetic (4-warp K split, _wsum, warp-order sum); their gate / up rows bulk-copied at entry into the
        # routed operand region (a1 .. b2, unused there), x from the pair x copy; routed jobs on CTAs SHD .. G - 1
        self.shd = "shd" in self.opts
        self.shw = "shw" in self.opts   # shd variant: warps 4-7 of the shd CTAs take the odd pairs after their tables
        assert self.shd or not self.shw
        if self.shd:
            assert self.pq and not (self.pl or self.np or self.xg or self.xnx or self.xnc or "ph" in self.opts)
            self.D = SHD
            self.npc, self.p0 = SHD, 0
            assert self.L.a1 + 2 * SHD_P * H * 2 <= self.L.b2, self.L.b2
            assert SHD_P * 64 * 4 <= EPI_WARPS * 32 * (self.nb + 1) * 4   # per-pair partials in tbuf
            self.L.wbar = d3._round_up(self.L.smem, 8)
            self.L.smem = d3._round_up(self.L.wbar + 8, 16)
            assert self.L.smem <= 232448, self.L.smem
        # rig variants (bitwise; the tagged-word poll still validates): tkb = 200 ns backoff between staging polls;
        # tkc = warp 4 first waits for the front GEMM CTAs' done counter (LL word 2; front opt tkc), then one read
        self.tkb = 200 if "tkb" in self.opts else 0
        # MOEC15 tkw (fob rig mock, needs tq): warps 4-7 wait for warp 0's quant acquire before polling the logits, so
        # top-k / tables start no earlier than x is ready (as in the front-less MoE, where the logits follow HC up')
        self.tkw = "tkw" in self.opts
        assert not self.tkw or "tq" in self.opts, "tkw needs tq"
        # MOEC17 relp (u_mfl reopen rig, needs tq): warp 0 acquires x from HC up's 80 per-CTA flags (aux words
        # RELP_OFF.., pr4 fob rel mode 2) instead of the quant flag; the LL last-CTA clear also zeroes them
        self.relp = "relp" in self.opts
        assert not self.relp or "tq" in self.opts, "relp needs tq"
        # MOEC18 pdl (u_mfl reopen rig, REVIEW2 item 1, needs tq + ll): warp 0 acquires x with griddepcontrol.wait on
        # its main-stream primary (HC up' in the pr4 fob mock, no rel) instead of a flag poll; no producer fence
        self.pdl = "pdl" in self.opts
        assert not self.pdl or ("tq" in self.opts and self.ll and not self.llw and not self.relp), "pdl needs tq + ll"
        # MOEC14 sbo (bitwise, poll timing only): 128 ns backoff in every CTA's shared-down spin on the act-ready counter
        # C_S (212 pollers on the line the 160 pair CTAs' release atomics hit)
        self.sbo = 128 if "sbo" in self.opts else 0
        self.tkc = "tkc" in self.opts
        # MOEC11 (bitwise): tq = warp 0 acquires the quant flag, reads the tag and starts the pair x copy, so the four
        # token warps only poll their rows (warp 5 no longer serializes quant -> row); tr = engine CTA b reads staging
        # replica 1 + b % 7 (front tkr 8; the router keeps replica 0), the last reader clears all 8
        self.tq = "tq" in self.opts
        self.tr = "tr" in self.opts
        assert not (self.tq or self.tr) or (self.tk and not self.tkc)
        # MOEC19 hs (head-span mock, needs tkw + relp; see C_HS): the tsb argument carries the layer's int64 [4] table
        # (permuted up weight [10240, 384], t_pad [8+, 384], y_w [M, 10240], rstd [M, 4]); the tile writes x at x / xrow
        # D3B1 (STRAT6 d3 rung-1 bounds, rig only, bitwise): tko = oracle top-k: the token warps take the router's 10
        # picks per row (global ids in k order) from the tsb slot (int32 [M][10]), loaded before the row poll, so the
        # post-row top-k costs ~0 (bounds any top-k speedup); tqa = warp 0 acquires the quant flag with ld.acquire.gpu
        # instead of relaxed poll + fence.acq_rel.gpu (the fence waits on warp 0's in-flight weight loads)
        self.tko, self.tqa = "tko" in self.opts, "tqa" in self.opts
        # D3B1 tkp / tkp2 (rig, bitwise): the token warps' row poll keeps two polls in flight, offset 360 / 180 SM clocks
        # (r1: the 4 rows of a CTA are seen 0.23 us apart though one producer store writes them all: poll phase)
        self.tkp = 360 if "tkp" in self.opts else (180 if "tkp2" in self.opts else 0)
        assert not self.tkp or (self.tk and not self.tkb), "tkp: tk, no tkb"
        assert not self.tko or (self.tk and M <= 4 and not (self.ts or self.ub or "hs" in self.opts)), "tko: tk, no ts"
        assert not self.tqa or (self.tq and not ("pdl" in self.opts or "relp" in self.opts)), "tqa needs tq (flag)"
        self.hs = "hs" in self.opts
        if self.hs:
            assert self.tkw and self.relp and not (self.ts or self.shd or self.pdl) and M <= 8
            assert self.L.a1 + HS_K // 8 * 2048 <= self.L.sfa1 and HS_K // 8 * 128 <= 4 * fe.SFA_STAGE
            assert 128 * HS_GT * 4 <= fe.A2_BYTES and fe.SF2 + 80 <= HS_COL
            self.L.hsbar = d3._round_up(self.L.smem, 8)
            self.L.smem = d3._round_up(self.L.hsbar + 8, 16)
            assert self.L.smem <= 232448, self.L.smem
        # MOER1 SX (see SX_D): CTAs < SX_D run the shared gate_up tile, routed roles on SX_D .. G - 1; p0 = G puts every
        # pq pair CTA test out of range (no pair rows, no pair x copy), npc stays NPT (the S target: SX_D x SX_P)
        self.sx = "sx" in self.opts
        if self.sx:
            assert self.pq and self.ll and self.tq and M == 4 and not (
                self.shd or self.hs or self.pl or self.np or self.xnc or self.xnx or self.xg or "ph" in self.opts), self.opts
            assert SX_D * SX_P == NPT and SX_D < grid
            self.D = SX_D
            self.p0 = grid
            # A [0, SX_A) inside the routed operand regions (b1 .. b2); B in xs; partials + 2 mbarriers in tbuf
            assert SX_A <= self.L.tbuf and self.L.xs + SX_B <= self.L.acts, (self.L.tbuf, self.L.xs, self.L.acts)
            self.L.sxpt = self.L.tbuf
            self.L.sxbar = self.L.tbuf + 16 * 32 * 4
            assert self.L.sxbar + 16 <= self.L.xs and self.L.sxbar % 8 == 0
            assert fe.SF2 + 80 <= SX_COL and SX_COL + 16 <= TMEM_COLS

    @cute.jit
    def __call__(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
                 x: Int64, wgu: Int64, wd: Int64, p2t: Int64, cte: Int64, ctl: Int64, nct: Int64, xq: Int64,
                 xsf: Int64, act: Int64, sh: Int64, lines: Int64, g2: Int64, ctrl: Int64, tsb: Int64, xrow: Int32,
                 stream: cuda.CUstream):
        self.kernel(tmap13, w13_sf, tmap2, w2_sf, a1, a2, norm, x, wgu, wd, p2t, cte, ctl, nct, xq, xsf, act, sh,
                    lines, g2, ctrl, tsb, xrow).launch(
            grid=[self.G, 1, 1], block=[THREADS, 1, 1], smem=self.L.smem, stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, tmap13: Int64, w13_sf: Int64, tmap2: Int64, w2_sf: Int64, a1: Int64, a2: Int64, norm: Int64,
               x: Int64, wgu: Int64, wd: Int64, p2t: Int64, cte: Int64, ctl: Int64, nct: Int64, xq: Int64,
               xsf: Int64, act: Int64, sh: Int64, lines: Int64, g2: Int64, ctrl: Int64, tsb: Int64, xrow: Int32):
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = self._warp(tidx)
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 0)
                self._tsv(tsb, TS_SLOTS + 14, _smid())
        alloc = cutlass.utils.SmemAllocator()
        smem = alloc.allocate_array(Int32, L.smem // 4, byte_alignment=1024)
        base = smem.toint()
        self._pbase = base
        misc = self._misc(base)
        xbar = sptr(base + L.xbar, Int64, 8)
        xbar_a = base + L.xbar
        if tidx == 0:
            for i in cutlass.range_constexpr(NBAR):
                cnt = 1
                if i == BB2 or i == BB2 + 1:
                    cnt = 2
                cute.arch.mbarrier_init(self._fb(base, i), cnt)
            cute.arch.mbarrier_init(xbar, 1)
            if cutlass.const_expr(self.sfh):
                cute.arch.mbarrier_init(self._bsf(base), 1)
            if cutlass.const_expr(self.shd):
                cute.arch.mbarrier_init(sptr(base + L.wbar, Int64, 8), 1)
            if cutlass.const_expr(self.hs):
                cute.arch.mbarrier_init(sptr(base + L.hsbar, Int64, 8), 1)
                misc[_M_HS] = cute.arch.atomic_add(gptr(ctrl + C_HS * 4), Int32(1), sem="relaxed", scope="gpu")
            if cutlass.const_expr(self.sx):
                if bidx < SX_D:
                    cute.arch.mbarrier_init(sptr(base + L.sxbar, Int64, 8), 1)
                    cute.arch.mbarrier_init(sptr(base + L.sxbar + 8, Int64, 8), 1)
            if cutlass.const_expr(self.fs):
                for g in cutlass.range_constexpr(20):
                    cute.arch.mbarrier_init(self._bg(base, g // 10, g % 10), self.fsc[g % 10])
            cute.arch.mbarrier_init_fence()
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(TMEM_COLS, misc.iterator + d3._M_TMEM)
            cute.arch.relinquish_tmem_alloc_permit()
        # static weights into registers before the PDL wait: pair rows (CTAs < NPC), shared-down rows (every CTA)
        wv = cute.make_rmem_tensor((4, 2 * CPL), Int32)
        dv = cute.make_rmem_tensor((4, 4), Int32)
        for zz in cutlass.range_constexpr(4):
            for kk in cutlass.range_constexpr(4):
                dv[zz, kk] = Int32(0)
        item = (bidx - self.p0) * EPI_WARPS + warp
        if cutlass.const_expr(self.pq):
            item = bidx - self.p0
        if warp < EPI_WARPS:
            if cutlass.const_expr(self.shd):
                pass   # the shd CTAs' pair rows go to smem (below)
            elif cutlass.const_expr(self.pq):
                if bidx >= self.p0 and bidx < self.p0 + self.npc:
                    for i in cutlass.range_constexpr(QPL):
                        cc = lane + 32 * i
                        keep = ((Int32(KQ - 1) - cc) >> 31) ^ Int32(-1)    # all ones for a valid chunk
                        cq = cutlass.min(cc, Int32(KQ - 1)) + KQ * warp
                        qg = ld_global_v4(wgu + Int64(item) * (H * 2) + cq * 16, nc=True)
                        qu = ld_global_v4(wgu + Int64(NPT + item) * (H * 2) + cq * 16, nc=True)
                        for z in cutlass.range_constexpr(4):
                            wv[z, i] = qg[z] & keep
                            wv[z, QPL + i] = qu[z] & keep
            elif bidx >= self.p0 and bidx < self.p0 + NPC:
                for i in cutlass.range_constexpr(CPL):
                    qg = ld_global_v4(wgu + Int64(item) * (H * 2) + (lane + 32 * i) * 16, nc=True)
                    qu = ld_global_v4(wgu + Int64(NPT + item) * (H * 2) + (lane + 32 * i) * 16, nc=True)
                    for z in cutlass.range_constexpr(4):
                        wv[z, i] = qg[z]
                        wv[z, CPL + i] = qu[z]
            h0 = bidx * H // self.G
            h1 = (bidx + 1) * H // self.G
            for i in cutlass.range_constexpr(4):
                hr = h0 + warp + 4 * i
                if hr < h1:
                    if lane < DCH_T:
                        q = ld_global_v4(wd + Int64(hr) * (IS * 2) + lane * 16, nc=True)
                        for z in cutlass.range_constexpr(4):
                            dv[z, i] = q[z]
        if cutlass.const_expr(self.tmpf):
            if tidx == PROD_WARP * 32:
                prefetch_tmap(tmap13)
                prefetch_tmap(tmap2)
        if cutlass.const_expr(self.pub):
            pts = _smem(base + L.pubt, 5, Int64, 8)  # a tensor (not a call) as the store target in the runtime if
            if tidx < 5:  # host-written at setup: safe before any wait
                pts[tidx] = cute.arch.load(gptr(g2 + Int64(tidx) * 8, Int64, 8), Int64)
        if cutlass.const_expr(self.tk):
            tkz = _smem(base + L.tkm, self.ntk)
            if tidx >= 128:
                tkz[tidx - 128] = Int32(0)
                if cutlass.const_expr(self.ub):
                    for i in cutlass.range_constexpr(1, self.ntk // 128):
                        tkz[tidx + (128 * i - 128)] = Int32(0)
                    if tidx < 144:
                        tkbz = _smem(base + L.tkb, 16)
                        tkbz[tidx - 128] = Int32(0)
        _fence_before()
        cute.arch.barrier()
        _fence_after()
        if cutlass.const_expr(self.hs):
            if misc[_M_HS] < Int32(HS_TILES):
                self._hs_tile(x, xrow, tsb, p2t, base, misc[_M_HS])
        if cutlass.const_expr(self.sx):   # static weights (the runner's re-laid gate_up in the wgu slot): before any wait
            if bidx < SX_D and tidx == 0:
                sxa = base + L.sxbar
                cute.arch.mbarrier_arrive_and_expect_tx(sptr(sxa, Int64, 8), SX_A)
                for i in cutlass.range_constexpr(SX_A // 16384):
                    d3.bulk_g2s(base + i * 16384, wgu + Int64(bidx) * SX_A + i * 16384, 16384, sxa)
        if cutlass.const_expr(self.shd):   # static weights: before any wait
            if bidx < SHD and tidx == 0:
                s0 = bidx * NPT // SHD
                cute.arch.mbarrier_arrive_and_expect_tx(sptr(base + L.wbar, Int64, 8), 2 * SHD_P * H * 2)
                d3.bulk_g2s(base + L.a1, wgu + Int64(s0) * (H * 2), SHD_P * H * 2, base + L.wbar)
                d3.bulk_g2s(base + L.a1 + SHD_P * H * 2, wgu + Int64(NPT + s0) * (H * 2), SHD_P * H * 2, base + L.wbar)
        if cutlass.const_expr(not self.ll or self.llw):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 1)
        if cutlass.const_expr(not self.ll):
            if tidx == 0:
                misc[d3._M_TAG] = _ldg(ctrl + d3.C_TAG * 4, sem="relaxed", scope="gpu") + 1
            if cutlass.const_expr(not self.np):
                if bidx >= self.p0 and bidx < self.p0 + self.npc:
                    if tidx == 4 * 32:
                        cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.M * H * 2)
                        for m in cutlass.range_constexpr(self.M):
                            d3.bulk_g2s(base + L.xs + m * (H * 2), x + Int64(xrow) * (2 * m), H * 2, xbar_a)
        cute.arch.barrier()
        if warp < EPI_WARPS:
            if cutlass.const_expr(self.tq):
                if warp == 0:
                    self._tq_quant(p2t, ctrl, x, xrow, base, xbar, xbar_a)
            if cutlass.const_expr(self.sx):
                if bidx < SX_D:
                    self._sx_tile(x, xrow, act, ctrl, base, tsb)
            elif cutlass.const_expr(not self.pl and not self.np):
                self._pairs_f(wv, item, base, act, ctrl, xbar, tsb, x, xrow)
            bar_sync(_TAB_BAR, THREADS)
            tag = misc[d3._M_TAG]
            self._e_epi_f(a1, a2, norm, lines, g2, base, misc[d3._M_NV], tag, dv, wv, item, xbar, act, sh, ctrl, tsb)
        else:
            if cutlass.const_expr(self.tk):
                self._front_tables_tk(p2t, cte, ctl, ctrl, x, xrow, base, xbar, xbar_a, tsb)
                if cutlass.const_expr(self.pe):
                    if warp == PROD_WARP:
                        bq = self._rb()
                        if bq < misc[d3._M_NV] * J1E:
                            self._issue_fc1(bq, tmap13, w13_sf, base, Int32(0))
                            if cutlass.const_expr(self.ts):
                                if lane == 0:
                                    self._ts(tsb, 4)
            elif cutlass.const_expr(self.ll):
                self._front_tables_ll(p2t, ctrl, x, xrow, base, xbar, xbar_a)
            else:
                self._front_tables(p2t, cte, ctl, nct, base)
            if cutlass.const_expr(self.ts):
                if tidx == 128:
                    self._ts(tsb, 2)
            bar_arrive(_TAB_BAR, THREADS)
            nv = misc[d3._M_NV]
            tag = misc[d3._M_TAG]
            if cutlass.const_expr(self.tk):
                if warp == STG_WARP + 1:
                    self._tk_tail(p2t, cte, ctrl, base)
            if warp == MMA_WARP:
                self._e_mma(base, nv, tsb)
            if warp == STG_WARP:
                self._e_stage_x(xq, xsf, base, nv)
            if warp == STG_WARP or warp == STG_WARP + 1:
                self._e_poll(lines, base, nv, tag)
            if warp == PROD_WARP:
                self._e_produce(tmap13, w13_sf, tmap2, w2_sf, ctrl, base, nv, tag, tsb)
            if cutlass.const_expr(self.shw):
                if bidx < SHD:
                    self._wait(xbar, 0)
                    self._pair_d(base, act, bidx, True)
        _fence_before()
        cute.arch.barrier()
        if cutlass.const_expr(self.bd5 > 0):
            if tidx == 0:
                self._bspin(self.bd5)
        if cutlass.const_expr(self.ll):
            if tidx == 0:
                _gdc_wait_asm()   # the front completes before this grid does (the finalize reads its e2p / weights)
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 13)
            if cutlass.const_expr(self.tk):
                tt = _smem(base + L.tkt, 8)
                if tidx == 32:   # tk stamps: quant acquired, poll exit min / max over the 4 token warps, picks, header
                    p0 = cutlass.min(cutlass.min(tt[1], tt[2]), cutlass.min(tt[3], tt[4]))
                    p1 = cutlass.max(cutlass.max(tt[1], tt[2]), cutlass.max(tt[3], tt[4]))
                    self._tsv(tsb, TS_SLOTS + 2, tt[0])
                    self._tsv(tsb, TS_SLOTS + 3, p0)
                    self._tsv(tsb, TS_SLOTS + 5, p1)
                    self._tsv(tsb, TS_SLOTS + 7, tt[5])
                    self._tsv(tsb, TS_SLOTS + 8, tt[6])
                    self._tsv(tsb, TS_SLOTS + 4, tt[7])   # MOEC11: quant poll exit, before the fence
                    self._tsv(tsb, TS_SLOTS + 11, tt[2])  # MOEC11: warp 5's (token 1) row seen
        if warp == MMA_WARP:
            _fence_after()
            cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, misc.iterator + d3._M_TMEM), TMEM_COLS)

    @cute.jit
    def _front_tables(self, p2t, cte, ctl, nct, base):
        """Warps 4-7: the front's tables in one round of independent loads -> vinfo[y] = local expert of tile y,
        mask[e] = tokens routed to e (bit m), misc NV = tiles."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        t4 = tidx - 128
        mask = _smem(base + L.mask, E)
        vinfo = _smem(base + L.vinfo, NLOC)
        misc = self._misc(base)
        tt = cutlass.min(t4, Int32(self.maxt - 1))
        nv = _ldg(nct)
        e = _ldg(cte + Int64(tt) * 4)
        lim = _ldg(ctl + Int64(tt) * 4) - tt * TILE
        pv = [_ldg(p2t + Int64(tt * TILE + k) * 4) for k in range(TILE)]  # p2t is 8 B aligned at 5 rows
        if t4 < nv:
            mk = Int32(0)
            for k in cutlass.range_constexpr(TILE):
                pk = pv[k]
                if Int32(k) < lim:
                    mk = mk | (Int32(1) << pk)
            vinfo[t4] = e
            mask[e] = mk
        if t4 == 0:
            misc[d3._M_NV] = nv
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)

    @cute.jit
    def _front_tables_ll(self, p2t, ctrl, x, xrow, base, xbar, xbar_a):
        """2a-LL, warps 4-7: warp 5 polls the front's 64 LL words (lane l: words 2 l, 2 l + 1; one 256 B request per
        poll), then (acquire) builds vinfo / mask / NV / TAG and starts the pair CTAs' x copy. After the warps-4-7
        barrier this CTA has read every LL word it uses; the last CTA to count itself clears them for the next step."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = self._warp(tidx)
        lane = cute.arch.lane_idx()
        aux = p2t + Int64(self.aux_off)
        if warp == STG_WARP:
            mask = _smem(base + L.mask, E)
            vinfo = _smem(base + L.vinfo, NLOC)
            kws = _smem(base + self.kw_off, NLOC)  # pub: LL tile words; stored only under const_expr(self.pub)
            misc = self._misc(base)
            # tile words y = 2 l - 2, 2 l - 1 (lanes 1-30) are needed only below the header's count; the header / tag
            # (lane 0) and the quant flags (lane 31; the second one only with two quant CTAs) always
            y0 = 2 * lane - 2
            y1 = 2 * lane - 1
            if lane == 0 or lane == 31:
                y0 = Int32(-1000)
                y1 = Int32(-1000)
            if cutlass.const_expr(self.nq < 2):
                if lane == 31:
                    y1 = Int32(1000)
            w0, w1 = _ll_poll(aux + Int64(lane) * 8, y0, y1)
            _fence_acq_rel()
            nv = _shfl0(w0) & Int32(0x7F)
            if lane >= 1 and lane <= 30:
                y0 = 2 * lane - 2
                if y0 < nv:
                    vinfo[y0] = w0 & Int32(0x7F)
                    mask[w0 & Int32(0x7F)] = self._ll_mask(w0)
                    if cutlass.const_expr(self.pub):
                        kws[y0] = w0
                if y0 + 1 < nv:
                    vinfo[y0 + 1] = w1 & Int32(0x7F)
                    mask[w1 & Int32(0x7F)] = self._ll_mask(w1)
                    if cutlass.const_expr(self.pub):
                        kws[y0 + 1] = w1
            if lane == 0:
                misc[d3._M_NV] = nv
                misc[d3._M_TAG] = w1 & Int32(0x7FFFFFFF)
                if cutlass.const_expr(not self.np):
                    if bidx >= self.p0 and bidx < self.p0 + self.npc:
                        _fence_proxy_async_global()   # x (a prior grid's generic writes, acquired above) -> bulk copy
                        if cutlass.const_expr(self.xnx or self.xg):   # xg: the pair warps load x themselves
                            cute.arch.mbarrier_arrive(xbar)
                        else:
                            cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.M * H * 2)
                            for m in cutlass.range_constexpr(self.M):
                                d3.bulk_g2s(base + L.xs + m * (H * 2), x + Int64(xrow) * (2 * m), H * 2, xbar_a)
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
        if warp == STG_WARP + 1:   # warp 6 counts (an L2 round trip off warp 5's x staging; warp 6 next polls FC2 input)
            old = Int32(0)
            if lane == 0:
                old = cute.arch.atomic_add(gptr(ctrl + C_LL * 4), Int32(1), sem="acq_rel", scope="gpu")
            old = _shfl0(old)
            if old == Int32(self.G - 1):
                isl.st_global_v2(aux + Int64(lane) * 8, Int32(0), Int32(0))
                if lane == 0:
                    cute.arch.store(gptr(ctrl + C_LL * 4), Int32(0), sem="relaxed", scope="gpu")

    @cute.jit
    def _front_tables_tk(self, p2t, stage, lstart, ctrl, x, xrow, base, xbar, xbar_a, tsb):
        """MOEC10 TKE, warps 4-7 (token m = warp - 4, M == 4): poll the front's tagged logits (its staging rows, as
        the router CTA does) and run the router's top-k (same keys, bitonic sort, redux rounds, so the same picks and
        k order), OR-ing each local pick (bit m, (k + 1) nibble at 8 + 4 m) into smem; warp 5 then builds vinfo / mask
        / kws / NV the router's tables warp would (tiles in local-expert order). This drops the router -> LL -> engine
        hop off the chain. Warp 5 first acquires the quant flag(s) (x and the previous launch's ctrl tag are visible
        after it). Warp 6, after the tables, waits for the router's LL header (the router has read every staging row
        and stored ids / wts), counts this CTA and the last one clears the staging rows and the LL words, then
        triggers the dependents (finalize reads ids / wts before its wait)."""
        L = self.L
        bidx, _, _ = cute.arch.block_idx()
        warp = self._warp(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        aux = p2t + Int64(self.aux_off)
        misc = self._misc(base)
        tkm = base + L.tkm
        tkt = _smem(base + L.tkt, 8)   # stamped builds only (a tensor, not a call, as the store target)
        tg = Int32(0)
        if cutlass.const_expr(not self.tq):
            if warp == STG_WARP:
                ql = cutlass.min(lane, Int32(self.nq - 1))
                _tk_poll_v(aux + Int64(LL_QF + ql) * 4, ((lane - Int32(self.nq)) >> 31) & Int32(1))
                if cutlass.const_expr(self.ts):
                    if lane == 0:
                        tkt[7] = _gtimer()
                _fence_acq_rel()
                if cutlass.const_expr(self.ts):
                    if lane == 0:
                        tkt[0] = _gtimer()
                tg = _ldg(ctrl + d3.C_TAG * 4, sem="relaxed", scope="gpu")   # consumed after the top-k
                if lane == 0:
                    if cutlass.const_expr(not self.np):
                        if bidx >= self.p0 and bidx < self.p0 + self.npc:
                            _fence_proxy_async_global()
                            cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.M * H * 2)
                            for m in cutlass.range_constexpr(self.M):
                                d3.bulk_g2s(base + L.xs + m * (H * 2), x + Int64(xrow) * (2 * m), H * 2, xbar_a)
        tok = warp - 4
        if cutlass.const_expr(self.tkc):
            if warp == MMA_WARP:
                _tk_poll_ge(aux + Int64(LL_TILE) * 4, 64, 64)
            cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
        row = tok
        if cutlass.const_expr(self.tr):
            row = (Int32(1) + bidx % Int32(TK_REPS - 1)) * Int32(4) + tok
        pk = Int32(0)
        if cutlass.const_expr(self.tko):
            pk = _ld_nc(tsb + Int64(tok * 10 + cutlass.min(lane, Int32(9))) * 4)
        if cutlass.const_expr(self.tkw):
            bar_sync(_QX_BAR, 160)
        if cutlass.const_expr(self.tkp > 0):
            wd = _tk_poll16p(stage + Int64(row * 512 + lane * 16) * 4, self.tkp)
        else:
            wd = _tk_poll16(stage + Int64(row * 512 + lane * 16) * 4, self.tkb)
        if cutlass.const_expr(self.ts):
            if lane == 0:
                tkt[1 + tok] = _gtimer()
        if cutlass.const_expr(self.bd0 > 0):
            self._bspin(self.bd0)
        my_sel = Int32(0)
        if cutlass.const_expr(self.tko):
            my_sel = _sel_eq(lane, Int32(99), wd[0], pk)   # = pk; keeps the row poll's result live
        else:
            keys = cute.make_rmem_tensor((16,), Int32)
            for j in cutlass.range_constexpr(16):
                keys[j] = _key1(wd[j], lane * 16 + j)
            for pi in cutlass.range_constexpr(len(_SORT16)):
                i, jj, imax = _SORT16[pi]
                hi = _max_u32(keys[i], keys[jj])
                lo = _min_u32(keys[i], keys[jj])
                if cutlass.const_expr(imax):
                    keys[i] = hi
                    keys[jj] = lo
                else:
                    keys[i] = lo
                    keys[jj] = hi
            for k in cutlass.range_constexpr(10):
                head = keys[0]
                g = _redux_max_u32(head)
                my_sel = _sel_eq(lane, Int32(k), Int32(65535) - (g & Int32(65535)), my_sel)
                if cutlass.const_expr(k < 9):
                    for j in cutlass.range_constexpr(9):
                        keys[j] = _sel_eq(head, g, keys[j + 1], keys[j])
        if cutlass.const_expr(self.ub):
            _tk_pick_ub(tkm, base + L.tkb, my_sel, lane, (Int32(1) << tok) | ((lane + 1) << (8 + 4 * tok)))
        else:
            _tk_pick(tkm, my_sel - lstart.to(Int32), lane, (Int32(1) << tok) | ((lane + 1) << (8 + 4 * tok)))
        cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)
        if cutlass.const_expr(self.ts):
            if cute.arch.thread_idx()[0] == 128:
                tkt[5] = _gtimer()
        if cutlass.const_expr(self.ub):
            if warp == STG_WARP:
                if cutlass.const_expr(self.rb):
                    self._tables_rb(tkm, base, lstart)
                else:
                    self._tables_ub(tkm, base, lstart)
                if cutlass.const_expr(not self.tq):
                    if lane == 0:
                        misc[d3._M_TAG] = tg + 1
        else:
            if warp == STG_WARP:
                tk = _smem(tkm, NLOC)
                mask = _smem(base + L.mask, E)
                vinfo = _smem(base + L.vinfo, NLOC)
                kws = _smem(base + self.kw_off, NLOC)
                e0 = lane * 4
                mw = [tk[e0 + j] for j in range(4)]
                pc = [cutlass.min(mw[j], Int32(1)) for j in range(4)]   # picks are non-zero, never negative
                tot = pc[0] + pc[1] + pc[2] + pc[3]
                incl = tot
                for d in cutlass.range_constexpr(5):
                    incl = _scan_add(incl, 1 << d)
                y = incl - tot
                for j in cutlass.range_constexpr(4):
                    if mw[j] != Int32(0):
                        vinfo[y] = e0 + j
                        mask[e0 + j] = mw[j] & Int32(0xFF)
                        if cutlass.const_expr(self.pub):
                            kws[y] = (e0 + j) | (((mw[j] >> 8) & Int32(0xFFFFFF)) << 7) | Int32(-(1 << 31))
                    y = y + pc[j]
                if lane == 31:
                    misc[d3._M_NV] = incl
                if cutlass.const_expr(not self.tq):
                    if lane == 0:
                        misc[d3._M_TAG] = tg + 1
        if cutlass.const_expr(self.tq and not self.tkw):
            bar_sync(_QX_BAR, 160)   # warp 0's quant acquire / tag (and warp 5's tables) before any warp 4-7 reads them
        else:
            cute.arch.barrier(barrier_id=_RT_BAR, number_of_threads=128)

    @cute.jit
    def _e_produce(self, tmap13, w13_sf, tmap2, w2_sf, ctrl, base, nv, tag, tsb):
        """FceTep._e_produce (q38fce_tep), except that under pe (MOEC23) the first FC1 job was already issued at the
        tables barrier."""
        bidx = self._rb()   # MOEC14 shd: routed index
        j1n = nv * J1E
        j2n = nv * J2E
        f2 = self._f2(bidx)
        if cutlass.const_expr(self.bd1 > 0):
            self._bspin(self.bd1)
        if cutlass.const_expr(not self.pe):
            if bidx < j1n:
                self._issue_fc1(bidx, tmap13, w13_sf, base, Int32(0))
                if cutlass.const_expr(self.ts):
                    if cute.arch.lane_idx() == 0:
                        self._ts(tsb, 4)
        if cutlass.const_expr(self.w2l < 0):
            if f2 < j2n:
                self._issue_fc2(f2, tmap2, w2_sf, base, Int32(0))
        j = bidx + self.Gr
        while j < j1n:
            self._issue_fc1(j, tmap13, w13_sf, base, Int32(1))
            j += self.Gr
        j = f2 + self.Gr
        while j < j2n:
            self._issue_fc2(j, tmap2, w2_sf, base, Int32(1))
            j += self.Gr
        if cutlass.const_expr(self.ts):
            if cute.arch.lane_idx() == 0:
                self._ts(tsb, 11)
        if cutlass.const_expr(not self.tk):
            cute.arch.griddepcontrol_launch_dependents()
        self._exit(ctrl, tag)
        if cutlass.const_expr(self.w2l >= 0):
            if f2 < j2n:
                if bidx < j1n:
                    self._wait(self._fb(base, fe.BF1 + self.w2l), 0)
                self._issue_fc2(f2, tmap2, w2_sf, base, Int32(0))
        i = Int32(1)
        j = bidx + self.Gr
        while j < j1n:
            self._wait(self._fb(base, BAC1 + i - 1), 0)
            self._issue_fc1(j, tmap13, w13_sf, base, Int32(0))
            i += 1
            j += self.Gr
        i = Int32(1)
        j = f2 + self.Gr
        while j < j2n:
            self._wait(self._fb(base, BAC2 + i - 1), 0)
            self._issue_fc2(j, tmap2, w2_sf, base, Int32(0))
            i += 1
            j += self.Gr

    @cute.jit
    def _tables_ub(self, tkm, base, lstart):
        """MOEC17 ub, warp 5: union tables from the 512-bit bitmap. Lanes 0-15 own one bitmap word each: popc, warp
        scan (union position of the word's first expert), then each lane walks all its set bits in id order. The
        union members of this rank's id range [lstart, lstart + 128) are a contiguous segment [lo, hi) of the union,
        so slot y - lo, the mask and the pub word equal tk's (bitwise tables). RB would cut the segment by count
        instead (lo = r U / 4) and TP keeps every member; both walk the same bits."""
        L = self.L
        lane = cute.arch.lane_idx()
        ls = lstart.to(Int32)
        tk = _smem(tkm, self.ntk)
        bmt = _smem(base + L.tkb, 16)
        mask = _smem(base + L.mask, E)
        vinfo = _smem(base + L.vinfo, NLOC)
        kws = _smem(base + self.kw_off, NLOC)
        misc = self._misc(base)
        wv = bmt[lane & Int32(15)]
        wv = _sel_lt(lane, Int32(16), wv, Int32(0))
        c = _popc(wv)
        incl = c
        for d in cutlass.range_constexpr(5):
            incl = _scan_add(incl, 1 << d)
        y = incl - c
        w0 = ls >> 5
        lo = cute.arch.shuffle_sync(y, w0)
        hi = cute.arch.shuffle_sync(incl, w0 + Int32(3))
        n = hi - lo
        while wv != Int32(0):
            b = _lsb(wv)
            el = lane * 32 + b - ls
            if _sel_lt(y - lo, n, Int32(1), Int32(0)) != Int32(0):
                s = y - lo
                mw = tk[lane * 32 + b]
                vinfo[s] = el
                mask[el] = mw & Int32(0xFF)
                if cutlass.const_expr(self.pub):
                    kws[s] = el | (((mw >> 8) & Int32(0xFFFFFF)) << 7) | Int32(-(1 << 31))
            wv = wv & (wv - Int32(1))
            y = y + Int32(1)
        if lane == 0:
            misc[d3._M_NV] = n

    @cute.jit
    def _tables_rb(self, tkm, base, rk):
        """MOEC23 rb (release c2de1f07 RB), warp 5: this rank's tables from the 512-bit union bitmap: union positions
        [rk U / 4, (rk + 1) U / 4), tile s = position - lo, global expert id (lstart slot = rank index)."""
        L = self.L
        lane = cute.arch.lane_idx()
        tk = _smem(tkm, E)
        bmt = _smem(base + L.tkb, 16)
        mask = _smem(base + L.mask, E)
        vinfo = _smem(base + L.vinfo, NLOC)
        kws = _smem(base + self.kw_off, NLOC)
        misc = self._misc(base)
        wv = bmt[lane & Int32(15)]
        wv = _sel_lt(lane, Int32(16), wv, Int32(0))
        c = _popc(wv)
        incl = c
        for d in cutlass.range_constexpr(5):
            incl = _scan_add(incl, 1 << d)
        y = incl - c
        u = cute.arch.shuffle_sync(incl, Int32(31))
        r = rk.to(Int32)
        lo = (r * u) >> 2
        n = (((r + Int32(1)) * u) >> 2) - lo
        while wv != Int32(0):
            b = _lsb(wv)
            if _sel_lt(y - lo, n, Int32(1), Int32(0)) != Int32(0):
                s = y - lo
                el = lane * 32 + b
                mw = tk[el]
                vinfo[s] = el
                mask[el] = mw & Int32(0xFF)
                kws[s] = el | (((mw >> 8) & Int32(0xFFFF)) << 9) | Int32(-(1 << 31))
            wv = wv & (wv - Int32(1))
            y = y + Int32(1)
        if lane == 0:
            misc[d3._M_NV] = n

    @cute.jit
    def _tq_quant(self, p2t, ctrl, x, xrow, base, xbar, xbar_a):
        """MOEC11 tq, warp 0: acquire the quant flag(s) (x and the previous launch's ctrl tag are visible after it), read
        the tag into misc, start the pair CTAs' x copy, then release warps 4-7 (_QX_BAR)."""
        L = self.L
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        aux = p2t + Int64(self.aux_off)
        misc = self._misc(base)
        tkt = _smem(base + L.tkt, 8)
        if cutlass.const_expr(self.pdl):
            _gdc_wait_asm()   # grid completion of the primary: its stores are visible, no fence needed
        elif cutlass.const_expr(self.relp):
            _tk_poll_relp(aux + Int64(RELP_OFF + lane) * 4, ((lane - Int32(RELP_N - 64)) >> 31) & Int32(1))
        elif cutlass.const_expr(self.tqa):
            ql = cutlass.min(lane, Int32(self.nq - 1))
            _tk_poll_va(aux + Int64(LL_QF + ql) * 4, ((lane - Int32(self.nq)) >> 31) & Int32(1))
        else:
            ql = cutlass.min(lane, Int32(self.nq - 1))
            _tk_poll_v(aux + Int64(LL_QF + ql) * 4, ((lane - Int32(self.nq)) >> 31) & Int32(1))
        if cutlass.const_expr(self.ts):
            if lane == 0:
                tkt[7] = _gtimer()
        if cutlass.const_expr(not self.pdl and not self.tqa):
            _fence_acq_rel()
        if cutlass.const_expr(self.ts):
            if lane == 0:
                tkt[0] = _gtimer()
        tg = _ldg(ctrl + d3.C_TAG * 4, sem="relaxed", scope="gpu")
        if lane == 0:
            misc[d3._M_TAG] = tg + 1
            if cutlass.const_expr(not self.np):
                if bidx >= self.p0 and bidx < self.p0 + self.npc:
                    _fence_proxy_async_global()
                    cute.arch.mbarrier_arrive_and_expect_tx(xbar, self.M * H * 2)
                    for m in cutlass.range_constexpr(self.M):
                        d3.bulk_g2s(base + L.xs + m * (H * 2), x + Int64(xrow) * (2 * m), H * 2, xbar_a)
        bar_arrive(_QX_BAR, 160)

    @cute.jit
    def _hs_tile(self, x, xrow, tsb, p2t, base, t):
        """MOEC19 hs, all 256 threads of a CTA that claimed tile t: the served HC up' fold's tile (split 1) in place.
        A (static weight rows) cp.async before the grid wait; after it B (t_pad), y_w, rstd; 20 UMMAs into TMEM columns
        HS_COL..; warps 0-3 load them, sigmoid (the served expression), gate tile to smem (the a2 region); thread
        m * 32 + j: x[m, 32 t + j] = bf16(0.25 * sum_g sig[4 j + g, m] * (fp32(y_w[m, 2560 g + 32 t + j]) * rstd[m, g])),
        the served gate epilogue's order; then relp flag t (st.release.gpu, as HC up' rel mode 2)."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = self._warp(tidx)
        lane = cute.arch.lane_idx()
        misc = self._misc(base)
        upp = _ldg(tsb, Int64)
        tpad = _ldg(tsb + Int64(8), Int64)
        yw = _ldg(tsb + Int64(16), Int64)
        rstd = _ldg(tsb + Int64(24), Int64)
        nkc = HS_K // 8
        for i in cutlass.range_constexpr(128 * nkc // THREADS):
            c = tidx + THREADS * i
            r = c // nkc
            kc = c - r * nkc
            _cp_async16(base + L.a1 + kc * 2048 + r * 16, upp + (Int64(t * 128 + r) * HS_KP + Int64(kc * 8)) * 2)
        _gdc_wait_asm()   # HC down' (this grid's PDL primary) wrote t_pad and rstd
        for i in cutlass.range_constexpr((8 * nkc + THREADS - 1) // THREADS):
            c = tidx + THREADS * i
            if c < 8 * nkc:
                r = c // nkc
                kc = c - r * nkc
                _cp_async16(base + L.sfa1 + kc * 128 + r * 16, tpad + (Int64(r) * HS_KP + Int64(kc * 8)) * 2)
        m = tidx // 32
        jg = t * 32 + lane
        xv = cute.make_rmem_tensor((4,), Float32)
        for g in cutlass.range_constexpr(4):
            xv[g] = Float32(1.0)
        if tidx < 32 * self.M:
            ywt = cute.make_tensor(gptr(yw, cutlass.BFloat16, 2), cute.make_layout(self.M * HS_ROW))
            rst = cute.make_tensor(gptr(rstd, Float32, 4), cute.make_layout(self.M * 4))
            for g in cutlass.range_constexpr(4):
                xg = ywt[m * HS_ROW + g * H + jg].to(Float32)
                xv[g] = xg * rst[m * 4 + g]
        _cp_async_wait_all()
        _fence_proxy_async_smem()
        cute.arch.barrier()
        hbar = sptr(base + L.hsbar, Int64, 8)
        if warp == MMA_WARP:
            _fence_after()
            _hs_issue(base + L.a1, base + L.sfa1, misc[d3._M_TMEM] + HS_COL, Int32(HS_IDESC), base + L.hsbar)
        gt = _smem(base + L.a2, 128 * HS_GT, Float32)
        if warp < EPI_WARPS:
            t0 = d3._gtimer()
            while Int32(cute.arch.mbarrier_try_wait(hbar, 0)) == 0:
                if d3._gtimer() - t0 > Int32(SPIN_NS):
                    _trap()
            _fence_after()
            vv = d3.ld_acc(misc[d3._M_TMEM] + ((warp * 32) << 16) + HS_COL, 8)
            ra = cute.make_rmem_tensor((8,), Float32)
            for n in cutlass.range_constexpr(8):
                ra[n] = d3.as_f32(vv[n])
            rs = cute.make_rmem_tensor((8,), Float32)
            rs.store(_hs_sig(ra.load()))
            for n in cutlass.range_constexpr(8):
                gt[(warp * 32 + lane) * HS_GT + n] = rs[n]
        _fence_before()
        cute.arch.barrier()
        if tidx < 32 * self.M:
            gated = Float32(0.0)
            for g in cutlass.range_constexpr(4):
                sig = gt[(lane * 4 + g) * HS_GT + m]
                gated = gated + sig * xv[g]
            xo = cute.make_tensor(gptr(x, cutlass.BFloat16, 2), cute.make_layout(self.M * H * 8))
            xo[m * xrow + jg] = (gated * 0.25).to(cutlass.BFloat16)
        _fence_proxy_async_smem()   # the gate tile's generic accesses before the a2 region's later TMA writes
        cute.arch.barrier()
        if tidx == 0:
            aux = p2t + Int64(self.aux_off)
            cute.arch.store(gptr(aux + Int64(RELP_OFF + t) * 4), Int32(-(1 << 31)), sem="release", scope="gpu")

    @cute.jit
    def _sx_wait(self, bar, ctrl, code):
        """Bounded mbarrier wait (phase 0) for the sx tile; on timeout ctrl[C_ERR] = code (GPU coredump), then trap."""
        t0 = _gtimer()
        while Int32(cute.arch.mbarrier_try_wait(bar, 0)) == 0:
            if _gtimer() - t0 > Int32(SPIN_NS):
                cute.arch.store(gptr(ctrl + C_ERR * 4), Int32(code), sem="relaxed", scope="gpu")
                _trap()

    @cute.jit
    def _sx_tile(self, x, xrow, act, ctrl, base, tsb):
        """MOER1 SX, warps 0-3 of CTA c < SX_D, after warp 0's quant acquire (_tq_quant: x is visible): x into B
        ([kc][4 q + n][16 B], cp.async), A slab landed (pre-wait bulk copies), 40 UMMAs into TMEM columns SX_COL..;
        warp q takes its lanes' block-diagonal columns 4 q .. 4 q + 3 (quarter q's partials of rows 32 q + r) into smem;
        64 threads sum the quarters in K order, round g / u to bf16 and store act[n, 16 c + p] = bf16(silu(g) u) (the
        pq epilogue's recipe); then one release of SX_P on the act-ready counter C_S (served target NPT per launch)."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = self._warp(tidx)
        lane = cute.arch.lane_idx()
        misc = self._misc(base)
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)   # after warp 0's acquire
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 5)   # sx: x ready (the routed fc1_first_data column; D CTAs run no job)
        nch = 4 * SX_KQ // 8      # 16 B chunks per token row (320)
        for i in cutlass.range_constexpr(self.M * nch // (EPI_WARPS * 32)):
            c = tidx + EPI_WARPS * 32 * i
            n = c // nch
            rem = c - n * nch     # = 80 q + kc: the chunk's offset in the row is rem * 16 B
            q = rem // (SX_KQ // 8)
            kc = rem - q * (SX_KQ // 8)
            _cp_async16(base + L.xs + kc * 256 + (q * 4 + n) * 16, x + Int64(xrow) * (2 * n) + Int64(rem * 16))
        _cp_async_wait_all()
        _fence_proxy_async_smem()
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        tm = misc[d3._M_TMEM]
        if warp == 0:
            self._sx_wait(sptr(base + L.sxbar, Int64, 8), ctrl, SX_ERR_A)
            if cutlass.const_expr(self.ts):
                if lane == 0:
                    self._ts(tsb, 4)   # sx: A slab landed (seen after x; the first_tma column)
            _fence_after()
            _sx_issue(base, base + L.xs, tm + SX_COL, Int32(SX_IDESC), base + L.sxbar + 8)
        self._sx_wait(sptr(base + L.sxbar + 8, Int64, 8), ctrl, SX_ERR_M)
        _fence_after()
        vv = d3.ld_acc(tm + ((warp * 32) << 16) + SX_COL, 16)
        pt = _smem(base + L.sxpt, 16 * 32, Float32)
        for n in cutlass.range_constexpr(4):
            v = vv[n]
            for qq in cutlass.range_constexpr(1, 4):
                v = sel_eq(warp, Int32(qq), vv[4 * qq + n], v)
            pt[(warp * 4 + n) * 32 + lane] = d3.as_f32(v)
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 6)   # sx: UMMA done (the fc1_acc column)
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        if tidx < self.M * SX_P:
            n = tidx // SX_P
            p = tidx - n * SX_P
            g = isl.add_rn(isl.add_rn(isl.add_rn(pt[n * 32 + p], pt[(4 + n) * 32 + p]), pt[(8 + n) * 32 + p]),
                           pt[(12 + n) * 32 + p])
            u = isl.add_rn(isl.add_rn(isl.add_rn(pt[n * 32 + SX_P + p], pt[(4 + n) * 32 + SX_P + p]),
                                      pt[(8 + n) * 32 + SX_P + p]), pt[(12 + n) * 32 + SX_P + p])
            gb = isl.as_f32(d3.bf16_bits_from_f32(g) << 16)
            ub = isl.as_f32(d3.bf16_bits_from_f32(u) << 16)
            isl.st_global_u16(act + (Int64(n) * IS + bidx * SX_P + p) * 2, d3.bf16_bits_from_f32(isl.silu_mul(gb, ub)))
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 7)   # sx: act stored (the last_ll_store column)
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        if tidx == 0:
            cute.arch.atomic_add(gptr(ctrl + C_S * 4), Int32(SX_P), sem="release", scope="gpu")
            if cutlass.const_expr(self.ts):
                self._ts(tsb, 9)   # S release (as the pairs' pairs_done)

    @cute.jit
    def _tk_tail(self, p2t, stage, ctrl, base):
        """MOEC10 TKE, warp 6 after the tables: the router's LL header, then count / last-CTA clear, then trigger."""
        lane = cute.arch.lane_idx()
        aux = p2t + Int64(self.aux_off)
        tkt = _smem(base + self.L.tkt, 8)
        _tk_poll_v(aux, Int32(1))
        _fence_acq_rel()
        if cutlass.const_expr(self.ts):
            if lane == 0:
                tkt[6] = _gtimer()
        old = Int32(0)
        if lane == 0:
            old = cute.arch.atomic_add(gptr(ctrl + C_LL * 4), Int32(1), sem="acq_rel", scope="gpu")
        old = _shfl0(old)
        if old == Int32(self.G - 1):
            isl.st_global_v2(aux + Int64(lane) * 8, Int32(0), Int32(0))
            z = Int32(0)
            if cutlass.const_expr(self.relp):
                for i in cutlass.range_constexpr(3):
                    if lane + Int32(32 * i) < Int32(RELP_N):
                        cute.arch.store(gptr(aux + Int64(RELP_OFF + 32 * i + lane) * 4), z, sem="relaxed", scope="gpu")
            if cutlass.const_expr(self.hs):
                if lane == 0:
                    cute.arch.store(gptr(ctrl + C_HS * 4), z, sem="relaxed", scope="gpu")
            nrow = (TK_REPS if self.tr else 1) * self.M
            for i in cutlass.range_constexpr(nrow * 512 // 128):
                _st_v4(stage + Int64(i * 128 + lane * 4) * 4, z, z, z, z)
            if lane == 0:
                cute.arch.store(gptr(ctrl + C_LL * 4), Int32(0), sem="relaxed", scope="gpu")
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _warp(self, tidx):
        """Warp index; under ll / wu marked warp-uniform (shfl from lane 0), so ptxas treats the role branches as
        uniform and keeps the tcgen05 operands in uniform registers (without it, extra code in the warps 4-7 paths
        tipped ptxas into an ELECT / VOTEU waterfall around every tcgen05 at M = 5: +3.6 us/layer in the rig)."""
        w = tidx // 32
        if cutlass.const_expr(self.ll or self.wu):
            w = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        return w

    @cute.jit
    def _ll_mask(self, w):
        """Token mask of an LL tile word: bit m set when token m's (k + 1) nibble is non-zero."""
        mk = Int32(0)
        for m in cutlass.range_constexpr(self.M):
            if ((w >> (7 + 4 * m)) & Int32(0xF)) != Int32(0):
                mk = mk | Int32(1 << m)
        return mk

    @cute.jit
    def _pairs_f(self, wv, item, base, act, ctrl, xbar, tsb, x=None, xrow=None):
        """Warps 0-3 of CTAs < NPC: one shared gate_up pair per warp (x from this CTA's bulk copy), then count S."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if bidx >= self.p0 and bidx < self.p0 + self.npc:
            self._wait(xbar, 0)
            if cutlass.const_expr(self.ts):
                if tidx == 0:
                    self._tsv(tsb, TS_SLOTS + 0, fe._gtimer())     # x ready (overwrites the entry clock)
            if cutlass.const_expr(self.xnc):
                pass
            elif cutlass.const_expr(self.shd):
                self._pair_d(base, act, bidx)
            elif cutlass.const_expr(self.pq):
                self._pair_q(wv, item, base, act, x, xrow)
            else:
                self._pair(wv, item, base, act)
            if cutlass.const_expr(self.ts):
                if tidx == 0:
                    self._tsv(tsb, TS_SLOTS + 1, fe._gtimer())     # warp 0's pair done (overwrites the wait clock)
            cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
            if tidx == 0:
                cute.arch.atomic_add(gptr(ctrl + C_S * 4), Int32(1), sem="release", scope="gpu")
                if cutlass.const_expr(self.ts):
                    self._ts(tsb, 9)

    @cute.jit
    def _pair_q(self, wv, j, base, act, x=None, xrow=None):
        """pq: warp q's quarter of gate row j and up row IS + j (chunks KQ q ..) for all rows -> fp32 partials in smem
        (the acts region, free until this CTA's shared down); warp 0 sums the 4 in warp order and stores
        act[m, j] = bf16(silu(bf16 g) * bf16 u)."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = self._warp(tidx)
        lane = cute.arch.lane_idx()
        ag = [Float32(0.0)] * self.M
        au = [Float32(0.0)] * self.M
        xr = cute.make_rmem_tensor((QPL * self.M, 4), Int32)
        if cutlass.const_expr(self.xg):   # every x chunk of this lane in flight at once (L2: written by a prior grid)
            for i in cutlass.range_constexpr(QPL):
                cq = cutlass.min(lane + 32 * i, Int32(KQ - 1)) + KQ * warp
                for m in cutlass.range_constexpr(self.M):
                    q = ld_global_v4(x + Int64(xrow) * (2 * m) + cq * 16)
                    for z in cutlass.range_constexpr(4):
                        xr[i * self.M + m, z] = q[z]
        for i in cutlass.range_constexpr(QPL):
            cq = cutlass.min(lane + 32 * i, Int32(KQ - 1)) + KQ * warp
            for m in cutlass.range_constexpr(self.M):
                if cutlass.const_expr(self.xg):
                    xv = [xr[i * self.M + m, z] for z in range(4)]
                else:
                    xv = isl.ld_shared_v4(base + L.xs + m * (H * 2) + cq * 16)
                for z in cutlass.range_constexpr(4):
                    wg = wv[z, i]
                    wu = wv[z, QPL + i]
                    xl = isl.lo_f(xv[z])
                    xh = isl.hi_f(xv[z])
                    ag[m] = isl.fma_f32(isl.lo_f(wg), xl, ag[m])
                    ag[m] = isl.fma_f32(isl.hi_f(wg), xh, ag[m])
                    au[m] = isl.fma_f32(isl.lo_f(wu), xl, au[m])
                    au[m] = isl.fma_f32(isl.hi_f(wu), xh, au[m])
        sel_g = Int32(0)
        sel_u = Int32(0)
        for m in cutlass.range_constexpr(self.M):
            sel_g = isl.sel_eq(lane, Int32(m), isl.f32_bits(self._wsum(ag[m])), sel_g)
            sel_u = isl.sel_eq(lane, Int32(m), isl.f32_bits(self._wsum(au[m])), sel_u)
        pt = _smem(base + L.acts, 2 * EPI_WARPS * 8, Float32)
        if lane < self.M:
            pt[(2 * warp) * 8 + lane] = isl.as_f32(sel_g)
            pt[(2 * warp + 1) * 8 + lane] = isl.as_f32(sel_u)
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        if warp == 0:
            if lane < self.M:
                g = isl.add_rn(isl.add_rn(isl.add_rn(pt[lane], pt[16 + lane]), pt[32 + lane]), pt[48 + lane])
                u = isl.add_rn(isl.add_rn(isl.add_rn(pt[8 + lane], pt[24 + lane]), pt[40 + lane]), pt[56 + lane])
                gb = isl.as_f32(d3.bf16_bits_from_f32(g) << 16)
                ub = isl.as_f32(d3.bf16_bits_from_f32(u) << 16)
                isl.st_global_u16(act + (Int64(lane) * IS + j) * 2, d3.bf16_bits_from_f32(isl.silu_mul(gb, ub)))

    @cute.jit
    def _pair_d(self, base, act, bidx, hi=False):
        """shd, CTA bidx < SHD: pairs j = s + p (s = bidx NPT / SHD, p < n) with _pair_q's arithmetic (warp q: K quarter
        q, lane chunks lane + 32 i, the clamped chunk's weights masked to 0, _wsum, warp-order sum); x in registers from
        the pair x copy, gate / up rows from the smem stage (wbar), partials per pair in tbuf. All SHD_P slots are
        computed (unrolled; a 13-pair CTA's 14th is the next CTA's first row, never stored). shw: warps 0-3 take the
        even slots and warps 4-7 (hi) the odd ones; warps 0-3 then sum and store every pair."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        warp = self._warp(tidx)
        lane = cute.arch.lane_idx()
        wq = warp
        if cutlass.const_expr(hi):
            wq = warp - 4
        s = bidx * NPT // SHD
        n = (bidx + 1) * NPT // SHD - s
        xr = cute.make_rmem_tensor((QPL * self.M, 4), Int32)
        for i0 in cutlass.range_constexpr(QPL):
            cx = cutlass.min(lane + 32 * i0, Int32(KQ - 1)) + KQ * wq
            for m0 in cutlass.range_constexpr(self.M):
                qx = isl.ld_shared_v4(base + L.xs + m0 * (H * 2) + cx * 16)
                for z0 in cutlass.range_constexpr(4):
                    xr[i0 * self.M + m0, z0] = qx[z0]
        self._wait(sptr(base + L.wbar, Int64, 8), 0)
        pt = _smem(base + L.tbuf, SHD_P * 64, Float32)
        for p in cutlass.range_constexpr((1 if hi else 0), SHD_P, (2 if self.shw else 1)):
            ag = [Float32(0.0)] * self.M
            au = [Float32(0.0)] * self.M
            for i in cutlass.range_constexpr(QPL):
                cc = lane + 32 * i
                keep = ((Int32(KQ - 1) - cc) >> 31) ^ Int32(-1)    # all ones for a valid chunk
                cq = cutlass.min(cc, Int32(KQ - 1)) + KQ * wq
                qg = isl.ld_shared_v4(base + L.a1 + p * (H * 2) + cq * 16)
                qu = isl.ld_shared_v4(base + L.a1 + (SHD_P + p) * (H * 2) + cq * 16)
                for m in cutlass.range_constexpr(self.M):
                    for z in cutlass.range_constexpr(4):
                        wg = qg[z] & keep
                        wu = qu[z] & keep
                        xl = isl.lo_f(xr[i * self.M + m, z])
                        xh = isl.hi_f(xr[i * self.M + m, z])
                        ag[m] = isl.fma_f32(isl.lo_f(wg), xl, ag[m])
                        ag[m] = isl.fma_f32(isl.hi_f(wg), xh, ag[m])
                        au[m] = isl.fma_f32(isl.lo_f(wu), xl, au[m])
                        au[m] = isl.fma_f32(isl.hi_f(wu), xh, au[m])
            sel_g = Int32(0)
            sel_u = Int32(0)
            for m in cutlass.range_constexpr(self.M):
                sel_g = isl.sel_eq(lane, Int32(m), isl.f32_bits(self._wsum(ag[m])), sel_g)
                sel_u = isl.sel_eq(lane, Int32(m), isl.f32_bits(self._wsum(au[m])), sel_u)
            if lane < self.M:
                pt[p * 64 + (2 * wq) * 8 + lane] = isl.as_f32(sel_g)
                pt[p * 64 + (2 * wq + 1) * 8 + lane] = isl.as_f32(sel_u)
        if cutlass.const_expr(hi):
            bar_arrive(_SHW_BAR, THREADS)
        else:
            if cutlass.const_expr(self.shw):
                bar_sync(_SHW_BAR, THREADS)
            else:
                cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
            pp = warp
            while pp < n:
                if lane < self.M:
                    o = pp * 64
                    g = isl.add_rn(isl.add_rn(isl.add_rn(pt[o + lane], pt[o + 16 + lane]), pt[o + 32 + lane]),
                                   pt[o + 48 + lane])
                    u = isl.add_rn(isl.add_rn(isl.add_rn(pt[o + 8 + lane], pt[o + 24 + lane]), pt[o + 40 + lane]),
                                   pt[o + 56 + lane])
                    gb = isl.as_f32(d3.bf16_bits_from_f32(g) << 16)
                    ub = isl.as_f32(d3.bf16_bits_from_f32(u) << 16)
                    isl.st_global_u16(act + (Int64(lane) * IS + s + pp) * 2,
                                      d3.bf16_bits_from_f32(isl.silu_mul(gb, ub)))
                pp += 4

    @cute.jit
    def _spin_b(self, addr, target):
        """_spin with self.sbo ns of nanosleep between polls (bounded: trap after SPIN_NS)."""
        t0 = _gtimer()
        ok = Int32(0)
        while ok == Int32(0):
            v = cute.arch.load(gptr(addr), Int32, sem="acquire", scope="gpu")
            if v - target >= 0:
                ok = Int32(1)
            else:
                fe.nanosleep(self.sbo)
                if _gtimer() - t0 > Int32(SPIN_NS):
                    _trap()

    @cute.jit
    def _sdown_f(self, dv, act, sh, ctrl, base, tag, tsb):
        """FceTep._sdown with the act-ready counter over the NPC pair CTAs."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = self._warp(tidx)
        h0 = bidx * H // self.G
        h1 = (bidx + 1) * H // self.G
        if tidx == 0:
            if cutlass.const_expr(self.sbo > 0):
                self._spin_b(ctrl + C_S * 4, tag * self.npc)
            else:
                self._spin(ctrl + C_S * 4, tag * self.npc, ctrl)
            if cutlass.const_expr(self.ts):
                self._ts(tsb, 10)
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        acts_t = _smem(base + L.acts, self.M * IS // 2)
        q = tidx
        while q < self.M * DCH_T:
            v = ld_global_v4(act + Int64(q) * 16)
            for z in cutlass.range_constexpr(4):
                acts_t[q * 4 + z] = v[z]
            q += EPI_WARPS * 32
        cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
        ch = cutlass.min(lane, Int32(DCH_T - 1))
        stg = None
        if cutlass.const_expr(self.vs):
            stg = _smem(base + L.shst, RING_MAXR * 16)
        for i in cutlass.range_constexpr(4):
            hr = h0 + warp + 4 * i
            if hr < h1:
                acc = [Float32(0.0)] * self.M
                for m in cutlass.range_constexpr(self.M):
                    av = fe.ld_shared_v4(base + L.acts + m * (IS * 2) + ch * 16)
                    for z in cutlass.range_constexpr(4):
                        w = dv[z, i]
                        acc[m] = fe.fma_f32(fe.lo_f(w), fe.lo_f(av[z]), acc[m])
                        acc[m] = fe.fma_f32(fe.hi_f(w), fe.hi_f(av[z]), acc[m])
                sel = Int32(0)
                for m in cutlass.range_constexpr(self.M):
                    sel = fe.sel_eq(lane, Int32(m), fe.f32_bits(self._wsum(acc[m])), sel)
                sel = fe.as_f32(sel)
                if lane < self.M:
                    if cutlass.const_expr(self.vs):
                        stg[lane * 16 + (hr - h0)] = san16(fe.bf16_bits_from_f32(sel))
                    elif cutlass.const_expr(not self.xpb):
                        self._pub_sh(base, lane, hr, fe.bf16_bits_from_f32(sel), sh)
        if cutlass.const_expr(self.vs):
            # row m's columns h0 .. h1 - 1 are contiguous in each ring: warp w stores ring w, two rows of 16 columns
            # per store instruction
            cute.arch.barrier(barrier_id=d3._EPI_BAR, number_of_threads=EPI_WARPS * 32)
            pt = _smem(base + L.pubt, 5, Int64, 8)
            for j in cutlass.range_constexpr((self.M * 16 + 31) // 32):
                ix = lane + 32 * j
                if (ix >> 4) < self.M:
                    if (ix & 15) < h1 - h0:
                        off = pt[4] + (Int64(ix >> 4) * H + Int64(h0 + (ix & 15))) * 2
                        st_global_u16(pt[warp] + off, stg[ix])
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._tsv(tsb, TS_SLOTS + 15, fe._gtimer())

    @cute.jit
    def _pub_sh(self, base, m, hr, bits, sh):
        """Shared-down value of row m, column hr: sh, or (pub) this rank's shared source in the four rings."""
        if cutlass.const_expr(self.pub):
            pt = _smem(base + self.L.pubt, 5, Int64, 8)
            off = pt[4] + (Int64(m) * H + Int64(hr)) * 2
            pub_u16x4(pt[0] + off, pt[1] + off, pt[2] + off, pt[3] + off, bits)
        else:
            fe.st_global_u16(sh + (Int64(m) * H + hr) * 2, bits)

    @cute.jit
    def _fc2_g2(self, ta, u, al, v, mk, g2):
        """FceTep._fc2_g2; pub: row m's value (top-k slot k from the LL tile word of tile v) into the four rings'
        source k. Same value bits as the g2 store."""
        if cutlass.const_expr(self.pub):
            tidx, _, _ = cute.arch.thread_idx()
            lane = cute.arch.lane_idx()
            warp = self._warp(tidx)
            hh = (4 * u + warp) * 32 + 4 * (lane % 8) + lane // 8
            vv = fe.ld_acc(ta, 8)
            base = self._pbase  # the kernel's smem base (trace-time handle; _fc2_g2 has no base argument)
            pt = _smem(base + self.L.pubt, 5, Int64, 8)
            kw = _smem(base + self.L.kw, NLOC)[v]
            if cutlass.const_expr(self.vp):
                self._pub_rows_v(pt, kw, al, vv, mk, (4 * u + warp) * 32 + 4 * (lane % 8), lane)
            else:
                for m in cutlass.range_constexpr(self.M):
                    if ((mk >> m) & 1) != 0:
                        k = Int64(((kw >> (self.esh + 4 * m)) & Int32(0xF)) - 1)
                        off = (k * RING_MAXR + m) * (H * 2) + Int64(hh) * 2
                        pub_u16x4(pt[0] + off, pt[1] + off, pt[2] + off, pt[3] + off,
                                  d3.bf16_bits_from_f32(fe.mul_f32(al, fe.as_f32(vv[m]))))
        else:
            fe.FceTep._fc2_g2(self, ta, u, al, v, mk, g2)

    @cute.jit
    def _pub_rows_v(self, pt, kw, al, vv, mk, cb, lane):
        """vp: lane group g = lane / 8 holds column cb + g of rows 0-3 (4 p .. 4 p + 3); a 4x4 transpose over the
        groups (lane xor 16, then xor 8) leaves group g with row 4 p + g at columns cb .. cb + 3: one 8 B store per
        ring (bits as the 2 B path)."""
        g = lane >> 3
        g1 = (lane >> 4) & 1
        g0 = g & 1
        one = Int32(1)
        for p in cutlass.range_constexpr((self.M + 3) // 4):
            a = [Int32(0)] * 4
            for j in cutlass.range_constexpr(4):
                if cutlass.const_expr(4 * p + j < self.M):
                    a[j] = san16(d3.bf16_bits_from_f32(fe.mul_f32(al, fe.as_f32(vv[4 * p + j]))))
            r0 = shfl_bfly(sel_eq(g1, one, a[0], a[2]), 16)
            r1 = shfl_bfly(sel_eq(g1, one, a[1], a[3]), 16)
            x00 = sel_eq(g1, one, r0, a[0])
            x01 = sel_eq(g1, one, r1, a[1])
            x10 = sel_eq(g1, one, a[2], r0)
            x11 = sel_eq(g1, one, a[3], r1)
            q0 = shfl_bfly(sel_eq(g0, one, x00, x01), 8)
            q1 = shfl_bfly(sel_eq(g0, one, x10, x11), 8)
            k0 = sel_eq(g0, one, x01, x00)
            k1 = sel_eq(g0, one, x11, x10)
            lo = sel_eq(g0, one, q0, k0) | (sel_eq(g0, one, k0, q0) << 16)
            hi = sel_eq(g0, one, q1, k1) | (sel_eq(g0, one, k1, q1) << 16)
            mm = g + 4 * p
            if ((mk >> mm) & 1) != 0:
                k = Int64(((kw >> (self.esh + 4 * mm)) & Int32(0xF)) - 1)
                off = (k * RING_MAXR + Int64(mm)) * (H * 2) + Int64(cb) * 2
                for r in cutlass.range_constexpr(4):
                    st_global_v2(pt[r] + off, lo, hi)

    @cute.jit
    def _e_epi_f(self, a1, a2, norm, lines, g2, base, nv, tag, dv, wv, item, xbar, act, sh, ctrl, tsb):
        """Warps 0-3: FC1 jobs -> LL lines; this CTA's shared-down rows; FC2 units -> g2 rows (FceTep._e_epi)."""
        L = self.L
        tidx, _, _ = cute.arch.thread_idx()
        bidx = self._rb()   # MOEC14 shd: routed index
        warp = self._warp(tidx)
        lane = cute.arch.lane_idx()
        tl = self._misc(base)[d3._M_TMEM] + ((warp * 32) << 16)
        nc = _ldg(norm, Float32)
        tb = base + L.tbuf + warp * (32 * (self.nb + 1) * 4)
        vinfo = _smem(base + L.vinfo, NLOC)
        mask = _smem(base + L.mask, E)
        j1n = nv * J1E
        j2n = nv * J2E
        i = Int32(0)
        j = bidx
        while j < j1n:
            v = j // J1E
            r = j - v * J1E
            if (warp >> 1) == (r & 1):
                e = vinfo[v] & 511
                self._wait(self._fb(base, BAC1 + i), 0)
                _fence_after()
                if cutlass.const_expr(self.bd2 > 0):
                    if i == 0:
                        self._bspin(self.bd2)
                if cutlass.const_expr(self.ts):
                    if i == 0 and lane == 0 and (warp & 1) == 0:
                        self._ts(tsb, 6)
                blk = (r >> 1) * 4 + warp
                self._fc1_ll(tl + fe.ACC1 + 8 * i, _ldg(a1 + Int64(e) * 4, Float32), nc, tb,
                             lines + Int64((v * NBLK + blk) * self.M) * 32, tag)
                if cutlass.const_expr(self.ts):
                    if lane == 0:
                        self._ts(tsb, 7)
            i += 1
            j += self.Gr
        if cutlass.const_expr(self.pl and not self.np):
            self._pairs_f(wv, item, base, act, ctrl, xbar, tsb)
        if cutlass.const_expr(not self.np and not self.xsd):
            self._sdown_f(dv, act, sh, ctrl, base, tag, tsb)
        i = Int32(0)
        j = self._f2(bidx)
        while j < j2n:
            v = j // J2E
            u = j - v * J2E
            e = vinfo[v] & 511
            self._wait(self._fb(base, BAC2 + i), 0)
            _fence_after()
            if cutlass.const_expr(self.bd3 > 0):
                if i == 0:
                    self._bspin(self.bd3)
            if cutlass.const_expr(self.bd4 > 0):
                if i == 0 and cute.arch.block_idx()[0] >= Int32(self.G - BDL_LATE):
                    self._bspin(self.bd4)
            if cutlass.const_expr(self.ts):
                if i == 0 and tidx == 0:
                    self._ts(tsb, 8)
            self._fc2_g2(tl + fe.ACC2 + 8 * i, u, _ldg(a2 + Int64(e) * 4, Float32), v, mask[e], g2)
            i += 1
            j += self.Gr
        if cutlass.const_expr(self.ts):
            if tidx == 0:
                self._ts(tsb, 12)


def sx_weight(wgu):
    """MOER1 sx: gate_up [2 IS, H] bf16 re-laid per shared CTA c as the UMMA A slab [kc 80][row 32 q + r][8], row 32 q + r
    = K quarter q of gate row SX_P c + r (r < SX_P) / up row IS + SX_P c + r - SX_P: [SX_D, 80, 128, 8], SX_A bytes per
    CTA (the served wgu is kept: sx off reads it)."""
    assert wgu.shape == (2 * IS, H) and wgu.is_contiguous()
    return (wgu.view(2, SX_D, SX_P, 4, SX_KQ).permute(1, 3, 0, 2, 4).reshape(SX_D, 128, SX_KQ // 8, 8)
            .permute(0, 2, 1, 3).contiguous())


_SXW = {}   # MOER1 sx: wgu data_ptr -> sx_weight(wgu), shared by every sx runner (pub or not) of the process


def sx_prep(wgu):
    """The sx copy of this wgu, built on first use; eager only (q38_fce builds it in the warmup and gates captures)."""
    w = _SXW.get(wgu.data_ptr())
    if w is None:
        assert not torch.cuda.is_current_stream_capturing(), "sx weights are built eagerly, before capture"
        w = _SXW[wgu.data_ptr()] = sx_weight(wgu)
    return w


class FceFrontRunner:
    """Buffers and the compiled FceFront for one device, M rows and front table capacity. Outputs: g2 [maxt * 8, 2560]
    bf16 rows at the front's e2p, sh [M, 2560] bf16 (this rank's shared partial, pre-gate)."""

    def __init__(self, dev, M, maxt, ts=False, nts=1, opts=OPTS, bdl=None):
        assert all(o in OPTS + XOPTS + M12OPTS for o in opts), opts
        props = torch.cuda.get_device_properties(dev)
        # MOEC11 g1: grid = SMs - 1, so no engine CTA waits for the router CTA's SM (it entered ~0.5 us after the
        # router's exit, and under tk its FC job / shared-down slice became the layer's critical chain)
        self.k = FceFront(props.multi_processor_count - (1 if "g1" in opts else 0), M, maxt, ts=ts, opts=opts,
                          bdl=bdl)
        self.M = M
        self.ctrl = torch.zeros(d3.C_WORDS, dtype=torch.int32, device=dev)
        self.lines = torch.zeros(PMAX_T * NBLK * M * 4, dtype=torch.int64, device=dev)
        self.g2 = torch.zeros(maxt * TILE, H, dtype=torch.bfloat16, device=dev)
        self.act = torch.zeros(M, IS, dtype=torch.bfloat16, device=dev)
        self.sh = torch.zeros(M, H, dtype=torch.bfloat16, device=dev)
        self.nts = nts
        self.tsb = torch.zeros(nts, self.k.G * 2 * TS_SLOTS, dtype=torch.int32, device=dev)
        self.tmaps = {}
        self.compiled = None

    def info(self):
        L = self.k.L
        return {"grid": self.k.G, "M": self.M, "maxt": self.k.maxt, "smem": L.smem, "opts": sorted(self.k.opts),
                "ts": self.k.ts, "engine": "E4/2b", **({"sx_D": self.k.D, "sx_Gr": self.k.Gr} if self.k.sx else {}),
                **({"bdl": list(self.k.bdl)} if self.k.bdl else {})}

    def ready(self, w1) -> bool:
        return self.compiled is not None and w1.data_ptr() in self.tmaps

    def precompile(self, w1, w2, xstride):
        """Tensor maps for these experts and the compiled kernel, without a launch (eager only)."""
        self._tmaps(w1, w2)
        if self.compiled is None:
            self.compiled = cute.compile(self.k, *([Int64(0)] * 22), Int32(xstride),
                                         cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    def _tmaps(self, w1, w2):
        key = w1.data_ptr()
        if key not in self.tmaps:
            self.tmaps[key] = (d3.tensor_map(w1.view(torch.uint8).reshape(-1, H // 2), 64, 5),
                               d3.tensor_map(w2.view(torch.uint8).reshape(-1, d3.I // 2), 128, 5))
        return self.tmaps[key]

    def __call__(self, w1, s1, w2, s2, a1, a2, norm, x, wgu, wd, p2t, cte, ctl, nct, xq, xsf, ts_slot=0, pub=None,
                 stage=None, local_start=0):
        """w1 / s1 / w2 / s2: the rank's 128 local experts (trtllm-gen layout); a1 / a2: per local expert alphas (fp32);
        norm: the FC2 input scale (fp32 [1]); x [M, 2560] bf16 rows (row stride x.stride(0)); wgu [320, 2560],
        wd [2560, 160] bf16 (TP4 shard); p2t / cte / ctl / nct: the front's tables; xq / xsf: the front's NVFP4 x;
        pub (opt pub only): the pub table, int64 [5] (ring slot bases of ranks 0..3, this rank's shared offset);
        stage / local_start (opt tk only): the front's logit staging rows (int32, rows of 512) and the rank's first
        expert (they take the cte / ctl argument slots, which tk does not read)."""
        assert x.shape == (self.M, H) and x.stride(1) == 1 and x.stride(0) % 8 == 0
        assert (pub is not None) == self.k.pub and (pub is None or (pub.dtype == torch.int64 and pub.numel() == 5))
        assert wgu.shape == (2 * IS, H) and wd.shape == (H, IS) and w1.shape[0] == (E if self.k.rb else NLOC)
        assert a1.numel() == w1.shape[0] and a2.numel() == w1.shape[0]
        assert (stage is not None) == self.k.tk
        t13, t2 = self._tmaps(w1, w2)
        if self.k.sx:   # the re-laid copy takes the wgu slot (only the shared CTAs read it)
            wgu = sx_prep(wgu)
        P = lambda t: Int64(t.data_ptr())  # noqa: E731
        if stage is not None:
            assert stage.dtype == torch.int32 and stage.is_contiguous() and stage.numel() >= self.M * 512
            cte, ctl = stage, None
        args = [P(t13), P(s1), P(t2), P(s2), P(a1), P(a2), P(norm), P(x), P(wgu), P(wd), P(p2t), P(cte),
                P(ctl) if ctl is not None else Int64(local_start), P(nct), P(xq), P(xsf), P(self.act), P(self.sh),
                P(self.lines), P(self.g2 if pub is None else pub), P(self.ctrl),
                Int64(self.tsb[ts_slot % self.nts].data_ptr()), Int32(x.stride(0))]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.compiled is None:
            self.compiled = cute.compile(self.k, *args, stream)
        self.compiled(*args, stream)
        return self.g2, self.sh
