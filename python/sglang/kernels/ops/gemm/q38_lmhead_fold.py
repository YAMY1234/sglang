# SPDX-License-Identifier: Apache-2.0
"""TSEL2 A1 (SGLANG_TSEL2_FOLD): the verify lm_head warp split-K GEMM with the TAIL1 top-20 select folded into its
epilogue (CpAsyncWarpSplitKKernel + fold).

Every CTA (32 vocabulary columns x the verify rows) writes, per row, the largest key of its 32 columns (TAIL1's bucket
pass with 32-column buckets) and takes a ticket. The last `rows` CTAs to arrive (over both die-local launches) each
take one row: they wait for every CTA, then select the row's exact top-20 keys from the bucket keys and push them to
every rank's exchange slot (state & 1, as SAMP1's select) in the SAMP1 word layout (sharded_topk_race._s1_push), with
a fold epoch tag of their own (bit 31 set, never a K1 / gather epoch; one per launch pair), so a fold that no K1
consumes (graph-capture warmups) leaves nothing a later poll can match. K1 FOLD reads the tag, clears it, and advances
the state as K1 does.

Keys are sharded_topk_race._key of the stored BF16 logits: the same top-20, the same order, the same words, whatever
the bucket width (keys are unique), so K1 reads the bits SAMP1's select pushes.

Select (one CTA of 256 threads a row): L = the 20th largest of 32 quarter-warp maxima of the bucket keys (<= the
row's 20th bucket key); the buckets >= L are ranked by counting; T = the 20th bucket key; the 20 top buckets' columns
>= T are ranked by counting. Exact for any logits; slower only when many buckets reach L.
"""

from __future__ import annotations

import dataclasses

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from sglang.kernels.ops.gemm import dense_bf16_gemm_warp_splitk as W

KP = 32  # key words per row (top 20 then floor), sharded_topk_race.KP
K = 20
NBS = 2048  # bucket-key slots per row: vocabulary shards up to 2048 * 32 = 65536 columns
FLOOR = -(2**63)
SEL_THREADS = 256
# shared-memory scratch of the select, inside the (then idle) weight stage ring; byte offsets
_S_TICKET, _S_L, _S_N2, _S_WT, _S_QM, _S_TB, _S_RS, _S_SV, _S_CE = 0, 8, 16, 32, 64, 320, 576, 1024, 17408
_S_END = _S_CE + 8 * K * 32


@dataclasses.dataclass(frozen=True)
class FoldSpec:
    """Compile-time constants of one fold launch (addresses are persistent device buffers of this process)."""

    bk: int  # int64 [8, NBS] bucket keys
    cnt: int  # int64 [1] arrival counter (monotonic: every launch pair adds `total`)
    tag: int  # int32 [1] the fold epoch tag of the last launch pair (K1 FOLD reads and clears it)
    state: int  # KeyGather.state (int32 [1]): the slot is state & 1, as for SAMP1's select push
    peers: tuple  # exchange buffer base address of every rank (KeyGather.peers)
    rank: int
    words: int  # KeyGather.words
    start: int  # first vocabulary id of this rank's shard
    valid: int  # valid columns of the shard (S)
    ld: int  # row stride of the full logits buffer (columns)
    col_base: int  # first column of this launch's slice (0, or the die-local split N0)
    total: int  # CTAs of all launches of this GEMM (= ceil(ld / 32))
    rows: int
    # TSEL4 F_epi (rig only): False compiles the epilogue alone (keys, ticket), no select / push
    select: bool = True


def _a(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _asm(res, ops, text, cons, loc, ip):
    return llvm.inline_asm(res, ops, text, cons, has_side_effects=True, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


# order-preserving key of the BF16 value in the low half of b, id gid, valid (0 -> FLOOR) into out; NaN -> FLOOR;
# -0 -> +0 (sharded_topk_race._key adds 0.0). Needs .reg .b32 b, t, hi, lo and .reg .pred pn, pz, pg, pv.
def _key_body(out, gid, valid):
    return (
        "and.b32 b, b, 0xFFFF;\n"
        "and.b32 t, b, 0x7FFF;\n"
        "setp.gt.u32 pn, t, 0x7F80;\n"
        "setp.eq.u32 pz, b, 0x8000;\n"
        "selp.b32 b, 0, b, pz;\n"
        "shl.b32 hi, b, 16;\n"
        "setp.lt.s32 pg, hi, 0;\n"
        "xor.b32 t, hi, 0x7FFFFFFF;\n"
        "selp.b32 hi, t, hi, pg;\n"
        f"not.b32 lo, {gid};\n"
        f"mov.b64 {out}, {{lo, hi}};\n"
        f"setp.eq.s32 pv, {valid}, 0;\n"
        "or.pred pv, pv, pn;\n"
        f"@pv mov.b64 {out}, 0x8000000000000000;\n"
    )


@dsl_user_op
def _key_f32(x: Float32, gid: Int32, valid: Int32, *, loc=None, ip=None) -> Int64:
    """the key of the BF16 the epilogue stores for x (the same cvt.rn.bf16.f32)"""
    text = ("{\n.reg .b16 h;\n.reg .b32 b, t, hi, lo;\n.reg .pred pn, pz, pg, pv;\n"
            "cvt.rn.bf16.f32 h, $1;\nmov.b32 b, {h, 0};\n" + _key_body("$0", "$2", "$3") + "}\n")
    return Int64(_asm(T.i64(), [_a(x, loc, ip), _a(gid, loc, ip), _a(valid, loc, ip)], text, "=l,f,r,r", loc, ip))


@dsl_user_op
def _key_b16(b16: Int32, gid: Int32, valid: Int32, *, loc=None, ip=None) -> Int64:
    text = "{\n.reg .b32 b, t, hi, lo;\n.reg .pred pn, pz, pg, pv;\nmov.b32 b, $1;\n" + _key_body("$0", "$2", "$3") + "}\n"
    return Int64(_asm(T.i64(), [_a(b16, loc, ip), _a(gid, loc, ip), _a(valid, loc, ip)], text, "=l,r,r,r", loc, ip))


def _bfly_max_text(masks):
    s = "{\n.reg .b32 lo, hi, lo2, hi2;\n.reg .b64 o, v;\nmov.b64 v, $1;\n"
    for m in masks:
        s += (f"mov.b64 {{lo, hi}}, v;\nshfl.sync.bfly.b32 lo2, lo, {m}, 31, -1;\n"
              f"shfl.sync.bfly.b32 hi2, hi, {m}, 31, -1;\nmov.b64 o, {{lo2, hi2}};\nmax.s64 v, v, o;\n")
    return s + "mov.b64 $0, v;\n}\n"


@dsl_user_op
def _warp_max(k: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [_a(k, loc, ip)], _bfly_max_text((1, 2, 4, 8, 16)), "=l,l", loc, ip))


@dsl_user_op
def _quarter_max(k: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [_a(k, loc, ip)], _bfly_max_text((1, 2, 4)), "=l,l", loc, ip))


@dsl_user_op
def _max64(a: Int64, b: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [_a(a, loc, ip), _a(b, loc, ip)], "max.s64 $0, $1, $2;", "=l,l,l", loc, ip))


@dsl_user_op
def _st_global_b64(addr: Int64, v: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [_a(addr, loc, ip), _a(v, loc, ip)], "st.global.b64 [$0], $1;", "l,l", loc, ip)


@dsl_user_op
def _arrive(cnt: Int64, *, loc=None, ip=None) -> Int64:
    """this thread's prior global stores ordered before a gpu-scope ticket from the arrival counter"""
    return Int64(_asm(T.i64(), [_a(cnt, loc, ip)],
                      "fence.acq_rel.gpu;\natom.add.acq_rel.gpu.global.u64 $0, [$1], 1;", "=l,l", loc, ip))


@dsl_user_op
def _fence_gpu(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)


@dsl_user_op
def _syncwarp(*, loc=None, ip=None) -> None:
    _asm(None, [], "bar.warp.sync -1;", "", loc, ip)


@dsl_user_op
def _sts64(saddr: Int32, v: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [_a(saddr, loc, ip), _a(v, loc, ip)], "st.shared.b64 [$0], $1;", "r,l", loc, ip)


@dsl_user_op
def _sts32(saddr: Int32, v: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_a(saddr, loc, ip), _a(v, loc, ip)], "st.shared.b32 [$0], $1;", "r,r", loc, ip)


@dsl_user_op
def _lds64(saddr: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [_a(saddr, loc, ip)], "ld.shared.b64 $0, [$1];", "=l,r", loc, ip))


@dsl_user_op
def _lds32(saddr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_a(saddr, loc, ip)], "ld.shared.b32 $0, [$1];", "=r,r", loc, ip))


@dsl_user_op
def _bar_all(*, loc=None, ip=None) -> None:
    _asm(None, [], "bar.sync 0;", "", loc, ip)


@dsl_user_op
def _ticket_split(t: Int64, total: int, rows: int, *, loc=None, ip=None):
    """(row, gen): row = the ticket's place among the last `rows` arrivals of its launch pair (-1 for every other
    CTA), gen = its launch pair's index"""
    res = _asm(llvm.StructType.get_literal([T.i32(), T.i64()]), [_a(t, loc, ip)],
               "{\n.reg .b64 q, r;\n.reg .pred p;\n"
               f"div.u64 q, $2, {total};\nrem.u64 r, $2, {total};\n"
               f"sub.s64 r, r, {total - rows};\nsetp.lt.s64 p, r, 0;\ncvt.u32.u64 $0, r;\n"
               "@p mov.b32 $0, -1;\nmov.b64 $1, q;\n}\n", "=r,=l,l", loc, ip)
    return (Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Int64(llvm.extractvalue(T.i64(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def _wait_all(cnt: Int64, gen: Int64, total: int, *, loc=None, ip=None) -> None:
    """spin (gpu acquire) until the arrival counter reaches the end of launch pair gen; bounded: traps after ~2^28
    polls instead of hanging the GPU"""
    _asm(None, [_a(cnt, loc, ip), _a(gen, loc, ip)],
         "{\n.reg .b64 tg, c;\n.reg .b32 n;\n.reg .pred p;\n"
         f"add.s64 tg, $1, 1;\nmul.lo.s64 tg, tg, {total};\nmov.b32 n, 0;\n"
         "TSEL2_FOLD_WAIT:\nld.acquire.gpu.global.b64 c, [$0];\nsetp.ge.s64 p, c, tg;\n@p bra TSEL2_FOLD_GO;\n"
         "add.u32 n, n, 1;\nsetp.lt.u32 p, n, 268435456;\n@p bra TSEL2_FOLD_WAIT;\ntrap;\nTSEL2_FOLD_GO:\n}\n",
         "l,l", loc, ip)


@dsl_user_op
def _ld8_keys(addr: Int64, slot0: Int32, total: int, *, loc=None, ip=None):
    """8 consecutive bucket keys at addr (slots slot0..slot0+7; slots >= total read as FLOOR), L2 (cg) loads"""
    res = _asm(llvm.StructType.get_literal([T.i64()] * 8), [_a(addr, loc, ip), _a(slot0, loc, ip)],
               "{\n.reg .pred p;\n.reg .b32 s;\n"
               "ld.global.cg.v2.b64 {$0, $1}, [$8];\nld.global.cg.v2.b64 {$2, $3}, [$8+16];\n"
               "ld.global.cg.v2.b64 {$4, $5}, [$8+32];\nld.global.cg.v2.b64 {$6, $7}, [$8+48];\n"
               + "".join(f"add.s32 s, $9, {i};\nsetp.ge.s32 p, s, {total};\n@p mov.b64 ${i}, 0x8000000000000000;\n"
                         for i in range(8))
               + "}\n", ",".join(["=l"] * 8 + ["l", "r"]), loc, ip)
    return [Int64(llvm.extractvalue(T.i64(), res, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def _l_rank(qm_base: Int32, lane: Int32, *, loc=None, ip=None) -> Int64:
    """warp 0: the 20th largest of the 32 quarter maxima at qm_base (max of the entries with >= 19 larger ones)"""
    text = ("{\n.reg .b64 v, x, o;\n.reg .b32 a, r, j, lo, hi, lo2, hi2;\n.reg .pred p;\n"
            "shl.b32 a, $2, 3;\nadd.u32 a, a, $1;\nld.shared.b64 v, [a];\nmov.b32 r, 0;\nmov.b32 j, 0;\n"
            "TSEL2_LR:\nshl.b32 a, j, 3;\nadd.u32 a, a, $1;\nld.shared.b64 x, [a];\nsetp.gt.s64 p, x, v;\n"
            "@p add.u32 r, r, 1;\nadd.u32 j, j, 1;\nsetp.lt.u32 p, j, 32;\n@p bra TSEL2_LR;\n"
            f"setp.lt.u32 p, r, {K - 1};\n@p mov.b64 v, 0x8000000000000000;\n")
    for m in (1, 2, 4, 8, 16):
        text += (f"mov.b64 {{lo, hi}}, v;\nshfl.sync.bfly.b32 lo2, lo, {m}, 31, -1;\n"
                 f"shfl.sync.bfly.b32 hi2, hi, {m}, 31, -1;\nmov.b64 o, {{lo2, hi2}};\nmax.s64 v, v, o;\n")
    text += "mov.b64 $0, v;\n}\n"
    return Int64(_asm(T.i64(), [_a(qm_base, loc, ip), _a(lane, loc, ip)], text, "=l,r,r", loc, ip))


@dsl_user_op
def _keep_count(keys, lo: Int64, *, loc=None, ip=None) -> Int32:
    """how many of the 8 keys are >= lo and > FLOOR (bit i of the result's high byte: key i kept)"""
    text = "{\n.reg .pred p, q;\n.reg .b32 c, b;\nmov.b32 c, 0;\n"
    for i in range(8):
        text += (f"setp.ge.s64 p, ${i + 1}, $9;\nsetp.ne.s64 q, ${i + 1}, 0x8000000000000000;\nand.pred p, p, q;\n"
                 f"selp.b32 b, {1 + (1 << (8 + i))}, 0, p;\nadd.u32 c, c, b;\n")
    text += "mov.b32 $0, c;\n}\n"
    return Int32(_asm(T.i32(), [_a(k, loc, ip) for k in keys] + [_a(lo, loc, ip)], text,
                      "=r," + ",".join(["l"] * 9), loc, ip))


@dsl_user_op
def _warp_incl_scan(x: Int32, *, loc=None, ip=None) -> Int32:
    text = "{\n.reg .b32 y, v;\n.reg .pred p;\nmov.b32 v, $1;\n"
    for d in (1, 2, 4, 8, 16):
        text += f"shfl.sync.up.b32 y|p, v, {d}, 0, -1;\n@p add.s32 v, v, y;\n"
    text += "mov.b32 $0, v;\n}\n"
    return Int32(_asm(T.i32(), [_a(x, loc, ip)], text, "=r,r", loc, ip))


@dsl_user_op
def _shfl_idx(x: Int32, src: int, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_a(x, loc, ip)], f"shfl.sync.idx.b32 $0, $1, {src}, 31, -1;", "=r,r", loc, ip))


@dsl_user_op
def _store_kept(keys, mask: Int32, saddr: Int32, *, loc=None, ip=None) -> None:
    """append the kept keys (bit 8 + i of mask) at consecutive 8-byte slots from saddr"""
    text = "{\n.reg .pred p;\n.reg .b32 a, b;\nmov.b32 a, $8;\n"
    for i in range(8):
        text += (f"and.b32 b, $9, {1 << (8 + i)};\nsetp.ne.u32 p, b, 0;\n@p st.shared.b64 [a], ${i};\n"
                 "@p add.u32 a, a, 8;\n")
    text += "}\n"
    _asm(None, [_a(k, loc, ip) for k in keys] + [_a(saddr, loc, ip), _a(mask, loc, ip)], text,
         ",".join(["l"] * 8 + ["r", "r"]), loc, ip)


@dsl_user_op
def _rank_place(base: Int32, n: Int32, tid: Int32, dst: Int32, *, loc=None, ip=None) -> None:
    """for i = tid, tid + 256, ... < n: r = #{j < n: s[j] > s[i]}; r < K -> dst[r] = s[i] (keys unique, so the K
    largest land sorted, descending)"""
    text = ("{\n.reg .b64 c, x;\n.reg .b32 i, j, r, a;\n.reg .pred p;\nmov.b32 i, $2;\n"
            "TSEL2_RP_I:\nsetp.ge.s32 p, i, $1;\n@p bra TSEL2_RP_END;\n"
            "shl.b32 a, i, 3;\nadd.u32 a, a, $0;\nld.shared.b64 c, [a];\nmov.b32 r, 0;\nmov.b32 j, 0;\n"
            "TSEL2_RP_J:\nsetp.ge.s32 p, j, $1;\n@p bra TSEL2_RP_JE;\n"
            "shl.b32 a, j, 3;\nadd.u32 a, a, $0;\nld.shared.b64 x, [a];\nsetp.gt.s64 p, x, c;\n@p add.u32 r, r, 1;\n"
            "add.u32 j, j, 1;\nbra TSEL2_RP_J;\nTSEL2_RP_JE:\n"
            f"setp.lt.u32 p, r, {K};\nshl.b32 a, r, 3;\nadd.u32 a, a, $3;\n@p st.shared.b64 [a], c;\n"
            f"add.u32 i, i, {SEL_THREADS};\nbra TSEL2_RP_I;\nTSEL2_RP_END:\n}}\n")
    _asm(None, [_a(base, loc, ip), _a(n, loc, ip), _a(tid, loc, ip), _a(dst, loc, ip)], text, "r,r,r,r", loc, ip)


@dsl_user_op
def _col_key(tb: Int64, tsh: Int64, row_base: Int64, lane: Int32, start: int, valid: int, *, loc=None,
             ip=None) -> Int64:
    """the key of column `lane` of the 32-column bucket named by bucket key tb; FLOOR when tb is FLOOR, the column is
    past the shard, or the key is < tsh"""
    text = ("{\n.reg .b32 b, t, hi, lo, col, g, ok;\n.reg .b64 a;\n.reg .pred pa, pn, pz, pg, pv;\n"
            "setp.ne.s64 pa, $1, 0x8000000000000000;\n"
            "mov.b64 {lo, hi}, $1;\nnot.b32 col, lo;\n"
            f"sub.s32 col, col, {start};\nand.b32 col, col, -32;\nadd.s32 col, col, $4;\n"
            "selp.b32 col, col, 0, pa;\n"
            "mul.wide.s32 a, col, 2;\nadd.s64 a, a, $3;\nld.global.cg.u16 b, [a];\n"
            f"setp.lt.s32 pv, col, {valid};\nand.pred pv, pv, pa;\nselp.b32 ok, 1, 0, pv;\n"
            f"add.s32 g, col, {start};\n"
            + _key_body("$0", "g", "ok")
            + "setp.lt.s64 pv, $0, $2;\n@pv mov.b64 $0, 0x8000000000000000;\n}\n")
    return Int64(_asm(T.i64(), [_a(tb, loc, ip), _a(tsh, loc, ip), _a(row_base, loc, ip), _a(lane, loc, ip)], text,
                      "=l,l,l,l,r", loc, ip))


@dsl_user_op
def _append_warp(k: Int64, n_saddr: Int32, base: Int32, *, loc=None, ip=None) -> None:
    """warp-aggregated append of the non-FLOOR keys to base[] with the counter at n_saddr (all 32 lanes call it)"""
    text = ("{\n.reg .pred p, l0;\n.reg .b32 bal, n, lt, pos, a;\n"
            "setp.ne.s64 p, $0, 0x8000000000000000;\nvote.sync.ballot.b32 bal, p, -1;\n"
            "mov.u32 lt, %lanemask_lt;\nand.b32 lt, lt, bal;\npopc.b32 pos, lt;\npopc.b32 n, bal;\n"
            "mov.u32 a, %laneid;\nsetp.eq.u32 l0, a, 0;\nmov.b32 a, 0;\n"
            "@l0 atom.shared.add.u32 a, [$1], n;\nshfl.sync.idx.b32 a, a, 0, 31, -1;\n"
            "add.u32 pos, pos, a;\nshl.b32 pos, pos, 3;\nadd.u32 pos, pos, $2;\n@p st.shared.b64 [pos], $0;\n}\n")
    _asm(None, [_a(k, loc, ip), _a(n_saddr, loc, ip), _a(base, loc, ip)], text, "l,r,r", loc, ip)


@dsl_user_op
def _push(key: Int64, gen: Int64, j: Int32, row: Int32, spec_peers, rank: int, words: int, rev: bool, state: int, *,
          loc=None, ip=None) -> None:
    """word j of row `row`'s run (_s1_push layout: REV lays it out ascending) to every rank's slot state & 1, both
    32-bit halves tagged with the fold epoch 0x80000000 | gen"""
    n = len(spec_peers)
    text = ("{\n.reg .b64 tg, lo64, hi64, off, a, k;\n.reg .b32 e, m, lo, hi;\n"
            "cvt.u32.u64 e, $1;\nor.b32 e, e, 0x80000000;\ncvt.u64.u32 tg, e;\nshl.b64 tg, tg, 32;\n"
            "mov.b64 k, $0;\nmov.b64 {lo, hi}, k;\ncvt.u64.u32 lo64, lo;\ncvt.u64.u32 hi64, hi;\n"
            "or.b64 lo64, lo64, tg;\nor.b64 hi64, hi64, tg;\n"
            "shl.b32 m, $3, 5;\n" + ("neg.s32 e, $2;\nadd.s32 e, e, 31;\nadd.s32 m, m, e;\n" if rev else "add.s32 m, m, $2;\n")
            + "cvt.u64.u32 off, m;\nshl.b64 off, off, 4;\n"
            f"mov.u64 a, {state};\nld.volatile.global.b32 e, [a];\nand.b32 e, e, 1;\ncvt.u64.u32 a, e;\n"
            f"mul.lo.u64 a, a, {8 * n * words};\nadd.u64 off, off, a;\nadd.u64 off, off, {8 * rank * words};\n")
    for p in spec_peers:
        text += f"add.u64 a, off, {p};\nst.global.v2.b64 [a], {{lo64, hi64}};\n"
    text += "}\n"
    _asm(None, [_a(key, loc, ip), _a(gen, loc, ip), _a(j, loc, ip), _a(row, loc, ip)], text, "l,l,r,r", loc, ip)


@dsl_user_op
def _st_tag(addr: Int64, gen: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [_a(addr, loc, ip), _a(gen, loc, ip)],
         "{\n.reg .b32 e;\ncvt.u32.u64 e, $1;\nor.b32 e, e, 0x80000000;\nst.global.b32 [$0], e;\n}\n", "l,l", loc, ip)


class WskFoldKernel(W.CpAsyncWarpSplitKKernel):
    """CpAsyncWarpSplitKKernel (tactic output_tile 32, BF16 out, no bias) + the fold epilogue for FoldSpec spec."""

    def __init__(self, tactic: W.WarpSplitKTactic, use_pdl: bool, spec: FoldSpec) -> None:
        super().__init__(tactic, use_pdl, False)
        if tactic.output_tile != 32 or not 1 <= spec.rows <= tactic.token_tile:
            raise ValueError("fold needs output_tile 32 and rows <= token_tile")
        if self.threads != SEL_THREADS or spec.total > NBS or spec.col_base % 32:
            raise ValueError("fold needs 256 threads, <= 2048 tiles, a 32-aligned column base")
        if tactic.output_tile * tactic.k_tile * 2 * tactic.stages < _S_END:
            raise ValueError("fold scratch does not fit the weight stage ring")
        self.spec = spec
        self.rev = len(spec.peers) > 1 and spec.rank % 2 == 0

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        activation: cute.Tensor,
        bias: cute.Tensor,
        output: cute.Tensor,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        sp = self.spec
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, token_tile_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % cute.arch.WARP_SIZE
        reuse_stages = cute.size(weight, mode=[1]) > self.stages * self.k_tile

        sA = cute_ext.allocate(weight.element_type, cute.AddressSpace.smem, sA_layout, alignment=1024)
        sB = cute_ext.allocate(activation.element_type, cute.AddressSpace.smem, sB_layout, alignment=1024)
        values_per_lane = self.output_tile * self.token_tile // cute.arch.WARP_SIZE
        partial_stride = (self.output_tile * self.token_tile // W._MAILBOX_GROUP_VALUES) * W._MAILBOX_PADDED_GROUP_VALUES
        partials = cute_ext.allocate(Float32, cute.AddressSpace.smem, cute.make_layout(W._COMPUTE_WARPS * partial_stride),
                                     alignment=16)
        bar_full_arr = cute_ext.allocate(Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8)
        bar_empty_arr = cute_ext.allocate(Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8)
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator

        k_tile_count = cute.size(weight, mode=[1]) // self.k_tile

        if warp_idx < W._A_LOADER_WARPS:
            W._issue_weight_tile(sA, weight, tidx, output_tile_idx, 0, 0, Int64(0), self.output_tile, self.k_tile,
                                 False)
        if warp_idx == self.compute_warp_base:
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_init(bar_empty + lane_idx, W._COMPUTE_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp_idx < W._A_LOADER_WARPS:
            weight_policy = W._l2_policy_evict_first()
            empty_phase = Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                W._issue_weight_tile(sA, weight, tidx, output_tile_idx, k_tile, stage, weight_policy, self.output_tile,
                                     self.k_tile, True)
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
        elif warp_idx < self.compute_warp_base:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            b_loader_threads = self.b_loader_warps * 32
            local_tid = tidx - W._A_LOADER_WARPS * 32
            copy_count = self.token_tile * self.k_tile // (8 * b_loader_threads)
            empty_phase = Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                for copy_idx in cutlass.range_constexpr(copy_count):
                    linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                    row = linear // self.k_tile
                    col = linear % self.k_tile
                    global_row = token_tile_idx * self.token_tile + row
                    if global_row < cute.size(activation, mode=[0]):
                        dst = (sB.iterator.raw_ptr() + stage * self.token_tile * self.k_tile + row * self.k_tile
                               + (col ^ ((row % 8) * 8)))
                        src = activation.iterator.raw_ptr() + activation.layout((global_row, k_tile * self.k_tile + col))
                        prims.cp_async_shared_global(dst, src, 16, "cg")
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
        else:
            mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
            compute_warp = warp_idx - self.compute_warp_base
            thr_mma = tiled_mma.get_slice(mma_tid)
            acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((self.output_tile, self.token_tile)), Float32)
            acc.fill(0.0)
            k_phases = self.k_tile // (W._COMPUTE_WARPS * W._MMA_SHAPE[2])
            m_iters = self.output_tile // W._MMA_SHAPE[0]
            n_iters = self.token_tile // W._MMA_SHAPE[1]
            a_offsets = tuple(
                tuple(W._a_fragment_offset(lane_idx, compute_warp, m_iter, phase, self.k_tile) for phase in range(k_phases))
                for m_iter in range(m_iters)
            )
            b_offsets = tuple(
                tuple(W._b_pair_offset(lane_idx, compute_warp, n_iter, pair, self.token_tile, self.k_tile)
                      for pair in range(k_phases // 2))
                for n_iter in range(n_iters)
            )
            a_stage_elems = self.output_tile * self.k_tile
            b_stage_elems = self.token_tile * self.k_tile
            full_phase = Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                stage = k_tile % self.stages
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                a_base = stage * a_stage_elems
                b_base = stage * b_stage_elems
                a_registers = tuple(
                    tuple(W._ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase]) for phase in range(k_phases))
                    for m_iter in range(m_iters)
                )
                b_registers = tuple(
                    tuple(W._ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair]) for pair in range(k_phases // 2))
                    for n_iter in range(n_iters)
                )
                for phase in cutlass.range_constexpr(k_phases):
                    for n_iter in cutlass.range_constexpr(n_iters):
                        packed_b = b_registers[n_iter][phase // 2]
                        b_offset = (phase % 2) * 2
                        for m_iter in cutlass.range_constexpr(m_iters):
                            acc_base = (m_iter * n_iters + n_iter) * 4
                            result = prims.mma_sync(
                                llvm.StructType.get_literal([Float32.mlir_type] * 4),
                                shape=W._MMA_SHAPE,
                                layout_a=prims.MMALayout.ROW,
                                layout_b=prims.MMALayout.COL,
                                operand_a=[a_registers[m_iter][phase][i].ir_value() for i in range(4)],
                                operand_b=[packed_b[b_offset + i].ir_value() for i in range(2)],
                                operand_c=[acc[acc_base + i].ir_value() for i in range(4)],
                                multiplicand_a_ptx_type=prims.MMAType.BF16,
                                multiplicand_b_ptx_type=prims.MMAType.BF16,
                            )
                            for i in cutlass.range_constexpr(4):
                                acc[acc_base + i] = Float32(llvm.extractvalue(Float32.mlir_type, result, [i]))
                if const_expr(reuse_stages):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(bar_empty + stage)
                if stage == self.stages - 1:
                    full_phase = full_phase ^ 1
            for value in cutlass.range_constexpr(values_per_lane):
                atom = value % 4
                fragment = value // 4
                m_iter = fragment // n_iters
                n_iter = fragment % n_iters
                feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * W._MMA_SHAPE[0]
                token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                partials[compute_warp * partial_stride + W._partial_offset(feature, token, self.token_tile)] = acc[value]
            prims.barrier_cta_sync(1, thread_count=W._COMPUTE_WARPS * 32)

        s0 = sA.iterator.toint()
        if warp_idx == self.compute_warp_base:
            final_acc = cute.make_rmem_tensor(cute.make_layout(values_per_lane), Float32)
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                total = Float32(0)
                for peer in cutlass.range_constexpr(W._COMPUTE_WARPS):
                    total = total + partials[peer * partial_stride + W._partial_offset(feature, token, self.token_tile)]
                final_acc[value] = total

            output_base = output_tile_idx * self.output_tile
            token_base = token_tile_idx * self.token_tile
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                if token_base + token < cute.size(output, mode=[0]):
                    output[token_base + token, output_base + feature] = final_acc[value].to(output.element_type)
            # TSEL2 fold: output_tile 32 -> value r is token r at feature lane. The row's bucket key of these 32
            # columns (the stored BF16's key), then the ticket.
            col = Int32(sp.col_base) + output_tile_idx * Int32(32) + lane_idx
            ok = Int32(cutlass.select_(col < Int32(sp.valid), Int32(1), Int32(0)))
            tile = Int32(sp.col_base // 32) + output_tile_idx
            for r in cutlass.range_constexpr(sp.rows):
                kr = _warp_max(_key_f32(final_acc[r], col + Int32(sp.start), ok))
                if lane_idx == 0:
                    _st_global_b64(Int64(sp.bk) + (Int64(r * NBS) + Int64(tile)) * Int64(8), kr)
            _fence_gpu()
            _syncwarp()
            if lane_idx == 0:
                _sts64(s0 + Int32(_S_TICKET), _arrive(Int64(sp.cnt)))

        _bar_all()
        frow, gen = _ticket_split(_lds64(s0 + Int32(_S_TICKET)), sp.total, sp.rows)
        if const_expr(not sp.select):
            frow = Int32(-1)
        if frow >= Int32(0):
            # one of the last `rows` arrivals: select row frow once every CTA of the launch pair has arrived
            if tidx == 0:
                _wait_all(Int64(sp.cnt), gen, sp.total)
            if tidx < Int32(KP):
                _sts64(s0 + Int32(_S_TB) + tidx * Int32(8), Int64(FLOOR))
                _sts64(s0 + Int32(_S_RS) + tidx * Int32(8), Int64(FLOOR))
            if tidx == 0:
                _sts32(s0 + Int32(_S_N2), Int32(0))
            _bar_all()
            # 1. this thread's 8 bucket keys; quarter-warp maxima
            keys = _ld8_keys(Int64(sp.bk) + (Int64(frow) * Int64(NBS) + Int64(tidx * Int32(8))) * Int64(8),
                             tidx * Int32(8), sp.total)
            gm = _max64(_max64(_max64(keys[0], keys[1]), _max64(keys[2], keys[3])),
                        _max64(_max64(keys[4], keys[5]), _max64(keys[6], keys[7])))
            qm = _quarter_max(gm)
            if lane_idx % Int32(8) == Int32(0):
                _sts64(s0 + Int32(_S_QM) + (warp_idx * Int32(4) + lane_idx // Int32(8)) * Int32(8), qm)
            _bar_all()
            # 2. L = the 20th largest quarter maximum
            if warp_idx == 0:
                lo = _l_rank(s0 + Int32(_S_QM), lane_idx)
                if lane_idx == 0:
                    _sts64(s0 + Int32(_S_L), lo)
            _bar_all()
            # 3. the buckets >= L, compacted
            kc = _keep_count(keys, _lds64(s0 + Int32(_S_L)))
            cnt = kc & Int32(255)
            incl = _warp_incl_scan(cnt)
            if lane_idx == Int32(31):
                _sts32(s0 + Int32(_S_WT) + warp_idx * Int32(4), incl)
            _bar_all()
            off = Int32(0)
            n1 = Int32(0)
            for u in cutlass.range_constexpr(SEL_THREADS // 32):
                wt = _lds32(s0 + Int32(_S_WT + 4 * u))
                off = off + Int32(cutlass.select_(Int32(u) < warp_idx, wt, Int32(0)))
                n1 = n1 + wt
            _store_kept(keys, kc, s0 + Int32(_S_SV) + (off + incl - cnt) * Int32(8))
            _bar_all()
            # 4. the top-K buckets, sorted
            _rank_place(s0 + Int32(_S_SV), n1, tidx, s0 + Int32(_S_TB))
            _bar_all()
            # 5. their columns >= T (the K-th bucket key), compacted
            tsh = _lds64(s0 + Int32(_S_TB + 8 * (K - 1)))
            row_base = output.iterator.toint() + (Int64(frow) * Int64(sp.ld) - Int64(sp.col_base)) * Int64(2)
            for q in cutlass.range_constexpr((K + 7) // 8):
                j = warp_idx + Int32(8 * q)
                jj = Int32(cutlass.select_(j < Int32(K), j, Int32(0)))
                tb = _lds64(s0 + Int32(_S_TB) + jj * Int32(8))
                tb = Int64(cutlass.select_(j < Int32(K), tb, Int64(FLOOR)))
                _append_warp(_col_key(tb, tsh, row_base, lane_idx, sp.start, sp.valid), s0 + Int32(_S_N2),
                             s0 + Int32(_S_CE))
            _bar_all()
            # 6. the row's top-K keys, sorted (FLOOR after them)
            _rank_place(s0 + Int32(_S_CE), _lds32(s0 + Int32(_S_N2)), tidx, s0 + Int32(_S_RS))
            _bar_all()
            # 7. push: word j of the run to every rank; the fold epoch tag for K1 (FOLD)
            if tidx < Int32(KP):
                _push(_lds64(s0 + Int32(_S_RS) + tidx * Int32(8)), gen, tidx, frow, sp.peers, sp.rank, sp.words,
                      self.rev, sp.state)
            if frow == Int32(0):
                if tidx == 0:
                    _st_tag(Int64(sp.tag), gen)
