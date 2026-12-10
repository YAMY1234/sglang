# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Exact scalar-score experiment: rotated TMEM/head-math epilogue.

The interior carries 32 high-half FP32 values and eight partial head sums.
The next tile's low-half TMEM load overlaps completion and storage of that
carry. Causal/partial-row edges use a separate masked path; the interior has
no score-validity guards. Scheduling follows the record's pair_rot idea.

IDX_SCORE_STORE_POLICY=cute|default|cs|cg; default uses inline PTX with the
default store policy. ``cute`` retains the ordinary CuTe store after hoisting
row bases. The remaining modes use running byte pointers, following the
record scorer's tile_pair pointer schedule. Scalar FP32 math remains default.

Pipeline/TMA scheduling and inline PTX helpers adapted from vLLM's record
specialized_prefill/indexer.py (99f1d10dacf740195b062e8fcfcba8bcc9530bb36fc75a94f37b3128e4a095a7).
This version uses FP8 MMA, the served FP32 four-chain head reduction, and
per-key FP32 scales. It writes only the upper 16 ordered score bits and
per-row histograms; full precision is recovered for the boundary bin.
The scorer's debug mode can write full FP32 scores for numerical validation.
"""
import functools
import os
import math
from functools import wraps

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.experimental import primitives as nvvm
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_fake_tensor, make_fake_stream

HEADS, DIM, TILE = 32, 128, 128
BQ = int(os.environ.get("IDX_CUTE_BQ", "8"))
REGS = int(os.environ.get("IDX_CUTE_REGS", "0"))
HIST_AGG = 0
STORE_POLICY = os.environ.get("IDX_SCORE_STORE_POLICY", "default")
if STORE_POLICY not in ("cute", "default", "cs", "cg"):
    raise ValueError(f"unknown IDX_SCORE_STORE_POLICY={STORE_POLICY}")
N = BQ * HEADS
KV_STAGES, Q_STAGES, ACC_STAGES = 4, 2, 2
EPI_WG = BQ // 2
PRODUCER = 4 * EPI_WG
MMA_WARP = PRODUCER + 1
THREADS = 32 * (MMA_WARP + 1)
TMEM_COLS = ACC_STAGES * N
S_BINS = 2048

def ptx(assembly, constraints, operands=(), result=None, *, effects, loc=None, ip=None):
    """One verbatim asm block; a tuple ``result`` (even a 1-tuple) returns a tuple."""
    if isinstance(result, tuple) and len(result) == 1:
        args = (assembly, constraints, operands, result[0])
        return (ptx(*args, effects=effects, loc=loc, ip=ip),)
    if result is None:
        ir_type = None
    elif isinstance(result, tuple):
        ir_type = llvm.StructType.get_literal([dtype.mlir_type for dtype in result])
    else:
        ir_type = result.mlir_type
    value = llvm.inline_asm(
        ir_type,
        [operand.ir_value(loc=loc, ip=ip) for operand in operands],
        assembly,
        constraints,
        has_side_effects=effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if result is None:
        return None
    if isinstance(result, tuple):
        return tuple(
            dtype(llvm.extractvalue(dtype.mlir_type, value, [i], loc=loc, ip=ip))
            for i, dtype in enumerate(result)
        )
    return result(value)


def asm(result=None, *, pure=False):
    """``f(*args) -> (code, constraints, operands[, result, pure])`` as one inline-PTX
    op. Pointer operands pass their address: 32-bit for "r" (shared), 64-bit for "l"."""

    def wrap(fn):
        @dsl_user_op
        @wraps(fn)
        def op(*args, loc=None, ip=None, **kwargs):
            code, constraints, operands, *rest = fn(*args, **kwargs)
            res, fx = (*rest, pure)[:2] if rest else (result, pure)
            kinds = [c for c in constraints.split(",") if c[:1] not in ("=", "~", "")]
            values = []
            for kind, v in zip(kinds, operands):
                if hasattr(v, "toint"):
                    v = v.toint(loc=loc, ip=ip)
                    v = Int32(v) if kind == "r" else v
                values.append(v)
            return ptx(code, constraints, values, res, effects=not fx, loc=loc, ip=ip)

        return op

    return wrap



@asm(Uint32)
def ld_shared_u32(address):
    return "ld.shared.b32 $0, [$1];", "=r,r,~{memory}", (Int32(address),)


@asm()
def st_shared_u32(address, value):
    return "st.shared.b32 [$0], $1;", "r,r,~{memory}", (Int32(address), Uint32(value))


@asm()
def tmem_ld32(taddr):
    """tcgen05.ld 32x32b.x32: 32 columns of this warp's 32 TMEM lanes (one per thread)."""
    regs = ",".join(f"${i}" for i in range(32))
    code = "tcgen05.ld.sync.aligned.32x32b.x32.b32 {" + regs + "}, [$32];"
    return code, ",".join(["=f"] * 32) + ",r,~{memory}", (Int32(taddr),), (Float32,) * 32


@asm()
def tmem_wait_n(*vals):
    """tcgen05.wait::ld, with the loaded registers tied through it."""
    n = len(vals)
    cons = ",".join(["=f"] * n) + "," + ",".join(str(i) for i in range(n))
    return "tcgen05.wait::ld.sync.aligned;", cons, tuple(vals), (Float32,) * n


@asm()
def fence_async_shared():
    return "fence.proxy.async.shared::cta;", "~{memory}", ()


@asm()
def red_shared(address, value):
    return "red.shared.add.u32 [$0], $1;", "r,r,~{memory}", (Int32(address), Uint32(value))

@asm()
def st_compact_u16_off(address, value, offset: int):
    # The record's b16 temporary avoids relying on relaxed 32-to-16-bit PTX
    # store operand typing. Cache operators affect eviction, not score bits.
    cache = "" if STORE_POLICY in ("cute", "default") else "." + STORE_POLICY
    code = ("{ .reg .b16 t; cvt.u16.u32 t, $1; st.global" + cache +
            ".b16 [$0+" + str(offset) + "], t; }")
    return code, "l,r,~{memory}", (Int64(address), Uint32(value))

@asm()
def red_shared_warp(address, bin, valid):
    """Exact warp histogram aggregation, as served fstk's warp_hist_add.

    Every lane must call this at a converged point. The ballot precedes the
    predicated match, so partial causal tiles name only participating lanes.
    """
    return ("{ .reg .pred pvalid, pleader; "
            ".reg .b32 active, peers, first, lane, lane_bit, count; "
            "setp.ne.u32 pvalid, $2, 0; "
            "vote.ballot.sync.b32 active, pvalid, 0xffffffff; "
            "mov.b32 peers, 0; "
            "@pvalid match.any.sync.b32 peers, $1, active; "
            "neg.s32 first, peers; and.b32 first, first, peers; "
            "mov.u32 lane, %laneid; shl.b32 lane_bit, 1, lane; "
            "setp.eq.u32 pleader, first, lane_bit; "
            "popc.b32 count, peers; "
            "@pleader red.shared.add.u32 [$0], count; }"), \
            "r,r,r,~{memory}", (Int32(address), Uint32(bin), Uint32(valid))

@asm()
def red_shared_warp_full(address, bin, valid):
    """Full-warp match with an invalid sentinel; no ballot/predicated match."""
    return ("{ .reg .pred pvalid, pleader; "
            ".reg .b32 match_key, peers, first, lane, lane_bit, count; "
            "setp.ne.u32 pvalid, $2, 0; "
            "selp.b32 match_key, $1, 0x80000000, pvalid; "
            "match.any.sync.b32 peers, match_key, 0xffffffff; "
            "neg.s32 first, peers; and.b32 first, first, peers; "
            "mov.u32 lane, %laneid; shl.b32 lane_bit, 1, lane; "
            "setp.eq.u32 pleader, first, lane_bit; "
            "and.pred pleader, pleader, pvalid; "
            "popc.b32 count, peers; "
            "@pleader red.shared.add.u32 [$0], count; }"), \
            "r,r,r,~{memory}", (Int32(address), Uint32(bin), Uint32(valid))

@asm(Float32, pure=True)
def ld_shared_f32(address):
    return "ld.shared.b32 $0, [$1];", "=f,r", (Int32(address),)

@asm()
def st_shared_f32(address, value):
    return "st.shared.b32 [$0], $1;", "r,f,~{memory}", (Int32(address), Float32(value))

@asm(Float32, pure=True)
def weighted_relu(a, w, acc):
    return ("{ .reg .f32 r; abs.f32 r, $1; add.rn.f32 r, r, $1; "
            "fma.rn.f32 $0, r, $2, $3; }"), "=f,f,f,f", (Float32(a), Float32(w), Float32(acc))

@asm(Float32, pure=True)
def finish_sum(a, b, c, d, scale):
    return ("{ .reg .f32 x,y; add.rn.f32 x, $1, $3; add.rn.f32 y, $2, $4; "
            "add.rn.f32 x, x, y; mul.rn.f32 x, x, 0f3f000000; mul.rn.f32 $0, x, $5; }"), \
            "=f,f,f,f,f,f", (Float32(a), Float32(b), Float32(c), Float32(d), Float32(scale))

@asm(Uint32, pure=True)
def ordered32(value):
    return ("{ .reg .b32 v,s; mov.b32 v, $1; "
            "shr.s32 s,v,31; or.b32 s,s,0x80000000; xor.b32 $0,v,s; }"), \
            "=r,f", (Float32(value),)

@cute.jit
def wg_sync(wg):
    cute.arch.barrier(barrier_id=2 + wg, number_of_threads=128)

def _qn_layout():
    return cute.make_layout((16, BQ, 2), stride=(1, HEADS, 16))

class IndexerScore:
    def __init__(self, ctas, debug=False, packed=False):
        if packed:
            raise ValueError("the rotated experiment is scalar FP32 only")
        self.ctas = ctas
        self.debug = debug
        self.packed = packed
        self.tiler = (TILE, N, DIM)

    @cute.jit
    def __call__(self, q, keys, scales, weights, row_len, items, n_items, row_base, logits, hist, full, stream):
        fp8 = cutlass.Float8E4M3FN
        nq, nk = q.shape[0], keys.shape[0]
        mQ = cute.make_tensor(cute.recast_ptr(q.iterator, dtype=fp8),
            cute.make_layout(((16, 2, nq // HEADS), DIM, 1),
                stride=((DIM, 16*DIM, HEADS*DIM), 1, nq*DIM)))
        mK = cute.make_tensor(cute.recast_ptr(keys.iterator, dtype=fp8),
            cute.make_layout((nk, DIM, 1), stride=(DIM, 1, nk*DIM)))
        mma = sm100_utils.make_trivial_tiled_mma(fp8, fp8,
            tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K, Float32,
            tcgen05.CtaGroup.ONE, (TILE, N))
        vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id.shape,))
        a_layout = sm100_utils.make_smem_layout_a(mma, self.tiler, fp8, KV_STAGES)
        b_layout = sm100_utils.make_smem_layout_b(mma, self.tiler, fp8, Q_STAGES)
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        b_one = cute.slice_(b_layout, (None, None, None, 0))
        tma_k, tma_k_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            sm100_utils.cluster_shape_to_tma_atom_A((1, 1), mma.thr_id),
            mK, a_one, self.tiler, mma, vmnk.shape)
        tma_q, tma_q_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B((1, 1), mma.thr_id),
            mQ, b_one, (TILE, _qn_layout(), DIM), mma, vmnk.shape)
        self.k_bytes = cute.size_in_bytes(fp8, a_one)
        self.q_bytes = cute.size_in_bytes(fp8, b_one)
        self.kernel(mma, tma_k, tma_k_tensor, tma_q, tma_q_tensor,
            a_layout, b_layout, scales, weights, row_len, items, n_items,
            row_base, logits, hist, full).launch(
                grid=[self.ctas,1,1], block=[THREADS,1,1], stream=stream)

    @cute.kernel
    def kernel(self, mma: cute.TiledMma, tma_k: cute.CopyAtom, mK: cute.Tensor,
               tma_q: cute.CopyAtom, mQ: cute.Tensor,
               a_layout: cute.ComposedLayout, b_layout: cute.ComposedLayout,
               scales: cute.Tensor, weights: cute.Tensor, row_len: cute.Tensor,
               items: cute.Tensor, n_items_t: cute.Tensor, row_base: cute.Tensor,
               logits: cute.Tensor, hist: cute.Tensor, full: cute.Tensor):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        @cute.struct
        class Storage:
            kv_full: cute.struct.MemRange[cutlass.Int64, KV_STAGES]
            kv_empty: cute.struct.MemRange[cutlass.Int64, KV_STAGES]
            q_full: cute.struct.MemRange[cutlass.Int64, Q_STAGES]
            q_empty: cute.struct.MemRange[cutlass.Int64, Q_STAGES]
            acc_full: cute.struct.MemRange[cutlass.Int64, ACC_STAGES]
            acc_empty: cute.struct.MemRange[cutlass.Int64, ACC_STAGES]
            tmem_hold: Int32
            row_end: cute.struct.MemRange[Int32, Q_STAGES*BQ]
            w: cute.struct.Align[cute.struct.MemRange[Float32, Q_STAGES*BQ*HEADS],16]
            hist: cute.struct.Align[cute.struct.MemRange[Uint32, BQ*S_BINS],16]
        smem = utils.SmemAllocator()
        st = smem.allocate(Storage)
        sA = smem.allocate_tensor(cutlass.Float8E4M3FN,a_layout.outer,1024,swizzle=a_layout.inner)
        sB = smem.allocate_tensor(cutlass.Float8E4M3FN,b_layout.outer,1024,swizzle=b_layout.inner)
        kv_full, kv_empty = st.kv_full.data_ptr(), st.kv_empty.data_ptr()
        q_full, q_empty = st.q_full.data_ptr(), st.q_empty.data_ptr()
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        end_a, w_a = st.row_end.data_ptr().toint(), st.w.data_ptr().toint()
        if tid == 0:
            for i in cutlass.range_constexpr(KV_STAGES):
                cute.arch.mbarrier_init(kv_full+i,1)
                cute.arch.mbarrier_init(kv_empty+i,1)
            for i in cutlass.range_constexpr(Q_STAGES):
                cute.arch.mbarrier_init(q_full+i,1)
                cute.arch.mbarrier_init(q_empty+i,1+4*EPI_WG)
            for i in cutlass.range_constexpr(ACC_STAGES):
                cute.arch.mbarrier_init(acc_full+i,1)
                cute.arch.mbarrier_init(acc_empty+i,4*EPI_WG)
            cute.arch.mbarrier_init_fence()
        if warp == PRODUCER:
            cpasync.prefetch_descriptor(tma_k)
            cpasync.prefetch_descriptor(tma_q)
        if warp == MMA_WARP:
            nvvm.tcgen05_alloc(st.tmem_hold.ptr, TMEM_COLS,
                is_exclusive=True, group=nvvm.CTAGroup.CTA_1)
            nvvm.tcgen05_relinquish_alloc_permit(group=nvvm.CTAGroup.CTA_1)
        cute.arch.sync_threads()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32,16,st.tmem_hold.ptr)
        acc_shape = mma.partition_shape_C(self.tiler[:2])
        acc_fake = mma.make_fragment_C(cute.append(acc_shape,ACC_STAGES))
        tAcc = cute.make_tensor(tmem_ptr,acc_fake.layout)
        n_items = n_items_t[0]
        if cutlass.const_expr(REGS > 0):
            if warp < PRODUCER:
                cute.arch.setmaxregister_increase(REGS)
            else:
                cute.arch.setmaxregister_decrease(24)
        if warp < PRODUCER:
            self.epilogue(tAcc, acc_full, acc_empty, q_full, q_empty,
                items,n_items,row_base,logits,hist,full,scales,
                end_a,w_a,st.hist.data_ptr().toint(),warp,tid,bid,lane)
        elif warp == PRODUCER:
            thr_mma = mma.get_slice(0)
            kv_stage,kv_ph,jq = Int32(0),Int32(0),Int32(0)
            for item in cutlass.range(bid,n_items,self.ctas,unroll=1):
                token0,ntok,key0,ntiles = items[item,0],items[item,1],items[item,2],items[item,3]
                qs=jq%Q_STAGES
                cute.arch.mbarrier_wait(q_empty+qs,((jq//Q_STAGES)&1)^1)
                if lane<BQ:
                    e=Int32(0)
                    if lane<ntok:
                        e=row_len[token0+lane]
                    st_shared_u32(end_a+(qs*BQ+lane)*4,Uint32(e))
                for i in cutlass.range_constexpr(BQ):
                    v=Float32(0)
                    if i<ntok:
                        v=weights[token0+i,lane]
                    st_shared_f32(w_a+(qs*BQ*HEADS+i*HEADS+lane)*4,v)
                fence_async_shared()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(q_full+qs,self.q_bytes)
                gQ=cute.local_tile(cute.domain_offset((token0*HEADS,0,0),mQ),
                    (_qn_layout(),DIM),(None,None,None))
                tQs,tQg=cpasync.tma_partition(tma_q,0,cute.make_layout(1),
                    cute.group_modes(sB,0,3),cute.group_modes(thr_mma.partition_B(gQ),0,3))
                cute.copy(tma_q,tQg[(None,0,0,0)],tQs[(None,qs)],tma_bar_ptr=q_full+qs)
                jq+=1
                gK=cute.local_tile(cute.domain_offset((key0,0,0),mK),
                    cute.slice_(self.tiler,(None,0,None)),(None,None,None))
                tKs,tKg=cpasync.tma_partition(tma_k,0,cute.make_layout(1),
                    cute.group_modes(sA,0,3),cute.group_modes(thr_mma.partition_A(gK),0,3))
                ntp=ntiles+(ntiles&1)
                for tt in cutlass.range(ntp,unroll=1):
                    t=cutlass.min(ntp-1-tt,ntiles-1)
                    cute.arch.mbarrier_wait(kv_empty+kv_stage,kv_ph^1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(kv_full+kv_stage,self.k_bytes)
                    cute.copy(tma_k,tKg[(None,t,0,0)],tKs[(None,kv_stage)],tma_bar_ptr=kv_full+kv_stage)
                    kv_stage+=1
                    if kv_stage==KV_STAGES:
                        kv_stage=Int32(0)
                        kv_ph=kv_ph^1
        elif warp == MMA_WARP:
            tCrA,tCrB=mma.make_fragment_A(sA),mma.make_fragment_B(sB)
            kv_stage,kv_ph,acc_ph,jq=Int32(0),Int32(0),Int32(0),Int32(0)
            for item in cutlass.range(bid,n_items,self.ctas,unroll=1):
                ntiles=items[item,3]
                qs=jq%Q_STAGES
                cute.arch.mbarrier_wait(q_full+qs,(jq//Q_STAGES)&1)
                for pair in cutlass.range((ntiles+1)//2,unroll=1):
                    for a in cutlass.range_constexpr(ACC_STAGES):
                        cute.arch.mbarrier_wait(acc_empty+a,acc_ph^1)
                        cute.arch.mbarrier_wait(kv_full+kv_stage,kv_ph)
                        mma.set(tcgen05.Field.ACCUMULATE,False)
                        for kb in cutlass.range_constexpr(cute.size(tCrA,mode=[2])):
                            cute.gemm(mma,tAcc[(None,None,None,a)],
                                tCrA[(None,None,kb,kv_stage)],tCrB[(None,None,kb,qs)],
                                tAcc[(None,None,None,a)])
                            mma.set(tcgen05.Field.ACCUMULATE,True)
                        with cute.arch.elect_one():
                            tcgen05.commit(kv_empty+kv_stage)
                            tcgen05.commit(acc_full+a)
                        kv_stage+=1
                        if kv_stage==KV_STAGES:
                            kv_stage=Int32(0)
                            kv_ph=kv_ph^1
                    acc_ph=acc_ph^1
                with cute.arch.elect_one():
                    tcgen05.commit(q_empty+qs)
                jq+=1
        cute.arch.sync_threads()
        if warp==MMA_WARP:
            nvvm.tcgen05_dealloc(nvvm.make_tmem_ptr(Int32(ld_shared_u32(st.tmem_hold.ptr.toint())),cutlass.Int8),
                TMEM_COLS,is_exclusive=True,group=nvvm.CTAGroup.CTA_1)

    @cute.jit
    def low_half(self, lo, w):
        acc=[[Float32(0) for _ in range(4)] for _ in range(2)]
        for j in cutlass.range_constexpr(2):
            for h in cutlass.range_constexpr(16):
                acc[j][h%4]=weighted_relu(lo[j*16+h],w[j][h],acc[j][h%4])
        return acc

    @cute.jit
    def high_half(self, hi, w, acc):
        for j in cutlass.range_constexpr(2):
            for h in cutlass.range_constexpr(16):
                acc[j][h%4]=weighted_relu(hi[j*16+h],w[j][16+h],acc[j][h%4])
        return acc

    @cute.jit
    def write_scores(self, edge: cutlass.Constexpr, acc, tile, ntok, tok, ntiles,
                     ends, rows, bases, p0, p1, lt, key0, scales, logits, full, hbase):
        ki=tile*TILE+lt
        ptrs=[p0,p1]
        scale=Float32(0)
        if cutlass.const_expr(edge):
            if tile<ntiles and ki<cutlass.max(ends[0],ends[1]):
                scale=scales[key0+ki]
        else:
            scale=scales[key0+ki]
        for j in cutlass.range_constexpr(2):
            if cutlass.const_expr(edge):
                if tok+j<ntok and tile<ntiles:
                    key=Uint32(0)
                    value=Float32(float('-inf'))
                    if ki<ends[j]:
                        value=finish_sum(*acc[j],scale)
                        key=ordered32(value)>>Uint32(16)
                        red_shared(hbase+(j*S_BINS+(key>>Uint32(5)))*4,1)
                    if cutlass.const_expr(STORE_POLICY == "cute"):
                        logits[bases[j]+ki]=cutlass.Int16(key)
                    else:
                        st_compact_u16_off(ptrs[j],key,0)
                    if cutlass.const_expr(self.debug):
                        full[bases[j]+ki]=value
            else:
                # The caller enters this specialization only for two valid
                # rows and tiles completely below both causal bounds.
                value=finish_sum(*acc[j],scale)
                key=ordered32(value)>>Uint32(16)
                red_shared(hbase+(j*S_BINS+(key>>Uint32(5)))*4,1)
                if cutlass.const_expr(STORE_POLICY == "cute"):
                    logits[bases[j]+ki]=cutlass.Int16(key)
                else:
                    st_compact_u16_off(ptrs[j],key,0)
                if cutlass.const_expr(self.debug):
                    full[bases[j]+ki]=value

    @cute.jit
    def edge_pair(self, tile_hi, ph, tm, acc_full, acc_empty, w,
                  ntok, tok, ntiles, ends, rows, bases, p0, p1, lt, key0,
                  scales, logits, full, hbase):
        for stage in cutlass.range_constexpr(ACC_STAGES):
            col=tm+stage*N
            cute.arch.mbarrier_wait(acc_full+stage,ph)
            lo=tmem_wait_n(*tmem_ld32(col))
            hi=tmem_ld32(col+16*BQ)
            acc=self.low_half(lo,w)
            hi=tmem_wait_n(*hi)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(acc_empty+stage)
            acc=self.high_half(hi,w,acc)
            self.write_scores(True,acc,tile_hi-stage,ntok,tok,ntiles,
                              ends,rows,bases,p0,p1,lt,key0,scales,logits,full,hbase)
            p0-=Int64(TILE*2)
            p1-=Int64(TILE*2)
        return p0,p1

    @cute.jit
    def start_carry(self, ph, tm, acc_full, acc_empty, w, hc, sc):
        """Prime interior stage 0; its high heads are finished by stage 1."""
        cute.arch.mbarrier_wait(acc_full,ph)
        lo=tmem_wait_n(*tmem_ld32(tm))
        hi=tmem_ld32(tm+16*BQ)
        acc=self.low_half(lo,w)
        hi=tmem_wait_n(*hi)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(acc_empty)
        for i in cutlass.range_constexpr(HEADS):
            hc[i]=hi[i]
        for j in cutlass.range_constexpr(2):
            for c in cutlass.range_constexpr(4):
                sc[j*4+c]=acc[j][c]

    @cute.jit
    def finish_carry(self, hc, sc, w, tile, ntok, tok, ntiles,
                     ends, rows, bases, p0, p1, lt, key0, scales, logits, full, hbase):
        hi=[hc[i] for i in range(HEADS)]
        acc=[[sc[j*4+c] for c in range(4)] for j in range(2)]
        acc=self.high_half(hi,w,acc)
        self.write_scores(False,acc,tile,ntok,tok,ntiles,ends,rows,bases,
                          p0,p1,lt,key0,scales,logits,full,hbase)

    @cute.jit
    def rotate_stage(self, stage: cutlass.Constexpr, ph, tm, acc_full, acc_empty,
                     hc, sc, w, carry_tile, ntok, tok, ntiles,
                     ends, rows, bases, p0, p1, lt, key0, scales, logits, full, hbase):
        """Load the next low half while finishing the preceding tile's tail."""
        col=tm+stage*N
        cute.arch.mbarrier_wait(acc_full+stage,ph)
        lo=tmem_ld32(col)
        self.finish_carry(hc,sc,w,carry_tile,ntok,tok,ntiles,
                          ends,rows,bases,p0,p1,lt,key0,scales,logits,full,hbase)
        lo=tmem_wait_n(*lo)
        hi=tmem_ld32(col+16*BQ)
        acc=self.low_half(lo,w)
        hi=tmem_wait_n(*hi)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(acc_empty+stage)
        for i in cutlass.range_constexpr(HEADS):
            hc[i]=hi[i]
        for j in cutlass.range_constexpr(2):
            for c in cutlass.range_constexpr(4):
                sc[j*4+c]=acc[j][c]
        return carry_tile-1,p0-Int64(TILE*2),p1-Int64(TILE*2)

    @cute.jit
    def epilogue(self,tAcc,acc_full,acc_empty,q_full,q_empty,items,n_items,row_base,
                 logits,hist,full,scales,end_a,w_a,hist_a,warp,tid,bid,lane):
        wg,lt,wq=warp//4,tid%128,warp%4
        tok=2*wg
        tm=Int32(tAcc.iterator.toint())+((wq*32)<<16)+tok*16
        hbase=hist_a+tok*S_BINS*4
        ph,jq=Int32(0),Int32(0)
        for item in cutlass.range(bid,n_items,self.ctas,unroll=1):
            token0,ntok,key0,ntiles=items[item,0],items[item,1],items[item,2],items[item,3]
            qs=jq%Q_STAGES
            for i in cutlass.range_constexpr(2*S_BINS//128):
                st_shared_u32(hbase+(i*128+lt)*4,Uint32(0))
            wg_sync(wg)
            cute.arch.mbarrier_wait(q_full+qs,(jq//Q_STAGES)&1)
            ends=[Int32(ld_shared_u32(end_a+(qs*BQ+tok+j)*4)) for j in range(2)]
            w=[[ld_shared_f32(w_a+(qs*BQ*HEADS+(tok+j)*HEADS+h)*4) for h in range(HEADS)] for j in range(2)]
            fence_async_shared()
            cute.arch.sync_warp()
            if lane==0:
                cute.arch.mbarrier_arrive(q_empty+qs)
            ntp=ntiles+(ntiles&1)
            npairs=ntp//2
            rows=[token0+tok,token0+tok+1]
            valid_rows=[tok<ntok,tok+1<ntok]
            base0,base1=Int64(0),Int64(0)
            if valid_rows[0]:
                base0=row_base[rows[0]]
            if valid_rows[1]:
                base1=row_base[rows[1]]
            bases=[base0,base1]
            first=Int64((ntp-1)*TILE+lt)*2
            p0=Int64(logits.iterator.toint())+base0*2+first
            p1=Int64(logits.iterator.toint())+base1*2+first
            full_tiles=Int32(0)
            if valid_rows[0] and valid_rows[1]:
                full_tiles=cutlass.min(ends[0],ends[1])//TILE
            n_edge=cutlass.min(cutlass.max(ntp+1-full_tiles,0)//2,npairs)
            for pair in cutlass.range(n_edge,unroll=1):
                p0,p1=self.edge_pair(ntp-1-2*pair,ph,tm,acc_full,acc_empty,w,
                                     ntok,tok,ntiles,ends,rows,bases,p0,p1,lt,key0,
                                     scales,logits,full,hbase)
                ph=ph^1
            if n_edge<npairs:
                hc=cute.make_rmem_tensor((HEADS,),Float32)
                sc=cute.make_rmem_tensor((8,),Float32)
                # Seed one actual tile rather than a dummy carry: every valid
                # key is emitted once, without a validity branch in the tail.
                carry_tile=ntp-1-2*n_edge
                self.start_carry(ph,tm,acc_full,acc_empty,w,hc,sc)
                carry_tile,p0,p1=self.rotate_stage(
                    1,ph,tm,acc_full,acc_empty,hc,sc,w,carry_tile,ntok,tok,ntiles,
                    ends,rows,bases,p0,p1,lt,key0,scales,logits,full,hbase)
                ph=ph^1
                for pair in cutlass.range(n_edge+1,npairs,unroll=1):
                    for stage in cutlass.range_constexpr(ACC_STAGES):
                        carry_tile,p0,p1=self.rotate_stage(
                            stage,ph,tm,acc_full,acc_empty,hc,sc,w,carry_tile,ntok,tok,ntiles,
                            ends,rows,bases,p0,p1,lt,key0,scales,logits,full,hbase)
                    ph=ph^1
                self.finish_carry(hc,sc,w,carry_tile,ntok,tok,ntiles,
                                  ends,rows,bases,p0,p1,lt,key0,scales,logits,full,hbase)
            wg_sync(wg)
            for j in cutlass.range_constexpr(2):
                if valid_rows[j]:
                    row=rows[j]
                    for i in cutlass.range_constexpr(S_BINS//128):
                        b=i*128+lt
                        hist[row,b]=Int32(ld_shared_u32(hbase+(j*S_BINS+b)*4))
            wg_sync(wg)
            jq+=1


def _fake(shape,dtype):
    stride=tuple(math.prod(shape[i+1:]) for i in range(len(shape)))
    return make_fake_tensor(dtype,shape,stride,assumed_align=16)

@functools.cache
def _compiled(ctas,debug,packed):
    n,t=cute.sym_int(),cute.sym_int()
    args=(_fake((cute.sym_int(),DIM),cutlass.Uint8),_fake((n,DIM),cutlass.Uint8),
          _fake((n,),Float32),_fake((t,HEADS),Float32),_fake((t,),Int32),
          _fake((cute.sym_int(),4),Int32),_fake((1,),Int32),
          _fake((t,),Int64),_fake((cute.sym_int(),),cutlass.Int16),
          _fake((t,S_BINS),Int32),_fake((cute.sym_int(),),Float32),make_fake_stream())
    return cute.compile(IndexerScore(ctas,debug,packed),*args,options='--enable-tvm-ffi')

class ScorePlan:
    """Prepared segmentation; construct outside timed calls / graph capture."""
    def __init__(self, starts, ends, device, packed=False):
        self.packed = packed
        starts,ends=list(map(int,starts)),list(map(int,ends))
        self.t=len(starts)
        items,bases,lengths=[],[],[]
        total=0
        i=0
        while i<self.t:
            end=i+1
            while end<min(i+BQ,self.t) and starts[end]==starts[i]:
                end+=1
            length=max(ends[j]-starts[j] for j in range(i,end))
            pitch=(length+TILE-1)//TILE*TILE
            items.append((i,end-i,starts[i],pitch//TILE))
            for j in range(i,end):
                bases.append(total)
                lengths.append(ends[j]-starts[j])
                total+=pitch
            i=end
        items.sort(key=lambda x:-x[3])
        self.items=torch.tensor(items,dtype=torch.int32,device=device).reshape(-1,4)
        self.n_items=torch.tensor([len(items)],dtype=torch.int32,device=device)
        self.row_base=torch.tensor(bases,dtype=torch.int64,device=device)
        self.row_len=torch.tensor(lengths,dtype=torch.int32,device=device)
        self.starts=torch.tensor(starts,dtype=torch.int32,device=device)
        self.logits=torch.empty(total,dtype=torch.int16,device=device)
        self.hist=torch.empty((self.t,S_BINS),dtype=torch.int32,device=device)
        self.empty=torch.empty(0,dtype=torch.float32,device=device)
        self.full=None

    def score(self,q,keys,scales,weights,debug=False):
        if debug and self.full is None:
            self.full=torch.empty(self.logits.shape,dtype=torch.float32,device=q.device)
        ctas=torch.cuda.get_device_properties(q.device).multi_processor_count
        _compiled(ctas,debug,self.packed)(q.view(torch.uint8).reshape(-1,DIM),keys.view(torch.uint8).reshape(-1,DIM),
            scales.reshape(-1),weights,self.row_len,self.items,self.n_items,self.row_base,self.logits,
            self.hist,self.full if debug else self.empty,torch.cuda.current_stream(q.device).cuda_stream)
        return self.logits,self.hist
