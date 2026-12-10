# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Exact four-lane FP32 head-chain scorer, 16 or 24 epilogue warps.

Each lane owns h%4 for two keys. A 16x128b.x8 TMEM load returns eight head
values for each key. XOR2 then XOR1 shuffles preserve served ((s0+s2)+(s1+s3)).
One store instruction uses chain lanes 0/2 for sixteen consecutive key scores.
All TMEM loads stay within the executing warp's assigned 32-row quarter.
IDX_CHAIN_EPI_WARPS=16|24; IDX_CHAIN_MAX_REGS defaults to 0|72 respectively.
The 24-warp build has 832 total threads; cap72 leaves room for the producer
and MMA warps. Actual CUBIN resources and spills must be inspected.

Derived from scorer_store_variant.py and the vLLM record pipeline:
specialized_prefill/indexer.py, SHA256
99f1d10dacf740195b062e8fcfcba8bcc9530bb36fc75a94f37b3128e4a095a7.
MMA K32 updates and all FP32 arithmetic stay in served order. GPU validation
is required before any accuracy or performance claim.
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
BQ = 8
REGS = int(os.environ.get("IDX_CUTE_REGS", "0"))
HIST_AGG = 0
STORE_POLICY = os.environ.get("IDX_SCORE_STORE_POLICY", "default")
if STORE_POLICY not in ("cute", "default", "cs", "cg"):
    raise ValueError(f"unknown IDX_SCORE_STORE_POLICY={STORE_POLICY}")
N = BQ * HEADS
KV_STAGES, Q_STAGES, ACC_STAGES = 4, 2, 2
EPI_WARPS = int(os.environ.get("IDX_CHAIN_EPI_WARPS", "16"))
if EPI_WARPS not in (16, 24):
    raise ValueError("IDX_CHAIN_EPI_WARPS must be 16 or 24")
EPI_WG = EPI_WARPS // 4
EPI_THREADS = EPI_WARPS * 32
MAX_BATCHES = 4 if EPI_WARPS == 16 else 3
MAX_REGS = int(os.environ.get("IDX_CHAIN_MAX_REGS", "0" if EPI_WARPS == 16 else "72"))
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

@asm()
def tmem_ld_chain(taddr):
    # Repetition r loads columns 4*r + lane%4. Registers 2*r/2*r+1
    # belong to TMEM rows lane//4 and lane//4+8 respectively.
    regs=",".join(f"${i}" for i in range(16))
    code="tcgen05.ld.sync.aligned.16x128b.x8.b32 {"+regs+"}, [$16];"
    return code, ",".join(["=f"]*16)+",r,~{memory}", (Int32(taddr),), (Float32,)*16


@asm(Float32)
def merge_head_chains(first, second, chain):
    # Lanes 0/1 form s0+s2 and s1+s3 for key0; lanes 2/3 do so
    # for key1. The second XOR gathers the other partial for each key.
    # Only even-chain results are stored. Keep this asm effectful so it
    # cannot sink into that divergent output branch: shuffles use fullmask.
    return ("{ .reg .f32 p,o0,o1,a,b,t; .reg .pred first_key; "
            "shfl.sync.bfly.b32 o0, $1, 2, 31, 0xffffffff; "
            "shfl.sync.bfly.b32 o1, $2, 2, 31, 0xffffffff; "
            "setp.lt.u32 first_key, $3, 2; "
            "selp.f32 a, $1, o1, first_key; "
            "selp.f32 b, o0, $2, first_key; "
            "add.rn.f32 p, a, b; "
            "shfl.sync.bfly.b32 t, p, 1, 31, 0xffffffff; "
            "add.rn.f32 $0, p, t; }"), "=f,f,f,r", (Float32(first),Float32(second),Int32(chain))


@asm(Float32, pure=True)
def finish_head_chains(total, scale):
    return ("{ .reg .f32 half; mul.rn.f32 half, $1, 0f3f000000; "
            "mul.rn.f32 $0, half, $2; }"), "=f,f,f", (Float32(total),Float32(scale))


@asm(Float32, pure=True)
def choose_f32(condition, yes, no):
    return ("{ .reg .pred p; setp.ne.u32 p, $3, 0; "
            "selp.f32 $0, $1, $2, p; }"), "=f,f,f,r", (Float32(yes),Float32(no),Int32(condition))


@asm(Int32, pure=True)
def choose_i32(condition, yes, no):
    return ("{ .reg .pred p; setp.ne.u32 p, $3, 0; "
            "selp.b32 $0, $1, $2, p; }"), "=r,r,r,r", (Int32(yes),Int32(no),Int32(condition))


@asm(Int64, pure=True)
def choose_i64(condition, yes, no):
    return ("{ .reg .pred p; setp.ne.u32 p, $3, 0; "
            "selp.b64 $0, $1, $2, p; }"), "=l,l,l,r", (Int64(yes),Int64(no),Int32(condition))


@cute.jit
def epi_sync():
    cute.arch.barrier(barrier_id=1, number_of_threads=EPI_THREADS)


@cute.jit
def wg_sync(wg):
    cute.arch.barrier(barrier_id=2 + wg, number_of_threads=128)

def _qn_layout():
    return cute.make_layout((16, 2, BQ), stride=(1, 16, HEADS))

class IndexerScore:
    def __init__(self, ctas, debug=False, packed=False):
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
    def epilogue(self,tAcc,acc_full,acc_empty,q_full,q_empty,items,n_items,row_base,
                 logits,hist,full,scales,end_a,w_a,hist_a,warp,tid,bid,lane):
        wg,wq,chain=warp//4,warp%4,lane%4
        # Partition sixteen (query, 16-row-half) tasks across warpgroups.
        # Every warp handles the same task within its own 32-row quarter.
        if cutlass.const_expr(EPI_WARPS == 16):
            batch0=wg*4
            batches=Int32(4)
        else:
            batch0=choose_i32(wg<4,wg*3,12+(wg-4)*2)
            batches=choose_i32(wg<4,Int32(3),Int32(2))
        query0=batch0//2
        query1=(batch0+batches-1)//2
        ph,jq=Int32(0),Int32(0)
        for item in cutlass.range(bid,n_items,self.ctas,unroll=1):
            token0,ntok,key0,ntiles=items[item,0],items[item,1],items[item,2],items[item,3]
            qs=jq%Q_STAGES
            for i in cutlass.range_constexpr((BQ*S_BINS+EPI_THREADS-1)//EPI_THREADS):
                index=i*EPI_THREADS+tid
                if index<BQ*S_BINS:
                    st_shared_u32(hist_a+index*4,Uint32(0))
            epi_sync()
            cute.arch.mbarrier_wait(q_full+qs,(jq//Q_STAGES)&1)
            end0=Int32(ld_shared_u32(end_a+(qs*BQ+query0)*4))
            end1=Int32(ld_shared_u32(end_a+(qs*BQ+query1)*4))
            w0=[ld_shared_f32(w_a+(qs*BQ*HEADS+query0*HEADS+chain+4*h)*4) for h in range(8)]
            w1=[ld_shared_f32(w_a+(qs*BQ*HEADS+query1*HEADS+chain+4*h)*4) for h in range(8)]
            base0,base1=Int64(0),Int64(0)
            if query0<ntok:
                base0=row_base[token0+query0]
            if query1<ntok:
                base1=row_base[token0+query1]
            fence_async_shared()
            cute.arch.sync_warp()
            if lane==0:
                cute.arch.mbarrier_arrive(q_empty+qs)
            ntp=ntiles+(ntiles&1)
            for pair in cutlass.range(ntp//2,unroll=1):
                for stage in cutlass.range_constexpr(ACC_STAGES):
                    tile=ntp-1-2*pair-stage
                    stage_tm=Int32(tAcc.iterator.toint())+stage*N+(wq*32<<16)
                    first_tm=stage_tm+((batch0%2)*16<<16)+(batch0//2)*HEADS
                    cute.arch.mbarrier_wait(acc_full+stage,ph)
                    values=tmem_wait_n(*tmem_ld_chain(first_tm))
                    for batch in cutlass.range_constexpr(MAX_BATCHES):
                        if batch<batches:
                            task=batch0+batch
                            query=task//2
                            next_values=tuple(Float32(0) for _ in range(16))
                            if batch+1<batches:
                                next_task=task+1
                                next_tm=stage_tm+((next_task%2)*16<<16)+(next_task//2)*HEADS
                                next_values=tmem_ld_chain(next_tm)
                            else:
                                # Every load has been waited before the last
                                # batch's math; MMA may reuse this TMEM stage.
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive(acc_empty+stage)
                            acc0,acc1=Float32(0),Float32(0)
                            for h in cutlass.range_constexpr(8):
                                weight=choose_f32(query==query0,w0[h],w1[h])
                                acc0=weighted_relu(values[2*h],weight,acc0)
                                acc1=weighted_relu(values[2*h+1],weight,acc1)
                            total=merge_head_chains(acc0,acc1,chain)
                            # Chain lanes 0 and 2 store keys 0..7 and 8..15,
                            # making one coalesced 32-byte sector per batch.
                            if chain%2==0 and query<ntok and tile<ntiles:
                                ki=tile*TILE+wq*32+(task%2)*16+lane//4+(chain//2)*8
                                end=choose_i32(query==query0,end0,end1)
                                base=choose_i64(query==query0,base0,base1)
                                value=Float32(float('-inf'))
                                key=Uint32(0)
                                if ki<end:
                                    value=finish_head_chains(total,scales[key0+ki])
                                    key=ordered32(value)>>Uint32(16)
                                    red_shared(hist_a+(query*S_BINS+(key>>Uint32(5)))*4,1)
                                if cutlass.const_expr(STORE_POLICY == "cute"):
                                    logits[base+ki]=cutlass.Int16(key)
                                else:
                                    addr=Int64(logits.iterator.toint())+(base+Int64(ki))*2
                                    st_compact_u16_off(addr,key,0)
                                if cutlass.const_expr(self.debug):
                                    full[base+ki]=value
                            if batch+1<batches:
                                values=tmem_wait_n(*next_values)
                ph=ph^1
            epi_sync()
            for i in cutlass.range_constexpr((BQ*S_BINS+EPI_THREADS-1)//EPI_THREADS):
                index=i*EPI_THREADS+tid
                query=index//S_BINS
                if index<BQ*S_BINS and query<ntok:
                    hist[token0+query,index%S_BINS]=Int32(ld_shared_u32(hist_a+index*4))
            epi_sync()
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
    options='--enable-tvm-ffi'
    if MAX_REGS>0:
        options+=f' --ptxas-options=--maxrregcount={MAX_REGS}'
    return cute.compile(IndexerScore(ctas,debug,packed),*args,options=options)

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
