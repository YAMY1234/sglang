# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""MOEC9 true-F (SGLANG_Q38_TRUEF=1 with SGLANG_Q38_FIN_F=1, q38_ab key, default off): the TEP4 verify MoE finalize
folded into the next read's down', as HCK2/HCK3 ARD does for the attention TP sum.

With F (MOEC8), the FC engine publishes every routed row and every rank's shared partial into the finalize ring
(hcpf_finred.Ring: [3 slots][14 sources = top-k 0..9, then shared of ranks 0..3][8 rows][2560] bf16, -0.0 = not ready)
and finred rebuilds each rank's partial, sums them, folds and stores y / combined / y_w / ss; the down' then waits for
finred. Here no finalize kernel runs. SplitKArdFKernel is ARD v2 (one vector per thread, every warp produces) whose
producer takes the finalize instead of the TP sum: in each split-K cluster CTA (branch b, chunk c) builds rank b's
partial for its chunk (the routed slots k with tid >> 7 == b in k order, bf16, then the gated shared partial of rank b,
bf16, +0.0 lanes as -0.0: finred / hcpf_finalize's arithmetic), sends it to the 3 sibling CTAs of chunk c through
DSMEM (st.async + mbarrier), sums the 4 partials in rank order (reduce_vec) and folds branch b into its B stages, then
ARD v2 as served (MMA, leaves, rstd, gate partials, epilogue). Bitwise finred -> down'.

The poll runs before the PDL wait (the ring is self-validating; R, the gate partials, the front's ids / weights and
the shared gate are read as finred reads them); every global store follows the wait (the FC engine's buffers may alias
ours until it completes). Each (branch, chunk) source set is read by the 5 M-tile CTAs; the last of them (a counter
per (chunk, branch)) restores the sentinel. Every spin is bounded (trap after ~2 s).
"""

from __future__ import annotations

import os

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.gemm import hcpf_ard as A
from sglang.kernels.ops.trtllm_cute import tep_allreduce as TA

_F_TOPK = 10
_F_SRC = 14
_F_MAXR = 8
_F_READERS = 5  # CTAs reading one (chunk, branch) source set: the 5 N tiles
_F_CNT_BYTES = 64  # 16 (chunk, branch) reader counters, then the zero region
_F_ZERO_SECTORS = 256
_F_CNT_WORDS = (_F_CNT_BYTES + 32 * _F_ZERO_SECTORS) // 4
_H = A._FOLD_HIDDEN
_HC = A._FOLD_HC


@dsl_user_op
def _ldcg_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(A._fasm(T.i32(), [addr.ir_value(loc=loc, ip=ip)], "ld.global.cg.s32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def _ldcg_bf16_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(A._fasm(T.f32(), [addr.ir_value(loc=loc, ip=ip)],
                           "{\n.reg .b16 h;\n.reg .b32 t;\nld.global.cg.b16 h, [$1];\ncvt.u32.u16 t, h;\n"
                           "shl.b32 t, t, 16;\nmov.b32 $0, t;\n}\n", "=f,l", loc, ip))


@dsl_user_op
def _ld_shared_v4_b32(addr: Int32, *, loc=None, ip=None):
    res = A._fasm(llvm.StructType.get_literal([T.i32()] * 4), [addr.ir_value(loc=loc, ip=ip)],
                  "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _st_async_v4_b32(w0: Int32, w1: Int32, w2: Int32, w3: Int32, smem_ptr: cute.Pointer, mbar_ptr: cute.Pointer,
                     peer: Int32, *, loc=None, ip=None) -> None:
    """Four words into a peer CTA's SMEM, crediting 16 bytes on its mbarrier (hcpf_ard._store_shared_remote_v4 for
    b32 words)."""
    llvm.inline_asm(
        None,
        [A._map_shared_rank(smem_ptr, peer, loc=loc, ip=ip).ir_value()]
        + [w.ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)]
        + [A._map_shared_rank(mbar_ptr, peer, loc=loc, ip=ip).ir_value()],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _ctz9(m: Int32, *, loc=None, ip=None) -> Int32:
    """Lowest set bit of m (9 when m == 0: a padding entry's index, never read)."""
    return Int32(A._fasm(T.i32(), [m.ir_value(loc=loc, ip=ip)],
                         "{\n.reg .b32 t;\nbrev.b32 t, $1;\nbfind.shiftamt.u32 $0, t;\nmin.u32 $0, $0, 9;\n}\n",
                         "=r,r", loc, ip))


@dsl_user_op
def _popc(m: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(A._fasm(T.i32(), [m.ir_value(loc=loc, ip=ip)], "popc.b32 $0, $1;", "=r,r", loc, ip))


_HZ = ("xor.b32 x, ${w}, 0x80008000;\nsub.u32 t, x, 0x00010001;\nlop3.b32 d, d, t, x, 0xF4;\n")  # d |= t & ~x


@dsl_user_op
def _poll_f(addrs, more: Int32, *, loc=None, ip=None):
    """Spin until this thread's ring vectors hold no -0.0 lane. addrs: the first 4 owned routed sources (compact,
    in k order; padding entries point at zeros), the shared source, then owned routed 5..10 (loaded only when
    `more` != 0, else read as 0). Every load of a round issues before any check; the check is predicate-free
    (a zero-half test on w ^ 0x80008000). Traps after ~2 s (timer read every 256 rounds). Returns 44 words."""
    assert len(addrs) == 11
    nw, mi = 44, 44 + 11
    ld = "ld.volatile.global.v4.b32 {{${0}, ${1}, ${2}, ${3}}}, [${4}];\n"
    loads = "".join(ld.format(4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3, nw + i) for i in range(5))
    loads += "".join("@pm " + ld.format(4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3, nw + i) for i in range(5, 11))
    text = ("{\n.reg .pred p, pm;\n.reg .b32 t, x, d, n;\n.reg .u64 g0, g1;\n"
            + f"setp.ne.u32 pm, ${mi}, 0;\n" + "".join(f"mov.b32 ${w}, 0;\n" for w in range(20, nw))
            + "mov.b32 n, 0;\nmov.u64 g0, %globaltimer;\nMOEC9F_POLL:\n" + loads + "mov.b32 d, 0;\n"
            + "".join(_HZ.format(w=w) for w in range(20)) + "@!pm bra MOEC9F_CHK;\n"
            + "".join(_HZ.format(w=w) for w in range(20, nw))
            + "MOEC9F_CHK:\nand.b32 d, d, 0x80008000;\nsetp.eq.u32 p, d, 0;\n@p bra MOEC9F_DONE;\n"
            + "add.u32 n, n, 1;\nand.b32 t, n, 255;\nsetp.ne.u32 p, t, 0;\n@p bra MOEC9F_POLL;\n"
            + "mov.u64 g1, %globaltimer;\nsub.u64 g1, g1, g0;\nsetp.gt.u64 p, g1, 2000000000;\n@p trap;\n"
            + "bra MOEC9F_POLL;\nMOEC9F_DONE:\n}\n")
    res = A._fasm(llvm.StructType.get_literal([T.i32()] * nw),
                  [a.ir_value(loc=loc, ip=ip) for a in addrs] + [more.ir_value(loc=loc, ip=ip)], text,
                  ",".join(["=r"] * nw + ["l"] * 11 + ["r"]), loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(nw)]


@dsl_user_op
def _rank_partial(more: Int32, wc, words, sg: Float32, *, loc=None, ip=None):
    """One rank's finalize partial for 8 columns, as hcpf_finalize's finalize_vec + push (and finred) form it:
    acc = sum over the owned k, in k order, of fma(row_k, w_k, acc) (fp32, from 0); routed = bf16(acc);
    P = bf16(fma(sg, shared, routed)); +0.0 lanes as -0.0 (Lamport::clear_pos_zero). wc: 10 fp32 weights in the
    _poll_f compact order (padding 0.0: fma(+0, +0, acc) == acc, acc is never -0.0), words: _poll_f's 44.
    Returns P as 4 bf16x2 words."""
    mi, w0, v0, si = 4, 5, 15, 59  # $0..$3 out, $4 more, $5..$14 wc, $15..$58 words, $59 sg
    vec = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10]  # compact entry -> vector slot of words (4 = the shared source)
    body = ("{\n.reg .pred pm, p;\n.reg .b32 t, m;\n.reg .f32 a<8>, x, y, u, v;\n"
            + f"setp.ne.u32 pm, ${mi}, 0;\n" + "".join(f"mov.f32 a{i}, 0f00000000;\n" for i in range(8)))
    for i in range(_F_TOPK):
        if i == 4:
            body += "@!pm bra MOEC9R_DONE;\n"
        for j in range(4):
            wd = v0 + 4 * vec[i] + j
            body += (f"shl.b32 t, ${wd}, 16;\nmov.b32 x, t;\nand.b32 t, ${wd}, 0xFFFF0000;\nmov.b32 y, t;\n"
                     f"fma.rn.f32 a{2 * j}, x, ${w0 + i}, a{2 * j};\nfma.rn.f32 a{2 * j + 1}, y, ${w0 + i}, a{2 * j + 1};\n")
    body += "MOEC9R_DONE:\n"
    for j in range(4):
        s = v0 + 16 + j
        body += (f"cvt.rn.bf16x2.f32 t, a{2 * j + 1}, a{2 * j};\n"
                 "shl.b32 m, t, 16;\nmov.b32 x, m;\nand.b32 m, t, 0xFFFF0000;\nmov.b32 y, m;\n"
                 f"shl.b32 m, ${s}, 16;\nmov.b32 u, m;\nand.b32 m, ${s}, 0xFFFF0000;\nmov.b32 v, m;\n"
                 f"fma.rn.f32 x, ${si}, u, x;\nfma.rn.f32 y, ${si}, v, y;\n"
                 "cvt.rn.bf16x2.f32 t, y, x;\n"
                 "and.b32 m, t, 0xFFFF;\nsetp.eq.u32 p, m, 0;\n@p or.b32 t, t, 0x8000;\n"
                 "and.b32 m, t, 0xFFFF0000;\nsetp.eq.u32 p, m, 0;\n@p or.b32 t, t, 0x80000000;\n"
                 f"mov.b32 ${j}, t;\n")
    body += "}\n"
    ops = ([more.ir_value(loc=loc, ip=ip)] + [w.ir_value(loc=loc, ip=ip) for w in wc]
           + [w.ir_value(loc=loc, ip=ip) for w in words] + [sg.ir_value(loc=loc, ip=ip)])
    res = A._fasm(llvm.StructType.get_literal([T.i32()] * 4), ops, body,
                  ",".join(["=r"] * 4 + ["r"] + ["f"] * _F_TOPK + ["r"] * 44 + ["f"]), loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


def _sum4(parts):
    """reduce_vec over the 4 rank partials in rank order (fp32, from partial 0), one rounding: y as 4 words."""
    out = []
    for j in range(4):
        lo, hi = TA._unpack_bf16x2(parts[0][j])
        for r in range(1, 4):
            v_lo, v_hi = TA._unpack_bf16x2(parts[r][j])
            lo = TA._add(lo, v_lo)
            hi = TA._add(hi, v_hi)
        out.append(TA._pack_bf16x2(lo, hi))
    return out


class SplitKArdFKernel(A.SplitKArd2Kernel):
    """ARD v2 whose producer takes the MoE finalize from the F ring (see the module comment). rank / npin as v2
    (rank is unused: every rank folds the same ring arithmetic)."""

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, f_rstd: cute.Tensor, f_inj: cute.Tensor,
                 f_part: cute.Tensor, f_yw: cute.Tensor, d_ring: cute.Tensor, d_tids: cute.Tensor,
                 d_wts: cute.Tensor, d_sg: cute.Tensor, d_res: cute.Tensor, d_pprev: cute.Tensor,
                 d_normw: cute.Tensor, d_comb: cute.Tensor, d_y: cute.Tensor, d_cnt: cute.Tensor,
                 stream: _cuda.CUstream):
        self.kernel(a, b, c, f_rstd, f_inj, f_part, f_yw, d_ring, d_tids, d_wts, d_sg, d_res, d_pprev, d_normw,
                    d_comb, d_y, d_cnt).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.launch_smem),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mRstd: cute.Tensor, mInj: cute.Tensor,
               mPart: cute.Tensor, mYw: cute.Tensor, dRing: cute.Tensor, dTids: cute.Tensor, dWts: cute.Tensor,
               dSg: cute.Tensor, dRes: cute.Tensor, dPprev: cute.Tensor, dNormw: cute.Tensor, dComb: cute.Tensor,
               dY: cute.Tensor, dCnt: cute.Tensor):
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tid = cute.arch.thread_idx()[0]

        sA = cute_ext.allocate(ab_dtype, cute.AddressSpace.smem,
                               sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
                               alignment=A._AB_BUFFER_ALIGN_BYTES)
        sB = cute_ext.allocate(ab_dtype, cute.AddressSpace.smem,
                               sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
                               alignment=A._AB_BUFFER_ALIGN_BYTES)
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)

        def _mbar(n):
            return cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(n),
                                     alignment=A._MBARRIER_BYTES).iterator

        bar_full = _mbar(stages)
        bar_empty = _mbar(stages)
        bar_tma_epilog = _mbar(1)
        bar_mma_epilog = _mbar(1)
        bar_tmem_alloc = _mbar(1)
        tmem_base_ptr = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1),
                                          alignment=A._TMEM_POINTER_BYTES).iterator
        mailbox = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(self.mailbox_elements),
                                    alignment=A._MAILBOX_ALIGN_BYTES)
        bar_reduce = _mbar(1)
        fold_tile = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem,
                                      cute.make_layout((self.cta_m, self.cta_n)), alignment=A._GATE_TILE_ALIGN_BYTES)
        fold_rstd = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(self.cta_n),
                                      alignment=A._GATE_TILE_ALIGN_BYTES)
        leaf = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem,
                                 cute.make_layout(self.fold_rows * A._FOLD_HIDDEN // 8), alignment=16)
        ssw = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(self.fold_rows * 16),
                                alignment=16)
        bar_ss = _mbar(1)
        # the 4 rank partials of this chunk: [rank][prod_rows * 80 vectors][4 words]
        pbuf = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem,
                                 cute.make_layout(4 * self.prod_rows * 80 * 4), alignment=16)
        bar_px = _mbar(1)
        rmask = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(8), alignment=16)

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)
                cute.arch.mbarrier_init(bar_ss, 1)
                cute.arch.mbarrier_init(bar_px, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        k_tile_start = split_rank * Int32(A._ARD_KT)
        cute.arch.cluster_wait()

        if warp_idx == 0:
            self.ard2_tma_a(bar_full, bar_empty, cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                            sA, cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"), k_tile_start)
        elif warp_idx == 2:
            cute.arch.alloc_tmem(256, tmem_base_ptr, is_two_cta=False)
            A._tcgen05_fence(before=True)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        self.ardf_produce(tid, sB, leaf, pbuf, bar_px, rmask, bar_full, mYw, bidx, split_rank, dRing, dTids, dWts,
                          dSg, dRes, dPprev, dNormw, dComb, dY, dCnt)
        if warp_idx == 0:
            self._drain_producer(bar_empty, Int32(1 ^ ((A._ARD_KT // stages) & 1)), Int32(A._ARD_KT))
        elif warp_idx == 1:
            self.ardf_counter(split_rank, mYw, rmask, dRing, dCnt)
        elif warp_idx == 2:
            self.ard2_mma(bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB, tmem_base_ptr,
                          acc_layout, self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]))
        elif warp_idx == 3:
            if bidx == 0:
                self.ard_gate_warp(fold_rstd, mRstd, mInj, mPart, mYw, split_rank, n_idx)
        elif warp_idx < 8:
            epi_tid = tid - 128
            self.ard2_rstd(epi_tid, leaf, ssw, bar_ss, fold_rstd, mYw, bidx, split_rank)
            self.epilog_warp(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                epi_tid,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
                mailbox,
                mC,
                mC,
                bidx,
                n_idx,
                mRstd,
                mRstd,
                fold_tile,
                fold_rstd,
            )

    @cute.experimental.jit
    def ardf_produce(self, tid, sB, leaf, pbuf, bar_px, rmask, bar_full, mYw, bidx, split_rank, dRing, dTids, dWts,
                     dSg, dRes, dPprev, dNormw, dComb, dY, dCnt):
        """Poll rank `branch`'s ring sources, build its partial, exchange the 4 partials within the chunk's 4 CTAs,
        sum, fold this branch into the B stages; then (after the PDL wait) the global stores and B-ready."""
        rows = cute.size(mYw, mode=[0])
        pt = cutlass.const_expr(self.threads_per_cta)
        fr = cutlass.const_expr(self.prod_rows)
        nv = cutlass.const_expr((fr * 80 + pt - 1) // pt)
        nz = cutlass.const_expr(A._ARD_KT * A._ARD_STAGE_BYTES // 16)
        branch = split_rank // _HC  # the HC branch of the fold and the rank of the partial built here
        chunk = split_rank % _HC
        h0 = chunk * 640
        sb0 = sB.iterator.toint()
        lf0 = leaf.iterator.toint()
        px0 = pbuf.iterator.toint()
        zero = Int32(0)
        for i in cutlass.range_constexpr((nz + pt - 1) // pt):
            z = tid + Int32(pt * i)
            if z < Int32(nz):
                if (z // Int32(8)) % Int32(8) >= rows:
                    A._st_shared_v4(sb0 + z * Int32(16), zero, zero, zero, zero)
        g0 = dRing.iterator.toint()
        t0 = dTids.iterator.toint()
        wt0 = dWts.iterator.toint()
        sg0 = dSg.iterator.toint()
        r0 = dRes.iterator.toint()
        p0 = dPprev.iterator.toint()
        w0 = dNormw.iterator.toint()
        c0 = dComb.iterator.toint()
        y0 = dY.iterator.toint()
        n0 = dCnt.iterator.toint()
        yw0 = mYw.iterator.toint()
        warp = tid // Int32(32)
        # zeros a thread reads for a padding entry: 32 B per warp, spread over _F_ZERO_SECTORS sectors
        zaddr = n0 + Int64(_F_CNT_BYTES) + Int64(((bidx * Int32(16) + split_rank) * Int32(pt // 32) + warp)
                                                  % Int32(_F_ZERO_SECTORS)) * Int64(32)
        oks, rws, kvs, cols, w1s = [], [], [], [], []
        for i in cutlass.range_constexpr(nv):
            v = tid + Int32(pt * i)
            ok = v < rows * Int32(80)
            row = cutlass.select_(ok, v // Int32(80), Int32(0))
            kv = v % Int32(80)
            col = h0 + kv * Int32(8)
            oks.append(ok)
            rws.append(row)
            kvs.append(kv)
            cols.append(col)
            w1s.append(A._ard_w1(w0, branch, col))
        # Read before the PDL wait, as finred reads them: R and the gate partials precede the FC engine; the front's
        # ids / weights precede the LL tile words the engine acquires before it triggers this grid (through L2);
        # the shared gate joins by a full graph edge.
        rvs, gs, ads, mores, wcs, sgs = [], [], [], [], [], []
        for i in cutlass.range_constexpr(nv):
            rvs.append(TA._ld_v4(r0 + ((Int64(rws[i]) * Int64(_HC) + Int64(branch)) * Int64(_H) + Int64(cols[i]))
                                 * Int64(2)))
            d = A._ard_gate_d(self.npin, p0, rws[i], branch)
            g = A._mul_rn(Float32(2.0), A._rcp_nr(d))
            bad = cutlass.select_(d < A.SIG_FAST_LIM, Int32(0), Int32(1))
            if bad != Int32(0):
                g = A._div_rn(Float32(2.0), d)
            gs.append(g)
            m = Int32(0)
            for k in cutlass.range_constexpr(_F_TOPK):
                e = _ldcg_s32(t0 + (Int64(rws[i]) * Int64(_F_TOPK) + Int64(k)) * Int64(4))
                m = m | cutlass.select_((e >> Int32(7)) == branch, Int32(1 << k), Int32(0))
            m = cutlass.select_(oks[i], m, Int32(0))
            if oks[i]:
                if kvs[i] == Int32(0):
                    rmask[rws[i]] = m  # the row's owned set, for the cleanup (warp 1 reads it after B-ready)
            cnt = _popc(m)
            vb = (Int64(rws[i]) * Int64(_H) + Int64(cols[i])) * Int64(2)
            ad, wc = [], []
            for c in cutlass.range_constexpr(_F_TOPK):
                k = _ctz9(m)
                m = m & (m - Int32(1))
                live = Int32(c) < cnt
                ad.append(cutlass.select_(live, g0 + Int64(k) * Int64(_F_MAXR * _H * 2) + vb, zaddr))
                w = _ldcg_bf16_f32(wt0 + (Int64(rws[i]) * Int64(_F_TOPK) + Int64(k)) * Int64(2))
                wc.append(cutlass.select_(live, w, Float32(0.0)))
            sh = g0 + (Int64(_F_TOPK + branch) * Int64(_F_MAXR * _H)) * Int64(2) + vb
            ads.append(ad[:4] + [cutlass.select_(oks[i], sh, zaddr)] + ad[4:])
            mores.append(cutlass.select_(cnt > Int32(4), Int32(1), Int32(0)))
            wcs.append(wc)
            sgs.append(A._ld_f32(sg0 + Int64(rws[i]) * Int64(4)))
        parts = []
        for i in cutlass.range_constexpr(nv):
            got = _poll_f(ads[i], mores[i])
            p = _rank_partial(mores[i], wcs[i], got, sgs[i])
            parts.append(p)
            if oks[i]:
                v = tid + Int32(pt * i)
                slot = pbuf.iterator + (branch * Int32(fr * 80) + v) * Int32(4)
                for sib in cutlass.range_constexpr(1, 4):
                    _st_async_v4_b32(p[0], p[1], p[2], p[3], slot, bar_px,
                                     ((branch + Int32(sib)) % Int32(_HC)) * Int32(_HC) + chunk)
        if tid == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(bar_px, rows * Int32(3 * 80 * 16))  # 3 siblings x 80 vectors
        A._mbarrier_wait_acquire_cluster(bar_px, Int32(0))
        ys = []
        for i in cutlass.range_constexpr(nv):
            v = cutlass.select_(oks[i], tid + Int32(pt * i), Int32(0))  # idle threads stay inside pbuf
            pr = []
            for r in cutlass.range_constexpr(4):
                lw = _ld_shared_v4_b32(px0 + (Int32(r * fr * 80) + v) * Int32(16))
                pr.append([cutlass.select_(branch == Int32(r), parts[i][j], lw[j]) for j in range(4)])
            ys.append(_sum4(pr))
        folds = []
        for i in cutlass.range_constexpr(nv):
            cw, ww, sq = A._ard_fold(gs[i], ys[i], rvs[i], w1s[i])
            folds.append((cw, ww))
            if oks[i]:
                row = rws[i]
                kv = kvs[i]
                kq = kv % Int32(16)
                boff = ((kv // Int32(16)) * Int32(A._ARD_STAGE_BYTES) + (kq // Int32(8)) * Int32(1024)
                        + row * Int32(128) + ((kq % Int32(8)) ^ row) * Int32(16))
                A._st_shared_v4(sb0 + boff, ww[0], ww[1], ww[2], ww[3])
                A._st_shared_f32(lf0 + (row * Int32(320) + chunk * Int32(80) + kv) * Int32(4), sq)
        # the FC engine's buffers may alias y / combined / y_w until it completes
        cute.arch.griddepcontrol_wait()
        if bidx == 0:
            for i in cutlass.range_constexpr(nv):
                if oks[i]:
                    if branch == 0:
                        o = ys[i]
                        TA._st_v4(y0 + (Int64(rws[i]) * Int64(_H) + Int64(cols[i])) * Int64(2), o[0], o[1], o[2], o[3])
                    cw, ww = folds[i]
                    goff = ((Int64(rws[i]) * Int64(_HC) + Int64(branch)) * Int64(_H) + Int64(cols[i])) * Int64(2)
                    TA._st_v4(c0 + goff, cw[0], cw[1], cw[2], cw[3])
                    TA._st_v4(yw0 + goff, ww[0], ww[1], ww[2], ww[3])
        A._fence_async_smem()
        A._bar_sync_n(A._ARD2_BAR_P, pt)  # every poll of this CTA is done; B stages and leaves are written
        if tid == Int32(0):
            for s in cutlass.range_constexpr(A._ARD_KT):
                cute.arch.mbarrier_arrive(bar_full + s)

    @cute.experimental.jit
    def ardf_counter(self, split_rank, mYw, rmask, dRing, dCnt):
        """Warp 1: the (chunk, branch) reader count (5 CTAs); the last reader restores the sentinel of the sources
        this set read (rank `branch`'s routed slots and its shared partial, this call's rows, this chunk). The owned
        sets come from smem (rmask, written by the producers before B-ready): no global loads on the kernel's tail."""
        rows = cute.size(mYw, mode=[0])
        fr = cutlass.const_expr(self.prod_rows)
        lane = cute.arch.lane_idx()
        branch = split_rank // _HC
        chunk = split_rank % _HC
        h0 = chunk * 640
        g0 = dRing.iterator.toint()
        n0 = dCnt.iterator.toint()
        ci = Int64(chunk * Int32(_HC) + branch) * Int64(4)
        last = Int32(0)
        if lane == Int32(0):
            old = A._atom_add_acq_rel(n0 + ci, Int32(1))
            last = cutlass.select_(old == Int32(_F_READERS - 1), Int32(1), Int32(0))
            if last != Int32(0):
                A._st_relaxed_b32(n0 + ci, Int32(0))
        last = cute.arch.shuffle_sync(last, 0)
        if last != Int32(0):
            sw = Int32(TA._SENTINEL_WORD)
            for row in cutlass.range_constexpr(fr):
                if Int32(row) < rows:
                    m = rmask[row]
                    for i in cutlass.range_constexpr(3):
                        v = lane + Int32(32 * i)
                        if v < Int32(80):
                            vb = (Int64(row * _H) + Int64(h0 + v * Int32(8))) * Int64(2)
                            for k in cutlass.range_constexpr(_F_TOPK):
                                if (m & Int32(1 << k)) != Int32(0):
                                    TA._st_v4_volatile(g0 + Int64(k * _F_MAXR * _H * 2) + vb, sw, sw, sw, sw)
                            TA._st_v4_volatile(g0 + Int64(_F_TOPK + branch) * Int64(_F_MAXR * _H * 2) + vb,
                                               sw, sw, sw, sw)


@cute.experimental.jit
def _bmm_fold_ardf(gemm_op: cutlass.Constexpr, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, rstd: cute.Tensor,
                   inj: cute.Tensor, part: cute.Tensor, yw: cute.Tensor, ring: cute.Tensor, tids: cute.Tensor,
                   wts: cute.Tensor, sg: cute.Tensor, res: cute.Tensor, pprev: cute.Tensor, normw: cute.Tensor,
                   comb: cute.Tensor, y: cute.Tensor, cnt: cute.Tensor, stream: _cuda.CUstream):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c, rstd, inj, part, yw, ring, tids, wts, sg, res, pprev, normw, comb, y, cnt, stream,
    )


_COMPILE_CACHE: dict = {}


def ardf_counter(device):
    """A zeroed int32 buffer: 16 (chunk, branch) reader counters (reset by each set's last reader), then 8 KB of
    zeros that padding entries read. One per rank and process, built outside graph capture."""
    return A._torch.zeros(_F_CNT_WORDS, dtype=A._torch.int32, device=device)


def run_splitk_dense_silu_ardf(ring_slot, tids, wts, sgate, res, pprev, normw, b, out, tactic: A.SplitKTactic,
                               scale: float, rstd, inject, part, yw, comb, y, cnt, *, eps: float, slots: int = 16,
                               compile_only: bool = False, warps: int | None = None):
    """true-F down': the F-form finalize of one MoE site from this rank's ring slot (ring_slot = Ring.buffer[slot],
    [14, 8, 2560] bf16; tids [rows, 10] int32 global expert ids; wts [rows, 10] bf16; sgate [rows] fp32) + the HC
    write-back (res = R, pprev = the gate partials it closes, normw = the next read's hc_norm) +
    run_splitk_dense_silu_fold. Writes y, comb, yw, rstd, part and out: bitwise hcpf_finred.finred -> the served
    down' (_run_mix). Rows 1..8; split_k 16, mma (64, 8)."""
    rows = tids.shape[0]
    m, n, k = A._validate_runtime_tensors(yw, b, None, out)
    A.validate_tactic(tactic, m, n, k)
    npin = pprev.shape[1] // _HC
    assert 1 <= rows <= 8 and k == _HC * _H and tactic.split_k == 16 and slots == 16
    assert ring_slot.shape == (_F_SRC, _F_MAXR, _H) and ring_slot.is_contiguous()
    assert tids.shape == (rows, _F_TOPK) and tids.is_contiguous() and wts.shape == (rows, _F_TOPK)
    assert wts.is_contiguous() and sgate.shape[0] == rows and sgate.is_contiguous()
    assert res.shape == (rows, k) and res.is_contiguous() and pprev.shape == (rows, npin * _HC) and npin in (8, 16)
    assert pprev.is_contiguous() and comb.shape == yw.shape == (rows, k) and y.shape == (rows, _H)
    assert cnt.numel() == _F_CNT_WORDS and rstd.shape == (rows, 4) and part.shape == (rows, 4 * slots)
    assert inject.shape == (4, k)
    cute_tensors = A._to_cute_swap(yw, b, out, None)
    rs = int(os.environ.get("SGLANG_Q38_HC_RS", "0"))
    sgf = int(os.environ.get("SGLANG_Q38_HC_SGF", "0"))
    fr = next(r for r in (1, 2, 4, 8) if r >= rows)
    nw = int(os.environ.get("SGLANG_Q38_ARD_W", "0")) if warps is None else int(warps)
    nw = nw or A.ard2_warps(rows)
    key = ("f", nw, rows, rs, sgf, npin, fr, yw.dtype, tactic, float(scale), float(eps), cute_tensors[4])
    compiled = _COMPILE_CACHE.get(key)
    torch = A._torch
    if compiled is None:
        kernel = SplitKArdFKernel(warps=nw, prod_rows=rows, rank=0, npin=npin, tactic=tactic, use_pdl=True,
                                  has_bias=False, epilogue_mode="silu", epilogue_scale=scale, fold_npp=10,
                                  fold_eps=eps, fold_slots=slots, fold_rows=fr, rs=rs, sgf=sgf)
        f32, bf, i32 = torch.float32, torch.bfloat16, torch.int32
        nn, kk = 8, A._CTA_K * 80

        def dyn(t, ld=1, al=16):
            return A._from_dlpack_dynamic(t, ld, al)

        reps = A._make_compile_repr_tensors(yw.dtype, False, *cute_tensors[4])[:3] + (
            dyn(torch.empty((nn, 4), dtype=f32, device="cuda")),
            dyn(torch.empty((4, kk), dtype=bf, device="cuda")),
            dyn(torch.empty((nn, 64), dtype=f32, device="cuda")),
            dyn(torch.empty((nn, kk), dtype=bf, device="cuda")),
            dyn(torch.empty((_F_SRC * _F_MAXR, _H), dtype=bf, device="cuda")),
            dyn(torch.empty((nn, _F_TOPK), dtype=i32, device="cuda"), 1, 4),
            dyn(torch.empty((nn, _F_TOPK), dtype=bf, device="cuda"), 1, 2),
            dyn(torch.empty((nn,), dtype=f32, device="cuda"), 0, 4),
            dyn(torch.empty((nn, kk), dtype=bf, device="cuda")),
            dyn(torch.empty((nn, npin * 4), dtype=f32, device="cuda")),
            dyn(torch.empty((kk,), dtype=bf, device="cuda"), 0),
            dyn(torch.empty((nn, kk), dtype=bf, device="cuda")),
            dyn(torch.empty((nn, _H), dtype=bf, device="cuda")),
            dyn(torch.empty((_F_CNT_WORDS,), dtype=i32, device="cuda"), 0),
        )
        stream = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled = cute_ext.compile(_bmm_fold_ardf, kernel, *reps, stream)
        _COMPILE_CACHE[key] = compiled
    if compile_only:  # eager warmup outside capture: an eager launch would wait for a publish that never comes
        return out
    stream = _cuda.CUstream(torch.cuda.current_stream(yw.device).cuda_stream)
    compiled(*cute_tensors[:3], A._from_dlpack_dynamic(rstd, 1, 16), A._from_dlpack_dynamic(inject, 1, 16),
             A._from_dlpack_dynamic(part, 1, 16), A._from_dlpack_dynamic(yw, 1, 16),
             A._from_dlpack_dynamic(ring_slot.view(_F_SRC * _F_MAXR, _H), 1, 16),
             A._from_dlpack_dynamic(tids, 1, 4), A._from_dlpack_dynamic(wts, 1, 2),
             A._from_dlpack_dynamic(sgate.view(-1), 0, 4), A._from_dlpack_dynamic(res, 1, 16),
             A._from_dlpack_dynamic(pprev, 1, 16), A._from_dlpack_dynamic(normw, 0, 16),
             A._from_dlpack_dynamic(comb, 1, 16), A._from_dlpack_dynamic(y, 1, 16), A._from_dlpack_dynamic(cnt, 0, 16),
             stream)
    return out
