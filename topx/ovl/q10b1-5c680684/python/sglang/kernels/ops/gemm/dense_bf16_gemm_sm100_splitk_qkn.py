# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""QKN1: the qkv_proj cluster split-K GEMM (dense_bf16_gemm_sm100_splitk, tactic 64,8,2,*) with the q/k GemmaRMSNorm,
NeoX RoPE, gate copy and new-K/V store of fused_qk_gemma_rmsnorm_rope_gate(kv_write) in its epilogue.

The output [rows, (2 qh + 2 kh) * 256] is q head h at 512 h, its gate at 512 h + 256, then k, then v: every 256-wide
span is four 64-wide CTA tiles (segments). The cluster grows from (1, 2) to (4, 2): the four segment owners of a span
are one cluster. The GEMM itself is unchanged (same tiles, same K split, same `own + peer` add), so qkv is bitwise the
served one. Each segment is one warp of the stock 128-thread Triton program, so an owner computes its warp partial of the
sum of squares with the stock lane tree, the owners exchange the four partials by DSMEM and each finishes the norm with
the stock op order (`(W0 + W2) + (W1 + W3)`, `rsqrt.approx.ftz(fma(1/256, S, eps))`, `bf16((inv * x) * (w + 1))`,
RoPE `fma(cos, a, -(sin * b))` / `fma(a, sin, cos * b)`, e4m3 satfinite): q_out, gate_out and the pool bytes are bitwise
the stock launch's. k_out is not written (no consumer at the E4M3 kv_write sites).
"""

from __future__ import annotations

import functools
import logging
import os

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk import (
    _AB_BUFFER_ALIGN_BYTES,
    _MAILBOX_ALIGN_BYTES,
    _MBARRIER_BYTES,
    _TMEM_POINTER_BYTES,
    SplitKDenseGemmKernel,
    SplitKTactic,
    _mbarrier_wait_acquire_cluster,
    _store_shared_remote_v4,
    _tcgen05_fence,
    _to_cute_swap,
    _validate_runtime_tensors,
    splitk_early_trigger,
    validate_tactic,
)

logger = logging.getLogger(__name__)

HEAD_DIM = 256
SEG = 64
ROT = 64
MAX_ROWS = 8


def _ir(x, cls, loc, ip):
    return cls(x).ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, cons, loc, ip, side=False):
    return llvm.inline_asm(ret, args, text, cons, has_side_effects=side, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _ldg_b32(gaddr, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_ir(gaddr, Int64, loc, ip)], "ld.global.b32 $0, [$1];", "=r,l", loc, ip, side=True))


@dsl_user_op
def _ldg_f32(gaddr, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(gaddr, Int64, loc, ip)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip, side=True))


@dsl_user_op
def _ldg_b64(gaddr, *, loc=None, ip=None):
    return Int64(_asm(T.i64(), [_ir(gaddr, Int64, loc, ip)], "ld.global.b64 $0, [$1];", "=l,l", loc, ip, side=True))


@dsl_user_op
def _stg_b32(gaddr, v, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(gaddr, Int64, loc, ip), _ir(v, Int32, loc, ip)],
         "{ st.global.b32 [$1], $2; mov.u32 $0, 0; }", "=r,l,r", loc, ip, side=True)


@dsl_user_op
def _stg_b16(gaddr, v, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(gaddr, Int64, loc, ip), _ir(v, Int32, loc, ip)],
         "{ .reg .b16 h; cvt.u16.u32 h, $2; st.global.b16 [$1], h; mov.u32 $0, 0; }", "=r,l,r", loc, ip, side=True)


@dsl_user_op
def _lds_b32(saddr, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_ir(saddr, Int32, loc, ip)], "ld.shared.b32 $0, [$1];", "=r,r", loc, ip, side=True))


@dsl_user_op
def _lds_f32(saddr, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(saddr, Int32, loc, ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc, ip, side=True))


@dsl_user_op
def _lds_b64(saddr, *, loc=None, ip=None):
    return Int64(_asm(T.i64(), [_ir(saddr, Int32, loc, ip)], "ld.shared.b64 $0, [$1];", "=l,r", loc, ip, side=True))


@dsl_user_op
def _sts_f32(saddr, v, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(saddr, Int32, loc, ip), _ir(v, Float32, loc, ip)],
         "{ st.shared.f32 [$1], $2; mov.u32 $0, 0; }", "=r,r,f", loc, ip, side=True)


@dsl_user_op
def _sts_b64(saddr, v, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(saddr, Int32, loc, ip), _ir(v, Int64, loc, ip)],
         "{ st.shared.b64 [$1], $2; mov.u32 $0, 0; }", "=r,r,l", loc, ip, side=True)


@dsl_user_op
def _st_async_f32(saddr, v, mbar, rank, *, loc=None, ip=None):
    """st.async of one f32 into the same smem offset of cluster CTA `rank`, 4 bytes credited to its mbarrier."""
    _asm(T.i32(), [_ir(saddr, Int32, loc, ip), _ir(v, Float32, loc, ip), _ir(mbar, Int32, loc, ip),
                   _ir(rank, Int32, loc, ip)],
         "{ .reg .b32 ra, rb, x; mapa.shared::cluster.u32 ra, $1, $4; mapa.shared::cluster.u32 rb, $3, $4; "
         "mov.b32 x, $2; st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], x, [rb]; mov.u32 $0, 0; }",
         "=r,r,f,r,r", loc, ip, side=True)


# The stock Triton kernel's instructions (QSA12 read the served PTX; its fold reproduced it bitwise).


@dsl_user_op
def _bf16x2_f32(word, *, loc=None, ip=None):
    res = _asm(llvm.StructType.get_literal([T.f32()] * 2), [_ir(word, Int32, loc, ip)],
               "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $2; cvt.f32.bf16 $0, lo; cvt.f32.bf16 $1, hi; }",
               "=f,=f,r", loc, ip)
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(2)]


@dsl_user_op
def _sq2(x0, x1, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(x0, Float32, loc, ip), _ir(x1, Float32, loc, ip)],
                        "{ .reg .f32 t; mul.rn.f32 t, $2, $2; fma.rn.f32 $0, $1, $1, t; }", "=f,f,f", loc, ip))


@dsl_user_op
def _bfly_add(v, off: int, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(v, Float32, loc, ip)],
                        "{ .reg .f32 o; shfl.sync.bfly.b32 o, $1, %d, 31, -1; add.rn.f32 $0, $1, o; }" % off,
                        "=f,f", loc, ip, side=True))


@dsl_user_op
def _shfl_bfly(v, off: int, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(v, Float32, loc, ip)], "shfl.sync.bfly.b32 $0, $1, %d, 31, -1;" % off,
                        "=f,f", loc, ip, side=True))


@dsl_user_op
def _add_rn(a, b, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(a, Float32, loc, ip), _ir(b, Float32, loc, ip)], "add.rn.f32 $0, $1, $2;",
                        "=f,f,f", loc, ip))


@dsl_user_op
def _inv_rms(s, eps, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(s, Float32, loc, ip), _ir(eps, Float32, loc, ip)],
                        "{ .reg .f32 one, d, r, v; mov.b32 one, 0f3F800000; mov.b32 d, 0f43800000; "
                        "div.approx.f32 r, one, d; fma.rn.f32 v, r, $1, $2; rsqrt.approx.ftz.f32 $0, v; }",
                        "=f,f,f", loc, ip))


@dsl_user_op
def _norm(inv, x, w, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(inv, Float32, loc, ip), _ir(x, Float32, loc, ip), _ir(w, Float32, loc, ip)],
                        "{ .reg .f32 a, b, c; .reg .b16 h; mul.rn.f32 a, $1, $2; add.rn.f32 b, $3, 0f3F800000; "
                        "mul.rn.f32 c, b, a; cvt.rn.bf16.f32 h, c; cvt.f32.bf16 $0, h; }", "=f,f,f,f", loc, ip))


@dsl_user_op
def _rope_first(cos, sin, a, b, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(x, Float32, loc, ip) for x in (cos, sin, a, b)],
                        "{ .reg .f32 p, o; .reg .b16 h; mul.rn.f32 p, $2, $4; neg.f32 p, p; fma.rn.f32 o, $1, $3, p; "
                        "cvt.rn.bf16.f32 h, o; cvt.f32.bf16 $0, h; }", "=f,f,f,f,f", loc, ip))


@dsl_user_op
def _rope_second(cos, sin, a, b, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(x, Float32, loc, ip) for x in (cos, sin, a, b)],
                        "{ .reg .f32 p, o; .reg .b16 h; mul.rn.f32 p, $1, $4; fma.rn.f32 o, $3, $2, p; "
                        "cvt.rn.bf16.f32 h, o; cvt.f32.bf16 $0, h; }", "=f,f,f,f,f", loc, ip))


@dsl_user_op
def _pack_bf16x2(f0, f1, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_ir(f0, Float32, loc, ip), _ir(f1, Float32, loc, ip)],
                      "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", loc, ip))


@dsl_user_op
def _e4m3x2(f0, f1, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_ir(f0, Float32, loc, ip), _ir(f1, Float32, loc, ip)],
                      "{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h, $2, $1; cvt.u32.u16 $0, h; }", "=r,f,f", loc, ip))


def _addr(t, crd):
    return (t.iterator + cute.crd2idx(crd, t.layout)).toint()


#: Named barriers (0 is __syncthreads): the owner's four epilogue warps after the tile transpose; warp 3's table
#: (positions -> cos / sin, write slots) handed to the epilogue warps.
_BAR_EPI = 1
_BAR_TAB = 2


class QknSplitKGemmKernel(SplitKDenseGemmKernel):
    """SplitKDenseGemmKernel (64 x 8 tile, split 2) in (4, 2) clusters with the qk-norm epilogue (module notes)."""

    def __init__(self, *, tactic: SplitKTactic, use_pdl: bool, early_trigger, qh: int, kh: int, eps: float,
                 k_strides, v_strides):
        super().__init__(tactic=tactic, use_pdl=use_pdl, has_bias=False, early_trigger=early_trigger)
        assert (tactic.mma_m, tactic.mma_n, tactic.split_k) == (SEG, MAX_ROWS, 2), tactic
        self.cluster_shape = (HEAD_DIM // SEG, tactic.split_k, 1)
        self.qh, self.kh, self.eps = qh, kh, eps
        self.k_strides, self.v_strides = k_strides, v_strides

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, qo: cute.Tensor, go: cute.Tensor,
                 kc: cute.Tensor, vc: cute.Tensor, loc: cute.Tensor, pos: cute.Tensor, ax: cute.Tensor,
                 cs: cute.Tensor, wq: cute.Tensor, wk: cute.Tensor, stream: _cuda.CUstream):
        self.kernel(a, b, c, qo, go, kc, vc, loc, pos, ax, cs, wq, wk).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mQo: cute.Tensor, mGo: cute.Tensor,
               mKc: cute.Tensor, mVc: cute.Tensor, mLoc: cute.Tensor, mPos: cute.Tensor, mAx: cute.Tensor,
               mCS: cute.Tensor, mWq: cute.Tensor, mWk: cute.Tensor):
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
        cl = cute.arch.block_in_cluster_idx()
        seg = cute.arch.make_warp_uniform(cl[0])
        split_rank = cute.arch.make_warp_uniform(cl[1])
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        span = bidx // (HEAD_DIM // SEG)
        rows = cute.size(mC, mode=[1])

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)

        def _bar():
            return cute_ext.allocate(
                cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES
            ).iterator

        bar_full = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_MBARRIER_BYTES
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_MBARRIER_BYTES
        ).iterator
        bar_tma_epilog = _bar()
        bar_mma_epilog = _bar()
        bar_tmem_alloc = _bar()
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=_TMEM_POINTER_BYTES
        ).iterator
        mailbox = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(self.mailbox_elements),
            alignment=_MAILBOX_ALIGN_BYTES,
        )
        bar_reduce = _bar()
        # QKN: the owner's bf16 tile (feature-major, as the output), the four segments' partial sums a row, warp 3's
        # table (cos [8][32], sin [8][32] fp32, write slot [8] int64), the partials' mbarrier.
        sX = cute_ext.allocate(
            mC.element_type,
            cute.AddressSpace.smem,
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
            alignment=128,
        )
        nmail = cute_ext.allocate(
            cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(4 * MAX_ROWS), alignment=128
        )
        stab = cute_ext.allocate(
            cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(2 * MAX_ROWS * 32 + 2 * MAX_ROWS), alignment=128
        )
        bar_norm = _bar()

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)
                cute.arch.mbarrier_init(bar_norm, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()

        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        cute.arch.cluster_wait()

        if warp_idx == 0:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_start,
                k_tile_count,
                True,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start,
                k_tile_count,
                False,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx == 3:
            self.table_warp(split_rank, seg, span, rows, stab, mLoc, mPos, mAx, mCS)
        else:
            self.qkn_epilog_warp(
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                warp_idx - 4,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
                seg,
                span,
                rows,
                sX,
                nmail,
                stab,
                bar_norm,
                mQo,
                mGo,
                mKc,
                mVc,
                mWq,
                mWk,
            )

    @cute.experimental.jit
    def table_warp(self, split_rank, seg, span, rows, stab, mLoc, mPos, mAx, mCS):
        """Warp 3 (idle in the served kernel), owners only: after the PDL wait, the rows' write slots and, at segment 0
        of a q / k span, cos / sin of every rotary pair at its row's position, into smem for the epilogue warps."""
        qh: cutlass.Constexpr = self.qh
        kh: cutlass.Constexpr = self.kh
        lane = cute.arch.lane_idx()
        tb = Int32(stab.iterator.toint())
        if split_rank == 0:
            nrm0 = (seg == 0) & ((span < 2 * qh) & (span % 2 == 0) | (span >= 2 * qh) & (span < 2 * qh + kh))
            axis = Int32(_ldg_b64(_addr(mAx, (lane,))))  # static (the module's axis map), read before the wait
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if lane < rows:
                _sts_b64(tb + 4 * (2 * MAX_ROWS * 32) + 8 * lane, _ldg_b64(_addr(mLoc, (lane,))))
            if nrm0:
                pv = [Int32(0)] * MAX_ROWS
                for r in cutlass.range_constexpr(MAX_ROWS):
                    pv[r] = Int32(_ldg_b64(_addr(mPos, (axis, cutlass.min(r, rows - 1)))))
                for r in cutlass.range_constexpr(MAX_ROWS):
                    if r < rows:
                        ca = _addr(mCS, (pv[r], lane))
                        _sts_f32(tb + 4 * (r * 32 + lane), _ldg_f32(ca))
                        _sts_f32(tb + 4 * (MAX_ROWS * 32 + r * 32 + lane), _ldg_f32(ca + 4 * 32))
            cute.arch.barrier_arrive(barrier_id=_BAR_TAB, number_of_threads=160, aligned=False)

    @cute.experimental.jit
    def qkn_epilog_warp(
        self,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        ew: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
        seg: cutlass.Int32,
        span: cutlass.Int32,
        rows: cutlass.Int32,
        sX,
        nmail,
        stab,
        bar_norm,
        mQo: cute.Tensor,
        mGo: cute.Tensor,
        mKc: cute.Tensor,
        mVc: cute.Tensor,
        mWq: cute.Tensor,
        mWk: cute.Tensor,
    ):
        qh: cutlass.Constexpr = self.qh
        kh: cutlass.Constexpr = self.kh
        lane = cute.arch.lane_idx()
        is_qg = span < 2 * qh
        head = span // 2
        is_q = is_qg & (span % 2 == 0)
        is_g = is_qg & (span % 2 == 1)
        is_k = (span >= 2 * qh) & (span < 2 * qh + kh)
        is_v = span >= 2 * qh + kh
        nrm = is_q | is_k
        kvh = Int32(cutlass.select_(is_k, span - 2 * qh, span - 2 * qh - kh))
        e = seg * SEG + 2 * lane  # this lane's two features in the span (the stock thread 64 seg + lane)
        # the norm weights (static), before anything waits
        wsel = Int64(cutlass.select_(is_q, _addr(mWq, (e,)), _addr(mWk, (e,))))
        wpair = _bf16x2_f32(_ldg_b32(wsel))

        # --- the served epilogue (TMEM -> registers, the peer's partial added, bf16, the qkv store) ---
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype, self.acc_dtype, epi_tile, False
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        sX_epi = cute.flat_divide(sX, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
        values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
        if split_rank != 0:
            for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                _store_shared_remote_v4(
                    rAcc[value_idx],
                    rAcc[value_idx + 1],
                    rAcc[value_idx + 2],
                    rAcc[value_idx + 3],
                    mailbox.iterator + (split_rank - Int32(1)) * values_per_peer + epi_tid * values_per_thread
                    + value_idx,
                    bar_reduce,
                    seg,  # the owner of this segment: cluster CTA (seg, 0)
                )
        else:
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, self.expected_transaction_bytes)
            _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
            for peer in cutlass.range_constexpr(self.split_k - 1):
                for value_idx in cutlass.range_constexpr(values_per_thread):
                    rAcc[value_idx] = rAcc[value_idx] + mailbox[
                        peer * values_per_peer + epi_tid * values_per_thread + value_idx
                    ]
            rD.store(rAcc.load().to(c_dtype))
            cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])

            # --- QKN: the tile through smem into the stock program's layout (warp ew: rows ew, ew + 4; lane: 2) ---
            cute_ext.partition_and_copy(thr_t2r, rD, sX_epi[None, None, 0, 0])
            cute.arch.barrier(barrier_id=_BAR_EPI, number_of_threads=128)
            sx = Int32(sX.iterator.toint())
            nm = Int32(nmail.iterator.toint())
            tb = Int32(stab.iterator.toint())
            bn = Int32(bar_norm.toint())
            xw = [Int32(0)] * 2
            xf = [Float32(0.0)] * 4
            pw = [Float32(0.0)] * 2
            for i in cutlass.range_constexpr(2):
                r = ew + 4 * i
                xw[i] = _lds_b32(sx + (r * SEG + 2 * lane) * 2)
                f = _bf16x2_f32(xw[i])
                xf[2 * i] = f[0]
                xf[2 * i + 1] = f[1]
                p = _sq2(f[0], f[1])
                p = _bfly_add(p, 16)
                p = _bfly_add(p, 8)
                p = _bfly_add(p, 4)
                p = _bfly_add(p, 2)
                pw[i] = _bfly_add(p, 1)
            if nrm:
                if lane == 0:
                    for i in cutlass.range_constexpr(2):
                        r = ew + 4 * i
                        if r < rows:
                            for d in cutlass.range_constexpr(1, 4):
                                _st_async_f32(nm + 4 * (seg * MAX_ROWS + r), pw[i], bn, (seg + d) % 4)
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_norm, 12 * rows)
                _mbarrier_wait_acquire_cluster(bar_norm, Int32(0))
            cute.arch.barrier(barrier_id=_BAR_TAB, number_of_threads=160)
            ks0, ks1 = self.k_strides
            vs0, vs1 = self.v_strides
            for i in cutlass.range_constexpr(2):
                r = ew + 4 * i
                if r < rows:
                    slot = _lds_b64(tb + 4 * (2 * MAX_ROWS * 32) + 8 * r)
                    if nrm:
                        w4 = [Float32(0.0)] * 4
                        for s in cutlass.range_constexpr(4):
                            w4[s] = Float32(cutlass.select_(seg == s, pw[i], _lds_f32(nm + 4 * (s * MAX_ROWS + r))))
                        inv = _inv_rms(_add_rn(_add_rn(w4[0], w4[2]), _add_rn(w4[1], w4[3])), Float32(self.eps))
                        b0 = _norm(inv, xf[2 * i], wpair[0])
                        b1 = _norm(inv, xf[2 * i + 1], wpair[1])
                        # RoPE at segment 0 (dims 0..63): pair (j, j + 32) is lanes (l, l + 16)
                        p0 = _shfl_bfly(b0, 16)
                        p1 = _shfl_bfly(b1, 16)
                        c0 = _lds_f32(tb + 4 * (r * 32 + (2 * lane) % 32))
                        c1 = _lds_f32(tb + 4 * (r * 32 + (2 * lane + 1) % 32))
                        s0 = _lds_f32(tb + 4 * (MAX_ROWS * 32 + r * 32 + (2 * lane) % 32))
                        s1 = _lds_f32(tb + 4 * (MAX_ROWS * 32 + r * 32 + (2 * lane + 1) % 32))
                        lo = lane < 16
                        r0 = Float32(cutlass.select_(lo, _rope_first(c0, s0, b0, p0), _rope_second(c0, s0, p0, b0)))
                        r1 = Float32(cutlass.select_(lo, _rope_first(c1, s1, b1, p1), _rope_second(c1, s1, p1, b1)))
                        o0 = Float32(cutlass.select_(seg == 0, r0, b0))
                        o1 = Float32(cutlass.select_(seg == 0, r1, b1))
                        if is_q:
                            _stg_b32(_addr(mQo, (r, head * HEAD_DIM + e)), _pack_bf16x2(o0, o1))
                        if is_k & (slot != 0):
                            _stg_b16(mKc.iterator.toint() + slot * ks0 + Int64(kvh * ks1 + e), _e4m3x2(o0, o1))
                    if is_g:
                        _stg_b32(_addr(mGo, (r, head * HEAD_DIM + e)), xw[i])
                    if is_v & (slot != 0):
                        _stg_b16(mVc.iterator.toint() + slot * vs0 + Int64(kvh * vs1 + e),
                                 _e4m3x2(xf[2 * i], xf[2 * i + 1]))


@cute.experimental.jit
def _bmm_qkn(gemm_op: cutlass.Constexpr, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, qo: cute.Tensor,
             go: cute.Tensor, kc: cute.Tensor, vc: cute.Tensor, loc: cute.Tensor, pos: cute.Tensor, ax: cute.Tensor,
             cs: cute.Tensor, wq: cute.Tensor, wk: cute.Tensor, stream: _cuda.CUstream):
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        qo, go, kc, vc, loc, pos, ax, cs, wq, wk, stream,
    )


@functools.lru_cache(maxsize=None)
def _zero_axis(device_index: int) -> torch.Tensor:
    return torch.zeros(ROT // 2, dtype=torch.int64, device=f"cuda:{device_index}")


def _sig(t: torch.Tensor):
    return (tuple(t.shape), tuple(t.stride()), t.dtype)


_COMPILED: dict = {}


def run_qkn_gemm(x, weight, qkv, q_out, gate_out, k_cache, v_cache, loc, positions, axis_map, cos_sin_cache,
                 q_weight, k_weight, eps, num_q_heads, num_kv_heads, tactic=SplitKTactic(64, 8, 2, 10), pdl=True):
    """qkv = x @ weight.T (bitwise the served split-K GEMM with `tactic`) and, from it, what
    fused_qk_gemma_rmsnorm_rope_gate(kv_write=(k_cache, v_cache, v, loc)) writes except k_out: q_out [rows, qh * 256]
    (normed + roped q), gate_out [rows, qh * 256], the k / v rows of every row with loc != 0 in the E4M3 pools.
    positions [rows] or [3, rows] (with axis_map [32]); cos_sin_cache [*, 64] fp32."""
    a, b = x, weight.T
    validate_tactic(tactic, *_validate_runtime_tensors(a, b, None, qkv))
    rows = x.shape[0]
    assert 1 <= rows <= MAX_ROWS and qkv.shape[1] == (2 * num_q_heads + 2 * num_kv_heads) * HEAD_DIM
    assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.shape[1] == ROT and cos_sin_cache.stride(1) == 1
    assert positions.dtype == torch.int64 and (axis_map is None or axis_map.dtype == torch.int64)
    assert q_out.is_contiguous() and gate_out.is_contiguous() and loc.dtype == torch.int64 and loc.numel() >= rows
    assert q_weight.dtype == k_weight.dtype == torch.bfloat16 and q_weight.is_contiguous() and k_weight.is_contiguous()
    dev = x.device
    pos2 = positions.view(1, -1) if positions.dim() == 1 else positions
    ax = _zero_axis(dev.index) if axis_map is None else axis_map
    kc = k_cache.view(torch.uint8).view(k_cache.shape[0], -1)
    vc = v_cache.view(torch.uint8).view(v_cache.shape[0], -1)
    with torch.cuda.device(dev):
        sw = _to_cute_swap(a, b, qkv, None)
        extra = (q_out, gate_out, kc, vc, loc, pos2, ax, cos_sin_cache, q_weight, k_weight)
        key = (dev.index, x.dtype, tactic, bool(pdl), sw[4], splitk_early_trigger(), num_q_heads, num_kv_heads,
               float(eps), tuple(k_cache.stride()[:2]), tuple(v_cache.stride()[:2])) + tuple(_sig(t) for t in extra)
        cargs = sw[:3] + tuple(from_dlpack(t, assumed_align=4 if t.element_size() < 8 else 8) for t in extra)
        fn = _COMPILED.get(key)
        stream = _cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        if fn is None:
            kern = QknSplitKGemmKernel(tactic=tactic, use_pdl=bool(pdl), early_trigger=splitk_early_trigger(),
                                       qh=num_q_heads, kh=num_kv_heads, eps=float(eps),
                                       k_strides=tuple(int(s) for s in k_cache.stride()[:2]),
                                       v_strides=tuple(int(s) for s in v_cache.stride()[:2]))
            fn = cute_ext.compile(_bmm_qkn, kern, *cargs, stream)
            _COMPILED[key] = fn
        fn(*cargs, stream)
    return qkv


def served_tactic(m: int, n: int, k: int):
    """The split-K tactic the served qkv_proj GEMM (unquant._bf16_gemm_dispatch_unpinned) runs at (m, n, k) when it is
    a (64, 8, 2, *) tactic of dense_bf16_gemm_sm100_splitk, else None (another route: bits would differ)."""
    from sglang.srt.layers.quantization import unquant as uq

    if uq._nitin_router_on or uq._sm107_smallm_on or not uq._enable_bf16_splitk_gemm:
        return None
    if not uq.use_bf16_splitk_gemm(m, n, k) or (m, n, k) in uq._BF16_WARP_SPLITK_TUNED_TACTICS:
        return None
    if uq._prefer_direct(m, n, k) or (m, n, k) not in uq._BF16_SPLITK_TUNED_TACTICS:
        return None
    tactic = uq._splitk_tactic(*uq._BF16_SPLITK_TUNED_TACTICS[(m, n, k)])
    ov = os.environ.get("SGLANG_KAUD1_SK_TACTIC")
    if ov:
        tactic = uq._kaud1_tactic(ov, (m, n, k), tactic)
    if (tactic.mma_m, tactic.mma_n, tactic.split_k) != (SEG, MAX_ROWS, 2):
        return None
    # _bf16_gemm_dispatch_impl's earlier routes take a key only when they list it (served C1 has GEMMTAC m 16/20 and TP1
    # pins on, neither listing the TP4 qkv at rows <= 8), so refuse per key, not whenever a route is on
    if uq._MID_ROWS_GEMM and uq.mid_plan(m, n, k) is not None:
        return None
    if uq._GEMMTAC is not None and (m, n, k) in uq._GEMMTAC._load():
        return None
    if uq._bf16_gemm_pins_on:
        from sglang.srt.layers import bf16_gemm_pins

        if (m, n, k) in bf16_gemm_pins._load().get("entries", {}):
            return None
    return tactic


_ENGAGED = []
_CHECKED: dict = {}  # rows -> the first eager call's qkv matched the stock qkv_proj bitwise
_STOCK: set = set()  # (rows, why) already logged: the key is on but this call keeps the stock route


def _stock(rows: int, why: str):
    if (rows, why) not in _STOCK:
        _STOCK.add((rows, why))
        logger.info("SGLANG_QKN1_EPI stock rows=%d why=%s", rows, why)
    return None


def prepare_qkn(attn, positions, hidden_states, kv_fold):
    """SGLANG_QKN1_EPI: forward_prepare_cuda_fused(kv_fold)'s (q, k, v, gate) from one launch, the q/k norm, RoPE, gate
    copy and new-K/V store in the qkv GEMM's epilogue (k is the raw k: no consumer reads it when the K/V are prestored).
    None keeps the stock GEMM + fused_qk_gemma_rmsnorm_rope_gate."""
    x, w = hidden_states, attn.qkv_proj.weight
    kc, vc, loc = kv_fold
    rows = x.shape[0]
    qh, kh = attn.num_heads, attn.num_kv_heads
    rot = attn.rotary_emb
    if not (x.dim() == 2 and 1 <= rows <= MAX_ROWS and x.dtype == w.dtype == torch.bfloat16 and x.is_contiguous()
            and attn.attn_output_gate and attn.head_dim == HEAD_DIM and rot.rotary_dim == ROT
            and getattr(attn.qkv_proj, "bias", None) is None and w.shape[0] == (2 * qh + 2 * kh) * HEAD_DIM
            and rot.cos_sin_cache.dtype == torch.float32 and loc.dtype == torch.int64
            and attn.q_norm.variance_epsilon == attn.k_norm.variance_epsilon):
        return _stock(rows, "shape") if rows <= MAX_ROWS else None  # prefill rows: no line per size
    tactic = served_tactic(rows, w.shape[0], w.shape[1])
    if tactic is None:
        return _stock(rows, "route")
    if _CHECKED.get(rows) is False:
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    if rows not in _CHECKED and capturing:
        return _stock(rows, "unchecked-under-capture")
    qkv = x.new_empty(rows, w.shape[0])
    q = x.new_empty(rows, qh * HEAD_DIM)
    gate = x.new_empty(rows, qh * HEAD_DIM)
    run_qkn_gemm(x, w, qkv, q, gate, kc, vc, loc, positions, rot.axis_map if positions.dim() == 2 else None,
                 rot.cos_sin_cache, attn.q_norm.weight.data, attn.k_norm.weight.data, attn.q_norm.variance_epsilon,
                 qh, kh, tactic)
    if rows not in _CHECKED:
        # once per row count, eager (the graph warmup): the GEMM must be the stock route's bits, else stay stock
        _CHECKED[rows] = bool(torch.equal(qkv.view(torch.int16), attn.qkv_proj(x)[0].view(torch.int16)))
        if not _CHECKED[rows]:
            logger.warning("SGLANG_QKN1_EPI rows=%d: qkv differs from the stock qkv_proj route; stock path kept", rows)
            return None
    if capturing and not _ENGAGED:  # the engagement gate's line: logged from inside a graph capture
        _ENGAGED.append(rows)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        logger.info("SGLANG_QKN1_EPI ENGAGED rank=%d rows=%d tactic=%s capturing=%s", rank, rows, tactic, capturing)
    _, k, v = qkv.split([2 * qh * HEAD_DIM, kh * HEAD_DIM, kh * HEAD_DIM], dim=-1)
    return q, k, v, gate
