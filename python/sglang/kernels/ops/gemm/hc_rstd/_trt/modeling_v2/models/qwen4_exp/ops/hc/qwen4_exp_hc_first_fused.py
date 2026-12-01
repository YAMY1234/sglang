# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""K18: the HC write-back fused into the first projection (`qwen4_exp_hc_first_rescale_tc` with
`qwen4_exp_hc_inject_rstd` folded in), one tcgen05 launch plus a Triton combine.

Each CTA pair takes a 256-row tile and a K range inside one stream (split = a multiple of C). Its
transform warps read the raw residual tile (TMA), the block output (ldg) and the stream's gate, form
combined = bf16(residual + gate * block) (the inject kernel's fma and rounding, so bitwise its
`hc_out`), write it to HBM, accumulate its fp32 sum of squares, and hand the MMA bf16(combined * (1 + w))
-- the normalized operand without the rstd factor, which is constant over the K range. The epilogue
stores the unscaled fp32 partial logits `[split, T, 352]` and the partial sums of squares
`[split, T]`; the combine forms rstd per (row, stream) from the summed squares and adds
`sum_s rstd_s * partial_s` in split order, then the activations. The rounding of the A operand moves
from bf16(c * rstd * (1 + w)) to bf16(c * (1 + w)) (rstd applied in fp32 after the GEMM).
"""

from __future__ import annotations

from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from sglang.kernels.ops.gemm.hc_rstd._trt.flashinfer_utils import get_env_enable_pdl
from sglang.kernels.ops.gemm.hc_rstd._trt.kernels.blackwell.custom_pipeline import PipelineTmaUmma, PipelineUmmaAsync
from sglang.kernels.ops.gemm.hc_rstd._trt.kernels.blackwell.utils import make_ptr
from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.catalog._op import Cell, OpWrapper
from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_inject_norm import (
    _bf16_hi,
    _bf16_lo,
    _bf16x2,
    _fma,
    _ldg_v4,
    _stg_v4,
)
from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_up_gate_mean import (
    _asm,
    _st_global_v4,
)

#: Programmatic dependent launch (sm_90+), off with TRTLLM_ENABLE_PDL=0.
_PDL = get_env_enable_pdl()
#: K18 bench-only toggles (wrong results): skip the block-output loads / the combined stores.
_DBG_NOY = os.environ.get("K18_DBG_NOY", "0") == "1"
_DBG_NOC = os.environ.get("K18_DBG_NOC", "0") == "1"
#: k blocks ahead that the TMA warp's lanes prefetch the residual / block-output lines into L2 (0 = off).
_PD = int(os.environ.get("K18_PD", "0"))
#: K18 bench-only: per-CTA wait/busy totals (globaltimer) after the sums of squares (`[grid, 16]` u64).
_TRACE = os.environ.get("K18_TRACE", "0") == "1"
#: K18: the last of a row tile's K-range units combines the partials in-kernel (no Triton combine).
_INK = os.environ.get("K18_INK", "0") == "1"
#: K18: with one unit a stream (split == C) the unit knows its rstd: it scales its partial and adds it into a
#: zeroed fp32 [T, 352] buffer with red.add (Q2: atomic order), and a small kernel applies the activations.
#: Bench-only and known wrong: ~2.7% of rows come out zero at 16314 / 16200 rows (not 16384 / 16128 / 12000);
#: unresolved, and it predates the balanced walk below (the host path no longer launches it).
_ATOM = os.environ.get("K18_ATOM", "0") == "1"

#: K a stage (one 128B-swizzled bf16 row of the operand tile).
BK = 64
#: Columns of the two MMAs a K step: 192 + 160 = 352 >= rank + C, the padded first
#: weight's columns the cuBLAS path multiplies (`hc_first_cols`). The 2-CTA atom needs
#: N / 2 a multiple of 16 per CTA, so two 176-column halves do not build.
NH0 = 192
NH1 = 160
NCOL = NH0 + NH1
#: Operand (A) ring depth: A is the DRAM stream (`hc_out`), B (the weight) comes from L2.
_A_STAGES = int(os.environ.get('K18_A_STAGES', '4'))  # residual + block-output stages (K18: the block output by TMA too)
_B_STAGES = int(os.environ.get('K18_B_STAGES', '4'))
#: Transform warp groups: group g transforms k blocks j = g (mod groups), so that many
#: k blocks are in flight in the transform at once (its per-k-block latency is what
#: bounds a single group).
_GROUPS = 2

@dsl_user_op
def _shfl_bfly(x, off, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(x), cutlass.Int32(off)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_global_v8(addr, w, *, loc=None, ip=None):
    """One 32-byte `st.global.v8.b32` (sm_100+): a full sector."""
    _asm(
        T.i32(),
        [cutlass.Int64(addr)] + [cutlass.Int32(x) for x in w],
        "{ st.global.v8.b32 [$1], {$2, $3, $4, $5, $6, $7, $8, $9}; mov.u32 $0, 0; }",
        "=r,l" + ",r" * 8,
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _fence_gpu(*, loc=None, ip=None):
    _asm(T.i32(), [], "{ fence.acq_rel.gpu; mov.u32 $0, 0; }", "=r", loc, ip, side_effects=True)


@dsl_user_op
def _atom_add1(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(T.i32(), [cutlass.Int64(addr)], "atom.acq_rel.gpu.global.add.u32 $0, [$1], 1;", "=r,l", loc, ip,
             side_effects=True)
    )


@dsl_user_op
def _stg_zero_u32(addr, *, loc=None, ip=None):
    _asm(T.i32(), [cutlass.Int64(addr)], "{ st.relaxed.gpu.global.u32 [$1], 0; mov.u32 $0, 0; }", "=r,l", loc, ip,
         side_effects=True)


@dsl_user_op
def _sts_i32(addr, x, *, loc=None, ip=None):
    _asm(T.i32(), [cutlass.Int32(addr), cutlass.Int32(x)], "{ st.shared.b32 [$1], $2; mov.u32 $0, 0; }", "=r,r,r",
         loc, ip, side_effects=True)


@dsl_user_op
def _lds_i32(addr, *, loc=None, ip=None):
    return cutlass.Int32(_asm(T.i32(), [cutlass.Int32(addr)], "ld.shared.b32 $0, [$1];", "=r,r", loc, ip,
                              side_effects=True))


@dsl_user_op
def _ldg_v4_f32(addr, *, loc=None, ip=None):
    ty = T.f32()
    res = _asm(
        llvm.StructType.get_literal([ty] * 4),
        [cutlass.Int64(addr)],
        "ld.relaxed.gpu.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
        side_effects=True,
    )
    return [cutlass.Float32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ldg_f32_relaxed(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(T.f32(), [cutlass.Int64(addr)], "ld.relaxed.gpu.global.f32 $0, [$1];", "=f,l", loc, ip, side_effects=True)
    )


@dsl_user_op
def _rsqrt(x, *, loc=None, ip=None):
    return cutlass.Float32(_asm(T.f32(), [cutlass.Float32(x)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _div_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(T.f32(), [cutlass.Float32(a), cutlass.Float32(b)], "div.rn.f32 $0, $1, $2;", "=f,f,f", loc, ip)
    )


@dsl_user_op
def _red_add_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Float32(a), cutlass.Float32(b), cutlass.Float32(c), cutlass.Float32(d)],
        "{ red.relaxed.gpu.global.add.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,l,f,f,f,f",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _gtime(*, loc=None, ip=None):
    return cutlass.Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc, ip, side_effects=True))


@dsl_user_op
def _stg_u64(addr, x, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Int64(x)],
        "{ st.global.u64 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,l",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _prefetch_l2(addr, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr)],
        "{ prefetch.global.L2 [$1]; mov.u32 $0, 0; }",
        "=r,l",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _sts_f32(addr, x, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(addr), cutlass.Float32(x)],
        "{ st.shared.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,f",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(T.f32(), [cutlass.Int32(addr)], "ld.shared.f32 $0, [$1];", "=f,r", loc, ip, side_effects=True)
    )


@dsl_user_op
def _stg_f32(addr, x, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Float32(x)],
        "{ st.global.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,f",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _lds_v4(addr, *, loc=None, ip=None):
    """16 bytes of shared memory. Side-effecting, so never moved across the barrier
    wait that makes them valid.
    """
    ty = T.i32()
    res = _asm(
        llvm.StructType.get_literal([ty] * 4),
        [cutlass.Int32(addr)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side_effects=True,
    )
    return [cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _sts_v4(addr, a, b, c, d, *, loc=None, ip=None):
    """16 bytes to shared memory."""
    _asm(
        T.i32(),
        [cutlass.Int32(addr)] + [cutlass.Int32(v) for v in (a, b, c, d)],
        "{ st.shared.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,r,r,r,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _ldg_f32(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int64(addr)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _bits(x, *, loc=None, ip=None):
    return cutlass.Int32(_asm(T.i32(), [cutlass.Float32(x)], "mov.b32 $0, $1;", "=r,f", loc, ip))


@dsl_user_op
def _mul(a, b, *, loc=None, ip=None):
    """`mul.rn.f32`: never contracted into an FMA, so the rounding is the norm's."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _add1(a, *, loc=None, ip=None):
    """`1 + a` in fp32 (`add.rn`): the grouped norm's `(1 + w)`."""
    return cutlass.Float32(
        _asm(T.f32(), [cutlass.Float32(a)], "add.rn.f32 $0, $1, 0f3F800000;", "=f,f", loc, ip)
    )


@dsl_user_op
def _sigmoid_fast(x, *, loc=None, ip=None):
    """1 / (1 + 2^(-x log2 e)) with ex2.approx and rcp.approx (two MUFU ops, no
    division).
    """
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(x)],
            "{ .reg .f32 t; mul.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
            "add.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_global_v2(addr, a, b, *, loc=None, ip=None):
    """8 bytes to global memory (a row's four bf16 injection weights)."""
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Int32(a), cutlass.Int32(b)],
        "{ st.global.v2.b32 [$1], {$2, $3}; mov.u32 $0, 0; }",
        "=r,l,r,r",
        loc,
        ip,
        side_effects=True,
    )


class HcFirstFusedKernel:
    """`low = silu(A @ first[:rank]^T / C)`, `inject = 2 sigmoid(A @ first[rank:rank+C]^T / C)`
    with `A = bf16(hc_out * rstd * (1 + w))` formed in the operand ring (`split == 1`), or the
    fp32 partial logits of K slice `sp` (`split > 1`).
    """

    def __init__(self, hc: int, hidden: int, rank: int, split: int, max_pairs: int = 106, eps: float = 1e-6):
        assert (hc * hidden) % BK == 0 and hidden % BK == 0 and (hc * hidden // BK) % split == 0
        assert split % hc == 0, "each CTA pair's K range inside one stream"
        assert rank + hc <= NCOL and rank % 16 == 0 and hc == 4
        self.hc, self.hidden, self.rank, self.split = hc, hidden, rank, split
        self.kt = hc * hidden // BK // split  # k blocks a unit
        assert self.kt % 2 == 0, "the transform groups alternate k blocks across units"
        # Persistent: at most this many CTA pairs, each walking units (row tile, K range) pair, pair + P, ...
        self.max_pairs = max_pairs
        self.eps = eps
        self.num_stages = _A_STAGES
        self.num_b_stages = _B_STAGES
        self.groups = _GROUPS
        self.acc_dtype = cutlass.Float32
        self.io_dtype = cutlass.BFloat16
        self.cta_group = tcgen05.CtaGroup.TWO
        self.cluster_shape_mn = (2, 1)
        self.mma_tiler = (256, NH0, BK)
        self.mma_tiler1 = (256, NH1, BK)
        # transform / epilogue warps (K18: 16 by default -- the fused transform's per-stage latency bounds the
        # operand ring; the epilogue uses the first 8)
        self.tw = int(os.environ.get("K18_TW", "16"))
        self.mma_warp_id = self.tw
        self.tma_warp_id = self.tw + 1
        self.tmb_warp_id = self.tw + 2
        self.threads_per_cta = 32 * (self.tw + 3)
        self.epi_bar_id = 1
        self.tmem_bar_id = 2

    def _setup(self):
        k_major = utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = utils.sm100.make_trivial_tiled_mma(
            self.io_dtype,
            self.io_dtype,
            k_major,
            k_major,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )
        tiled_mma1 = utils.sm100.make_trivial_tiled_mma(
            self.io_dtype,
            self.io_dtype,
            k_major,
            k_major,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler1[:2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.a_smem_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_stages
        )
        self.b_smem_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_b_stages
        )
        self.b1_smem_staged = utils.sm100.make_smem_layout_b(
            tiled_mma1, self.mma_tiler1, self.io_dtype, self.num_b_stages
        )
        self.num_tmem_cols = 512
        return tiled_mma, tiled_mma1

    @cute.jit
    def __call__(
        self,
        m: cutlass.Int32,
        hc_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        gate: cute.Tensor,
        b_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        ss_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        low_ptr: cute.Pointer,
        tot_ptr: cute.Pointer,
        rstd_ptr: cute.Pointer,
        cnt_ptr: cute.Pointer,
        part2_ptr: cute.Pointer,
        ss2_ptr: cute.Pointer,
        rounds: cutlass.Int32,
        sub_s: cutlass.Int32,
        n_sub: cutlass.Int32,
        grid_pairs: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        width = self.hc * self.hidden
        tiled_mma, tiled_mma1 = self._setup()
        a = cute.make_tensor(hc_ptr, cute.make_layout((m, width, 1), stride=(width, 1, 0)))
        b = cute.make_tensor(b_ptr, cute.make_layout((NH0, width, 1), stride=(width, 1, 0)))
        b1 = cute.make_tensor(
            b_ptr + NH0 * width, cute.make_layout((NH1, width, 1), stride=(width, 1, 0))
        )
        a_one = cute.slice_(self.a_smem_staged, (None, None, None, 0))
        # The raw A tile of a CTA: a plain 1-CTA TMA into the operand stage, transformed
        # in place.
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(),
            a,
            a_one,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_one = cute.slice_(self.b_smem_staged, (None, None, None, 0))
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_one, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b1_one = cute.slice_(self.b1_smem_staged, (None, None, None, 0))
        tma_atom_b1, tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b1, b1_one, self.mma_tiler1, tiled_mma1, self.cluster_layout_vmnk.shape
        )
        self.a_bytes = cute.size_in_bytes(self.io_dtype, a_one)
        # The block output's 128 x 64 tile of the same k block (column k mod H), same smem layout as A.
        ymat = cute.make_tensor(y_ptr, cute.make_layout((m, self.hidden, 1), stride=(self.hidden, 1, 0)))
        tma_atom_y, tma_y = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(),
            ymat,
            a_one,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        # Both MMAs' B, both CTAs of the pair.
        self.b_bytes = (
            cute.size_in_bytes(self.io_dtype, b_one) + cute.size_in_bytes(self.io_dtype, b1_one)
        ) * 2
        pairs = (m + 255) // 256
        self.kernel(
            tiled_mma,
            tiled_mma1,
            tma_atom_a,
            tma_a,
            tma_atom_y,
            tma_y,
            tma_atom_b,
            tma_b,
            tma_atom_b1,
            tma_b1,
            w_ptr.toint(),
            hc_ptr.toint(),
            gate.iterator.toint(),
            out_ptr.toint(),
            ss_ptr.toint(),
            y_ptr.toint(),
            c_ptr.toint(),
            low_ptr.toint(),
            tot_ptr.toint(),
            rstd_ptr.toint(),
            cnt_ptr.toint(),
            part2_ptr.toint(),
            ss2_ptr.toint(),
            rounds,
            sub_s,
            n_sub,
            m,
            self.cluster_layout_vmnk,
            self.a_smem_staged,
            self.b_smem_staged,
            self.b1_smem_staged,
        ).launch(
            grid=[2 * grid_pairs, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=_PDL,
        )

    def _item(self, it, pair, npairs, rounds, sub_s):
        """(row tile, stream, k blocks, part, first k block) of this pair's item `it`."""
        is_sub = 1 + ((it - rounds) >> 31)
        u_full = pair + it * npairs
        uu = rounds * npairs + pair // sub_s
        uq = u_full + is_sub * (uu - u_full)
        b = uq % self.hc
        nk = self.kt + is_sub * (self.kt // sub_s - self.kt)
        sub = is_sub * (pair % sub_s)
        return uq // self.hc, b, nk, sub, b * self.kt + sub * nk

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma1: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_y: cute.CopyAtom,
        mY_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_b1: cute.CopyAtom,
        mB1_nkl: cute.Tensor,
        w_base: cutlass.Int64,
        r_base: cutlass.Int64,
        gate_base: cutlass.Int64,
        out_base: cutlass.Int64,
        ss_base: cutlass.Int64,
        y_base: cutlass.Int64,
        c_base: cutlass.Int64,
        low_base: cutlass.Int64,
        tot_base: cutlass.Int64,
        rstd_base: cutlass.Int64,
        cnt_base: cutlass.Int64,
        part2_base: cutlass.Int64,
        ss2_base: cutlass.Int64,
        rounds: cutlass.Int32,
        sub_s: cutlass.Int32,
        n_sub: cutlass.Int32,
        m: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_staged: cute.ComposedLayout,
        b_smem_staged: cute.ComposedLayout,
        b1_smem_staged: cute.ComposedLayout,
    ):
        hc, hid, rank, split = self.hc, self.hidden, self.rank, self.split
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        v = bid % 2
        is_leader = v == 0
        pair = bid // 2
        gdx, _, _ = cute.arch.grid_dim()
        npairs = gdx // 2
        # K18 balanced walk (split == C): `rounds` rounds of whole-stream units u = pair + i * npairs, then the
        # leftover units cut into `sub_s` K parts, one part per pair (pairs < n_sub).
        n_items = rounds - ((pair - n_sub) >> 31)
        full_rows = rounds * npairs * 64
        lrows = ((m + 255) // 256) * 256 - full_rows
        tr_base = ((ss_base + cutlass.Int64(split) * m * 4 + 7) // 8) * 8 + cutlass.Int64(bid) * 128
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord = cluster_layout_vmnk.get_flat_coord(cta_rank)
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_y)
        if warp_idx == self.tmb_warp_id:
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_b1)

        @cute.struct
        class SharedStorage:
            raw_full: cute.struct.MemRange[cutlass.Int64, self.num_stages]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.num_b_stages * 2]
            a_mbar: cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            ss_buf: cute.struct.MemRange[cutlass.Float32, 128]
            flag_buf: cute.struct.MemRange[cutlass.Int32, 4]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        # Raw tile landed (TMA transaction count), per CTA: the transform warps wait on it.
        raw_full = storage.raw_full.data_ptr()
        if warp_idx == self.tma_warp_id:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.num_stages):
                    cute.arch.mbarrier_init(raw_full + i, 1)
        b_producer, b_consumer = PipelineTmaUmma.create(
            barrier_storage=storage.b_mbar.data_ptr(),
            num_stages=self.num_b_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.b_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()
        # A operand stages: the TMA warp acquires a stage (the MMA has released it), the
        # transform warps of both CTAs commit it to the leader, the leader's MMA consumes
        # and releases it.
        a_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 2 * (self.tw // self.groups)
            ),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        a_consumer = a_pipe.make_participants()[1]
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * self.tw),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_bar_id, num_threads=32 * (1 + self.tw)
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sA = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=a_smem_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_staged.inner,
        )
        sY = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=a_smem_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=b_smem_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_staged.inner,
        )
        sB1 = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=b1_smem_staged.outer,
            byte_alignment=1024,
            swizzle=b1_smem_staged.inner,
        )

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        thr_mma = tiled_mma.get_slice(v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        gY_mkl = cute.local_tile(
            mY_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        tCgY = thr_mma.partition_A(gY_mkl)
        tYsY, tYgY = cpasync.tma_partition(
            tma_atom_y,
            0,
            cute.make_layout(1),
            cute.group_modes(sY, 0, 3),
            cute.group_modes(tCgY, 0, 3),
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            cluster_coord[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        gB1_nkl = cute.local_tile(
            mB1_nkl, cute.slice_(self.mma_tiler1, (0, None, None)), (None, None, None)
        )
        tCgB1 = tiled_mma1.get_slice(v).partition_B(gB1_nkl)
        tB1sB1, tB1gB1 = cpasync.tma_partition(
            tma_atom_b1,
            cluster_coord[1],
            b_cta_layout,
            cute.group_modes(sB1, 0, 3),
            cute.group_modes(tCgB1, 0, 3),
        )
        b_mcast = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, cluster_coord, mcast_mode=1
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        tCrA1 = tiled_mma1.make_fragment_A(sA)
        tCrB1 = tiled_mma1.make_fragment_B(sB1)
        acc0_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C(self.mma_tiler[:2]))
        acc1_fake = tiled_mma1.make_fragment_C(tiled_mma1.partition_shape_C(self.mma_tiler1[:2]))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        # ------------------------------------------------------------ TMA warp (A, raw)
        if warp_idx == self.tma_warp_id:
            cute.arch.griddepcontrol_wait()
            kpb_t = hid // BK
            trA = cute.make_rmem_tensor((1,), cutlass.Int64)
            trA[0] = cutlass.Int64(0)
            a_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_stages
            )
            for it in cutlass.range(n_items, unroll=1):
                m_pair, _b, nk, _sub, kt0 = self._item(it, pair, npairs, rounds, sub_s)
                tAgA_t = tAgA[(None, m_pair, None, 0)]
                tYgY_t = tYgY[(None, m_pair, None, 0)]
                for j in cutlass.range(nk, unroll=1):
                    ai = a_state.index
                    if cutlass.const_expr(_TRACE):
                        t0 = _gtime()
                    a_pipe.producer_acquire(a_state)
                    if cutlass.const_expr(_TRACE):
                        trA[0] = trA[0] + (_gtime() - t0)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(raw_full + ai, 2 * self.a_bytes)
                    cute.copy(
                        tma_atom_a, tAgA_t[(None, kt0 + j)], tAsA[(None, ai)], tma_bar_ptr=raw_full + ai
                    )
                    cute.copy(
                        tma_atom_y,
                        tYgY_t[(None, (kt0 + j) % kpb_t)],
                        tYsY[(None, ai)],
                        tma_bar_ptr=raw_full + ai,
                    )
                    a_state.advance()
                    if cutlass.const_expr(_PD > 0):
                        if j + _PD < self.kt:
                            kbp = kt0 + j + _PD
                            lane = tidx % 32
                            for rr in cutlass.range_constexpr(4):
                                prow = cutlass.Int64(cutlass.min(m_pair * 256 + v * 128 + lane + 32 * rr, m - 1))
                                _prefetch_l2(r_base + (prow * (hc * hid) + kbp * BK) * 2)
                                _prefetch_l2(y_base + (prow * hid + (kbp % kpb_t) * BK) * 2)

            if cutlass.const_expr(_TRACE):
                if tidx % 32 == 0:
                    _stg_u64(tr_base + 10 * 8, trA[0])

        # ------------------------------------------------------------ TMA warp (B)
        if warp_idx == self.tmb_warp_id:
            for it in cutlass.range(n_items, unroll=1):
                _mp, _b, nk, _sub, kt0 = self._item(it, pair, npairs, rounds, sub_s)
                for j in cutlass.range(nk, unroll=1):
                    handle = b_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, 0, kt0 + j, 0)],
                        tBsB[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=b_mcast,
                    )
                    cute.copy(
                        tma_atom_b1,
                        tB1gB1[(None, 0, kt0 + j, 0)],
                        tB1sB1[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=b_mcast,
                    )
            b_producer.tail()

        # ------------------------------------------------------------ MMA warp
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc0 = cute.make_tensor(tmem_ptr, acc0_fake.layout)
            tCtAcc1 = cute.make_tensor(tmem_ptr + NH0, acc1_fake.layout)
            acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            trM = cute.make_rmem_tensor((3,), cutlass.Int64)
            for e in cutlass.range_constexpr(3):
                trM[e] = cutlass.Int64(0)
            for it in cutlass.range(n_items, unroll=1):
                _mp, _b, nk, _sub, _k0 = self._item(it, pair, npairs, rounds, sub_s)
                if is_leader:
                    if cutlass.const_expr(_TRACE):
                        t0 = _gtime()
                    acc_pipeline.producer_acquire(acc_state)
                    if cutlass.const_expr(_TRACE):
                        trM[2] = trM[2] + (_gtime() - t0)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    tiled_mma1.set(tcgen05.Field.ACCUMULATE, False)
                    for j in cutlass.range(nk, unroll=1):
                        if cutlass.const_expr(_TRACE):
                            t0 = _gtime()
                        b_handle = b_consumer.wait_and_advance()
                        if cutlass.const_expr(_TRACE):
                            t1 = _gtime()
                            trM[1] = trM[1] + (t1 - t0)
                        a_handle = a_consumer.wait_and_advance()
                        if cutlass.const_expr(_TRACE):
                            trM[0] = trM[0] + (_gtime() - t1)
                        num_kblocks = cute.size(tCrA, mode=[2])
                        for kk in cutlass.range(num_kblocks, unroll_full=True):
                            cute.gemm(
                                tiled_mma,
                                tCtAcc0,
                                tCrA[(None, None, kk, a_handle.index)],
                                tCrB[(None, None, kk, b_handle.index)],
                                tCtAcc0,
                            )
                            cute.gemm(
                                tiled_mma1,
                                tCtAcc1,
                                tCrA1[(None, None, kk, a_handle.index)],
                                tCrB1[(None, None, kk, b_handle.index)],
                                tCtAcc1,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            tiled_mma1.set(tcgen05.Field.ACCUMULATE, True)
                        b_handle.release()
                        a_handle.release()
                    acc_pipeline.producer_commit(acc_state)
                acc_state.advance()
            acc_pipeline.producer_tail(acc_state)
            if cutlass.const_expr(_TRACE):
                if tidx % 32 == 0:
                    for e in cutlass.range_constexpr(3):
                        _stg_u64(tr_base + (7 + e) * 8, trM[e])

        # ------------------------------------------------------------ transform + epilogue
        if warp_idx < self.tw:
            cute.arch.griddepcontrol_wait()
            tmem.allocate(self.num_tmem_cols)
            # Before the transform loop: the MMA warp waits for this allocation, and the
            # MMA must run for the operand ring to drain.
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # Transform mapping (128B-swizzled K-major 128 x 64 bf16 tile): within its group
            # of `gt` threads, thread t owns the 16-byte chunks at byte offsets 16 (t + gt j),
            # i.e. rows (t >> 3) + (gt / 8) j and the logical 8-column chunk
            # q = (t & 7) ^ ((t >> 3) & 7) of every row it owns. The tile is transformed in
            # place: same offsets in, same out.
            G = self.groups
            gt = 32 * self.tw // G
            nch = 1024 // gt  # chunks a thread
            grp = tidx // gt
            tg = tidx % gt
            q = (tg & 7) ^ ((tg >> 3) & 7)
            op_addr = cutlass.Int32(sA.iterator.toint()) + tg * 16
            op_stage = cute.size_in_bytes(
                self.io_dtype, cute.slice_(a_smem_staged, (None, None, None, 0))
            )
            kpb = hid // BK  # k blocks a stream
            width = hc * hid
            S = self.num_stages
            y_addr = cutlass.Int32(sY.iterator.toint()) + tg * 16
            ss_addr = cutlass.Int32(storage.ss_buf.data_ptr().toint())
            lt = tidx % 128
            half = tidx // 128
            acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            trT = cute.make_rmem_tensor((6,), cutlass.Int64)
            for e in cutlass.range_constexpr(6):
                trT[e] = cutlass.Int64(0)
            tk0 = _gtime()
            for it in cutlass.range(n_items, unroll=1):
                if cutlass.const_expr(_TRACE):
                    tu0 = _gtime()
                m_pair, sp, nk, sub, kt0 = self._item(it, pair, npairs, rounds, sub_s)
                # partial / sum-of-squares slot: stream sp in the main [C, m] buffers (part 0), part sub >= 1 of a
                # leftover unit in the [C (sub_s - 1), lrows] side buffers
                is_x = cutlass.Int64(-((-sub) >> 31))
                xslot = cutlass.Int64((sub - 1) * hc + sp)
                jbase = it * self.kt
                row0 = m_pair * 256 + v * 128 + (tg >> 3)
                rows64 = [cutlass.Int64(cutlass.min(row0 + (gt // 8) * jj, m - 1)) for jj in range(nch)]
                # 1 for a row inside the tensor (the combined store and the squares), 0 for the tile's padding.
                okr = [1 + ((m - 1 - (row0 + (gt // 8) * jj)) >> 31) for jj in range(nch)]
                # The pair's K range lies in one stream: its gate per row, loaded once.
                br = kt0 // kpb
                gv = [_ldg_f32(gate_base + (rows64[jj] * hc + cutlass.Int64(br)) * 4) for jj in range(nch)]
                ssa = cute.make_rmem_tensor((nch,), cutlass.Float32)
                for jj in cutlass.range_constexpr(nch):
                    ssa[jj] = cutlass.Float32(0.0)
                # 8 bf16 of the norm weight of the group's next k block, one iteration ahead.
                wbuf = cute.make_rmem_tensor((4,), cutlass.Int32)
                kfirst = kt0 + grp
                w0 = _ldg_v4(w_base + cutlass.Int64(kfirst * BK + q * 8) * 2, cutlass.Int32(1))
                for e in cutlass.range_constexpr(4):
                    wbuf[e] = w0[e]
                for j in cutlass.range(grp, nk, G, unroll=1):
                    ww = [wbuf[e] for e in range(4)]
                    ccol = cutlass.Int64((kt0 + j) * BK + q * 8)
                    if j + G < nk:
                        kn = kt0 + j + G
                        wn = _ldg_v4(w_base + cutlass.Int64(kn * BK + q * 8) * 2, cutlass.Int32(1))
                        for e in cutlass.range_constexpr(4):
                            wbuf[e] = wn[e]
                    w1 = []
                    for word in ww:
                        w1 += [_add1(_bf16_lo(word)), _add1(_bf16_hi(word))]
                    jg = jbase + j
                    ai = jg % S
                    if cutlass.const_expr(_TRACE):
                        t0 = _gtime()
                    cute.arch.mbarrier_wait(raw_full + ai, (jg // S) % 2)
                    if cutlass.const_expr(_TRACE):
                        trT[0] = trT[0] + (_gtime() - t0)
                    base = op_addr + ai * op_stage
                    ybase = y_addr + ai * op_stage
                    for jj in cutlass.range_constexpr(nch):
                        words = _lds_v4(base + jj * (gt * 16))
                        yy = _lds_v4(ybase + jj * (gt * 16))
                        acc_ss = ssa[jj]
                        cws = []
                        out = []
                        for e in cutlass.range_constexpr(4):
                            # combined = bf16(residual + block * gate): the inject kernel's fma, one rounding.
                            cw = _bf16x2(
                                _fma(_bf16_lo(yy[e]), gv[jj], _bf16_lo(words[e])),
                                _fma(_bf16_hi(yy[e]), gv[jj], _bf16_hi(words[e])),
                            )
                            cws.append(cw)
                            clo = _bf16_lo(cw)
                            chi = _bf16_hi(cw)
                            acc_ss = _fma(clo, clo, acc_ss)
                            acc_ss = _fma(chi, chi, acc_ss)
                            out.append(_bf16x2(_mul(clo, w1[2 * e]), _mul(chi, w1[2 * e + 1])))
                        ssa[jj] = acc_ss
                        _stg_v4(
                            c_base + (rows64[jj] * width + ccol) * 2,
                            cutlass.Int32(0 if _DBG_NOC else okr[jj]),
                            cws[0],
                            cws[1],
                            cws[2],
                            cws[3],
                        )
                        _sts_v4(base + jj * (gt * 16), *out)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        a_pipe.sync_object_full.arrive(ai, a_pipe.producer_mask)

                if cutlass.const_expr(_TRACE):
                    tss = _gtime()
                    trT[1] = trT[1] + (tss - tu0)
                # The partial sum of squares per row: the 8 lanes of a row (butterfly, identical on
                # every lane), then group 1's sums handed to group 0 in shared memory (g0 + g1).
                for jj in cutlass.range_constexpr(nch):
                    s = ssa[jj]
                    s = s + _shfl_bfly(s, cutlass.Int32(1))
                    s = s + _shfl_bfly(s, cutlass.Int32(2))
                    s = s + _shfl_bfly(s, cutlass.Int32(4))
                    ssa[jj] = s
                if grp == 1:
                    if (tg & 7) == 0:
                        for jj in cutlass.range_constexpr(nch):
                            _sts_f32(ss_addr + ((tg >> 3) + (gt // 8) * jj) * 4, ssa[jj])
                cute.arch.barrier(barrier_id=self.epi_bar_id, number_of_threads=32 * self.tw)
                if grp == 0:
                    if (tg & 7) == 0:
                        for jj in cutlass.range_constexpr(nch):
                            tot = ssa[jj] + _lds_f32(ss_addr + ((tg >> 3) + (gt // 8) * jj) * 4)
                            if cutlass.const_expr(_ATOM and split == hc):
                                rr = _rsqrt(_div_rn(tot, cutlass.Float32(hid)) + cutlass.Float32(self.eps))
                                _sts_f32(ss_addr + ((tg >> 3) + (gt // 8) * jj) * 4, rr)
                                if okr[jj] == 1:
                                    _stg_f32(rstd_base + (rows64[jj] * hc + cutlass.Int64(br)) * 4, rr)
                            else:
                                if okr[jj] == 1:
                                    a_main = ss_base + (cutlass.Int64(sp) * m + rows64[jj]) * 4
                                    a_x = ss2_base + (xslot * lrows + rows64[jj] - full_rows) * 4
                                    _stg_f32(a_main + is_x * (a_x - a_main), tot)
                cute.arch.barrier(barrier_id=self.epi_bar_id, number_of_threads=32 * self.tw)

                # Epilogue: warp w reads TMEM lanes 32 (w % 4).. of accumulator w // 4
                # (columns [0, NH0) and [NH0, NH0 + NH1)).
                row = m_pair * 256 + v * 128 + lt
                row64 = cutlass.Int64(row)
                if cutlass.const_expr(_TRACE):
                    te0 = _gtime()
                    trT[2] = trT[2] + (te0 - tss)
                acc_pipeline.consumer_wait(acc_state)
                if cutlass.const_expr(_TRACE):
                    te1 = _gtime()
                    trT[3] = trT[3] + (te1 - te0)
                epi_tile = (128, 16)
                for hh in cutlass.range_constexpr(2):
                    if half == hh:
                        nhh = NH0 if hh == 0 else NH1
                        acc_t = cute.make_tensor(
                            tmem_ptr + hh * NH0, (acc0_fake if hh == 0 else acc1_fake).layout
                        )
                        copy_atom_t2r = utils.sm100.get_tmem_load_op(
                            (128, nhh, BK),
                            utils.LayoutEnum.ROW_MAJOR,
                            self.io_dtype,
                            self.acc_dtype,
                            epi_tile,
                            True,
                        )
                        tAcc_epi = cute.flat_divide(acc_t[((None, None), 0, 0)], epi_tile)
                        tiled_copy_t2r = tcgen05.make_tmem_copy(
                            copy_atom_t2r, tAcc_epi[(None, None, 0, 0)]
                        )
                        thr_copy_t2r = tiled_copy_t2r.get_slice(lt)
                        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                        tTR_cE = thr_copy_t2r.partition_D(cute.make_identity_tensor(epi_tile))
                        frag = cute.make_rmem_tensor(tTR_cE.shape, self.acc_dtype)
                        for c in cutlass.range_constexpr(nhh // 16):
                            col = hh * NH0 + c * 16
                            if cutlass.const_expr(col < rank + hc):
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, c)], frag)
                                if row < m:
                                    if cutlass.const_expr(_ATOM and split == hc):
                                        # rstd * partial added into the [T, 352] fp32 accumulator.
                                        rrow = _lds_f32(ss_addr + lt * 4)
                                        abase = out_base + (row64 * NCOL + col) * 4
                                        for qq in cutlass.range_constexpr(4):
                                            _red_add_v4(
                                                abase + qq * 16,
                                                *[frag[4 * qq + e] * rrow for e in range(4)],
                                            )
                                    else:
                                        # Unscaled fp32 partial logits of this K range (the combine applies rstd).
                                        p_main = out_base + ((row64 * hc + cutlass.Int64(sp)) * NCOL + col) * 4
                                        p_x = part2_base + (
                                            ((row64 - full_rows) * cutlass.Int64(hc * (sub_s - 1)) + xslot) * NCOL + col
                                        ) * 4
                                        pbase = p_main + is_x * (p_x - p_main)
                                        for qq in cutlass.range_constexpr(2):
                                            _st_global_v8(pbase + qq * 32, [_bits(frag[8 * qq + e]) for e in range(8)])
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    acc_pipeline.consumer_release(acc_state)
                if cutlass.const_expr(_ATOM and split == hc):
                    # ss_buf (rstd of this unit's rows) is rewritten by the next unit's exchange.
                    cute.arch.barrier(barrier_id=self.epi_bar_id, number_of_threads=32 * self.tw)
                if cutlass.const_expr(_INK):
                    # The last of the row tile's `split` units (per CTA half) sums the partials in split
                    # order (fixed, so the result does not depend on which unit arrives last).
                    _fence_gpu()
                    cute.arch.barrier(barrier_id=self.epi_bar_id, number_of_threads=32 * self.tw)
                    flag_addr = cutlass.Int32(storage.flag_buf.data_ptr().toint())
                    if tidx == 0:
                        cnt_addr = cnt_base + (cutlass.Int64(m_pair) * 2 + v) * 4
                        old = _atom_add1(cnt_addr)
                        last = cutlass.Int32(0)
                        if old == split - 1:
                            last = cutlass.Int32(1)
                            _stg_zero_u32(cnt_addr)
                        _sts_i32(flag_addr, last)
                    cute.arch.barrier(barrier_id=self.epi_bar_id, number_of_threads=32 * self.tw)
                    if _lds_i32(flag_addr) == 1:
                        _fence_gpu()
                        if tidx < 256:
                            if row < m:
                                upb = split // hc
                                rs = []
                                for b in cutlass.range_constexpr(hc):
                                    ssb = _ldg_f32_relaxed(ss_base + (cutlass.Int64(b * upb) * m + row64) * 4)
                                    for uu in cutlass.range_constexpr(1, upb):
                                        ssb = ssb + _ldg_f32_relaxed(
                                            ss_base + (cutlass.Int64(b * upb + uu) * m + row64) * 4
                                        )
                                    rs.append(_rsqrt(_div_rn(ssb, cutlass.Float32(hid)) + cutlass.Float32(self.eps)))
                                for hh in cutlass.range_constexpr(2):
                                    if half == hh:
                                        if cutlass.const_expr(hh == 0):
                                            _st_global_v4(rstd_base + row64 * (hc * 4), *[_bits(r_) for r_ in rs])
                                        nhh = NH0 if hh == 0 else NH1
                                        for c in cutlass.range_constexpr(nhh // 16):
                                            col = hh * NH0 + c * 16
                                            if cutlass.const_expr(col < rank + hc):
                                                acc = [cutlass.Float32(0.0)] * 16
                                                for b in cutlass.range_constexpr(hc):
                                                    z = None
                                                    for uu in cutlass.range_constexpr(upb):
                                                        pb = out_base + (
                                                            (cutlass.Int64(b * upb + uu) * m + row64) * NCOL + col
                                                        ) * 4
                                                        vals = []
                                                        for qq in cutlass.range_constexpr(4):
                                                            vals += _ldg_v4_f32(pb + qq * 16)
                                                        z = vals if z is None else [z[e] + vals[e] for e in range(16)]
                                                    acc = [_fma(z[e], rs[b], acc[e]) for e in range(16)]
                                                if cutlass.const_expr(col + 16 <= rank):
                                                    lv = []
                                                    for e in cutlass.range_constexpr(16):
                                                        zz = acc[e] * cutlass.Float32(1.0 / hc)
                                                        lv.append(zz * _sigmoid_fast(zz))
                                                    _st_global_v8(
                                                        low_base + (row64 * rank + col) * 2,
                                                        [_bf16x2(lv[2 * e], lv[2 * e + 1]) for e in range(8)],
                                                    )
                                                else:
                                                    _st_global_v4(
                                                        tot_base + row64 * (hc * 4), *[_bits(acc[e]) for e in range(4)]
                                                    )
                if cutlass.const_expr(_TRACE):
                    trT[4] = trT[4] + (_gtime() - te1)
                    trT[5] = trT[5] + 1
                acc_state.advance()
            cute.arch.barrier(barrier_id=self.epi_bar_id, number_of_threads=32 * self.tw)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
            if cutlass.const_expr(_TRACE):
                if tidx == 0:
                    _stg_u64(tr_base, _gtime() - tk0)
                    for e in cutlass.range_constexpr(6):
                        _stg_u64(tr_base + (1 + e) * 8, trT[e])




@triton.jit
def _gate_kernel(tot_ptr, g_ptr, N, HC: tl.constexpr, BLOCK: tl.constexpr):
    # The inject kernel's gate from this read's fp32 dot totals (INJECT_TOTALS), same expression.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = i < N
    t = tl.load(tot_ptr + i, mask=msk, other=0.0)
    g = tl.math.div_rn(2.0, 1.0 + tldevice.exp(-tl.math.div_rn(t, HC * 1.0)))
    tl.store(g_ptr + i, g, mask=msk)


@triton.jit
def _atom_act_kernel(acc_ptr, low_ptr, tot_ptr, T, RANK: tl.constexpr, HC: tl.constexpr, NCOL: tl.constexpr,
                     BLOCK: tl.constexpr, ROWS: tl.constexpr):
    # The red.add accumulator sum_s rstd_s * partial_s -> activations; zeroes the accumulator for the next launch.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = rows < T
    rw = rows.to(tl.int64)
    k = tl.arange(0, BLOCK)
    m2 = rmask[:, None] & (k < RANK + HC)[None, :]
    ptrs = acc_ptr + rw[:, None] * NCOL + k[None, :]
    acc = tl.load(ptrs, mask=m2, other=0.0)
    tl.store(ptrs, tl.zeros([ROWS, BLOCK], dtype=tl.float32), mask=m2)
    z = acc * (1.0 / HC)
    tl.store(low_ptr + rw[:, None] * RANK + k[None, :], (z * tl.sigmoid(z)).to(low_ptr.dtype.element_ty),
             mask=rmask[:, None] & (k < RANK)[None, :])
    ki = k - RANK
    tl.store(tot_ptr + rw[:, None] * HC + ki[None, :], acc, mask=rmask[:, None] & ((ki >= 0) & (ki < HC))[None, :])


@triton.jit
def _fused_combine_kernel(
    part_ptr,
    ss_ptr,
    part2_ptr,
    ss2_ptr,
    low_ptr,
    tot_ptr,
    rstd_ptr,
    T,
    FULL_ROWS,
    LROWS,
    eps,
    SUBS: tl.constexpr,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    HIDDEN: tl.constexpr,
    NCOL: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Per row and stream: the sum of squares and partial logits of part 0 (main buffers) plus, for rows of the
    # leftover tiles, parts 1..SUBS-1 (side buffers), in part order; rstd; sum_s rstd_s * logits_s; activations.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = rows < T
    rw = rows.to(tl.int64)
    k = tl.arange(0, BLOCK)
    kmask = (k < RANK + HC)[None, :]
    m2 = rmask[:, None] & kmask
    xmask = rmask & (rows >= FULL_ROWS)
    xr = (rw - FULL_ROWS)
    acc = tl.zeros([ROWS, BLOCK], dtype=tl.float32)
    for b in tl.static_range(HC):
        ssb = tl.load(ss_ptr + b * T + rw, mask=rmask, other=1.0)
        zb = tl.load(part_ptr + (b * T + rw)[:, None] * NCOL + k[None, :], mask=m2, other=0.0)
        for j in tl.static_range(1, SUBS):
            slot = (j - 1) * HC + b
            ssb += tl.load(ss2_ptr + slot * LROWS + xr, mask=xmask, other=0.0)
            zb += tl.load(part2_ptr + (slot * LROWS + xr)[:, None] * NCOL + k[None, :],
                          mask=xmask[:, None] & kmask, other=0.0)
        r = tl.rsqrt(ssb / HIDDEN + eps)
        tl.store(rstd_ptr + rw * HC + b, r, mask=rmask)
        acc += zb * r[:, None]
    z = acc * (1.0 / HC)
    tl.store(low_ptr + rw[:, None] * RANK + k[None, :], (z * tl.sigmoid(z)).to(low_ptr.dtype.element_ty),
             mask=rmask[:, None] & (k < RANK)[None, :])
    ki = k - RANK
    tl.store(tot_ptr + rw[:, None] * HC + ki[None, :], acc, mask=rmask[:, None] & ((ki >= 0) & (ki < HC))[None, :])


@triton.jit
def _fused_combine2_kernel(
    part_ptr,
    ss_ptr,
    part2_ptr,
    ss2_ptr,
    low_ptr,
    tot_ptr,
    rstd_ptr,
    T,
    FULL_ROWS,
    LROWS,
    eps,
    SUBS: tl.constexpr,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    HIDDEN: tl.constexpr,
    NCOL: tl.constexpr,
    BC: tl.constexpr,
    ROWS: tl.constexpr,
):
    # As _fused_combine_kernel, one (row block, 128-column block) a program (small tiles, high occupancy);
    # rstd is recomputed per column block (4 + side loads a row) and stored by column block 0.
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    rows = pr * ROWS + tl.arange(0, ROWS)
    rmask = rows < T
    rw = rows.to(tl.int64)
    k = pc * BC + tl.arange(0, BC)
    kmask = (k < RANK + HC)[None, :]
    m2 = rmask[:, None] & kmask
    side = pr * ROWS >= FULL_ROWS
    xr = rw - FULL_ROWS
    acc = tl.zeros([ROWS, BC], dtype=tl.float32)
    for b in tl.static_range(HC):
        ssb = tl.load(ss_ptr + b * T + rw, mask=rmask, other=1.0)
        zb = tl.load(part_ptr + (rw * HC + b)[:, None] * NCOL + k[None, :], mask=m2, other=0.0)
        if SUBS > 1:
            if side:
                for j in tl.static_range(1, SUBS):
                    slot = (j - 1) * HC + b
                    ssb += tl.load(ss2_ptr + slot * LROWS + xr, mask=rmask, other=0.0)
                    zb += tl.load(part2_ptr + (xr * (HC * (SUBS - 1)) + slot)[:, None] * NCOL + k[None, :],
                                  mask=m2, other=0.0)
        r = tl.rsqrt(ssb / HIDDEN + eps)
        if pc == 0:
            tl.store(rstd_ptr + rw * HC + b, r, mask=rmask)
        acc += zb * r[:, None]
    z = acc * (1.0 / HC)
    tl.store(low_ptr + rw[:, None] * RANK + k[None, :], (z * tl.sigmoid(z)).to(low_ptr.dtype.element_ty),
             mask=rmask[:, None] & (k < RANK)[None, :])
    ki = k - RANK
    tl.store(tot_ptr + rw[:, None] * HC + ki[None, :], acc, mask=rmask[:, None] & ((ki >= 0) & (ki < HC))[None, :])


@triton.jit
def _fused_combine3_kernel(
    part_ptr,
    ss_ptr,
    part2_ptr,
    ss2_ptr,
    low_ptr,
    tot_ptr,
    rstd_ptr,
    T,
    FULL_ROWS,
    LROWS,
    eps,
    SUBS: tl.constexpr,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    HIDDEN: tl.constexpr,
    NCOL: tl.constexpr,
    BLOCK: tl.constexpr,
    GATE_OUT: tl.constexpr = False,
    gate_ptr=None,
):
    # One row a program: its [C, 352] partials are one contiguous 5.6 KB block (row-major layout).
    row = tl.program_id(0).to(tl.int64)
    b = tl.arange(0, HC)
    k = tl.arange(0, BLOCK)
    km = (k < RANK + HC)[None, :]
    z = tl.load(part_ptr + (row * HC + b)[:, None] * NCOL + k[None, :], mask=km, other=0.0)
    ssv = tl.load(ss_ptr + b * T + row)
    if SUBS > 1:
        if row >= FULL_ROWS:
            xr = row - FULL_ROWS
            for j in tl.static_range(1, SUBS):
                slot = (j - 1) * HC + b
                z += tl.load(part2_ptr + (xr * (HC * (SUBS - 1)) + slot)[:, None] * NCOL + k[None, :], mask=km,
                             other=0.0)
                ssv += tl.load(ss2_ptr + slot * LROWS + xr)
    r = tl.rsqrt(ssv / HIDDEN + eps)
    tl.store(rstd_ptr + row * HC + b, r)
    acc = tl.sum(z * r[:, None], axis=0)
    zz = acc * (1.0 / HC)
    tl.store(low_ptr + row * RANK + k, (zz * tl.sigmoid(zz)).to(low_ptr.dtype.element_ty), mask=k < RANK)
    ki = k - RANK
    tm = (ki >= 0) & (ki < HC)
    tl.store(tot_ptr + row * HC + ki, acc, mask=tm)
    if GATE_OUT:
        # the next write-back's gate from the stored totals (_gate_kernel's expression on the same fp32 values),
        # computed on the 4 totals only, so that site skips the gate launch
        tl.debug_barrier()
        h = tl.arange(0, HC)
        t4 = tl.load(tot_ptr + row * HC + h)
        g = tl.math.div_rn(2.0, 1.0 + tldevice.exp(-tl.math.div_rn(t4, HC * 1.0)))
        tl.store(gate_ptr + row * HC + h, g)


_COMPILED: dict = {}
_SPLITS = (4, 8, 16, 20, 40)  # stream-aligned, an even number of k blocks a unit
_COMB_ROWS = int(os.environ.get("K18_COMB_ROWS", "8"))
#: K18: largest K cut of the leftover units (1 = no balancing).
_SUB_MAX = int(os.environ.get("K18_SUB_MAX", "4"))
_COMB2 = True  # the partials are row-major [T, C, 352]; the older combine kernel reads the stream-major layout
_C2_ROWS = int(os.environ.get("K18_C2_ROWS", "16"))
_C2_WARPS = int(os.environ.get("K18_C2_WARPS", "4"))
_COMB3 = os.environ.get("K18_COMB3", "1") == "1"
_C3_WARPS = int(os.environ.get("K18_C3_WARPS", "2"))


_MAXP: list = []
_CNT: dict = {}


_ACC: dict = {}


def _acc_buf(dev, rows: int) -> torch.Tensor:
    """Zeroed fp32 [rows, 352] red.add accumulator (the activation kernel re-zeroes what it reads). Grown outside
    graph capture (the first call of a size is the eager warm-up)."""
    t = _ACC.get(dev.index)
    if t is None or t.shape[0] < rows:
        t = torch.zeros((max(rows, 16384), NCOL), dtype=torch.float32, device=dev)
        _ACC[dev.index] = t
    return t


def _counters(dev, n: int) -> torch.Tensor:
    """Per (row tile, CTA) arrival counters, zero between launches (the last arrival resets its own).
    Grown outside graph capture (the first call of a size is the eager warm-up)."""
    t = _CNT.get(dev.index)
    if t is None or t.numel() < n:
        t = torch.zeros(max(n, 1024), dtype=torch.int32, device=dev)
        _CNT[dev.index] = t
    return t
LAST_TRACE: list = []


def _max_pairs() -> int:
    """CTA pairs of the persistent grid: one per two SMs (K18_MAX_PAIRS overrides)."""
    if not _MAXP:
        env = os.environ.get("K18_MAX_PAIRS")
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        # a multiple of C pairs, so whole rounds of units cover whole row tiles
        _MAXP.append(int(env) if env else (sms // 2) // 4 * 4)
    return _MAXP[0]


def _launcher(hc: int, hidden: int, rank: int, split: int, ptrs, eps: float = 1e-6):
    """Compile once per static configuration. `ptrs` is `(residual, norm_weight, gate tensor, first,
    partials, sums of squares, block output, combined)`.
    """
    max_pairs = _max_pairs()
    key = (hc, hidden, rank, split, max_pairs, eps)
    fn = _COMPILED.get(key)
    if fn is None:
        kern = HcFirstFusedKernel(hc, hidden, rank, split, max_pairs, eps)
        gm = cute.AddressSpace.gmem
        cptrs = [
            make_ptr(cutlass.BFloat16, ptrs[0], gm, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[1], gm, assumed_align=16),
            from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.BFloat16, ptrs[3], gm, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[4], gm, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[5], gm, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[6], gm, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[7], gm, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[8], gm, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[9], gm, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[10], gm, assumed_align=16),
            make_ptr(cutlass.Int32, ptrs[11], gm, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[12], gm, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[13], gm, assumed_align=16),
        ]
        fn = cute.compile(
            kern,
            128,
            *cptrs,
            1,
            2,
            2,
            2,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    return fn


def pick_split(rows: int, sms: int = 212) -> int:
    """Smallest stream-aligned split giving at least one full wave of CTA pairs."""
    env = os.environ.get("SGLANG_HC_FUSED_SPLIT")
    if env:
        return int(env)
    pairs = -(-rows // 256)
    for sp in _SPLITS:
        if pairs * sp * 2 >= sms:
            return sp
    return _SPLITS[-1]


def gate_from_totals(totals: torch.Tensor, hc: int) -> torch.Tensor:
    g = torch.empty_like(totals)
    n = totals.numel()
    if n:
        _gate_kernel[(triton.cdiv(n, 1024),)](totals, g, n, HC=hc, BLOCK=1024, num_warps=4)
    return g


def hc_first_fused(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    gate: torch.Tensor,
    norm_weight: torch.Tensor,
    first_t: torch.Tensor,
    hc_count: int,
    rank: int,
    eps: float,
    split: Optional[int] = None,
    gate_out: Optional[torch.Tensor] = None,
):
    """`(combined [T, C*H], low [T, rank], next totals [T, C] fp32, rstd [T, C] fp32)`."""
    rows, width = residual.shape
    hidden = width // hc_count
    dev = residual.device
    combined = torch.empty_like(residual)
    low = torch.empty((rows, rank), dtype=residual.dtype, device=dev)
    totals = torch.empty((rows, hc_count), dtype=torch.float32, device=dev)
    rstd = torch.empty((rows, hc_count), dtype=torch.float32, device=dev)
    if rows > 0:
        split = hc_count  # one unit a stream (the balanced walk below)
        P = _max_pairs()
        tiles = -(-rows // 256)
        W = tiles * hc_count
        rounds = W // P
        left = W - rounds * P
        sub_s = 1
        for cand in (4, 2):
            if cand <= _SUB_MAX and left * cand <= P:
                sub_s = cand
                break
        n_sub = left * sub_s
        grid_pairs = P if rounds > 0 else max(n_sub, 1)
        full_rows = rounds * P * 64
        lrows = tiles * 256 - full_rows
        nx = max(hc_count * (sub_s - 1), 1)
        part = torch.empty((split, rows, NCOL), dtype=torch.float32, device=dev)
        ss = torch.empty((split * rows + (2 * P * 32 + 2 if _TRACE else 0),), dtype=torch.float32, device=dev)
        part2 = torch.empty((nx, max(lrows, 1), NCOL), dtype=torch.float32, device=dev)
        ss2 = torch.empty((nx, max(lrows, 1)), dtype=torch.float32, device=dev)
        if _TRACE:
            ss.zero_()
            LAST_TRACE.append((ss, split * rows))
        ptrs = (
            residual.data_ptr(),
            norm_weight.data_ptr(),
            gate,
            first_t.data_ptr(),
            part.data_ptr(),
            ss.data_ptr(),
            block_output.data_ptr(),
            combined.data_ptr(),
            low.data_ptr(),
            totals.data_ptr(),
            rstd.data_ptr(),
            _counters(dev, tiles * 2).data_ptr(),
            part2.data_ptr(),
            ss2.data_ptr(),
        )
        _launcher(hc_count, hidden, rank, split, ptrs, eps)(rows, *ptrs, rounds, sub_s, n_sub, grid_pairs)
        if _COMB3:
            _fused_combine3_kernel[(rows,)](
                part, ss, part2, ss2, low, totals, rstd, rows, full_rows, max(lrows, 1), eps,
                SUBS=sub_s, RANK=rank, HC=hc_count, HIDDEN=hidden, NCOL=NCOL,
                BLOCK=triton.next_power_of_2(rank + hc_count), num_warps=_C3_WARPS,
                GATE_OUT=gate_out is not None, gate_ptr=gate_out if gate_out is not None else totals,
            )
        elif _COMB2:
            _fused_combine2_kernel[(triton.cdiv(rows, _C2_ROWS), triton.cdiv(rank + hc_count, 128))](
                part, ss, part2, ss2, low, totals, rstd, rows, full_rows, max(lrows, 1), eps,
                SUBS=sub_s, RANK=rank, HC=hc_count, HIDDEN=hidden, NCOL=NCOL, BC=128, ROWS=_C2_ROWS,
                num_warps=_C2_WARPS,
            )
        else:
            _fused_combine_kernel[(triton.cdiv(rows, _COMB_ROWS),)](
                part, ss, part2, ss2, low, totals, rstd, rows, full_rows, max(lrows, 1), eps,
                SUBS=sub_s, RANK=rank, HC=hc_count, HIDDEN=hidden, NCOL=NCOL,
                BLOCK=triton.next_power_of_2(rank + hc_count), ROWS=_COMB_ROWS, num_warps=8,
            )
    return combined, low, totals, rstd
