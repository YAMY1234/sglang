# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
#
# Adapted from the NVIDIA CUTLASS CuTe DSL example
# examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py through mla_q_fp8_gemm.py, whose pipeline this reuses.
# Changes: the value-projection layout of the GLM-5.2 prefill layer and a per-row MXFP8 epilogue (E4M3 codes by TMA,
# one UE8M0 exponent per row and 128 columns stored to the MXFP8-swizzled scale buffer).
"""MLA value projection written as o_proj's MXFP8 operand (SGLANG_GLM_P_FP8_DIRECT=v).

codes[t, 256h + n] and the packed scales equal quantize(bf16(attn_output[t, h] @ w_vc[h])), i.e. torch.bmm (BF16)
followed by glm_fp8_quant, for all 64 heads in one persistent launch of the absorbed-query kernel's pipeline
(mla_q_fp8_gemm.MlaQFp8Gemm). No BF16 tensor is written.

CuTe convention: A (M, K, L), B (N, K, L), C (M, N, L) with M = T tokens, K = 512, N = 256, L = 64 heads.
  A = attn_output                  strides (H*512, 1, 512)   ([T, 64, 512] contiguous)
  B = w_vc                         strides (512, 1, 256*512) ([64, 512, 256] view of contiguous [64, 256, 512])
  C = codes                        strides (H*256, 1, 256)   FP8 [T, 16384]; TMA clips at T
  S = scales                       one uint32 per row and 128 columns at GlmFp8Output::store's offset; rows >= T are
                                   left unwritten, as quantize() leaves them.
Epilogue per row and 128 columns (one lane of a 32x32b TMEM load holds a row; four loads hold its 128 columns):
FP32 -> BF16 (RNE) -> peak |x| -> exp = ue8m0(max(peak, 1e-10) / 448) -> code = e4m3 satfinite(float(bf16) * 2^-exp),
the operations of glm_fp8_quant_kernel, in PTX so the compiler cannot change them.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.attention.mla_q_fp8_gemm import (
    CHECK_ROWS,
    MIN_ROWS,
    MlaQFp8Gemm,
    Tactic,
    _group_mma_modes,
    arch_key,
    time_us,
)
from sglang.kernels.ops.gemm.glm_fp8_dense import as_operand, empty_input, quantize

logger = logging.getLogger(__name__)

M_HEADS, K_DIM, N_DIM = 64, 512, 256
WIDTH = M_HEADS * N_DIM
GROUPS = WIDTH // 128

# N tiles must be whole 128-column groups, and cluster N must divide a head's N tiles (no multicast across heads).
# sm_107: the query kernel's best 2-CTA clusters on Rubin (4x1, 2x1); 2x2 needs two N tiles per head, so 256x128.
TACTICS = {
    "sm_103": (
        Tactic("256x256_2cta_c2x1", (256, 256), True, (2, 1)),
        Tactic("256x256_2cta_c4x1", (256, 256), True, (4, 1)),
        Tactic("256x128_2cta_c2x2", (256, 128), True, (2, 2)),
        Tactic("256x128_2cta_c2x1", (256, 128), True, (2, 1)),
        Tactic("128x256_1cta_c1x1", (128, 256), False, (1, 1)),
    ),
    "sm_107": (
        Tactic("256x256_2cta_c4x1", (256, 256), True, (4, 1)),
        Tactic("256x256_2cta_c2x1", (256, 256), True, (2, 1)),
        Tactic("256x128_2cta_c2x2", (256, 128), True, (2, 2)),
        Tactic("256x128_2cta_c2x1_acc4", (256, 128), True, (2, 1), acc_stages=4),
        Tactic("128x256_1cta_c1x1", (128, 256), False, (1, 1)),
    ),
}


def accepts_w_vc(w_vc: torch.Tensor) -> bool:
    """w_vc as deepseek_weight_loader leaves it: [H, K, N] viewed from [H, N, K] storage."""
    return (
        w_vc.dtype == torch.bfloat16
        and tuple(w_vc.shape) == (M_HEADS, K_DIM, N_DIM)
        and w_vc.stride() == (K_DIM * N_DIM, 1, K_DIM)
        and w_vc.data_ptr() % 16 == 0
    )


def accepts_attn_output(attn_output: torch.Tensor) -> bool:
    """attn_output [T, H, 512] contiguous BF16, as forward_absorb_core views it before project_mla_values."""
    return (
        attn_output.dtype == torch.bfloat16
        and attn_output.shape[1:] == (M_HEADS, K_DIM)
        and attn_output.stride() == (M_HEADS * K_DIM, K_DIM, 1)
        and attn_output.data_ptr() % 16 == 0
    )


def _asm(ret, args, constraints, body, loc, ip):
    return llvm.inline_asm(
        ret,
        [a.ir_value(loc=loc, ip=ip) for a in args],
        body,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cvt_f32x2_to_bf16x2(a0, a1, *, loc=None, ip=None) -> cutlass.Uint32:
    """Low half = bf16(a0), high half = bf16(a1), RNE as cuBLAS writes BF16."""
    return cutlass.Uint32(
        _asm(T.i32(), [cutlass.Float32(a0), cutlass.Float32(a1)], "=r,f,f", "cvt.rn.bf16x2.f32 $0, $2, $1;", loc, ip)
    )


@dsl_user_op
def bf16x2_absmax(peak, x, *, loc=None, ip=None) -> cutlass.Uint32:
    """max(peak, |x|) per BF16 half: the __habs2 / __hmax2 of GlmFp8Output::store."""
    return cutlass.Uint32(
        _asm(
            T.i32(),
            [cutlass.Uint32(peak), cutlass.Uint32(x)],
            "=r,r,r",
            "{\n\t.reg .b32 a;\n\tabs.bf16x2 a, $2;\n\tmax.bf16x2 $0, $1, a;\n\t}",
            loc,
            ip,
        )
    )


@dsl_user_op
def ue8m0_exp(peak, *, loc=None, ip=None) -> cutlass.Uint32:
    """cast_to_ue8m0(fmaxf(max of the two halves, 1e-10f) * (1.f / 448.f)) of fp8_utils.cuh."""
    return cutlass.Uint32(
        _asm(
            T.i32(),
            [cutlass.Uint32(peak)],
            "=r,r",
            "{\n\t"
            ".reg .b16 l, h;\n\t"
            ".reg .f32 fl, fh, p;\n\t"
            ".reg .b32 u, e, m;\n\t"
            ".reg .pred nz;\n\t"
            "mov.b32 {l, h}, $1;\n\t"
            "cvt.f32.bf16 fl, l;\n\t"
            "cvt.f32.bf16 fh, h;\n\t"
            "max.f32 p, fl, fh;\n\t"
            "max.f32 p, p, 0f2EDBE6FF;\n\t"  # 1e-10f
            "mul.rn.f32 p, p, 0f3B124925;\n\t"  # 1.f / 448.f
            "mov.b32 u, p;\n\t"
            "bfe.u32 e, u, 23, 8;\n\t"
            "and.b32 m, u, 8388607;\n\t"
            "setp.ne.u32 nz, m, 0;\n\t"
            "selp.u32 m, 1, 0, nz;\n\t"
            "add.u32 $0, e, m;\n\t"
            "}",
            loc,
            ip,
        )
    )


@dsl_user_op
def ue8m0_inv(exp, *, loc=None, ip=None) -> cutlass.Float32:
    """inv_scale_ue8m0: the float with bits (254 - exp) << 23."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Uint32(exp)],
            "=f,r",
            "{\n\t.reg .b32 t;\n\tsub.u32 t, 254, $1;\n\tshl.b32 t, t, 23;\n\tmov.b32 $0, t;\n\t}",
            loc,
            ip,
        )
    )


@dsl_user_op
def ue8m0_word(exp, *, loc=None, ip=None) -> cutlass.Uint32:
    """The exponent in all four bytes, as GlmFp8Output::store writes it."""
    return cutlass.Uint32(
        _asm(T.i32(), [cutlass.Uint32(exp)], "=r,r", "mul.lo.u32 $0, $1, 16843009;", loc, ip)
    )


@dsl_user_op
def cvt_bf16x2_to_e4m3x2(x, inv, *, loc=None, ip=None) -> cutlass.Uint16:
    """Low byte = e4m3(float(low bf16) * inv), high byte from the high half; RNE satfinite."""
    return cutlass.Uint16(
        _asm(
            T.i16(),
            [cutlass.Uint32(x), cutlass.Float32(inv)],
            "=h,r,f",
            "{\n\t"
            ".reg .b16 l, h;\n\t"
            ".reg .f32 fl, fh;\n\t"
            "mov.b32 {l, h}, $1;\n\t"
            "cvt.f32.bf16 fl, l;\n\t"
            "cvt.f32.bf16 fh, h;\n\t"
            "mul.rn.f32 fl, fl, $2;\n\t"
            "mul.rn.f32 fh, fh, $2;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 $0, fh, fl;\n\t"
            "}",
            loc,
            ip,
        )
    )


class GlmVFp8Gemm(MlaQFp8Gemm):
    """The query kernel's pipeline with C = E4M3 codes and S = UE8M0 scales per row and 128 columns."""

    def __str__(self):  # part of the mangled kernel name
        return f"glm_v_fp8_{self.arch}_{self.tactic.name}"

    @cute.jit
    def epilogue_mx(
        self,
        epi_tidx: cutlass.Int32,
        warp_idx: cutlass.Int32,
        tma_atom_c: cute.CopyAtom,
        tCtAcc_base: cute.Tensor,
        sC: cute.Tensor,
        tCgC_base: cute.Tensor,
        tCcC_base: cute.Tensor,
        mS: cute.Tensor,
        rows: cutlass.Int32,
        epi_tile: cute.Tile,
        num_tiles_executed: cutlass.Int32,
        mma_tile_coord_mnl,
        acc_consumer_state: pipeline.PipelineState,
        acc_pipeline: pipeline.PipelineAsync,
        c_pipeline: pipeline.PipelineTmaStore,
    ) -> pipeline.PipelineState:
        tCgC = _group_mma_modes(tCgC_base)
        tCcC = _group_mma_modes(tCcC_base)
        tCtAcc = _group_mma_modes(tCtAcc_base)

        copy_atom_t2r = utils.sm100.get_tmem_load_op(
            self.cta_tile_shape_mnk, self.c_layout, self.c_dtype, self.acc_dtype, epi_tile, self.use_2cta_instrs
        )
        tAcc_epi = cute.flat_divide(tCtAcc, epi_tile)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
        tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
        tCgC_epi = cute.flat_divide(tCgC, epi_tile)
        tTR_gC = thr_copy_t2r.partition_D(tCgC_epi)
        tTR_cC_base = thr_copy_t2r.partition_D(cute.flat_divide(tCcC, epi_tile))
        tTR_rAcc = cute.make_rmem_tensor(tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype)
        tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
        n_pairs = cute.size(tTR_rAcc) // 2
        # 32x32b loads: one row and 32 columns per thread and subtile, so four subtiles are one 128-column group.
        assert n_pairs == 16, f"epilogue subtile of {2 * n_pairs} columns, not 32"
        rC_u16 = cute.make_tensor(cute.recast_ptr(tTR_rC.iterator, dtype=cutlass.Uint16), cute.make_layout(n_pairs))
        rBf = cute.make_rmem_tensor(cute.make_layout(4 * n_pairs), cutlass.Uint32)

        copy_atom_r2s = utils.sm100.get_smem_store_op(self.c_layout, self.c_dtype, self.acc_dtype, tiled_copy_t2r)
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        thr_copy_r2s = tiled_copy_r2s.get_slice(epi_tidx)
        tRS_sC = thr_copy_r2s.partition_D(sC)
        tRS_rC = tiled_copy_r2s.retile(tTR_rC)

        bSG_sC, bSG_gC_partitioned = cpasync.tma_partition(
            tma_atom_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), cute.group_modes(tCgC_epi, 0, 2)
        )
        epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=self.epilog_sync_bar_id, num_threads=32 * len(self.epilogue_warp_id)
        )
        bSG_gC = bSG_gC_partitioned[(None, None, None, *mma_tile_coord_mnl)]
        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
        tTR_cC = tTR_cC_base[(None, None, None, None, None, *mma_tile_coord_mnl)]

        acc_pipeline.consumer_wait(acc_consumer_state)

        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
        tTR_cC = cute.group_modes(tTR_cC, 3, cute.rank(tTR_cC))
        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
        num_prev_subtiles = num_tiles_executed * subtile_cnt
        for group in cutlass.range_constexpr(subtile_cnt // 4):
            peak = cutlass.Uint32(0)
            for k in cutlass.range_constexpr(4):
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 4 * group + k)], tTR_rAcc)
                for i in cutlass.range_constexpr(n_pairs):
                    x = cvt_f32x2_to_bf16x2(tTR_rAcc[2 * i], tTR_rAcc[2 * i + 1])
                    rBf[k * n_pairs + i] = x
                    peak = bf16x2_absmax(peak, x)
            exp = ue8m0_exp(peak)
            inv = ue8m0_inv(exp)
            row, col, head = tTR_cC[(0, 0, 0, 4 * group)]
            if row < rows:
                mS[(row, head * (N_DIM // 128) + col // 128)] = ue8m0_word(exp)
            for k in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(n_pairs):
                    rC_u16[i] = cvt_bf16x2_to_e4m3x2(rBf[k * n_pairs + i], inv)
                c_buffer = (num_prev_subtiles + 4 * group + k) % self.num_c_stage
                cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                cute.arch.fence_proxy("async.shared", space="cta")
                epilog_sync_barrier.arrive_and_wait()
                if warp_idx == self.epilogue_warp_id[0]:
                    cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, 4 * group + k)])
                    c_pipeline.producer_commit()
                    c_pipeline.producer_acquire()
                epilog_sync_barrier.arrive_and_wait()

        epilog_sync_barrier.arrive_and_wait()
        with cute.arch.elect_one():
            acc_pipeline.consumer_release(acc_consumer_state)
        acc_consumer_state.advance()
        return acc_consumer_state


@cute.jit
def _launch(
    gemm_op: cutlass.Constexpr,
    a_ptr: cute.Pointer,
    b_ptr: cute.Pointer,
    c_ptr: cute.Pointer,
    s_ptr: cute.Pointer,
    t: cutlass.Int32,
    max_active_clusters: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    a = cute.make_tensor(a_ptr, cute.make_layout((t, K_DIM, M_HEADS), stride=(M_HEADS * K_DIM, 1, K_DIM)))
    b = cute.make_tensor(b_ptr, cute.make_layout((N_DIM, K_DIM, M_HEADS), stride=(K_DIM, 1, K_DIM * N_DIM)))
    c = cute.make_tensor(c_ptr, cute.make_layout((t, N_DIM, M_HEADS), stride=(WIDTH, 1, N_DIM)))
    # row r = 128 * r128 + 32 * r4 + r32 and group g at ((r128 * GROUPS + g) * 128 + r32 * 4 + r4) uint32s
    s = cute.make_tensor(
        s_ptr, cute.make_layout(((32, 4, (t + 127) // 128), GROUPS), stride=((4, 1, GROUPS * 128), 128))
    )
    gemm_op(a, b, c, max_active_clusters, stream, s)


_GMEM = cute.AddressSpace.gmem


def _ptrs(attn_output, w_vc, codes, scales):
    return (
        make_ptr(cutlass.BFloat16, attn_output.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(cutlass.BFloat16, w_vc.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, codes.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(cutlass.Uint32, scales.data_ptr(), _GMEM, assumed_align=16),
    )


def compile_tactic(tactic: Tactic, arch: str, max_active_clusters: int, rows: int = 1):
    """One compile serves every T and address; the pointer values and `rows` passed here only fix the types."""
    return cute.compile(
        _launch,
        GlmVFp8Gemm(tactic, arch),
        make_ptr(cutlass.BFloat16, 16, _GMEM, assumed_align=16),
        make_ptr(cutlass.BFloat16, 16, _GMEM, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, 16, _GMEM, assumed_align=16),
        make_ptr(cutlass.Uint32, 16, _GMEM, assumed_align=16),
        cutlass.Int32(rows),
        max_active_clusters,
        cuda.CUstream(0),
    )


class GlmVFp8GemmRunner:
    """One compiled tactic. Call it on the current torch stream: no host sync, no allocation."""

    def __init__(self, tactic: Tactic, arch: str):
        self.tactic = tactic
        cl = tactic.cluster_mn[0] * tactic.cluster_mn[1]
        self.max_active_clusters = utils.HardwareInfo().get_max_active_clusters(cl)
        self.compiled = compile_tactic(tactic, arch, self.max_active_clusters)

    def __call__(self, attn_output, w_vc, codes, scales) -> None:
        self.compiled(
            *_ptrs(attn_output, w_vc, codes, scales),
            attn_output.shape[0],
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


# Set once per process by autotune(); None means today's path.
RUNNER: Optional[GlmVFp8GemmRunner] = None


def run(attn_output: torch.Tensor, w_vc: torch.Tensor) -> torch.Tensor:
    """o_proj's input: the E4M3 codes [T, 16384] carrying (codes, scales) for GlmFp8Linear."""
    codes, scales = empty_input(attn_output, WIDTH)
    RUNNER(attn_output, w_vc, codes, scales)
    return as_operand(codes, scales)


def today_pair(attn_output, w_vc):
    """The switch-off path: project_mla_values (torch.bmm into [T, H * 256] BF16), then GlmFp8Linear's quantize."""
    out = attn_output.new_empty((attn_output.shape[0], WIDTH))
    torch.bmm(attn_output.transpose(0, 1), w_vc, out=out.view(-1, M_HEADS, N_DIM).transpose(0, 1))
    return quantize(out)


def new_pair(runner, attn_output, w_vc):
    codes, scales = empty_input(attn_output, WIDTH)
    runner(attn_output, w_vc, codes, scales)
    return codes, scales


def scale_rows(scales: torch.Tensor, rows: int) -> torch.Tensor:
    """[rows, 128] view of the packed scales of the real rows (GlmFp8Output::store's swizzle undone)."""
    blocks = (rows + 127) // 128
    return scales.view(blocks, GROUPS, 32, 4).permute(0, 3, 2, 1).reshape(blocks * 128, GROUPS)[:rows]


def dummy_inputs(rows: int, device, seed: int = 0):
    """Served shapes and random data, plus planted rows. Head 0's w_vc is the identity and head 1's twice it, so
    their outputs are the planted inputs exactly: one outlier per 128 columns, BF16 subnormals, values near the BF16
    maximum (head 1 overflows them to inf: the scale and cast saturate), and peaks below the 1e-10 floor. Every 89th
    row is zero and every 97th row is scaled by 4096."""
    g = torch.Generator(device=device).manual_seed(seed)
    a = torch.randn((rows, M_HEADS, K_DIM), generator=g, device=device)
    a[::97] *= 4096.0
    t = torch.arange(rows, device=device)
    kind = t % 8
    big = torch.zeros_like(a[:, 0, :N_DIM])
    big[torch.arange(rows, device=device), t % 128] = 30000.0
    big[torch.arange(rows, device=device), 128 + t % 128] = -30000.0
    a[:, 0, :N_DIM] += torch.where((kind == 1)[:, None], big, 0.0)
    a[:, :2, :N_DIM] = torch.where((kind == 2)[:, None, None], a[:, :2, :N_DIM] * 2.0**-130, a[:, :2, :N_DIM])
    a[:, :2, :N_DIM] = torch.where((kind == 3)[:, None, None], a[:, :2, :N_DIM].sign() * 3.0e38, a[:, :2, :N_DIM])
    a[:, :2, :N_DIM] = torch.where((kind == 4)[:, None, None], a[:, :2, :N_DIM] * 1.0e-30, a[:, :2, :N_DIM])
    a[5::89] = 0.0
    w = torch.randn((M_HEADS, N_DIM, K_DIM), generator=g, device=device) * 0.05
    w[0] = torch.eye(N_DIM, K_DIM, device=device)
    w[1] = 2.0 * torch.eye(N_DIM, K_DIM, device=device)
    return a.to(torch.bfloat16), w.to(torch.bfloat16).transpose(1, 2)


def compare(ref, got, rows):
    """Differing code bytes and differing real-row scales."""
    codes = int((ref[0].view(torch.uint8) != got[0].view(torch.uint8)).sum())
    scales = int((scale_rows(ref[1], rows) != scale_rows(got[1], rows)).sum())
    return codes, scales


def autotune(rows: int, device) -> str:
    """Pick the fastest tactic at `rows` (max prefill tokens), byte-check it against today's path at `rows` and
    CHECK_ROWS, and engage it (sets RUNNER). Returns the one log line. Start-up only."""
    global RUNNER
    major, minor = torch.cuda.get_device_capability(device)
    arch_name = f"sm_{major}{minor}"
    arch = arch_key(major, minor)
    if arch is None:
        return f"GLM_V_FP8_GEMM OFF {arch_name} is not sm_10x"
    a, w = dummy_inputs(rows, device)
    codes, scales = empty_input(a, WIDTH)
    best, best_us = None, None
    for tactic in TACTICS[arch]:
        try:
            t0 = time.time()
            runner = GlmVFp8GemmRunner(tactic, arch)
            us = time_us(lambda: runner(a, w, codes, scales))
        except Exception as e:  # a candidate that fails to compile or run is skipped
            logger.warning("GLM_V_FP8_GEMM tactic %s skipped: %s: %s", tactic.name, type(e).__name__, str(e)[:300])
            continue
        logger.info("GLM_V_FP8_GEMM tactic %s rows=%d gemm_us=%.1f compile+time_s=%.1f",
                    tactic.name, rows, us, time.time() - t0)
        if best_us is None or us < best_us:
            best, best_us = runner, us
    if best is None:
        return f"GLM_V_FP8_GEMM OFF no tactic compiled and ran on {arch_name}"
    today_us = time_us(lambda: today_pair(a, w))
    new_us = time_us(lambda: new_pair(best, a, w))
    checked = [rows] + [r for r in CHECK_ROWS if r <= rows]
    for r in checked:
        sub = (a, w) if r == rows else dummy_inputs(r, device, seed=r)
        bad_codes, bad_scales = compare(today_pair(*sub), new_pair(best, *sub), r)
        if bad_codes or bad_scales:
            return (f"GLM_V_FP8_GEMM OFF {arch_name} tactic={best.tactic.name} rows={r}: {bad_codes} of "
                    f"{r * WIDTH} code bytes and {bad_scales} of {r * GROUPS} scales differ from today's path")
    del a, w, codes, scales, sub
    RUNNER = best
    return (f"GLM_V_FP8_GEMM ENGAGED {arch_name} tactic={best.tactic.name} rows={rows} "
            f"today_us={today_us:.1f} new_us={new_us:.1f} bytes=equal checked_rows={','.join(map(str, checked))}")
