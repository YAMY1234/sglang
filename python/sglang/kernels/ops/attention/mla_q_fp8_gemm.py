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
# Adapted from the NVIDIA CUTLASS CuTe DSL example
# examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py (copy bundled with flashinfer 3rdparty/cutlass).
# Changes: FP8 E4M3 output written through a BF16-rounded epilogue (explicit PTX cvt), TMA store only, tile /
# AB stages / ACC stages / cluster as parameters with per-arch tactic lists, resources looked up for the target
# arch (sm_103 or sm_107), and a pointer launcher for the absorbed-q bmm layout of the DSA prefill layer.
"""Absorbed MLA query written as FP8 by the GEMM (SGLANG_MLA_Q_FP8_GEMM).

q_out[t, h, :512] = fp8(bf16(q_nope[t, h, :] @ w_kc[h])) for all 64 heads in one persistent CuTe DSL launch; the
bytes equal torch.bmm (BF16) followed by the Triton rope/quantize cast. q_out[..., 512:] (the RoPE part) is left
to the backend's rope-only kernel.

CuTe convention: A (M, K, L), B (N, K, L), C (M, N, L) with M = T tokens, K = 192, N = 512, L = 64 heads.
  A = q_nope                       strides (H*256, 1, 256)   (q_nope is the [T, H, :192] split of q [T, H, 256])
  B = w_kc                         strides (192, 1, 192*512) (w_kc is stored [H, N, K] contiguous, K-major)
  C = q_out[..., :512]             strides (H*576, 1, 576)   FP8; TMA clips at N = 512 and at T
The strides are compiled in; T is a runtime argument, so one compile per process and tactic serves every batch.
Warp roles (192 threads): warps 0-3 epilogue (TMEM -> BF16 -> FP8 -> SMEM -> TMA store), warp 4 MMA, warp 5 TMA
load. No PDL.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from typing import Optional, Tuple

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
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

logger = logging.getLogger(__name__)

M_HEADS, K_DIM, N_DIM, Q_HEAD_DIM, OUT_HEAD_DIM = 64, 192, 512, 256, 576
# Smaller batches take today's bmm + cast: below this the GEMM's fixed launch / tail cost is not won back.
MIN_ROWS = 1024
CHECK_ROWS = (1, 257, 5003)


@dataclasses.dataclass(frozen=True)
class Tactic:
    name: str
    mma_tiler_mn: Tuple[int, int]
    use_2cta: bool
    cluster_mn: Tuple[int, int]
    ab_stages: Optional[int] = None  # None: as many as fit in SMEM after the C staging buffers
    acc_stages: int = 2
    c_stages: Optional[int] = None  # None: 2 plus whatever SMEM the AB ring leaves


# Start-up autotune candidates, fastest first where measured. sm_103: the five best forms on GB300 (QCAST).
# sm_107 (never run): reasons in OUT/QFP8/REPORT.md.
TACTICS = {
    "sm_103": (
        Tactic("256x256_2cta_c2x1", (256, 256), True, (2, 1)),
        Tactic("256x256_2cta_c4x1", (256, 256), True, (4, 1)),
        Tactic("256x256_2cta_c2x2", (256, 256), True, (2, 2)),
        Tactic("128x256_1cta_c1x1", (128, 256), False, (1, 1)),
        Tactic("256x128_2cta_c2x1", (256, 128), True, (2, 1)),
    ),
    "sm_107": (
        Tactic("256x256_2cta_c2x1", (256, 256), True, (2, 1)),
        Tactic("256x256_2cta_c2x2", (256, 256), True, (2, 2)),
        Tactic("256x256_2cta_c4x1", (256, 256), True, (4, 1)),
        Tactic("256x224_2cta_c2x1", (256, 224), True, (2, 1)),
        Tactic("256x128_2cta_c2x1_acc4", (256, 128), True, (2, 1), acc_stages=4),
    ),
}


def arch_key(major: int, minor: int) -> Optional[str]:
    if major == 10 and minor == 7:
        return "sm_107"
    if major == 10:
        return "sm_103"
    return None


# The layouts the compiled kernel addresses (strides are compiled in); anything else takes today's path.
def accepts_w_kc(w_kc: torch.Tensor) -> bool:
    """w_kc as deepseek_weight_loader leaves it: [H, K, N] viewed from [H, N, K] storage."""
    return (
        w_kc.dtype == torch.bfloat16
        and tuple(w_kc.shape) == (M_HEADS, K_DIM, N_DIM)
        and w_kc.stride() == (K_DIM * N_DIM, 1, K_DIM)
        and w_kc.data_ptr() % 16 == 0
    )


def accepts_q_nope(q_nope: torch.Tensor) -> bool:
    """q_nope as _split_q_nope_pe leaves it: the [..., :192] split of q [T, H, 256]."""
    return (
        q_nope.dtype == torch.bfloat16
        and q_nope.shape[1:] == (M_HEADS, K_DIM)
        and q_nope.stride() == (M_HEADS * Q_HEAD_DIM, Q_HEAD_DIM, 1)
        and q_nope.data_ptr() % 16 == 0
    )


@dsl_user_op
def cvt_f32x2_to_e4m3x2_via_bf16(a0, a1, *, loc=None, ip=None) -> cutlass.Uint16:
    """Low byte = e4m3(bf16(a0)), high byte = e4m3(bf16(a1)); bf16 RNE as cuBLAS writes it, e4m3 RNE satfinite."""
    return cutlass.Uint16(
        llvm.inline_asm(
            T.i16(),
            [cutlass.Float32(a0).ir_value(loc=loc, ip=ip), cutlass.Float32(a1).ir_value(loc=loc, ip=ip)],
            "{\n\t"
            ".reg .b32 bb;\n\t"
            ".reg .b16 bl, bh;\n\t"
            ".reg .f32 fl, fh;\n\t"
            "cvt.rn.bf16x2.f32 bb, $2, $1;\n\t"
            "mov.b32 {bl, bh}, bb;\n\t"
            "cvt.f32.bf16 fl, bl;\n\t"
            "cvt.f32.bf16 fh, bh;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 $0, fh, fl;\n\t"
            "}",
            "=h,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )

def _group_mma_modes(tensor: cute.Tensor) -> cute.Tensor:
    """((ATOM_M, ATOM_N), MMA_M, MMA_N, ...) -> ((ATOM_M, MMA_M), (ATOM_N, MMA_N), ...)."""
    layout = tensor.layout
    composed = isinstance(layout, cute.ComposedLayout)
    outer = layout.outer if composed else layout
    s, d = outer.shape, outer.stride
    new = cute.make_layout(
        shape=((s[0][0], s[1]), (s[0][1], s[2]), *s[3:]),
        stride=((d[0][0], d[1]), (d[0][1], d[2]), *d[3:]),
    )
    if composed:
        new = cute.make_composed_layout(layout.inner, layout.offset, new)
    return cute.make_tensor(tensor.iterator, new)

class MlaQFp8Gemm:
    """Persistent BF16 x BF16 -> FP32 (TMEM) -> BF16 -> FP8 E4M3 batched GEMM, TMA in, TMA out."""

    def __init__(self, tactic: Tactic, arch: str):
        self.tactic = tactic
        self.arch = arch  # "sm_103" or "sm_107": SMEM / TMEM capacity lookups
        self.acc_dtype = cutlass.Float32
        self.use_2cta_instrs = tactic.use_2cta
        self.cluster_shape_mn = tactic.cluster_mn
        self.mma_tiler_mn = tactic.mma_tiler_mn
        self.mma_tiler = (*tactic.mma_tiler_mn, 1)
        self.cta_group = tcgen05.CtaGroup.TWO if tactic.use_2cta else tcgen05.CtaGroup.ONE
        self.occupancy = 1
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * 6
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2

    def __str__(self):  # part of the mangled kernel name
        return f"mla_q_fp8_{self.arch}_{self.tactic.name}"

    def _create_tiled_mma(self):
        return utils.sm100.make_trivial_tiled_mma(
            self.a_dtype, self.a_major_mode, self.b_major_mode, self.acc_dtype, self.cta_group, self.mma_tiler[:2]
        )

    def _setup_attributes(self):
        tiled_mma = self._create_tiled_mma()
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4  # 4 x K16 = one 64-element (128 B) K block per AB stage
        self.mma_tiler = (self.mma_tiler[0], self.mma_tiler[1], mma_inst_shape_k * mma_inst_tile_k)
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        self.epi_tile = utils.sm100.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk, self.use_2cta_instrs, self.c_layout, self.c_dtype
        )
        c_smem_layout_one = utils.sm100.make_smem_layout_epi(self.c_dtype, self.c_layout, self.epi_tile, 1)
        self.smem_capacity = utils.get_smem_capacity_in_bytes(self.arch)

        a_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
        b_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
        ab_bytes = cute.size_in_bytes(self.a_dtype, a_one) + cute.size_in_bytes(self.b_dtype, b_one)
        c_bytes = cute.size_in_bytes(self.c_dtype, c_smem_layout_one)
        reserved = 1024  # mbarriers + TMEM pointer
        t = self.tactic
        num_c = t.c_stages if t.c_stages is not None else 2
        if t.ab_stages is not None:
            num_ab = t.ab_stages
        else:
            num_ab = (self.smem_capacity - reserved - num_c * c_bytes) // ab_bytes
        if t.c_stages is None:
            num_c += (self.smem_capacity - reserved - num_ab * ab_bytes - num_c * c_bytes) // c_bytes
        if num_ab < 2 or reserved + num_ab * ab_bytes + num_c * c_bytes > self.smem_capacity:
            raise ValueError(f"{t.name}: {num_ab} AB stages and {num_c} C stages do not fit in SMEM")
        self.num_ab_stage, self.num_c_stage, self.num_acc_stage = num_ab, num_c, t.acc_stages

        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        self.c_smem_layout_staged = utils.sm100.make_smem_layout_epi(
            self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
        self.num_tmem_alloc_cols = cutlass.memory.get_num_tmem_alloc_cols(
            acc_fake, arch="sm_107" if self.arch == "sm_107" else "sm_100"
        )

    @cute.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, max_active_clusters: cutlass.Constexpr,
                 stream: cuda.CUstream, scales: Optional[cute.Tensor] = None):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c)

        tiled_mma = self._create_tiled_mma()
        self._setup_attributes()
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size

        epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), c, epi_smem_layout, self.epi_tile
        )

        c_shape = cute.slice_(self.cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        self.tile_sched_params = utils.PersistentTileSchedulerParams(num_ctas_mnl, (*self.cluster_shape_mn, 1))
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(self.tile_sched_params, max_active_clusters)

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
            scales,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        scales: Optional[cute.Tensor],
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer)
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()

        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_acc_consumer_threads)
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )

        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )

        a_full_mcast_mask = None
        b_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

        # (bM, bK, RestM, RestK, RestL) / (bN, bK, RestN, RestK, RestL) / (bM, bN, RestM, RestN, RestL)
        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
        k_tile_cnt = cute.size(gA_mkl, mode=[3])

        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)
        if cutlass.const_expr(scales is not None):
            # (m, n, l) of every accumulator element, partitioned like C: the MX epilogue's rows and scale columns
            cC_mnl = cute.local_tile(
                cute.make_identity_tensor(mC_mnl.shape), cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
            )
            tCcC = thr_mma.partition_C(cC_mnl)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        # ---- TMA load warp ----
        if warp_idx == self.tma_warp_id:
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                tBgB_slice = tBgB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]
                ab_producer.reset()
                peek_ab_empty_status = ab_producer.try_acquire()
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, handle.count)],
                        tAsA[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, handle.count)],
                        tBsB[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=b_full_mcast_mask,
                    )
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        peek_ab_empty_status = ab_producer.try_acquire()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            ab_producer.tail()

        # ---- MMA warp ----
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            while work_tile.is_valid_tile:
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                ab_consumer.reset()
                peek_ab_full_status = cutlass.Boolean(1)
                if is_leader_cta:
                    peek_ab_full_status = ab_consumer.try_wait()
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in range(k_tile_cnt):
                    if is_leader_cta:
                        handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                        num_kblocks = cute.size(tCrA, mode=[2])
                        for kblk_idx in cutlass.range(num_kblocks, unroll_full=True):
                            kblk_crd = (None, None, kblk_idx, handle.index)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kblk_crd], tCrB[kblk_crd], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        handle.release()
                        peek_ab_full_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_full_status = ab_consumer.try_wait()
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            acc_pipeline.producer_tail(acc_producer_state)

        sC = smem.allocate_tensor(
            element_type=self.c_dtype,
            layout=c_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=c_smem_layout_staged.inner,
        )

        # ---- Epilogue warps ----
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id))
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage, producer_group=c_producer_group
            )
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                num_tiles_executed = tile_sched.num_tiles_executed
                if cutlass.const_expr(scales is None):
                    acc_consumer_state = self.epilogue_fp8(
                        tidx,
                        warp_idx,
                        tma_atom_c,
                        tCtAcc_base,
                        sC,
                        tCgC,
                        epi_tile,
                        num_tiles_executed,
                        mma_tile_coord_mnl,
                        acc_consumer_state,
                        acc_pipeline,
                        c_pipeline,
                    )
                else:
                    # The per-row MX epilogue of a subclass (glm_v_fp8_gemm): codes by TMA, scales to `scales`.
                    acc_consumer_state = self.epilogue_mx(
                        tidx,
                        warp_idx,
                        tma_atom_c,
                        tCtAcc_base,
                        sC,
                        tCgC,
                        tCcC,
                        scales,
                        mC_mnl.shape[0],
                        epi_tile,
                        num_tiles_executed,
                        mma_tile_coord_mnl,
                        acc_consumer_state,
                        acc_pipeline,
                        c_pipeline,
                    )
            c_pipeline.producer_tail()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

    @cute.jit
    def epilogue_fp8(
        self,
        epi_tidx: cutlass.Int32,
        warp_idx: cutlass.Int32,
        tma_atom_c: cute.CopyAtom,
        tCtAcc_base: cute.Tensor,
        sC: cute.Tensor,
        tCgC_base: cute.Tensor,
        epi_tile: cute.Tile,
        num_tiles_executed: cutlass.Int32,
        mma_tile_coord_mnl: Tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        acc_consumer_state: pipeline.PipelineState,
        acc_pipeline: pipeline.PipelineAsync,
        c_pipeline: pipeline.PipelineTmaStore,
    ) -> pipeline.PipelineState:
        tCgC = _group_mma_modes(tCgC_base)
        tCtAcc = _group_mma_modes(tCtAcc_base)

        copy_atom_t2r = utils.sm100.get_tmem_load_op(
            self.cta_tile_shape_mnk, self.c_layout, self.c_dtype, self.acc_dtype, epi_tile, self.use_2cta_instrs
        )
        tAcc_epi = cute.flat_divide(tCtAcc, epi_tile)  # (EPI_M, EPI_N, EPI_RM, EPI_RN, STAGE)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
        tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
        tCgC_epi = cute.flat_divide(tCgC, epi_tile)
        tTR_gC = thr_copy_t2r.partition_D(tCgC_epi)
        # Both register fragments are compact over the same shape: flat index i is the same output element.
        tTR_rAcc = cute.make_rmem_tensor(tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype)
        tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
        n_regs = cute.size(tTR_rAcc)
        rC_u16 = cute.make_tensor(
            cute.recast_ptr(tTR_rC.iterator, dtype=cutlass.Uint16), cute.make_layout(n_regs // 2)
        )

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

        acc_pipeline.consumer_wait(acc_consumer_state)

        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
        num_prev_subtiles = num_tiles_executed * subtile_cnt
        for subtile_idx in range(subtile_cnt):
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile_idx)], tTR_rAcc)
            for i in cutlass.range_constexpr(n_regs // 2):
                rC_u16[i] = cvt_f32x2_to_e4m3x2_via_bf16(tTR_rAcc[2 * i], tTR_rAcc[2 * i + 1])
            c_buffer = (num_prev_subtiles + subtile_idx) % self.num_c_stage
            cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
            cute.arch.fence_proxy("async.shared", space="cta")
            epilog_sync_barrier.arrive_and_wait()
            if warp_idx == self.epilogue_warp_id[0]:
                cute.copy(tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)])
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
    t: cutlass.Int32,
    max_active_clusters: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    a = cute.make_tensor(
        a_ptr, cute.make_layout((t, K_DIM, M_HEADS), stride=(M_HEADS * Q_HEAD_DIM, 1, Q_HEAD_DIM))
    )
    b = cute.make_tensor(b_ptr, cute.make_layout((N_DIM, K_DIM, M_HEADS), stride=(K_DIM, 1, K_DIM * N_DIM)))
    c = cute.make_tensor(
        c_ptr, cute.make_layout((t, N_DIM, M_HEADS), stride=(M_HEADS * OUT_HEAD_DIM, 1, OUT_HEAD_DIM))
    )
    gemm_op(a, b, c, max_active_clusters, stream)


_GMEM = cute.AddressSpace.gmem


def _ptrs(q_nope: torch.Tensor, w_kc: torch.Tensor, out: torch.Tensor):
    return (
        make_ptr(cutlass.BFloat16, q_nope.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(cutlass.BFloat16, w_kc.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, out.data_ptr(), _GMEM, assumed_align=16),
    )


def compile_tactic(tactic: Tactic, arch: str, max_active_clusters: int):
    """One compile serves every T and address; the pointer values passed here only fix the types."""
    return cute.compile(
        _launch,
        MlaQFp8Gemm(tactic, arch),
        make_ptr(cutlass.BFloat16, 16, _GMEM, assumed_align=16),
        make_ptr(cutlass.BFloat16, 16, _GMEM, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, 16, _GMEM, assumed_align=16),
        cutlass.Int32(1),
        max_active_clusters,
        cuda.CUstream(0),
    )


class MlaQFp8GemmRunner:
    """One compiled tactic. Call it on the current torch stream: no host sync, no allocation."""

    def __init__(self, tactic: Tactic, arch: str):
        self.tactic = tactic
        cl = tactic.cluster_mn[0] * tactic.cluster_mn[1]
        self.max_active_clusters = utils.HardwareInfo().get_max_active_clusters(cl)
        self.compiled = compile_tactic(tactic, arch, self.max_active_clusters)

    def __call__(self, q_nope: torch.Tensor, w_kc: torch.Tensor, out: torch.Tensor) -> None:
        """out [T, H, 576] FP8 contiguous: writes out[..., :512] only."""
        a, b, c = _ptrs(q_nope, w_kc, out)
        self.compiled(a, b, c, q_nope.shape[0], cuda.CUstream(torch.cuda.current_stream().cuda_stream))


# Set once per process by autotune(); None means today's path.
RUNNER: Optional[MlaQFp8GemmRunner] = None


def run(q_nope: torch.Tensor, w_kc: torch.Tensor) -> torch.Tensor:
    """The absorbed query as the FP8 [T, H, 576] attention input with [..., :512] written; [..., 512:] is the
    backend's (mla_quantize_and_rope_for_fp8 with an FP8 q)."""
    out = torch.empty(
        (q_nope.shape[0], M_HEADS, OUT_HEAD_DIM), dtype=torch.float8_e4m3fn, device=q_nope.device
    )
    RUNNER(q_nope, w_kc, out)
    return out


def _dummy_inputs(rows: int, device, seed: int = 0):
    """Served shapes; every 97th token row (and its rope) is scaled so the FP8 casts saturate."""
    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((rows, M_HEADS, Q_HEAD_DIM), generator=g, device=device, dtype=torch.float32)
    q[::97] *= 256.0
    q = q.to(torch.bfloat16)
    w_kc = (
        (torch.randn((M_HEADS, N_DIM, K_DIM), generator=g, device=device) * 0.05)
        .to(torch.bfloat16)
        .transpose(1, 2)
    )
    k_nope = torch.randn((rows, N_DIM), generator=g, device=device).to(torch.bfloat16)
    k_rope = torch.randn((rows, Q_HEAD_DIM - K_DIM), generator=g, device=device).to(torch.bfloat16)
    max_pos = 65536
    angle = torch.rand((max_pos, 32), generator=g, device=device) * 6.2831853
    cos_sin = torch.cat([angle.cos(), angle.sin()], dim=-1).contiguous()
    pos = torch.randint(0, max_pos, (rows,), generator=g, device=device, dtype=torch.int64)
    return q, w_kc, k_nope, k_rope, cos_sin, pos


def today_pair(q, w_kc, k_nope, k_rope, cos_sin, pos):
    """The served switch-off path: torch.bmm (BF16) + mla_quantize_and_rope_for_fp8 (q and K)."""
    from sglang.kernels.ops.attention.utils import mla_quantize_and_rope_for_fp8

    q_nope, q_pe = q.split([K_DIM, Q_HEAD_DIM - K_DIM], dim=-1)
    q_nope_out = torch.bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1)
    return mla_quantize_and_rope_for_fp8(
        q_nope_out, q_pe, k_nope, k_rope, pos, cos_sin, False, N_DIM, Q_HEAD_DIM - K_DIM
    )[0]


def new_pair(runner, q, w_kc, k_nope, k_rope, cos_sin, pos):
    """The switch-on path: this GEMM + the rope-only form of mla_quantize_and_rope_for_fp8 (no K)."""
    from sglang.kernels.ops.attention.utils import mla_quantize_and_rope_for_fp8

    q_nope, q_pe = q.split([K_DIM, Q_HEAD_DIM - K_DIM], dim=-1)
    out = torch.empty((q.shape[0], M_HEADS, OUT_HEAD_DIM), dtype=torch.float8_e4m3fn, device=q.device)
    runner(q_nope, w_kc, out)
    return mla_quantize_and_rope_for_fp8(
        out, q_pe, k_nope, k_rope, pos, cos_sin, False, N_DIM, Q_HEAD_DIM - K_DIM, need_k=False
    )[0]


def time_us(fn, iters: int = 5, warmup: int = 2) -> float:
    """Median of `iters` CUDA-event timings of fn() on the current stream (start-up only: it syncs)."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1e3)
    return sorted(ts)[len(ts) // 2]


def autotune(rows: int, device) -> Optional[str]:
    """Pick the fastest tactic at `rows` (max prefill tokens), byte-check it against today's path at `rows` and
    CHECK_ROWS, and engage it (sets RUNNER). Returns the one log line. Start-up only."""
    global RUNNER
    major, minor = torch.cuda.get_device_capability(device)
    arch_name = f"sm_{major}{minor}"
    arch = arch_key(major, minor)
    if arch is None:
        return f"MLA_Q_FP8_GEMM OFF {arch_name} is not sm_10x"
    if os.environ.get("SGLANG_ROPEQUANT_IMPL") != "triton":
        return "MLA_Q_FP8_GEMM OFF needs SGLANG_ROPEQUANT_IMPL=triton (the rope-only form is a Triton kernel)"
    data = _dummy_inputs(rows, device)
    q_nope = data[0][..., :K_DIM]
    out = torch.empty((rows, M_HEADS, OUT_HEAD_DIM), dtype=torch.float8_e4m3fn, device=device)
    best, best_us = None, None
    for tactic in TACTICS[arch]:
        try:
            t0 = time.time()
            runner = MlaQFp8GemmRunner(tactic, arch)
            us = time_us(lambda: runner(q_nope, data[1], out))
        except Exception as e:  # a candidate that fails to compile or run is skipped
            logger.warning("MLA_Q_FP8_GEMM tactic %s skipped: %s: %s", tactic.name, type(e).__name__, str(e)[:300])
            continue
        logger.info("MLA_Q_FP8_GEMM tactic %s rows=%d gemm_us=%.1f compile+time_s=%.1f",
                    tactic.name, rows, us, time.time() - t0)
        if best_us is None or us < best_us:
            best, best_us = runner, us
    if best is None:
        return f"MLA_Q_FP8_GEMM OFF no tactic compiled and ran on {arch_name}"
    today_us = time_us(lambda: today_pair(*data))
    new_us = time_us(lambda: new_pair(best, *data))
    checked = [rows] + [r for r in CHECK_ROWS if r <= rows]
    for r in checked:
        sub = data if r == rows else _dummy_inputs(r, device, seed=r)
        ref = today_pair(*sub).view(torch.uint8)
        got = new_pair(best, *sub).view(torch.uint8)
        diff = int((ref != got).sum())
        if diff:
            return (f"MLA_Q_FP8_GEMM OFF {arch_name} tactic={best.tactic.name} rows={r}: "
                    f"{diff} of {ref.numel()} q bytes differ from today's path")
    del data, q_nope, out, sub, ref, got
    RUNNER = best
    return (f"MLA_Q_FP8_GEMM ENGAGED {arch_name} tactic={best.tactic.name} rows={rows} "
            f"today_us={today_us:.1f} new_us={new_us:.1f} bytes=equal checked_rows={','.join(map(str, checked))}")
