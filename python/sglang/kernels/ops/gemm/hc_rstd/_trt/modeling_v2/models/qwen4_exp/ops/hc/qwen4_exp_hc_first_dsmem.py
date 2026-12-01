# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""K30: K18's fused write-back + first projection with the stream reduction done in the cluster.

A cluster of 8 CTAs (4 tcgen05 CTA pairs, cluster shape (2, 4)) owns one 256-row tile; pair s does stream s's
K range (2560 columns, 40 k blocks) exactly as `qwen4_exp_hc_first_fused` does (combined = bf16(R + gate * y) written
out, sum of squares, A = bf16(c * (1 + w))). A pair's K range is a whole stream, so its rstd is known after the
transform; the epilogue scales the fp32 partial logits by it and reduce-scatters them over DSMEM: 16-column block b
is owned by the pair b % 4, the other three pairs store their scaled block into the owner's shared memory (the
drained operand ring), and the owner adds the four in stream order and writes low = bf16(silu(acc / C)), the next
gate's fp32 totals and (optionally) the next gate itself. No partial logits reach HBM and there is no combine kernel.
"""

from __future__ import annotations

import os
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from sglang.kernels.ops.gemm.hc_rstd._trt.flashinfer_utils import get_env_enable_pdl
from sglang.kernels.ops.gemm.hc_rstd._trt.kernels.blackwell.custom_pipeline import PipelineTmaUmma, PipelineUmmaAsync
from sglang.kernels.ops.gemm.hc_rstd._trt.kernels.blackwell.utils import make_ptr
from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_first_fused import (
    BK,
    NCOL,
    NH0,
    NH1,
    _add1,
    _bits,
    _div_rn,
    _lds_f32,
    _ldg_f32,
    _lds_v4,
    _mul,
    _rsqrt,
    _shfl_bfly,
    _sigmoid_fast,
    _st_global_v8,
    _stg_f32,
    _sts_f32,
    _sts_v4,
)
from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_inject_norm import (
    _bf16_hi,
    _bf16_lo,
    _bf16x2,
    _fma,
    _ldg_v4,
    _mapa,
    _st_dsmem_v4,
    _stg_v4,
)
from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_up_gate_mean import (
    _asm,
    _st_global_v4,
)

_PDL = get_env_enable_pdl()
_A_STAGES = int(os.environ.get("K30_A_STAGES", "4"))
_B_STAGES = int(os.environ.get("K30_B_STAGES", "4"))
_GROUPS = 2
#: K30: let the dependent grid (up_gate_mean) launch once every CTA reached its epilogue (PDL; its own
#: griddepcontrol.wait still waits for this grid's completion and memory).
_LAUNCH_DEP = os.environ.get("K30_LAUNCH_DEP", "0") == "1"
#: 16-column blocks holding the rank + C = 324 useful columns (block 20 = the C inject columns 320..323).
NBLK = 21
#: owned blocks per pair (b % 4 == s, b < 21): at most 6; receive slots per owned block: the 3 other streams.
_RECV_BLOCK_BYTES = 128 * 16 * 4


@dsl_user_op
def _gate_exact(t, *, loc=None, ip=None):
    """2 / (1 + expf(-t / 4)) with div.rn and libdevice's __nv_expf sequence (the Triton gate's bits)."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(t)],
            "{ .reg .f32 q, x, a, b, c, d, e, f, s, h; .reg .b32 r, k;\n"
            "div.rn.f32 q, $1, 0f40800000;\n"
            "neg.f32 x, q;\n"
            "fma.rn.f32 a, x, 0f3BBB989D, 0f3F000000;\n"
            "cvt.sat.f32.f32 b, a;\n"
            "fma.rm.f32 c, b, 0f437C0000, 0f4B400001;\n"
            "add.f32 d, c, 0fCB40007F;\n"
            "neg.f32 d, d;\n"
            "fma.rn.f32 e, x, 0f3FB8AA3B, d;\n"
            "fma.rn.f32 f, x, 0f32A57060, e;\n"
            "mov.b32 r, c;\n"
            "shl.b32 k, r, 23;\n"
            "mov.b32 s, k;\n"
            "ex2.approx.ftz.f32 h, f;\n"
            "mul.f32 h, h, s;\n"
            "add.f32 h, h, 0f3F800000;\n"
            "div.rn.f32 $0, 0f40000000, h; }",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bits_f32(w, *, loc=None, ip=None):
    return cutlass.Float32(_asm(T.f32(), [cutlass.Int32(w)], "mov.b32 $0, $1;", "=f,r", loc, ip))


class HcFirstDsmemKernel:
    def __init__(self, hc: int, hidden: int, rank: int, eps: float = 1e-6, gate_out: bool = False):
        assert hc == 4 and hidden % BK == 0 and rank + hc <= NBLK * 16 and rank % 16 == 0
        self.hc, self.hidden, self.rank, self.eps = hc, hidden, rank, eps
        self.gate_out = gate_out
        self.kt = hidden // BK  # k blocks a pair (one stream)
        assert self.kt % 2 == 0
        self.num_stages = _A_STAGES
        self.num_b_stages = _B_STAGES
        self.groups = _GROUPS
        self.acc_dtype = cutlass.Float32
        self.io_dtype = cutlass.BFloat16
        self.cta_group = tcgen05.CtaGroup.TWO
        self.cluster_shape_mn = (2, 4)
        self.mma_tiler = (256, NH0, BK)
        self.mma_tiler1 = (256, NH1, BK)
        self.tw = 16  # transform / epilogue warps (4 quarters of 128 threads in the epilogue)
        self.mma_warp_id = self.tw
        self.tma_warp_id = self.tw + 1
        self.tmb_warp_id = self.tw + 2
        self.threads_per_cta = 32 * (self.tw + 3)
        self.epi_bar_id = 1
        self.tmem_bar_id = 2

    def _setup(self):
        k_major = utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = utils.sm100.make_trivial_tiled_mma(
            self.io_dtype, self.io_dtype, k_major, k_major, self.acc_dtype, self.cta_group, self.mma_tiler[:2]
        )
        tiled_mma1 = utils.sm100.make_trivial_tiled_mma(
            self.io_dtype, self.io_dtype, k_major, k_major, self.acc_dtype, self.cta_group, self.mma_tiler1[:2]
        )
        # The cluster (pipelines' masks) and one pair (the TMA atoms: nothing is multicast across pairs).
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.pair_layout_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
        self.a_smem_staged = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.io_dtype, self.num_stages)
        self.b_smem_staged = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.io_dtype, self.num_b_stages)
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
        y_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        low_ptr: cute.Pointer,
        tot_ptr: cute.Pointer,
        rstd_ptr: cute.Pointer,
        gout_ptr: cute.Pointer,
        tiles: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        width = self.hc * self.hidden
        tiled_mma, tiled_mma1 = self._setup()
        a = cute.make_tensor(hc_ptr, cute.make_layout((m, width, 1), stride=(width, 1, 0)))
        b = cute.make_tensor(b_ptr, cute.make_layout((NH0, width, 1), stride=(width, 1, 0)))
        b1 = cute.make_tensor(b_ptr + NH0 * width, cute.make_layout((NH1, width, 1), stride=(width, 1, 0)))
        a_one = cute.slice_(self.a_smem_staged, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(), a, a_one, self.mma_tiler, tiled_mma, self.pair_layout_vmnk.shape
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B((2, 1), tiled_mma.thr_id)
        b_one = cute.slice_(self.b_smem_staged, (None, None, None, 0))
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_one, self.mma_tiler, tiled_mma, self.pair_layout_vmnk.shape
        )
        b1_one = cute.slice_(self.b1_smem_staged, (None, None, None, 0))
        tma_atom_b1, tma_b1 = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b1, b1_one, self.mma_tiler1, tiled_mma1, self.pair_layout_vmnk.shape
        )
        self.a_bytes = cute.size_in_bytes(self.io_dtype, a_one)
        ymat = cute.make_tensor(y_ptr, cute.make_layout((m, self.hidden, 1), stride=(self.hidden, 1, 0)))
        tma_atom_y, tma_y = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(), ymat, a_one, self.mma_tiler, tiled_mma, self.pair_layout_vmnk.shape
        )
        self.b_bytes = (cute.size_in_bytes(self.io_dtype, b_one) + cute.size_in_bytes(self.io_dtype, b1_one)) * 2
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
            gate.iterator.toint(),
            c_ptr.toint(),
            low_ptr.toint(),
            tot_ptr.toint(),
            rstd_ptr.toint(),
            gout_ptr.toint(),
            m,
            self.cluster_layout_vmnk,
            self.a_smem_staged,
            self.b_smem_staged,
            self.b1_smem_staged,
        ).launch(
            grid=[2, 4, tiles],
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=_PDL,
        )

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
        gate_base: cutlass.Int64,
        c_base: cutlass.Int64,
        low_base: cutlass.Int64,
        tot_base: cutlass.Int64,
        rstd_base: cutlass.Int64,
        gout_base: cutlass.Int64,
        m: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_staged: cute.ComposedLayout,
        b_smem_staged: cute.ComposedLayout,
        b1_smem_staged: cute.ComposedLayout,
    ):
        hc, hid, rank = self.hc, self.hidden, self.rank
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        v, sp, m_tile = cute.arch.block_idx()  # CTA of the pair, stream (= pair in the cluster), row tile
        is_leader = v == 0
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cluster_coord = cluster_layout_vmnk.get_flat_coord(cta_rank)
        kt = self.kt
        kt0 = sp * kt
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

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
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
            mcast_mode_mn=(0, 1),  # B is the pair's own (2-SM load), nothing crosses pairs
        ).make_participants()
        a_pipe = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.a_mbar.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * (self.tw // self.groups)),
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
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=self.tmem_bar_id, num_threads=32 * (1 + self.tw))
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sA = smem.allocate_tensor(
            element_type=self.io_dtype, layout=a_smem_staged.outer, byte_alignment=1024, swizzle=a_smem_staged.inner
        )
        sY = smem.allocate_tensor(
            element_type=self.io_dtype, layout=a_smem_staged.outer, byte_alignment=1024, swizzle=a_smem_staged.inner
        )
        sB = smem.allocate_tensor(
            element_type=self.io_dtype, layout=b_smem_staged.outer, byte_alignment=1024, swizzle=b_smem_staged.inner
        )
        sB1 = smem.allocate_tensor(
            element_type=self.io_dtype, layout=b1_smem_staged.outer, byte_alignment=1024, swizzle=b1_smem_staged.inner
        )

        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        thr_mma = tiled_mma.get_slice(v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        gY_mkl = cute.local_tile(mY_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        tCgY = thr_mma.partition_A(gY_mkl)
        tYsY, tYgY = cpasync.tma_partition(
            tma_atom_y, 0, cute.make_layout(1), cute.group_modes(sY, 0, 3), cute.group_modes(tCgY, 0, 3)
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3)
        )
        gB1_nkl = cute.local_tile(mB1_nkl, cute.slice_(self.mma_tiler1, (0, None, None)), (None, None, None))
        tCgB1 = tiled_mma1.get_slice(v).partition_B(gB1_nkl)
        tB1sB1, tB1gB1 = cpasync.tma_partition(
            tma_atom_b1, 0, cute.make_layout(1), cute.group_modes(sB1, 0, 3), cute.group_modes(tCgB1, 0, 3)
        )
        b_mcast = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, cluster_coord, mcast_mode=1)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        tCrA1 = tiled_mma1.make_fragment_A(sA)
        tCrB1 = tiled_mma1.make_fragment_B(sB1)
        acc0_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C(self.mma_tiler[:2]))
        acc1_fake = tiled_mma1.make_fragment_C(tiled_mma1.partition_shape_C(self.mma_tiler1[:2]))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        # ------------------------------------------------------------ TMA warp (A raw: residual + block output)
        if warp_idx == self.tma_warp_id:
            cute.arch.griddepcontrol_wait()
            a_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
            tAgA_t = tAgA[(None, m_tile, None, 0)]
            tYgY_t = tYgY[(None, m_tile, None, 0)]
            for j in cutlass.range(kt, unroll=1):
                ai = a_state.index
                a_pipe.producer_acquire(a_state)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(raw_full + ai, 2 * self.a_bytes)
                cute.copy(tma_atom_a, tAgA_t[(None, kt0 + j)], tAsA[(None, ai)], tma_bar_ptr=raw_full + ai)
                cute.copy(tma_atom_y, tYgY_t[(None, j)], tYsY[(None, ai)], tma_bar_ptr=raw_full + ai)
                a_state.advance()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

        # ------------------------------------------------------------ TMA warp (B: the first weight)
        if warp_idx == self.tmb_warp_id:
            for j in cutlass.range(kt, unroll=1):
                handle = b_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_b, tBgB[(None, 0, kt0 + j, 0)], tBsB[(None, handle.index)],
                    tma_bar_ptr=handle.barrier, mcast_mask=b_mcast,
                )
                cute.copy(
                    tma_atom_b1, tB1gB1[(None, 0, kt0 + j, 0)], tB1sB1[(None, handle.index)],
                    tma_bar_ptr=handle.barrier, mcast_mask=b_mcast,
                )
            b_producer.tail()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

        # ------------------------------------------------------------ MMA warp
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc0 = cute.make_tensor(tmem_ptr, acc0_fake.layout)
            tCtAcc1 = cute.make_tensor(tmem_ptr + NH0, acc1_fake.layout)
            acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            if is_leader:
                acc_pipeline.producer_acquire(acc_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                tiled_mma1.set(tcgen05.Field.ACCUMULATE, False)
                for j in cutlass.range(kt, unroll=1):
                    b_handle = b_consumer.wait_and_advance()
                    a_handle = a_consumer.wait_and_advance()
                    num_kblocks = cute.size(tCrA, mode=[2])
                    for kk in cutlass.range(num_kblocks, unroll_full=True):
                        cute.gemm(
                            tiled_mma, tCtAcc0, tCrA[(None, None, kk, a_handle.index)],
                            tCrB[(None, None, kk, b_handle.index)], tCtAcc0,
                        )
                        cute.gemm(
                            tiled_mma1, tCtAcc1, tCrA1[(None, None, kk, a_handle.index)],
                            tCrB1[(None, None, kk, b_handle.index)], tCtAcc1,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        tiled_mma1.set(tcgen05.Field.ACCUMULATE, True)
                    b_handle.release()
                    a_handle.release()
                acc_pipeline.producer_commit(acc_state)
            acc_state.advance()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            # keeps the leader alive until both CTAs' epilogues released the accumulator
            acc_pipeline.producer_tail(acc_state)

        # ------------------------------------------------------------ transform + epilogue
        if warp_idx < self.tw:
            cute.arch.griddepcontrol_wait()
            tmem.allocate(self.num_tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            G = self.groups
            gt = 32 * self.tw // G
            nch = 1024 // gt
            grp = tidx // gt
            tg = tidx % gt
            q = (tg & 7) ^ ((tg >> 3) & 7)
            op_addr = cutlass.Int32(sA.iterator.toint()) + tg * 16
            op_stage = cute.size_in_bytes(self.io_dtype, cute.slice_(a_smem_staged, (None, None, None, 0)))
            width = hc * hid
            S = self.num_stages
            y_addr = cutlass.Int32(sY.iterator.toint()) + tg * 16
            ss_addr = cutlass.Int32(storage.ss_buf.data_ptr().toint())
            acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            row0 = m_tile * 256 + v * 128 + (tg >> 3)
            rows64 = [cutlass.Int64(cutlass.min(row0 + (gt // 8) * jj, m - 1)) for jj in range(nch)]
            okr = [1 + ((m - 1 - (row0 + (gt // 8) * jj)) >> 31) for jj in range(nch)]
            gv = [_ldg_f32(gate_base + (rows64[jj] * hc + cutlass.Int64(sp)) * 4) for jj in range(nch)]
            ssa = cute.make_rmem_tensor((nch,), cutlass.Float32)
            for jj in cutlass.range_constexpr(nch):
                ssa[jj] = cutlass.Float32(0.0)
            wbuf = cute.make_rmem_tensor((4,), cutlass.Int32)
            w0 = _ldg_v4(w_base + cutlass.Int64((kt0 + grp) * BK + q * 8) * 2, cutlass.Int32(1))
            for e in cutlass.range_constexpr(4):
                wbuf[e] = w0[e]
            for j in cutlass.range(grp, kt, G, unroll=1):
                ww = [wbuf[e] for e in range(4)]
                ccol = cutlass.Int64((kt0 + j) * BK + q * 8)
                if j + G < kt:
                    wn = _ldg_v4(w_base + cutlass.Int64((kt0 + j + G) * BK + q * 8) * 2, cutlass.Int32(1))
                    for e in cutlass.range_constexpr(4):
                        wbuf[e] = wn[e]
                w1 = []
                for word in ww:
                    w1 += [_add1(_bf16_lo(word)), _add1(_bf16_hi(word))]
                ai = j % S
                cute.arch.mbarrier_wait(raw_full + ai, (j // S) % 2)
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
                    _stg_v4(c_base + (rows64[jj] * width + ccol) * 2, cutlass.Int32(okr[jj]), cws[0], cws[1], cws[2],
                            cws[3])
                    _sts_v4(base + jj * (gt * 16), *out)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    a_pipe.sync_object_full.arrive(ai, a_pipe.producer_mask)

            # rstd of the stream per row (the whole stream's K range is this pair's): 8 lanes a row, then group 1's
            # sums handed to group 0, which forms rstd into ss_buf and stores it.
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
                        rr = _rsqrt(_div_rn(tot, cutlass.Float32(hid)) + cutlass.Float32(self.eps))
                        _sts_f32(ss_addr + ((tg >> 3) + (gt // 8) * jj) * 4, rr)
                        if okr[jj] == 1:
                            _stg_f32(rstd_base + (rows64[jj] * hc + cutlass.Int64(sp)) * 4, rr)
            cute.arch.barrier(barrier_id=self.epi_bar_id, number_of_threads=32 * self.tw)

            # ---------------- epilogue: quarter qd of the 16 warps reads TMEM lanes 32 (w % 4).. of its column blocks
            lt = tidx % 128
            qd = tidx // 128
            row = m_tile * 256 + v * 128 + lt
            row64 = cutlass.Int64(row)
            rrow = _lds_f32(ss_addr + lt * 4)
            # the drained operand ring receives the scaled partials: [owned block (6)][sender slot (3)][128 rows][16]
            recv = cutlass.Int32(sA.iterator.toint())
            swz = lt & 3
            acc_pipeline.consumer_wait(acc_state)
            if cutlass.const_expr(_LAUNCH_DEP and _PDL):
                cute.arch.griddepcontrol_launch_dependents()
            # every CTA of the cluster has its accumulator: the rings are free for the exchange
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            epi_tile = (128, 16)
            frag_t = cute.make_rmem_tensor((16,), cutlass.Float32)
            for phase in cutlass.range_constexpr(2):
                for hh in cutlass.range_constexpr(2):
                    nhh = NH0 if hh == 0 else NH1
                    acc_t = cute.make_tensor(tmem_ptr + hh * NH0, (acc0_fake if hh == 0 else acc1_fake).layout)
                    copy_atom_t2r = utils.sm100.get_tmem_load_op(
                        (128, nhh, BK), utils.LayoutEnum.ROW_MAJOR, self.io_dtype, self.acc_dtype, epi_tile, True
                    )
                    tAcc_epi = cute.flat_divide(acc_t[((None, None), 0, 0)], epi_tile)
                    tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0)])
                    thr_copy_t2r = tiled_copy_t2r.get_slice(lt)
                    tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                    tTR_cE = thr_copy_t2r.partition_D(cute.make_identity_tensor(epi_tile))
                    frag = cute.make_rmem_tensor(tTR_cE.shape, self.acc_dtype)
                    nb = nhh // 16
                    for c in cutlass.range_constexpr(nb):
                        blk = (hh * NH0) // 16 + c
                        # quarters: acc0 blocks 0-5 / 6-11, acc1 blocks 12-16 / 17-21
                        qsel = 2 * hh + (0 if c < (6 if hh == 0 else 5) else 1)
                        if cutlass.const_expr(blk < NBLK):
                            own = blk % 4
                            ob = blk // 4
                            if qd == qsel:
                                if cutlass.const_expr(phase == 0):
                                    # send: the scaled block to its owner pair (same CTA of the pair)
                                    if sp != own:
                                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, c)], frag)
                                        slot = sp + ((own - sp) >> 31)  # sp, minus 1 when sp > own
                                        dst = _mapa(
                                            recv + (ob * 3 + slot) * _RECV_BLOCK_BYTES + lt * 64,
                                            cutlass.Int32(own * 2) + v,
                                        )
                                        for qq in cutlass.range_constexpr(4):
                                            w4 = [_bits(_mul(frag[4 * qq + e], rrow)) for e in range(4)]
                                            _st_dsmem_v4(dst + ((swz ^ qq) * 16), cutlass.Int32(1), *w4)
                                else:
                                    # reduce: own block plus the three received, in stream order
                                    if sp == own:
                                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, c)], frag)
                                        for e in cutlass.range_constexpr(16):
                                            frag_t[e] = cutlass.Float32(0.0)
                                        for s2 in cutlass.range_constexpr(4):
                                            if s2 == own:
                                                for e in cutlass.range_constexpr(16):
                                                    frag_t[e] = frag_t[e] + _mul(frag[e], rrow)
                                            else:
                                                slot2 = s2 if s2 < own else s2 - 1
                                                src = recv + (ob * 3 + slot2) * _RECV_BLOCK_BYTES + lt * 64
                                                for qq in cutlass.range_constexpr(4):
                                                    w4 = _lds_v4(src + ((swz ^ qq) * 16))
                                                    for e in cutlass.range_constexpr(4):
                                                        frag_t[4 * qq + e] = frag_t[4 * qq + e] + _bits_f32(w4[e])
                                        if row < m:
                                            col = blk * 16
                                            if cutlass.const_expr(col + 16 <= rank):
                                                lv = []
                                                for e in cutlass.range_constexpr(16):
                                                    zz = frag_t[e] * cutlass.Float32(1.0 / hc)
                                                    lv.append(zz * _sigmoid_fast(zz))
                                                _st_global_v8(
                                                    low_base + (row64 * rank + col) * 2,
                                                    [_bf16x2(lv[2 * e], lv[2 * e + 1]) for e in range(8)],
                                                )
                                            else:
                                                _st_global_v4(
                                                    tot_base + row64 * (hc * 4), *[_bits(frag_t[e]) for e in range(4)]
                                                )
                                                if cutlass.const_expr(self.gate_out):
                                                    _st_global_v4(
                                                        gout_base + row64 * (hc * 4),
                                                        *[_bits(_gate_exact(frag_t[e])) for e in range(4)],
                                                    )
                if cutlass.const_expr(phase == 0):
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                acc_pipeline.consumer_release(acc_state)
            cute.arch.barrier(barrier_id=self.epi_bar_id, number_of_threads=32 * self.tw)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


_COMPILED: dict = {}


def _launcher(hc: int, hidden: int, rank: int, eps: float, gate_out: bool, ptrs):
    key = (hc, hidden, rank, eps, gate_out, _LAUNCH_DEP)
    fn = _COMPILED.get(key)
    if fn is None:
        kern = HcFirstDsmemKernel(hc, hidden, rank, eps, gate_out)
        gm = cute.AddressSpace.gmem
        cptrs = [
            make_ptr(cutlass.BFloat16, ptrs[0], gm, assumed_align=16),  # residual
            make_ptr(cutlass.BFloat16, ptrs[1], gm, assumed_align=16),  # norm weight
            from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),  # gate
            make_ptr(cutlass.BFloat16, ptrs[3], gm, assumed_align=16),  # first
            make_ptr(cutlass.BFloat16, ptrs[4], gm, assumed_align=16),  # block output
            make_ptr(cutlass.BFloat16, ptrs[5], gm, assumed_align=16),  # combined
            make_ptr(cutlass.BFloat16, ptrs[6], gm, assumed_align=16),  # low
            make_ptr(cutlass.Float32, ptrs[7], gm, assumed_align=16),  # totals
            make_ptr(cutlass.Float32, ptrs[8], gm, assumed_align=16),  # rstd
            make_ptr(cutlass.Float32, ptrs[9], gm, assumed_align=16),  # next gate
        ]
        fn = cute.compile(
            kern,
            256,
            *cptrs,
            1,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    return fn


def hc_first_dsmem(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    gate: torch.Tensor,
    norm_weight: torch.Tensor,
    first_t: torch.Tensor,
    hc_count: int,
    rank: int,
    eps: float,
    gate_out: Optional[torch.Tensor] = None,
):
    """`(combined [T, C*H], low [T, rank], next totals [T, C] fp32, rstd [T, C] fp32)`; with `gate_out` also the
    next write-back's gate from those totals (the Triton gate kernel's bits)."""
    rows, width = residual.shape
    hidden = width // hc_count
    dev = residual.device
    combined = torch.empty_like(residual)
    low = torch.empty((rows, rank), dtype=residual.dtype, device=dev)
    totals = torch.empty((rows, hc_count), dtype=torch.float32, device=dev)
    rstd = torch.empty((rows, hc_count), dtype=torch.float32, device=dev)
    if rows > 0:
        tiles = -(-rows // 256)
        ptrs = (
            residual.data_ptr(),
            norm_weight.data_ptr(),
            gate,
            first_t.data_ptr(),
            block_output.data_ptr(),
            combined.data_ptr(),
            low.data_ptr(),
            totals.data_ptr(),
            rstd.data_ptr(),
            (gate_out if gate_out is not None else totals).data_ptr(),
        )
        _launcher(hc_count, hidden, rank, eps, gate_out is not None, ptrs)(rows, *ptrs, tiles)
    return combined, low, totals, rstd
