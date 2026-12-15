# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# K3.1 wcore WCORER162.7 (12-02, Claude Code; VR200 internal; RIG ONLY): a 2-CTA (tcgen05 cta_group::2, M128) form of
# SplitKGemm (splitk.py). The CTA-pair scheme (leader-only K loop, producers arrive on the leader's full barrier,
# SM100_TMA_LOAD_2SM activations, multicast commits, is_two_cta TMEM alloc / dealloc in both CTAs) follows FlashInfer
# flashinfer/gemm/kernels/tgv_gemm_cute_ext.py (ca7bf4b74, Apache-2.0), use_2cta path. Design: lanes/wcore/DESIGN_F2C.md.
"""``SplitKGemm2Cta``: ``SplitKGemm`` with each CTA pair along grid x issuing one cta_group::2 M128 MMA per K16.

Cluster (2, split K, 1); linear rank r = x + 2 y: pair position v = r & 1 (v 0 leads: it alone issues the MMAs and
the commits), split rank y = r >> 1, pair leader 2 y. Each CTA loads its own 64 weight rows (the SF device map,
evict_first, now in the .cta_group::2 form completing on the leader's full barrier) and half of the token tile
(N / 2 rows, SM100_TMA_LOAD_2SM). Both CTAs hold their 64 x N FP32 accumulator in their own TMEM; the split-K
partial of (v, 1) goes to (v, 0) through DSMEM exactly as in SplitKGemm (same adds, same order), and (v, 0) stores.
Tactic (64, N, split K, stages): N in 16..256 step 16."""

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import dsl_user_op
from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import _store_shared_remote_v4

from ..common.primitives import asm
from .splitk import (
    ATOM_K,
    CTA_K,
    SplitKGemm,
    _acquire_tensor_map,
    _asm,
    _fence_tcgen05,
    _load_shared_f32x4,
    _smem,
    _wait_cluster,
    splitk_smem_capacity,
)

__all__ = ["SplitKGemm2Cta", "cg2_smem_bytes", "cg2_stages_fit", "PLANTS"]

# Test plants (unit only; default None): NOADD the owner skips the partial's add; BHALF the peer loads the leader's
# token half; OSWAP (v, 1) sends its partial to the other pair position's owner (v ^ 1, 0).
PLANTS = (None, "NOADD", "BHALF", "OSWAP")


@asm(Int32, pure=True)
def _mapa(address, rank):
    """shared::cluster address of ``address`` (own shared::cta) in CTA ``rank`` of the cluster."""
    return "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", (address, rank)


# Producer arrive forms on the leader's full barrier (WCORER162.8, H-CG2-RELEASE-ARRIVE confirmed by f2c5): rel_cluster = the
# f2c2 form, which ptxas lowers to MEMBAR.ALL.CTA + MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR before USYNCS.ARRIVE.TRANS64.RED (sm_107a,
# CUDA 13.4) and costs about one memory round trip a K tile (CG2 27.2 us vs 9.65 us a call at 92 rows, M); default (the
# DEFAULT since f2c5) = CUTLASS ClusterTransactionBarrier::arrive_and_expect_tx(bytes, cta_id) (.release.cta implied), no
# MEMBAR; relaxed_cluster = no ordering, same SASS count as default. The producers publish no generic data (the TMA bytes complete through complete_tx),
# so every form is sufficient under PTX 9.7.13.15 (DESIGN_F2C s6, S2).
ARRIVE_PTX = {
    "rel_cluster": "mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [$0], $1;",
    "default": "mbarrier.arrive.expect_tx.shared::cluster.b64 _, [$0], $1;",
    "relaxed_cluster": "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
}
# Tier 0 timing controls only (outputs are wrong): nomma the leader issues no MMA (commits only); noa / nob the weight /
# activation producers issue no TMA and arrive with 0 bytes.
DIAGS = (None, "nomma", "noa", "nob")


@asm()
def _arrive_expect_tx_cluster(mbar, nbytes, mode="rel_cluster"):
    """One arrival + ``nbytes`` expected on the mbarrier at shared::cluster ``mbar`` (own or peer CTA)."""
    return ARRIVE_PTX[mode], "r,r,~{memory}", (mbar, Int32(nbytes))


@asm()
def _commit_multicast(mbar, mask):
    """tcgen05.commit of this thread's prior cta_group::2 MMAs to ``mbar`` in every CTA of ``mask`` (CUTLASS
    umma_arrive_multicast_2x1SM form)."""
    code = "{ .reg .b16 m; cvt.u16.u32 m, $1; "
    code += "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [$0], m; }"
    return code, "r,r,~{memory}", (mbar, mask)


@dsl_user_op
def _tma_load_2sm_evict_first(smem, mbar, tensor_map, k0, row0, *, loc=None, ip=None):
    """One {64, rows} box of A at (k0, row0) into this CTA's ``smem``, L2 evict_first, its bytes completing on the
    shared::cluster mbarrier ``mbar`` (the pair leader's)."""
    code = "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
    code += "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx"
    code += "::bytes.cta_group::2.L2::cache_hint [$0], [$1, {$2, $3}], [$4], pol; }"
    operands = [smem.toint().ir_value(), tensor_map.ir_value(), k0.ir_value()]
    operands += [row0.ir_value(), mbar.ir_value()]
    _asm(code, "r,l,r,r,r", operands, loc, ip)


WAIT_MODES = ("dsl", "cluster_hint", "cta_hint", "cluster_nohint", "cluster_test")


@dsl_user_op
def _wait_ptx(mbar, phase, mode, *, loc=None, ip=None):
    """Parity wait on a barrier other CTAs may complete. ``mode``: cluster_hint (SF's _wait_cluster form: try_wait
    .acquire.cluster, suspend hint 10 ms), cta_hint (.acquire.cta + hint), cluster_nohint (.acquire.cluster, no hint),
    cluster_test (test_wait .acquire.cluster spin, never suspends)."""
    op, sem, hint = {
        "cluster_hint": ("try_wait", ".acquire.cluster", ", 10000000"),
        "cta_hint": ("try_wait", ".acquire.cta", ", 10000000"),
        "cluster_nohint": ("try_wait", ".acquire.cluster", ""),
        "cluster_test": ("test_wait", ".acquire.cluster", ""),
    }[mode]
    code = "{ .reg .pred P1; LAB_WAIT: "
    code += f"mbarrier.{op}.parity{sem}.shared::cta.b64 P1, [$0], $1{hint}; "
    code += "@P1 bra.uni DONE; bra.uni LAB_WAIT; DONE: }"
    _asm(code, "r,r", [mbar.toint().ir_value(), phase.ir_value()], loc, ip)


def _bar_wait(mode, mbar, phase):
    """Trace-time choice of the wait on remotely completed barriers (bar_full, bar_empty, bar_mma_epilog)."""
    if mode == "dsl":
        cute.arch.mbarrier_wait(mbar, phase)
    else:
        _wait_ptx(mbar, phase, mode)


def cg2_smem_bytes(tactic) -> int:
    """Shared memory of ``SplitKGemm2Cta`` for (64, N, split, stages): A ring 64 rows + B ring N / 2 rows a stage, the
    split-K mailbox 64 x N FP32 per peer, barriers, alignment slack (splitk_smem_bytes' terms)."""
    m, n, split, stages = (int(v) for v in tuple(tactic)[:4])
    ring = stages * (m + n // 2) * CTA_K * 2
    mailbox = (split - 1) * m * n * 4
    barriers = (2 * stages + 3) * 8 + 4
    return ring + mailbox + barriers + 1024


def cg2_stages_fit(n, split=2, cap=None) -> int:
    cap = splitk_smem_capacity() if cap is None else cap
    s = 1
    while cg2_smem_bytes((64, n, split, s + 1)) <= cap:
        s += 1
    return s


class SplitKGemm2Cta(SplitKGemm):
    """BF16 GEMM, cta_group::2 M128 over CTA pairs along grid x, cluster-local split K; ``a_map`` as SplitKGemm's
    (box {64, 64}, 128-byte swizzle)."""

    def __init__(self, *, tactic, plant=None, weight_load="raw", wait_mode="dsl", arrive_mode="default", diag=None):
        super().__init__(tactic=tactic)
        n = tactic.mma_n
        assert tactic.mma_m == 64, "64 weight rows a CTA"
        assert 16 <= n <= 256 and n % 16 == 0, "cta_group::2 M128 needs N in 16..256 step 16"
        assert plant in PLANTS and weight_load in ("raw", "dsl") and wait_mode in WAIT_MODES
        assert arrive_mode in ARRIVE_PTX and diag in DIAGS
        self.wait_mode = wait_mode
        self.arrive_mode = arrive_mode
        self.diag = diag
        self.plant = plant
        # weight_load "dsl" (diagnostic): A through cute_ext.tma_load SM100_TMA_LOAD_2SM (FlashInfer's path, no evict_first).
        self.weight_load = weight_load
        self.mma_tiler_mn = (2 * tactic.mma_m, n)
        self.cta_group = tcgen05.CtaGroup.TWO
        self.cluster_shape = (2, tactic.split_k, 1)

    @cute.experimental.jit
    def __call__(
        self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor,
        a_map: cutlass.Int64, stream: _cuda.CUstream,
    ):  # fmt: skip
        grid = cute.round_up(
            (
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            self.cluster_shape,
        )
        self.kernel(a, b, c, bias, a_map).launch(
            grid=grid,
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.launch_smem_bytes()),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(
        self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor,
        a_map: cutlass.Int64,
    ):  # fmt: skip
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        majors = (utils.LayoutEnum.from_tensor(t).mma_major_mode() for t in (mA, mB))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype, ab_dtype, *majors, self.acc_dtype, self.cta_group,
            self.mma_tiler_mn,
        )  # fmt: skip

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        pair_v = rank & 1
        split_rank = rank >> 1
        leader = rank - pair_v
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        # Per CTA: sA 64 x 128 a stage (the SF M64 layout), sB N / 2 x 128 a stage.
        shape = (tiled_mma, mnk_tiler, ab_dtype, stages)
        sA = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_a(*shape))
        sB = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(*shape))
        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )
        bar_full = _smem(cutlass.Int64, stages, 8).iterator
        bar_empty = _smem(cutlass.Int64, stages, 8).iterator
        bar_mma_epilog = _smem(cutlass.Int64, 1, 8).iterator
        bar_tmem_alloc = _smem(cutlass.Int64, 1, 8).iterator
        tmem_base_ptr = _smem(cutlass.Int32, 1, 4).iterator
        mailbox, bar_reduce = sA, bar_mma_epilog  # split 1: compile-time dead
        if cutlass.const_expr(self.split_k > 1):
            mailbox = _smem(cutlass.Float32, self.mailbox_elements, 128)
            bar_reduce = _smem(cutlass.Int64, 1, 8).iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    # The leader's: both CTAs' weight and activation warps (the peer's copy is unused).
                    cute.arch.mbarrier_init(bar_full + i, 4)
                    cute.arch.mbarrier_init(bar_empty + i, 1)  # the leader's multicast commit
                cute.arch.mbarrier_init(bar_mma_epilog, 1)  # the leader's multicast commit
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                if cutlass.const_expr(self.split_k > 1):
                    cute.arch.mbarrier_init(bar_reduce, 1)  # owner arrival + the peer's st.async bytes

        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()  # every CTA's barriers before any remote arrive / complete_tx

        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        cute.arch.cluster_wait()

        tiles = (k_tile_start, k_tile_count)
        if warp_idx == 0:
            if cutlass.const_expr(self.weight_load == "dsl"):
                a_tile = cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx))
                a_vmap = cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A")
                self.weight_warp_2cta_dsl(bar_full, bar_empty, a_tile, sA, a_vmap, leader, *tiles)
            else:
                self.weight_warp_2cta(
                    bar_full, bar_empty, sA, a_map, bidx * self.cta_m, leader, *tiles
                )
        elif warp_idx == 1:
            b_rows = self.cta_n // 2
            if cutlass.const_expr(self.plant == "BHALF"):
                b_n = n_idx * 2
            else:
                b_n = n_idx * 2 + pair_v
            b_tile = cute.local_tile(mB, (b_rows, self.cta_k), (b_n, None, l_idx))
            b_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
            self.activation_warp_2cta(
                bar_full, bar_empty, b_tile, sB, b_map, leader, *tiles
            )
        elif warp_idx == 2:
            k_blocks = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_warp_2cta(
                pair_v == 0, Int32(3) << leader, bar_full, bar_empty, bar_mma_epilog,
                bar_tmem_alloc, tiled_mma, sA, sB, tmem_base_ptr, acc_layout, k_blocks,
                k_tile_count,
            )  # fmt: skip
        elif warp_idx >= 4:
            tile = cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx))
            self.epilog_warp_2cta(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, tile,
                cute.arch.thread_idx()[0] - 128, mC.element_type,
                utils.LayoutEnum.from_tensor(mC), mailbox, bar_reduce, split_rank, pair_v,
            )  # fmt: skip

    @cute.experimental.jit
    def drain_2cta(self, bar_empty, empty_phase: cutlass.Int32, k_tile_count: cutlass.Int32):
        """SplitKGemm.drain with the wait_mode wait (bar_empty is completed by the leader's multicast commit)."""
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            _bar_wait(self.wait_mode, bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def weight_warp_2cta(
        self, bar_full, bar_empty, s_tile: cute.Tensor, a_map: cutlass.Int64,
        row0: cutlass.Int32, leader: cutlass.Int32, k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):  # fmt: skip
        """A: this CTA's 64 rows, two evict_first boxes a K tile, before the PDL wait; bytes on the leader's barrier."""
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(
            s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))
        )
        _acquire_tensor_map(a_map)
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            _bar_wait(self.wait_mode, bar_empty + stage, empty_phase)
            full = _mapa(bar_full + stage, leader)
            if cutlass.const_expr(self.diag == "noa"):
                with cute.arch.elect_one():
                    _arrive_expect_tx_cluster(full, 0, mode=self.arrive_mode)
            else:
                with cute.arch.elect_one():
                    _arrive_expect_tx_cluster(full, stage_bytes, mode=self.arrive_mode)
                with cute.arch.elect_one():
                    k0 = (k_tile_start + k_tile) * self.cta_k
                    tile = s_tile[None, None, None, stage].iterator
                    for atom in cutlass.range_constexpr(self.cta_k // ATOM_K):
                        box = tile + atom * self.cta_m * ATOM_K
                        _tma_load_2sm_evict_first(box, full, a_map, k0 + atom * ATOM_K, row0)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        if cutlass.const_expr(not self.trigger_after_wait):
            cute.arch.griddepcontrol_launch_dependents()
        self.drain_2cta(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def weight_warp_2cta_dsl(
        self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor,
        cta_v_map: cute.Layout, leader: cutlass.Int32, k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):  # fmt: skip
        """Diagnostic: A through cute_ext.tma_load SM100_TMA_LOAD_2SM (FlashInfer ref l.604-621), before the PDL wait."""
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(
            s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))
        )
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            _bar_wait(self.wait_mode, bar_empty + stage, empty_phase)
            full = _mapa(bar_full + stage, leader)
            with cute.arch.elect_one():
                _arrive_expect_tx_cluster(full, stage_bytes, mode=self.arrive_mode)
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=cute_ext.OperationTypeEnum.SM100_TMA_LOAD_2SM,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        if cutlass.const_expr(not self.trigger_after_wait):
            cute.arch.griddepcontrol_launch_dependents()
        self.drain_2cta(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def activation_warp_2cta(
        self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor,
        cta_v_map: cute.Layout, leader: cutlass.Int32, k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):  # fmt: skip
        """B: this CTA's N / 2 token rows, after the PDL wait; bytes on the leader's barrier (2SM TMA)."""
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(
            s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))
        )
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.trigger_after_wait):
            cute.arch.griddepcontrol_launch_dependents()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            _bar_wait(self.wait_mode, bar_empty + stage, empty_phase)
            full = _mapa(bar_full + stage, leader)
            if cutlass.const_expr(self.diag == "nob"):
                with cute.arch.elect_one():
                    _arrive_expect_tx_cluster(full, 0, mode=self.arrive_mode)
            else:
                with cute.arch.elect_one():
                    _arrive_expect_tx_cluster(full, stage_bytes, mode=self.arrive_mode)
                cute_ext.tma_load(
                    g_tile[None, None, k_tile_start + k_tile],
                    s_tile[None, None, None, stage],
                    (bar_full + stage).value,
                    cta_v_map=cta_v_map,
                    tma_operation_type=cute_ext.OperationTypeEnum.SM100_TMA_LOAD_2SM,
                    update_expect_tx=False,
                )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        self.drain_2cta(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def mma_warp_2cta(
        self, is_leader: cutlass.Boolean, commit_mask: cutlass.Int32, bar_full, bar_empty, bar_mma_epilog,
        bar_tmem_alloc, tiled_mma: cute.TiledMma, sA: cute.Tensor, sB: cute.Tensor,
        tmem_base_ptr, acc_layout: cutlass.Constexpr, mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32,
    ):  # fmt: skip
        """Both CTAs: collective cta_group::2 TMEM alloc / dealloc. Leader only: the K loop and the multicast
        commits (its pair's bar_empty[s] and bar_mma_epilog)."""
        num_tmem_cols = 256
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=True)
        _fence_tcgen05(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        if is_leader:
            accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
            mma_atom = cute.make_mma_atom(tiled_mma.op)
            full_phase = cutlass.Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.num_ab_stage
                _bar_wait(self.wait_mode, bar_full + stage, full_phase)
                _fence_tcgen05()
                if cutlass.const_expr(self.diag != "nomma"):
                    for k_block in range(mma_inst_tile_k):
                        accumulate = k_tile != 0 if k_block == 0 else True
                        mma_atom.set(tcgen05.Field.ACCUMULATE, accumulate)
                        cute_ext.dot(
                            mma_atom,
                            cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                            cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                            accumulator,
                        )
                with cute.arch.elect_one():
                    _commit_multicast(bar_empty + stage, commit_mask)
                if stage == self.num_ab_stage - 1:
                    full_phase = full_phase ^ 1
            with cute.arch.elect_one():
                _commit_multicast(bar_mma_epilog, commit_mask)

        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)  # the release lands in phase 1
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _fence_tcgen05()
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=True)

    @cute.experimental.jit
    def epilog_warp_2cta(
        self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr,
        acc_layout: cutlass.Constexpr, gD_tile: cute.Tensor, epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr, d_layout: cutlass.Constexpr, mailbox, bar_reduce,
        split_rank: cutlass.Int32, pair_v: cutlass.Int32,
    ):  # fmt: skip
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _fence_tcgen05()

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        load_op = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype, self.acc_dtype,
            epi_tile, True,
        )  # fmt: skip
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(load_op, acc_view)
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rmem = cute.AddressSpace.rmem
        rAcc = cute_ext.allocate(self.acc_dtype, rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        # The leader's final multicast commit: every MMA of the pair (both TMEM halves) is complete.
        _bar_wait(self.wait_mode, bar_mma_epilog, Int32(0))
        _fence_tcgen05()
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _fence_tcgen05(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        # Split K: (v, 1) publishes its FP32 partial to (v, 0) (cluster rank v), which adds and stores. SplitKGemm's
        # mailbox layout, adds and order.
        vpt = cutlass.const_expr(cute.size(rmem_layout))
        vpp = cutlass.const_expr(self.epilog_threads * vpt)
        quad = cutlass.const_expr(self.epilog_threads * 4)
        if cutlass.const_expr(self.split_k > 1):
            if split_rank != 0:
                if cutlass.const_expr(self.plant == "OSWAP"):
                    owner = pair_v ^ 1
                else:
                    owner = pair_v
                for i in cutlass.range_constexpr(0, vpt, 4):
                    words = (rAcc[i], rAcc[i + 1], rAcc[i + 2], rAcc[i + 3])
                    slot = mailbox.iterator + (split_rank - Int32(1)) * vpp
                    slot = slot + (i // 4) * quad + epi_tid * 4
                    _store_shared_remote_v4(*words, slot, bar_reduce, owner)
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                _wait_cluster(bar_reduce, Int32(0))
                if cutlass.const_expr(self.plant != "NOADD"):
                    base = Int32(mailbox.iterator.toint()) + epi_tid * 16
                    for peer in cutlass.range_constexpr(self.split_k - 1):
                        for i in cutlass.range_constexpr(0, vpt, 4):
                            offset = (peer * vpp + (i // 4) * quad) * 4
                            values = _load_shared_f32x4(base + offset)
                            for e in cutlass.range_constexpr(4):
                                rAcc[i + e] = rAcc[i + e] + values[e]

        if split_rank == 0:
            rD.store(rAcc.load().to(c_dtype))
            cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])


def compile_cg2(tactic, output_dtype_is_f32, arch, plant=None, weight_load="raw", wait_mode="dsl", arrive_mode="default",
                diag=None):
    """Code for (64, N, split, stages); same fake-tensor signature as projection.compile_projection."""
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import SplitKTactic

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32 if output_dtype_is_f32 else cutlass.BFloat16)
    kernel = SplitKGemm2Cta(tactic=SplitKTactic(*tactic), plant=plant, weight_load=weight_load, wait_mode=wait_mode,
                            arrive_mode=arrive_mode, diag=diag)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")
