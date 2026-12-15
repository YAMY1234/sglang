# K3.1 FRONT_GRAPH RPART v0.1 (wcore WCORER331.3, 12-07 PST, Claude Code; VR200 internal; RIG ONLY; NVIDIA-private, rule 25).
# The partials form of the served RPREF router kernel (splitk_cg2.py SplitKGemm2Cta, r45a = r46a md5 91a3833b) with no cluster DSMEM
# split-K sum. Every split CTA stores its 64 x N FP32 partial to its own plane of a plane-interleaved workspace P[M, S x 896] (row m,
# plane p at m x S x 896 + p x 896); the RPART select (k31_front_select_part.cuh) sums the planes in fixed order 0, 1, .., S-1.
# k31_front_graph runs form "P" (cluster (2, 1, 1), the CTA pair only); form "C" (the served cluster (2, S, 1)) is kept for rigs.
# Rig (wcore rig probes of 12-07, 1 GPU, M): split 8 form P router 3.61-3.67 us vs the served 4.15-4.51 at 24-48 rows; side branch
# -0.38..-0.55; at the served split 4 the fixed-order plane sum is bitwise the served router's output (C and P forms).
# Sync (kernel-sync-audit, proportionality): the served kernel minus its split-K mailbox (st.async + bar_reduce). The pair protocol
# (producers' remote arrives on the leader's full barrier, the leader's multicast commits, 2-CTA TMEM alloc / dealloc, barrier init
# fence + cluster barrier before remote use) is the parent's code, called unchanged. The plane stores are generic global stores before
# grid end; the select reads them after griddepcontrol.wait (the served router -> select PDL hand-off).
import importlib

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32
from cutlass.cute import experimental as cute_ext

_G = "sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm"
_sk = importlib.import_module(_G + ".splitk")
_cg2 = importlib.import_module(_G + ".splitk_cg2")
CTA_K = _sk.CTA_K
_smem = _sk._smem
_fence_tcgen05 = _sk._fence_tcgen05
_bar_wait = _cg2._bar_wait
SplitKGemm2Cta = _cg2.SplitKGemm2Cta
FORMS = ("C", "P")


def part_smem_bytes(tactic) -> int:
    """cg2_smem_bytes without the mailbox: A ring 64 rows + B ring N / 2 rows a stage, 2 x stages + 2 barriers, slack."""
    m, n, _split, stages = (int(v) for v in tuple(tactic)[:4])
    return stages * (m + n // 2) * CTA_K * 2 + (2 * stages + 2) * 8 + 4 + 1024


def part_tactic(n: int, k: int, split: int, cap: int):
    """(64, N, split, stages): stages = min(K tiles a split, the most that fit ``cap`` without a mailbox)."""
    if k % (CTA_K * split):
        raise ValueError(f"RPART: K {k} is not a multiple of {CTA_K} x split {split}")
    s = 1
    while part_smem_bytes((64, n, split, s + 1)) <= cap:
        s += 1
    return (64, int(n), int(split), min(s, k // (CTA_K * split)))


class SplitKGemm2CtaPart(SplitKGemm2Cta):
    """SplitKGemm2Cta writing split planes: output ``c`` = matrix_view(P[:M], output=True) of a [M, S x 896] FP32 workspace, so c's
    row mode is S x 896; the grid's x extent comes from A's 896 rows; split rank y stores its tile at row tile bidx + y x 14."""

    def __init__(self, *, tactic, form="C"):
        super().__init__(tactic=tactic)
        assert form in FORMS
        self.form = form
        if form == "P":
            self.cluster_shape = (2, 1, 1)

    @cute.experimental.jit
    def __call__(
        self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor,
        a_map: cutlass.Int64, stream: _cuda.CUstream,
    ):  # fmt: skip
        grid = cute.round_up(
            (
                cute.ceil_div(a.layout.shape[0], self.cta_m),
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
        leader = rank - pair_v
        n_idx = block_idx[1] // self.split_k
        split_rank = block_idx[1] - n_idx * self.split_k  # = rank >> 1 in the C form (cluster y spans the splits)
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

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

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 4)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)

        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()

        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        cute.arch.cluster_wait()

        tiles = (k_tile_start, k_tile_count)
        if warp_idx == 0:
            self.weight_warp_2cta(
                bar_full, bar_empty, sA, a_map, bidx * self.cta_m, leader, *tiles
            )
        elif warp_idx == 1:
            b_rows = self.cta_n // 2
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
            x_tiles = cute.size(mA, mode=[0]) // self.cta_m
            tile = cute.local_tile(
                mC, (self.cta_m, self.cta_n), (bidx + split_rank * x_tiles, n_idx, l_idx)
            )
            self.epilog_part(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, tile,
                cute.arch.thread_idx()[0] - 128, mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
            )  # fmt: skip

    @cute.experimental.jit
    def epilog_part(
        self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr,
        acc_layout: cutlass.Constexpr, gD_tile: cute.Tensor, epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr, d_layout: cutlass.Constexpr,
    ):  # fmt: skip
        """The parent's epilog_warp_2cta up to the TMEM release, then every CTA stores its own FP32 partial (no mailbox)."""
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

        _bar_wait(self.wait_mode, bar_mma_epilog, Int32(0))
        _fence_tcgen05()
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _fence_tcgen05(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        rD.store(rAcc.load().to(c_dtype))
        cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])


def compile_part(tactic, form, arch, device_index, smem_cap, mode_attr, mode_val):
    """k31_front_graph._compile_rpref's recipe (FP32 out, launch smem = ``smem_cap``, oversized shared-memory mode) for
    SplitKGemm2CtaPart."""
    import cuda.bindings.driver as cuda
    import torch
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import SplitKTactic

    host = importlib.import_module(
        "sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.common.host")
    need = part_smem_bytes(tactic)
    if need > smem_cap:
        raise ValueError(f"RPART: tactic {tactic} needs {need} B > {smem_cap} B")

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32)
    kernel = SplitKGemm2CtaPart(tactic=SplitKTactic(*tactic), form=form)
    kernel.launch_smem = smem_cap
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    code = cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")
    with torch.accelerator.device_index(device_index):
        _executor, function = host.resolve_kernel(code, device_index)
        attr = getattr(cuda.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE", None)
        attr = attr if attr is not None else cuda.CUfunction_attribute(mode_attr)
        (status,) = cuda.cuFuncSetAttribute(function, attr, mode_val)
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"RPART: oversized shared-memory mode refused for {tactic}: {status}")
    return code
