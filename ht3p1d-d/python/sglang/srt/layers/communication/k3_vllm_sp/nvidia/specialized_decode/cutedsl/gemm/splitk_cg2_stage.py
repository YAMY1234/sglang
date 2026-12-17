# wcore fe5 (WCORER218.14, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0 EXPLORATORY; QUESTION_FE5.md).
# Modified by NVIDIA: a subclass of the R28 tree's splitk_cg2.SplitKGemm2Cta (itself after FlashInfer tgv_gemm_cute_ext.py,
# Apache-2.0). Design: lanes/wcore/DESIGN_TPSUM.md section 9 (latent-stage fold).
"""``SplitKGemm2CtaStage``: the latent GEMM of the MoE front (W[896:] x h, FP32 accumulate) whose split-rank-0 epilogue also
writes the GenPhase latent stage that the served SPLITCAST-under-STFOLD epilogue writes (route_radix.cuh stage_latent, R28
1e285774): per token row the BF16 routed row, the MXFP4 x nibbles (block 32) and one E8M0-style scale byte per block.

Modes (constexpr):
  smem  the owner CTA writes its summed 64 x N FP32 tile into the split-K mailbox bytes (after every owner thread's mailbox
        reads: named barrier 1 over the 4 epilogue warps) in logical (latent row, token) layout through the same t2r
        partition the stock global store uses, named barrier 1 again, then stages from shared memory. No FP32 global store.
  gmem  the stock FP32 global store, named barrier 1, then stages from the just-written global tile (same CTA).
Stage work (both modes): thread epi_tid takes units u = epi_tid + 128 i (i < N / 16); unit = (token t = u >> 3, 8 latent
rows 8 (u & 7) ..+7): the served 8-a-thread unit (BF16 cast, block amax over 4 adjacent lanes by shfl xor 1, 2, the served
exponent / nibble math, one 32-bit x word, a 16-byte routed store, the scale byte from the lane with (u & 3) == 0).
nib 'cmp' = the served compare-count nibble; 'cvt' = cvt.rn.satfinite.e2m1x2 with -0 nibbles made +0 (equal for finite
inputs by the tie analysis in QUESTION_FE5.md). splant (test only): 'floor' = the served kMutant 2 floor exponent; 'drop' =
token 0 not stored.
Sync added (kernel-sync-audit, CTA-local only): bar.sync 1,128 before the mailbox overwrite (WAR against the owner threads'
add-loop reads; plus fence.proxy.async.shared::cta, cheap, in case the peer's st.async bytes count as async proxy) and
bar.sync 1,128 after the tile write (RAW); gmem mode: st.global -> bar.sync 1,128 -> ld.global within one CTA."""

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import _store_shared_remote_v4

from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.common.mx_rows import (
    fmax_f32,
    max_abs,
)
from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.common.primitives import (
    asm,
    named_barrier,
    pack_e2m1,
    pack_pair,
    store_words,
    unpack_bf16,
)
from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.splitk import (
    _fence_tcgen05,
    _load_shared_f32x4,
    _smem,
    _wait_cluster,
)
from sglang.srt.layers.communication.k3_vllm_sp.nvidia.specialized_decode.cutedsl.gemm.splitk_cg2 import (
    SplitKGemm2Cta,
    _bar_wait,
)

MODES = ("smem", "smemx", "gmem")
NIBS = ("cmp", "cvt")
SPLANTS = (None, "floor", "drop")


@asm((Float32,) * 4)
def _ld_shared_f32x4(pointer):
    return "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r,~{memory}", (pointer,)


@asm((Float32,) * 4)
def _ld_global_f32x4(pointer):
    return "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l,~{memory}", (pointer,)


@asm()
def _st_shared_f32(address, value):
    return "st.shared.f32 [$0], $1;", "r,f,~{memory}", (Int32(address), Float32(value))


@asm()
def _st_u8(address, value):
    return "st.global.u8 [$0], $1;", "l,r,~{memory}", (address, Uint32(value))


@asm()
def _fence_proxy_async_smem():
    return "fence.proxy.async.shared::cta;", "~{memory}", ()


@asm(Int32, pure=True)
def _min_s32(a, b):
    return "min.s32 $0, $1, $2;", "=r,r,r", (Int32(a), Int32(b))


@asm(Float32, pure=True)
def _mul_rn(a, b):
    return "mul.rn.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@asm((Int32, Float32), pure=True)
def _stfold_exp_inv(amax, floor=False):
    """route_radix.cuh stfold_mx_exp (kMutant 0; ``floor`` = kMutant 2) and stfold_inv_pow2 of its result."""
    code = "{ .reg .f32 ft; .reg .b32 rb, re, rm, rn; .reg .pred pp; "
    code += "mul.rn.f32 ft, $2, 0f3E2AAAAB; mov.b32 rb, ft; and.b32 rb, rb, 0x7FFFFFFF; "
    code += "setp.ge.u32 pp, rb, 0x7F800000; @pp mov.f32 ft, 0f00000000; max.f32 ft, ft, 0f00800000; "
    code += "mov.b32 rb, ft; shr.u32 re, rb, 23; and.b32 re, re, 255; sub.s32 re, re, 127; "
    if not floor:
        code += "and.b32 rm, rb, 0x7FFFFF; setp.ne.u32 pp, rm, 0; @pp add.s32 re, re, 1; "
    code += "max.s32 re, re, -126; min.s32 re, re, 127; "
    code += "sub.s32 rn, 127, re; shl.b32 rn, rn, 23; setp.gt.s32 pp, re, 126; @pp mov.b32 rn, 0x00400000; "
    code += "mov.b32 $0, re; mov.b32 $1, rn; }"
    return code, "=r,=f,f", (Float32(amax),)


_THRESH = (("gt", "0f3E800000"), ("ge", "0f3F400000"), ("gt", "0f3FA00000"), ("ge", "0f3FE00000"),
           ("gt", "0f40200000"), ("ge", "0f40600000"), ("gt", "0f40A00000"))  # 0.25 0.75 1.25 1.75 2.5 3.5 5.0


def _nib_ptx(src, dst):
    """route_radix.cuh stfold_nibble(__fmul_rn(src, inv)) into ``dst`` (inv is $3)."""
    s = f"mul.rn.f32 fy, {src}, $3; abs.f32 fa, fy; mov.u32 {dst}, 0; "
    for op, c in _THRESH:
        s += f"setp.{op}.f32 pp, fa, {c}; selp.u32 rk, 1, 0, pp; add.u32 {dst}, {dst}, rk; "
    s += f"mov.b32 rg, fy; shr.u32 rg, rg, 31; shl.b32 rg, rg, 3; setp.ne.u32 pp, {dst}, 0; @pp or.b32 {dst}, {dst}, rg; "
    return s


@asm(Uint32, pure=True)
def _stfold_byte(lo, hi, inv):
    """((nibble(hi * inv) << 4) | nibble(lo * inv)): one x byte, the served packing."""
    code = "{ .reg .f32 fy, fa; .reg .b32 rk, rg, rl, rh; .reg .pred pp; "
    code += _nib_ptx("$1", "rl") + _nib_ptx("$2", "rh")
    code += "shl.b32 rh, rh, 4; or.b32 $0, rl, rh; }"
    return code, "=r,f,f,f", (Float32(lo), Float32(hi), Float32(inv))


class SplitKGemm2CtaStage(SplitKGemm2Cta):
    """SplitKGemm2Cta + the latent stage epilogue (module doc). Extra call arguments: x, x_sf, routed device addresses
    (Int64) and their row strides (x / x_sf in bytes, routed in BF16 elements, Int32)."""

    def __init__(self, *, tactic, mode="smem", nib="cmp", splant=None):
        super().__init__(tactic=tactic)
        assert mode in MODES and nib in NIBS and splant in SPLANTS
        assert tactic.split_k == 2, "smem mode reuses the split-2 mailbox (64 x N FP32)"
        assert tactic.mma_n % 16 == 0, "N / 16 stage units a thread"
        self.stage_mode, self.stage_nib, self.splant = mode, nib, splant

    @cute.experimental.jit
    def __call__(
        self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor,
        a_map: cutlass.Int64, x_ptr: cutlass.Int64, sf_ptr: cutlass.Int64, r_ptr: cutlass.Int64,
        x_ld: cutlass.Int32, sf_ld: cutlass.Int32, r_ld: cutlass.Int32, stream: _cuda.CUstream,
    ):  # fmt: skip
        grid = cute.round_up(
            (
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            self.cluster_shape,
        )
        self.kernel(a, b, c, bias, a_map, x_ptr, sf_ptr, r_ptr, x_ld, sf_ld, r_ld).launch(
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
        a_map: cutlass.Int64, x_ptr: cutlass.Int64, sf_ptr: cutlass.Int64, r_ptr: cutlass.Int64,
        x_ld: cutlass.Int32, sf_ld: cutlass.Int32, r_ld: cutlass.Int32,
    ):  # fmt: skip
        # SplitKGemm2Cta.kernel (R28) verbatim except the epilogue call (stage arguments).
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
        mailbox = _smem(cutlass.Float32, self.mailbox_elements, 128)
        bar_reduce = _smem(cutlass.Int64, 1, 8).iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 4)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)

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
            tile = cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx))
            self.epilog_warp_2cta_stage(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, tile,
                cute.arch.thread_idx()[0] - 128, mC.element_type,
                utils.LayoutEnum.from_tensor(mC), mailbox, bar_reduce, split_rank, pair_v,
                bidx * self.cta_m, n_idx * self.cta_n, Int32(mC.layout.shape[1]),
                x_ptr, sf_ptr, r_ptr, x_ld, sf_ld, r_ld,
            )  # fmt: skip

    @cute.experimental.jit
    def epilog_warp_2cta_stage(
        self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr,
        acc_layout: cutlass.Constexpr, gD_tile: cute.Tensor, epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr, d_layout: cutlass.Constexpr, mailbox, bar_reduce,
        split_rank: cutlass.Int32, pair_v: cutlass.Int32, col0: cutlass.Int32, tok0: cutlass.Int32,
        m_tokens: cutlass.Int32, x_ptr: cutlass.Int64, sf_ptr: cutlass.Int64, r_ptr: cutlass.Int64,
        x_ld: cutlass.Int32, sf_ld: cutlass.Int32, r_ld: cutlass.Int32,
    ):  # fmt: skip
        # SplitKGemm2Cta.epilog_warp_2cta (R28) verbatim up to the owner's adds (plant None, split 2).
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

        vpt = cutlass.const_expr(cute.size(rmem_layout))
        vpp = cutlass.const_expr(self.epilog_threads * vpt)
        quad = cutlass.const_expr(self.epilog_threads * 4)
        if split_rank != 0:
            for i in cutlass.range_constexpr(0, vpt, 4):
                words = (rAcc[i], rAcc[i + 1], rAcc[i + 2], rAcc[i + 3])
                slot = mailbox.iterator + (split_rank - Int32(1)) * vpp
                slot = slot + (i // 4) * quad + epi_tid * 4
                _store_shared_remote_v4(*words, slot, bar_reduce, pair_v)
        else:
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_reduce, self.expected_transaction_bytes
                )
            _wait_cluster(bar_reduce, Int32(0))
            base = Int32(mailbox.iterator.toint()) + epi_tid * 16
            for peer in cutlass.range_constexpr(self.split_k - 1):
                for i in cutlass.range_constexpr(0, vpt, 4):
                    offset = (peer * vpp + (i // 4) * quad) * 4
                    values = _load_shared_f32x4(base + offset)
                    for e in cutlass.range_constexpr(4):
                        rAcc[i + e] = rAcc[i + e] + values[e]

        if split_rank == 0:
            if cutlass.const_expr(self.stage_mode == "gmem"):
                rD.store(rAcc.load().to(c_dtype))
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])
                named_barrier(1, 128)  # E3: every owner thread's FP32 global stores before any stage load (same CTA)
                self.stage_units(gD_tile, False, epi_tid, col0, tok0, m_tokens,
                                 x_ptr, sf_ptr, r_ptr, x_ld, sf_ld, r_ld)  # fmt: skip
            elif cutlass.const_expr(self.stage_mode == "smemx"):
                # smem with an explicit register map instead of the t2r partition (16dp256b atom, PTX order: register
                # j = 4 c + q holds row 16 (warp % 4) + lane / 4 + 8 (q / 2), token 8 c + 2 (lane % 4) + q % 2). A wrong map
                # fails Part A; a pass confirms it.
                named_barrier(1, 128)  # E1
                _fence_proxy_async_smem()  # E1b
                sbase = Int32(mailbox.iterator.toint())
                lane = epi_tid & 31
                rbase = (epi_tid >> 5) * 16 + (lane >> 2)
                cbase = (lane & 3) * 2
                for j in cutlass.range_constexpr(vpt):
                    row = rbase + 8 * ((j % 4) // 2)
                    tok = cbase + 8 * (j // 4) + (j % 2)
                    _st_shared_f32(sbase + (tok * self.cta_m + row) * 4, rAcc[j])
                named_barrier(1, 128)  # E2
                sT = cute.make_tensor(
                    mailbox.iterator,
                    cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
                )
                self.stage_units(sT, True, epi_tid, col0, tok0, m_tokens,
                                 x_ptr, sf_ptr, r_ptr, x_ld, sf_ld, r_ld)  # fmt: skip
            else:
                named_barrier(1, 128)  # E1: every owner thread's add-loop mailbox reads before the overwrite (WAR)
                _fence_proxy_async_smem()  # E1b: the peer's st.async bytes, should they count as async proxy (cheap)
                sT = cute.make_tensor(
                    mailbox.iterator,
                    cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
                )
                cute_ext.partition_and_copy(thr_t2r, rAcc, sT)
                named_barrier(1, 128)  # E2: the whole FP32 tile written before any stage load (RAW)
                self.stage_units(sT, True, epi_tid, col0, tok0, m_tokens,
                                 x_ptr, sf_ptr, r_ptr, x_ld, sf_ld, r_ld)  # fmt: skip

    @cute.experimental.jit
    def stage_units(
        self, src: cute.Tensor, from_smem: cutlass.Constexpr, epi_tid: cutlass.Int32,
        col0: cutlass.Int32, tok0: cutlass.Int32, m_tokens: cutlass.Int32,
        x_ptr: cutlass.Int64, sf_ptr: cutlass.Int64, r_ptr: cutlass.Int64,
        x_ld: cutlass.Int32, sf_ld: cutlass.Int32, r_ld: cutlass.Int32,
    ):  # fmt: skip
        """The served stage_latent unit math for this thread's N / 16 units of the owner's 64 x N tile (module doc).
        Warp-collective (shuffles): every lane runs every unit; only the stores are predicated (token < M)."""
        for i in cutlass.range_constexpr(self.cta_n // 16):
            u = epi_tid + 128 * i
            k = u & 7
            t = u >> 3
            row0 = k * 8
            tg = tok0 + t
            if cutlass.const_expr(from_smem):
                p0 = src.iterator + cute.crd2idx((row0, t), src.layout)
                p1 = src.iterator + cute.crd2idx((row0 + 4, t), src.layout)
                v0, v1, v2, v3 = _ld_shared_f32x4(p0)
                v4, v5, v6, v7 = _ld_shared_f32x4(p1)
            else:
                tl = _min_s32(t, m_tokens - 1 - tok0)  # tokens >= M were not stored: read a live row instead
                p0 = src.iterator + cute.crd2idx((row0, tl), src.layout)
                p1 = src.iterator + cute.crd2idx((row0 + 4, tl), src.layout)
                v0, v1, v2, v3 = _ld_global_f32x4(p0)
                v4, v5, v6, v7 = _ld_global_f32x4(p1)
            w0 = pack_pair(v0, v1, policy=None)  # served cast<bf16_t> (RN), element 0 in the low half
            w1 = pack_pair(v2, v3, policy=None)
            w2 = pack_pair(v4, v5, policy=None)
            w3 = pack_pair(v6, v7, policy=None)
            f0, f1 = unpack_bf16(w0)
            f2, f3 = unpack_bf16(w1)
            f4, f5 = unpack_bf16(w2)
            f6, f7 = unpack_bf16(w3)
            # served: amax = fabsf(f0), then fmaxf(amax, fabsf(fj)); max is exact and order-free on these values
            m01 = max_abs(max_abs(Float32(0), f0), f1)
            m23 = max_abs(max_abs(m01, f2), f3)
            m45 = max_abs(max_abs(m23, f4), f5)
            amax = max_abs(max_abs(m45, f6), f7)
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
            e, inv = _stfold_exp_inv(amax, floor=(self.splant == "floor"))
            if cutlass.const_expr(self.stage_nib == "cmp"):
                word = _stfold_byte(f0, f1, inv) | (_stfold_byte(f2, f3, inv) << 8)
                word = word | (_stfold_byte(f4, f5, inv) << 16) | (_stfold_byte(f6, f7, inv) << 24)
            else:
                ys = (_mul_rn(f0, inv), _mul_rn(f1, inv), _mul_rn(f2, inv), _mul_rn(f3, inv),
                      _mul_rn(f4, inv), _mul_rn(f5, inv), _mul_rn(f6, inv), _mul_rn(f7, inv))
                raw = pack_e2m1(ys)
                mag = raw & Uint32(0x77777777)
                nz = (mag + Uint32(0x77777777)) & Uint32(0x88888888)  # bit 3 of a nibble: its magnitude is nonzero
                word = mag | (raw & nz)  # -0 nibbles -> +0 (the served c | (c != 0 ? s : 0))
            live = tg < m_tokens
            if cutlass.const_expr(self.splant == "drop"):
                live = live & (tg != 0)
            if live:
                col = col0 + row0
                store_words(r_ptr + (Int64(tg) * Int64(r_ld) + Int64(col)) * 2, (w0, w1, w2, w3))
                store_words(x_ptr + Int64(tg) * Int64(x_ld) + Int64(col >> 1), (word,))
                if (k & 3) == 0:
                    _st_u8(sf_ptr + Int64(tg) * Int64(sf_ld) + Int64(col >> 5), Uint32(e + 127))


def compile_stage(tactic, arch, mode="smem", nib="cmp", splant=None):
    """Code for (64, N, 2, stages) with FP32 C (compile_cg2's fake-tensor signature + the stage scalars)."""
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
    from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import SplitKTactic

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32)
    kernel = SplitKGemm2CtaStage(tactic=SplitKTactic(*tactic), mode=mode, nib=nib, splant=splant)
    scal = (cutlass.Int64(0),) * 4 + (cutlass.Int32(0),) * 3
    args = (fake(1), fake(1), y, y, *scal, make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")
