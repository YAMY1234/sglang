# w24/fmha/skdec (2026-12-10): stream-K CuTe-DSL decode/verify attention for Muse Spark full-attention layers on
# VR200 (sm_107), TEP4 decode rank shape: 4 KV heads x 8 q heads, head dim 64, FP8 E4M3 Q/K/V (paged, page 128),
# BF16 out, q_len 8 (DFlash verify), causal within the verify window.
#
# Derived from flashinfer.cute_dsl.attention.fmha.rubin_gqa.gqa_decode.GqaDecodeTcgen05 (NVIDIA, BSD-3, image
# sglang-nightly-cu134-20261203): same swap-AB tcgen05 structure (S^T = K Q^T in TMEM, column softmax with a
# shared smem running max, P^T in FP8 smem, O^T = V^T P^T in TMEM, a correction warpgroup that rescales O).
# Changes:
#   * persistent grid of G CTAs, stream-K: the flattened (request, kv head, 128-token tile) space is cut into G
#     equal contiguous ranges; each CTA walks its range as segments (one segment per (request, head) it touches).
#   * paged K/V through TMA with the page id as a runtime coordinate (page table chunk-prefetched per warp).
#   * separate K and V smem rings (K: 128 tok x 64 d, V: 64 d x 128 tok + a constant 64-row block of FP8 ones).
#     The ones block makes rows 64..127 of O^T equal the column sum of the FP8 P that was actually used, so
#     l (softmax denominator) is produced by the BMM2 MMA itself and corrected together with O.
#   * N = 64 (8 q heads x 8 verify rows) handled with two columns per lane in the column reductions.
#   * epilogue: full segment -> O / l to BF16 directly; partial segment -> (O, m, l) FP32 to a workspace slot,
#     gpu-scope acq_rel counter per (request, head); the last arriving CTA merges all slots in fixed slot order
#     (deterministic, independent of arrival order) and resets the counter (CUDA-graph replay safe).
# Numerics class: FP8 Q.K, FP32 S, P = exp2(S*scale*log2e - running max) rounded to FP8 E4M3, FP8 P.V into FP32,
# FP32 merge; same class as the trtllm-gen gen kernel (no lower precision anywhere). acc: not checked (E2E).
import math
from functools import partial

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import tcgen05, OperandMajorMode, cpasync
import cutlass.pipeline as pipeline
from cutlass.pipeline import Agent, CooperativeGroup, NamedBarrier as nbar
import cutlass.utils as utils
from cutlass.cute.typing import Float32, BFloat16, Int32, Int64, Boolean
from cutlass import Arch
from cutlass.cutlass_dsl import BaseDSL
import os
DBG = os.environ.get('SKDEC_DBG', '0') == '1'
DUMP = os.environ.get('SKDEC_DUMP', '0') == '1'
# timing-only ablations (wrong results): 1 no exp2, 2 no O rescale, 4 no colmax reduce, 8 no P store
ABL = int(os.environ.get('SKDEC_ABL', '0'))  # CTA 0 / first tile intermediates -> ws_o[0..5], ws_ml[0]


@cute.jit
def corr_vec(c_lo: Float32, c_hi: Float32, ch: cutlass.Constexpr, r_shape: cutlass.Constexpr):
    """Broadcast per-column correction (lane j holds columns j and j+32) into a TMEM fragment of 32 cols."""
    cv = cute.make_rmem_tensor(r_shape, Float32)
    for i in cutlass.range_constexpr(32):
        if cutlass.const_expr(ch == 0):
            cv[i] = cute.arch.shuffle_sync(c_lo, i)
        else:
            cv[i] = cute.arch.shuffle_sync(c_hi, i)
    return cv.load()


@cute.jit
def seg_at(sCum: cute.Tensor, u_end: Int32, HKV: cutlass.Constexpr, u: Int32, b: Int32):
    """Locate stream-K unit u: request b, kv head h, first tile t0, tiles per head nt, run length n."""
    while sCum[b + 1] <= u:
        b = b + 1
    base = sCum[b]
    nt = (sCum[b + 1] - base) // HKV
    local = u - base
    h = local // nt
    t0 = local - h * nt
    n = nt - t0
    if u_end - u < n:
        n = u_end - u
    return b, h, t0, nt, n


arch = BaseDSL._get_dsl().get_arch_enum()
resource_arch = f"sm_{arch.major}{arch.minor}"
make_trivial_tiled_mma = utils.sm100.make_trivial_tiled_mma
if arch.can_run_binary_built_for(Arch.sm_107f):
    make_trivial_tiled_mma = utils.sm107.make_trivial_tiled_mma

mma_modes = (0, 1, 2)
mma_dice = (None, None, None)
warp_threads = 32
wg_warps = 4
wg_threads = 128

min_f32 = -3.4028234663852886e38
log2_e = math.log2(math.e)
exp2 = partial(cute.math.exp2, fastmath=True)
warp_fmax = partial(cute.arch.warp_redux_sync, kind="fmax", nan=True)
smem_fmax = partial(cute.arch.atomic_fmax, sem="relaxed", scope="cta")


class MuseSkDecode:
    """Stream-K paged verify attention, specialised to Hkv x (8 q heads x 8 rows), D=64, FP8, page 128."""

    def __init__(self, num_ctas: int, num_kv_heads: int = 4, group: int = 8, q_len: int = 8, head_dim: int = 64,
                 page: int = 128, k_stages: int = 0, v_stages: int = 0, s_stages: int = 4, p_stages: int = 4,
                 max_batch: int = 512, regs=(56, 160, 136), p_log2_scale: int = 8):
        assert head_dim == 64 and page == 128 and group * q_len == 64
        self.G = num_ctas
        self.HKV = num_kv_heads
        self.HG = group
        self.QL = q_len
        self.D = head_dim
        self.PAGE = page
        self.k_stages_req = k_stages
        self.v_stages_req = v_stages
        self.s_stages = s_stages
        self.p_stages = p_stages
        self.o_stages = 2
        self.q_stages = 2
        self.max_batch = max_batch
        self.regs = regs
        # P is stored as FP8 scaled by 2^p_log2_scale (exact, folded into the exponent; cancels in O / l)
        self.p_log2_scale = p_log2_scale
        self.threads_per_cta = 4 * wg_threads

    @staticmethod
    def gqa_pack(t_bshd: cute.Tensor, h_k: int):
        d, h_q, s_q, b = tuple(reversed(t_bshd.shape))[:4]
        stride_d, stride_h, stride_s, stride_b = tuple(reversed(t_bshd.stride))[:4]
        h_g = h_q // h_k
        gqa_shape = (b, (h_g, s_q), h_k, d)
        gqa_stride = (stride_b, (stride_h, stride_s), stride_h * h_g, stride_d)
        return cute.make_tensor(t_bshd.iterator, cute.make_layout(gqa_shape, stride=gqa_stride))

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,            # (B, QL, HQ, D) fp8
        k_pool: cute.Tensor,       # (P, HKV, PAGE, D) fp8 (any strides, D contiguous)
        v_pool: cute.Tensor,       # (P, HKV, PAGE, D) fp8
        block_table: cute.Tensor,  # (B, maxpages) int32
        seq_lens: cute.Tensor,     # (B,) int32, KV length incl. the QL new tokens
        o: cute.Tensor,            # (B, QL, HQ, D) bf16
        ws_o: cute.Tensor,         # (2G, 64, 64) f32
        ws_ml: cute.Tensor,        # (2G, 2, 64) f32
        counters: cute.Tensor,     # (>= B*HKV,) int32, zero before the first launch, self-resetting
        scale_s: Float32,
        scale_o: Float32,
        stream: cuda.CUstream,
    ):
        fp8 = q.element_type
        acc_dtype = Float32
        HKV = self.HKV
        N = 64
        TS = self.PAGE

        # ---------------- MMAs
        tiled_mma_kq = make_trivial_tiled_mma(fp8, fp8, OperandMajorMode.K, OperandMajorMode.K, acc_dtype,
                                              tcgen05.CtaGroup.ONE, (128, N))
        tiled_mma_vp = make_trivial_tiled_mma(fp8, fp8, OperandMajorMode.MN, OperandMajorMode.MN, acc_dtype,
                                              tcgen05.CtaGroup.ONE, (128, N))
        mnk_kq = (128, N, 64)    # M = tokens, N = rows, K = head dim
        mnk_vp = (128, N, 128)   # M = head dim (64) + ones (64), N = rows, K = tokens

        # ---------------- smem budget
        smem_cap = utils.get_smem_capacity_in_bytes(resource_arch)
        fixed = 0
        fixed += self.q_stages * 64 * 64            # Q
        fixed += self.p_stages * 64 * 128           # P
        fixed += (2 * 64 + 64) * 4                  # sM, sL
        fixed += (self.max_batch + 1) * 4 + 16      # sCum, flag
        fixed += 8 * 2 * (self.q_stages + 2 * 64 + self.s_stages + self.p_stages + self.o_stages + 2) + 64
        fixed += 4 * 1024                           # alignment slack
        remaining = smem_cap - fixed
        per_kv = 8192 + 16384 + 32                  # one K stage + one V stage (+ mbarriers)
        nkv = remaining // per_kv
        k_stages = self.k_stages_req if self.k_stages_req > 0 else nkv
        v_stages = self.v_stages_req if self.v_stages_req > 0 else nkv
        self.k_stages = k_stages
        self.v_stages = v_stages

        # ---------------- tensors in GEMM views
        mQ = self.gqa_pack(q, HKV)
        mQ = cute.make_tensor(mQ.iterator, cute.group_modes(cute.select(mQ.layout, (1, 3, 2, 0)), 2, 4))
        # ((hg, ql), d, (hkv, b))
        mK = cute.make_tensor(k_pool.iterator, cute.group_modes(cute.select(k_pool.layout, (2, 3, 1, 0)), 2, 4))
        # (tok, d, (hkv, page))
        mV = cute.make_tensor(v_pool.iterator, cute.group_modes(cute.select(v_pool.layout, (3, 2, 1, 0)), 2, 4))
        # (d, tok, (hkv, page))

        # ---------------- smem layouts
        smem_layout_k = utils.sm100.make_smem_layout_a(tiled_mma_kq, mnk_kq, fp8, k_stages)
        smem_layout_q = utils.sm100.make_smem_layout_b(tiled_mma_kq, mnk_kq, fp8, self.q_stages)
        atom_v = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.MN_SW64, fp8)
        v_swz = atom_v.inner
        # (M=(64 d, 2 [data|ones]), K=128 tok, stage); data rows 64 B apart, ones block 8 KiB after data
        sV_outer = cute.make_layout(((64, 2), 128, v_stages), stride=((1, 8192), 64, 16384))
        sV_tma_outer = cute.make_layout(((64, 128), v_stages), stride=((1, 64), 16384))
        sV_tma_layout = cute.make_composed_layout(v_swz, 0, cute.make_layout((64, 128), stride=(1, 64)))

        op_ld = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_B(
            op_ld, mQ, cute.select(smem_layout_q, mma_modes), (128, (8, 8), 64), tiled_mma_kq)
        tma_atom_k, tma_tensor_k = cute.nvgpu.make_tiled_tma_atom_A(
            op_ld, mK, cute.select(smem_layout_k, mma_modes), (128, (8, 8), 64), tiled_mma_kq)
        tma_atom_v, tma_tensor_v = cpasync.make_tiled_tma_atom(op_ld, mV, sV_tma_layout, (64, 128))

        self.kernel(
            tiled_mma_kq, tiled_mma_vp,
            smem_layout_q, tma_atom_q, tma_tensor_q,
            smem_layout_k, tma_atom_k, tma_tensor_k,
            v_swz, sV_outer, sV_tma_outer, tma_atom_v, tma_tensor_v,
            block_table, seq_lens, o, ws_o, ws_ml, counters,
            scale_s * log2_e, scale_o,
        ).launch(grid=[self.G, 1, 1], block=[self.threads_per_cta, 1, 1], cluster=[1, 1, 1], stream=stream,
                 min_blocks_per_mp=1)

    @cute.kernel
    def kernel(
        self,
        tiled_mma_kq: cute.TiledMma,
        tiled_mma_vp: cute.TiledMma,
        smem_layout_q: cute.ComposedLayout,
        tma_atom_q: cute.CopyAtom,
        mQ: cute.Tensor,
        smem_layout_k: cute.ComposedLayout,
        tma_atom_k: cute.CopyAtom,
        mK: cute.Tensor,
        v_swz: cute.Swizzle,
        sV_outer: cute.Layout,
        sV_tma_outer: cute.Layout,
        tma_atom_v: cute.CopyAtom,
        mV: cute.Tensor,
        mBT: cute.Tensor,
        mSL: cute.Tensor,
        mO: cute.Tensor,
        mWO: cute.Tensor,
        mWML: cute.Tensor,
        mCnt: cute.Tensor,
        scale_log2: Float32,
        scale_o: Float32,
    ):
        fp8 = cutlass.Float8E4M3FN
        acc_dtype = Float32
        HKV = self.HKV
        HG = self.HG
        QL = self.QL
        N = 64
        TS = self.PAGE
        s_stages = self.s_stages
        p_stages = self.p_stages
        o_stages = self.o_stages
        q_stages = self.q_stages
        k_stages = self.k_stages
        v_stages = self.v_stages
        mma_regs, softmax_regs, corr_regs = self.regs

        smem = cutlass.utils.SmemAllocator()
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(tidx // warp_threads)
        wgi = cute.arch.make_warp_uniform(tidx // wg_threads)
        wg_tidx = tidx % wg_threads
        wg_widx = warp % wg_warps
        bidx, _, _ = cute.arch.block_idx()
        G, _, _ = cute.arch.grid_dim()
        B = mSL.shape[0]

        mma_kq_warp = 0
        mma_vp_warp = 1
        tma_k_warp = 2
        tma_v_warp = 3
        softmax_wgs = (1, 2)
        corr_wg = 3

        # ---------------- tmem
        tmem_cols = 512
        tmem_ptr_sptr = smem.allocate_array(Int32)
        if warp == 2:
            cute.arch.alloc_tmem(tmem_cols, tmem_ptr_sptr)
        if warp == 1:
            cpasync.prefetch_descriptor(tma_atom_q)
            cpasync.prefetch_descriptor(tma_atom_k)
            cpasync.prefetch_descriptor(tma_atom_v)

        # ---------------- barriers / pipelines
        thr_cg = lambda t: CooperativeGroup(Agent.Thread, t)
        one = thr_cg(1)
        wg_cg = thr_cg(wg_threads)
        sM_producer_nbar = nbar(1, 2 * wg_threads)
        sM_consumer_nbar = nbar(2, 2 * wg_threads)
        sM_mutex_nbar = nbar(3, 2 * wg_threads)  # ids 3, 4
        corr_nbar = nbar(5, wg_threads)

        def with_phase(b_, ph):
            return nbar(b_.barrier_id + ph, b_.num_threads)

        q_bytes = 64 * 64
        q_pipe_ptr = smem.allocate_array(Int64, q_stages * 2)
        q_producer, q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=q_stages, producer_group=one, consumer_group=one, tx_count=q_bytes,
            barrier_storage=q_pipe_ptr, cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)), defer_sync=True,
        ).make_participants()
        k_pipe_ptr = smem.allocate_array(Int64, k_stages * 2)
        k_producer, k_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=k_stages, producer_group=one, consumer_group=one, tx_count=128 * 64,
            barrier_storage=k_pipe_ptr, cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)), defer_sync=True,
        ).make_participants()
        v_pipe_ptr = smem.allocate_array(Int64, v_stages * 2)
        v_producer, v_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=v_stages, producer_group=one, consumer_group=one, tx_count=64 * 128,
            barrier_storage=v_pipe_ptr, cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)), defer_sync=True,
        ).make_participants()
        s_pipe_ptr = smem.allocate_array(Int64, s_stages * 2)
        s_producer, s_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=s_stages, producer_group=one, consumer_group=wg_cg, barrier_storage=s_pipe_ptr,
            defer_sync=True,
        ).make_participants()
        p_pipe_ptr = smem.allocate_array(Int64, p_stages * 2)
        p_producer, p_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=p_stages, producer_group=wg_cg, consumer_group=one, barrier_storage=p_pipe_ptr,
            defer_sync=True,
        ).make_participants()
        o_pipe_ptr = smem.allocate_array(Int64, o_stages * 2)
        o_producer, o_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=o_stages, producer_group=one, consumer_group=wg_cg, barrier_storage=o_pipe_ptr,
            defer_sync=True,
        ).make_participants()
        m_pipe_ptr = smem.allocate_array(Int64, 2 * 2)
        m_producer, m_consumer = pipeline.PipelineAsync.create(
            num_stages=2, producer_group=thr_cg(2 * wg_threads), consumer_group=wg_cg,
            barrier_storage=m_pipe_ptr, defer_sync=True,
        ).make_participants()

        # ---------------- smem tensors
        thr_mma_kq = tiled_mma_kq.get_slice(0)
        thr_mma_vp = tiled_mma_vp.get_slice(0)
        tAsK = smem.allocate_tensor(fp8, smem_layout_k.outer, 1024, smem_layout_k.inner)
        tBsQ = smem.allocate_tensor(fp8, smem_layout_q.outer, 1024, smem_layout_q.inner)
        sV_raw = smem.allocate(v_stages * 16384, byte_alignment=1024)
        sV = cute.make_tensor(cute.recast_ptr(sV_raw, v_swz, dtype=fp8), sV_outer)
        sV_tma = cute.make_tensor(cute.recast_ptr(sV_raw, v_swz, dtype=fp8), sV_tma_outer)
        tAsV = thr_mma_vp.partition_A(sV)  # (MMA, #M, #K, stages)

        # S in tmem: (MMA, #M, #N, 1, s_stages)
        tCtS_shape = tiled_mma_kq.partition_shape_C((128, N, 1, s_stages))
        tCtS = thr_mma_kq.make_fragment_C(tCtS_shape)
        # P in smem as BMM2 B (N x 128 tok)
        sP_layout = utils.sm100.make_smem_layout_b(tiled_mma_vp, (None, N, 128), fp8, p_stages)
        tBsP_nm = smem.allocate_tensor(fp8, sP_layout.outer, 1024, sP_layout.inner)
        tBsP_nk_tile = thr_mma_vp.partition_shape_B((N, 128))
        tBsP_nk = cute.local_tile(tBsP_nm, tBsP_nk_tile, (0, 0, None, None))
        tCsP_tile = cute.make_ordered_layout(tCtS_shape, order=((2, 0), 3, 1, 4, 5))
        tCsP = cute.composition(tBsP_nm, tCsP_tile)
        # O in tmem: (MMA, #M, #N, 1, o_stages)
        tCtO_shape = tiled_mma_vp.partition_shape_C((128, N, 1, o_stages))
        tCtO = thr_mma_vp.make_fragment_C(tCtO_shape)

        sM = smem.allocate_tensor(acc_dtype, cute.make_layout((N, 2)), 16)
        sL = smem.allocate_tensor(acc_dtype, cute.make_layout((N,)), 16)
        sCum = smem.allocate_tensor(Int32, cute.make_layout((self.max_batch + 1,)), 16)
        sFlag = smem.allocate_tensor(Int32, cute.make_layout((4,)), 16)

        # ---------------- init: running max, ones block, prefix of tile counts
        if warp == 4:
            sM[lane, 0] = -Float32.inf
            sM[lane + 32, 0] = -Float32.inf
            sM[lane, 1] = -Float32.inf
            sM[lane + 32, 1] = -Float32.inf
        # FP8 E4M3 1.0 = 0x38 in every byte of the second (never TMA-written) half of each V stage
        ones_t = cute.make_tensor(cute.recast_ptr(sV_raw + 8192, dtype=Int32),
                                  cute.make_layout((2048, v_stages), stride=(1, 4096)))
        for i in cutlass.range(tidx, 2048 * v_stages, self.threads_per_cta):
            ones_t[i % 2048, i // 2048] = Int32(0x38383838)
        if warp == 5:
            # warp-scan of 4 * ceil(L/128) over requests -> sCum[0..B]
            carry = Int32(0)
            if lane == 0:
                sCum[0] = Int32(0)
            nch = (B + 31) // 32
            for ch in cutlass.range(nch):
                bb = ch * 32 + lane
                v = Int32(0)
                if bb < B:
                    L = mSL[bb]
                    v = ((L + TS - 1) // TS) * HKV
                # inclusive scan
                for sh in cutlass.range_constexpr(5):
                    off = 1 << sh
                    t_ = cute.arch.shuffle_sync_up(v, off)
                    if lane >= off:
                        v = v + t_
                if bb < B:
                    sCum[bb + 1] = carry + v
                carry = carry + cute.arch.shuffle_sync(v, 31)
        cute.arch.mbarrier_init_fence()
        cute.arch.fence_view_async_shared()
        cute.arch.sync_threads()

        tmem_ptr = cute.arch.retrieve_tmem_ptr(Int32, 16, tmem_ptr_sptr)
        tCtS = cute.make_tensor(cute.recast_ptr(tmem_ptr, dtype=acc_dtype), tCtS.layout)
        o_off = tcgen05.find_tmem_tensor_col_offset(tCtS)
        tCtO = cute.make_tensor(cute.recast_ptr(tmem_ptr + o_off, dtype=acc_dtype), tCtO.layout)

        # ---------------- stream-K range of this CTA
        T = sCum[B]
        u_begin = Int32((Int64(bidx) * Int64(T)) // Int64(G))
        u_end = Int32((Int64(bidx + 1) * Int64(T)) // Int64(G))

        # ================================================================ TMA K (+Q) warp
        if warp == tma_k_warp:
            cute.arch.setmaxregister_decrease(mma_regs)
            gK = cute.local_tile(mK, tiler=(TS, 64), coord=(None, 0, None))  # (128, 64, 1, (h, page))
            gK_mma = cute.flat_divide(gK, (128, 64))                         # (128, 64, 1, 1, 1, (h, page))
            tAgK = thr_mma_kq.partition_A(gK_mma)
            tAsK_tma, tAgK_tma = cpasync.tma_partition(
                tma_atom_k, 0, cute.make_layout(1), cute.group_modes(tAsK, 0, 3), cute.group_modes(tAgK, 0, 3))
            gQ = cute.local_tile(mQ, tiler=((HG, QL), 64), coord=(None, 0, None))
            gQ_mma = cute.flat_divide(gQ, (N, 64))
            gQ_mma = gQ_mma[None, None, 0, None, None, None]
            tBgQ = thr_mma_kq.partition_B(gQ_mma)
            tBsQ_tma, tBgQ_tma = cpasync.tma_partition(
                tma_atom_q, 0, cute.make_layout(1), cute.group_modes(tBsQ, 0, 3), cute.group_modes(tBgQ, 0, 3))
            if cutlass.const_expr(DBG):
                print("DBG tBsQ", tBsQ.layout, "tBgQ", tBgQ.layout)
                print("DBG tBsQ_tma", tBsQ_tma.layout, "tBgQ_tma", tBgQ_tma.layout)
                print("DBG tAsK_tma", tAsK_tma.layout, "tAgK_tma", tAgK_tma.layout)
                print("DBG mQ", mQ.layout, "gQ_mma", gQ_mma.layout)

            u = u_begin
            b = Int32(0)
            while u < u_end:
                b, h, t0, nt, n = seg_at(sCum, u_end, HKV, u, b)
                # Q of (b, h)
                q_handle = q_producer.acquire_and_advance()
                cute.copy(tma_atom_q, tBgQ_tma[None, 0, (0, 0), (h, b)], tBsQ_tma[None, q_handle.index],
                          tma_bar_ptr=q_handle.barrier)
                pt_cur = Int32(0)
                pt_nxt = Int32(0)
                if lane < n:
                    pt_cur = mBT[b, t0 + lane]
                if lane + 32 < n:
                    pt_nxt = mBT[b, t0 + 32 + lane]
                for j in cutlass.range(n):
                    jj = j % 32
                    if jj == 0 and j > 0:
                        pt_cur = pt_nxt
                        if j + 32 + lane < n:
                            pt_nxt = mBT[b, t0 + j + 32 + lane]
                    page = cute.arch.shuffle_sync(pt_cur, jj)
                    k_handle = k_producer.acquire_and_advance()
                    cute.copy(tma_atom_k, tAgK_tma[None, 0, 0, 0, (h, page)], tAsK_tma[None, k_handle.index],
                              tma_bar_ptr=k_handle.barrier)
                u = u + n
            k_producer.tail()

        # ================================================================ TMA V warp
        elif warp == tma_v_warp:
            cute.arch.setmaxregister_decrease(mma_regs)
            gV = cute.flat_divide(mV, (64, TS))  # (64, 128, 1, 1, (h, page))
            tVsV_tma, tVgV_tma = cpasync.tma_partition(
                tma_atom_v, 0, cute.make_layout(1), sV_tma, cute.group_modes(gV, 0, 2))
            if cutlass.const_expr(DBG):
                print("DBG tVsV_tma", tVsV_tma.layout, "tVgV_tma", tVgV_tma.layout)
            u = u_begin
            b = Int32(0)
            while u < u_end:
                b, h, t0, nt, n = seg_at(sCum, u_end, HKV, u, b)
                pt_cur = Int32(0)
                pt_nxt = Int32(0)
                if lane < n:
                    pt_cur = mBT[b, t0 + lane]
                if lane + 32 < n:
                    pt_nxt = mBT[b, t0 + 32 + lane]
                for j in cutlass.range(n):
                    jj = j % 32
                    if jj == 0 and j > 0:
                        pt_cur = pt_nxt
                        if j + 32 + lane < n:
                            pt_nxt = mBT[b, t0 + j + 32 + lane]
                    page = cute.arch.shuffle_sync(pt_cur, jj)
                    v_handle = v_producer.acquire_and_advance()
                    cute.copy(tma_atom_v, tVgV_tma[None, 0, 0, (h, page)], tVsV_tma[None, v_handle.index],
                              tma_bar_ptr=v_handle.barrier)
                u = u + n
            v_producer.tail()

        # ================================================================ MMA KQ warp
        elif warp == mma_kq_warp:
            cute.arch.setmaxregister_decrease(mma_regs)
            tAsK_desc = thr_mma_kq.make_fragment_A(tAsK)
            tBsQ_desc = thr_mma_kq.make_fragment_B(tBsQ)
            mmas_k = cute.size(tAsK.shape[2])
            u = u_begin
            b = Int32(0)
            while u < u_end:
                b, h, t0, nt, n = seg_at(sCum, u_end, HKV, u, b)
                q_handle = q_consumer.wait_and_advance()
                for s in cutlass.range(n):
                    s_handle = s_producer.acquire_and_advance()
                    k_handle = k_consumer.wait_and_advance()
                    tiled_mma_kq.set(tcgen05.Field.ACCUMULATE, False)
                    for mk in cutlass.range_constexpr(mmas_k):
                        cute.gemm(tiled_mma_kq, tCtS[mma_dice + (0, s_handle.index)],
                                  tAsK_desc[None, None, mk, k_handle.index],
                                  tBsQ_desc[None, None, mk, q_handle.index],
                                  tCtS[mma_dice + (0, s_handle.index)])
                        tiled_mma_kq.set(tcgen05.Field.ACCUMULATE, True)
                    k_handle.release()
                    s_handle.commit()
                q_handle.release()
                u = u + n

        # ================================================================ MMA VP warp
        elif warp == mma_vp_warp:
            cute.arch.setmaxregister_decrease(mma_regs)
            tiled_mma_vp.set(tcgen05.Field.ACCUMULATE, True)
            tAsV_desc = thr_mma_vp.make_fragment_A(tAsV)
            tBsP_desc = thr_mma_vp.make_fragment_B(tBsP_nk)
            mmas_k = cute.size(tAsV.shape[2])
            u = u_begin
            b = Int32(0)
            while u < u_end:
                b, h, t0, nt, n = seg_at(sCum, u_end, HKV, u, b)
                for s in cutlass.range(n):
                    p_handle = p_consumer.wait_and_advance()
                    o_handle = o_producer.acquire_and_advance()
                    v_handle = v_consumer.wait_and_advance()
                    for mk in cutlass.range_constexpr(mmas_k):
                        cute.gemm(tiled_mma_vp, tCtO[mma_dice + (0, o_handle.index)],
                                  tAsV_desc[None, None, mk, v_handle.index],
                                  tBsP_desc[None, None, mk, 0, p_handle.index],
                                  tCtO[mma_dice + (0, o_handle.index)])
                    v_handle.release()
                    p_handle.release()
                    o_handle.commit()
                u = u + n
            o_producer.tail()
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(tmem_ptr, tmem_cols)

        # ================================================================ softmax warpgroups
        elif wgi == 1 or wgi == 2:
            cute.arch.setmaxregister_increase(softmax_regs)
            phase = wgi - 1
            sM_acquire = with_phase(sM_mutex_nbar, phase)
            sM_release = with_phase(sM_mutex_nbar, 1 - phase)
            if phase == 1:
                s_consumer.advance()
                p_producer.advance()
                sM_release.arrive()

            ld_s = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), acc_dtype)
            tCtS_stage = tCtS[mma_dice + (None, 0)]
            tmem_ld_s = tcgen05.make_tmem_copy(ld_s, tCtS_stage)
            thr_ld_s = tmem_ld_s.get_slice(wg_tidx)
            tStS = thr_ld_s.partition_S(tCtS)
            tSsP = thr_ld_s.partition_D(tCsP)
            tStS = tStS[None, 0, 0, 0, None, None]
            tSsP = tSsP[None, 0, 0, 0, None, None]

            u = u_begin
            b = Int32(0)
            work = Int32(0)
            while u < u_end:
                b, h, t0, nt, n = seg_at(sCum, u_end, HKV, u, b)
                L = mSL[b]
                m_handle = m_producer.acquire_and_advance()
                sM_stage = sM[None, work % 2]
                for s in cutlass.range(phase, n, 2):
                    s_handle = s_consumer.wait_and_advance()
                    tSrS = cute.make_rmem_tensor(tSsP.shape[:-1], acc_dtype)
                    cute.copy(ld_s, tStS[None, None, s_handle.index], tSrS)
                    cute.arch.fence_view_async_tmem_load()
                    s_handle.release()
                    if cutlass.const_expr(DUMP):
                        if bidx == 0 and work == 0 and s == 0:
                            for c in cutlass.range_constexpr(N):
                                mWO[wg_tidx // 64, wg_tidx % 64, c] = tSrS[c]

                    # causal mask (row r = g + 8 p may see kv positions <= L - QL + p), only on the tail tiles
                    tok0 = (t0 + s) * TS
                    if tok0 + TS > L - QL + 1:
                        pos = tok0 + wg_tidx
                        for c in cutlass.range_constexpr(N):
                            pp = c // HG
                            if pos > L - QL + pp:
                                tSrS[c] = -Float32.inf
                    scores = tSrS.load().reshape((N, 1))

                    # column max: warp reduce, 2 columns per lane
                    m_lo = Float32(min_f32)
                    m_hi = Float32(min_f32)
                    if cutlass.const_expr(ABL & 4):
                        m_lo = tSrS[0]
                        m_hi = tSrS[1]
                    else:
                        for c in cutlass.range_constexpr(N):
                            r = cute.arch.fmax(warp_fmax(tSrS[c]), Float32(min_f32))
                            if c < 32:
                                if c == lane:
                                    m_lo = r
                            else:
                                if c - 32 == lane:
                                    m_hi = r
                    m_lo = m_lo * scale_log2
                    m_hi = m_hi * scale_log2

                    sM_acquire.arrive_and_wait()
                    sM_consumer_nbar.arrive_and_wait()
                    smem_fmax(sM_stage.iterator + sM_stage.layout(lane), m_lo)
                    smem_fmax(sM_stage.iterator + sM_stage.layout(lane + 32), m_hi)
                    sM_producer_nbar.arrive_and_wait()
                    colmax = sM_stage.load()
                    if cutlass.const_expr(DUMP):
                        if bidx == 0 and work == 0 and s == 0:
                            if wg_tidx < 64:
                                mWML[0, 0, wg_tidx] = sM_stage[wg_tidx]
                    sM_release.arrive()

                    p_handle = p_producer.acquire_and_advance()
                    if cutlass.const_expr(ABL & 1):
                        probs = scale_log2 * scores - colmax
                    else:
                        probs = exp2(scale_log2 * scores - (colmax - Float32(self.p_log2_scale)))
                    if cutlass.const_expr(DUMP):
                        if bidx == 0 and work == 0 and s == 0:
                            pr = cute.make_rmem_tensor((N, 1), acc_dtype)
                            pr.store(probs)
                            for c in cutlass.range_constexpr(N):
                                mWO[2 + wg_tidx // 64, wg_tidx % 64, c] = pr[c, 0]
                    if cutlass.const_expr(DBG):
                        print("DBG scores", scores.shape, "colmax", colmax.shape, "probs", probs.shape,
                              "tSsP", tSsP.layout, "tStS", tStS.layout)
                    tSsP_s = tSsP[None, None, p_handle.index]
                    if cutlass.const_expr(not (ABL & 8)):
                        tSsP_s.store(probs.to(fp8).reshape(tSsP_s.shape))
                    cute.arch.fence_view_async_shared()
                    p_handle.commit()

                    s_consumer.advance()
                    p_producer.advance()
                m_handle.commit()
                if n % 2 == 1:
                    phase = 1 - phase
                u = u + n
                work = work + 1

        # ================================================================ correction + epilogue warpgroup
        elif wgi == corr_wg:
            cute.arch.setmaxregister_increase(corr_regs)
            ld_o = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), acc_dtype)
            st_o = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(32)), acc_dtype)
            tCtO_s0 = tCtO[mma_dice + (0, 0)]
            tmem_ld_o = tcgen05.make_tmem_copy(ld_o, tCtO_s0)
            thr_ld_o = tmem_ld_o.get_slice(wg_tidx)
            tOtO = thr_ld_o.partition_S(tCtO)  # (CPY, #MMA, #CPY_M, #CPY_N(2), 1, o_stages)
            frag_shape = thr_ld_o.partition_D(tCtO_s0).shape
            r_shape = frag_shape[:1]
            if cutlass.const_expr(DBG):
                print("DBG tCtO", tCtO.layout, "tOtO", tOtO.layout, "frag", frag_shape, "tOtO[ch1]", tOtO[None, 1, 0, 0, 0, 0].layout)

            zero = cute.make_rmem_tensor(r_shape, acc_dtype)
            zero.fill(Float32(0))
            for st in cutlass.range_constexpr(o_stages):
                for ch in cutlass.range_constexpr(2):
                    cute.copy(st_o, zero, tOtO[None, ch, 0, 0, 0, st])
            cute.arch.fence_view_async_tmem_store()
            sM_consumer_nbar.arrive()

            u = u_begin
            b = Int32(0)
            work = Int32(0)
            while u < u_end:
                b, h, t0, nt, n = seg_at(sCum, u_end, HKV, u, b)
                sM_stage = sM[None, work % 2]
                pp_lo = -Float32.inf
                pp_hi = -Float32.inf
                p_lo = -Float32.inf
                p_hi = -Float32.inf
                for s in cutlass.range_constexpr(o_stages):
                    pp_lo = p_lo
                    pp_hi = p_hi
                    if not (s == 1 and n == 1):
                        sM_producer_nbar.arrive_and_wait()
                        p_lo = sM_stage[lane]
                        p_hi = sM_stage[lane + 32]
                        sM_consumer_nbar.arrive()
                for s in cutlass.range(n - o_stages):
                    sM_producer_nbar.arrive_and_wait()
                    c_lo_m = sM_stage[lane]
                    c_hi_m = sM_stage[lane + 32]
                    sM_consumer_nbar.arrive()
                    o_handle = o_consumer.wait_and_advance()
                    cl = exp2(pp_lo - c_lo_m)
                    chh = exp2(pp_hi - c_hi_m)
                    if cutlass.const_expr(not (ABL & 2)):
                        for ch in cutlass.range_constexpr(2):
                            cvec = corr_vec(cl, chh, ch, r_shape)
                            rO = cute.make_rmem_tensor(r_shape, acc_dtype)
                            cute.copy(ld_o, tOtO[None, ch, 0, 0, 0, o_handle.index], rO)
                            rO.store(rO.load() * cvec)
                            cute.copy(st_o, rO, tOtO[None, ch, 0, 0, 0, o_handle.index])
                        cute.arch.fence_view_async_tmem_store()
                    o_handle.release()
                    pp_lo = p_lo
                    pp_hi = p_hi
                    p_lo = c_lo_m
                    p_hi = c_hi_m

                # final: out = O(n-1) + exp2(m(n-2) - m(n-1)) * O(n-2)
                cl = exp2(pp_lo - p_lo)
                chh = exp2(pp_hi - p_hi)
                outv = cute.make_rmem_tensor((32, 2), acc_dtype)
                outv.fill(Float32(0))
                for s in cutlass.range_constexpr(o_stages):
                    if not (s == 0 and n == 1):
                        o_handle = o_consumer.wait_and_advance()
                        for ch in cutlass.range_constexpr(2):
                            rO = cute.make_rmem_tensor(r_shape, acc_dtype)
                            cute.copy(ld_o, tOtO[None, ch, 0, 0, 0, o_handle.index], rO)
                            cute.arch.fence_view_async_tmem_load()
                            cute.copy(st_o, zero, tOtO[None, ch, 0, 0, 0, o_handle.index])
                            ov = outv[None, ch]
                            if s == 0:
                                ov.store(rO.load().reshape((32,)) * corr_vec(cl, chh, ch, r_shape).reshape((32,)))
                            else:
                                ov.store(ov.load() + rO.load().reshape((32,)))
                        cute.arch.fence_view_async_tmem_store()
                        o_handle.release()

                # ---- epilogue
                m_handle = m_consumer.wait_and_advance()
                if cutlass.const_expr(DUMP):
                    if bidx == 0 and work == 0:
                        for c in cutlass.range_constexpr(N):
                            mWO[4 + wg_tidx // 64, wg_tidx % 64, c] = outv[c % 32, c // 32]
                if wg_tidx == 64:
                    for c in cutlass.range_constexpr(N):
                        sL[c] = outv[c % 32, c // 32]
                corr_nbar.arrive_and_wait()
                base = sCum[b]
                ib = base + h * nt
                full = n == nt
                if full:
                    if wg_tidx < 64:
                        for c in cutlass.range_constexpr(N):
                            g = c % HG
                            pp = c // HG
                            inv = Float32(0)
                            if sL[c] > Float32(0):
                                inv = scale_o / sL[c]
                            val = outv[c % 32, c // 32] * inv
                            mO[b, pp, h * HG + g, wg_tidx] = val.to(BFloat16)
                else:
                    slot = 2 * bidx
                    if u_begin < ib:
                        slot = slot + 1
                    if wg_tidx < 64:
                        for c in cutlass.range_constexpr(N):
                            mWO[slot, c, wg_tidx] = outv[c % 32, c // 32]
                    else:
                        cc = wg_tidx - 64
                        mWML[slot, 0, cc] = sM_stage[cc]
                        mWML[slot, 1, cc] = sL[cc]
                    cute.arch.fence_acq_rel_gpu()
                    corr_nbar.arrive_and_wait()
                    if wg_tidx == 0:
                        cptr = mCnt.iterator + (b * HKV + h)
                        sFlag[0] = cute.arch.atomic_add(cptr, Int32(1), sem="acq_rel", scope="gpu")
                    corr_nbar.arrive_and_wait()
                    old = sFlag[0]
                    c_first = Int32((Int64(ib + 1) * Int64(G) - 1) // Int64(T))
                    c_last = Int32((Int64(ib + nt) * Int64(G) - 1) // Int64(T))
                    nseg = c_last - c_first + 1
                    if T < G:
                        nseg = Int32(0)
                        for ck in cutlass.range(c_first, c_last + 1):
                            if Int32((Int64(ck + 1) * Int64(T)) // Int64(G)) > Int32((Int64(ck) * Int64(T)) // Int64(G)):
                                nseg = nseg + 1
                    if old == nseg - 1:
                        cute.arch.fence_acq_rel_gpu()
                        if wg_tidx < 64:
                            for c in cutlass.range_constexpr(N):
                                Mx = -Float32.inf
                                acc = Float32(0)
                                den = Float32(0)
                                for ck in cutlass.range(c_first, c_last + 1):
                                    stk = Int32((Int64(ck) * Int64(T)) // Int64(G))
                                    enk = Int32((Int64(ck + 1) * Int64(T)) // Int64(G))
                                    if enk > stk:
                                        sk = 2 * ck
                                        if stk < ib:
                                            sk = sk + 1
                                        mk = mWML[sk, 0, c]
                                        lk = mWML[sk, 1, c]
                                        okv = mWO[sk, c, wg_tidx]
                                        Mn = cute.arch.fmax(Mx, mk)
                                        a = exp2(Mx - Mn)
                                        bk = exp2(mk - Mn)
                                        acc = acc * a + okv * bk
                                        den = den * a + lk * bk
                                        Mx = Mn
                                g = c % HG
                                pp = c // HG
                                inv = Float32(0)
                                if den > Float32(0):
                                    inv = scale_o / den
                                mO[b, pp, h * HG + g, wg_tidx] = (acc * inv).to(BFloat16)
                        if wg_tidx == 0:
                            mCnt[b * HKV + h] = Int32(0)
                corr_nbar.arrive_and_wait()
                if wg_tidx < 64:
                    sM_stage[wg_tidx] = -Float32.inf
                cute.arch.fence_view_async_shared()
                corr_nbar.arrive_and_wait()
                m_handle.release()
                u = u + n
                work = work + 1
        return
