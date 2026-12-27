# w24/fmha/skdec/skdec2.py (2026-12-10): stream-K paged verify-decode attention for Muse Spark full-attention layers
# on sm_107 (VR200), v2 = non-swapped ("keeps AB") mainloop.
#
# Per GPU (TEP4): 4 KV heads, 32 q heads (8 per KV head), q_len 8 (DFlash verify), D = 64, FP8 E4M3 Q/K/V,
# paged KV with page 128 (one page = one 128-token tile), BF16 out.
#
# Work = (request b, kv head h, page tile t). The T = sum_b HKV * ceil(L_b / 128) units are split into G equal
# contiguous ranges, one per persistent CTA (stream-K). A CTA walks its range as segments (b, h, t0, n).
#   S   [64 rows (g + 8 p), 128 tok] = Q[64, 64] . K^T        (tcgen05, M=64, A=Q smem, B=K smem)
#   P   = exp2(S * scale * log2e - m + 8) -> FP8 E4M3, stored in TMEM   (P scaled by 2^8: exact, cancels in O / l)
#   O   [64, 64] += P . V                                    (tcgen05, M=64, A=P tmem, B=V smem)
# Two softmax warpgroups own alternating tiles (by CTA-global tile parity); each keeps its own row max m, row sum l
# (fp32 sum of the unquantized probabilities) and O accumulator, and rescales its O only when its row max rises
# (multiplying by exactly 1 otherwise, i.e. a no-op). The epilogue warpgroup combines the two partials per segment.
# Segments covering a whole (b, h) write BF16 O directly; split ones write (O, m, l) to a per-CTA slot and the last
# arriving CTA (gpu-scope acq_rel counter) merges the slots in fixed CTA order (deterministic) and resets the counter.
import math
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import tcgen05, OperandMajorMode, cpasync
import cutlass.pipeline as pipeline
from cutlass.pipeline import Agent, CooperativeGroup, NamedBarrier as nbar
import cutlass.utils as utils
from cutlass.cute.typing import Float32, BFloat16, Int32, Int64
from cutlass.cutlass_dsl import BaseDSL
from cutlass.memory import TmemBufferPool
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.base_dsl.typing import GridConstant
from cutlass.experimental.cuda import (TensorMap, TensorMapL2Promotion, TensorMapSwizzle,
                                       create_tensor_map_tiled)
from cutlass.tensor_utils.tensormap import TensorMapManager, TensorMapUpdateMode

from .skdec import seg_at, exp2, min_f32, log2_e

DBG = os.environ.get('SKDEC_DBG', '0') == '1'

# ---- softmax math helpers (plain python, traced inline; explicit args only) ----
# exp2 on the FMA pipe for part of the elements (MUFU.EX2 is 16/clk/SM): 2^x = 2^floor(x) * p(x - floor(x)),
# p = degree-5 relative-minimax fit of 2^f on [0, 1); max rel err incl. fp32 Horner rounding 1.6e-7 (2^-22.6),
# i.e. the same class as ex2.approx.ftz (MUFU). x is clamped at -127 (2^-127 underflows like ftz MUFU would).
EX2_C = (0.9999999403953552, 0.6931530833244324, 0.24015358090400696, 0.05582635849714279,
         0.008989336900413036, 0.0018775627249851823)
RND_MAGIC = 12582912.0  # 1.5 * 2^23: (x + MAGIC) rounded down = MAGIC + floor(x), its low mantissa bits = floor(x)


def _ldexp_bits(p, r):
    # bits(p) + (bits(r) << 23): adds floor(x) (low bits of r) to p's exponent; MAGIC's own bits shift out
    return Float32(llvm.inline_asm(Float32.mlir_type, [Float32(p).ir_value(), Float32(r).ir_value()],
                                   "{\n.reg .b32 a, b;\nmov.b32 a, $2;\nmov.b32 b, $1;\nshl.b32 a, a, 23;\n"
                                   "add.s32 a, a, b;\nmov.b32 $0, a;\n}", "=f,f,f"))


def ex2_emu2(x0, x1):
    x0 = cute.arch.fmax(x0, Float32(-127.0))
    x1 = cute.arch.fmax(x1, Float32(-127.0))
    r0, r1 = cute.arch.add_packed_f32x2((x0, x1), (RND_MAGIC, RND_MAGIC), rnd="rm")
    j0, j1 = cute.arch.sub_packed_f32x2((r0, r1), (RND_MAGIC, RND_MAGIC))
    f0, f1 = cute.arch.sub_packed_f32x2((x0, x1), (j0, j1))
    p0, p1 = Float32(EX2_C[5]), Float32(EX2_C[5])
    for k in (4, 3, 2, 1, 0):
        p0, p1 = cute.arch.fma_packed_f32x2((p0, p1), (f0, f1), (EX2_C[k], EX2_C[k]))
    return _ldexp_bits(p0, r0), _ldexp_bits(p1, r1)


@cute.jit
def seg_at2(sCum: cute.Tensor, u_end: Int32, HKV: cutlass.Constexpr, HSIB: cutlass.Constexpr, hh: Int32, u: Int32,
            b: Int32):
    """Locate stream-K unit u -> (request b, kv head h, first tile t0, tiles per head nt, run length n).
    HSIB=0: units ordered (b, h, t). HSIB=1: units ordered (b, t), the CTA's head is fixed (hh)."""
    while sCum[b + 1] <= u:
        b = b + 1
    base = sCum[b]
    h = hh
    nt = sCum[b + 1] - base
    t0 = u - base
    if cutlass.const_expr(not HSIB):
        nt = nt // HKV
        h = t0 // nt
        t0 = t0 - h * nt
    n = nt - t0
    if u_end - u < n:
        n = u_end - u
    return b, h, t0, nt, n


def l2_prefetch(addr, nbytes):
    # bulk (TMA-engine) prefetch of a contiguous global range into L2
    llvm.inline_asm(None, [Int64(addr).ir_value(), Int32(nbytes).ir_value()],
                    "cp.async.bulk.prefetch.L2.global [$0], $1;", "l,r", has_side_effects=True)


def tree_sum_packed(pairs):
    # pairwise sum of (x, y) register pairs with packed fp32x2 adds, then x + y (depth log2(len) + 1)
    pairs = list(pairs)
    while len(pairs) > 1:
        hlf = len(pairs) // 2
        pairs = [cute.arch.add_packed_f32x2(pairs[i], pairs[i + hlf]) for i in range(hlf)]
    return pairs[0][0] + pairs[0][1]


def fmax3(a, b, c):
    return Float32(nvvm.fmax(Float32(a).ir_value(), Float32(b).ir_value(), c=Float32(c).ir_value()))


def tree_max(vals):
    vals = list(vals)
    while len(vals) > 1:
        nxt = []
        i = 0
        while i + 3 <= len(vals):
            nxt.append(fmax3(vals[i], vals[i + 1], vals[i + 2]))
            i += 3
        if len(vals) - i == 2:
            nxt.append(cute.arch.fmax(vals[i], vals[i + 1]))
        elif len(vals) - i == 1:
            nxt.append(vals[i])
        vals = nxt
    return vals[0]


def softmax_probs(rS, rPf, n_s, sc, nb, emu, abl):
    # rPf[i] = 2^(rS[i] * sc + nb): FFMA2 then MUFU ex2 or FMA-pipe emulation for `emu` of every 8 pairs
    for i in range(n_s // 2):
        x0, x1 = cute.arch.fma_packed_f32x2((rS[2 * i], rS[2 * i + 1]), (sc, sc), (nb, nb))
        if abl & 1:
            p0, p1 = x0, x1
        elif (i % 8) < emu:
            p0, p1 = ex2_emu2(x0, x1)
        else:
            p0, p1 = exp2(x0), exp2(x1)
        rPf[2 * i] = p0
        rPf[2 * i + 1] = p1

arch = BaseDSL._get_dsl().get_arch_enum()
resource_arch = f"sm_{arch.major}{arch.minor}"

mma_modes = (0, 1, 2)
warp_threads = 32
wg_warps = 4
wg_threads = 128


class MuseSkDecode2:
    def __init__(self, num_ctas: int, num_kv_heads: int = 4, group: int = 8, q_len: int = 8, head_dim: int = 64,
                 page: int = 128, kv_stages: int = 0, max_batch: int = 512, regs=None,
                 p_log2_scale: int = 8, opt: int = 0, emu: int = 0, abl: int = 0,
                 s_stages: int = 2, p_stages: int = 2, pv_delay: int = 1, nw: int = 2, hsib: int = 0,
                 pf: int = 0, pfd: int = 6, l2p: int = 0, hp: int = 0, pair: int = 0, sumtree: int = 0,
                 **_ignored):
        # sumtree=1 (opt & 2): the tile's row sum of P is a pairwise packed-fp32x2 tree issued after the P hand-off,
        # not a 64-long dependent FADD chain ahead of the P store (fp32 sum reassociated: not bit-identical).
        # With 16 KV heads (8 sibling CTAs per page) use it with kv_stages=3 or 4: at the default 6 stages the
        # faster softmax lets the K/V loads run ahead and the call gets slower.
        self.sumtree = sumtree
        assert head_dim == 64 and page == 128 and group * q_len == 64
        self.G = num_ctas
        self.HKV = num_kv_heads
        self.HG = group
        self.QL = q_len
        self.PAGE = page
        self.kv_stages_req = kv_stages
        self.q_stages = 2
        self.max_batch = max_batch
        # nw softmax warpgroups (2 or 3) own tiles round-robin by CTA-global tile index; WG0 = MMA/TMA/alloc warps,
        # WG nw+1 = epilogue. regs = (WG0, softmax, epilogue) per thread; 128*r0 + nw*128*r1 + 128*r2 <= 64K.
        assert nw in (2, 3)
        self.nw = nw
        self.regs = tuple(regs) if regs is not None else ((56, 176, 104) if nw == 2 else (32, 120, 80))
        # setmaxnreg moves registers inside the launch allocation (threads x launch regs, launch regs = 64K / threads
        # rounded down to 8): exceeding it makes setmaxregister_increase wait forever.
        nthr = (2 + nw) * 128
        pool = (65536 // nthr // 8) * 8 * nthr
        assert 128 * self.regs[0] + nw * 128 * self.regs[1] + 128 * self.regs[2] <= pool, (self.regs, pool)
        self.p_log2_scale = p_log2_scale
        self.opt = opt    # 1: 3-input tree row max, 2: FFMA2 scale + split ex2 (emu of every 8 pairs on the FMA pipe)
        self.emu = emu
        self.abl = abl    # timing ablations (wrong results): 1 no ex2, 2 no softmax math, 4 no row max, 8 no MMAs, 16 sequential pages,
        #   32 TMA only (MMA warp just waits/releases K, V; softmax/epilogue idle)
        # MMA issue order: iteration i issues QK(i) then PV(i - pv_delay). pv_delay >= 2 decouples a softmax WG's next
        # S from its own current P (needs s_stages > pv_delay - 1 ... see notes); deadlock-free for
        # pv_delay <= min(s_stages + 1, p_stages).
        # O[w] rescale safety: WG w's P acquire for tile t must imply PV(t - nw) complete -> p_stages <= nw.
        assert 1 <= pv_delay <= min(s_stages + 1, p_stages) and s_stages in (2, 4) and 2 <= p_stages <= nw
        self.s_stages, self.p_stages, self.pv_delay = s_stages, p_stages, pv_delay
        self.threads_per_cta = (2 + nw) * wg_threads
        # hsib=1: CTA = (tile-range group, kv head); the HKV sibling CTAs of a group walk the same (request, token)
        # range in lockstep, so an NHD page's 4 heads (interleaved 64 B rows) are fetched from DRAM once and shared
        # through L2. Needs num_ctas % HKV == 0. Same math per (b, h): only the stream-K partition changes.
        self.hsib = hsib
        # pf (NHD pools): the TMA producers bulk-prefetch pages into L2 pfd tiles ahead, so DRAM sees contiguous
        # reads and the 64 B-row head TMA loads hit L2. 1: this sibling's contiguous quarter of the page (hsib=1),
        # 2: the whole page. A hint only (no effect on results).
        assert pf in (0, 1, 2) and (pf != 1 or hsib) and 1 <= pfd < 32
        self.pf, self.pfd = pf, pfd
        # l2p > 0: K/V TMA use our own descriptors (same dims/box/swizzle as cute's) with L2 promotion l2p - 1
        # (0 none, 1 64B, 2 128B, 3 256B): a 64 B NHD head row then pulls the whole 256 B token row into L2.
        assert 0 <= l2p <= 4
        self.l2p = l2p
        # hp=1 (TMA-only ablation, abl & 32, run with num_kv_heads=2): "head" = NHD head pair; one TMA box of
        # 128 B (2 heads' d) x TS tokens, SW128, 16 KB per stage -> 128 B row requests instead of 64 B.
        assert not hp or abl & 32
        self.hp = hp
        # pair=1 (NHD pools, head stride 64): a CTA owns a KV head pair (2p, 2p+1); its 2 sibling CTAs walk the same
        # pages (hsib). One TMA per page loads both heads' 128 B token rows (SW128, 16 KB): same request rate as HND.
        # QK of head i uses K-blocks 2i, 2i+1 of the K tile, PV uses N-slice i of the V tile. Tiles are ordered
        # (page, head-in-pair); with nw=2 and an even tile base, softmax WG i always owns head i of the pair.
        # Same math per (b, h) as pair=0.
        assert not pair or (hsib and nw == 2 and pv_delay == 2 and s_stages == 2 and p_stages == 2 and not pf
                            and not hp and num_kv_heads % 2 == 0 and num_ctas % (num_kv_heads // 2) == 0)
        self.pair = pair
        assert not hsib or pair or num_ctas % num_kv_heads == 0
        self.k_stages = self.v_stages = 0

    @staticmethod
    def gqa_pack(t_bshd: cute.Tensor, h_k: int):
        d, h_q, s_q, b = tuple(reversed(t_bshd.shape))[:4]
        stride_d, stride_h, stride_s, stride_b = tuple(reversed(t_bshd.stride))[:4]
        h_g = h_q // h_k
        gqa_shape = (b, (h_g, s_q), h_k, d)
        gqa_stride = (stride_b, (stride_h, stride_s), stride_h * h_g, stride_d)
        return cute.make_tensor(t_bshd.iterator, cute.make_layout(gqa_shape, stride=gqa_stride))

    @cute.jit
    def __call__(self, q: cute.Tensor, k_pool: cute.Tensor, v_pool: cute.Tensor, block_table: cute.Tensor,
                 seq_lens: cute.Tensor, o: cute.Tensor, ws_o: cute.Tensor, ws_ml: cute.Tensor, counters: cute.Tensor,
                 scale_s: Float32, scale_o: Float32, stream: cuda.CUstream):
        fp8 = q.element_type
        acc = Float32
        HKV = self.HKV
        TS = self.PAGE
        M = 64
        mma_tiler_qk = (M, TS, 64)
        mma_tiler_pv = (M, 64, TS)
        tiled_mma_qk = utils.sm100.make_trivial_tiled_mma(fp8, fp8, OperandMajorMode.K, OperandMajorMode.K, acc,
                                                          tcgen05.CtaGroup.ONE, (M, TS))
        tiled_mma_pv = utils.sm100.make_trivial_tiled_mma(fp8, fp8, OperandMajorMode.K, OperandMajorMode.MN, acc,
                                                          tcgen05.CtaGroup.ONE, (M, 64),
                                                          a_source=tcgen05.OperandSource.TMEM)

        # smem budget -> kv stages
        smem_cap = utils.get_smem_capacity_in_bytes(resource_arch)
        PR = 1 + self.pair
        fixed = PR * self.q_stages * 64 * 64 + 2 * self.nw * 2 * 64 * 4 + (self.max_batch + 1) * 4 + 16
        fixed += 8 * 2 * (self.q_stages + self.s_stages + self.p_stages + 1 + 2) + 64 + 4 * 1024
        nkv = (smem_cap - fixed) // (PR * 2 * 8192 + 32)
        kv_stages = self.kv_stages_req if self.kv_stages_req > 0 else nkv
        self.k_stages = self.v_stages = kv_stages

        mQ = self.gqa_pack(q, HKV)
        mQ = cute.make_tensor(mQ.iterator, cute.group_modes(cute.select(mQ.layout, (1, 3, 2, 0)), 2, 4))
        # ((hg, ql), d, (hkv, b))
        mK = cute.make_tensor(k_pool.iterator, cute.group_modes(cute.select(k_pool.layout, (2, 3, 1, 0)), 2, 4))
        # (tok, d, (hkv, page))
        mV = cute.make_tensor(v_pool.iterator, cute.group_modes(cute.select(v_pool.layout, (3, 2, 1, 0)), 2, 4))
        # (d, tok, (hkv, page))
        DK = 64
        if cutlass.const_expr(self.pair):
            # NHD head-pair views: (tok, 2 heads' d = 128, (pair, page)) and (128, tok, (pair, page))
            st = k_pool.layout.stride
            DK = 128
            mK = cute.make_tensor(k_pool.iterator, cute.make_layout(
                (TS, 128, (HKV // 2, k_pool.layout.shape[0])), stride=(st[2], 1, (2 * st[1], st[0]))))
            mV = cute.make_tensor(v_pool.iterator, cute.make_layout(
                (128, TS, (HKV // 2, v_pool.layout.shape[0])), stride=(1, st[2], (2 * st[1], st[0]))))

        sQ_layout = utils.sm100.make_smem_layout_a(tiled_mma_qk, mma_tiler_qk, fp8, PR * self.q_stages)
        sK_layout = utils.sm100.make_smem_layout_b(tiled_mma_qk, (M, TS, DK), fp8, kv_stages)
        sV_layout = utils.sm100.make_smem_layout_b(tiled_mma_pv, (M, DK, TS), fp8, kv_stages)

        op_ld = cpasync.CopyBulkTensorTileG2SOp()
        tiler_qk = ((self.HG, self.QL), TS, 64)
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
            op_ld, mQ, cute.select(sQ_layout, mma_modes), tiler_qk, tiled_mma_qk)
        tma_atom_k, tma_tensor_k = cute.nvgpu.make_tiled_tma_atom_B(
            op_ld, mK, cute.select(sK_layout, mma_modes), ((self.HG, self.QL), TS, DK), tiled_mma_qk)
        tma_atom_v, tma_tensor_v = cute.nvgpu.make_tiled_tma_atom_B(
            op_ld, mV, cute.select(sV_layout, mma_modes), ((self.HG, self.QL), DK, TS), tiled_mma_pv)

        # own K/V descriptors: TMA dims (d, tok, h, page) as in cute's (tma_gbasis), box (64, TS, 1, 1), SW64
        promo = TensorMapL2Promotion(self.l2p - 1 if self.l2p > 0 else 2)

        def kv_desc(pool):
            st = pool.layout.stride       # pool dims (page, h, tok, d), strides in elements (= bytes for fp8)
            if cutlass.const_expr(self.hp):
                return create_tensor_map_tiled(
                    pool.iterator.toint(), cutlass.Float8E4M3FN,
                    [128, TS, HKV, pool.layout.shape[0]], [st[2] // 16, 2 * st[1] // 16, st[0] // 16],
                    [128, TS, 1, 1], swizzle=TensorMapSwizzle.s128b, l2_promotion=promo)
            return create_tensor_map_tiled(
                pool.iterator.toint(), cutlass.Float8E4M3FN,
                [64, TS, HKV, pool.layout.shape[0]], [st[2] // 16, st[1] // 16, st[0] // 16], [64, TS, 1, 1],
                swizzle=TensorMapSwizzle.s64b, l2_promotion=promo)
        dK = kv_desc(k_pool)
        dV = kv_desc(v_pool)

        self.kernel(tiled_mma_qk, tiled_mma_pv, sQ_layout, sK_layout, sV_layout,
                    tma_atom_q, tma_tensor_q, tma_atom_k, tma_tensor_k, tma_atom_v, tma_tensor_v,
                    block_table, seq_lens, o, ws_o, ws_ml, counters, scale_s * log2_e, scale_o, k_pool, v_pool,
                    dK, dV,
                    ).launch(grid=[self.G, 1, 1], block=[self.threads_per_cta, 1, 1], cluster=[1, 1, 1],
                             stream=stream, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
               sQ_layout: cute.ComposedLayout, sK_layout: cute.ComposedLayout, sV_layout: cute.ComposedLayout,
               tma_atom_q: cute.CopyAtom, mQ: cute.Tensor, tma_atom_k: cute.CopyAtom, mK: cute.Tensor,
               tma_atom_v: cute.CopyAtom, mV: cute.Tensor,
               mBT: cute.Tensor, mSL: cute.Tensor, mO: cute.Tensor, mWO: cute.Tensor, mWML: cute.Tensor,
               mCnt: cute.Tensor, scale_log2: Float32, scale_o: Float32, k_raw: cute.Tensor, v_raw: cute.Tensor,
               dK: GridConstant[TensorMap], dV: GridConstant[TensorMap]):
        fp8 = cutlass.Float8E4M3FN
        acc = Float32
        HKV = self.HKV
        HG = self.HG
        QL = self.QL
        TS = self.PAGE
        M = 64
        q_stages = self.q_stages
        kv_stages = self.k_stages
        mma_regs, softmax_regs, epi_regs = self.regs
        p_shift = Float32(self.p_log2_scale)
        PR = 1 + self.pair          # heads per CTA segment
        NP = HKV // 2
        DK = 64 * PR
        KVB = TS * 64 * (2 if (self.hp or self.pair) else 1)    # bytes per K (V) stage
        pf_bytes = (TS * HKV * 64) // (HKV if self.pf == 1 else 1)     # one page of all heads = TS * HKV * 64 B
        dKp = dVp = None
        if cutlass.const_expr(self.l2p > 0 or self.hp):
            tmm = TensorMapManager(TensorMapUpdateMode.GMEM, 64)
            dKp = tmm.get_tensormap_ptr(dK.get_ptr(), cutlass.AddressSpace.generic)
            dVp = tmm.get_tensormap_ptr(dV.get_ptr(), cutlass.AddressSpace.generic)

        smem = cutlass.utils.SmemAllocator()
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(tidx // warp_threads)
        wgi = cute.arch.make_warp_uniform(tidx // wg_threads)
        wg_tidx = tidx % wg_threads
        bidx, _, _ = cute.arch.block_idx()
        G, _, _ = cute.arch.grid_dim()
        B = mSL.shape[0]

        mma_warp = 0
        tma_k_warp = 1
        tma_v_warp = 2
        alloc_warp = 3
        NW = self.nw
        epi_wg = NW + 1

        tmem_cols = 512
        tmem_ptr_sptr = smem.allocate_array(Int32)
        if warp == alloc_warp:
            cute.arch.alloc_tmem(tmem_cols, tmem_ptr_sptr)
            cute.arch.relinquish_tmem_alloc_permit()
        if warp == mma_warp:
            cpasync.prefetch_descriptor(tma_atom_q)
            cpasync.prefetch_descriptor(tma_atom_k)
            cpasync.prefetch_descriptor(tma_atom_v)

        # ---------------- pipelines
        cg = lambda t: CooperativeGroup(Agent.Thread, t)
        one = cg(1)
        wg_cg = cg(wg_threads)
        vmnk = cute.make_layout((1, 1, 1, 1))
        q_ptr = smem.allocate_array(cutlass.Int64, q_stages * 2)
        q_prod, q_cons = pipeline.PipelineTmaUmma.create(
            num_stages=q_stages, producer_group=one, consumer_group=one, tx_count=64 * 64 * PR,
            barrier_storage=q_ptr, cta_layout_vmnk=vmnk, defer_sync=True).make_participants()
        k_ptr = smem.allocate_array(cutlass.Int64, kv_stages * 2)
        k_prod, k_cons = pipeline.PipelineTmaUmma.create(
            num_stages=kv_stages // (1 + self.hp), producer_group=one, consumer_group=one, tx_count=KVB,
            barrier_storage=k_ptr, cta_layout_vmnk=vmnk, defer_sync=True).make_participants()
        v_ptr = smem.allocate_array(cutlass.Int64, kv_stages * 2)
        v_prod, v_cons = pipeline.PipelineTmaUmma.create(
            num_stages=kv_stages // (1 + self.hp), producer_group=one, consumer_group=one, tx_count=KVB,
            barrier_storage=v_ptr, cta_layout_vmnk=vmnk, defer_sync=True).make_participants()
        SST, PST, PVD = self.s_stages, self.p_stages, self.pv_delay
        s_ptr = smem.allocate_array(cutlass.Int64, SST * 2)
        s_prod, s_cons = pipeline.PipelineUmmaAsync.create(
            num_stages=SST, producer_group=one, consumer_group=wg_cg, barrier_storage=s_ptr,
            defer_sync=True).make_participants()
        p_ptr = smem.allocate_array(cutlass.Int64, PST * 2)
        p_prod, p_cons = pipeline.PipelineAsyncUmma.create(
            num_stages=PST, producer_group=wg_cg, consumer_group=one, barrier_storage=p_ptr,
            defer_sync=True).make_participants()
        o_ptr = smem.allocate_array(cutlass.Int64, 1 * 2)
        o_prod, o_cons = pipeline.PipelineUmmaAsync.create(
            num_stages=1, producer_group=one, consumer_group=wg_cg, barrier_storage=o_ptr,
            defer_sync=True).make_participants()
        st_ptr = smem.allocate_array(cutlass.Int64, 2 * 2)
        st_prod, st_cons = pipeline.PipelineAsync.create(
            num_stages=2, producer_group=cg(NW * wg_threads), consumer_group=wg_cg, barrier_storage=st_ptr,
            defer_sync=True).make_participants()
        epi_nbar = nbar(1, wg_threads)

        # ---------------- smem tensors
        sQ = smem.allocate_tensor(fp8, sQ_layout.outer, 1024, sQ_layout.inner)
        sK = smem.allocate_tensor(fp8, sK_layout.outer, 1024, sK_layout.inner)
        sV = smem.allocate_tensor(fp8, sV_layout.outer, 1024, sV_layout.inner)
        sStat = smem.allocate_tensor(acc, cute.make_layout((M, 2, NW, 2)), 16)  # (row, m|l, wg, stage)
        sCum = smem.allocate_tensor(Int32, cute.make_layout((self.max_batch + 1,)), 16)
        sFlag = smem.allocate_tensor(Int32, cute.make_layout((4,)), 16)

        thr_mma_qk = tiled_mma_qk.get_slice(0)
        thr_mma_pv = tiled_mma_pv.get_slice(0)

        # prefix of tile counts
        if warp == 5:
            carry = Int32(0)
            if lane == 0:
                sCum[0] = Int32(0)
            for ch in cutlass.range((B + 31) // 32):
                bb = ch * 32 + lane
                v = Int32(0)
                if bb < B:
                    v = ((mSL[bb] + TS - 1) // TS) * (1 if self.hsib else HKV)
                for sh in cutlass.range_constexpr(5):
                    t_ = cute.arch.shuffle_sync_up(v, 1 << sh)
                    if lane >= (1 << sh):
                        v = v + t_
                if bb < B:
                    sCum[bb + 1] = carry + v
                carry = carry + cute.arch.shuffle_sync(v, 31)
        cute.arch.mbarrier_init_fence()
        cute.arch.fence_view_async_shared()
        cute.arch.sync_threads()

        # ---------------- tmem tensors: O (2 x 64 cols), S (2 x 128), P (2 x 32)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Int32, 16, tmem_ptr_sptr)
        tmem = TmemBufferPool(tmem_ptr, tmem_cols)
        # O slots: nw=2 -> cols 0-63 / 64-127 (lanes 0-15); nw=3 -> (lane half, 64-col block) pairs in 128 cols
        tCtO = thr_mma_pv.make_fragment_C(tiled_mma_pv.partition_shape_C((M, 64, 2 if NW == 2 else 4)))
        tCtO = tmem.allocate_tensor(tCtO[None, 0, 0, None].layout, acc)          # (MMA, slots)
        tCtS = thr_mma_qk.make_fragment_C(tiled_mma_qk.partition_shape_C((M, TS, SST)))
        tCtS = tmem.allocate_tensor(tCtS[None, 0, 0, None].layout, acc)          # (MMA, 2)
        tAtP = tiled_mma_pv.make_fragment_A(tiled_mma_pv.partition_shape_A((M, TS, PST)))
        tAtP = tmem.allocate_tensor(tAtP.layout, fp8)                            # (MMA, 1, #K, 2)

        T = sCum[B]
        NG = G                    # stream-K groups
        grp = bidx
        hh = Int32(0)
        if cutlass.const_expr(self.pair):
            NG = G // NP
            grp = bidx // NP
            hh = bidx % NP
        elif cutlass.const_expr(self.hsib):
            NG = G // HKV
            grp = bidx // HKV
            hh = bidx % HKV
        u_begin = Int32((Int64(grp) * Int64(T)) // Int64(NG))
        u_end = Int32((Int64(grp + 1) * Int64(T)) // Int64(NG))
        u_stop = u_end            # consumers' loop bound (abl & 32: consumers idle)
        if cutlass.const_expr(self.abl & 32):
            u_stop = u_begin

        # ================================================================ TMA K (+Q)
        if warp == tma_k_warp:
            cute.arch.setmaxregister_decrease(mma_regs)
            gQ = cute.local_tile(mQ, tiler=((HG, QL), 64), coord=(None, 0, None))     # (((8,8),64), 1, (h,b))
            tAgQ = thr_mma_qk.partition_A(gQ)
            tQs, tQg = cpasync.tma_partition(tma_atom_q, 0, cute.make_layout(1),
                                             cute.group_modes(sQ, 0, 3), cute.group_modes(tAgQ, 0, 3))
            gK = cute.local_tile(mK, tiler=(TS, DK), coord=(None, 0, None))          # ((128,DK), 1, (h,page))
            tBgK = thr_mma_qk.partition_B(gK)
            tKs, tKg = cpasync.tma_partition(tma_atom_k, 0, cute.make_layout(1),
                                             cute.group_modes(sK, 0, 3), cute.group_modes(tBgK, 0, 3))
            if cutlass.const_expr(DBG):
                print("DBG2 tQs", tQs.layout, "tQg", tQg.layout)
                print("DBG2 tKs", tKs.layout, "tKg", tKg.layout)
            u = u_begin
            b = Int32(0)
            while u < u_end:
                b, h, t0, nt, n = seg_at2(sCum, u_end, HKV, self.hsib, hh, u, b)
                qh = q_prod.acquire_and_advance()
                for i in cutlass.range_constexpr(PR):
                    cute.copy(tma_atom_q, tQg[None, 0, (h * PR + i, b)], tQs[None, qh.index * PR + i],
                              tma_bar_ptr=qh.barrier)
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
                    if cutlass.const_expr(self.abl & 16):
                        page = b * nt + t0 + j
                    if cutlass.const_expr(self.pf):
                        jd = j + self.pfd
                        if jd < n:
                            src = pt_cur
                            if jd // 32 != j // 32:
                                src = pt_nxt
                            pgd = cute.arch.shuffle_sync(src, jd % 32)
                            if lane == 0:
                                l2_prefetch(Int64(k_raw.iterator.toint()) + Int64(pgd) * Int64(k_raw.layout.stride[0])
                                            + (Int64(hh) * Int64(pf_bytes) if self.pf == 1 else Int64(0)), pf_bytes)
                    kh = k_prod.acquire_and_advance()
                    if cutlass.const_expr(self.l2p > 0 or self.hp):
                        cute.copy(tma_atom_k, tKg[None, 0, (h, page)], tKs[None, kh.index * (1 + self.hp)], tma_bar_ptr=kh.barrier,
                                  tma_desc_ptr=dKp)
                    else:
                        cute.copy(tma_atom_k, tKg[None, 0, (h, page)], tKs[None, kh.index], tma_bar_ptr=kh.barrier)
                u = u + n
            k_prod.tail()

        # ================================================================ TMA V
        elif warp == tma_v_warp:
            cute.arch.setmaxregister_decrease(mma_regs)
            gV = cute.local_tile(mV, tiler=(DK, TS), coord=(0, None, None))          # ((DK,128), 1, (h,page))
            tBgV = thr_mma_pv.partition_B(gV)
            tVs, tVg = cpasync.tma_partition(tma_atom_v, 0, cute.make_layout(1),
                                             cute.group_modes(sV, 0, 3), cute.group_modes(tBgV, 0, 3))
            if cutlass.const_expr(DBG):
                print("DBG2 tVs", tVs.layout, "tVg", tVg.layout)
            u = u_begin
            b = Int32(0)
            while u < u_end:
                b, h, t0, nt, n = seg_at2(sCum, u_end, HKV, self.hsib, hh, u, b)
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
                    if cutlass.const_expr(self.abl & 16):
                        page = b * nt + t0 + j
                    if cutlass.const_expr(self.pf):
                        jd = j + self.pfd
                        if jd < n:
                            src = pt_cur
                            if jd // 32 != j // 32:
                                src = pt_nxt
                            pgd = cute.arch.shuffle_sync(src, jd % 32)
                            if lane == 0:
                                l2_prefetch(Int64(v_raw.iterator.toint()) + Int64(pgd) * Int64(v_raw.layout.stride[0])
                                            + (Int64(hh) * Int64(pf_bytes) if self.pf == 1 else Int64(0)), pf_bytes)
                    vh = v_prod.acquire_and_advance()
                    if cutlass.const_expr(self.l2p > 0 or self.hp):
                        cute.copy(tma_atom_v, tVg[None, 0, (h, page)], tVs[None, vh.index * (1 + self.hp)], tma_bar_ptr=vh.barrier,
                                  tma_desc_ptr=dVp)
                    else:
                        cute.copy(tma_atom_v, tVg[None, 0, (h, page)], tVs[None, vh.index], tma_bar_ptr=vh.barrier)
                u = u + n
            v_prod.tail()

        # ================================================================ MMA (QK and PV, one issuer)
        elif warp == mma_warp:
            cute.arch.setmaxregister_decrease(mma_regs)
            tAsQ = tiled_mma_qk.make_fragment_A(sQ)      # (MMA, 1, #K, q_stages)
            tBsK = tiled_mma_qk.make_fragment_B(sK)      # (MMA, 1, #K, kv_stages)
            tBsV = tiled_mma_pv.make_fragment_B(sV)      # (MMA, 1, #K, kv_stages)
            if cutlass.const_expr(DBG):
                print("DBG2 tAsQ", tAsQ.layout, "tBsK", tBsK.layout, "tBsV", tBsV.layout, "tAtP", tAtP.layout,
                      "tCtS", tCtS.layout, "tCtO", tCtO.layout)
            nk_qk = cute.size(tAsQ.shape[2])
            nk_pv = cute.size(tAtP.shape[2])
            u = u_begin
            b = Int32(0)
            gidx = Int32(0)
            if cutlass.const_expr(self.abl & 32):
                while u < u_end:
                    b, h, t0, nt, n = seg_at2(sCum, u_end, HKV, self.hsib, hh, u, b)
                    qh = q_cons.wait_and_advance()
                    for s in cutlass.range(n):
                        kh = k_cons.wait_and_advance()
                        kh.release()
                        vh = v_cons.wait_and_advance()
                        vh.release()
                    qh.release()
                    u = u + n
            if cutlass.const_expr(self.pair):
                while u < u_stop:
                    # pair: page jp -> QK(head 0), QK(head 1); then PV of page jp - 1 (tile delay 2) for heads 0, 1
                    b, h, t0, nt, n = seg_at2(sCum, u_end, HKV, self.hsib, hh, u, b)
                    qh = q_cons.wait_and_advance()
                    for jp in cutlass.range(n + 1):
                        if jp < n:
                            kh = k_cons.wait_and_advance()
                            for i in cutlass.range_constexpr(2):
                                sh = s_prod.acquire_and_advance()
                                for mk in cutlass.range_constexpr(nk_qk):
                                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, mk > 0)
                                    cute.gemm(tiled_mma_qk, tCtS[None, sh.index], tAsQ[None, 0, mk, qh.index * 2 + i],
                                              tBsK[None, 0, i * nk_qk + mk, kh.index], tCtS[None, sh.index])
                                sh.commit()
                            kh.release()
                            if jp == n - 1:
                                qh.release()
                        if jp >= 1:
                            j = jp - 1
                            if j == 0:
                                o_prod.acquire()
                            vh = v_cons.wait_and_advance()
                            acc_first = j >= 1
                            for i in cutlass.range_constexpr(2):
                                ph = p_cons.wait_and_advance()
                                for mk in cutlass.range_constexpr(nk_pv):
                                    if cutlass.const_expr(mk == 0):
                                        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, acc_first)
                                    else:
                                        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma_pv, tCtO[None, i], tAtP[None, 0, mk, ph.index],
                                              tBsV[None, i, mk, vh.index], tCtO[None, i])
                                ph.release()
                            vh.release()
                    if n > 0:
                        o_prod.commit()
                        o_prod.advance()
                    u = u + n
            while u < u_stop:
                b, h, t0, nt, n = seg_at2(sCum, u_end, HKV, self.hsib, hh, u, b)
                qh = q_cons.wait_and_advance()
                for s in cutlass.range(n + PVD):
                    if s < n:
                        sh = s_prod.acquire_and_advance()
                        kh = k_cons.wait_and_advance()
                        for mk in cutlass.range_constexpr(nk_qk if not (self.abl & 8) else 0):
                            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, mk > 0)
                            cute.gemm(tiled_mma_qk, tCtS[None, sh.index], tAsQ[None, 0, mk, qh.index],
                                      tBsK[None, 0, mk, kh.index], tCtS[None, sh.index])
                        sh.commit()
                        kh.release()
                        if s == n - 1:
                            qh.release()
                    if s >= PVD:
                        j = s - PVD
                        w = (gidx + j) % NW
                        if j == 0:
                            o_prod.acquire()
                        ph = p_cons.wait_and_advance()
                        vh = v_cons.wait_and_advance()
                        acc_first = j >= NW
                        for mk in cutlass.range_constexpr(nk_pv if not (self.abl & 8) else 0):
                            if cutlass.const_expr(mk == 0):
                                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, acc_first)
                            else:
                                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(tiled_mma_pv, tCtO[None, w], tAtP[None, 0, mk, ph.index],
                                      tBsV[None, 0, mk, vh.index], tCtO[None, w])
                        ph.release()
                        vh.release()
                if n > 0:
                    o_prod.commit()
                    o_prod.advance()
                gidx = gidx + n
                u = u + n
            o_prod.tail()

        elif warp == alloc_warp:
            cute.arch.setmaxregister_decrease(mma_regs)

        # ================================================================ softmax warpgroups
        elif wgi >= 1 and wgi <= NW:
            cute.arch.setmaxregister_increase(softmax_regs)
            w_me = wgi - 1
            if w_me >= 1:
                s_cons.advance()
                p_prod.advance()
            if w_me >= 2:
                s_cons.advance()
                p_prod.advance()
            ld_s = cute.make_copy_atom(tcgen05.Ld16x32bx2Op(tcgen05.Repetition(TS * 32 // 64)), acc)
            st_p = cute.make_copy_atom(tcgen05.St16x32bx2Op(tcgen05.Repetition(TS * 8 // 64)), fp8)
            ld_o = cute.make_copy_atom(tcgen05.Ld16x32bx2Op(tcgen05.Repetition(64 * 32 // 64)), acc)
            st_o = cute.make_copy_atom(tcgen05.St16x32bx2Op(tcgen05.Repetition(64 * 32 // 64)), acc)
            t_ld_s = tcgen05.make_tmem_copy(ld_s, tCtS[None, 0]).get_slice(wg_tidx)
            frg_tS = t_ld_s.partition_S(tCtS)                       # (CPY, #CPY, 2)
            frg_rS_shape = t_ld_s.partition_D(tCtS[None, 0]).shape
            n_s = cute.size(frg_rS_shape)
            cS = cute.make_identity_tensor((M, TS))
            frg_cS = t_ld_s.partition_D(thr_mma_qk.partition_C(cS))
            row, col0 = frg_cS[0]
            pp = row // HG
            t_st_p = tcgen05.make_tmem_copy(st_p, tAtP[None, None, None, 0]).get_slice(wg_tidx)
            frg_tP = t_st_p.partition_D(tAtP)                     # (CPY, #CPY_MMA, #CPY_M, #CPY_K, 2)
            frg_rP_shape = t_st_p.partition_S(tAtP).shape[:1]
            t_ld_o = tcgen05.make_tmem_copy(ld_o, tCtO[None, 0]).get_slice(wg_tidx)
            t_st_o = tcgen05.make_tmem_copy(st_o, tCtO[None, 0]).get_slice(wg_tidx)
            frg_tO_ld = t_ld_o.partition_S(tCtO)
            frg_tO_st = t_st_o.partition_D(tCtO)
            frg_rO_shape = t_ld_o.partition_D(tCtO[None, 0]).shape
            if cutlass.const_expr(DBG):
                print("DBG2 frg_tS", frg_tS.layout, "rS", frg_rS_shape, "frg_cS0", frg_cS[0], "frg_cS1", frg_cS[1],
                      "frg_tP", frg_tP.layout, "rP", frg_rP_shape, "frg_tO_ld", frg_tO_ld.layout, "rO", frg_rO_shape)

            u = u_begin
            b = Int32(0)
            gidx = Int32(0)
            while u < u_stop:
                b, h, t0, nt, n = seg_at2(sCum, u_end, HKV, self.hsib, hh, u, b)
                L = mSL[b]
                sth = st_prod.acquire_and_advance()
                m_run = -Float32.inf
                l_run = Float32(0)
                for s in cutlass.range((w_me + NW - gidx % NW) % NW, n * PR, NW):
                    shd = s_cons.wait_and_advance()
                    rS = cute.make_rmem_tensor(frg_rS_shape, acc)
                    cute.copy(ld_s, frg_tS[None, None, shd.index], rS)
                    cute.arch.fence_view_async_tmem_load()
                    shd.release()
                    tok0 = (t0 + s // PR) * TS
                    if tok0 + TS > L - QL + 1:
                        lim = L - QL + pp - tok0 - col0          # element i is masked iff i > lim
                        for i in cutlass.range_constexpr(n_s):
                            if i > lim:
                                rS[i] = -Float32.inf
                    if cutlass.const_expr(self.abl & 6):
                        mx = rS[0]
                    elif cutlass.const_expr(self.opt & 1):
                        mx = tree_max([rS[i] for i in range(n_s)])
                    else:
                        mx = rS[0]
                        for i in cutlass.range_constexpr(1, n_s):
                            mx = cute.arch.fmax(mx, rS[i])
                    mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, 16))
                    m_new = cute.arch.fmax(cute.arch.fmax(m_run, mx * scale_log2), Float32(min_f32))
                    corr = exp2(m_run - m_new)
                    # never on the WG's first tile of a segment: O[w] may still be read by the epilogue
                    rescale = (m_new > m_run) and (m_run >= Float32(min_f32))
                    ph = p_prod.acquire_and_advance()      # P stage free => previous PV into O[w_me] complete
                    if cutlass.const_expr(not (self.opt & 4)):
                        if cute.arch.vote_any_sync(rescale):
                            rO = cute.make_rmem_tensor(frg_rO_shape, acc)
                            cute.copy(ld_o, frg_tO_ld[None, None, w_me], rO)
                            cute.arch.fence_view_async_tmem_load()
                            rO.store(rO.load() * corr)
                            cute.copy(st_o, rO, frg_tO_st[None, None, w_me])
                    l_run = l_run * corr
                    cbias = m_new - p_shift
                    rP = cute.make_rmem_tensor(frg_rP_shape, fp8)
                    rPv = cute.composition(rP, cute.make_layout(frg_rS_shape))
                    if cutlass.const_expr(self.abl & 2):
                        rPv.store(rS.load().to(fp8))
                    elif cutlass.const_expr(self.opt & 2):
                        rPf = cute.make_rmem_tensor(frg_rS_shape, acc)
                        softmax_probs(rS, rPf, n_s, scale_log2, -cbias, self.emu, self.abl)
                        probs = rPf.load()
                        rPv.store(probs.to(fp8))
                        if cutlass.const_expr(not self.sumtree):
                            l_run = l_run + probs.reduce(cute.ReductionOp.ADD, Float32(0), 0)
                    else:
                        probs = exp2(rS.load() * scale_log2 - cbias)
                        rPv.store(probs.to(fp8))
                        ps = probs.reduce(cute.ReductionOp.ADD, Float32(0), 0)
                        l_run = l_run + ps
                    cute.copy(st_p, rP, frg_tP[None, 0, 0, 0, ph.index])
                    if cutlass.const_expr(self.opt & 4):     # rescale after the P store (lower register peak)
                        if cute.arch.vote_any_sync(rescale):
                            rO = cute.make_rmem_tensor(frg_rO_shape, acc)
                            cute.copy(ld_o, frg_tO_ld[None, None, w_me], rO)
                            cute.arch.fence_view_async_tmem_load()
                            rO.store(rO.load() * corr)
                            cute.copy(st_o, rO, frg_tO_st[None, None, w_me])
                    cute.arch.fence_view_async_tmem_store()
                    ph.commit()
                    if cutlass.const_expr(self.sumtree and (self.opt & 2) and not (self.abl & 2)):
                        l_run = l_run + tree_sum_packed([(rPf[2 * i], rPf[2 * i + 1]) for i in range(n_s // 2)])
                    for _k in cutlass.range_constexpr(NW - 1):
                        s_cons.advance()
                        p_prod.advance()
                    m_run = m_new
                l_run = l_run + cute.arch.shuffle_sync_bfly(l_run, 16)
                if col0 == 0:
                    sStat[row, 0, w_me, sth.index] = m_run
                    sStat[row, 1, w_me, sth.index] = l_run
                cute.arch.fence_view_async_shared()
                sth.commit()
                gidx = gidx + n * PR
                u = u + n

        # ================================================================ epilogue warpgroup
        elif wgi == epi_wg:
            cute.arch.setmaxregister_decrease(epi_regs)
            ld_o = cute.make_copy_atom(tcgen05.Ld16x32bx2Op(tcgen05.Repetition(64 * 32 // 64)), acc)
            t_ld_o = tcgen05.make_tmem_copy(ld_o, tCtO[None, 0]).get_slice(wg_tidx)
            frg_tO = t_ld_o.partition_S(tCtO)
            frg_rO_shape = t_ld_o.partition_D(tCtO[None, 0]).shape
            cO = cute.make_identity_tensor((M, 64))
            frg_cO = t_ld_o.partition_D(thr_mma_pv.partition_C(cO))
            row, d0 = frg_cO[0]
            n_o = cute.size(frg_rO_shape)
            g = row % HG
            pp = row // HG
            if cutlass.const_expr(DBG):
                print("DBG2 epi frg_tO", frg_tO.layout, "rO", frg_rO_shape, "cO0", frg_cO[0], "cO1", frg_cO[1])
            u = u_begin
            b = Int32(0)
            gidx = Int32(0)
            if cutlass.const_expr(self.pair):
                while u < u_stop:
                    # pair: WG i holds the whole partial of head 2*h + i over this segment (no cross-WG combine)
                    b, h, t0, nt, n = seg_at2(sCum, u_end, HKV, self.hsib, hh, u, b)
                    sth = st_cons.wait_and_advance()
                    oh = o_cons.wait_and_advance()
                    ib = sCum[b]
                    for i in cutlass.range_constexpr(2):
                        hd = h * 2 + i
                        mm = sStat[row, 0, i, sth.index]
                        ll = sStat[row, 1, i, sth.index]
                        rc = cute.make_rmem_tensor(frg_rO_shape, acc)
                        cute.copy(ld_o, frg_tO[None, None, i], rc)
                        cute.arch.fence_view_async_tmem_load()
                        if n == nt:
                            inv = Float32(0)
                            if ll > Float32(0):
                                inv = scale_o / ll
                            for e in cutlass.range_constexpr(n_o):
                                mO[b, pp, hd * HG + g, d0 + e] = (rc[e] * inv).to(BFloat16)
                        else:
                            slot = 4 * bidx + 2 * i
                            if u_begin < ib:
                                slot = slot + 1
                            for e in cutlass.range_constexpr(n_o):
                                mWO[slot, row, d0 + e] = rc[e]
                            if d0 == 0:
                                mWML[slot, 0, row] = mm
                                mWML[slot, 1, row] = ll
                            cute.arch.fence_acq_rel_gpu()
                            epi_nbar.arrive_and_wait()
                            if wg_tidx == 0:
                                sFlag[0] = cute.arch.atomic_add(mCnt.iterator + (b * HKV + hd), Int32(1), sem="acq_rel",
                                                                scope="gpu")
                            epi_nbar.arrive_and_wait()
                            old = sFlag[0]
                            c_first = Int32((Int64(ib + 1) * Int64(NG) - 1) // Int64(T))
                            c_last = Int32((Int64(ib + nt) * Int64(NG) - 1) // Int64(T))
                            nseg = c_last - c_first + 1
                            if T < NG:
                                nseg = Int32(0)
                                for ck in cutlass.range(c_first, c_last + 1):
                                    if Int32((Int64(ck + 1) * Int64(T)) // Int64(NG)) > Int32((Int64(ck) * Int64(T)) // Int64(NG)):
                                        nseg = nseg + 1
                            if old == nseg - 1:
                                cute.arch.fence_acq_rel_gpu()
                                Mx = -Float32.inf
                                den = Float32(0)
                                accv = cute.make_rmem_tensor(frg_rO_shape, acc)
                                accv.fill(Float32(0))
                                for ck in cutlass.range(c_first, c_last + 1):
                                    stk = Int32((Int64(ck) * Int64(T)) // Int64(NG))
                                    enk = Int32((Int64(ck + 1) * Int64(T)) // Int64(NG))
                                    if enk > stk:
                                        sk = 4 * (ck * NP + hh) + 2 * i
                                        if stk < ib:
                                            sk = sk + 1
                                        mk = mWML[sk, 0, row]
                                        lk = mWML[sk, 1, row]
                                        Mn = cute.arch.fmax(Mx, mk)
                                        a = exp2(Mx - Mn)
                                        bk = exp2(mk - Mn)
                                        for e in cutlass.range_constexpr(n_o):
                                            accv[e] = accv[e] * a + mWO[sk, row, d0 + e] * bk
                                        den = den * a + lk * bk
                                        Mx = Mn
                                inv = Float32(0)
                                if den > Float32(0):
                                    inv = scale_o / den
                                for e in cutlass.range_constexpr(n_o):
                                    mO[b, pp, hd * HG + g, d0 + e] = (accv[e] * inv).to(BFloat16)
                                if wg_tidx == 0:
                                    mCnt[b * HKV + hd] = Int32(0)
                            epi_nbar.arrive_and_wait()
                    oh.release()
                    sth.release()
                    u = u + n
            while u < u_stop:
                b, h, t0, nt, n = seg_at2(sCum, u_end, HKV, self.hsib, hh, u, b)
                gm = gidx % NW
                sth = st_cons.wait_and_advance()
                # WG k owns local tiles s >= (k - gidx) mod NW, step NW; combine the partials that have tiles
                mm = -Float32.inf
                for k in cutlass.range_constexpr(NW):
                    fk = (k + NW - gm) % NW
                    if fk < n:
                        mm = cute.arch.fmax(mm, sStat[row, 0, k, sth.index])
                oh = o_cons.wait_and_advance()
                rc = cute.make_rmem_tensor(frg_rO_shape, acc)
                rc.fill(Float32(0))
                ll = Float32(0)
                for k in cutlass.range_constexpr(NW):
                    fk = (k + NW - gm) % NW
                    if fk < n:
                        wk = exp2(sStat[row, 0, k, sth.index] - mm)
                        ll = ll + sStat[row, 1, k, sth.index] * wk
                        rk = cute.make_rmem_tensor(frg_rO_shape, acc)
                        cute.copy(ld_o, frg_tO[None, None, k], rk)
                        cute.arch.fence_view_async_tmem_load()
                        rc.store(rc.load() + rk.load() * wk)
                oh.release()
                sth.release()
                ib = sCum[b] + h * nt              # first unit of (b, h)
                if cutlass.const_expr(self.hsib):
                    ib = sCum[b]
                if n == nt:
                    inv = Float32(0)
                    if ll > Float32(0):
                        inv = scale_o / ll
                    for i in cutlass.range_constexpr(n_o):
                        mO[b, pp, h * HG + g, d0 + i] = (rc[i] * inv).to(BFloat16)
                else:
                    slot = 2 * bidx
                    if u_begin < ib:
                        slot = slot + 1
                    for i in cutlass.range_constexpr(n_o):
                        mWO[slot, row, d0 + i] = rc[i]
                    if d0 == 0:
                        mWML[slot, 0, row] = mm
                        mWML[slot, 1, row] = ll
                    cute.arch.fence_acq_rel_gpu()
                    epi_nbar.arrive_and_wait()
                    if wg_tidx == 0:
                        sFlag[0] = cute.arch.atomic_add(mCnt.iterator + (b * HKV + h), Int32(1), sem="acq_rel",
                                                        scope="gpu")
                    epi_nbar.arrive_and_wait()
                    old = sFlag[0]
                    c_first = Int32((Int64(ib + 1) * Int64(NG) - 1) // Int64(T))    # groups covering (b, h)
                    c_last = Int32((Int64(ib + nt) * Int64(NG) - 1) // Int64(T))
                    nseg = c_last - c_first + 1
                    if T < NG:
                        nseg = Int32(0)
                        for ck in cutlass.range(c_first, c_last + 1):
                            if Int32((Int64(ck + 1) * Int64(T)) // Int64(NG)) > Int32((Int64(ck) * Int64(T)) // Int64(NG)):
                                nseg = nseg + 1
                    if old == nseg - 1:
                        cute.arch.fence_acq_rel_gpu()
                        Mx = -Float32.inf
                        den = Float32(0)
                        accv = cute.make_rmem_tensor(frg_rO_shape, acc)
                        accv.fill(Float32(0))
                        for ck in cutlass.range(c_first, c_last + 1):
                            stk = Int32((Int64(ck) * Int64(T)) // Int64(NG))
                            enk = Int32((Int64(ck + 1) * Int64(T)) // Int64(NG))
                            if enk > stk:
                                sk = 2 * ck
                                if cutlass.const_expr(self.hsib):
                                    sk = 2 * (ck * HKV + hh)
                                if stk < ib:
                                    sk = sk + 1
                                mk = mWML[sk, 0, row]
                                lk = mWML[sk, 1, row]
                                Mn = cute.arch.fmax(Mx, mk)
                                a = exp2(Mx - Mn)
                                bk = exp2(mk - Mn)
                                for i in cutlass.range_constexpr(n_o):
                                    accv[i] = accv[i] * a + mWO[sk, row, d0 + i] * bk
                                den = den * a + lk * bk
                                Mx = Mn
                        inv = Float32(0)
                        if den > Float32(0):
                            inv = scale_o / den
                        for i in cutlass.range_constexpr(n_o):
                            mO[b, pp, h * HG + g, d0 + i] = (accv[i] * inv).to(BFloat16)
                        if wg_tidx == 0:
                            mCnt[b * HKV + h] = Int32(0)
                    epi_nbar.arrive_and_wait()
                gidx = gidx + n
                u = u + n

        # ---------------- teardown: free tmem once every role is done with it
        cute.arch.sync_threads()
        if warp == alloc_warp:
            cute.arch.dealloc_tmem(tmem_ptr, tmem_cols)
        return
