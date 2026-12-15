# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright NVIDIA CORPORATION, 2026
"""xk EXTEND, pair mode: two 16-token query chunks of one request per work item, SM100/103/107.

The extend mode of the bqv kernel (verify_attention.py) runs one softmax warp per SMSP over a
128-row chunk; on GB300 its softmax is the bottleneck and the tensor pipe idles about a third of
each tile (ncu). Here a work item is a pair of a request's consecutive chunks (2p, 2p + 1) and one
KV head: each 128-key K/V tile is loaded and dequantized once for 256 query rows, and two softmax
warpgroups (WG h serves chunk 2p + h) take turns with the tensor pipe. The MMA warp issues, per
tile g, PV0(g - 1), QK0(g), PV1(g - 1), QK1(g): one WG's softmax runs while the other's PV and
QK execute.

The per-row math is the bqv extend mode's, op for op: the same QK k-steps (BF16 Q, K widened
exactly to BF16, kind::f16), the same lazy max, E4M3 P and PV k-steps (kind::f8f6f4), the same
epilogue and merge. With one CTA the output, FP32 partials and LSEs equal the extend mode's bit
for bit; with many CTAs the flat split boundaries (and so the merged partials) differ.

16 warps, setmaxnreg 200 / 200 / 80 / 32 per warpgroup:
  - warps 0..3, 4..7: softmax of chunk 2p, 2p + 1 (one row per thread, TMEM lanes 0..127).
  - warps 8..11: K dequant; warp 12: V gate; 13 TMA K, 14 TMA V, 15 MMA.
TMEM: S0 [0, 128), S1 [128, 256), O0 [256, 384), O1 [384, 512). S is single-buffered per WG:
QK_h(g + 1) issues after PV_h(g), which reads P_h(g) from S_h's first 32 columns.
SMEM: Q of both chunks 2 x 32 KB (BF16, SW128 K-major: QK is an SS MMA), 2 x 32 KB FP8 ring
(K | V) and 2 x 32 KB BF16 K (192 KB).
An item's keys are its second chunk's (the plan orders a request's chunks by start); chunk 2p
sees at most one extra tile, fully past its causal limit, so its P there is exactly 0.
"""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import (
    BFloat16,
    Boolean,
    Float8E4M3FN,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    Uint64,
    const_expr,
)
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import CacheEvictionPriority, CopyG2ROp, CopyUniversalOp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.experimental.cuda import TensorMap

from . import _tcgen05 as tcgen05
from . import verify_attention as VA
from .verify_attention import (
    BAR_TMEM,
    DEQUANT_WARPS,
    HALF_BYTES,
    HEAD_DIM,
    HEADS,
    K_STAGES,
    MAX_ITEMS,
    MMA_WARP,
    NEG_BIG,
    NEG_INF,
    P_SHIFT,
    RESCALE_P,
    SEG_OVH,
    SLOT_BYTES,
    SLOT_F,
    TILE,
    TMA_K_WARP,
    TMA_V_WARP,
    WARPS,
    make_f8_idesc,
    mma_ts_f8f6f4,
    prefetch_l2,
)

CHUNK = VA.MAX_QT_EXTEND
PAIR_QT = 2 * CHUNK
HALF_ROWS = CHUNK * HEADS  # one chunk's rows = one WG's TMEM lanes
FP8_STAGES = 2  # Q takes the SMEM of X's other two ring stages
DEQUANT_WARP0 = 8
V_GATE_WARP = 12
# 4 x 32 x (200 + 200 + 80 + 32) = 65,536 registers. From SASS: at 192 the softmax spilled in
# its tile loop; the dequant warps use 72 registers, the V gate / TMA / MMA warps 30.
REG_SOFTMAX = 200
REG_DEQUANT = 80
REG_MISC = 32
TMEM_S = 0  # S_h at TMEM_S + h * TILE
TMEM_O = 2 * TILE  # O_h at TMEM_O + h * HEAD_DIM


class ErgoPairExtendKernel(VA.ErgoGlobalAttnKernel):
    def __init__(self, num_ctas: int, ld_red: bool, kv_heads: int):
        super().__init__(
            num_ctas, CHUNK, ld_red, kv_heads, multi=True, merge_rows=True, extend=True
        )
        # Work item = (chunk pair, KV head): the merge and the workspace see 32-token items.
        self.max_qt = PAIR_QT
        self.q_tokens = PAIR_QT
        self.q_rows = PAIR_QT * HEADS
        self.fp8_stages = FP8_STAGES
        self.qzero = False

    # seq_lens / block_table rows are per chunk; pair b is chunks 2b, 2b + 1.
    def _n_reqs(self, seq_lens):
        return seq_lens.shape[0] // 2

    def _req_len(self, seq_lens, b):
        return cutlass.max(seq_lens[2 * b], seq_lens[2 * b + 1])

    def _bt_row(self, b):
        return 2 * b

    @cute.kernel
    def main_kernel(
        self,
        k_tmap: cutlass.GridConstant[TensorMap],
        v_tmap: cutlass.GridConstant[TensorMap],
        q,
        block_table,
        seq_lens,
        workspace,
        scale_log2: Float32,
        s_page16: Int32,
        s_head16: Int32,
    ):
        thread_idx, _, _ = cute.arch.thread_idx()
        cta_idx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        alloc = cutlass.memory.SmemAllocator()
        sched, nseg, base_t, rem_t = self._schedule(
            alloc, seq_lens, thread_idx, cta_idx, warp, lane
        )

        tile_elems = TILE * HEAD_DIM
        ring = alloc.allocate_tensor(
            Float8E4M3FN,
            cute.make_layout((tile_elems, 2, FP8_STAGES)),
            byte_alignment=1024,
        )
        k_smem = alloc.allocate_tensor(
            BFloat16, cute.make_layout((tile_elems, K_STAGES)), byte_alignment=1024
        )
        q_smem = alloc.allocate_tensor(
            BFloat16, cute.make_layout((tile_elems, 2)), byte_alignment=1024
        )
        s_tmem_base = alloc.allocate_tensor(
            Int32, cute.make_layout(1), byte_alignment=8
        )
        S8 = FP8_STAGES
        fp8_k_full = alloc.allocate_array(Int64, S8, byte_alignment=8)
        fp8_k_empty = alloc.allocate_array(Int64, S8, byte_alignment=8)
        fp8_v_full = alloc.allocate_array(Int64, S8, byte_alignment=8)
        fp8_v_empty = alloc.allocate_array(Int64, S8, byte_alignment=8)
        v_ready = alloc.allocate_array(Int64, S8, byte_alignment=8)
        k_full = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
        k_empty = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
        # One per half (WG).
        q_full = alloc.allocate_array(Int64, 2, byte_alignment=8)
        s_full = alloc.allocate_array(Int64, 2, byte_alignment=8)
        p_lo = alloc.allocate_array(Int64, 2, byte_alignment=8)
        p_hi = alloc.allocate_array(Int64, 2, byte_alignment=8)
        o_done = alloc.allocate_array(Int64, 2, byte_alignment=8)
        o_read = alloc.allocate_array(Int64, 2, byte_alignment=8)

        if warp == Int32(TMA_V_WARP):
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(S8):
                    cute.arch.mbarrier_init(fp8_k_full + s, 1)
                    cute.arch.mbarrier_init(fp8_k_empty + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(fp8_v_full + s, 1)
                    cute.arch.mbarrier_init(fp8_v_empty + s, 1)
                    cute.arch.mbarrier_init(v_ready + s, 32)
                for s in cutlass.range_constexpr(K_STAGES):
                    cute.arch.mbarrier_init(k_full + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(k_empty + s, 1)
                for h in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(q_full + h, HALF_ROWS)
                    cute.arch.mbarrier_init(s_full + h, 1)
                    cute.arch.mbarrier_init(p_lo + h, HALF_ROWS)
                    cute.arch.mbarrier_init(p_hi + h, HALF_ROWS)
                    cute.arch.mbarrier_init(o_done + h, 1)
                    cute.arch.mbarrier_init(o_read + h, HALF_ROWS)
                cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        tmem_bar_threads = 32 * (2 * 4 + 1)
        k_mbars = (fp8_k_full, fp8_k_empty, k_full, k_empty)
        tma_args = (ring, block_table, seq_lens, sched, nseg, s_page16, s_head16)
        if warp == Int32(TMA_K_WARP):
            cute.arch.setmaxregister_decrease(REG_MISC)
            with cute.arch.elect_one():
                nvvm.prefetch(k_tmap.get_ptr().ir_value(), tensormap=True)
            self._tma_loop(k_tmap, *tma_args, k_mbars, 0)
        elif warp == Int32(TMA_V_WARP):
            cute.arch.setmaxregister_decrease(REG_MISC)
            with cute.arch.elect_one():
                nvvm.prefetch(v_tmap.get_ptr().ir_value(), tensormap=True)
            self._tma_loop(v_tmap, *tma_args, (fp8_v_full, fp8_v_empty), 1)
        elif warp == Int32(MMA_WARP):
            cute.arch.setmaxregister_decrease(REG_MISC)
            tcgen05.alloc(s_tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
            tcgen05.fence_before_thread_sync()
            cute.arch.barrier_arrive(
                barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads
            )
            mbars = (k_full, k_empty, v_ready, fp8_v_empty, q_full, s_full)
            mbars += (p_lo, p_hi, o_done, o_read)
            self._mma_loop(
                ring, k_smem, q_smem, s_tmem_base[0], seq_lens, sched, nseg, mbars
            )
        elif warp == Int32(V_GATE_WARP):
            cute.arch.setmaxregister_decrease(REG_MISC)
            self._v_gate_loop(
                ring, lane, seq_lens, sched, nseg, fp8_v_full, v_ready
            )
        elif warp >= Int32(DEQUANT_WARP0):
            cute.arch.setmaxregister_decrease(REG_DEQUANT)
            self._dequant_loop(
                ring,
                lane,
                seq_lens,
                sched,
                nseg,
                k_smem,
                warp - Int32(DEQUANT_WARP0),
                k_mbars,
            )
        else:
            cute.arch.setmaxregister_increase(REG_SOFTMAX)
            if thread_idx == Int32(0):
                self._write_meta(workspace, sched, nseg, seq_lens, cta_idx, base_t, rem_t)
            cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads)
            tcgen05.fence_after_thread_sync()
            h = warp // Int32(4)
            mbars = (q_full + h, s_full + h, p_lo + h, p_hi + h, o_done + h, o_read + h)
            self._softmax_half(
                workspace,
                s_tmem_base[0],
                q,
                q_smem,
                seq_lens,
                sched,
                nseg,
                cta_idx,
                h,
                warp - Int32(4) * h,
                lane,
                scale_log2,
                mbars,
            )
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _schedule(self, alloc, seq_lens, thread_idx, cta_idx, warp, lane):
        """The bqv V2 flat token-balanced split (as verify_attention.main_kernel, multi): CTAs
        without tiles exit; returns (sched, segments, base tiles, remainder)."""
        sc_pre = alloc.allocate_tensor(
            Int32, cute.make_layout(MAX_ITEMS), byte_alignment=16
        )
        sc_tiles = alloc.allocate_tensor(
            Int32, cute.make_layout(MAX_ITEMS), byte_alignment=16
        )
        sc_seg = alloc.allocate_tensor(
            Int32, cute.make_layout(MAX_ITEMS), byte_alignment=16
        )
        sc_warp = alloc.allocate_tensor(
            Int32, cute.make_layout(WARPS), byte_alignment=16
        )
        sc_g0 = alloc.allocate_tensor(
            Int32, cute.make_layout(MAX_ITEMS), byte_alignment=16
        )
        items = self._n_reqs(seq_lens) * self.kvh
        sl = Int32(0)
        if thread_idx < items:
            sl = self._req_len(seq_lens, thread_idx // self.kvh)
        tiles = (sl + TILE - 1) // TILE
        vt = tiles + cutlass.select_(tiles > Int32(0), Int32(SEG_OVH), Int32(0))
        inc, total = self._block_scan(vt, sc_warp, warp, lane)
        sc_pre[thread_idx] = inc - tiles
        sc_tiles[thread_idx] = tiles
        base_t = total // Int32(self.num_ctas)
        rem_t = total % Int32(self.num_ctas)
        lo = cta_idx * base_t + cutlass.min(cta_idx, rem_t)
        hi = lo + base_t + cutlass.select_(cta_idx < rem_t, Int32(1), Int32(0))
        if lo >= hi:
            nvvm.exit()
        pre = inc - tiles
        mine = (tiles > Int32(0)) & (pre < hi) & (pre + tiles > lo)
        here = cutlass.min(hi, pre + tiles) - cutlass.max(lo, pre)
        sel = cutlass.select_(mine, Int32(1) | (here << Int32(16)), Int32(0))
        rank, packed = self._block_scan(sel, sc_warp, warp, lane)
        nseg = packed & Int32(0xFFFF)
        ctiles = packed >> Int32(16)
        if mine:
            sc_seg[(rank & Int32(0xFFFF)) - 1] = thread_idx
            sc_g0[(rank & Int32(0xFFFF)) - 1] = (rank >> Int32(16)) - here
        if nseg == Int32(0):
            nvvm.exit()
        return (sc_pre, sc_tiles, sc_seg, lo, hi, total, sc_g0, ctiles), nseg, base_t, rem_t

    @cute.jit
    def _write_meta(self, workspace, sched, nseg, seq_lens, cta_idx, base_t, rem_t):
        """The merge's (first CTA, CTA count) of each item whose first tile this CTA holds."""
        sc_pre, sc_tiles = sched[0], sched[1]
        meta = self._meta(workspace)
        for sg in range(nseg):
            w, a, _, _, _ = self._seg(sched, sg, seq_lens)
            if a == Int32(0):
                last = self._cta_of(sc_pre[w] + sc_tiles[w] - 1, base_t, rem_t)
                meta[0, w] = cta_idx
                meta[1, w] = last - cta_idx + 1

    # --- MMA warp -------------------------------------------------------------

    @cute.jit
    def _mma_loop(self, ring, k_smem, q_smem, tbase, seq_lens, sched, nseg, mbars):
        k_full, k_empty, q_full, s_full = mbars[0], mbars[1], mbars[4], mbars[5]
        pv_mbars = (mbars[2], mbars[3], mbars[6], mbars[7], mbars[8], mbars[9])
        for sg in range(nseg):
            _, a, e, _, g0 = self._seg(sched, sg, seq_lens)
            for t in range(a, e):
                gi = g0 + (t - a)
                ks = gi % K_STAGES
                # The previous tile: this segment's, or the last of the previous segment.
                pf = t - 1 == a
                ps = sg
                if t == a:
                    if sg > Int32(0):
                        _, pa, pe, _, _ = self._seg(sched, sg - 1, seq_lens)
                        pf = pe - pa == Int32(1)
                        ps = sg - 1
                for h in cutlass.range_constexpr(2):
                    if gi > Int32(0):
                        self._issue_pv_h(ring, tbase, gi - 1, pf, ps, h, *pv_mbars)
                    if const_expr(h == 0):
                        cute.arch.mbarrier_wait(k_full + ks, (gi // K_STAGES) & 1)
                    if t == a:
                        cute.arch.mbarrier_wait(q_full + h, sg & 1)
                    tcgen05.fence_after_thread_sync()
                    self._issue_qk_h(q_smem, k_smem, tbase, ks, h, s_full)
                tcgen05.commit(k_empty + ks)
        _, la, le, _, _ = self._seg(sched, nseg - 1, seq_lens)
        for h in cutlass.range_constexpr(2):
            self._issue_pv_h(
                ring, tbase, sched[7] - 1, le - la == Int32(1), nseg - 1, h, *pv_mbars
            )
        # The warp that allocated TMEM frees it, once both WGs have loaded their last O.
        o_read = mbars[9]
        for h in cutlass.range_constexpr(2):
            cute.arch.mbarrier_wait(o_read + h, (nseg - 1) & 1)
        tcgen05.fence_after_thread_sync()
        tcgen05.dealloc()

    @cute.jit
    def _issue_qk_h(self, q_smem, k_smem, tbase, ks, h: cutlass.Constexpr, s_full):
        """S_h = Q_h K^T: both operands SW128 K-major in SMEM, the bqv k-step order."""
        idesc = tcgen05.make_bf16_idesc(
            TILE, TILE, transpose_A=False, transpose_B=False
        )
        k_stage = Int32(k_smem[None, ks].iterator.toint())
        q_stage = Int32(q_smem[None, h].iterator.toint())
        s_tmem = tbase + TMEM_S + h * TILE
        for d in cutlass.range_constexpr(2):
            k_desc = tcgen05.make_sdesc_128B_swizzle(0) | Uint64(
                ((k_stage + d * HALF_BYTES) >> 4) & 0x3FFF
            )
            q_desc = tcgen05.make_sdesc_128B_swizzle(0) | Uint64(
                ((q_stage + d * HALF_BYTES) >> 4) & 0x3FFF
            )
            for k in cutlass.range_constexpr(4):
                acc = Int32(1) if const_expr(d > 0 or k > 0) else Int32(0)
                tcgen05.mma_ss_f16(s_tmem, q_desc + 2 * k, k_desc + 2 * k, idesc, acc)
        tcgen05.commit(s_full + h)

    @cute.jit
    def _issue_pv_h(
        self,
        ring,
        tbase,
        i,
        first,
        seg,
        h: cutlass.Constexpr,
        v_ready,
        v_empty,
        p_lo,
        p_hi,
        o_done,
        o_read,
    ) -> None:
        """O_h += P_h (E4M3, TMEM) x V (E4M3 ring stage), as bqv's _issue_pv_f8; half 1's
        commit frees the V stage."""
        vs = i % FP8_STAGES
        cute.arch.mbarrier_wait(p_lo + h, i & 1)
        if const_expr(h == 0):
            cute.arch.mbarrier_wait(v_ready + vs, (i // FP8_STAGES) & 1)
        if first and seg > Int32(0):
            cute.arch.mbarrier_wait(o_read + h, (seg - 1) & 1)
        tcgen05.fence_after_thread_sync()
        idesc = make_f8_idesc(TILE, TILE, transpose_B=True)
        v_stage = Int32(ring[None, 1, vs].iterator.toint())
        v_desc = tcgen05.make_sdesc_128B_swizzle(0) | Uint64((v_stage >> 4) & 0x3FFF)
        p_tmem = tbase + TMEM_S + h * TILE
        o_tmem = tbase + TMEM_O + h * HEAD_DIM
        for k in cutlass.range_constexpr(2):
            acc = (
                Int32(1)
                if const_expr(k > 0)
                else cutlass.select_(first, Int32(0), Int32(1))
            )
            mma_ts_f8f6f4(o_tmem, p_tmem + 8 * k, v_desc + 256 * k, idesc, acc)
        cute.arch.mbarrier_wait(p_hi + h, i & 1)
        tcgen05.fence_after_thread_sync()
        for k in cutlass.range_constexpr(2, 4):
            mma_ts_f8f6f4(o_tmem, p_tmem + 8 * k, v_desc + 256 * k, idesc, Int32(1))
        if const_expr(h == 1):
            tcgen05.commit(v_empty + vs)
        tcgen05.commit(o_done + h)

    # --- Softmax warpgroups ---------------------------------------------------

    @cute.jit
    def _load_q_smem(self, q, w, h, r, q_dst, q_full) -> None:
        """Q row h * 128 + r of item w, bit-exact BF16, into the WG's SW128 K-major rows
        (16 B chunk c of a 64-dim half at chunk c ^ r % 8 of row r, as the dequant's K)."""
        g2r = cute.make_copy_atom(
            CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=256,
            l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
        )
        cp16 = cute.make_copy_atom(CopyUniversalOp(), Uint32, num_bits_per_copy=128)
        frag = cute.make_rmem_tensor(cute.make_layout((HEAD_DIM,)), BFloat16)
        src = self._q_row(q, w, h * Int32(HALF_ROWS) + r)
        cute.copy(g2r, cute.flat_divide(src, (16,)), cute.flat_divide(frag, (16,)))
        words = cute.recast_tensor(frag, Uint32)
        sw = r & Int32(7)
        for d in cutlass.range_constexpr(2):
            for c in cutlass.range_constexpr(8):
                cute.copy(
                    cp16,
                    cute.local_tile(words, (4,), (8 * d + c,)),
                    q_dst[None, sw ^ Int32(c), r, d],
                )
        # Generic-proxy writes read by the MMA (async proxy).
        cute.arch.fence_view_async_shared()
        cute.arch.mbarrier_arrive(q_full)

    @cute.jit
    def _update_max_h(
        self, tmax, tmem_lane0, o_tmem, first, i, valid_row, neg_max, row_sum, o_done
    ):
        """bqv's lazy online max (verify_attention._update_max) on this WG's O and o_done."""
        delta = Float32(0.0)
        shift = P_SHIFT
        need = (tmax > Float32(RESCALE_P)) | first
        if not valid_row:
            need = Boolean(False)
        if cute.arch.vote_any_sync(need):
            if first:
                m_new = cute.arch.fmax(tmax, Float32(NEG_BIG))
                delta = Float32(shift) - m_new
                neg_max = delta
            else:
                m_cur = -neg_max
                m_new = cute.arch.fmax(m_cur + tmax - Float32(shift), m_cur)
                delta = m_cur - m_new
                c_scale = cute.math.exp2(delta, fastmath=True)
                neg_max = -m_new
                row_sum = row_sum * c_scale
                # O holds PV_h(i - 1) once its commit lands; PV_h(i) needs this tile's P.
                cute.arch.mbarrier_wait(o_done, (i - 1) & 1)
                tcgen05.fence_after_thread_sync()
                for c in cutlass.range_constexpr(4):
                    o_col = o_tmem + 32 * c
                    o_vals = tcgen05.ld(tmem_lane0, o_col, "32x32b", 32)
                    tcgen05.wait_ld()
                    tcgen05.st(tmem_lane0, o_col, "32x32b", 32, o_vals * c_scale)
                tcgen05.wait_st()
        return delta, neg_max, row_sum

    @cute.jit
    def _softmax_half(
        self,
        workspace,
        tbase,
        q,
        q_smem,
        seq_lens,
        sched,
        nseg,
        cta_idx,
        h,
        wq,
        lane,
        scale_log2,
        mbars,
    ) -> None:
        """WG h: chunk 2p + h of every item, the bqv extend softmax per tile (its own causal
        limit), then the segment's partial rows 128 h .. 128 h + 127 of slot CTA + item."""
        q_full, s_full, p_lo, p_hi, o_done, o_read = mbars
        r = 32 * wq + lane
        tmem_lane0 = 32 * wq
        valid_row = r < Int32(HALF_ROWS)
        token = r // HEADS
        s_col = tbase + TMEM_S + h * TILE
        o_tmem = tbase + TMEM_O + h * HEAD_DIM
        q_dst = cute.make_tensor(
            cute.recast_ptr(q_smem[None, h].iterator, dtype=Uint32),
            cute.make_layout((4, 8, TILE, 2), stride=(1, 4, 32, 32 * TILE)),
        )
        orow = cute.make_rmem_tensor(cute.make_layout((HEAD_DIM,)), Float32)
        cp16 = cute.make_copy_atom(CopyUniversalOp(), Float32, num_bits_per_copy=128)

        for sg in range(1, nseg):
            wp, _, _, _, _ = self._seg(sched, sg, seq_lens)
            qa = self._q_row(q, wp, h * Int32(HALF_ROWS) + r).iterator.toint()
            prefetch_l2(qa)
            prefetch_l2(qa + Int64(HEAD_DIM))
        w0, _, _, _, _ = self._seg(sched, Int32(0), seq_lens)
        self._load_q_smem(q, w0, h, r, q_dst, q_full)

        s = cute.make_rmem_tensor(cute.make_layout((TILE,)), Float32)
        for sg in range(nseg):
            w, a, e, _, g0 = self._seg(sched, sg, seq_lens)
            seq_len = seq_lens[2 * (w // self.kvh) + h]
            neg_max = Float32(0.0)  # -(running max), log2 domain
            row_sum = Float32(0.0)
            new_from = seq_len - CHUNK
            row_lim = new_from + token  # causal: last key this row sees

            for tile in range(a, e):
                first = tile == a
                g = g0 + (tile - a)
                cute.arch.mbarrier_wait(s_full, g & 1)
                tcgen05.fence_after_thread_sync()
                tile_start = tile * TILE
                if const_expr(self.ld_red):
                    v0, m0 = tcgen05.ld_red_max(tmem_lane0, s_col, 64)
                    v1, m1 = tcgen05.ld_red_max(tmem_lane0, s_col + 64, 64)
                    tcgen05.wait_ld()
                    raw_max = cute.arch.fmax(m0, m1)
                else:
                    v0 = tcgen05.ld(tmem_lane0, s_col, "32x32b", 64)
                    v1 = tcgen05.ld(tmem_lane0, s_col + 64, "32x32b", 64)
                    tcgen05.wait_ld()
                    raw_max = Float32(NEG_INF)
                    for v in (v0, v1):
                        for k in cutlass.range_constexpr(64):
                            raw_max = cute.arch.fmax(raw_max, v[k])
                vs = [v0, v1]

                if tile_start + TILE > new_from:
                    tmax = Float32(NEG_INF)
                    for c in cutlass.range_constexpr(4):
                        for ee in cutlass.range_constexpr(0, 32, 2):
                            k = 32 * c + ee
                            x0, x1 = cute.arch.fma_packed_f32x2(
                                (vs[k // 64][k % 64], vs[k // 64][k % 64 + 1]),
                                (scale_log2, scale_log2),
                                (neg_max, neg_max),
                            )
                            x0 = cutlass.select_(
                                tile_start + k <= row_lim, x0, Float32(NEG_INF)
                            )
                            x1 = cutlass.select_(
                                tile_start + k + 1 <= row_lim, x1, Float32(NEG_INF)
                            )
                            s[k] = x0
                            s[k + 1] = x1
                            tmax = cute.arch.fmax(tmax, cute.arch.fmax(x0, x1))
                    delta, neg_max, row_sum = self._update_max_h(
                        tmax,
                        tmem_lane0,
                        o_tmem,
                        first,
                        g,
                        valid_row,
                        neg_max,
                        row_sum,
                        o_done,
                    )
                    for k in cutlass.range_constexpr(0, TILE, 2):
                        s[k], s[k + 1] = cute.arch.add_packed_f32x2(
                            (s[k], s[k + 1]), (delta, delta)
                        )
                    row_sum = self._exp_store_p(
                        lambda k: (s[k], s[k + 1]), tmem_lane0, s_col, row_sum, p_lo
                    )
                else:
                    _, neg_max, row_sum = self._update_max_h(
                        raw_max * scale_log2 + neg_max,
                        tmem_lane0,
                        o_tmem,
                        first,
                        g,
                        valid_row,
                        neg_max,
                        row_sum,
                        o_done,
                    )

                    def scaled(k, vs=vs, neg_max=neg_max):
                        v = vs[k // 64]
                        return cute.arch.fma_packed_f32x2(
                            (v[k % 64], v[k % 64 + 1]),
                            (scale_log2, scale_log2),
                            (neg_max, neg_max),
                        )

                    row_sum = self._exp_store_p(
                        scaled, tmem_lane0, s_col, row_sum, p_lo
                    )
                tcgen05.wait_st()
                tcgen05.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(p_hi)

            # QK_h of the segment's last tile has completed (its S was read): Q_h is free.
            if sg + 1 < nseg:
                wn, _, _, _, _ = self._seg(sched, sg + 1, seq_lens)
                self._load_q_smem(q, wn, h, r, q_dst, q_full)

            last = g0 + (e - a) - 1
            cute.arch.mbarrier_wait(o_done, last & 1)
            tcgen05.fence_after_thread_sync()
            inv_sum = cutlass.select_(
                row_sum > Float32(0.0), cute.arch.rcp_approx(row_sum), Float32(0.0)
            )
            ovs = [
                tcgen05.ld(tmem_lane0, o_tmem + 64 * c, "32x32b", 64) for c in range(2)
            ]
            tcgen05.wait_ld()
            tcgen05.fence_before_thread_sync()
            cute.arch.mbarrier_arrive(o_read)
            lse = cutlass.select_(
                row_sum > Float32(0.0),
                cute.math.log2(row_sum, fastmath=True) - neg_max,
                Float32(NEG_BIG),
            )
            for c in cutlass.range_constexpr(2):
                o_vals = ovs[c]
                for k in cutlass.range_constexpr(0, 64, 2):
                    orow[64 * c + k], orow[64 * c + k + 1] = cute.arch.mul_packed_f32x2(
                        (o_vals[k], o_vals[k + 1]), (inv_sum, inv_sum)
                    )
            row = h * Int32(HALF_ROWS) + r
            ws_row = cute.recast_ptr(workspace.iterator, dtype=Float32) + cute.assume(
                ((cta_idx + w) * Int32(self.q_rows) + row) * Int32(SLOT_F), divby=4
            )
            self._store_row(
                cute.make_tensor(ws_row, cute.make_layout(SLOT_F)),
                orow,
                lse,
                valid_row,
                cp16,
            )


# --- Public API ---------------------------------------------------------------


@cache
def _workspace(device: int, num_ctas: int) -> torch.Tensor:
    """FP32 partials + LSEs [slot, 256 rows, dim | lse] and the (first CTA, CTAs) table; the
    pair kernel's own (pair and X launches never run concurrently on a device)."""
    nbytes = (num_ctas + MAX_ITEMS) * PAIR_QT * HEADS * SLOT_BYTES + 2 * MAX_ITEMS * 4
    return torch.zeros(nbytes, dtype=torch.uint8, device=device)


@cache
def _compile(kv_heads: int, num_ctas: int, device: int):
    VA.assert_not_capturing("xk pair extend attention")
    width = HEADS * kv_heads * HEAD_DIM
    rows = make_fake_tensor(
        BFloat16, (cute.sym_int32(), width), (width, 1), assumed_align=32
    )
    chunks = cute.sym_int32()
    cache_bytes = make_fake_tensor(Uint8, (cute.sym_int64(),), (1,), assumed_align=32)
    _workspace(device, num_ctas)
    ld_red = torch.cuda.get_device_capability(device) >= (10, 3)
    return cute.compile(
        ErgoPairExtendKernel(num_ctas, ld_red, kv_heads),
        rows,
        cache_bytes,
        cache_bytes,
        make_fake_tensor(Int32, (chunks, cute.sym_int32()), (cute.sym_int64(), 1)),
        make_fake_tensor(Int32, (chunks,), (cute.sym_int64(),)),
        rows,
        make_fake_tensor(Uint8, (cute.sym_int32(),), (1,), assumed_align=16),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Float32(1.0),
        Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --ptxas-options=-O2",
    )
