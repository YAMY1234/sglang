# SPDX-License-Identifier: Apache-2.0
"""QSA17 FSEL: STRAT5 S4 / MKB17 u_qsamk rung 1, the fused QSA select cluster (rig only, not served).

One cluster of C CTAs (C 16 or 24, non-portable) per 4-row verify group, 512 threads a CTA:
  1. FG (SRC "fg"): the served FG body (fold_score_fg, PV 3, HQ) with the group's keys dealt over the cluster's C CTAs
     (subtiles cta, cta + C, ...; SMAX = ceil(subtiles / C)). The epilogue stores the logits (as FG) and keeps each
     thread's 4 row scores in registers. SRC "lg" loads the scores from a captured logits buffer before the wait
     instead (the on-chip scores stand-in; real distributions), and stores them after the wait as FG does.
  2. Local cut per row (QSA15 MKS scorer rule): the CTA's max 12-bit bin, a WB-bin window under it, the bin of the
     (CPS + 1)-th key excluded -> cut bin b_s and <= CPS candidates.
  3. Exchange in the cluster: every CTA pushes its row-r slots (header (b_s, count), candidates (key, id), empties) with
     st.async + complete_tx into row r's selector CTA (rank C - 4 + r), SLOTS x 8 B a source (HOP1 MBT form).
  4. Selector: SBI's selection on the union U (12-bit and 8-bit narrows, <= 32-key warp rank, bitmap prefix); U is
     complete iff |U| >= kk and U's threshold bin >= every b_s (SBI / MKS rule). Complete rows get their ids written
     (ascending, -1 padded: the served block_topk output); incomplete rows set dbg bit 0 = 0 and keep the served
     fallback's ids (the rig launches the served top-k for them; in a served form the fallback kernel runs only then).
Selection semantics (qsa_topk_fast): the k largest int32(score) with negatives clamped to 0, ties to the higher block.
Stamps (int64 per site, TS_W): RET, scores in registers, pushes issued, entry, before the wait, smid per CTA; inbox
complete and ids written per row."""
from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass.cute.runtime import make_fake_stream

from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as TK
from sglang.srt.layers.attention.qsa import fold_score_fg as FG
from sglang.srt.layers.attention.qsa.fold_score import (
    BN, D, DESC_HI, I32, I64, RATIO, _x, add, b2i, ballot, bar, bf4, bsum8, clz, divf, fence_proxy_async, gtime, ld32,
    ld64, ldsv4, ldv2, ldv4, lds32, mbar_init, mbar_wait, mul, norm_apply, pk, rbf, relu, rope_e4, sel, shidx, smid,
    st32, st64, stf, stv2, sts32, t_alloc, t_commit, t_dealloc, t_fence_after, t_fence_before, t_ld16, t_relinquish,
    t_st16z, t_wait_st)

NT = 512
NG = NT // 128  # warpgroups (TMEM lane quarters x 4)
CPT = 1024 // NT
RSTEP = NT // 8
NF = FG.NF
SUB = FG.SUB
DSTR = FG.DSTR
WB = 128  # 12-bit bins of the local cut window
K = 512
WIDTH = 65536
# stamp slots (int64) of one site
TS_RET, TS_EPI, TS_PUSH, TS_ENT, TS_PRE, TS_SM = 0, 32, 64, 160, 192, 224
TS_INB, TS_IDS = 96, 128  # per row (selector)
TS_CON = 256  # consumer stub: 4 x 33 CTAs
TS_W = 512
SPL = 33


def smax_for(keys: int, c: int) -> int:
    return -(-(-(-keys // BN)) // c)


def _ncol(smax: int) -> int:
    n = 32
    while n < smax * DSTR:
        n *= 2
    return n


# ---------------------------------------------------------------- PTX helpers
def f2i(v):
    return _x("mov.b32 $0, $1;", "=r,f", [cutlass.Float32(v)], ("i32",))


def redux_max(v):
    return _x("redux.sync.max.s32 $0, $1, -1;", "=r,r", [I32(v)], ("i32",), True)


def sred_max(sa, v):
    _x("red.shared.max.s32 [$0], $1;", "r,r", [I32(sa), I32(v)])


def sred_add(sa, v):
    _x("red.shared.add.u32 [$0], $1;", "r,r", [I32(sa), I32(v)])


def lanelt():
    return _x("mov.u32 $0, %lanemask_lt;", "=r", [], ("i32",))


def ldsv2(sa):
    return _x("ld.shared.v2.b32 {$0, $1}, [$2];", "=r,=r,r", [I32(sa)], ("i32",) * 2, True)


def sts64(sa, lo, hi):
    _x("st.shared.v2.b32 [$0], {$1, $2};", "r,r,r", [I32(sa), I32(lo), I32(hi)])


def st_async_v2(sa, mbar, rank, lo, hi, p):
    """st.async of (lo, hi) to shared address `sa` of cluster CTA `rank`, completing 8 tx bytes on its mbarrier
    `mbar` (sa / mbar are this CTA's offsets; every CTA has the same layout)."""
    _x("{ .reg .pred q; .reg .b32 ra, rb; setp.ne.b32 q, $5, 0; mapa.shared::cluster.u32 ra, $0, $2; "
       "mapa.shared::cluster.u32 rb, $1, $2; "
       "@q st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [ra], {$3, $4}, [rb]; }",
       "r,r,r,r,r,r", [I32(sa), I32(mbar), I32(rank), I32(lo), I32(hi), b2i(p)])


def mbar_init_tx(mbar, nbytes):
    """mbarrier with one arrival, expecting `nbytes` of complete_tx (the arrival is this call's own)."""
    _x("{ .reg .b64 s; mbarrier.init.shared::cta.b64 [$0], 1; fence.mbarrier_init.release.cluster; "
       f"mbarrier.arrive.expect_tx.shared::cta.b64 s, [$0], {int(nbytes)}; }}", "r", [I32(mbar)])


def spin_until(t0, ns):
    """Spin on %globaltimer until t0 + ns (bounded by an iteration cap, no trap: a timer that stalls just ends it)."""
    _x("{ .reg .pred P; .reg .b64 t, d; .reg .b32 n; mov.b32 n, 0; LAB_S: mov.u64 t, %globaltimer; "
       "sub.s64 d, t, $0; setp.lt.s64 P, d, $1; @!P bra LAB_E; add.s32 n, n, 1; setp.lt.s32 P, n, 20000000; "
       "@P bra LAB_S; LAB_E: }", "l,l", [I64(t0), I64(ns)])


# ---------------------------------------------------------------- the fused select cluster
class Fsel(TK._Tk1Kernel):
    """FSEL build: c CTAs a cluster, smax key subtiles a CTA, slots words a (row, source), src 'fg' | 'lg'."""

    def __init__(self, *, c, smax, slots, src, nax=3, ts=False):
        super().__init__(width=WIDTH, key_stride=WIDTH, k=K, cluster=c, threads=NT, cap_per=1, pdl=True)
        assert 4 <= c <= 28 and src in ("fg", "lg") and 2 <= slots <= 4096 and smax <= 20, (c, src, slots, smax)
        self.c, self.smax, self.slots, self.src, self.nax, self.tsb = int(c), int(smax), int(slots), src, nax, ts
        self.nj = -(-self.smax // NG)  # score slots a thread (subtiles of its warpgroup)
        self.nwr = self.c * self.slots
        self.E = -(-self.nwr // NT)
        self.nb = WIDTH // 32
        self.wpt = self.nb // NT
        self.ncol = _ncol(self.smax)
        assert self.E <= 4, self.nwr

    def smem_bytes(self) -> int:
        fg = (self.smax * SUB + 2048 + 512 + 32 + 1024 + 128 * 3) if self.src == "fg" else 0
        cut = (4 * WB + 32) * 4 + 128
        inbox = self.nwr * 8 + 16 + 128
        big = 0 if self.src == "fg" else (4096 + 256 + self.nb) * 4 + 3 * 128  # FG: aliased onto the key tiles
        selb = (64 + NT + 32 + 16 + 16) * 4 + 5 * 128
        return fg + cut + inbox + big + selb + 1024

    @cute.jit
    def __call__(self, qk: cutlass.Int64, cs: cutlass.Int64, amap: cutlass.Int64, posp: cutlass.Int64,
                 cloc: cutlass.Int64, ring: cutlass.Int64, ropeb: cutlass.Int64, qwp: cutlass.Int64,
                 kwp: cutlass.Int64, glocs: cutlass.Int64, wlocs: cutlass.Int64, ckb: cutlass.Int64,
                 kc: cutlass.Int64, pt: cutlass.Int64, lenp: cutlass.Int64, outp: cutlass.Int64, srcp: cutlass.Int64,
                 idp: cutlass.Int64, dbgp: cutlass.Int64, tsp: cutlass.Int64, scale: cutlass.Float32,
                 qeps: cutlass.Float32, keps: cutlass.Float32, qk_sr: cutlass.Int32, pos_sr: cutlass.Int32,
                 pt_sr: cutlass.Int32, o_sr: cutlass.Int32, s_sr: cutlass.Int32, max_pages: cutlass.Int32,
                 min_scored: cutlass.Int32, n_tok: cutlass.Int32, n_grp: cutlass.Int32, stream: cuda.CUstream):
        self.kernel(qk, cs, amap, posp, cloc, ring, ropeb, qwp, kwp, glocs, wlocs, ckb, kc, pt, lenp, outp, srcp,
                    idp, dbgp, tsp, scale, qeps, keps, qk_sr, pos_sr, pt_sr, o_sr, s_sr, max_pages, min_scored,
                    n_tok, n_grp).launch(grid=[self.c, n_tok // 4, 1], block=[NT, 1, 1], cluster=[self.c, 1, 1],
                                         smem=self.smem_bytes(), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, qk: cutlass.Int64, cs: cutlass.Int64, amap: cutlass.Int64, posp: cutlass.Int64,
               cloc: cutlass.Int64, ring: cutlass.Int64, ropeb: cutlass.Int64, qwp: cutlass.Int64,
               kwp: cutlass.Int64, glocs: cutlass.Int64, wlocs: cutlass.Int64, ckb: cutlass.Int64,
               kc: cutlass.Int64, pt: cutlass.Int64, lenp: cutlass.Int64, outp: cutlass.Int64, srcp: cutlass.Int64,
               idp: cutlass.Int64, dbgp: cutlass.Int64, tsp: cutlass.Int64, scale: cutlass.Float32,
               qeps: cutlass.Float32, keps: cutlass.Float32, qk_sr: cutlass.Int32, pos_sr: cutlass.Int32,
               pt_sr: cutlass.Int32, o_sr: cutlass.Int32, s_sr: cutlass.Int32, max_pages: cutlass.Int32,
               min_scored: cutlass.Int32, n_tok: cutlass.Int32, n_grp: cutlass.Int32):
        C: cutlass.Constexpr = self.c
        SMAX: cutlass.Constexpr = self.smax
        SL: cutlass.Constexpr = self.slots
        NJ: cutlass.Constexpr = self.nj
        NWR: cutlass.Constexpr = self.nwr
        E: cutlass.Constexpr = self.E
        NCOL: cutlass.Constexpr = self.ncol
        NAX: cutlass.Constexpr = self.nax
        TS: cutlass.Constexpr = self.tsb
        IS_FG: cutlass.Constexpr = self.src == "fg"
        tidx, _, _ = cute.arch.thread_idx()
        cta, g, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        wg = warp // 4
        if const_expr(TS):
            st64(tsp + I64(TS_ENT + cta) * 8, gtime(), tidx == 0)
            st64(tsp + I64(TS_SM + cta) * 8, I64(smid()), tidx == 0)
        cute.arch.griddepcontrol_launch_dependents()
        smem = cutlass.utils.SmemAllocator()
        sA = None
        if const_expr(IS_FG):
            sA = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((SMAX * SUB,)), byte_alignment=1024)
            sB = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=1024)
            sC = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((512,)), byte_alignment=128)
            sW = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=16)
        sH = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4 * WB + 32,)), byte_alignment=128)
        sI = smem.allocate_tensor(cutlass.Int64, cute.make_layout((NWR + 2,)), byte_alignment=128)

        def buf(n):
            return smem.allocate_tensor(cutlass.Int32, cute.make_layout((n,), stride=(1,)), byte_alignment=128)

        if const_expr(IS_FG):  # the selector's large buffers live in the key tiles, free once the MMA is done
            p32 = cute.recast_ptr(sA.iterator, dtype=cutlass.Int32)
            uh1 = cute.make_tensor(p32, cute.make_layout((4096,), stride=(1,)))
            uh2 = cute.make_tensor(p32 + 4096, cute.make_layout((256,), stride=(1,)))
            bmp = cute.make_tensor(p32 + 4096 + 256, cute.make_layout((self.nb,), stride=(1,)))
        else:
            uh1 = buf(4096)
            uh2 = buf(256)
            bmp = buf(self.nb)
        sub = buf(64)
        bpre = buf(NT)
        wsum = buf(32)
        stu = buf(16)
        sx = buf(16)
        aH = I32(sH.iterator.toint())  # [4][WB] window counts
        aM = aH + 4 * WB * 4  # [4] max bin
        aB = aM + 16  # [4] cut bin b_s
        aN = aB + 16  # [4] count
        aU = aN + 16  # [4] slot cursor
        bI = I32(sI.iterator.toint())  # inbox [C][SL] (selectors)
        ibar = bI + NWR * 8  # inbox mbarrier
        base = g * 4
        is_sel = cta >= C - 4
        srow = cta - (C - 4)  # selector's row
        # ------------------------------------------------ prologue (free: before the wait)
        for iz in cutlass.range(tidx, 4 * WB + 32, NT):
            sts32(aH + iz * 4, sel(iz >= 4 * WB, sel(iz < 4 * WB + 4, I32(-1), I32(0)), I32(0)))
        L = [ld32(lenp + I64(base + r) * 4, tidx >= 0) for r in range(4)]
        kk = I32(0)
        if is_sel:
            nrow = sel(srow == 0, L[0], sel(srow == 1, L[1], sel(srow == 2, L[2], L[3])))
            kk = cutlass.min(nrow, I32(K))
            if tidx == 0:
                stu[0] = I32(0)
                stu[1] = I32(0)
                stu[2] = kk
                stu[3] = I32(0)
                stu[4] = I32(cutlass.select_(kk == 0, 1, 0))
                stu[8] = I32(0)
                sx[0] = I32(0)
                sx[1] = I32(0)
                mbar_init_tx(ibar, NWR * 8)
        cute.arch.cluster_arrive_relaxed()  # pairs with the wait below: every inbox mbarrier exists before a push
        glen = L[3]
        nsub = (glen + BN - 1) // BN
        cnt = sel(nsub > cta, (nsub - cta + C - 1) // C, I32(0))  # subtiles cta, cta + C, ... below nsub
        score_on = (glen > min_scored) & (cnt > 0)
        kvr = cute.make_rmem_tensor(cute.make_layout((NJ * 4,), stride=(1,)), cutlass.Int32)
        colr = cute.make_rmem_tensor(cute.make_layout((NJ,), stride=(1,)), cutlass.Int32)
        for i in cutlass.range_constexpr(NJ * 4):
            kvr[i] = I32(-1)
        for jr in cutlass.range_constexpr(NJ):
            colr[jr] = ((cta + (jr * NG + wg) * C) * BN + 32 * (warp % 4) + lane)
        if const_expr(IS_FG):
            self._fg(qk, cs, amap, posp, cloc, ring, ropeb, qwp, kwp, glocs, wlocs, ckb, kc, pt, outp, tsp, scale,
                     qeps, keps, qk_sr, pos_sr, pt_sr, o_sr, max_pages, n_tok, n_grp, sA, sB, sC, sW, tidx, cta,
                     warp, lane, wg, base, L, glen, cnt, score_on, kvr)
        else:
            raw = []
            for jr in cutlass.range_constexpr(NJ):
                on = (jr * NG + wg) < cnt
                for r in cutlass.range_constexpr(4):
                    raw.append(ld32(srcp + (I64(r) * I64(s_sr) + I64(colr[jr])) * 4, on & (colr[jr] < L[r])))
            bar()
            cute.arch.cluster_wait()
            if const_expr(TS):
                st64(tsp + I64(TS_PRE + cta) * 8, gtime(), tidx == 0)
            cute.arch.griddepcontrol_wait()
            if const_expr(TS):
                st64(tsp + I64(TS_RET + cta) * 8, gtime(), tidx == 0)
            for jr in cutlass.range_constexpr(NJ):
                on = (jr * NG + wg) < cnt
                for r in cutlass.range_constexpr(4):
                    ok = on & (colr[jr] < L[r])
                    st32(outp + (I64(base + r) * I64(o_sr) + I64(colr[jr])) * 4, raw[jr * 4 + r], ok)
                    kvr[jr * 4 + r] = sel(ok, cutlass.max(raw[jr * 4 + r], I32(0)), I32(-1))
        if const_expr(TS):
            st64(tsp + I64(TS_EPI + cta) * 8, gtime(), tidx == 0)
        if is_sel:  # (FG: the keys' tiles are free now; ordered before use by the cut's barriers)
            for b in cutlass.range_constexpr(4096 // NT):
                uh1[tidx + b * NT] = I32(0)
            if tidx < 256:
                uh2[tidx] = I32(0)
            for b in cutlass.range_constexpr(self.nb // NT):
                bmp[tidx + b * NT] = I32(0)
        # ------------------------------------------------ local cut per row (MKS scorer rule)
        for r in cutlass.range_constexpr(4):
            m = I32(-1)
            for jr in cutlass.range_constexpr(NJ):
                m = cutlass.max(m, kvr[jr * 4 + r] >> 19)
            m = redux_max(m)
            if lane == 0:
                sred_max(aM + r * 4, m)
        bar()
        bms = [lds32(aM + r * 4) for r in range(4)]
        for jr in cutlass.range_constexpr(NJ):
            for r in cutlass.range_constexpr(4):
                v = kvr[jr * 4 + r]
                d = bms[r] - (v >> 19)
                if (v >= 0) & (d < WB):
                    sred_add(aH + (r * WB + d) * 4, I32(1))
        bar()
        if warp < 4:
            need = I32(SL)  # CPS + 1
            c4 = ldsv4(aH + (warp * WB + lane * 4) * 4)
            own = (c4[0] + c4[1]) + (c4[2] + c4[3])
            incl = own
            for dd in (1, 2, 4, 8, 16):
                incl = TK._tk1_scan_add(incl, dd)
            bm = lds32(aM + warp * 4)
            bal = ballot(incl >= need)
            if bal != 0:
                f = TK._tk1_popc((bal & (I32(0) - bal)) - 1)
                if lane == f:
                    run = incl - own
                    dst = I32(-1)
                    cnt1 = I32(0)
                    for j in cutlass.range_constexpr(4):
                        if dst < 0:
                            if run + c4[j] >= need:
                                dst = lane * 4 + j
                                cnt1 = run
                        run = run + c4[j]
                    sts32(aB + warp * 4, cutlass.max(bm - dst + 1, I32(0)))
                    sts32(aN + warp * 4, cnt1)
            else:
                if lane == 31:
                    sts32(aB + warp * 4, cutlass.max(bm - (WB - 1), I32(0)))
                    sts32(aN + warp * 4, incl)
        bar()
        # ------------------------------------------------ push: candidates, header, empties (SL x 8 B a row)
        for r in cutlass.range_constexpr(4):
            bs = lds32(aB + r * 4)
            for jr in cutlass.range_constexpr(NJ):
                v = kvr[jr * 4 + r]
                cand = (v >= 0) & ((v >> 19) >= bs)
                bl = ballot(cand)
                if bl != 0:
                    b0 = I32(0)
                    if lane == 0:
                        b0 = TK._tk1_atom_add(aU + r * 4, TK._tk1_popc(bl))
                    slot = TK._tk1_shfl_idx(b0, 0) + TK._tk1_popc(bl & lanelt())
                    st_async_v2(bI + (cta * SL + 1 + slot) * 8, ibar, I32(C - 4 + r), v, colr[jr], cand)
        if tidx < 4 * SL:
            r2 = tidx // SL
            j2 = tidx - r2 * SL
            cnt2 = lds32(aN + r2 * 4)
            hdr = (lds32(aB + r2 * 4) << 16) | cnt2
            st_async_v2(bI + (cta * SL + j2) * 8, ibar, C - 4 + r2, sel(j2 == 0, hdr, I32(-1)),
                        sel(j2 == 0, I32(0xFFFE), I32(0xFFFF)), (j2 == 0) | (j2 - 1 >= cnt2))
        if const_expr(TS):
            st64(tsp + I64(TS_PUSH + cta) * 8, gtime(), tidx == 0)
        cute.arch.cluster_arrive_relaxed()  # end pair: no CTA exits while pushes into a selector are in flight
        # ------------------------------------------------ selector: SBI's selection on U
        if is_sel:
            TK._bx_wait(ibar, I32(0))
            if const_expr(TS):
                st64(tsp + I64(TS_INB + srow) * 8, gtime(), tidx == 0)
            uv = cute.make_rmem_tensor(cute.make_layout((E,), stride=(1,)), cutlass.Int32)
            uid = cute.make_rmem_tensor(cute.make_layout((E,), stride=(1,)), cutlass.Int32)
            for e in cutlass.range_constexpr(E):
                uv[e] = I32(-1)
                uid[e] = I32(0)
                ww = tidx + e * NT
                if ww < NWR:
                    s_e = ww // SL
                    j_e = ww - s_e * SL
                    qq = ldsv2(bI + ww * 8)
                    if j_e == 0:
                        sred_max(TK._saddr(sx.iterator + 1), (qq[0] >> 16) & 0xFFFF)
                        sred_add(TK._saddr(sx.iterator), qq[0] & 0xFFFF)
                    else:
                        uv[e] = qq[0]
                        uid[e] = qq[1]
                        if qq[0] >= 0:
                            cute.arch.atomic_add(uh1.iterator + (qq[0] >> 19), I32(1), scope="cta")
            cute.arch.sync_threads()
            usz = sx[0]
            maxb = sx[1]
            row = base + srow
            complete = self._sel(idp, uh1, uh2, bmp, sub, bpre, wsum, stu, tidx, warp, lane, row, kk, uv, uid, usz,
                                 maxb)
            if complete == 1:
                for b in cutlass.range_constexpr(-(-K // NT)):
                    pslot = b * NT + tidx
                    if pslot < K:
                        st32(idp + (I64(row) * K + I64(pslot)) * 4, I32(-1), pslot >= kk)
            if const_expr(TS):
                cute.arch.sync_threads()
                st64(tsp + I64(TS_IDS + srow) * 8, gtime(), tidx == 0)
            st32(dbgp + I64(row) * 4, complete | (cutlass.min(usz, 0xFFF) << 4) | (maxb << 16),
                 (dbgp != 0) & (tidx == 0))
        cute.arch.cluster_wait()

    @cute.jit
    def _sel(self, idp, uh1, uh2, bmp, sub, bpre, wsum, stu, tidx, warp, lane, row, kk, v, vid, usz, maxb):
        """QSA15 `_mks_select` (SBI steps 5-7) with one selector CTA a row: returns complete (CTA-uniform)."""
        WPT: cutlass.Constexpr = self.wpt
        NB: cutlass.Constexpr = self.nb
        E: cutlass.Constexpr = self.E
        self._narrow(uh1, tidx, warp, lane, wsum, stu, 19, 12)
        p1 = stu[0]
        m1 = stu[1]
        complete = I32(0)
        if usz >= kk:
            if (p1 >> 19) >= maxb:
                complete = I32(1)
        vt = p1
        idt = I32(-1)
        if complete == 1:
            if stu[4] == 0:
                for e in cutlass.range_constexpr(E):
                    if v[e] >= 0:
                        if (v[e] & m1) == p1:
                            cute.arch.atomic_add(uh2.iterator + ((v[e] >> 11) & 255), I32(1), scope="cta")
                cute.arch.sync_threads()
                self._narrow(uh2, tidx, warp, lane, wsum, stu, 11, 8)
                p2 = stu[0]
                m2 = stu[1]
                vt = p2
                if stu[4] == 0:
                    for e in cutlass.range_constexpr(E):
                        if v[e] >= 0:
                            if (v[e] & m2) == p2:
                                sl = TK._tk1_atom_add(TK._saddr(stu.iterator + 8), 1)
                                if sl < 32:
                                    sub[2 * sl] = v[e]
                                    sub[2 * sl + 1] = vid[e]
                    cute.arch.sync_threads()
                    m = stu[8]
                    if m > 32:
                        complete = I32(0)
                    else:
                        if warp == 0:
                            rem2 = stu[2]
                            xv = I32(-1)
                            xi = I32(0)
                            if lane < m:
                                xv = sub[2 * lane]
                                xi = sub[2 * lane + 1]
                            cnt = I32(0)
                            for jj in cutlass.range(m):
                                yv = TK._tk1_shfl_idx(xv, jj)
                                yi = TK._tk1_shfl_idx(xi, jj)
                                if (yv > xv) | ((yv == xv) & (yi > xi)):
                                    cnt = cnt + 1
                            if lane < m:
                                if cnt == rem2 - 1:
                                    stu[10] = xv
                                    stu[11] = xi
                        cute.arch.sync_threads()
                        vt = stu[10]
                        idt = stu[11]
        if complete == 1:
            sel1 = cute.make_rmem_tensor(cute.make_layout((E,), stride=(1,)), cutlass.Int32)
            for e in cutlass.range_constexpr(E):
                sel1[e] = I32(0)
                if v[e] >= 0:
                    if (v[e] > vt) | ((v[e] == vt) & (vid[e] >= idt)):
                        sel1[e] = I32(1)
                if sel1[e] == 1:
                    cute.arch.atomic_add(bmp.iterator + (vid[e] >> 5), I32(1) << (vid[e] & 31), scope="cta")
            cute.arch.sync_threads()
            pc = I32(0)
            for w in cutlass.range_constexpr(WPT):
                pc = pc + TK._tk1_popc(bmp[tidx * WPT + w])
            bpre[tidx] = self._exclusive_scan(pc, warp, lane, wsum)
            cute.arch.sync_threads()
            for e in cutlass.range_constexpr(E):
                if sel1[e] == 1:
                    x = vid[e]
                    wd = x >> 5
                    t0 = wd // WPT
                    pos = bpre[t0]
                    for w in cutlass.range_constexpr(WPT):
                        if t0 * WPT + w < wd:
                            pos = pos + TK._tk1_popc(bmp[t0 * WPT + w])
                    pos = pos + TK._tk1_popc(bmp[wd] & ((I32(1) << (x & 31)) - 1))
                    st32(idp + (I64(row) * K + I64(pos)) * 4, x, pos >= 0)
        return complete

    @cute.jit
    def _fg(self, qk, cs, amap, posp, cloc, ring, ropeb, qwp, kwp, glocs, wlocs, ckb, kc, pt, outp, tsp, scale, qeps,
            keps, qk_sr, pos_sr, pt_sr, o_sr, max_pages, n_tok, n_grp, sA, sB, sC, sW, tidx, cta, warp, lane, wg,
            base, L, glen, cnt, score_on, kvr):
        """fold_score_fg._fg_kernel at PV 3 (patch scan after the wait, cos / sin after the wait), HQ, C = cluster;
        the epilogue keeps the row scores (kvr[jr * 4 + r], SBI keys) beside the served logits stores; ends with the
        cluster wait of the prologue pair before griddepcontrol.wait."""
        C: cutlass.Constexpr = self.c
        SMAX: cutlass.Constexpr = self.smax
        NJ: cutlass.Constexpr = self.nj
        NCOL: cutlass.Constexpr = self.ncol
        NAX: cutlass.Constexpr = self.nax
        TS: cutlass.Constexpr = self.tsb
        bA = I32(sA.iterator.toint())
        bB = I32(sB.iterator.toint())
        bC = I32(sC.iterator.toint())
        bW = I32(sW.iterator.toint())
        bM = bW + 8
        is_c = warp < 4
        is_q = (warp >= 4) & (warp < 8)
        side = cta == 0
        mk = tidx // 8
        qc = tidx % 8
        swz = (mk // 8) * 1024 + (mk % 8) * 128 + ((qc ^ (mk % 8)) * 16)
        # level 1
        wl = [ld32(wlocs + I64(base + j) * 4, (base + j) < n_grp) for j in range(4)]
        pids = []
        for j in cutlass.range_constexpr(SMAX):
            for i in cutlass.range_constexpr(CPT):
                col = (cta + j * C) * BN + mk + RSTEP * i
                pg = cutlass.min(col // 16, max_pages - 1)
                pids.append(ld32(pt + (I64(base + 3) * I64(pt_sr) + I64(pg)) * 4, col < max_pages * 16))
        gi = base + sel(is_c, warp, I32(0))
        slot = sel(lane < n_tok, ld64(cloc + I64(lane) * 8, is_c & (lane < n_tok)), I64(-1))
        lrs = [ld32(glocs + I64(gi * RATIO + r) * 4, is_c) for r in range(RATIO)]
        axc = ldv4(amap + I64((lane % 8) * 4) * 4, is_c & (lane < 16))
        kw = bf4(ldv2(kwp + I64(lane * 4) * 2, is_c))
        tq = base + sel(is_q, warp - 4, I32(0))
        posq = []
        for a in cutlass.range_constexpr(3):
            ax = a if a < NAX else 0
            posq.append(ld64(posp + (I64(ax) * I64(pos_sr) + I64(tq)) * 8, is_q))
        axq = ldv4(amap + I64((lane % 8) * 4) * 4, is_q & (lane < 16))
        qw = bf4(ldv2(qwp + I64(lane * 4) * 2, is_q))
        clq = ld64(cloc + I64(tq) * 8, is_q & side)
        fresh = L[0] - 2
        if score_on:
            if warp == 0:
                t_alloc(bW, NCOL)
        wlm = sel(warp == 0, wl[0], sel(warp == 1, wl[1], sel(warp == 2, wl[2], wl[3])))
        live_c = is_c & (wlm != 0)
        locs, match, rk = [], [], []
        for r in cutlass.range_constexpr(RATIO):
            hm = ballot(slot == I64(lrs[r]))
            match.append(sel(hm != 0, 31 - clz(hm), I32(-1)))
            locs.append(lrs[r])
        for r in cutlass.range_constexpr(RATIO):
            rk.append(ldv2(ring + (I64(locs[r]) * D + I64(lane * 4)) * 2, live_c & (match[r] < 0)))
        pas, pbs = [], []
        for a in cutlass.range_constexpr(3):
            ax = a if a < NAX else 0
            pas.append(ld64(posp + (I64(ax) * I64(pos_sr) + I64(match[0])) * 8, live_c & (match[0] >= 0)))
            pbs.append(ld64(ropeb + (I64(locs[0]) * 3 + a) * 8, live_c & (match[0] < 0)))
        qcc, qss = FG.rope_cs_ax(cs, axq, posq, lane, is_q & (lane < 16), False)
        for j in cutlass.range_constexpr(SMAX):
            if score_on & (cnt > j):
                for i in cutlass.range_constexpr(CPT):
                    col = (cta + j * C) * BN + mk + RSTEP * i
                    kv = col < glen
                    src = kc + I64(sel(kv, pids[CPT * j + i], I32(0))) * 2048 + I64(col % 16) * 128 + I64(qc * 16)
                    FG.cpa16(bA + j * SUB + i * RSTEP * 128 + swz, src, sel(kv, I32(16), I32(0)))
        pjA, dA, pjB, dB = I32(-1), I32(0), I32(-1), I32(0)
        fpid, fown, fdst, fcol, fmine, fsub = [], [], [], [], [], []
        for f in cutlass.range_constexpr(NF):
            col = fresh + f
            sf = col // BN
            rw = col % BN
            own = score_on & (col >= 0) & (col < glen) & ((sf % C) == cta)
            fpid.append(ld32(pt + (I64(base + 3) * I64(pt_sr) + I64(col // 16)) * 4, own))
            fown.append(own)
            fmine.append((rw % RSTEP) == mk)
            fsub.append(sf // C)
            fcol.append(col)
            fdst.append(bA + (sf // C) * SUB + (rw // RSTEP) * (RSTEP * 128) + swz)
        if score_on:
            if tidx == 0:
                mbar_init(bM)
        bar()
        need_c = live_c | side
        taddr = cute.arch.make_warp_uniform(lds32(bW))
        loff = (warp % 4) * (32 << 16)
        if score_on:
            if warp == 0:
                t_relinquish()
            for jr in cutlass.range_constexpr(NJ):
                jj = jr * NG + wg
                if jj < cnt:
                    t_st16z(taddr + loff + jj * DSTR)
            t_wait_st()
        cute.arch.cluster_wait()
        if const_expr(TS):
            st64(tsp + I64(TS_PRE + cta) * 8, gtime(), tidx == 0)
        cute.arch.griddepcontrol_wait()
        if const_expr(TS):
            st64(tsp + I64(TS_RET + cta) * 8, gtime(), tidx == 0)
        # after the wait
        if is_q:
            qrow = qk + I64(tq) * I64(qk_sr) * 2
            xws, xss = [], []
            for h in cutlass.range_constexpr(4):
                xws.append(ldv2(qrow + I64(h * D + lane * 4) * 2, score_on))
                xss.append(ldv4(qrow + I64(h * D + lane * 8) * 2, score_on & (lane < 16)))
            kr = ldv2(qrow + I64(4 * D + lane * 4) * 2, side)
            if score_on:
                qc2 = [rbf(x) for x in qcc]
                qs2 = [rbf(x) for x in qss]
                n0 = (warp - 4) * 4
                for h in cutlass.range_constexpr(4):
                    sq = bsum8(xss[h], lane)
                    yq = norm_apply(bf4(xws[h]), sq, qeps, qw)
                    wq = rope_e4(yq, qc2, qs2, lane)
                    n = n0 + h
                    off = (n // 8) * 1024 + (n % 8) * 128 + (((lane // 4) ^ (n % 8)) * 16) + (lane % 4) * 4
                    sts32(bB + off, wq)
                fence_proxy_async()
            if side:
                stv2(ring + (clq * D + I64(lane * 4)) * 2, kr[0], kr[1], tidx >= 0)
                for aq in cutlass.range_constexpr(3):
                    st64(ropeb + (clq * 3 + aq) * 8, posq[aq], lane == aq)
        if is_c:
            if live_c & need_c:
                inss = []
                for rr in cutlass.range_constexpr(RATIO):
                    mr = match[rr]
                    inss.append(ldv2(qk + (I64(cutlass.max(mr, I32(0))) * I64(qk_sr) + I64(4 * D + lane * 4)) * 2,
                                     mr >= 0))
                pz = [sel(match[0] >= 0, pas[a], pbs[a]) for a in range(3)]
                kcr, ksr = FG.rope_cs_ax(cs, axc, pz, lane, live_c & (lane < 16), False)
                rv = []
                for rr in cutlass.range_constexpr(RATIO):
                    mr = match[rr]
                    rv.append([sel(mr >= 0, inss[rr][0], rk[rr][0]), sel(mr >= 0, inss[rr][1], rk[rr][1])])
                kc2 = [rbf(x) for x in kcr]
                ks2 = [rbf(x) for x in ksr]
                acc = bf4(rv[0])
                for rr in cutlass.range_constexpr(1, RATIO):
                    fk = bf4(rv[rr])
                    acc = [add(acc[i], fk[i]) for i in range(4)]
                mf = [rbf(mul(acc[i], 0.25)) for i in range(4)]
                mw0, mw1 = pk(mf[0], mf[1]), pk(mf[2], mf[3])
                src2 = (lane * 2) % 32
                e = [shidx(mw0, src2), shidx(mw1, src2), shidx(mw0, src2 + 1), shidx(mw1, src2 + 1)]
                sk = bsum8(e, lane)
                yk = norm_apply(mf, sk, keps, kw)
                wk = rope_e4(yk, kc2, ks2, lane)
                sts32(bC + warp * 128 + lane * 4, wk)
                st32(ckb + I64(wlm) * D + I64(lane * 4), wk, side)
        if score_on:
            FG.cpa_wait_all()
            fence_proxy_async()
            t_fence_before()
            pmask = I32(0)
            for f2 in cutlass.range_constexpr(NF):
                phf = I64(fpid[f2]) * 16 + I64(fcol[f2] % 16)
                pjf = I32(-1)
                for q2 in cutlass.range_constexpr(4):
                    hitf = fown[f2] & (wl[q2] != 0) & (phf == I64(wl[q2])) & (pjf < 0)
                    pjf = sel(hitf, I32(q2), pjf)
                pmask = pmask | sel(pjf >= 0, I32(1) << fsub[f2], I32(0))
                tbf = (pjf >= 0) & fmine[f2] & (pjA >= 0)
                taf = (pjf >= 0) & fmine[f2] & (pjA < 0)
                pjB = sel(tbf, pjf, pjB)
                dB = sel(tbf, fdst[f2], dB)
                pjA = sel(taf, pjf, pjA)
                dA = sel(taf, fdst[f2], dA)
            bar()
            if pmask != 0:
                if pjA >= 0:
                    FG.stsv4(dA, ldsv4(bC + pjA * 128 + qc * 16))
                if pjB >= 0:
                    FG.stsv4(dB, ldsv4(bC + pjB * 128 + qc * 16))
                fence_proxy_async()
                bar()
            t_fence_after()
            bdesc = (I64((bB >> 4) & 0x3FFF)) | (I64(DESC_HI) << 32)
            adesc = (I64((bA >> 4) & 0x3FFF)) | (I64(DESC_HI) << 32)
            if tidx == 0:
                for j in cutlass.range_constexpr(SMAX):
                    if cnt > j:
                        FG.t_mma_ss(taddr + j * DSTR, adesc + j * (SUB // 16), bdesc)
                        FG.t_mma_ss(taddr + j * DSTR, adesc + j * (SUB // 16) + 4, bdesc + 4)
                t_commit(bM)
            mbar_wait(bM, I32(0))
            for jr in cutlass.range_constexpr(NJ):
                jj = jr * NG + wg
                if jj < cnt:
                    col = (cta + jj * C) * BN + 32 * (warp % 4) + lane
                    R = [relu(x) for x in t_ld16(taddr + loff + jj * DSTR)]
                    for r in cutlass.range_constexpr(4):
                        s = divf(add(add(R[4 * r], R[4 * r + 1]), add(R[4 * r + 2], R[4 * r + 3])), scale)
                        stf(outp + (I64(base + r) * I64(o_sr) + I64(col)) * 4, s, col < L[r])
                        kvr[jr * 4 + r] = sel(col < L[r], cutlass.max(f2i(s), I32(0)), I32(-1))
            t_fence_before()
            bar()
            if warp == 0:
                t_dealloc(taddr, NCOL)


_FS: dict = {}


def compiled(c, smax, slots, src, nax=3, ts=False):
    key = (c, smax, slots, src, nax, ts)
    fn = _FS.get(key)
    if fn is None:
        kern = Fsel(c=c, smax=smax, slots=slots, src=src, nax=nax, ts=ts)
        p, i, f = I64(1 << 20), I32(1), cutlass.Float32(1.0)
        fn = _FS[key] = cute.compile(kern, *([p] * 20), f, f, f, *([i] * 9), make_fake_stream(),
                                     options="--enable-tvm-ffi")
    return fn


def fsel(qk, positions, cos_sin_cache, axis_map, q_weight, cache_loc, key_state_buffer, rope_position_buffer, q_eps,
         group_locs, k_weight, write_locs, compressed_k_buffer, k_eps, k_cache, page_table, context_lens, logits,
         scale, min_scored_len, ids, dbg, c=16, smax=12, slots=64, ts=None):
    """FG arguments (fold_score_fg.fold_score's contract for the logits) + ids [rows, 512] int32 (complete rows
    written), dbg [rows] int32 (selector rows: bit 0 complete, bits 4-15 |U|, 16+ max b_s)."""
    if positions.dim() == 1:
        positions = positions.unsqueeze(0)
    fn = compiled(int(c), int(smax), int(slots), "fg", int(positions.shape[0]), ts is not None)
    fn(qk.data_ptr(), cos_sin_cache.data_ptr(), axis_map.data_ptr(), positions.data_ptr(), cache_loc.data_ptr(),
       key_state_buffer.data_ptr(), rope_position_buffer.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(),
       group_locs.data_ptr(), write_locs.data_ptr(), compressed_k_buffer.data_ptr(), k_cache.data_ptr(),
       page_table.data_ptr(), context_lens.data_ptr(), logits.data_ptr(), 0, ids.data_ptr(), dbg.data_ptr(),
       ts.data_ptr() if ts is not None else 0, float(scale), float(q_eps), float(k_eps),
       qk.stride(0), positions.stride(0), page_table.stride(0), logits.stride(0), 0, page_table.shape[1],
       int(min_scored_len), qk.shape[0], write_locs.shape[0], torch.cuda.current_stream(qk.device).cuda_stream)


def fsel_lg(src, lens, logits, ids, dbg, c=16, smax=12, slots=64, min_scored_len=512, ts=None):
    """SRC 'lg': scores from src [4, W] fp32 (captured logits) loaded before the wait; same cut / exchange / select."""
    fn = compiled(int(c), int(smax), int(slots), "lg", 3, ts is not None)
    z = 0
    fn(z, z, z, z, z, z, z, z, z, z, z, z, z, z, lens.data_ptr(), logits.data_ptr(), src.data_ptr(), ids.data_ptr(),
       dbg.data_ptr(), ts.data_ptr() if ts is not None else 0, 1.0, 1.0, 1.0, 0, 0, 0, logits.stride(0),
       src.stride(0), 0, int(min_scored_len), 4, 4, torch.cuda.current_stream(src.device).cuda_stream)


# ---------------------------------------------------------------- rig neighbours: head-start delay, consumer stub
@cute.kernel
def _dly_kernel(qk: cutlass.Int64, sink: cutlass.Int64, ns: cutlass.Int64, nq: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    cute.arch.griddepcontrol_wait()  # the previous site is done
    cute.arch.griddepcontrol_launch_dependents()  # the next kernel's CTAs start their pre-wait now
    t0 = gtime()
    acc = I32(0)
    for i in cutlass.range_constexpr(4):  # q rows of the producer GEMM (L2-hot in the server)
        acc = acc + ld32(qk + I64((tidx * 4 + i) * 32) * 4, (tidx * 4 + i) * 128 < nq)
    spin_until(t0, ns)
    st32(sink, acc, acc == 0x7FFF1234)


@cute.jit
def _dly_launch(qk: cutlass.Int64, sink: cutlass.Int64, ns: cutlass.Int64, nq: cutlass.Int32,
                stream: cuda.CUstream):
    _dly_kernel(qk, sink, ns, nq).launch(grid=(1, 1, 1), block=(32, 1, 1), smem=0, stream=stream, use_pdl=True)


@functools.lru_cache(maxsize=None)
def _dly_compiled(device_index: int):
    cutlass.cuda.initialize_cuda_context(device_index)
    return cute.compile(_dly_launch, I64(1 << 20), I64(1 << 20), I64(1), I32(1), make_fake_stream(),
                        options="--enable-tvm-ffi")


def delay(qk, sink, ns):
    """Head start: the next PDL kernel's wait returns ~ns after this kernel starts (it also reads qk into L2)."""
    _dly_compiled(qk.device.index)(qk.data_ptr(), sink.data_ptr(), int(ns), qk.numel() * qk.element_size(),
                                   torch.cuda.current_stream(qk.device).cuda_stream)


@cute.kernel
def _cons_kernel(ids: cutlass.Int64, ts: cutlass.Int64, sink: cutlass.Int64, TSB: cutlass.Constexpr[bool]):
    tidx, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    row = cta // SPL
    sp = cta - row * SPL
    cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(TSB):
        st64(ts + I64(TS_CON + cta) * 8, gtime(), tidx == 0)
    x = ld32(ids + (I64(row) * K + I64(sp) * 16 + I64(tidx)) * 4, tidx < 16)
    st32(sink, x, x == 0x7FFF1234)


@cute.jit
def _cons_launch(ids: cutlass.Int64, ts: cutlass.Int64, sink: cutlass.Int64, stream: cuda.CUstream,
                 TSB: cutlass.Constexpr[bool]):
    _cons_kernel(ids, ts, sink, TSB).launch(grid=(4 * SPL, 1, 1), block=(128, 1, 1), smem=0, stream=stream,
                                            use_pdl=True)


@functools.lru_cache(maxsize=None)
def _cons_compiled(device_index: int, ts: bool):
    cutlass.cuda.initialize_cuda_context(device_index)
    p = I64(1 << 20)
    return cute.compile(_cons_launch, p, p, p, make_fake_stream(), ts, options="--enable-tvm-ffi")


def consume(ids, sink, ts=None):
    """Verify split-K stand-in: 4 x 33 CTAs take their 16 block ids after griddepcontrol.wait (stamped)."""
    _cons_compiled(ids.device.index, ts is not None)(ids.data_ptr(), ts.data_ptr() if ts is not None else 0,
                                                     sink.data_ptr(), torch.cuda.current_stream(ids.device).cuda_stream)
