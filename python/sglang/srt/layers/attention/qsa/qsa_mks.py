# SPDX-License-Identifier: Apache-2.0
"""QSA18 MKS: FG's epilogue publishes each CTA's top candidates; an 8-CTA selector replaces SBI's front.

Verify sites with 4 rows on Rubin TEP (SGLANG_QSA18_MKS=1). FG (fold_score_fg, C 48 CTAs) cuts each row per CTA after
its epilogue (the 12-bit bin of the (SLOTS)-th largest key of the CTA is excluded, so at most SLOTS - 1 keys remain)
and publishes them as epoch-tagged 64-bit words: outbox[row][cta][0] = header (cut bin, count), [1 + i] = (key, block
id) or an empty marker. Every word is rewritten every call. The selector (one 8-CTA cluster a row, SBI's
`_SbiKernel` selection) polls the row's 48 x SLOTS words without a PDL wait and runs SBI's narrows on their union U.
U holds every key at or above the k-th iff |U| >= k and U's threshold bin >= every source's cut bin; otherwise the
served SBI fallback runs on the logits after griddepcontrol.wait. Same ids, order and -1 padding as SBI for any input.

Call counts (per layer, one int32 per FG CTA and per selector CTA, all starting at 1): each CTA reads its own at entry
and stores it + 1 (no atomics). FG CTAs tag their words with theirs; a selector CTA waits for words tagged with its
own. A layer's FG and selector run exactly once per call and the next call is a whole step later (every kernel in
between waits before it exits), so a stale word always carries count - 1. Every spin traps after 4M polls."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass.cute.runtime import from_dlpack

from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as TK
from sglang.kernels.ops.trtllm_cute.utils import make_ptr
from sglang.srt.layers.attention.qsa.fold_score import I32, I64, _x, b2i, ballot, bar, gtime, lds32, sel, st64, sts32

CS = 48  # FG CTAs a verify group (fold_score_fg.C_DEFAULT)
SLOTS = 40  # words a source: header + 39 candidates (mksrig2 M40: fallback 1 % / 3 % of cap3 calls)
WB = 128  # 12-bit bins of a source's window under its max bin
SX_WORDS = 4 * WB + 16 + 64  # FG smem for the cut: [4][WB] counts, max bin, cut bin, count, -, [16 warps][4] counts
ROWS = 4
DBG_STRIDE = 8  # rigs: int64 stamps a selector CTA (globaltimer gather/ids, clock64 gather..ids, h1 << 32 | rem)
DBG_H1 = True


def redux_add(v):
    return _x("redux.sync.add.s32 $0, $1, -1;", "=r,r", [I32(v)], ("i32",), True)


def redux_max(v):
    return _x("redux.sync.max.s32 $0, $1, -1;", "=r,r", [I32(v)], ("i32",), True)


def sred_max(sa, v):
    _x("red.shared.max.s32 [$0], $1;", "r,r", [I32(sa), I32(v)])


def sred_add(sa, v):
    _x("red.shared.add.u32 [$0], $1;", "r,r", [I32(sa), I32(v)])


def ldsv4(sa):
    return _x("ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", [I32(sa)], ("i32",) * 4, True)


def lanelt():
    return _x("mov.u32 $0, %lanemask_lt;", "=r", [], ("i32",))


def pack64(lo, hi):
    return _x("mov.b64 $0, {$1, $2};", "=l,r,r", [I32(lo), I32(hi)], ("i64",))


def f2i(v):
    return _x("mov.b32 $0, $1;", "=r,f", [cutlass.Float32(v)], ("i32",))


def clk():
    return _x("mov.u64 $0, %clock64;", "=l", [], ("i64",), True)


def ld_rel32(a):
    return _x("ld.relaxed.gpu.global.b32 $0, [$1];", "=r,l", [I64(a)], ("i32",), True)


def st_rel64(a, v, p):
    _x("{ .reg .pred q; setp.ne.b32 q, $2, 0; @q st.relaxed.gpu.global.b64 [$0], $1; }", "l,l,r",
       [I64(a), I64(v), b2i(p)])


def st_rel32(a, v, p):
    _x("{ .reg .pred q; setp.ne.b32 q, $2, 0; @q st.relaxed.gpu.global.b32 [$0], $1; }", "l,r,r",
       [I64(a), I32(v), b2i(p)])


def poll2(a0, a1, p0, p1, tag):
    """Spin until both 64-bit words (those whose predicate is set) carry `tag` in their top 16 bits (bounded: trap).
    Returns (lo0, hi0, lo1, hi1); an unpolled word reads as 0."""
    return _x("{ .reg .pred q0, q1, P, Q; .reg .b32 n, h0, h1, l0, l1, t0, t1; .reg .b64 w0, w1; "
              "setp.ne.b32 q0, $6, 0; setp.ne.b32 q1, $7, 0; mov.b32 n, 0; mov.b64 w0, 0; mov.b64 w1, 0; "
              "LAB_P: @q0 ld.relaxed.gpu.global.b64 w0, [$4]; @q1 ld.relaxed.gpu.global.b64 w1, [$5]; "
              "mov.b64 {l0, h0}, w0; mov.b64 {l1, h1}, w1; shr.u32 t0, h0, 16; shr.u32 t1, h1, 16; "
              "setp.eq.or.u32 P, t0, $8, !q0; setp.eq.or.u32 Q, t1, $8, !q1; and.pred P, P, Q; @P bra LAB_D; "
              "add.s32 n, n, 1; setp.lt.s32 P, n, 4000000; @P bra LAB_P; trap; "
              "LAB_D: mov.b32 $0, l0; mov.b32 $1, h0; mov.b32 $2, l1; mov.b32 $3, h1; }",
              "=r,=r,=r,=r,l,l,r,r,r", [I64(a0), I64(a1), b2i(p0), b2i(p1), I32(tag)], ("i32",) * 4, True)


# ---------------------------------------------------------------- FG side (called inside fold_score_fg._fg_kernel)
@cute.jit
def sx_init(b0: cutlass.Int32, tidx: cutlass.Int32, nt: cutlass.Constexpr[int]):
    """Before FG's wait: window counts, cut bins, counts and slot cursors 0; max bins -1."""
    for b in cutlass.range_constexpr(-(-SX_WORDS // nt)):
        iz = tidx + b * nt
        if iz < SX_WORDS:
            sts32(b0 + iz * 4, sel(iz >= 4 * WB, sel(iz < 4 * WB + 4, I32(-1), I32(0)), I32(0)))


@cute.jit
def cut_publish(b0: cutlass.Int32, kv: cute.Tensor, tidx: cutlass.Int32, warp: cutlass.Int32, lane: cutlass.Int32,
                ob: cutlass.Int64, cta: cutlass.Int32, base: cutlass.Int32, tag: cutlass.Int32, nsub: cutlass.Int32,
                nk: cutlass.Constexpr[int], ng: cutlass.Constexpr[int], slots: cutlass.Constexpr[int],
                cs: cutlass.Constexpr[int]):
    """Every thread of every FG CTA: cut each of the group's 4 rows over the CTA's keys and publish header + candidates
    + empty markers. kv[u * 4 + r]: int32 key (fp32 bits of the logit, >= 0) of FG's epilogue row 32 (warp % 4) + lane
    of subtile u * ng + warpgroup (FG's 4-key-group deal), -1 when absent; nsub: the CTA's subtiles (warp-uniform
    skip of the empty ones)."""
    cps = slots - 1
    cols = [(((u * ng + warp // 4) * 32 + (32 * (warp % 4) + lane) // 4) * cs + cta) * 4 + lane % 4
            for u in range(nk)]
    live = [(u * ng + warp // 4) < nsub for u in range(nk)]
    aH = b0
    aM = b0 + 4 * WB * 4
    aB = aM + 16
    aN = aB + 16
    aW = aN + 32  # [warp][row] candidate counts
    bar()
    for r in cutlass.range_constexpr(4):
        m = I32(-1)
        for u in cutlass.range_constexpr(nk):
            m = cutlass.max(m, kv[u * 4 + r] >> 19)
        m = redux_max(m)
        if lane == 0:
            sred_max(aM + r * 4, m)
    bar()
    bms = [lds32(aM + r * 4) for r in range(4)]
    for u in cutlass.range_constexpr(nk):
        if live[u]:
            for r in cutlass.range_constexpr(4):
                d = bms[r] - (kv[u * 4 + r] >> 19)
                if (kv[u * 4 + r] >= 0) & (d < WB):
                    sred_add(aH + (r * WB + d) * 4, I32(1))
    bar()
    if warp < 4:
        need = I32(cps + 1)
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
                cnt = I32(0)
                for j in cutlass.range_constexpr(4):
                    if dst < 0:
                        if run + c4[j] >= need:
                            dst = lane * 4 + j
                            cnt = run
                    run = run + c4[j]
                sts32(aB + warp * 4, cutlass.max(bm - dst + 1, I32(0)))
                sts32(aN + warp * 4, cnt)
        else:
            if lane == 31:
                sts32(aB + warp * 4, cutlass.max(bm - (WB - 1), I32(0)))
                sts32(aN + warp * 4, incl)
    bar()
    hi_t = tag << 16
    bcs = [lds32(aB + r * 4) for r in range(4)]
    # slots without atomics: per-warp counts, then each warp's offset = the counts of the warps before it
    for r in cutlass.range_constexpr(4):
        cw = I32(0)
        for u in cutlass.range_constexpr(nk):
            if live[u]:
                cw = cw + TK._tk1_popc(ballot((kv[u * 4 + r] >= 0) & ((kv[u * 4 + r] >> 19) >= bcs[r])))
        if lane == 0:
            sts32(aW + (warp * 4 + r) * 4, cw)
    bar()
    lt = lanelt()
    for r in cutlass.range_constexpr(4):
        pre = I32(0)
        if lane < warp:
            pre = lds32(aW + (lane * 4 + r) * 4)
        slot = redux_add(pre)
        for u in cutlass.range_constexpr(nk):
            if live[u]:
                v = kv[u * 4 + r]
                cand = (v >= 0) & ((v >> 19) >= bcs[r])
                bl = ballot(cand)
                a = ob + ((I64(base + r) * cs + I64(cta)) * slots + I64(1) + I64(slot + TK._tk1_popc(bl & lt))) * 8
                st_rel64(a, pack64(v, hi_t | (cols[u] & 0xFFFF)), cand)
                slot = slot + TK._tk1_popc(bl)
    if tidx < 4 * slots:
        r2 = tidx // slots
        j2 = tidx - r2 * slots
        cnt2 = lds32(aN + r2 * 4)
        a2 = ob + ((I64(base + r2) * cs + I64(cta)) * slots + I64(j2)) * 8
        hdr = pack64((lds32(aB + r2 * 4) << 16) | cnt2, hi_t | 0xFFFE)
        emp = pack64(I32(-1), hi_t | 0xFFFF)
        st_rel64(a2, sel(j2 == 0, hdr, emp), (j2 == 0) | (j2 - 1 >= cnt2))


# ---------------------------------------------------------------- selector (SBI's selection on the gathered U)
class MksSel(TK._SbiKernel):
    def __init__(self, *, width, key_stride, k, slots):
        super().__init__(width=width, key_stride=key_stride, k=k, cluster=8, pdl=True, stop=0, opt=0)
        self.slots = int(slots)
        self.nwr = CS * self.slots
        self.E = -(-self.nwr // self.threads)
        assert self.E <= 2 and self.threads == 1024 and k <= 4096 and width <= 65536, (self.nwr, k, width)

    def smem_bytes(self) -> int:
        return super().smem_bytes() + 16 * 4 + 64 * 4

    @cute.jit
    def __call__(self, keys_t: cute.Tensor, end_ptr: cute.Pointer, topk_ptr: cute.Pointer, rows: cutlass.Int32,
                 ob: cutlass.Int64, st: cutlass.Int64, dbg: cutlass.Int64, stream):
        mKeys = cute.make_tensor(keys_t.iterator, cute.make_layout((rows, self.width), stride=(self.key_stride, 1)))
        mEnd = cute.make_tensor(end_ptr, cute.make_layout((rows,), stride=(1,)))
        mTopk = cute.make_tensor(topk_ptr, cute.make_layout((rows, self.k), stride=(self.k, 1)))
        ld_keys = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), cutlass.Int32, num_bits_per_copy=32 * TK.KPT)
        self.kernel(mKeys, mEnd, mTopk, ld_keys, ob, st, dbg).launch(
            grid=[rows * self.C, 1, 1], block=[self.threads, 1, 1], cluster=[self.C, 1, 1], smem=self.smem_bytes(),
            stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self, mKeys, mEnd, mTopk, ld_keys: cute.CopyAtom, ob: cutlass.Int64, st: cutlass.Int64,
               dbg: cutlass.Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        rank = cute.arch.block_idx_in_cluster()
        C: cutlass.Constexpr = self.C
        nt: cutlass.Constexpr = self.threads
        k: cutlass.Constexpr = self.k
        NB: cutlass.Constexpr = self.nb
        E: cutlass.Constexpr = self.E
        SL: cutlass.Constexpr = self.slots
        NWR: cutlass.Constexpr = self.nwr
        smem = cutlass.utils.SmemAllocator()

        def buf(n):
            return smem.allocate_tensor(cutlass.Int32, cute.make_layout((n,), stride=(1,)), byte_alignment=128)

        hist = buf(TK._HIST)
        uh1 = buf(TK._HIST)
        merged0 = buf(TK._HIST)
        merged1 = buf(1 << TK._PASSES[1][1])
        uh2 = buf(256)
        merged2 = buf(1 << TK._PASSES[2][1])
        bmp = buf(NB)
        sub = buf(128)
        bpre = buf(nt)
        ex = buf(32)
        wsum = buf(32)
        wtot = buf(32 * self.groups)
        stu = buf(16)
        stf = buf(16)
        sx = buf(16)  # [0] |U|, [1] max cut bin

        row = bidx // C
        for b in cutlass.range_constexpr(-(-TK._HIST // nt)):
            if tidx + b * nt < TK._HIST:
                hist[tidx + b * nt] = cutlass.Int32(0)
                uh1[tidx + b * nt] = cutlass.Int32(0)
                merged0[tidx + b * nt] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-(1 << TK._PASSES[1][1]) // nt)):
            if tidx + b * nt < (1 << TK._PASSES[1][1]):
                merged1[tidx + b * nt] = cutlass.Int32(0)
        if tidx < 256:
            uh2[tidx] = cutlass.Int32(0)
            merged2[tidx] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-NB // nt)):
            if tidx + b * nt < NB:
                bmp[tidx + b * nt] = cutlass.Int32(0)
        n = mEnd[row]
        kk = cutlass.min(n, cutlass.Int32(k))
        epoch = ld_rel32(st + I64(CS + bidx) * 4)  # this CTA's call count (= the FG CTAs' tags)
        tag = epoch & 0xFFFF
        if tidx == 0:
            stu[0] = cutlass.Int32(0)
            stu[1] = cutlass.Int32(0)
            stu[2] = kk
            stu[3] = cutlass.Int32(0)
            stu[4] = cutlass.Int32(cutlass.select_(kk == 0, 1, 0))
            stu[5] = cutlass.Int32(0)
            stu[8] = cutlass.Int32(0)
            stf[0] = cutlass.Int32(0)
            stf[1] = cutlass.Int32(0)
            stf[2] = kk
            stf[3] = n
            stf[4] = cutlass.Int32(cutlass.select_(n <= k, 1, 0))
            sx[0] = cutlass.Int32(0)
            sx[1] = cutlass.Int32(0)
        cute.arch.cluster_arrive()
        cute.arch.griddepcontrol_launch_dependents()
        db = dbg + 64 + I64(bidx) * (DBG_STRIDE * 8)
        # 1. Gather U: words tidx and tidx + nt of the row's CS x SLOTS outbox (no PDL wait: Lamport tags).
        obr = ob + I64(row) * (NWR * 8)
        w1 = tidx + nt
        lim1: cutlass.Constexpr = NWR if E > 1 else 0
        q = poll2(obr + I64(tidx) * 8, obr + I64(w1) * 8, tidx < NWR, w1 < lim1, tag)
        cute.arch.cluster_wait()  # the start arrive's pair (the fallback's peers add into merged0-2)
        v = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), cutlass.Int32)
        vid = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), cutlass.Int32)
        own = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), cutlass.Int32)
        for e in cutlass.range_constexpr(2):
            v[e] = cutlass.Int32(-1)
            vid[e] = cutlass.Int32(0)
            own[e] = cutlass.Int32(0)
        for e in cutlass.range_constexpr(E):
            w = tidx + e * nt
            s_e = w // SL
            j_e = w - s_e * SL
            lo = q[2 * e]
            hi = q[2 * e + 1]
            own[e] = cutlass.Int32(cutlass.select_(s_e % C == rank, 1, 0))
            if w < NWR:
                if j_e == 0:
                    sred_max(TK._saddr(sx.iterator + 1), (lo >> 16) & 0xFFFF)
                    sred_add(TK._saddr(sx.iterator), lo & 0xFFFF)
                else:
                    v[e] = lo
                    vid[e] = hi & 0xFFFF
        cute.arch.sync_threads()
        st64(db, gtime(), (dbg != 0) & (tidx == 0))  # rigs only: gather done
        st64(db + 16, clk(), (dbg != 0) & (tidx == 0))
        st_rel32(st + I64(CS + bidx) * 4, epoch + 1, tidx == 0)  # every thread read it before the gather's sync
        usz = sx[0]
        maxb = sx[1]
        complete = self._mks_select(mTopk, uh1, uh2, bmp, sub, bpre, wsum, stu, tidx, warp, lane, rank, row, kk,
                                    v, vid, own, maxb, db, dbg)
        n4 = (n + (TK.KPT - 1)) // TK.KPT
        if complete == 0:
            cute.arch.griddepcontrol_wait()  # the logits are complete only when the FG grid is
            bufs = (hist, uh1, merged0, merged1, uh2, merged2, bmp, hist, hist, sub, bpre, ex, wsum, wtot, hist, stu,
                    stf, hist, hist, hist, hist)
            self._fallback(mKeys, mTopk, ld_keys, bufs, tidx, warp, lane, rank, row, n, n4)
        for b in cutlass.range_constexpr(-(-k // (C * nt))):
            pslot = (b * C + rank) * nt + tidx
            if pslot < k:
                if pslot >= kk:
                    mTopk[row, pslot] = cutlass.Int32(-1)
        st_rel32(dbg + I64(row) * 4, complete | (cutlass.min(usz, 0xFFF) << 4) | (maxb << 16),
                 (dbg != 0) & (tidx == 0) & (rank == 0))  # rigs only: complete, |U|, max cut bin
        st64(db + 8, gtime(), (dbg != 0) & (tidx == 0))  # rigs only: this CTA's ids written
        st64(db + 48, clk(), (dbg != 0) & (tidx == 0))
        cute.arch.griddepcontrol_wait()  # completion order: this grid ends after the FG grid

    @cute.jit
    def _mks_select(self, mTopk, uh1, uh2, bmp, sub, bpre, wsum, stu, tidx, warp, lane, rank, row, kk, v, vid, own,
                    maxb, db, dbg):
        """SBI's steps 5-7 (`_sbi_select`) on up to two U entries a thread; returns complete (CTA-uniform)."""
        nt: cutlass.Constexpr = self.threads
        NB: cutlass.Constexpr = self.nb
        WPT: cutlass.Constexpr = self.wpt
        E: cutlass.Constexpr = self.E
        # 5. narrow over the 2048 16-bit bins of the 128 12-bit bins from the highest cut bin up (no candidate lies above
        # maxb + 127; entries below maxb cannot hold an exact threshold). Not found: incomplete.
        b0 = maxb << 4
        for e in cutlass.range_constexpr(E):
            if v[e] >= 0:
                if (v[e] >> 15) >= b0:
                    cute.arch.atomic_add(uh1.iterator + ((v[e] >> 15) - b0), cutlass.Int32(1), scope="cta")
        cute.arch.sync_threads()
        wt = cute.arch.warp_reduction_sum(uh1[2047 - 2 * tidx] + uh1[2046 - 2 * tidx])  # thread t: 2 bins, descending
        if lane == 0:
            wsum[warp] = wt
        cute.arch.sync_threads()
        if warp == 0:
            need = stu[2]
            ws = wsum[lane]
            incl = ws
            for dd in (1, 2, 4, 8, 16):
                incl = TK._tk1_scan_add(incl, dd)
            bal = ballot((incl - ws < need) & (need <= incl))
            if bal != 0:
                wf = TK._tk1_popc((bal & (I32(0) - bal)) - 1)
                run = TK._tk1_shfl_idx(incl - ws, wf)
                d0 = 2047 - 2 * (32 * wf + lane)
                a0 = uh1[d0]
                a1 = uh1[d0 - 1]
                inc2 = a0 + a1
                for dd in (1, 2, 4, 8, 16):
                    inc2 = TK._tk1_scan_add(inc2, dd)
                r0 = run + inc2 - (a0 + a1)
                if (r0 < need) & (need <= r0 + a0 + a1):
                    d = d0
                    hb = a0
                    if need > r0 + a0:
                        d = d0 - 1
                        hb = a1
                        r0 = r0 + a0
                    stu[0] = (b0 + d) << 15
                    stu[1] = cutlass.Int32(0xFFFF << 15)
                    stu[2] = need - r0
                    stu[3] = hb
                    stu[4] = cutlass.Int32(cutlass.select_(hb == need - r0, 1, 0))
                    stu[5] = cutlass.Int32(1)
        cute.arch.sync_threads()
        p1 = stu[0]
        m1 = stu[1]
        st64(db + 24, clk(), (dbg != 0) & (tidx == 0))
        st64(db + 56, (I64(stu[3]) << 32) | I64(stu[2] + stu[4] * 65536 + stu[5] * 131072), (dbg != 0) & (tidx == 0))
        complete = stu[5]
        vt = p1
        idt = cutlass.Int32(-1)
        if complete == 1:
            if stu[4] == 0:
                h1 = stu[3]
                if h1 <= 64:
                    # 6. the threshold bin's h1 entries ranked in parallel, nt // 64 threads an entry
                    for e in cutlass.range_constexpr(E):
                        if v[e] >= 0:
                            if (v[e] & m1) == p1:
                                sl = TK._tk1_atom_add(TK._saddr(stu.iterator + 8), 1)
                                sub[2 * sl] = v[e]
                                sub[2 * sl + 1] = vid[e]
                    cute.arch.sync_threads()
                    P: cutlass.Constexpr = nt // 64
                    Q: cutlass.Constexpr = 64 // P
                    i = tidx // P
                    part = tidx % P
                    xv = cutlass.Int32(-1)
                    xi = cutlass.Int32(0)
                    c = cutlass.Int32(0)
                    if i < h1:
                        xv = sub[2 * i]
                        xi = sub[2 * i + 1]
                        for q in cutlass.range_constexpr(Q):
                            jj = part * Q + q
                            if jj < h1:
                                yv = sub[2 * jj]
                                yi = sub[2 * jj + 1]
                                if (yv > xv) | ((yv == xv) & (yi > xi)):
                                    c = c + 1
                    for mm in [P >> (t + 1) for t in range(P.bit_length() - 1)]:
                        c = c + cute.arch.shuffle_sync_bfly(c, offset=mm)
                    if (i < h1) & (part == 0):
                        if c == stu[2] - 1:
                            stu[10] = xv
                            stu[11] = xi
                    cute.arch.sync_threads()
                    vt = stu[10]
                    idt = stu[11]
                else:
                    for e in cutlass.range_constexpr(E):
                        if v[e] >= 0:
                            if (v[e] & m1) == p1:
                                cute.arch.atomic_add(uh2.iterator + ((v[e] >> 7) & 255), cutlass.Int32(1), scope="cta")
                    cute.arch.sync_threads()
                    self._narrow(uh2, tidx, warp, lane, wsum, stu, 7, 8)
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
                            complete = cutlass.Int32(0)
                        else:
                            if warp == 0:
                                rem2 = stu[2]
                                xv = cutlass.Int32(-1)
                                xi = cutlass.Int32(0)
                                if lane < m:
                                    xv = sub[2 * lane]
                                    xi = sub[2 * lane + 1]
                                cnt = cutlass.Int32(0)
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
        st64(db + 32, clk(), (dbg != 0) & (tidx == 0))
        if complete == 1:
            sel1 = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), cutlass.Int32)
            for e in cutlass.range_constexpr(2):
                sel1[e] = cutlass.Int32(0)
            for e in cutlass.range_constexpr(E):
                if v[e] >= 0:
                    if (v[e] > vt) | ((v[e] == vt) & (vid[e] >= idt)):
                        sel1[e] = cutlass.Int32(1)
                if sel1[e] == 1:
                    cute.arch.atomic_add(bmp.iterator + (vid[e] >> 5), cutlass.Int32(1) << (vid[e] & 31), scope="cta")
            cute.arch.sync_threads()
            pc = cutlass.Int32(0)
            for w in cutlass.range_constexpr(WPT):
                if tidx * WPT + w < NB:
                    pc = pc + TK._tk1_popc(bmp[tidx * WPT + w])
            bpre[tidx] = self._exclusive_scan(pc, warp, lane, wsum)
            cute.arch.sync_threads()
            st64(db + 40, clk(), (dbg != 0) & (tidx == 0))
            for e in cutlass.range_constexpr(E):
                if sel1[e] == 1:
                    if own[e] == 1:
                        x = vid[e]
                        wd = x >> 5
                        t0 = wd // WPT
                        pos = bpre[t0]
                        for w in cutlass.range_constexpr(WPT):
                            if t0 * WPT + w < wd:
                                pos = pos + TK._tk1_popc(bmp[t0 * WPT + w])
                        pos = pos + TK._tk1_popc(bmp[wd] & ((cutlass.Int32(1) << (x & 31)) - 1))
                        mTopk[row, pos] = x
        return complete


class State:
    """One layer's MKS state: outbox [4][CS][slots] u64 and int32 call counts starting at 1, one per FG CTA then one per
    selector CTA (each CTA reads and moves on only its own; a word's tag is the publishing call's count)."""

    def __init__(self, device, slots: int = SLOTS):
        self.slots = int(slots)
        self.ob = torch.zeros(ROWS * CS * self.slots, dtype=torch.int64, device=device)
        self.st = torch.ones(CS + ROWS * 8, dtype=torch.int32, device=device)


_SEL: dict = {}


def select(logits, lens, k: int, state: State, out=None, dbg=None):
    """[4, k] int32 block ids from FG's published candidates (the served SBI's ids for any input).
    dbg (rigs): int32 [16 + 4 * 32 * 8]: [row] = complete | |U| << 4 | max cut bin << 16; int64 at byte 64 + 16 CTA
    (+ 8): %globaltimer at gather done (ids written)."""
    rows, width = logits.shape
    assert rows == ROWS, rows
    n = lens if lens.dtype == torch.int32 else lens.to(torch.int32)
    if out is None:
        out = torch.empty(rows, k, dtype=torch.int32, device=logits.device)
    keys = logits.view(torch.int32)
    key = (width, logits.stride(0), k, state.slots)
    fn = _SEL.get(key)
    if fn is None:
        kern = MksSel(width=width, key_stride=logits.stride(0), k=k, slots=state.slots)
        gm = cute.AddressSpace.gmem
        fn = _SEL[key] = cute.compile(
            kern, from_dlpack(keys, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.Int32, n.data_ptr(), gm, assumed_align=4),
            make_ptr(cutlass.Int32, out.data_ptr(), gm, assumed_align=4), cutlass.Int32(rows),
            I64(0), I64(0), I64(0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi")
    fn(keys, n.data_ptr(), out.data_ptr(), rows, state.ob.data_ptr(), state.st.data_ptr(),
       dbg.data_ptr() if dbg is not None else 0)
    return out
