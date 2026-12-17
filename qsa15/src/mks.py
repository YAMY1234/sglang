# SPDX-License-Identifier: Apache-2.0
"""QSA15 MKS: rung 1 of u_qsamk (fused FG scoring + block top-k select), the select stage measured from scores that
are already on chip. Rig only, not served.

Per verify site three kernels, all PDL:
  scorer  `_sc_kernel` (stands in for FG's epilogue): CS CTAs x 512 threads; 4-key groups dealt round robin over the
          CTAs (group g on CTA g % CS). Before griddepcontrol.wait it loads its keys' 4 row scores (the fused kernel
          has them in registers after FG's MMA epilogue). After the wait it stores the logits (as FG does; the
          fallback reads them). MKS=1 also cuts each row locally (12-bit bin window under the CTA's max bin, the bin
          of the (CPS + 1)-th key excluded, as SBI's step 2) and publishes the row's candidates as epoch-tagged 64-bit
          Lamport words: outbox[row][cta][0] = header (cut bin b_s, count), [1 + i] = (key, id) or an empty marker.
  select  `_MksSel` (one 8-CTA cluster a row, 1024 threads, as SBI): no wait before the gather; every CTA polls its
          row's CS x SLOTS words (bounded spin), builds U, and runs SBI's selection on U (12-bit + 8-bit narrows,
          sub-bin rank, bitmap prefix); each CTA writes the selected ids of sources s % 8 == rank. U holds every key at
          or above the k-th iff U's threshold bin >= every b_s (SBI's rule); otherwise SBI's served-round fallback runs
          on the logits after griddepcontrol.wait. Exact for any input; same ids, same order, same -1 padding.
  consume `_cons_kernel` (stands in for the verify split-K): 4 x 33 CTAs, each takes its 16 block ids after
          griddepcontrol.wait (LAM=0) or by polling epoch-tagged ids (LAM=1, rung 2's Lamport fan-out).
Epoch tags: the low 16 bits of one epoch word shared by every site of a graph, bumped once per replay by `bump` (one
thread, launched without PDL after the last site), so every kernel of a replay reads the same epoch and a site's
state is touched once per replay. Every tagged word is rewritten every call, so a stale word carries epoch - 1 (a
consumer-side bump would race with consumer CTAs that start late). Every spin traps after 4M polls."""
from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass.cute.runtime import from_dlpack, make_fake_stream

from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as TK
from sglang.kernels.ops.trtllm_cute.utils import make_ptr
from sglang.srt.layers.attention.qsa.fold_score import I32, I64, _x, b2i, ballot, bar, gtime, ld32, lds32, sel, st32, \
    st64, sts32

NT_SC = 512
WB = 128  # 12-bit bins of the scorer's window under its max bin (16 octaves)
SPL = 33  # consumer CTAs a row (the verify split-K's splits at 4 rows)
K = 512
# stamp slots a site (int64): scorer RET [0, CS), select ids ready [64, 96), consumer RET / ids in hand [96, 228)
TS_SEL, TS_CON, TS_W = 64, 96, 256


# ---------------------------------------------------------------- PTX helpers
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


def poll32(a, p, tag):
    """Spin until the 32-bit word's top 16 bits are `tag` (bounded: trap); returns the word (0 if not polled)."""
    return _x("{ .reg .pred q, P; .reg .b32 n, w, t; setp.ne.b32 q, $2, 0; mov.b32 n, 0; mov.b32 w, 0; "
              "@!q bra LAB_D; LAB_P: ld.relaxed.gpu.global.b32 w, [$1]; shr.u32 t, w, 16; setp.eq.u32 P, t, $3; "
              "@P bra LAB_D; add.s32 n, n, 1; setp.lt.s32 P, n, 4000000; @P bra LAB_P; trap; LAB_D: mov.b32 $0, w; }",
              "=r,l,r,r", [I64(a), b2i(p), I32(tag)], ("i32",), True)


# ---------------------------------------------------------------- scorer stub (FG epilogue stand-in)
@cute.kernel
def _sc_kernel(src: cutlass.Int64, lens: cutlass.Int64, lg: cutlass.Int64, ob: cutlass.Int64, ep: cutlass.Int64,
               ts: cutlass.Int64, s_str: cutlass.Int32, s_w: cutlass.Int32, l_str: cutlass.Int32,
               CS: cutlass.Constexpr[int], UT: cutlass.Constexpr[int], SLOTS: cutlass.Constexpr[int],
               MKS: cutlass.Constexpr[bool], TS: cutlass.Constexpr[bool]):
    tidx, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    warp = cute.arch.make_warp_uniform(tidx // 32)
    lane = tidx % 32
    CPS = SLOTS - 1
    smem = cutlass.utils.SmemAllocator()
    sS = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4 * WB + 16,)), byte_alignment=128)
    b0 = I32(sS.iterator.toint())
    aH = b0  # [4][WB] window counts
    aM = b0 + 4 * WB * 4  # [4] max bin
    aB = aM + 16  # [4] cut bin b_s
    aN = aB + 16  # [4] count
    aU = aN + 16  # [4] slot cursor
    tag = I32(0)
    if cutlass.const_expr(MKS):
        for iz in cutlass.range(tidx, 4 * WB + 16, NT_SC):
            sts32(b0 + iz * 4, sel(iz >= 4 * WB, sel(iz < 4 * WB + 4, I32(-1), I32(0)), I32(0)))
        tag = ld_rel32(ep) & 0xFFFF
    L = [ld32(lens + r * 4, tidx >= 0) for r in range(4)]
    cols, raw = [], []
    for u in cutlass.range_constexpr(UT):
        i = tidx + NT_SC * u
        col = (((i >> 2) * CS + cta) << 2) | (i & 3)
        cols.append(col)
        for r in cutlass.range_constexpr(4):
            raw.append(ld32(src + (I64(r) * I64(s_str) + I64(col)) * 4, col < s_w))
    if cutlass.const_expr(MKS):
        bar()
    cute.arch.griddepcontrol_wait()
    if cutlass.const_expr(TS):
        st64(ts + I64(cta) * 8, gtime(), tidx == 0)
    for u in cutlass.range_constexpr(UT):
        for r in cutlass.range_constexpr(4):
            st32(lg + (I64(r) * I64(l_str) + I64(cols[u])) * 4, raw[u * 4 + r], cols[u] < L[r])
    if cutlass.const_expr(MKS):
        # local cut per row: max 12-bit bin, window counts under it, the (CPS + 1)-th key's bin excluded
        kv = []
        for u in cutlass.range_constexpr(UT):
            for r in cutlass.range_constexpr(4):
                kv.append(sel(cols[u] < L[r], cutlass.max(raw[u * 4 + r], I32(0)), I32(-1)))
        for r in cutlass.range_constexpr(4):
            m = I32(-1)
            for u in cutlass.range_constexpr(UT):
                m = cutlass.max(m, kv[u * 4 + r] >> 19)
            m = redux_max(m)
            if lane == 0:
                sred_max(aM + r * 4, m)
        bar()
        bms = [lds32(aM + r * 4) for r in range(4)]
        for u in cutlass.range_constexpr(UT):
            for r in cutlass.range_constexpr(4):
                d = bms[r] - (kv[u * 4 + r] >> 19)
                if (kv[u * 4 + r] >= 0) & (d < WB):
                    sred_add(aH + (r * WB + d) * 4, I32(1))
        bar()
        if warp < 4:
            need = I32(CPS + 1)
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
        for u in cutlass.range_constexpr(UT):
            for r in cutlass.range_constexpr(4):
                v = kv[u * 4 + r]
                cand = (v >= 0) & ((v >> 19) >= lds32(aB + r * 4))
                bl = ballot(cand)
                if bl != 0:
                    base = I32(0)
                    if lane == 0:
                        base = TK._tk1_atom_add(aU + r * 4, TK._tk1_popc(bl))
                    slot = TK._tk1_shfl_idx(base, 0) + TK._tk1_popc(bl & lanelt())
                    a = ob + ((I64(r) * CS + I64(cta)) * SLOTS + I64(1) + I64(slot)) * 8
                    st_rel64(a, pack64(v, hi_t | (cols[u] & 0xFFFF)), cand)
        if tidx < 4 * SLOTS:
            r2 = tidx // SLOTS
            j2 = tidx - r2 * SLOTS
            cnt2 = lds32(aN + r2 * 4)
            a2 = ob + ((I64(r2) * CS + I64(cta)) * SLOTS + I64(j2)) * 8
            hdr = pack64((lds32(aB + r2 * 4) << 16) | cnt2, hi_t | 0xFFFE)
            emp = pack64(I32(-1), hi_t | 0xFFFF)
            st_rel64(a2, sel(j2 == 0, hdr, emp), (j2 == 0) | (j2 - 1 >= cnt2))


@cute.jit
def _sc_launch(src: cutlass.Int64, lens: cutlass.Int64, lg: cutlass.Int64, ob: cutlass.Int64, ep: cutlass.Int64,
               ts: cutlass.Int64, s_str: cutlass.Int32, s_w: cutlass.Int32, l_str: cutlass.Int32,
               stream: cuda.CUstream, CS: cutlass.Constexpr[int], UT: cutlass.Constexpr[int],
               SLOTS: cutlass.Constexpr[int], MKS: cutlass.Constexpr[bool], TS: cutlass.Constexpr[bool]):
    _sc_kernel(src, lens, lg, ob, ep, ts, s_str, s_w, l_str, CS, UT, SLOTS, MKS, TS).launch(
        grid=(CS, 1, 1), block=(NT_SC, 1, 1), smem=(4 * WB + 16) * 4 + 128, stream=stream, use_pdl=True)


@functools.lru_cache(maxsize=None)
def _sc_compiled(device_index: int, cs: int, ut: int, slots: int, mks: bool, ts: bool):
    cutlass.cuda.initialize_cuda_context(device_index)
    p, i = I64(1 << 20), I32(1)
    return cute.compile(_sc_launch, p, p, p, p, p, p, i, i, i, make_fake_stream(), cs, ut, slots, mks, ts,
                        options="--enable-tvm-ffi")


def ut_for(width: int, cs: int) -> int:
    """Register slots a scorer thread needs for `width` keys (4-key groups dealt over `cs` CTAs)."""
    groups = -(-width // 4)
    keys = -(-groups // cs) * 4
    return max(1, -(-keys // NT_SC))


def score(src, lens, lg, site: "Site", cs: int, slots: int, mks: bool, width: int, ts=None):
    """Scorer / writer stub: src [4, s_w] fp32 (captured logits), lens [4] int32, lg [4, W] fp32 (written)."""
    fn = _sc_compiled(src.device.index, cs, ut_for(width, cs), slots, bool(mks), ts is not None)
    fn(src.data_ptr(), lens.data_ptr(), lg.data_ptr(), site.ob.data_ptr(), site.ep.data_ptr(),
       ts.data_ptr() if ts is not None else 0, src.stride(0), src.shape[1], lg.stride(0),
       torch.cuda.current_stream(src.device).cuda_stream)


# ---------------------------------------------------------------- selector (SBI's selection on a gathered U)
class _MksSel(TK._SbiKernel):
    def __init__(self, *, width, key_stride, k, cs, slots, tagged, ts):
        super().__init__(width=width, key_stride=key_stride, k=k, cluster=8, pdl=True, stop=0, opt=0)
        self.cs, self.slots, self.tagged, self.tsb = int(cs), int(slots), bool(tagged), bool(ts)
        self.nwr = self.cs * self.slots
        self.E = -(-self.nwr // self.threads)
        assert self.E <= 2 and k <= 4096 and width <= 65536, (self.nwr, k, width)

    def smem_bytes(self) -> int:
        return super().smem_bytes() + 16 * 4

    @cute.jit
    def __call__(self, keys_t: cute.Tensor, end_ptr: cute.Pointer, topk_ptr: cute.Pointer, rows: cutlass.Int32,
                 ob: cutlass.Int64, ep: cutlass.Int64, tg: cutlass.Int64, ts: cutlass.Int64, dbg: cutlass.Int64,
                 stream):
        mKeys = cute.make_tensor(keys_t.iterator, cute.make_layout((rows, self.width), stride=(self.key_stride, 1)))
        mEnd = cute.make_tensor(end_ptr, cute.make_layout((rows,), stride=(1,)))
        mTopk = cute.make_tensor(topk_ptr, cute.make_layout((rows, self.k), stride=(self.k, 1)))
        ld_keys = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), cutlass.Int32, num_bits_per_copy=32 * TK.KPT)
        self.kernel(mKeys, mEnd, mTopk, ld_keys, ob, ep, tg, ts, dbg).launch(
            grid=[rows * self.C, 1, 1], block=[self.threads, 1, 1], cluster=[self.C, 1, 1], smem=self.smem_bytes(),
            stream=stream, use_pdl=True)

    @cute.jit
    def _tks_put(self, ent, row, pos_k, gid, src, from_smem: cutlass.Constexpr):
        """Fallback hook (`_fallback` calls it at every id it writes): the epoch-tagged copy for the Lamport fan-out."""
        tg, hi = ent
        st_rel32(tg + (I64(row) * self.k + I64(pos_k)) * 4, hi | (gid & 0xFFFF), pos_k >= 0)

    @cute.kernel
    def kernel(self, mKeys, mEnd, mTopk, ld_keys: cute.CopyAtom, ob: cutlass.Int64, ep: cutlass.Int64,
               tg: cutlass.Int64, ts: cutlass.Int64, dbg: cutlass.Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        rank = cute.arch.block_idx_in_cluster()
        C: cutlass.Constexpr = self.C
        nt: cutlass.Constexpr = self.threads
        k: cutlass.Constexpr = self.k
        NB: cutlass.Constexpr = self.nb
        WPT: cutlass.Constexpr = self.wpt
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
        sub = buf(64)
        bpre = buf(nt)
        ex = buf(32)
        wsum = buf(32)
        wtot = buf(32 * self.groups)
        stu = buf(16)
        stf = buf(16)
        sx = buf(16)  # [0] |U|, [1] max b_s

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
        tag = ld_rel32(ep) & 0xFFFF
        if tidx == 0:
            stu[0] = cutlass.Int32(0)
            stu[1] = cutlass.Int32(0)
            stu[2] = kk
            stu[3] = cutlass.Int32(0)
            stu[4] = cutlass.Int32(cutlass.select_(kk == 0, 1, 0))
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
                    if lo >= 0:
                        cute.arch.atomic_add(uh1.iterator + (lo >> 19), cutlass.Int32(1), scope="cta")
        cute.arch.sync_threads()
        usz = sx[0]
        maxb = sx[1]
        complete = self._mks_select(mTopk, uh1, uh2, bmp, sub, bpre, wsum, stu, tidx, warp, lane, rank, row, kk,
                                    v, vid, own, usz, maxb, tg, tag)
        n4 = (n + (TK.KPT - 1)) // TK.KPT
        if complete == 0:
            cute.arch.griddepcontrol_wait()  # the logits are complete only when the scorer grid is
            bufs = (hist, uh1, merged0, merged1, uh2, merged2, bmp, hist, hist, sub, bpre, ex, wsum, wtot, hist, stu,
                    stf, hist, hist, hist, hist)
            if const_expr(self.tagged):
                self._fallback(mKeys, mTopk, ld_keys, bufs, tidx, warp, lane, rank, row, n, n4, (tg, tag << 16))
            else:
                self._fallback(mKeys, mTopk, ld_keys, bufs, tidx, warp, lane, rank, row, n, n4)
        for b in cutlass.range_constexpr(-(-k // (C * nt))):
            pslot = (b * C + rank) * nt + tidx
            if pslot < k:
                if pslot >= kk:
                    mTopk[row, pslot] = cutlass.Int32(-1)
                    if const_expr(self.tagged):
                        st_rel32(tg + (I64(row) * k + I64(pslot)) * 4, (tag << 16) | 0xFFFF, pslot >= 0)
        if const_expr(self.tsb):
            cute.arch.sync_threads()
            st64(ts + I64(TS_SEL + bidx) * 8, gtime(), tidx == 0)
        st32(dbg + I64(row) * 4, complete | (cutlass.min(usz, 0xFFF) << 4) | (maxb << 16),
             (dbg != 0) & (tidx == 0) & (rank == 0))
        cute.arch.griddepcontrol_wait()  # completion order: this grid ends after the scorer grid

    @cute.jit
    def _mks_select(self, mTopk, uh1, uh2, bmp, sub, bpre, wsum, stu, tidx, warp, lane, rank, row, kk, v, vid, own,
                    usz, maxb, tg, tag):
        """SBI's steps 5-7 (`_sbi_select`) on up to two U entries a thread; returns complete (CTA-uniform)."""
        nt: cutlass.Constexpr = self.threads
        NB: cutlass.Constexpr = self.nb
        WPT: cutlass.Constexpr = self.wpt
        E: cutlass.Constexpr = self.E
        self._narrow(uh1, tidx, warp, lane, wsum, stu, 19, 12)
        p1 = stu[0]
        m1 = stu[1]
        complete = cutlass.Int32(0)
        if usz >= kk:
            if (p1 >> 19) >= maxb:
                complete = cutlass.Int32(1)
        vt = p1
        idt = cutlass.Int32(-1)
        if complete == 1:
            if stu[4] == 0:
                for e in cutlass.range_constexpr(E):
                    if v[e] >= 0:
                        if (v[e] & m1) == p1:
                            cute.arch.atomic_add(uh2.iterator + ((v[e] >> 11) & 255), cutlass.Int32(1), scope="cta")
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
                        if const_expr(self.tagged):
                            st_rel32(tg + (I64(row) * self.k + I64(pos)) * 4, (tag << 16) | x, pos >= 0)
        return complete


_SEL: dict = {}


def select(lg, lens, out, site: "Site", cs: int, slots: int, tagged: bool, ts=None, dbg=None):
    """MKS selector: lg [4, W] fp32 (the scorer's logits copy; read only by the fallback), lens [4] int32,
    out [4, 512] int32."""
    rows, width = lg.shape
    keys = lg.view(torch.int32)
    key = (width, lg.stride(0), out.shape[1], cs, slots, bool(tagged), ts is not None)
    fn = _SEL.get(key)
    if fn is None:
        kern = _MksSel(width=width, key_stride=lg.stride(0), k=out.shape[1], cs=cs, slots=slots, tagged=tagged,
                       ts=ts is not None)
        gm = cute.AddressSpace.gmem
        fn = _SEL[key] = cute.compile(
            kern, from_dlpack(keys, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.Int32, lens.data_ptr(), gm, assumed_align=4),
            make_ptr(cutlass.Int32, out.data_ptr(), gm, assumed_align=4), cutlass.Int32(rows),
            I64(0), I64(0), I64(0), I64(0), I64(0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi")
    fn(keys, lens.data_ptr(), out.data_ptr(), rows, site.ob.data_ptr(), site.ep.data_ptr(), site.tg.data_ptr(),
       ts.data_ptr() if ts is not None else 0, dbg.data_ptr() if dbg is not None else 0)
    return out


# ---------------------------------------------------------------- consumer stub (verify split-K stand-in)
@cute.kernel
def _cons_kernel(ids: cutlass.Int64, tg: cutlass.Int64, ep: cutlass.Int64, ts: cutlass.Int64, sink: cutlass.Int64,
                 LAM: cutlass.Constexpr[bool], TS: cutlass.Constexpr[bool]):
    tidx, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    row = cta // SPL
    sp = cta - row * SPL
    e0 = ld_rel32(ep)
    a = (I64(row) * K + I64(sp) * 16 + I64(tidx)) * 4
    # split SPL-1 is the served split-K's tail tile (512 * 4 + 3 tokens = 33 tiles of 64): it holds no top-k ids
    # (RIGFIX1: unmasked, row 3's tail CTA polled 16 words past tg, which nothing writes -> trap)
    has = (tidx < 16) & (sp * 16 + tidx < K)
    x = I32(0)
    if cutlass.const_expr(LAM):
        x = poll32(tg + a, has, e0 & 0xFFFF) & 0xFFFF
        if cutlass.const_expr(TS):
            bar()
            st64(ts + I64(TS_CON + cta) * 8, gtime(), tidx == 0)
        cute.arch.griddepcontrol_wait()
    else:
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(TS):
            st64(ts + I64(TS_CON + cta) * 8, gtime(), tidx == 0)
        x = ld32(ids + a, has)
    st32(sink, x, x == 0x7FFF1234)


@cute.jit
def _cons_launch(ids: cutlass.Int64, tg: cutlass.Int64, ep: cutlass.Int64, ts: cutlass.Int64, sink: cutlass.Int64,
                 stream: cuda.CUstream, LAM: cutlass.Constexpr[bool], TS: cutlass.Constexpr[bool]):
    _cons_kernel(ids, tg, ep, ts, sink, LAM, TS).launch(grid=(4 * SPL, 1, 1), block=(128, 1, 1), smem=0,
                                                         stream=stream, use_pdl=True)


@functools.lru_cache(maxsize=None)
def _cons_compiled(device_index: int, lam: bool, ts: bool):
    cutlass.cuda.initialize_cuda_context(device_index)
    p = I64(1 << 20)
    return cute.compile(_cons_launch, p, p, p, p, p, make_fake_stream(), lam, ts, options="--enable-tvm-ffi")


def consume(ids, site: "Site", lam: bool, ts=None):
    fn = _cons_compiled(ids.device.index, bool(lam), ts is not None)
    fn(ids.data_ptr(), site.tg.data_ptr(), site.ep.data_ptr(), ts.data_ptr() if ts is not None else 0,
       site.sink.data_ptr(), torch.cuda.current_stream(ids.device).cuda_stream)


@cute.kernel
def _bump_kernel(ep: cutlass.Int64):
    _x("{ .reg .b32 t; atom.global.add.u32 t, [$0], 1; membar.gl; }", "l", [I64(ep)])


@cute.jit
def _bump_launch(ep: cutlass.Int64, stream: cuda.CUstream):
    _bump_kernel(ep).launch(grid=(1, 1, 1), block=(1, 1, 1), smem=0, stream=stream)


@functools.lru_cache(maxsize=None)
def _bump_compiled(device_index: int):
    cutlass.cuda.initialize_cuda_context(device_index)
    return cute.compile(_bump_launch, I64(1 << 20), make_fake_stream(), options="--enable-tvm-ffi")


def bump(ep):
    """Advance the shared epoch (once per replay, after the last site; no PDL: the next replay's kernels see it)."""
    _bump_compiled(ep.device.index)(ep.data_ptr(), torch.cuda.current_stream(ep.device).cuda_stream)


class Site:
    """One verify site's Lamport state: outbox [4][cs][slots] u64, tagged ids [4][512]; `ep` is the graph's shared
    epoch word (int32 [1], starts at 1)."""

    def __init__(self, cs: int, slots: int, device, ep):
        self.ob = torch.zeros(4 * cs * slots, dtype=torch.int64, device=device)
        self.ep = ep
        self.tg = torch.zeros(4 * K, dtype=torch.int32, device=device)
        self.sink = torch.zeros(4, dtype=torch.int32, device=device)
