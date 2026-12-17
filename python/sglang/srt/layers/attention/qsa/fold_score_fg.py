"""QSA11 FG: the QSA4 FS launch (fold_score.py) on a fixed grid of C CTAs per 4-row verify group.

The served FS launches 128 CTAs per group and scores 512 keys per CTA, so the CTAs that score grow with the context
(46 at 23k keys, 118 at 60k). The qkv / idxq GEMMs leave ~60 SMs free while FS runs; past that, CTAs start only when
earlier ones finish and load their keys after the dependency wait (QSA9 lc2: +21.7 us/step per 100k context against
a 2.3 byte floor). Here C CTAs split the row's 128-key subtiles evenly (C <= the free SMs, so all are resident
early). Each CTA gathers all of its keys into shared memory with cp.async before griddepcontrol.wait: the keys do not
depend on the producer, and a key whose physical slot is this step's write slot is patched from the CTA's own
k_compress after the wait, as in the served kernel. The MMAs read the keys from shared memory in the SW128 K-major
layout the index-Q operand already uses (ASRC 0); ASRC 1 copies them into tensor memory first and runs the served
A-in-TMEM MMA. q_prep, k_compress, the side stores, the MMA instruction (kind::f8f6f4 M128 N16, two K halves into a
zeroed D) and the epilogue are the served kernel's, op by op.
"""
from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from sglang.srt.layers.attention.qsa import fold_score as FS
from sglang.srt.layers.attention.qsa.fold_score import (
    BN, D, DESC_HI, IDESC, RATIO, THREADS, I32, I64, _epilogue, _x, add, ballot, bar, bf4, bsum8, clz, fence_proxy_async,
    gtime, ld32, ld64, ldsv4, ldv2, lds32, mbar_init, mbar_wait, mul, norm_apply, pk, rbf, rope_cs, rope_e4, sel, shidx,
    smid, st32, st64, sts32, stv2, t_alloc, t_commit, t_dealloc, t_fence_after, t_fence_before, t_mma, t_relinquish,
    t_st16z, t_st32, t_wait_st)

C_DEFAULT = 56
KEYS_MAX = 65536  # 262144-token context at compress ratio 4; longer page tables fall back to fold_score
SMAX_CAP = 13  # 13 x 16 KB key subtiles + 4 KB fit in 227 KB
SUB = BN * D  # bytes of one 128-key subtile


def smax_for(ctas: int) -> int:
    return -(-((KEYS_MAX + BN - 1) // BN) // int(ctas))


def _ncol(smax: int, asrc: int, dstr: int) -> int:
    need = smax * dstr if asrc == 0 else _a0(smax) + 32 * smax
    n = 32
    while n < need:
        n *= 2
    return n


def _a0(smax: int) -> int:
    return (smax * 16 + 31) // 32 * 32


def cpa16(sa, ga, nbytes):
    _x("cp.async.cg.shared.global [$0], [$1], 16, $2;", "r,l,r", [I32(sa), I64(ga), I32(nbytes)])


def cpa_wait_all():
    _x("cp.async.wait_all;", "", [])


def stsv4(sa, v):
    _x("st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", [I32(sa)] + [I32(x) for x in v])


def t_mma_ss(dt, adesc, bdesc):
    _x("{ .reg .pred p; mov.pred p, -1; tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], $1, $2, $3, p; }",
       "r,l,l,r", [I32(dt), I64(adesc), I64(bdesc), I32(IDESC)])


@cute.kernel
def _fg_kernel(
    qk: cutlass.Int64, cs: cutlass.Int64, amap: cutlass.Int64, posp: cutlass.Int64, cloc: cutlass.Int64,
    ring: cutlass.Int64, ropeb: cutlass.Int64, qwp: cutlass.Int64, kwp: cutlass.Int64, glocs: cutlass.Int64,
    wlocs: cutlass.Int64, ckb: cutlass.Int64, kc: cutlass.Int64, pt: cutlass.Int64, lenp: cutlass.Int64,
    outp: cutlass.Int64, dbgq: cutlass.Int64, dbgk: cutlass.Int64, tsp: cutlass.Int64,
    scale: cutlass.Float32, qeps: cutlass.Float32, keps: cutlass.Float32,
    qk_sr: cutlass.Int32, pos_sr: cutlass.Int32, pt_sr: cutlass.Int32, o_sr: cutlass.Int32,
    max_pages: cutlass.Int32, min_scored: cutlass.Int32, n_tok: cutlass.Int32, n_grp: cutlass.Int32,
    C: cutlass.Constexpr[int], PDL: cutlass.Constexpr[bool], NAX: cutlass.Constexpr[int],
    DBG: cutlass.Constexpr[bool], SMAX: cutlass.Constexpr[int], ASRC: cutlass.Constexpr[int],
    DSTR: cutlass.Constexpr[int], NCOL: cutlass.Constexpr[int], TS: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    g, cta, _ = cute.arch.block_idx()
    A0 = (SMAX * 16 + 31) // 32 * 32  # ASRC 1: key operand columns after the D columns
    tsa = tsp + (I64(g) * C + I64(cta)) * 64
    if cutlass.const_expr(TS):
        if tidx == 0:
            st64(tsa, gtime(), tidx >= 0)
            st64(tsa + 48, I64(smid()), tidx >= 0)
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()
    warp = cute.arch.make_warp_uniform(tidx // 32)
    lane = tidx % 32
    wg = warp // 4
    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((SMAX * SUB,)), byte_alignment=1024)
    sB = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((2048,)), byte_alignment=1024)
    sC = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((512,)), byte_alignment=128)
    sW = smem.allocate_tensor(cutlass.Int64, cute.make_layout((4,)), byte_alignment=16)
    bA = I32(sA.iterator.toint())
    bB = I32(sB.iterator.toint())
    bC = I32(sC.iterator.toint())
    bW = I32(sW.iterator.toint())  # [0]: TMEM base, [8]: mbarrier
    bM = bW + 8

    base = g * 4
    L = [ld32(lenp + I64(base + r) * 4, tidx >= 0) for r in range(4)]
    glen = L[3]
    fresh = L[0] - 2
    nsub = (glen + BN - 1) // BN
    s0 = (cta * nsub) // C  # this CTA scores subtiles [s0, s0 + cnt) of the row
    cnt = ((cta + 1) * nsub) // C - s0
    score_on = (glen > min_scored) & (cnt > 0)
    side = cta == 0
    tail = score_on & (fresh < (s0 + cnt) * BN)  # holds the newest keys: the only CTA that may patch
    if score_on | side:
        is_c = warp < 4  # compress warps after the wait
        is_q = warp >= 4  # q_prep warps after the wait
        # ------------------------------------------------ before the wait
        if score_on:
            if warp == 0:
                t_alloc(bW, NCOL)
        wl = [ld32(wlocs + I64(base + j) * 4, (base + j) < n_grp) for j in range(4)]
        # key gather: chunk tidx + 256 i of subtile j = key mk + 32 i, 16 B chunk qc (4 whole rows per warp load)
        mk = tidx // 8
        qc = tidx % 8
        swz = (mk // 8) * 1024 + (mk % 8) * 128 + ((qc ^ (mk % 8)) * 16)  # SW128 K-major; + 32 rows = + 4096
        pids = []
        for j in cutlass.range_constexpr(SMAX):
            for i in cutlass.range_constexpr(4):
                col = (s0 + j) * BN + mk + 32 * i
                on = score_on & (cnt > j) & (col < glen)
                pg = cutlass.min(col // 16, max_pages - 1)
                pids.append(ld32(pt + (I64(base + 3) * I64(pt_sr) + I64(pg)) * 4, on))
        for j in cutlass.range_constexpr(SMAX):
            if score_on & (cnt > j):
                for i in cutlass.range_constexpr(4):
                    col = (s0 + j) * BN + mk + 32 * i
                    src = kc + I64(pids[4 * j + i]) * 2048 + I64(col % 16) * 128 + I64(qc * 16)
                    cpa16(bA + j * SUB + i * 4096 + swz, src, sel(col < glen, I32(16), I32(0)))
        # k_compress inputs of group base + warp (compress warps)
        wlm = sel(warp == 0, wl[0], sel(warp == 1, wl[1], sel(warp == 2, wl[2], wl[3])))
        live_c = is_c & (wlm != 0)
        gi = base + warp
        slot = sel(lane < n_tok, ld64(cloc + I64(lane) * 8, live_c & (lane < n_tok)), I64(-1))
        locs, match, rk = [], [], []
        for r in cutlass.range_constexpr(RATIO):
            lr = ld32(glocs + I64(gi * RATIO + r) * 4, live_c)
            hm = ballot(slot == I64(lr))
            mr = sel(hm != 0, 31 - clz(hm), I32(-1))
            locs.append(lr)
            match.append(mr)
            rk.append(ldv2(ring + (I64(lr) * D + I64(lane * 4)) * 2, live_c & (mr < 0)))
        pos0 = []
        for a in cutlass.range_constexpr(3):
            ax = a if a < NAX else 0
            pa = ld64(posp + (I64(ax) * I64(pos_sr) + I64(match[0])) * 8, live_c & (match[0] >= 0))
            pb = ld64(ropeb + (I64(locs[0]) * 3 + a) * 8, live_c & (match[0] < 0))
            pos0.append(sel(match[0] >= 0, pa, pb))
        kcc, kss = rope_cs(cs, amap, pos0, lane, live_c)
        kw = bf4(ldv2(kwp + I64(lane * 4) * 2, live_c))
        # q_prep inputs of token base + warp - 4 (q warps)
        tq = base + sel(is_q, warp - 4, I32(0))
        posq = []
        for a in cutlass.range_constexpr(3):
            ax = a if a < NAX else 0
            posq.append(ld64(posp + (I64(ax) * I64(pos_sr) + I64(tq)) * 8, is_q))
        qcc, qss = rope_cs(cs, amap, posq, lane, is_q & score_on)
        qw = bf4(ldv2(qwp + I64(lane * 4) * 2, is_q & score_on))
        clq = ld64(cloc + I64(tq) * 8, is_q & side)
        if score_on:
            if tidx == 0:
                mbar_init(bM)
        bar()
        taddr = cute.arch.make_warp_uniform(lds32(bW))
        loff = (warp % 4) * (32 << 16)  # this warp's 32 TMEM lanes
        need_c = tail | side
        if score_on:
            if warp == 0:
                t_relinquish()
            for jp in cutlass.range_constexpr((SMAX + 1) // 2):
                jj = 2 * jp + wg
                if jj < cnt:
                    t_st16z(taddr + loff + jj * DSTR)
            t_wait_st()
        if cutlass.const_expr(TS):
            if tidx == 0:
                st64(tsa + 8, gtime(), tidx >= 0)
        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(TS):
            if tidx == 0:
                st64(tsa + 16, gtime(), tidx >= 0)
        # ------------------------------------------------ after the wait (served fold_score, unchanged)
        if warp >= 4:
            qrow = qk + I64(tq) * I64(qk_sr) * 2
            if score_on:
                n0 = (warp - 4) * 4
                for h in cutlass.range_constexpr(4):
                    xw = ldv2(qrow + I64(h * D + lane * 4) * 2, tidx >= 0)
                    xs = FS.ldv4(qrow + I64(h * D + lane * 8) * 2, lane < 16)
                    sq = bsum8(xs, lane)
                    yq = norm_apply(bf4(xw), sq, qeps, qw)
                    wq = rope_e4(yq, qcc, qss, lane)
                    n = n0 + h
                    off = (n // 8) * 1024 + (n % 8) * 128 + (((lane // 4) ^ (n % 8)) * 16) + (lane % 4) * 4
                    sts32(bB + off, wq)
                    if cutlass.const_expr(DBG):
                        st32(dbgq + (I64(tq) * 4 + h) * D + I64(lane * 4), wq, side)
                fence_proxy_async()
            if side:
                kr = ldv2(qrow + I64(4 * D + lane * 4) * 2, tidx >= 0)
                stv2(ring + (clq * D + I64(lane * 4)) * 2, kr[0], kr[1], tidx >= 0)
                for aq in cutlass.range_constexpr(3):
                    st64(ropeb + (clq * 3 + aq) * 8, posq[aq], lane == aq)
        if warp < 4:
            if live_c & need_c:
                rv = []
                for rr in cutlass.range_constexpr(RATIO):
                    mkr = match[rr]
                    ins = ldv2(qk + (I64(cutlass.max(mkr, I32(0))) * I64(qk_sr) + I64(4 * D + lane * 4)) * 2,
                               mkr >= 0)
                    rv.append([sel(mkr >= 0, ins[0], rk[rr][0]), sel(mkr >= 0, ins[1], rk[rr][1])])
                acc = bf4(rv[0])
                for rr in cutlass.range_constexpr(1, RATIO):
                    fk = bf4(rv[rr])
                    acc = [add(acc[i], fk[i]) for i in range(4)]
                mf = [rbf(mul(acc[i], 0.25)) for i in range(4)]
                mw0, mw1 = pk(mf[0], mf[1]), pk(mf[2], mf[3])
                src = (lane * 2) % 32
                e = [shidx(mw0, src), shidx(mw1, src), shidx(mw0, src + 1), shidx(mw1, src + 1)]
                sk = bsum8(e, lane)
                yk = norm_apply(mf, sk, keps, kw)
                wk = rope_e4(yk, kcc, kss, lane)
                sts32(bC + warp * 128 + lane * 4, wk)
                st32(ckb + I64(wlm) * D + I64(lane * 4), wk, side)
                if cutlass.const_expr(DBG):
                    st32(dbgk + I64(gi) * D + I64(lane * 4), wk, side)
        # ------------------------------------------------ score: keys in shared memory, one MMA pair per subtile
        if score_on:
            cpa_wait_all()
            fence_proxy_async()
            t_fence_before()
            bar()
            if tail:
                # keys whose physical slot is a live write slot take the compressed row (shared memory)
                for j in cutlass.range_constexpr(SMAX):
                    if (cnt > j) & ((s0 + j + 1) * BN > fresh):
                        for i in cutlass.range_constexpr(4):
                            col = (s0 + j) * BN + mk + 32 * i
                            on = (col >= fresh) & (col < glen)
                            pg = cutlass.min(col // 16, max_pages - 1)
                            px = I64(ld32(pt + (I64(base + 3) * I64(pt_sr) + I64(pg)) * 4, on))
                            ph = px * 16 + I64(col % 16)
                            pj = I32(-1)
                            for q in cutlass.range_constexpr(4):
                                hit = on & (wl[q] != 0) & (ph == I64(wl[q])) & (pj < 0)
                                pj = sel(hit, I32(q), pj)
                            if pj >= 0:
                                stsv4(bA + j * SUB + i * 4096 + swz, ldsv4(bC + pj * 128 + qc * 16))
                fence_proxy_async()
                bar()
            if cutlass.const_expr(ASRC == 1):
                mrow = 32 * (warp % 4) + lane
                for jp in cutlass.range_constexpr((SMAX + 1) // 2):
                    jj = 2 * jp + wg
                    if jj < cnt:
                        ka = []
                        for q in cutlass.range_constexpr(8):
                            ka += ldsv4(bA + jj * SUB + (mrow // 8) * 1024 + (mrow % 8) * 128
                                        + (((mrow % 8) ^ q) * 16))
                        t_st32(taddr + loff + A0 + jj * 32, ka)
                t_wait_st()
                t_fence_before()
                bar()
            t_fence_after()
            if cutlass.const_expr(TS):
                if tidx == 0:
                    st64(tsa + 24, gtime(), tidx >= 0)
            bdesc = (I64((bB >> 4) & 0x3FFF)) | (I64(DESC_HI) << 32)
            adesc = (I64((bA >> 4) & 0x3FFF)) | (I64(DESC_HI) << 32)
            if tidx == 0:
                for j in cutlass.range_constexpr(SMAX):
                    if cnt > j:
                        if cutlass.const_expr(ASRC == 0):
                            t_mma_ss(taddr + j * DSTR, adesc + j * (SUB // 16), bdesc)
                            t_mma_ss(taddr + j * DSTR, adesc + j * (SUB // 16) + 4, bdesc + 4)
                        else:
                            t_mma(taddr + j * DSTR, taddr + A0 + j * 32, bdesc)
                            t_mma(taddr + j * DSTR, taddr + A0 + j * 32 + 16, bdesc + 4)
                t_commit(bM)
            mbar_wait(bM, I32(0))
            for jp in cutlass.range_constexpr((SMAX + 1) // 2):
                jj = 2 * jp + wg
                if jj < cnt:
                    _epilogue(taddr + loff + jj * DSTR, (s0 + jj) * BN + 32 * (warp % 4) + lane, L, base, outp, o_sr,
                              scale)
            if cutlass.const_expr(TS):
                if tidx == 0:
                    st64(tsa + 32, gtime(), tidx >= 0)
            t_fence_before()
            bar()
            if warp == 0:
                t_dealloc(taddr, NCOL)


@cute.jit
def _fg_launch(
    qk: cutlass.Int64, cs: cutlass.Int64, amap: cutlass.Int64, posp: cutlass.Int64, cloc: cutlass.Int64,
    ring: cutlass.Int64, ropeb: cutlass.Int64, qwp: cutlass.Int64, kwp: cutlass.Int64, glocs: cutlass.Int64,
    wlocs: cutlass.Int64, ckb: cutlass.Int64, kc: cutlass.Int64, pt: cutlass.Int64, lenp: cutlass.Int64,
    outp: cutlass.Int64, dbgq: cutlass.Int64, dbgk: cutlass.Int64, tsp: cutlass.Int64,
    scale: cutlass.Float32, qeps: cutlass.Float32, keps: cutlass.Float32,
    qk_sr: cutlass.Int32, pos_sr: cutlass.Int32, pt_sr: cutlass.Int32, o_sr: cutlass.Int32,
    max_pages: cutlass.Int32, min_scored: cutlass.Int32, n_tok: cutlass.Int32, n_grp: cutlass.Int32,
    stream: cuda.CUstream,
    C: cutlass.Constexpr[int], PDL: cutlass.Constexpr[bool], NAX: cutlass.Constexpr[int],
    DBG: cutlass.Constexpr[bool], SMAX: cutlass.Constexpr[int], ASRC: cutlass.Constexpr[int],
    DSTR: cutlass.Constexpr[int], NCOL: cutlass.Constexpr[int], TS: cutlass.Constexpr[bool],
):
    _fg_kernel(qk, cs, amap, posp, cloc, ring, ropeb, qwp, kwp, glocs, wlocs, ckb, kc, pt, lenp, outp, dbgq, dbgk,
               tsp, scale, qeps, keps, qk_sr, pos_sr, pt_sr, o_sr, max_pages, min_scored, n_tok, n_grp,
               C, PDL, NAX, DBG, SMAX, ASRC, DSTR, NCOL, TS).launch(
        grid=(n_tok // 4, C, 1), block=(THREADS, 1, 1), smem=SMAX * SUB + 4096, stream=stream, use_pdl=PDL)


@functools.lru_cache(maxsize=None)
def _compiled(device_index: int, C: int, pdl: bool, nax: int, dbg: bool, asrc: int, dstr: int, ts: bool):
    cutlass.cuda.initialize_cuda_context(device_index)
    smax = smax_for(C)
    p = I64(1 << 20)
    i = I32(1)
    f = cutlass.Float32(1.0)
    return cute.compile(_fg_launch, *([p] * 19), f, f, f, *([i] * 8), make_fake_stream(), C, pdl, nax, dbg, smax,
                        asrc, dstr, _ncol(smax, asrc, dstr), ts, options="--enable-tvm-ffi")


def fits(ctas: int, max_pages: int, asrc: int = 0, dstr: int = 16) -> bool:
    """The page table's longest row fits the build (else the caller runs fold_score)."""
    smax = smax_for(ctas)
    return (0 < ctas <= 132 and smax <= SMAX_CAP and int(max_pages) * 16 <= KEYS_MAX
            and _ncol(smax, asrc, dstr) <= 512 and (asrc == 0 or dstr == 16))


def warm(device_index: int, ctas: int = C_DEFAULT, asrc: int = 0, dstr: int = 16):
    """Compile the served variants (1-axis and 3-axis RoPE positions) ahead of graph capture."""
    for nax in (1, 3):
        _compiled(device_index, int(ctas), True, nax, False, int(asrc), int(dstr), False)


def fold_score(qk, positions, cos_sin_cache, axis_map, q_weight, cache_loc, key_state_buffer,
               rope_position_buffer, q_eps, group_locs, k_weight, write_locs, compressed_k_buffer, k_eps,
               k_cache, page_table, context_lens, logits, scale, min_scored_len, pdl=True, ctas=C_DEFAULT,
               dbg_q=None, dbg_k=None, ts=None, asrc=0, dstr=16):
    """fold_score.fold_score's contract (same arguments, logits and stores bit for bit), C = ctas CTAs per group.
    ts: optional int64 [requests * ctas * 8] per-CTA %globaltimer marks (entry, keys issued, after the wait, before
    the MMA, after the epilogue; slot 6 = %smid)."""
    n = qk.shape[0]
    if positions.dim() == 1:
        positions = positions.unsqueeze(0)
    dbg = dbg_q is not None
    fn = _compiled(qk.device.index, int(ctas), bool(pdl), int(positions.shape[0]), dbg, int(asrc), int(dstr),
                   ts is not None)
    fn(qk.data_ptr(), cos_sin_cache.data_ptr(), axis_map.data_ptr(), positions.data_ptr(), cache_loc.data_ptr(),
       key_state_buffer.data_ptr(), rope_position_buffer.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(),
       group_locs.data_ptr(), write_locs.data_ptr(), compressed_k_buffer.data_ptr(), k_cache.data_ptr(),
       page_table.data_ptr(), context_lens.data_ptr(), logits.data_ptr(),
       dbg_q.data_ptr() if dbg else 0, dbg_k.data_ptr() if dbg else 0, ts.data_ptr() if ts is not None else 0,
       float(scale), float(q_eps), float(k_eps),
       qk.stride(0), positions.stride(0), page_table.stride(0), logits.stride(0), page_table.shape[1],
       int(min_scored_len), n, write_locs.shape[0],
       torch.cuda.current_stream(qk.device).cuda_stream)
    return logits
