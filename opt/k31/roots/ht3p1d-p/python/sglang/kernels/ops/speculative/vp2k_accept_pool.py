# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""VP2K: vocab-parallel sampled accept over a block-shared candidate POOL (wcore WCORER19.2 D5 v1; VR200 internal). v0 08b751e6 passed unit u1
(law + chi-square + mutants); v1 = v0 with pass 2 reduced to the r_s sums (BV only) and the candidate Gumbel winner computed for the STOP slot only (pass 3).

The served vocab-parallel accept (vocab_parallel_accept.py) carries TOPK candidate logits per (row, virtual rank) and tests candidates with an unrolled
tl.static_range(TOPK) loop: a K = 32 design. The DFlash2 v2 corrector hands ONE pool of K ids per request (K = 2048, the same ids for every drafted slot)
and q [bs, gamma, K] over that pool. VP2K keeps the served law and math helpers (imported, so softcap / Gumbel / block scan are the served bytes) and
changes only where the candidates live:
  - prep (per row): the pool ids this rank owns get their (softcapped, fp32) logits written into a POOL-ORDER vector of the exchange buffer, 0.0 for ids
    another rank owns; the row's request gets a shard bitmap of owned ids (atomic_or, one bit per shard column).
  - local (per row, column chunk): the served column scan (argmax, softmax stats m / s, Gumbel winner over NON-candidate columns) with the candidate test
    read from the bitmap; it writes its 8 fixed fields into its virtual rank's slot of the exchange buffer, 0.0 elsewhere.
  - exchange E1: ONE all-reduce SUM of the exchange buffer [rows, world * splits * 8 + K]. Exact: every position has a single writer and zeros elsewhere.
  - combine (per request): the served law with the [slot, K] tiles processed in K blocks of KB: pass 1 gathers p / q at the drafts (block scan a_s),
    pass 2 accumulates r_s and the per-slot candidate Gumbel winner of max(scale p - q, 0); then the served tau / residual / bonus choice.
v2a (wcore WCORER19.3, 11-22 23:1x): no memset, cast or zeroed buffer in the chain. The CALLER owns an int32 pool, a persistent shard bitmap and a
prev-pool copy (vp2k_state); _vp2k_bm_kernel (one program per request) clears the previous call's bits, barriers, sets this call's bits and stores the
pool as prev; the local kernel writes every position of its row of the exchange buffer exactly once (its fixed-field slot, the candidate logits it owns
in its column range, and 0.0 for ids another rank owns / other ranks' fixed slots from sub 0), so the buffer needs no zeroing. Math unchanged vs v1.
v2b(1) (11-22 23:3x): the guard hash (2 x K loads + fmix) runs in the first split of each rank only; the combine compares those slots.
Reference law: tmp/vp2k/vp2k_ref.py (FP64, lossless selftest). Gate E4 (bars in DESIGN_D5_VP2K.md section 5) runs this against it and against the stock
dense-q accept before any rig use."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from triton.language.extra import libdevice  # noqa: F401  (used by the copied _gumbel)

# Served helpers copied BYTE FOR BYTE from vocab_parallel_accept.py 4ab0899d (dr1, G32); test_vp2k.py checks the text against that file.
_BIG = tl.constexpr(2147483647)


@triton.jit
def _gumbel(seed, offs):
    # wcore G32 fix candidate (11-19): Exp(1) as -log1p(-w) with w = (x + 0.5) * 2**-32 from one 32-bit Philox word, so small E (the
    # Gumbel's right tail) has 2**-33 resolution and G reaches ~22.9 (the fp32 uniform form -log(-log(u)) caps G at ~16.6 because u is
    # coarse near 1, which under-samples tokens below ~e^-16 of the best competitor: dist2b / dist2c). w never 0; w rounding to 1 gives -inf.
    x = tl.randint(seed, offs).to(tl.uint32, bitcast=True)
    w = (x.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    return -tl.log(-libdevice.log1p(-w))


@triton.jit
def _fmix(x):
    # int32 avalanche (wrapping multiply; the masks make the arithmetic shifts logical). Identical on every rank.
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * 0x45D9F3B
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * 0x45D9F3B
    x = x ^ ((x >> 16) & 0xFFFF)
    return x


@triton.jit
def _softcap(x, softcap, APPLY_SOFTCAP: tl.constexpr):
    # gathered_softcap_logits' instructions, so the values carry its bits.
    if APPLY_SOFTCAP:
        x = x / softcap
        x = libdevice.tanh(x)
        x = x * softcap
    return x

_FIX = 8  # argmax value, argmax id, m, s, gumbel score, gumbel id, seed bits, input hash (int32 bits)


@triton.jit
def _vp2k_prep_kernel(
    lg_ptr, pool_ptr, bm_ptr, xb_ptr,
    stride_lg, stride_xb, valid_width, col_offset, softcap, cv0, nwords,
    NUM_SLOTS: tl.constexpr, K: tl.constexpr, K_P2: tl.constexpr, APPLY_SOFTCAP: tl.constexpr, MUT: tl.constexpr = 0,
):
    row = tl.program_id(0)
    req = row // NUM_SLOTS
    j = row % NUM_SLOTS
    k = tl.arange(0, K_P2)
    km = k < K
    pid_ = tl.load(pool_ptr + req * K + k, mask=km, other=-1)
    loc = pid_ - col_offset
    own = km & (pid_ >= 0) & (loc >= 0) & (loc < valid_width)
    wr = (km & (pid_ >= 0)) if MUT == 2 else own
    if j < NUM_SLOTS - 1:  # rows 0 .. gamma - 1 test slots 1 .. gamma; the bonus row has no candidates
        x = _softcap(tl.load(lg_ptr + row.to(tl.int64) * stride_lg + tl.where(own, loc, 0), mask=wr, other=0.0).to(tl.float32), softcap, APPLY_SOFTCAP)
        tl.store(xb_ptr + row.to(tl.int64) * stride_xb + cv0 + k, x, mask=wr)
    if j == 0:
        lsafe = tl.where(own, loc, 0)
        tl.atomic_or(bm_ptr + req * nwords + lsafe // 32, tl.full((K_P2,), 1, tl.int32) << (lsafe % 32), mask=own)


@triton.jit
def _vp2k_bm_kernel(
    pool_ptr, prev_ptr, bm_ptr, valid_width, col_offset, nwords,
    K: tl.constexpr, K_P2: tl.constexpr, MUT: tl.constexpr = 0,
):
    # v2a: one program per request; the only writer of its bitmap row and its prev row (no cross-CTA race).
    req = tl.program_id(0)
    k = tl.arange(0, K_P2)
    km = k < K
    one = tl.full((K_P2,), 1, tl.int32)
    if MUT != 4:  # MUT 4: the clear phase is skipped (stale bits of the previous call survive)
        old = tl.load(prev_ptr + req * K + k, mask=km, other=-1)
        ol = old - col_offset
        oown = km & (old >= 0) & (ol >= 0) & (ol < valid_width)
        osafe = tl.where(oown, ol, 0)
        tl.atomic_and(bm_ptr + req * nwords + osafe // 32, ~(one << (osafe % 32)), mask=oown)
    tl.debug_barrier()  # every clear of this CTA lands before any set (bar.sync orders the CTA's global atomics; same-word ids in both pools)
    pid_ = tl.load(pool_ptr + req * K + k, mask=km, other=-1)
    loc = pid_ - col_offset
    own = km & (pid_ >= 0) & (loc >= 0) & (loc < valid_width)
    lsafe = tl.where(own, loc, 0)
    tl.atomic_or(bm_ptr + req * nwords + lsafe // 32, one << (lsafe % 32), mask=own)
    tl.store(prev_ptr + req * K + k, pid_, mask=km)


@triton.jit
def _vp2k_local_kernel(
    lg_ptr, temps_ptr, ufin_ptr, pool_ptr, cand_ptr, q_ptr, uni_ptr, bm_ptr, xb_ptr,
    stride_lg, stride_cand, stride_uni, stride_xb, valid_width, col_offset, chunk, softcap, nwords, slot0, cv0,
    NUM_SLOTS: tl.constexpr, K: tl.constexpr, K_P2: tl.constexpr, VOCAB: tl.constexpr, BLOCK: tl.constexpr, APPLY_SOFTCAP: tl.constexpr,
    SPLITS: tl.constexpr, FIXW_P2: tl.constexpr, MUT: tl.constexpr = 0,
):
    row = tl.program_id(0)
    sub = tl.program_id(1)
    lo = sub * chunk
    hi = tl.minimum(lo + chunk, valid_width)
    req = row // NUM_SLOTS
    j = row % NUM_SLOTS
    inv_temp = 1.0 / tl.load(temps_ptr + req)
    seed = tl.load(ufin_ptr + req).to(tl.int32, bitcast=True)
    has_q = j < NUM_SLOTS - 1
    lg_row = lg_ptr + row.to(tl.int64) * stride_lg
    a_val = -float("inf"); a_idx = 0
    m = -float("inf"); s = 0.0
    g_val = -float("inf"); g_idx = 0
    for start in range(lo, hi, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < hi
        x = _softcap(tl.load(lg_row + cols, mask=mask, other=0.0).to(tl.float32), softcap, APPLY_SOFTCAP)
        x = tl.where(mask, x, -float("inf"))
        bv, bi = tl.max(x, axis=0, return_indices=True, return_indices_tie_break_left=True)
        take = bv > a_val
        a_idx = tl.where(take, start + bi, a_idx)
        a_val = tl.where(take, bv, a_val)
        t = x * inv_temp
        new_m = tl.maximum(m, tl.max(t, axis=0))
        s = s * tl.exp(m - new_m) + tl.sum(tl.where(mask, tl.exp(t - new_m), 0.0), axis=0)
        m = new_m
        gid = cols + col_offset
        word = tl.load(bm_ptr + req * nwords + cols // 32, mask=mask & has_q, other=0)
        is_cand = (((word >> (cols % 32)) & 1) != 0) & (MUT != 1)
        gs = tl.where(mask & ~is_cand, t + _gumbel(seed, j * VOCAB + gid), -float("inf"))
        gv, gi = tl.max(gs, axis=0, return_indices=True, return_indices_tie_break_left=True)
        take_g = gv > g_val
        g_idx = tl.where(take_g, start + gi, g_idx)
        g_val = tl.where(take_g, gv, g_val)
    out = xb_ptr + row.to(tl.int64) * stride_xb + (slot0 + sub) * 8
    tl.store(out + 0, a_val)
    tl.store(out + 1, (a_idx + col_offset).to(tl.float32))
    tl.store(out + 2, m)
    tl.store(out + 3, s)
    tl.store(out + 4, g_val)
    tl.store(out + 5, (g_idx + col_offset).to(tl.float32))
    tl.store(out + 6, tl.load(ufin_ptr + req))
    # cross-rank guard: the row's pool ids, its slot's q, draft, coin and temperature (rank-uniform inputs; any drift shows in the combine)
    # v2b: computed by the FIRST split of each rank only (the combine compares those slots); other splits write 0 in field 7.
    k = tl.arange(0, K_P2)
    km = (k < K) & has_q & (sub == 0)
    c = tl.load(pool_ptr + req * K + k, mask=km, other=-1)
    qb = tl.load(q_ptr + (req * (NUM_SLOTS - 1) + j) * K + k, mask=km, other=0.0).to(tl.int32, bitcast=True)
    hk = _fmix(c.to(tl.int32) * 0x2C1B3C6D + k) ^ _fmix(qb + k * 0x297A2D39)
    h = tl.sum(tl.where(km, hk, 0), axis=0)
    draft = tl.load(cand_ptr + req * stride_cand + j).to(tl.int32)
    h = _fmix(h ^ _fmix(draft + 0x3B9ACA07))
    coin = tl.load(uni_ptr + req * stride_uni + j, mask=has_q, other=0.0).to(tl.int32, bitcast=True)
    h = _fmix(h ^ _fmix(coin + 0x1F123BB5))
    h = _fmix(h ^ tl.load(temps_ptr + req).to(tl.int32, bitcast=True))
    h = tl.where(sub == 0, h, 0)
    # v2a FIX (11-22 23:2x): the guard hash travels as an exact fp32 INTEGER (low 23 bits). v1 bitcast all 32 bits into fp32; about 0.8 % of patterns
    # are NaN or denormal, which an fp32 SUM all-reduce (E1) does not carry bit-exact (canonical NaN, flush-to-zero), so the guard could misfire.
    tl.store(out + 7, (h & 0x7FFFFF).to(tl.float32))
    # v2a: the candidate vector of this row: owned ids in [lo, hi) get their logit (this sub is their only writer); sub 0 writes 0.0 for ids another rank
    # owns (MUT 2: column 0's logit there) and for the whole bonus row; sub 0 zeroes the other ranks' fixed slots. One writer per position.
    xrow = xb_ptr + row.to(tl.int64) * stride_xb
    pk = tl.load(pool_ptr + req * K + k, mask=k < K, other=-1)
    pl = pk - col_offset
    vown = (k < K) & (pk >= 0) & (pl >= 0) & (pl < valid_width)
    mine = vown & (pl >= lo) & (pl < hi) & has_q
    xc = _softcap(tl.load(lg_row + tl.where(mine, pl, 0), mask=mine, other=0.0).to(tl.float32), softcap, APPLY_SOFTCAP)
    tl.store(xrow + cv0 + k, xc, mask=mine)
    if sub == 0:
        oth = (k < K) & (~vown | ~has_q)
        if MUT == 2:
            zc = _softcap(tl.load(lg_row + 0 * k, mask=oth & has_q, other=0.0).to(tl.float32), softcap, APPLY_SOFTCAP)
        else:
            zc = tl.zeros((K_P2,), dtype=tl.float32)
        tl.store(xrow + cv0 + k, zc, mask=oth)
        f = tl.arange(0, FIXW_P2)
        fs = f // 8
        if MUT != 5:  # MUT 5: the other ranks' fixed slots are left unwritten (the NaN-filled buffer must expose it)
            tl.store(xrow + f, tl.zeros((FIXW_P2,), dtype=tl.float32), mask=(f < cv0) & ((fs < slot0) | (fs >= slot0 + SPLITS)))


@triton.jit
def _vp2k_combine_kernel(
    xb_ptr, cand_ptr, pool_ptr, q_ptr, uni_ptr, ufin_ptr, temps_ptr, res_ptr, tp_ptr, cnt_ptr,
    stride_cand, stride_uni, stride_xb, cv0, vocab_size,
    WS: tl.constexpr, WS_P2: tl.constexpr, NUM_SLOTS: tl.constexpr, SLOTS_P2: tl.constexpr, K: tl.constexpr, KB: tl.constexpr,
    VOCAB: tl.constexpr, COUNT: tl.constexpr, BLOCK_VERIFY: tl.constexpr, SPLITS: tl.constexpr = 1, MUT: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    w = tl.arange(0, WS_P2)
    s = tl.arange(0, SLOTS_P2)
    wm = w < WS
    sm = s < NUM_SLOTS
    m2 = wm[:, None] & sm[None, :]
    rows = pid * NUM_SLOTS + s
    base = rows[None, :].to(tl.int64) * stride_xb + w[:, None] * 8
    # 1) target argmax per row (served rule: best value, lowest global id among equals)
    av = tl.load(xb_ptr + base, mask=m2, other=-float("inf"))
    ai = tl.load(xb_ptr + base + 1, mask=m2, other=0.0).to(tl.int32)
    best_v = tl.max(av, axis=0)
    best_i = tl.min(tl.where(m2 & (av == best_v[None, :]), ai, _BIG), axis=0)
    tl.store(tp_ptr + rows, best_i.to(tl.int64), mask=sm)
    if COUNT:  # 0) cross-rank guard: every virtual rank's seed bits / hash vs virtual rank 0's
        sd = tl.load(xb_ptr + base + 6, mask=m2, other=0.0).to(tl.int32, bitcast=True)
        sd0 = tl.load(xb_ptr + rows.to(tl.int64) * stride_xb + 6, mask=sm, other=0.0).to(tl.int32, bitcast=True)
        hs = tl.load(xb_ptr + base + 7, mask=m2, other=0.0).to(tl.int32)  # v2a: exact-integer hash field
        hs0 = tl.load(xb_ptr + rows.to(tl.int64) * stride_xb + 7, mask=sm, other=0.0).to(tl.int32)
        seed_bad = tl.max(tl.max(tl.where(m2 & (sd != sd0[None, :]), 1, 0), axis=1), axis=0)
        hm = m2 & ((w % SPLITS) == 0)[:, None]  # v2b: only the first split of each rank carries the hash
        hash_bad = tl.max(tl.max(tl.where(hm & (hs != hs0[None, :]), 1, 0), axis=1), axis=0)
        tl.atomic_add(cnt_ptr, seed_bad, mask=seed_bad > 0)
        tl.atomic_add(cnt_ptr + 1, hash_bad, mask=hash_bad > 0)
    # 2) softmax stats of row s - 1 for slot s
    inv_temp = 1.0 / tl.load(temps_ptr + pid)
    seed = tl.load(ufin_ptr + pid).to(tl.int32, bitcast=True)
    valid = (s >= 1) & sm
    mv = wm[:, None] & valid[None, :]
    prow = pid * NUM_SLOTS + s - 1
    pbase = prow[None, :].to(tl.int64) * stride_xb + w[:, None] * 8
    mm = tl.load(xb_ptr + pbase + 2, mask=mv, other=-float("inf"))
    ss = tl.load(xb_ptr + pbase + 3, mask=mv, other=0.0)
    big_m = tl.where(valid, tl.max(mm, axis=0), 0.0)
    z = tl.where(valid, tl.sum(tl.where(mv, ss * tl.exp(mm - big_m[None, :]), 0.0), axis=0), 1.0)
    inv_z = 1.0 / z
    draft = tl.load(cand_ptr + pid * stride_cand + s, mask=valid, other=-1)
    # pass 1: p and q at each slot's draft (the draft is a pool member)
    p = tl.zeros((SLOTS_P2,), dtype=tl.float32)
    q = tl.zeros((SLOTS_P2,), dtype=tl.float32)
    for k0 in range(0, K, KB):
        k = k0 + tl.arange(0, KB)
        km = k < K
        lane = valid[:, None] & km[None, :]
        cid = tl.load(pool_ptr + pid * K + k, mask=km, other=-1)
        qv = tl.load(q_ptr + (pid * (NUM_SLOTS - 1) + (s[:, None] - 1)) * K + k[None, :], mask=lane, other=0.0)
        cl = tl.load(xb_ptr + prow[:, None].to(tl.int64) * stride_xb + cv0 + k[None, :], mask=lane, other=-float("inf"))
        match = lane & (cid[None, :] == draft[:, None])
        q += tl.sum(tl.where(match, qv, 0.0), axis=1)
        p += tl.sum(tl.where(match, tl.exp(cl * inv_temp - big_m[:, None]) * inv_z[:, None], 0.0), axis=1)
    p = tl.where(valid, p, 0.0)
    coin = tl.load(uni_ptr + pid * stride_uni + (s - 1), mask=valid, other=1.0)
    # the block scan's a_s, then pass 2: r_s and the per-slot candidate Gumbel winner of max(scale * p - q, 0)
    a = 1.0
    a_step = tl.zeros_like(p)
    a_row = tl.zeros_like(p)
    for i in tl.static_range(1, NUM_SLOTS):
        a_row = tl.where(s == i, a, a_row)
        p_i = tl.sum(tl.where(s == i, p, 0.0), axis=0)
        q_i = tl.sum(tl.where(s == i, q, 0.0), axis=0)
        a = tl.where((q_i > 0.0) & (q_i <= 1.0), tl.minimum(a * p_i / q_i, 1.0), 0.0)
        a_step = tl.where(s == i, a, a_step)
    scale = a_row if (BLOCK_VERIFY and MUT != 3) else tl.full((SLOTS_P2,), 1.0, tl.float32)
    resid = tl.zeros((SLOTS_P2,), dtype=tl.float32)  # sum over candidates of max(scale p - q, 0)
    psum = tl.zeros((SLOTS_P2,), dtype=tl.float32)  # p mass on the pool (the off-pool part of r_s is scale * (1 - psum))
    if BLOCK_VERIFY:  # v1: pass 2 only for the r_s sums the block scan needs (no Philox / log here)
        for k0 in range(0, K, KB):
            k = k0 + tl.arange(0, KB)
            km = k < K
            lane = valid[:, None] & km[None, :]
            qv = tl.load(q_ptr + (pid * (NUM_SLOTS - 1) + (s[:, None] - 1)) * K + k[None, :], mask=lane, other=0.0)
            q_res = tl.where((qv >= 0.0) & (qv <= 1.0), qv, 0.0)
            cl = tl.load(xb_ptr + prow[:, None].to(tl.int64) * stride_xb + cv0 + k[None, :], mask=lane, other=-float("inf"))
            p_c = tl.exp(cl * inv_temp - big_m[:, None]) * inv_z[:, None]
            psum += tl.sum(tl.where(lane, p_c, 0.0), axis=1)
            resid += tl.sum(tl.where(lane, tl.maximum(scale[:, None] * p_c - q_res, 0.0), 0.0), axis=1)
        resid = resid + a_row * (1.0 - psum)  # r_s with the off-pool part (served _vp_block_scan form)
        acc = a_step
        for i in tl.static_range(1, NUM_SLOTS - 1):
            r_i = tl.sum(tl.where(s == i + 1, resid, 0.0), axis=0)
            a_i = tl.sum(tl.where(s == i, a_step, 0.0), axis=0)
            acc = tl.where((s == i) & (a_i > 0.0) & (a_i < 1.0), r_i / (r_i + 1.0 - a_i), acc)
        passed = valid & (coin < a_step) & (coin < acc)
        num_accept = tl.max(tl.where(passed, s, 0), axis=0)
    else:
        ok = (q > 0.0) & (q <= 1.0) & (coin * q < p)
        first_fail = tl.min(tl.where(valid & ~ok, s, NUM_SLOTS), axis=0)
        num_accept = first_fail - 1
    # pass 3 (v1): the candidate Gumbel winner of max(scale p - q, 0) for the STOP slot only (num_accept + 1), 1 row instead of gamma
    st_ = num_accept + 1
    st_ok = st_ < NUM_SLOTS
    st_row = pid * NUM_SLOTS + st_ - 1
    st_m = tl.sum(tl.where(s == st_, big_m, 0.0), axis=0)
    st_iz = tl.sum(tl.where(s == st_, inv_z, 0.0), axis=0)
    st_sc = tl.sum(tl.where(s == st_, scale, 0.0), axis=0)
    c_best = tl.full([], -float("inf"), tl.float32)
    c_idx = tl.full([], 2147483647, tl.int32)
    for k0 in range(0, K, KB):
        k = k0 + tl.arange(0, KB)
        km = (k < K) & st_ok
        cid = tl.load(pool_ptr + pid * K + k, mask=km, other=-1)
        qv = tl.load(q_ptr + (pid * (NUM_SLOTS - 1) + (st_ - 1)) * K + k, mask=km, other=0.0)
        q_res = tl.where((qv >= 0.0) & (qv <= 1.0), qv, 0.0)
        cl = tl.load(xb_ptr + st_row.to(tl.int64) * stride_xb + cv0 + k, mask=km, other=-float("inf"))
        p_c = tl.exp(cl * inv_temp - st_m) * st_iz
        r = st_sc * p_c - q_res
        noise = _gumbel(seed, ((st_ - 1) * VOCAB + cid).to(tl.int32))
        sc = tl.where(km & (r > 0.0), tl.log(r) + noise, -float("inf"))
        bb = tl.max(sc, axis=0)
        bi = tl.min(tl.where(km & (sc == bb), cid, _BIG), axis=0)
        better = bb > c_best
        tie = (bb == c_best) & (bi < c_idx)
        c_idx = tl.where(better | tie, bi, c_idx)
        c_best = tl.maximum(c_best, bb)
    # 3a) all accepted: Gumbel argmax over every column of row gamma (no candidates on the bonus row)
    lrow = pid * NUM_SLOTS + NUM_SLOTS - 1
    lbase = lrow.to(tl.int64) * stride_xb + w * 8
    gl = tl.load(xb_ptr + lbase + 4, mask=wm, other=-float("inf"))
    gli = tl.load(xb_ptr + lbase + 5, mask=wm, other=0.0).to(tl.int32)
    gl_best = tl.max(gl, axis=0)
    tok_all = tl.min(tl.where(wm & (gl == gl_best), gli, _BIG), axis=0)
    # 3b) rejected at slot num_accept + 1: best non-candidate (log p + G, scaled by a_tau under BV) vs best candidate
    sel = s == (num_accept + 1)
    gr = tl.load(xb_ptr + pbase + 4, mask=mv, other=-float("inf"))
    gri = tl.load(xb_ptr + pbase + 5, mask=mv, other=0.0).to(tl.int32)
    nb_raw = tl.max(gr, axis=0)
    nb_idx = tl.min(tl.where(mv & (gr == nb_raw[None, :]), gri, _BIG), axis=0)
    nb = nb_raw - big_m - tl.log(z)
    if BLOCK_VERIFY:
        nb = nb + tl.log(scale)
    nb_st = tl.max(tl.where(sel, nb, -float("inf")), axis=0)
    nbi_st = tl.max(tl.where(sel, nb_idx, -1), axis=0)
    use_c = c_best > nb_st
    rej_score = tl.where(use_c, c_best, nb_st)
    tok_rej = tl.where(use_c, c_idx, nbi_st)
    tok_rej = tl.where(rej_score > -float("inf"), tok_rej, vocab_size - 1)
    tok_all = tl.where(gl_best > -float("inf"), tok_all, vocab_size - 1)
    token = tl.where(num_accept == NUM_SLOTS - 1, tok_all, tok_rej)
    tl.store(res_ptr + pid * 2, num_accept.to(tl.int64))
    tl.store(res_ptr + pid * 2 + 1, token.to(tl.int64))


def vp2k_buffer(rows: int, world: int, splits: int, pool_k: int, device) -> torch.Tensor:
    """The exchange buffer fp32 [rows, world * splits * 8 + pool_k]. v2a: no zeroing needed (vp2k_local writes every position of every row)."""
    return torch.empty((rows, world * splits * _FIX + pool_k), dtype=torch.float32, device=device)


def vp2k_state(bs_max: int, valid_width: int, pool_k: int, device) -> dict:
    """v2a caller-owned persistent state (allocate once, e.g. before CUDA-graph capture): shard bitmap int32 [bs_max, ceil(valid_width / 32)] = 0 and the
    previous call's pool int32 [bs_max, pool_k] = -1 (invariant: bitmap row r == the owned bits of prev row r)."""
    nwords = (int(valid_width) + 31) // 32
    return dict(bm=torch.zeros((bs_max, nwords), dtype=torch.int32, device=device),
                prev=torch.full((bs_max, pool_k), -1, dtype=torch.int32, device=device), nwords=nwords, valid_width=int(valid_width))


def vp2k_local(*, logits_shard, temperatures, uniform_samples_final, pool_ids, candidates, q_rows, uniform_samples, rows_per_request, valid_width,
               col_offset, vocab_size, softcap, rank, world, splits, chunk, xbuf, state, block: int = 2048, mut: int = 0):
    """v2a: bitmap update + local for this rank. Writes EVERY position of ``xbuf`` (owned candidate logits, its virtual ranks' fixed fields, 0.0 elsewhere).
    ``pool_ids`` int32 contiguous and ``temperatures`` fp32 [bs] are the caller's (no cast or copy here); ``state`` = vp2k_state(...)."""
    rows, shard_width = logits_shard.shape
    bs = rows // rows_per_request
    K = pool_ids.shape[-1]
    assert pool_ids.shape == (bs, K) and pool_ids.is_contiguous() and pool_ids.dtype == torch.int32
    assert state["prev"].shape[0] >= bs and state["prev"].shape[1] == K and state["valid_width"] == int(valid_width)
    assert q_rows.shape == (bs, rows_per_request - 1, K) and q_rows.is_contiguous() and q_rows.dtype == torch.float32
    assert xbuf.shape == (rows, world * splits * _FIX + K) and xbuf.dtype == torch.float32 and xbuf.stride(1) == 1
    assert logits_shard.stride(1) == 1 and (splits - 1) * chunk < max(shard_width, 1) <= splits * chunk
    nwords = state["nwords"]; bm = state["bm"]
    temps = temperatures.reshape(bs)
    ufin = uniform_samples_final.reshape(bs)
    assert temps.dtype == torch.float32 and temps.is_contiguous() and ufin.is_contiguous()
    cv0 = world * splits * _FIX
    _vp2k_bm_kernel[(bs,)](
        pool_ids, state["prev"], bm, int(valid_width), int(col_offset), nwords,
        K=K, K_P2=triton.next_power_of_2(K), MUT=int(mut), num_warps=8,
    )  # fmt: skip
    _vp2k_local_kernel[(rows, splits)](
        logits_shard, temps, ufin, pool_ids, candidates, q_rows, uniform_samples, bm, xbuf,
        logits_shard.stride(0), candidates.stride(0), uniform_samples.stride(0), xbuf.stride(0), int(valid_width), int(col_offset), int(chunk),
        float(softcap or 0.0), nwords, int(rank) * int(splits), cv0,
        NUM_SLOTS=rows_per_request, K=K, K_P2=triton.next_power_of_2(K), VOCAB=int(vocab_size), BLOCK=min(block, triton.next_power_of_2(chunk)),
        APPLY_SOFTCAP=bool(softcap), SPLITS=int(splits), FIXW_P2=triton.next_power_of_2(max(cv0, 1)), MUT=int(mut), num_warps=4,
    )  # fmt: skip


def vp2k_combine(*, xbuf, candidates, pool_ids, q_rows, uniform_samples, uniform_samples_final, temperatures, vocab_size, world, splits,
                 mismatch_counter: Optional[torch.Tensor] = None, block_verification: bool = False, kb: int = 2048, mut: int = 0, num_warps: int = 16):  # 23:4x: KB 2048 / 16 warps (probe 641a, law 7d8d)
    """(accept_result int64 [bs, 2] = (num_correct_drafts, token), target_predict int64 [bs, gamma + 1]) from the summed exchange buffer."""
    bs, num_slots = candidates.shape
    K = pool_ids.shape[-1]
    rows = bs * num_slots
    ws = int(world) * int(splits)
    assert xbuf.shape == (rows, ws * _FIX + K)
    device = candidates.device
    res = torch.empty((bs, 2), dtype=torch.int64, device=device)
    tp = torch.empty((bs, num_slots), dtype=torch.int64, device=device)
    temps = temperatures.reshape(bs).to(torch.float32).contiguous()
    ufin = uniform_samples_final.reshape(bs).contiguous()
    count = mismatch_counter is not None
    _vp2k_combine_kernel[(bs,)](
        xbuf, candidates, pool_ids.to(torch.int32).contiguous(), q_rows, uniform_samples, ufin, temps, res, tp, mismatch_counter if count else res,
        candidates.stride(0), uniform_samples.stride(0), xbuf.stride(0), ws * _FIX, int(vocab_size),
        WS=ws, WS_P2=triton.next_power_of_2(ws), NUM_SLOTS=num_slots, SLOTS_P2=triton.next_power_of_2(num_slots), K=K, KB=int(kb),
        VOCAB=int(vocab_size), COUNT=count, BLOCK_VERIFY=bool(block_verification), SPLITS=int(splits), MUT=int(mut), num_warps=int(num_warps),
    )  # fmt: skip
    return res, tp
