# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SVF v1.6 (dv2 DV2R332.9, 12-05 PST, Claude Code, from v1.5 4f9501be; VR200 internal; RIG ONLY until its unit and a rig
arm read it). v1.6 adds D1T, opt-in by SGLANG_DV2_SVF_D1T = 1 (unset, '' or 0: v1.1's decide1, unchanged; other values raise
at import): decide1 runs as _svf_decide1t_kernel (v1.2's T form, KC 1024; same grid, same outputs Pref / RowMS / Tot, same FP32
expressions in the same order, loads restructured so they do not wait on each other) ONLY at the served MID specialization
(top-k 2048, shard group TP 4, SLOTS 8, no softcap: _d1t_spec); anywhere else it declines (one 'DV2_SVF D1T DECLINED' log line)
and runs v1.1's decide1. Why the guard (SVD1U / SVD1X, M): v1.2 changed Tot bits off that specialization (top-k 64, TP 1 / 16)
at temperature 0.7 through single corr elements (max(corr) differed), while every check at the served specialization was
bit-identical; the mechanism is not proven (I: the per-element exp(x / t - m) / s compiles differently in the two kernels).
Why D1T (SVD1 Tier 0, M): v1.1 decide1 walks rows 0..n one after another; T cut 2.2-2.7 us alone and 6.2-6.8 us beside the aux fc
GEMM at 192 rows (E: about -3..-4 us a MID step at bucket 24).

SVF v1.5 (dv2 DV2R332.8, 12-05 PST, Claude Code, from v1.1 67f6a13d; VR200 internal; RIG ONLY until its unit and a rig arm
read it; v1.2 (D1T), v1.3 (D2P form P4) and v1.4 (D2P form P3) failed their units and are NOT in this file). v1.5 adds D2P,
opt-in by SGLANG_DV2_SVF_D2P = 1 (unset, '' or 0: v1.1's decide2, unchanged): decide2 runs as _svf_decide2p_kernel where the
shard has NCH == 10 chunks (the served MID shape: shard 40960 = 163840 / 4, CH 4096); at any other NCH it declines (one
'DV2_SVF D2P DECLINED' log line) and runs v1.1's decide2. _svf_decide2p_kernel (SVD2 form P2) keeps v1.1's FP32 expressions on
the same operands in the same order and v1.1's walk (one conditional block a chunk: stop at the hit chunk, one single-operand
tl.sum a walked chunk), so NumAcc / Owner / Hit / T1 / Cd are bit-identical (SVD2PU3 unit; Cd only where the support ids are
distinct, as v1.1 assumes: with duplicated ids the Cd scatter races in v1.1 itself, SVD2C). It only cuts the serial latency
chain: every load of the accept chain, norm and owner walk is issued up front (v1.1's branches become selects), and the
chunk stats of the chosen row are loaded before the walk. (SVD2C, M: forms with an unconditional register walk, v1.3 / v1.4,
change T1 / hit bits in 4 of the 1617 owned requests of the unit grid (3 on its duplicate-free stress subset); P1 / P2 change none.)
Why (SVD2 Tier 0, M): v1.1 decide2 is 5.7-6.3 us alone; P2 cut 0.64-0.90 us alone and 1.35-1.54 us beside the aux fc GEMM at
128-256 rows (E: about -1..-1.5 us a MID step at bucket 24).
SVF v1.1 (dv2 DV2R332.5, 12-05 PST, Claude Code, from v1 5f50938d; VR200 internal; RIG ONLY until its unit and a rig arm
read it). v1.1 adds STATSPF, opt-in by SGLANG_DV2_SVF_STATS_PF = 1..4 (unset or 0: v1's stats kernel, unchanged): the stats
kernel issues the loads of the next PF chunks before the current chunk's reductions (_svf_stats_pf_kernel). The FP32
expressions and their order are v1's, so Stats / CStat / Cd are bit-identical (SVSTU unit); only the load order moves.
Why (SVST Tier 0, M): v1 walks 10 chunks a row with one load in flight; beside the aux fc GEMM (616 MB stream) each load
waits about a loaded DRAM latency, 33-34 us a call at 192 rows; PF 2 cuts that by 10.8-12.0 us (alone by 1.4 us).
SVF v1 (dv2 DV2R135.9, 12-02 PST, Claude Code, from v0 9f54d18e; VR200 internal; RIG ONLY until its unit and a rig arm
read it). v1 adds the SVTAIL commit (used only when the caller passes commit_candidates; without it v1 runs v0's code):
after the scan kernel, exchange 3 is an all_gather of every rank's bonus candidate ([TP, bs]) and ONE kernel
(_svf_tail_kernel, grid bs) writes bonus = max over ranks, the committed block out_tokens [bs, SLOTS] int64 (drafted tokens
shifted left, 0 in the last column, the bonus at column accept_len) and commit_lens = accept_len + 1 (int32): the values of
v0's amax followed by the served worker's _commit_accept (copy + fill + cast + scatter + add), bit for bit, in one launch.
TAIL_PLANT (harness only): 10 = bonus written at accept_len + 1; 11 = commit_lens = accept_len.

SVF v0 (dv2 DV2R132.28, 12-02 PST, Claude Code; VR200 internal; RIG ONLY until its C-5 unit and a rig arm read it):
svport with the residual-mass pass replaced by a support gather. Same decision formula and uniforms as dv2_svport v2 (aed3f409).

Why it is cheaper (svt1d PROF16, M): of svport's 71.8 us chain only stats and partial read the logits; glue + decide1 + fill +
qtab + partial + total exist to get each row's residual mass sum_v max(a_n p_n(v) - q_n(v), 0) over the shard. Off the q
support (q = 0) the residual is a_n p_n(v); on it, it is a_n p_n(v) - min(a_n p_n(v), q_n(v)). So a rank's share of row n is
  total_n,r = a_n P_n,r - sum over the support ids k in shard r of min(a_n p_n(id_k), q'_k),  P_n,r = s_r exp(m_r - M) / S,
from the stats already gathered plus one gather of TOPK logits a row (not a W-wide pass for all SLOTS rows).
Assumes the TOPK selector ids of a row are distinct (top-k ids are; the served dense scatter_ is itself order-dependent with
duplicates). q' = q where 0 <= q <= 1, else 0 (svport's mask).

Kernels a rank runs (4, vs svport's 9 + 3 glue):
  K1F stats   (grid rows): svport's stats + per-chunk (running max, chunk exp sum) for the owner's walk + the uniform column
                           packed in (column 4, rank 0's is used) + zeroes this call's per-request q chunk buffer.  -> exchange 1
  K2F decide1 (grid bs x (SLOTS-1)): program (b, n) runs the prefix chain through row n (decide1's arithmetic, so Pref /
                           RowMS equal svport's bit for bit), writes Pref[n], RowMS[n] and the rank total of row n by the
                           support gather; n == 0 also writes row SLOTS-1 (RowMS, total = P).                   -> exchange 2
  K45a decide2 (grid bs):  svport's decide2 (uniforms from the gathered column 4 of rank `urank`); the owner walks the chosen
                           row's chunks with chunk mass = a * dense_c - support correction in chunk c (dense_c from K1F's
                           chunk stats, no logit pass), then scatters q' of the support ids in the hit chunk into its
                           zeroed buffer.
  K45b scan   (grid bs):   the owner scans the hit chunk densely: val = max(a p - q', 0) (p on the last row), cumsum against
                           the chunk-local target; others write -1 (rank 0 writes V - 1 when no rank owns the target).
                                                                                                                -> exchange 3 (max)
Rounding fallbacks (only when FP32 totals from the stats and the support sums disagree at the boundary): no chunk hit -> the
last chunk with positive mass and the last positive column in it; hit chunk without a crossing -> its last positive column;
nothing positive -> col0 + valid - 1 (svport's fallback).
Sync: kernel boundaries in stream order only (K1F zeroes, K45a scatters, K45b reads); no flags or in-kernel barriers.
PLANT (harness only, constexpr): 1 drop the last rank's total in the accept mass (K45a); 7 drop support id k = 0 (K2F + K45a);
8 owner + 1 (K45a); 9 a_n off by one in the totals (K2F uses the prefix after row n).
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

CH = 4096
TAIL_PLANT = 0  # unit harness only (module doc)
STATS_PF_WORD = "SGLANG_DV2_SVF_STATS_PF"
STATS_PF = int(os.environ.get(STATS_PF_WORD, "0") or "0")  # STATSPF-WORD
if STATS_PF not in (0, 1, 2, 3, 4):
    raise ValueError("%s must be 0..4, got %r" % (STATS_PF_WORD, os.environ.get(STATS_PF_WORD)))
STATS_PF_CALLS = [0]  # host-side count of PF stats launches (eager or graph capture), read by the unit
_LOG = logging.getLogger(__name__)
_STATS_PF_LOGGED = [False]
# D2P-ADD-BEGIN word
D2P_WORD = "SGLANG_DV2_SVF_D2P"
D2P = int(os.environ.get(D2P_WORD, "0") or "0")  # D2P-WORD
if D2P not in (0, 1):
    raise ValueError("%s must be 0 or 1, got %r" % (D2P_WORD, os.environ.get(D2P_WORD)))
D2P_CALLS = [0]  # host-side count of D2P decide2 launches (eager or graph capture), read by the unit
D2P_DECLINES = [0]  # host-side count of decide2 launches that declined D2P (NCH != 10), read by the unit
_D2P_LOGGED = [False, False]  # engaged, declined
# D2P-ADD-END word
# D1T-ADD-BEGIN word
D1T_WORD = "SGLANG_DV2_SVF_D1T"
D1T = int(os.environ.get(D1T_WORD, "0") or "0")  # D1T-WORD
if D1T not in (0, 1):
    raise ValueError("%s must be 0 or 1, got %r" % (D1T_WORD, os.environ.get(D1T_WORD)))
D1T_KC = 1024  # the T form's search chunk width (SVD1: 1024 beat 512 at 128 / 192 / 256 rows)
D1T_CALLS = [0]  # host-side count of D1T decide1 launches (eager or graph capture), read by the unit
D1T_DECLINES = [0]  # host-side count of decide1 launches that declined D1T (not the served specialization)
_D1T_LOGGED = [False, False]  # engaged, declined


def _d1t_spec(topk, tp, slots, sc):
    """The one specialization D1T engages at: the served MID SVF shape (module doc)."""
    return topk == 2048 and tp == 4 and slots == 8 and not sc  # D1T-SPEC
# D1T-ADD-END word


@triton.jit
def _svf_softcap(x, cap, SOFTCAP: tl.constexpr):
    if SOFTCAP:
        x = x / cap
        x = libdevice.tanh(x)
        x = x * cap
    return x


@triton.jit
def _svf_stats_kernel(
    Shard, Cand, Temp, Uni, UniF, Stats, CStat, Cd,
    s_row, s_cb, s_ub, col0, valid, cap, bs,
    SLOTS: tl.constexpr, CH: tl.constexpr, NCH: tl.constexpr, SOFTCAP: tl.constexpr, ZW: tl.constexpr,
    ZWP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    b = row // SLOTS
    i = row % SLOTS
    t = tl.load(Temp + b).to(tl.float32)
    base = Shard + row * s_row
    m = -float("inf")
    s = 0.0
    for c in range(0, valid, CH):
        offs = c + tl.arange(0, CH)
        mask = offs < valid
        x = _svf_softcap(tl.load(base + offs, mask=mask, other=0.0).to(tl.float32), cap, SOFTCAP)
        z = tl.where(mask, x / t, -float("inf"))
        m_new = tl.maximum(m, tl.max(z, axis=0))
        e = tl.sum(tl.exp(z - m_new), axis=0)
        s = s * tl.exp(m - m_new) + e
        m = m_new
        tl.store(CStat + (row * NCH + c // CH) * 2 + 0, m_new)
        tl.store(CStat + (row * NCH + c // CH) * 2 + 1, e)
    ztok = -float("inf")
    own = 0.0
    if i < SLOTS - 1:
        tok = tl.load(Cand + b * s_cb + i + 1)
        loc = tok - col0
        if (loc >= 0) & (loc < valid):
            xt = _svf_softcap(tl.load(base + loc).to(tl.float32), cap, SOFTCAP)
            ztok = xt / t
            own = 1.0
    g = SLOTS - 1
    nu = bs * g
    ru = row < nu
    u1 = tl.load(Uni + (row // g) * s_ub + row % g, mask=ru, other=0.0)
    u2 = tl.load(UniF + (row - nu), mask=row >= nu, other=0.0)
    tl.store(Stats + row * 5 + 0, m)
    tl.store(Stats + row * 5 + 1, s)
    tl.store(Stats + row * 5 + 2, ztok)
    tl.store(Stats + row * 5 + 3, own)
    tl.store(Stats + row * 5 + 4, tl.where(ru, u1, u2))
    zl = tl.arange(0, ZWP)
    zo = i * ZW + zl
    tl.store(Cd + b * CH + zo, tl.zeros([ZWP], dtype=tl.float32), mask=(zl < ZW) & (zo < CH))


@triton.jit
def _svf_ld(base, k: tl.constexpr, valid, CH: tl.constexpr, NCH: tl.constexpr, LIM: tl.constexpr):
    # chunk k of the row when k < NCH and k < LIM (constexpr), else zeros (no load)
    x = tl.zeros([CH], dtype=base.dtype.element_ty)
    if k < NCH:
        if k < LIM:
            offs = k * CH + tl.arange(0, CH)
            x = tl.load(base + offs, mask=offs < valid, other=0.0)
    return x


@triton.jit
def _svf_stats_pf_kernel(
    Shard, Cand, Temp, Uni, UniF, Stats, CStat, Cd,
    s_row, s_cb, s_ub, col0, valid, cap, bs,
    SLOTS: tl.constexpr, CH: tl.constexpr, NCH: tl.constexpr, SOFTCAP: tl.constexpr, ZW: tl.constexpr,
    ZWP: tl.constexpr, PF: tl.constexpr,
):
    # _svf_stats_kernel with the chunk loop unrolled (NCH = cdiv(W, CH)) and the loads of chunks c + 1 .. c + PF issued
    # before chunk c's reductions; same expressions in the same order, so the same bits.
    row = tl.program_id(0).to(tl.int64)
    b = row // SLOTS
    i = row % SLOTS
    t = tl.load(Temp + b).to(tl.float32)
    base = Shard + row * s_row
    m = -float("inf")
    s = 0.0
    q0 = _svf_ld(base, 0, valid, CH, NCH, PF)
    q1 = _svf_ld(base, 1, valid, CH, NCH, PF)  # STATSPF-Q1
    q2 = _svf_ld(base, 2, valid, CH, NCH, PF)
    q3 = _svf_ld(base, 3, valid, CH, NCH, PF)
    for c in tl.static_range(NCH):
        xr = q0
        q0 = q1
        q1 = q2
        q2 = q3
        nx = _svf_ld(base, c + PF, valid, CH, NCH, NCH + PF)  # STATSPF-NEXT
        if PF == 1:
            q0 = nx
        if PF == 2:
            q1 = nx  # STATSPF-ROT2
        if PF == 3:
            q2 = nx
        if PF == 4:
            q3 = nx
        if c * CH < valid:
            offs = c * CH + tl.arange(0, CH)
            mask = offs < valid
            x = _svf_softcap(xr.to(tl.float32), cap, SOFTCAP)
            z = tl.where(mask, x / t, -float("inf"))  # STATSPF-Z
            m_new = tl.maximum(m, tl.max(z, axis=0))
            e = tl.sum(tl.exp(z - m_new), axis=0)
            s = s * tl.exp(m - m_new) + e
            m = m_new  # STATSPF-M
            tl.store(CStat + (row * NCH + c) * 2 + 0, m_new)
            tl.store(CStat + (row * NCH + c) * 2 + 1, e)  # STATSPF-E
    ztok = -float("inf")
    own = 0.0
    if i < SLOTS - 1:
        tok = tl.load(Cand + b * s_cb + i + 1)
        loc = tok - col0
        if (loc >= 0) & (loc < valid):
            xt = _svf_softcap(tl.load(base + loc).to(tl.float32), cap, SOFTCAP)
            ztok = xt / t
            own = 1.0
    g = SLOTS - 1
    nu = bs * g
    ru = row < nu
    u1 = tl.load(Uni + (row // g) * s_ub + row % g, mask=ru, other=0.0)
    u2 = tl.load(UniF + (row - nu), mask=row >= nu, other=0.0)
    tl.store(Stats + row * 5 + 0, m)
    tl.store(Stats + row * 5 + 1, s)
    tl.store(Stats + row * 5 + 2, ztok)
    tl.store(Stats + row * 5 + 3, own)
    tl.store(Stats + row * 5 + 4, tl.where(ru, u1, u2))
    zl = tl.arange(0, ZWP)
    zo = i * ZW + zl
    tl.store(Cd + b * CH + zo, tl.zeros([ZWP], dtype=tl.float32), mask=(zl < ZW) & (zo < CH))


@triton.jit
def _svf_rowms(StatsAll, rows_total, row, TP: tl.constexpr):
    mm = -float("inf")
    for r in tl.static_range(TP):
        mm = tl.maximum(mm, tl.load(StatsAll + (r * rows_total + row) * 5 + 0))
    ss = 0.0
    zt = 0.0
    for r in tl.static_range(TP):
        mr = tl.load(StatsAll + (r * rows_total + row) * 5 + 0)
        sr = tl.load(StatsAll + (r * rows_total + row) * 5 + 1)
        ss += tl.where(mr > -float("inf"), sr * tl.exp(mr - mm), 0.0)
        own = tl.load(StatsAll + (r * rows_total + row) * 5 + 3)
        zt = tl.where(own > 0.5, tl.load(StatsAll + (r * rows_total + row) * 5 + 2), zt)
    return mm, ss, zt


@triton.jit
def _svf_decide1_kernel(
    StatsAll, Shard, Cand, Qi, Qv, Temp, RowMS, Pref, Tot,
    rows_total, s_row, s_cb, s_qib, s_qis, s_qvb, s_qvs, col0, valid, cap, rank,
    SLOTS: tl.constexpr, TOPK: tl.constexpr, TP: tl.constexpr, SOFTCAP: tl.constexpr, PLANT: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1)
    kk = tl.arange(0, TOPK)
    prefix = 1.0
    a_n = 1.0
    mm_n = 0.0
    ss_n = 1.0
    for i in tl.static_range(SLOTS - 1):
        if i <= n:
            mm, ss, zt = _svf_rowms(StatsAll, rows_total, b * SLOTS + i, TP)
            p = tl.exp(zt - mm) / ss
            tok = tl.load(Cand + b * s_cb + i + 1)
            ids = tl.load(Qi + b * s_qib + i * s_qis + kk)
            qv = tl.load(Qv + b * s_qvb + i * s_qvs + kk).to(tl.float32)
            last = tl.max(tl.where(ids == tok, kk, -1), axis=0)
            q = tl.sum(tl.where(kk == last, qv, 0.0), axis=0)
            q_is_prob = (q > 0.0) & (q <= 1.0)
            a_n = tl.where(i == n, prefix, a_n)
            mm_n = tl.where(i == n, mm, mm_n)
            ss_n = tl.where(i == n, ss, ss_n)
            prefix = tl.where(q_is_prob, tl.minimum(prefix * p / q, 1.0), 0.0)
    tl.store(Pref + b * (SLOTS - 1) + n, prefix)
    row_n = b * SLOTS + n
    tl.store(RowMS + row_n * 2 + 0, mm_n)
    tl.store(RowMS + row_n * 2 + 1, ss_n)
    a_use = a_n
    if PLANT == 9:
        a_use = prefix
    t = tl.load(Temp + b).to(tl.float32)
    ids = tl.load(Qi + b * s_qib + n * s_qis + kk)
    qv = tl.load(Qv + b * s_qvb + n * s_qvs + kk).to(tl.float32)
    loc = ids - col0
    inm = (loc >= 0) & (loc < valid)
    if PLANT == 7:
        inm = inm & (kk != 0)
    x = _svf_softcap(tl.load(Shard + row_n * s_row + loc, mask=inm, other=0.0).to(tl.float32), cap, SOFTCAP)
    p = tl.where(inm, tl.exp(x / t - mm_n) / ss_n, 0.0)
    qq = tl.where((qv >= 0.0) & (qv <= 1.0), qv, 0.0)
    corr = tl.where(inm, tl.minimum(a_use * p, qq), 0.0)
    csum = tl.sum(corr, axis=0)
    mr = tl.load(StatsAll + (rank * rows_total + row_n) * 5 + 0)
    sr = tl.load(StatsAll + (rank * rows_total + row_n) * 5 + 1)
    pr = tl.where(mr > -float("inf"), sr * tl.exp(mr - mm_n), 0.0) / ss_n
    tl.store(Tot + b * SLOTS + n, tl.maximum(a_use * pr - csum, 0.0))
    if n == 0:
        row_l = b * SLOTS + SLOTS - 1
        mm_l, ss_l, zt_l = _svf_rowms(StatsAll, rows_total, row_l, TP)
        tl.store(RowMS + row_l * 2 + 0, mm_l)
        tl.store(RowMS + row_l * 2 + 1, ss_l)
        ml = tl.load(StatsAll + (rank * rows_total + row_l) * 5 + 0)
        sl = tl.load(StatsAll + (rank * rows_total + row_l) * 5 + 1)
        tl.store(Tot + b * SLOTS + SLOTS - 1, tl.where(ml > -float("inf"), sl * tl.exp(ml - mm_l), 0.0) / ss_l)


# D1T-ADD-BEGIN kernels
@triton.jit
def _svf_decide1t_kernel(
    StatsAll, Shard, Cand, Qi, Qv, Temp, RowMS, Pref, Tot,
    rows_total, s_row, s_cb, s_qib, s_qis, s_qvb, s_qvs, col0, valid, cap, rank,
    SLOTS: tl.constexpr, TOPK: tl.constexpr, TP: tl.constexpr, SOFTCAP: tl.constexpr, PLANT: tl.constexpr,
    RP: tl.constexpr, KC: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1)
    kk = tl.arange(0, TOPK)
    row_n = b * SLOTS + n
    # (a) row n's support: needs only row n's stats
    mm_n, ss_n, zt_n = _svf_rowms(StatsAll, rows_total, row_n, TP)
    t = tl.load(Temp + b).to(tl.float32)
    ids_n = tl.load(Qi + b * s_qib + n * s_qis + kk)
    qv_n = tl.load(Qv + b * s_qvb + n * s_qvs + kk).to(tl.float32)
    loc = ids_n - col0
    inm = (loc >= 0) & (loc < valid)
    if PLANT == 7:
        inm = inm & (kk != 0)
    x = _svf_softcap(tl.load(Shard + row_n * s_row + loc, mask=inm, other=0.0).to(tl.float32), cap, SOFTCAP)
    pg = tl.where(inm, tl.exp(x / t - mm_n) / ss_n, 0.0)
    qq = tl.where((qv_n >= 0.0) & (qv_n <= 1.0), qv_n, 0.0)
    # (b) row stats of rows 0..SLOTS-2 as vectors (rows > n masked), sequential over ranks like _svf_rowms
    ri = tl.arange(0, RP)
    live = (ri < SLOTS - 1) & (ri <= n)  # D1T-LIVE
    rowv = b * SLOTS + ri
    mmv = tl.full([RP], -float("inf"), tl.float32)
    for r in tl.static_range(TP):
        mmv = tl.maximum(mmv, tl.load(StatsAll + (r * rows_total + rowv) * 5 + 0, mask=live, other=-float("inf")))
    ssv = tl.zeros([RP], dtype=tl.float32)
    ztv = tl.zeros([RP], dtype=tl.float32)
    for r in tl.static_range(TP):  # D1T-SSORDER
        mr = tl.load(StatsAll + (r * rows_total + rowv) * 5 + 0, mask=live, other=-float("inf"))
        sr = tl.load(StatsAll + (r * rows_total + rowv) * 5 + 1, mask=live, other=0.0)
        ssv += tl.where(mr > -float("inf"), sr * tl.exp(mr - mmv), 0.0)
        own = tl.load(StatsAll + (r * rows_total + rowv) * 5 + 3, mask=live, other=0.0)
        ztv = tl.where(own > 0.5, tl.load(StatsAll + (r * rows_total + rowv) * 5 + 2, mask=live, other=0.0), ztv)  # D1T-ZT
    pv = tl.exp(ztv - mmv) / ssv
    # (c) last position of each row's candidate token in its selector ids; one reduction
    tokv = tl.load(Cand + b * s_cb + ri + 1, mask=ri < SLOTS - 1, other=-1)
    kc = tl.arange(0, KC)
    run = tl.full([RP, KC], -1, tl.int32)
    for c in tl.static_range(TOPK // KC):  # D1T-CHUNKS
        ix = c * KC + kc
        ids = tl.load(Qi + b * s_qib + ri[:, None] * s_qis + ix[None, :], mask=live[:, None], other=-1)
        run = tl.maximum(run, tl.where(ids == tokv[:, None], ix[None, :], -1))
    lastv = tl.max(run, axis=1)
    qg = tl.load(Qv + b * s_qvb + ri * s_qvs + lastv, mask=live & (lastv >= 0), other=0.0).to(tl.float32)
    qp = (qg > 0.0) & (qg <= 1.0)  # D1T-QP
    # (d) the prefix chain through row n
    prefix = 1.0
    a_n = 1.0
    for i in tl.static_range(SLOTS - 1):
        a_n = tl.where(i == n, prefix, a_n)  # D1T-AN
        nv = tl.where(qp, tl.minimum(prefix * pv / qg, 1.0), 0.0)
        nxt = tl.sum(tl.where(ri == i, nv, 0.0), axis=0)  # D1T-ROW
        prefix = tl.where(i <= n, nxt, prefix)  # D1T-KEEP
    tl.store(Pref + b * (SLOTS - 1) + n, prefix)
    tl.store(RowMS + row_n * 2 + 0, mm_n)
    tl.store(RowMS + row_n * 2 + 1, ss_n)
    a_use = a_n
    if PLANT == 9:
        a_use = prefix
    corr = tl.where(inm, tl.minimum(a_use * pg, qq), 0.0)
    csum = tl.sum(corr, axis=0)
    mr = tl.load(StatsAll + (rank * rows_total + row_n) * 5 + 0)
    sr = tl.load(StatsAll + (rank * rows_total + row_n) * 5 + 1)
    pr = tl.where(mr > -float("inf"), sr * tl.exp(mr - mm_n), 0.0) / ss_n
    tl.store(Tot + b * SLOTS + n, tl.maximum(a_use * pr - csum, 0.0))
    if n == 0:
        row_l = b * SLOTS + SLOTS - 1
        mm_l, ss_l, zt_l = _svf_rowms(StatsAll, rows_total, row_l, TP)
        tl.store(RowMS + row_l * 2 + 0, mm_l)
        tl.store(RowMS + row_l * 2 + 1, ss_l)
        ml = tl.load(StatsAll + (rank * rows_total + row_l) * 5 + 0)
        sl = tl.load(StatsAll + (rank * rows_total + row_l) * 5 + 1)
        tl.store(Tot + b * SLOTS + SLOTS - 1, tl.where(ml > -float("inf"), sl * tl.exp(ml - mm_l), 0.0) / ss_l)  # D1T-LAST


# D1T-ADD-END kernels
@triton.jit
def _svf_decide2_kernel(
    TotAll, StatsAll, Pref, RowMS, CStat, Shard, Qi, Qv, Temp, Cd, NumAcc, Owner, Hit, T1,
    bs, rows_total, s_row, s_qib, s_qis, s_qvb, s_qvs, col0, valid, cap, rank, nvc, urank,
    SLOTS: tl.constexpr, TOPK: tl.constexpr, TP: tl.constexpr, CH: tl.constexpr, NCH: tl.constexpr,
    SOFTCAP: tl.constexpr, PLANT: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    g = SLOTS - 1
    num_accept = 0
    for step in tl.static_range(SLOTS - 1, 0, -1):
        if num_accept == 0:
            prefix = tl.load(Pref + b * g + step - 1)
            coin = tl.load(StatsAll + (urank * rows_total + b * g + step - 1) * 5 + 4)
            if coin < prefix:
                accept_prob = prefix
                if (step < SLOTS - 1) & (prefix > 0.0) & (prefix < 1.0):
                    rm = 0.0
                    for r in tl.static_range(TP):
                        if PLANT != 1 or r != TP - 1:
                            rm += tl.load(TotAll + (r * bs + b) * SLOTS + step)
                    accept_prob = rm / (rm + 1.0 - prefix)
                if coin < accept_prob:
                    num_accept = step
    norm = 0.0
    for r in tl.static_range(TP):
        norm += tl.load(TotAll + (r * bs + b) * SLOTS + num_accept)
    tu = tl.load(StatsAll + (urank * rows_total + bs * g + b) * 5 + 4) * norm
    owner = -1
    cum = 0.0
    lt = 0.0
    for r in tl.static_range(TP):
        tr = tl.load(TotAll + (r * bs + b) * SLOTS + num_accept)
        if owner < 0:
            if cum + tr > tu:
                owner = r
                lt = tu - cum
            else:
                cum += tr
    if PLANT == 8:
        if owner >= 0:
            owner = (owner + 1) % TP
    tl.store(NumAcc + b, num_accept)
    tl.store(Owner + b, owner)
    hit = -1
    t1 = 0.0
    if owner == rank:
        n = num_accept
        row = b * SLOTS + n
        mm = tl.load(RowMS + row * 2 + 0)
        ss = tl.load(RowMS + row * 2 + 1)
        t = tl.load(Temp + b).to(tl.float32)
        a = 1.0
        if n > 0:
            a = tl.load(Pref + b * g + n - 1)
        is_last = n == SLOTS - 1
        qrow = tl.minimum(n, SLOTS - 2)
        kk = tl.arange(0, TOPK)
        ids = tl.load(Qi + b * s_qib + qrow * s_qis + kk)
        qv = tl.load(Qv + b * s_qvb + qrow * s_qvs + kk).to(tl.float32)
        loc = ids - col0
        inm = (loc >= 0) & (loc < valid) & (n < SLOTS - 1)
        if PLANT == 7:
            inm = inm & (kk != 0)
        x = _svf_softcap(tl.load(Shard + row * s_row + loc, mask=inm, other=0.0).to(tl.float32), cap, SOFTCAP)
        p = tl.where(inm, tl.exp(x / t - mm) / ss, 0.0)
        qq = tl.where((qv >= 0.0) & (qv <= 1.0), qv, 0.0)
        corr = tl.where(inm, tl.minimum(a * p, qq), 0.0)
        chk = loc // CH
        cw = 0.0
        lastpos = -1
        for c in range(0, nvc):
            if hit < 0:
                mc = tl.load(CStat + (row * NCH + c) * 2 + 0)
                sc = tl.load(CStat + (row * NCH + c) * 2 + 1)
                dense = sc * tl.exp(mc - mm) / ss
                cc = tl.sum(tl.where(inm & (chk == c), corr, 0.0), axis=0)
                tc = tl.where(is_last, dense, a * dense - cc)
                tc = tl.maximum(tc, 0.0)
                lastpos = tl.where(tc > 0.0, c, lastpos)
                if cw + tc > lt:
                    hit = c
                    t1 = lt - cw
                else:
                    cw += tc
        if hit < 0:
            hit = lastpos
            t1 = 3.0e38
        if hit >= 0:
            sm = inm & (chk == hit)
            tl.store(Cd + b * CH + (loc - hit * CH), qq, mask=sm)
    tl.store(Hit + b, hit)
    tl.store(T1 + b, t1)


# D2P-ADD-BEGIN kernels
@triton.jit
def _svf_decide2p_kernel(
    TotAll, StatsAll, Pref, RowMS, CStat, Shard, Qi, Qv, Temp, Cd, NumAcc, Owner, Hit, T1,
    bs, rows_total, s_row, s_qib, s_qis, s_qvb, s_qvs, col0, valid, cap, rank, nvc, urank,
    SLOTS: tl.constexpr, TOPK: tl.constexpr, TP: tl.constexpr, CH: tl.constexpr, NCH: tl.constexpr,
    SOFTCAP: tl.constexpr, PLANT: tl.constexpr,
):
    # _svf_decide2_kernel (v1.1) with its serial latency chain cut; same values, same bits (module doc, SVD2PU3 unit).
    b = tl.program_id(0).to(tl.int64)
    g = SLOTS - 1
    # accept chain on registers: v1.1 stops at the first accepted step from the top; here every step's loads are issued and
    # the first accepted step is kept by a select (v1.1's rm sum order and accept_prob expression)
    ufin = tl.load(StatsAll + (urank * rows_total + bs * g + b) * 5 + 4)
    t = tl.load(Temp + b).to(tl.float32)
    num_accept = 0
    for step in tl.static_range(SLOTS - 1, 0, -1):
        prefix = tl.load(Pref + b * g + step - 1)
        coin = tl.load(StatsAll + (urank * rows_total + b * g + step - 1) * 5 + 4)
        accept_prob = prefix
        if step < SLOTS - 1:  # D2P-LASTSTEP
            rm = 0.0
            for r in tl.static_range(TP):
                if PLANT != 1 or r != TP - 1:
                    rm += tl.load(TotAll + (r * bs + b) * SLOTS + step)
            accept_prob = tl.where((prefix > 0.0) & (prefix < 1.0), rm / (rm + 1.0 - prefix), prefix)  # D2P-APROB
        acc = (coin < prefix) & (coin < accept_prob)
        num_accept = tl.where((num_accept == 0) & acc, step, num_accept)  # D2P-CHAIN
    # norm and owner: v1.1 loads TotAll[r, num_accept] after the chain; here each rank's value is selected from loads issued up front
    norm = 0.0
    for r in tl.static_range(TP):
        tr = tl.load(TotAll + (r * bs + b) * SLOTS + 0)
        for s in tl.static_range(1, SLOTS):
            tr = tl.where(num_accept == s, tl.load(TotAll + (r * bs + b) * SLOTS + s), tr)  # D2P-NORMSEL
        norm += tr
    tu = ufin * norm
    owner = -1
    cum = 0.0
    lt = 0.0
    for r in tl.static_range(TP):
        tr = tl.load(TotAll + (r * bs + b) * SLOTS + 0)
        for s in tl.static_range(1, SLOTS):
            tr = tl.where(num_accept == s, tl.load(TotAll + (r * bs + b) * SLOTS + s), tr)  # D2P-OWNSEL
        if owner < 0:
            if cum + tr > tu:
                owner = r
                lt = tu - cum
            else:
                cum += tr
    if PLANT == 8:
        if owner >= 0:
            owner = (owner + 1) % TP
    tl.store(NumAcc + b, num_accept)
    tl.store(Owner + b, owner)
    hit = -1
    t1 = 0.0
    if owner == rank:
        n = num_accept
        row = b * SLOTS + n
        mm = tl.load(RowMS + row * 2 + 0)
        ss = tl.load(RowMS + row * 2 + 1)
        a = 1.0
        if n > 0:
            a = tl.load(Pref + b * g + n - 1)
        is_last = n == SLOTS - 1
        qrow = tl.minimum(n, SLOTS - 2)
        kk = tl.arange(0, TOPK)
        ids = tl.load(Qi + b * s_qib + qrow * s_qis + kk)
        qv = tl.load(Qv + b * s_qvb + qrow * s_qvs + kk).to(tl.float32)
        loc = ids - col0
        inm = (loc >= 0) & (loc < valid) & (n < SLOTS - 1)
        if PLANT == 7:
            inm = inm & (kk != 0)
        x = _svf_softcap(tl.load(Shard + row * s_row + loc, mask=inm, other=0.0).to(tl.float32), cap, SOFTCAP)
        p = tl.where(inm, tl.exp(x / t - mm) / ss, 0.0)
        qq = tl.where((qv >= 0.0) & (qv <= 1.0), qv, 0.0)
        corr = tl.where(inm, tl.minimum(a * p, qq), 0.0)
        chk = loc // CH
        # v1.1's walk (stops at the hit chunk; one tl.sum a walked chunk) over a static chunk range with the chunk stats loaded first
        cw = 0.0
        lastpos = -1
        for c in tl.static_range(NCH):
            mc = tl.load(CStat + (row * NCH + c) * 2 + 0, mask=c < nvc, other=0.0)  # D2P-MC
            sc = tl.load(CStat + (row * NCH + c) * 2 + 1, mask=c < nvc, other=0.0)  # D2P-SC
            if c < nvc:
                if hit < 0:  # D2P-LIVE
                    dense = sc * tl.exp(mc - mm) / ss
                    cc = tl.sum(tl.where(inm & (chk == c), corr, 0.0), axis=0)  # D2P-CC
                    tc = tl.where(is_last, dense, a * dense - cc)  # D2P-TC
                    tc = tl.maximum(tc, 0.0)
                    lastpos = tl.where(tc > 0.0, c, lastpos)  # D2P-LASTPOS
                    if cw + tc > lt:
                        hit = c
                        t1 = lt - cw  # D2P-T1
                    else:
                        cw += tc
        if hit < 0:
            hit = lastpos
            t1 = 3.0e38
        if hit >= 0:
            sm = inm & (chk == hit)
            tl.store(Cd + b * CH + (loc - hit * CH), qq, mask=sm)  # D2P-CD
    tl.store(Hit + b, hit)
    tl.store(T1 + b, t1)
# D2P-ADD-END kernels


@triton.jit
def _svf_scan_kernel(
    Shard, Cd, RowMS, Pref, Temp, NumAcc, Owner, Hit, T1, Tok,
    s_row, col0, valid, cap, rank, vocab,
    SLOTS: tl.constexpr, CH: tl.constexpr, SOFTCAP: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    owner = tl.load(Owner + b)
    tok = -1
    if (owner < 0) & (rank == 0):
        tok = vocab - 1
    if owner == rank:
        n = tl.load(NumAcc + b)
        hit = tl.load(Hit + b)
        t1 = tl.load(T1 + b)
        tok = col0 + valid - 1
        if hit >= 0:
            row = b * SLOTS + n
            mm = tl.load(RowMS + row * 2 + 0)
            ss = tl.load(RowMS + row * 2 + 1)
            t = tl.load(Temp + b).to(tl.float32)
            a = 1.0
            if n > 0:
                a = tl.load(Pref + b * (SLOTS - 1) + n - 1)
            lane = tl.arange(0, CH)
            offs = hit * CH + lane
            mask = offs < valid
            x = _svf_softcap(tl.load(Shard + row * s_row + offs, mask=mask, other=0.0).to(tl.float32), cap, SOFTCAP)
            p = tl.where(mask, tl.exp(x / t - mm) / ss, 0.0)
            q = tl.load(Cd + b * CH + lane)
            diff = a * p - q
            val = tl.where(n == SLOTS - 1, p, tl.where(diff > 0.0, diff, 0.0))
            val = tl.where(mask, val, 0.0)
            cs = tl.cumsum(val, axis=0)
            mk = (cs > t1).to(tl.int32)
            anym = tl.max(mk, axis=0)
            first = tl.argmax(mk, axis=0)
            lastp = tl.max(tl.where(val > 0.0, lane, -1), axis=0)
            j = tl.where(anym > 0, first, lastp)
            tok = tl.where(j >= 0, col0 + hit * CH + j, col0 + valid - 1)
    tl.store(Tok + b, tok.to(tl.int64))


@triton.jit
def _svf_tail_kernel(TokAll, NA, Cand, Bonus, Out, CLen, bs, s_cb, TP: tl.constexpr, SLOTS: tl.constexpr,
                     SP: tl.constexpr, PLANT: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    best = tl.load(TokAll + b)
    for r in tl.static_range(1, TP):
        best = tl.maximum(best, tl.load(TokAll + r * bs + b))
    na = tl.load(NA + b)
    j = tl.arange(0, SP)
    nxt = tl.load(Cand + b * s_cb + j + 1, mask=j < SLOTS - 1, other=0).to(tl.int64)
    at = na
    if PLANT == 10:
        at = na + 1
    tl.store(Out + b * SLOTS + j, tl.where(j == at, best, nxt), mask=j < SLOTS)
    tl.store(Bonus + b, best)
    cl = na + 1
    if PLANT == 11:
        cl = na
    tl.store(CLen + b, cl.to(tl.int32))


def _np2(x):
    return 1 << (int(x) - 1).bit_length()


def shard_accept_fused(*, shards, col0s, valids, temperatures, candidates, candidate_ids, q_rows, uniform_samples,
                       uniform_samples_final, softcap, vocab, gather, amax, plant=0, urank=0, dbg=None,
                       commit_candidates=None):
    """Same contract as dv2_svport.shard_accept: shards / col0s / valids list the ranks this process runs (the real path
    passes one); gather(list of per-rank tensors) -> [TP, ...] in rank order; amax(list) -> elementwise max over ranks.
    The uniforms are packed into exchange 1 (column 4), so a caller passes its own draws and every rank decides on rank
    `urank`'s (0). Returns (accept_len int32 [bs], bonus int64 [bs]) of the first listed rank; v1: with commit_candidates
    (the [bs, SLOTS] candidates of the first listed rank) it returns (accept_len, bonus, out_tokens int64 [bs, SLOTS],
    commit_lens int32 [bs]) from gather + _svf_tail_kernel instead of amax + the caller's commit."""
    bs, slots = candidates.shape
    topk = candidate_ids.shape[-1]
    assert topk & (topk - 1) == 0 and slots >= 3
    dev = candidates.device
    rows = bs * slots
    temps = temperatures.reshape(-1).to(torch.float32).contiguous()
    assert temps.numel() == bs
    W = shards[0].shape[1]
    nch = triton.cdiv(W, CH)
    sc = softcap is not None
    capv = float(softcap) if sc else 1.0
    plant = int(plant)
    uni = uniform_samples
    unif = uniform_samples_final.reshape(-1)
    zw = triton.cdiv(CH, slots)
    zwp = _np2(zw)
    nw_k = 8 if topk >= 1024 else 4
    stats, cstats, cds = [], [], []
    for sh, c0, va in zip(shards, col0s, valids):
        st = torch.empty((rows, 5), dtype=torch.float32, device=dev)
        cst = torch.empty((rows, nch, 2), dtype=torch.float32, device=dev)
        cd = torch.empty((bs, CH), dtype=torch.float32, device=dev)
        if STATS_PF:  # STATSPF-DISPATCH
            _svf_stats_pf_kernel[(rows,)](sh, candidates, temps, uni, unif, st, cst, cd, sh.stride(0), candidates.stride(0),
                                          uni.stride(0), c0, va, capv, bs, SLOTS=slots, CH=CH, NCH=nch, SOFTCAP=sc,
                                          ZW=zw, ZWP=zwp, PF=int(STATS_PF), num_warps=8)
            STATS_PF_CALLS[0] += 1
            if not _STATS_PF_LOGGED[0]:
                _STATS_PF_LOGGED[0] = True
                _LOG.warning("DV2_SVF STATSPF ENGAGED pf=%d width=%d rows=%d (dv2_svport_fuse v1.1)", int(STATS_PF), W, rows)
        else:
            _svf_stats_kernel[(rows,)](sh, candidates, temps, uni, unif, st, cst, cd, sh.stride(0), candidates.stride(0),
                                       uni.stride(0), c0, va, capv, bs, SLOTS=slots, CH=CH, NCH=nch, SOFTCAP=sc, ZW=zw,
                                       ZWP=zwp, num_warps=8)
        stats.append(st)
        cstats.append(cst)
        cds.append(cd)
    stats_all = gather(stats)  # [TP, rows, 5]
    tp = stats_all.shape[0]
    tots, prefs, rowmss = [], [], []
    for sh, c0, va in zip(shards, col0s, valids):
        rank = c0 // W
        rowms = torch.empty((rows, 2), dtype=torch.float32, device=dev)
        pref = torch.empty((bs, slots - 1), dtype=torch.float32, device=dev)
        tot = torch.empty((bs, slots), dtype=torch.float32, device=dev)
        # D1T-ADD-BEGIN dispatch
        if D1T and _d1t_spec(topk, tp, slots, sc):  # D1T-DISPATCH
            _svf_decide1t_kernel[(bs, slots - 1)](stats_all, sh, candidates, candidate_ids, q_rows, temps, rowms, pref, tot,
                                                  rows, sh.stride(0), candidates.stride(0), candidate_ids.stride(0),
                                                  candidate_ids.stride(1), q_rows.stride(0), q_rows.stride(1), c0, va,
                                                  capv, rank, SLOTS=slots, TOPK=topk, TP=tp, SOFTCAP=sc, PLANT=plant,
                                                  RP=_np2(slots - 1), KC=min(D1T_KC, topk), num_warps=nw_k)
            D1T_CALLS[0] += 1
            if not _D1T_LOGGED[0]:
                _D1T_LOGGED[0] = True
                _LOG.warning("DV2_SVF D1T ENGAGED kc=%d topk=%d tp=%d slots=%d (dv2_svport_fuse v1.6)", D1T_KC, topk, tp,
                             slots)
        else:
            if D1T:  # D1T-DECLINE
                D1T_DECLINES[0] += 1
                if not _D1T_LOGGED[1]:
                    _D1T_LOGGED[1] = True
                    _LOG.warning("DV2_SVF D1T DECLINED topk=%d tp=%d slots=%d softcap=%d (needs 2048 / 4 / 8 / 0) "
                                 "(dv2_svport_fuse v1.6)", topk, tp, slots, int(sc))
        # D1T-ADD-END dispatch
            _svf_decide1_kernel[(bs, slots - 1)](stats_all, sh, candidates, candidate_ids, q_rows, temps, rowms, pref, tot,
                                                 rows, sh.stride(0), candidates.stride(0), candidate_ids.stride(0),
                                                 candidate_ids.stride(1), q_rows.stride(0), q_rows.stride(1), c0, va, capv,
                                                 rank, SLOTS=slots, TOPK=topk, TP=tp, SOFTCAP=sc, PLANT=plant,
                                                 num_warps=nw_k)
        tots.append(tot)
        prefs.append(pref)
        rowmss.append(rowms)
    tot_all = gather(tots)  # [TP, bs, slots]
    toks, nas, hits = [], [], []
    for j, (sh, c0, va) in enumerate(zip(shards, col0s, valids)):
        rank = c0 // W
        nvc = triton.cdiv(va, CH)
        na = torch.empty((bs,), dtype=torch.int32, device=dev)
        owner = torch.empty((bs,), dtype=torch.int32, device=dev)
        hit = torch.empty((bs,), dtype=torch.int32, device=dev)
        t1 = torch.empty((bs,), dtype=torch.float32, device=dev)
        # D2P-ADD-BEGIN dispatch
        if D2P and nch == 10:  # D2P-DISPATCH
            _svf_decide2p_kernel[(bs,)](tot_all, stats_all, prefs[j], rowmss[j], cstats[j], sh, candidate_ids, q_rows, temps,
                                        cds[j], na, owner, hit, t1, bs, rows, sh.stride(0), candidate_ids.stride(0),
                                        candidate_ids.stride(1), q_rows.stride(0), q_rows.stride(1), c0, va, capv, rank, nvc,
                                        int(urank), SLOTS=slots, TOPK=topk, TP=tp, CH=CH, NCH=nch, SOFTCAP=sc, PLANT=plant,
                                        num_warps=nw_k)
            D2P_CALLS[0] += 1
            if not _D2P_LOGGED[0]:
                _D2P_LOGGED[0] = True
                _LOG.warning("DV2_SVF D2P ENGAGED nch=%d topk=%d tp=%d width=%d (dv2_svport_fuse v1.5)", nch, topk, tp, W)
        else:
            if D2P:  # D2P-DECLINE
                D2P_DECLINES[0] += 1
                if not _D2P_LOGGED[1]:
                    _D2P_LOGGED[1] = True
                    _LOG.warning("DV2_SVF D2P DECLINED nch=%d (needs 10) width=%d (dv2_svport_fuse v1.5)", nch, W)
        # D2P-ADD-END dispatch
            _svf_decide2_kernel[(bs,)](tot_all, stats_all, prefs[j], rowmss[j], cstats[j], sh, candidate_ids, q_rows, temps,
                                       cds[j], na, owner, hit, t1, bs, rows, sh.stride(0), candidate_ids.stride(0),
                                       candidate_ids.stride(1), q_rows.stride(0), q_rows.stride(1), c0, va, capv, rank, nvc,
                                       int(urank), SLOTS=slots, TOPK=topk, TP=tp, CH=CH, NCH=nch, SOFTCAP=sc, PLANT=plant,
                                       num_warps=nw_k)
        tk = torch.empty((bs,), dtype=torch.int64, device=dev)
        _svf_scan_kernel[(bs,)](sh, cds[j], rowmss[j], prefs[j], temps, na, owner, hit, t1, tk, sh.stride(0), c0, va,
                                capv, rank, vocab, SLOTS=slots, CH=CH, SOFTCAP=sc, num_warps=8)
        toks.append(tk)
        nas.append(na)
        hits.append(hit)
    if dbg is not None:
        dbg["tot"] = tot_all.clone()
        dbg["pref"] = prefs[0].clone()
        dbg["tok"] = [t.clone() for t in toks]
        dbg["hit"] = [h.clone() for h in hits]
        dbg["na_ranks"] = [a.clone() for a in nas]
    if commit_candidates is not None:
        cand = commit_candidates
        assert tuple(cand.shape) == (bs, slots) and cand.stride(1) == 1
        tok_all = gather(toks[:1])  # [TP, bs] int64, exchange 3
        bonus = torch.empty((bs,), dtype=torch.int64, device=dev)
        out_tokens = torch.empty((bs, slots), dtype=torch.int64, device=dev)
        commit_lens = torch.empty((bs,), dtype=torch.int32, device=dev)
        _svf_tail_kernel[(bs,)](tok_all, nas[0], cand, bonus, out_tokens, commit_lens, bs, cand.stride(0),
                                TP=int(tok_all.shape[0]), SLOTS=slots, SP=_np2(slots), PLANT=int(TAIL_PLANT), num_warps=1)
        return nas[0], bonus, out_tokens, commit_lens
    bonus = amax(toks)
    return nas[0], bonus
