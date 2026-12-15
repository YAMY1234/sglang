# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_DV2_SVPORT kernels v2 QTAB (dv2 DV2R131.8: QSEL 2 / 3 replace the per-chunk static loop over all TOPK
ids with a per-row id -> k table; QSEL 1 = v1). From v1 (dv2 DV2R129.31, from v0 20ca7006 of DV2R129.28: _svp_val skips the q select pass for draft ids
outside the chunk; outputs bitwise to v0; VR200 internal; RIG ONLY): the T=1 block-verification accept of the DFlash v2
selector run on the attn-TP vocabulary shards of the verify logits, without gathering them.

Served path (R4 E16, CR): finish_deferred_gather (all-gather of the bf16 shards [tp, rows, W] + softcap to fp32 [rows, V]),
SoftmaxTemp, the dense q scatter and chain_speculative_sampling_triton(block_verification=True) on rank 0's decision.
This path, per rank on its own shard (columns [rank * W, rank * W + valid)):
  K1 stats     (grid rows):        softcap, z = x / T, online max / sum of exp over the shard, and z of the draft token this
                                   row verifies when this rank owns it.                                  -> exchange 1
  K2 decide1   (grid bs):          per row global max M and sum S (ranks in order), p(draft token), the stock prefix chain.
  K3 partials  (grid bs x 8 x NCH): for every row n a final row could be, per 4096 chunk of the shard: sum and last cumsum of
                                   val_n = max(a_n p_n - q_n, 0) (a_0 = 1, a_n = prefix_n), val_7 = p_7.
  K3b totals   (grid bs):          the shard total of each row: chunk sums added in chunk order.          -> exchange 2
  K4 decide2   (grid bs):          totals over ranks in rank order; the stock backward decision with residual mass(step) =
                                   total(step); norm = total(accept); u * norm located in rank order -> owner rank, local
                                   target.
  K5 scan      (grid bs):          the owner walks its chunks (stock walk: last cumsum against the target) and scans one chunk
                                   for the token; others write -1 (rank 0 writes V - 1 when no rank holds the target, the
                                   stock fallback).                                                         -> exchange 3 (max)
The uniforms are rank 0's (the caller passes them; every rank must use the same). Same algorithm as the served kernel in
exact arithmetic; the FP32 sums run over shards and chunks in a different order (not bitwise: judged by C-5).
Exchanges are callables so a 1-GPU harness can run the ranks in one process: gather(t) -> [tp, *t.shape], amax(t) -> t.
svt1d (dv2 DV2R131.10): the served default is QSEL 2 (SVQ2 PASS, gpool rhea 20261201-135025-dv2-svq2-90c3);
SGLANG_DV2_SVPORT_QSEL=1 runs the v1 loop (A/B only); a caller that passes qsel keeps its value.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

CH = 4096
QSEL_DEFAULT = int(os.environ.get("SGLANG_DV2_SVPORT_QSEL", "2") or 2)
assert QSEL_DEFAULT in (1, 2), "SGLANG_DV2_SVPORT_QSEL must be 1 or 2"


@triton.jit
def _svp_softcap(x, cap, SOFTCAP: tl.constexpr):
    if SOFTCAP:
        x = x / cap
        x = libdevice.tanh(x)
        x = x * cap
    return x


@triton.jit
def _svp_stats_kernel(
    Shard, Cand, Temp, Stats,
    s_row, s_cb, col0, valid, cap,
    SLOTS: tl.constexpr, CH: tl.constexpr, SOFTCAP: tl.constexpr,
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
        x = _svp_softcap(tl.load(base + offs, mask=mask, other=0.0).to(tl.float32), cap, SOFTCAP)
        z = tl.where(mask, x / t, -float("inf"))
        m_new = tl.maximum(m, tl.max(z, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(z - m_new), axis=0)
        m = m_new
    ztok = -float("inf")
    own = 0.0
    if i < SLOTS - 1:
        tok = tl.load(Cand + b * s_cb + i + 1)
        loc = tok - col0
        if (loc >= 0) & (loc < valid):
            xt = _svp_softcap(tl.load(base + loc).to(tl.float32), cap, SOFTCAP)
            ztok = xt / t
            own = 1.0
    tl.store(Stats + row * 4 + 0, m)
    tl.store(Stats + row * 4 + 1, s)
    tl.store(Stats + row * 4 + 2, ztok)
    tl.store(Stats + row * 4 + 3, own)


@triton.jit
def _svp_decide1_kernel(
    StatsAll, Cand, Qi, Qv, RowMS, Pref,
    rows_total, s_cb, s_qib, s_qis, s_qvb, s_qvs,
    SLOTS: tl.constexpr, TOPK: tl.constexpr, TP: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    kk = tl.arange(0, TOPK)
    prefix = 1.0
    for i in tl.static_range(SLOTS):
        row = b * SLOTS + i
        mm = -float("inf")
        for r in tl.static_range(TP):
            mm = tl.maximum(mm, tl.load(StatsAll + (r * rows_total + row) * 4 + 0))
        ss = 0.0
        zt = 0.0
        for r in tl.static_range(TP):
            mr = tl.load(StatsAll + (r * rows_total + row) * 4 + 0)
            sr = tl.load(StatsAll + (r * rows_total + row) * 4 + 1)
            ss += tl.where(mr > -float("inf"), sr * tl.exp(mr - mm), 0.0)
            own = tl.load(StatsAll + (r * rows_total + row) * 4 + 3)
            zt = tl.where(own > 0.5, tl.load(StatsAll + (r * rows_total + row) * 4 + 2), zt)
        tl.store(RowMS + row * 2 + 0, mm)
        tl.store(RowMS + row * 2 + 1, ss)
        if i < SLOTS - 1:
            p = tl.exp(zt - mm) / ss
            tok = tl.load(Cand + b * s_cb + i + 1)
            ids = tl.load(Qi + b * s_qib + i * s_qis + kk)
            qv = tl.load(Qv + b * s_qvb + i * s_qvs + kk).to(tl.float32)
            last = tl.max(tl.where(ids == tok, kk, -1), axis=0)
            q = tl.sum(tl.where(kk == last, qv, 0.0), axis=0)
            q_is_prob = (q > 0.0) & (q <= 1.0)
            prefix = tl.where(q_is_prob, tl.minimum(prefix * p / q, 1.0), 0.0)
            tl.store(Pref + b * (SLOTS - 1) + i, prefix)


@triton.jit
def _svp_val(Shard, Qi, Qv, RowMS, Pref, Temp, b, n, c, s_row, s_qib, s_qis, s_qvb, s_qvs, col0, valid, cap, Tab, NTAB,
             SLOTS: tl.constexpr, TOPK: tl.constexpr, CH: tl.constexpr, SOFTCAP: tl.constexpr, QSEL: tl.constexpr,
             MUT: tl.constexpr):
    row = b * SLOTS + n
    mm = tl.load(RowMS + row * 2 + 0)
    ss = tl.load(RowMS + row * 2 + 1)
    t = tl.load(Temp + b).to(tl.float32)
    offs = c * CH + tl.arange(0, CH)
    mask = offs < valid
    x = _svp_softcap(tl.load(Shard + row * s_row + offs, mask=mask, other=0.0).to(tl.float32), cap, SOFTCAP)
    p = tl.where(mask, tl.exp(x / t - mm) / ss, 0.0)
    a = 1.0
    if n > 0:
        a = tl.load(Pref + b * (SLOTS - 1) + n - 1)
    qrow = tl.minimum(n, SLOTS - 2)
    if QSEL == 1:
        q_val = tl.zeros([CH], dtype=tl.float32)
        lo = c * CH
        for k in tl.static_range(TOPK):
            idk = tl.load(Qi + b * s_qib + qrow * s_qis + k) - col0
            # v1 (dv2 DV2R129.31): the select pass runs only for a draft id inside this chunk (about 1 of 32 ids a chunk);
            # an id outside it never matches offs, so q_val is the v0 value bit for bit.
            if (idk >= lo) & (idk < lo + CH):
                qk = tl.load(Qv + b * s_qvb + qrow * s_qvs + k).to(tl.float32)
                q_val = tl.where(offs == idk, qk, q_val)
    else:
        # v2 QTAB (dv2 DV2R131.8): the table holds, per shard column, the last k whose id is that column (-1: none), the k
        # v1's loop leaves in q_val. Lanes >= valid read -1 (q 0); v1 may set them, but val masks them to 0 in both forms.
        kt = tl.load(Tab + (b * (SLOTS - 1) + qrow) * NTAB + offs, mask=mask, other=-1)
        if MUT == 1:
            kt = tl.where(kt >= 0, TOPK - 1 - kt, kt)
        q_val = tl.load(Qv + b * s_qvb + qrow * s_qvs + kt, mask=kt >= 0, other=0.0).to(tl.float32)
    q_val = tl.where((q_val >= 0.0) & (q_val <= 1.0), q_val, 0.0)
    diff = a * p - q_val
    val = tl.where(n == SLOTS - 1, p, tl.where(diff > 0.0, diff, 0.0))
    val = tl.where(mask, val, 0.0)
    return val, offs


@triton.jit
def _svp_partial_kernel(
    Shard, Qi, Qv, RowMS, Pref, Temp, CSum, CLast,
    s_row, s_qib, s_qis, s_qvb, s_qvs, col0, valid, cap, Tab, NTAB,
    SLOTS: tl.constexpr, TOPK: tl.constexpr, CH: tl.constexpr, NCH: tl.constexpr, SOFTCAP: tl.constexpr,
    QSEL: tl.constexpr, MUT: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1)
    c = tl.program_id(2)
    val, offs = _svp_val(Shard, Qi, Qv, RowMS, Pref, Temp, b, n, c, s_row, s_qib, s_qis, s_qvb, s_qvs, col0, valid, cap,
                         Tab, NTAB, SLOTS, TOPK, CH, SOFTCAP, QSEL, MUT)
    tl.store(CSum + (b * SLOTS + n) * NCH + c, tl.sum(val, axis=0))
    tl.store(CLast + (b * SLOTS + n) * NCH + c, tl.max(tl.cumsum(val, axis=0), axis=0))


@triton.jit
def _svp_total_kernel(CSum, Tot, SLOTS: tl.constexpr, NCH: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    for n in tl.static_range(SLOTS):
        acc = 0.0
        for c in range(0, NCH):
            acc += tl.load(CSum + (b * SLOTS + n) * NCH + c)
        tl.store(Tot + b * SLOTS + n, acc)


@triton.jit
def _svp_decide2_kernel(
    TotAll, Pref, Uni, UniF, NumAcc, Owner, LocalT,
    bs, s_ub,
    SLOTS: tl.constexpr, TP: tl.constexpr, PLANT: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    num_accept = 0
    for step in tl.static_range(SLOTS - 1, 0, -1):
        if num_accept == 0:
            prefix = tl.load(Pref + b * (SLOTS - 1) + step - 1)
            coin = tl.load(Uni + b * s_ub + step - 1)
            if coin < prefix:
                accept_prob = prefix
                if (step < SLOTS - 1) & (prefix > 0.0) & (prefix < 1.0):
                    rm = 0.0
                    for r in tl.static_range(TP):
                        if PLANT != 1 or r != TP - 1:  # PLANT 1 (harness only): drop the last rank's partial
                            rm += tl.load(TotAll + (r * bs + b) * SLOTS + step)
                    accept_prob = rm / (rm + 1.0 - prefix)
                if coin < accept_prob:
                    num_accept = step
    norm = 0.0
    for r in tl.static_range(TP):
        norm += tl.load(TotAll + (r * bs + b) * SLOTS + num_accept)
    tu = tl.load(UniF + b) * norm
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
    tl.store(NumAcc + b, num_accept)
    tl.store(Owner + b, owner)
    tl.store(LocalT + b, lt)


@triton.jit
def _svp_scan_kernel(
    Shard, Qi, Qv, RowMS, Pref, Temp, CSum, CLast, NumAcc, Owner, LocalT, Tok,
    s_row, s_qib, s_qis, s_qvb, s_qvs, col0, valid, cap, rank, vocab, Tab, NTAB,
    SLOTS: tl.constexpr, TOPK: tl.constexpr, CH: tl.constexpr, NCH: tl.constexpr, SOFTCAP: tl.constexpr,
    QSEL: tl.constexpr, MUT: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    owner = tl.load(Owner + b)
    tok = -1
    if (owner < 0) & (rank == 0):
        tok = vocab - 1
    if owner == rank:
        n = tl.load(NumAcc + b)
        t = tl.load(LocalT + b)
        cum = 0.0
        hit = -1
        for c in range(0, NCH):
            if hit < 0:
                if cum + tl.load(CLast + (b * SLOTS + n) * NCH + c) > t:
                    hit = c
                else:
                    cum += tl.load(CSum + (b * SLOTS + n) * NCH + c)
        tok = col0 + valid - 1
        if hit >= 0:
            val, offs = _svp_val(Shard, Qi, Qv, RowMS, Pref, Temp, b, n, hit, s_row, s_qib, s_qis, s_qvb, s_qvs, col0,
                                 valid, cap, Tab, NTAB, SLOTS, TOPK, CH, SOFTCAP, QSEL, MUT)
            total = cum + tl.cumsum(val, axis=0)
            m = total > t
            tok = col0 + hit * CH + tl.argmax(m.to(tl.int32), axis=0)
    tl.store(Tok + b, tok.to(tl.int64))


@triton.jit
def _svp_qtab_kernel(Qi, Tab, s_qib, s_qis, col0, valid, NTAB,
                     SLOTS: tl.constexpr, TOPK: tl.constexpr, MUT: tl.constexpr, CLEAN: tl.constexpr):
    """v2 QTAB (dv2 DV2R131.8), grid bs * (SLOTS - 1): one q row's TOPK draft ids into its table row. CLEAN 0: atomic max of k at
    each in-shard id column (equal ids: the largest k, the one v1's loop keeps; deterministic). CLEAN 1: -1 back at the same
    columns (every writer stores -1), so a caller-owned table is all -1 again for the next call."""
    pid = tl.program_id(0).to(tl.int64)
    b = pid // (SLOTS - 1)
    i = pid % (SLOTS - 1)
    kk = tl.arange(0, TOPK)
    loc = tl.load(Qi + b * s_qib + i * s_qis + kk) - col0
    if MUT == 2:
        m = (loc >= 0) & (loc < valid - 1)
    else:
        m = (loc >= 0) & (loc < valid)
    ptr = Tab + pid * NTAB + loc
    if CLEAN:
        tl.store(ptr, tl.full([TOPK], -1, tl.int32), mask=m)
    else:
        if MUT == 1:
            key = (TOPK - 1 - kk).to(tl.int32)
        else:
            key = kk.to(tl.int32)
        tl.atomic_max(ptr, key, mask=m)


def _rec(ev, key):
    if ev is not None:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        ev.setdefault(key, []).append(e)


def shard_accept(*, shards, col0s, valids, temperatures, candidates, candidate_ids, q_rows, uniform_samples,
                 uniform_samples_final, softcap, vocab, gather, amax, plant=0, qsel=None, mut=0, qtabs=None, ev=None, dbg=None):
    """Runs the ranks in `shards` (a list: one entry per rank this process runs; the real path passes one). Returns
    (accept_len int32 [bs], bonus int64 [bs]) of the first listed rank (all ranks compute the same).
    shards[r]: bf16 / fp32 [bs * SLOTS, W] (row stride any, columns contiguous); gather(list of per-rank tensors) ->
    [TP, ...] (all ranks' entries in rank order); amax(list of per-rank tensors) -> elementwise max over ranks."""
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
    tp = None
    stats = []
    for sh, c0, va in zip(shards, col0s, valids):
        st = torch.empty((rows, 4), dtype=torch.float32, device=dev)
        _svp_stats_kernel[(rows,)](sh, candidates, temps, st, sh.stride(0), candidates.stride(0), c0, va, capv,
                                   SLOTS=slots, CH=CH, SOFTCAP=sc, num_warps=8)
        stats.append(st)
    stats_all = gather(stats)  # [TP, rows, 4]
    tp = stats_all.shape[0]
    rowms = torch.empty((rows, 2), dtype=torch.float32, device=dev)
    pref = torch.empty((bs, slots - 1), dtype=torch.float32, device=dev)
    _svp_decide1_kernel[(bs,)](stats_all, candidates, candidate_ids, q_rows, rowms, pref, rows, candidates.stride(0),
                               candidate_ids.stride(0), candidate_ids.stride(1), q_rows.stride(0), q_rows.stride(1),
                               SLOTS=slots, TOPK=topk, TP=tp, num_warps=1)
    tots, keep, tabs = [], [], []
    ntab = nch * CH
    qsel = QSEL_DEFAULT if qsel is None else int(qsel)
    assert qsel in (1, 2, 3) and int(mut) in (0, 1, 2)
    for j, (sh, c0, va) in enumerate(zip(shards, col0s, valids)):
        if j == 0:
            _rec(ev, "b0")
        if qsel == 1:
            tab = torch.empty((1,), dtype=torch.int32, device=dev)
        else:
            if qsel == 2:
                tab = torch.full((bs * (slots - 1), ntab), -1, dtype=torch.int32, device=dev)
            else:
                tab = qtabs[j]
                assert tab.dtype == torch.int32 and tab.shape[0] >= bs * (slots - 1) and tab.shape[1] == ntab and tab.is_contiguous()
            _svp_qtab_kernel[(bs * (slots - 1),)](candidate_ids, tab, candidate_ids.stride(0), candidate_ids.stride(1), c0, va,
                                                  ntab, SLOTS=slots, TOPK=topk, MUT=int(mut), CLEAN=0, num_warps=4)
        tabs.append(tab)
        if j == 0:
            _rec(ev, "b1")
        csum = torch.empty((bs, slots, nch), dtype=torch.float32, device=dev)
        clast = torch.empty((bs, slots, nch), dtype=torch.float32, device=dev)
        _svp_partial_kernel[(bs, slots, nch)](sh, candidate_ids, q_rows, rowms, pref, temps, csum, clast, sh.stride(0),
                                              candidate_ids.stride(0), candidate_ids.stride(1), q_rows.stride(0),
                                              q_rows.stride(1), c0, va, capv, tab, ntab, SLOTS=slots, TOPK=topk, CH=CH,
                                              NCH=nch, SOFTCAP=sc, QSEL=qsel, MUT=int(mut), num_warps=8)
        if j == 0:
            _rec(ev, "p1")
        tot = torch.empty((bs, slots), dtype=torch.float32, device=dev)
        _svp_total_kernel[(bs,)](csum, tot, SLOTS=slots, NCH=nch, num_warps=1)
        tots.append(tot)
        keep.append((csum, clast))
    tot_all = gather(tots)  # [TP, bs, slots]
    na = torch.empty((bs,), dtype=torch.int32, device=dev)
    owner = torch.empty((bs,), dtype=torch.int32, device=dev)
    lt = torch.empty((bs,), dtype=torch.float32, device=dev)
    _svp_decide2_kernel[(bs,)](tot_all, pref, uniform_samples, uniform_samples_final, na, owner, lt, bs,
                               uniform_samples.stride(0), SLOTS=slots, TP=tp, PLANT=plant, num_warps=1)
    toks = []
    for j, (sh, c0, va) in enumerate(zip(shards, col0s, valids)):
        rank = c0 // W
        csum, clast = keep[j]
        tk = torch.empty((bs,), dtype=torch.int64, device=dev)
        if j == 0:
            _rec(ev, "s0")
        _svp_scan_kernel[(bs,)](sh, candidate_ids, q_rows, rowms, pref, temps, csum, clast, na, owner, lt, tk,
                                sh.stride(0), candidate_ids.stride(0), candidate_ids.stride(1), q_rows.stride(0),
                                q_rows.stride(1), c0, va, capv, rank, vocab, tabs[j], ntab, SLOTS=slots, TOPK=topk, CH=CH,
                                NCH=nch, SOFTCAP=sc, QSEL=qsel, MUT=int(mut), num_warps=8)
        if j == 0:
            _rec(ev, "s1")
        toks.append(tk)
    if qsel == 3:
        for j, (c0, va) in enumerate(zip(col0s, valids)):
            _svp_qtab_kernel[(bs * (slots - 1),)](candidate_ids, tabs[j], candidate_ids.stride(0), candidate_ids.stride(1), c0, va,
                                                  ntab, SLOTS=slots, TOPK=topk, MUT=int(mut), CLEAN=1, num_warps=4)
    if dbg is not None:
        dbg["csum"] = [k[0].clone() for k in keep]
        dbg["clast"] = [k[1].clone() for k in keep]
        dbg["tok"] = [t.clone() for t in toks]
        dbg["tot"] = tot_all.clone()
    bonus = amax(toks)
    return na, bonus
