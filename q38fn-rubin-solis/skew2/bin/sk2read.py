#!/usr/bin/env python3
"""SKEW2 readout: sk2read.py STAMP_DIR [--phases STEP_LOG] [--out PREFIX]

Reads the probe's compacted dumps (q38_skew2: sk2-r<rank>-d<k>-fin.bin [n,176] / -ard.bin [4096,7] / .json), joins the
4 ranks' finred records by call seq, puts every stamp on one clock (pairwise symmetric offsets per dump window), and
splits the finred and ARD arrival skew (see skew2/PLAN.md §1-3). Phases (random / agentx prompts) from tp4mb PASS
lines in STEP_LOG. Prints tables; writes PREFIX.npz with the per-site arrays."""
import argparse
import ast
import glob
import json
import os
import re
from datetime import datetime, timezone

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--phases", default="")
ap.add_argument("--out", default="")
ap.add_argument("--ovf", type=int, default=11)
a = ap.parse_args()
W = 4
US = 1e-3  # ns -> us


def load(rank):
    fins, ards = {}, {}
    for js in sorted(glob.glob(os.path.join(a.dir, f"sk2-r{rank}-d*.json"))):
        m = json.load(open(js))
        base = js[:-5]
        f = np.fromfile(base + "-fin.bin", dtype=np.int64).reshape(-1, 176)
        cb, ca = m["ctr_before"][0], m["ctr_after"][0]
        for rec in f:
            seq = int(rec[3])
            if rec[0] == 0 or seq >= cb - 1 or seq in fins:  # torn (written during the copy) or seen
                continue
            fins[seq] = rec
        if os.path.exists(base + "-ard.bin"):
            g = np.fromfile(base + "-ard.bin", dtype=np.int64).reshape(-1, 7)
            for rec in g:
                if rec[0] > 0:
                    ards[int(rec[0])] = rec  # keyed by first wait return (unique per call)
    return fins, ards


R = [load(r) for r in range(W)]
common = sorted(set.intersection(*[set(R[r][0]) for r in range(W)]))
print(f"records per rank {[len(R[r][0]) for r in range(W)]}, joined {len(common)}")
F = np.stack([np.stack([R[r][0][s] for s in common]) for r in range(W)])  # [rank, site, 176]
# globaltimer ~1.8e18 ns: float64 keeps only 256 ns there, so every time column goes relative to B0 in int64 first
B0 = int(F[:, :, 0][F[:, :, 0] > 0].min())
TC = np.r_[0:2, 28:168, 172:176]
F[:, :, TC] = np.where(F[:, :, TC] > 0, F[:, :, TC] - B0, 0)
for r in range(W):
    for k in list(R[r][1]):
        R[r][1][k] = np.where(R[r][1][k] > 0, R[r][1][k] - B0, 0)
hdr = F[:, :, :8]
rows = hdr[0, :, 2] & 0xFF
tids = F[0, :, 8:28].copy().view(np.int32).reshape(-1, 4, 10)
same = np.all(np.stack([F[r, :, 8:28] == F[0, :, 8:28] for r in range(W)]), axis=(0, 2))
nval = F[:, :, 168:172]
ok = (rows == 4) & same & np.all(nval == 10, axis=(0, 2))
print(f"rows==4 {np.mean(rows == 4):.3f}, tids equal on 4 ranks {np.mean(same):.3f}, complete {np.mean(ok):.3f}")
F, tids, hdr = F[:, ok], tids[ok], hdr[:, ok]
S = F.shape[1]
smax = F[:, :, 28:84].reshape(W, S, 4, 14).astype(np.float64)
smin = F[:, :, 84:140].reshape(W, S, 4, 14).astype(np.float64)
pst = F[:, :, 164:168].min(2).astype(np.float64)
dmax = F[:, :, 156:160].max(2).astype(np.float64)
own = tids >> 7  # [S, 4 rows, 10]
# per receiver r, per source w: last / first arrival (lane-0 sampled, max / min over groups, rows, owned slots)
L = np.zeros((W, W, S))
Fi = np.zeros((W, W, S))
V4 = not np.any(smax[:, :, :, :10])  # probe v4: no per-slot stamps; [10 + w] = warp w's first-ready round
wex = F[:, :, 140:156].reshape(W, S, 4, 4).astype(np.float64)  # warp exit max over groups [row][w]
for w in range(W):
    if V4:
        L[:, w] = wex[:, :, :, w].max(2)  # warp w exits one round after rank w's last source
        Fi[:, w] = smin[:, :, :, 10 + w].min(2)
        continue
    m = np.concatenate([own == w, np.zeros((S, 4, 4), bool)], 2)
    m[:, :, 10 + w] = True
    L[:, w] = np.where(m[None], smax, -np.inf).max((2, 3))
    Fi[:, w] = np.where(m[None], smin, np.inf).min((2, 3))
print(f"probe layout {'v4 (warp exits)' if V4 else 'v2/v3 (per-slot rounds)'}")
cens = (Fi <= pst[:, None, :] + 64) if V4 else (L <= pst[:, None, :] + 64)  # seen in the first round: arrival <= poll start
print("censored (source complete at the first poll round), share per receiver:", np.round(cens.mean((1, 2)), 3))
# dump window id per site (offsets can drift): from the entry time, 1 s bins
t0 = hdr[0, :, 0].astype(np.float64)
win = ((t0 - t0.min()) // 1e9).astype(int)
# pairwise symmetric clock offsets o_r - o_0 and link asymmetry dl = lam_remote - lam_local, per window, uncensored sites
off = np.zeros((W, S))
dl_all = []
for wi in np.unique(win):
    sel = (win == wi) & ~cens.any((0, 1))
    if sel.sum() < 20:
        sel = win == wi
    for r in range(1, W):
        A = L[r, 0, sel] - L[0, 0, sel]
        B = L[0, r, sel] - L[r, r, sel]
        off[r, win == wi] = np.median((A - B) / 2)
        dl_all.append(np.median((A + B) / 2))
dl = float(np.median(dl_all))
# closure check: offsets from rank pairs (1,2) vs o_2 - o_1
A = L[2, 1] - L[1, 1]
B = L[1, 2] - L[2, 2]
clos = np.median((A - B) / 2 - (off[2] - off[1]))
print(f"lam_remote - lam_local {dl * US:.3f} us; offset closure (1,2) {clos * US:.3f} us; offsets r1..3 (us, median) "
      f"{[round(float(np.median(off[r])) * US, 2) for r in range(1, W)]}")
Lc = L - off[:, None, :]  # receiver clock -> common clock
Fc = Fi - off[:, None, :]
lat = np.where(np.eye(W, dtype=bool)[:, :, None], 0.0, dl)
arr = (Lc - lat).mean(0)  # [w, S] source completion, common clock (mean over the 4 receivers)
first = (Fc - lat).mean(0)
done = dmax - off  # finred all-sources (max over blocks), common clock [r, S]
# ---- routing load per site and rank
nv = np.stack([np.array([len(set(t[(t >> 7) == w].tolist())) for t in tids.reshape(S, -1)]) for w in range(W)])
nr = np.stack([(own == w).sum((1, 2)) for w in range(W)])
mx = nv.max(0)
print(f"nv per rank mean {nv.mean():.2f}; max-rank nv mean {mx.mean():.2f}; P(max-rank nv >= {a.ovf}) "
      f"{np.mean(mx >= a.ovf):.3f}; distinct experts per site {np.mean([len(set(t.tolist())) for t in tids.reshape(S, -1)]):.2f}")
# ---- ARD: previous exit for the MoE segment, and the ARD sites
ard = [np.stack(sorted(R[r][1].values(), key=lambda x: x[0])) if R[r][1] else None for r in range(W)]
xexit = np.full((W, S), np.nan)
if all(x is not None for x in ard):
    for r in range(W):
        pr = ard[r][:, 5].astype(np.float64)  # last poll return (max over CTAs) = this rank leaves the TP sum
        ent = hdr[r, :, 0].astype(np.float64)
        i = np.searchsorted(pr, ent) - 1
        good = (i >= 0) & (ent - pr[np.clip(i, 0, None)] < 40e3)
        xexit[r, good] = pr[i[good]] - off[r, good]
D = arr - xexit  # MoE segment per rank (common clock; equals the rank-local difference up to dl / 4)
I = first - xexit


def price(x, rm):
    """E[max_w x - max_w (x - (rm - mean rm))] over sites (us/site), nan-safe."""
    adj = x - (rm - np.nanmean(rm, 0))
    return float(np.nanmean(np.nanmax(x, 0) - np.nanmax(adj, 0))) * US


def phase_mask():
    if not a.phases:
        return {"all": np.ones(S, bool)}
    out = {"all": np.ones(S, bool)}
    day = datetime.fromtimestamp(B0 / 1e9, timezone.utc).date()
    wins = []
    for line in open(a.phases):
        m = re.match(r"(\d\d):(\d\d):(\d\d)Z PASS \S+ \d+ \d+ (\w+) (\{.*\})", line.strip())
        if not m:
            continue
        r = ast.literal_eval(m.group(5))
        end = datetime(day.year, day.month, day.day, int(m.group(1)), int(m.group(2)), int(m.group(3)),
                       tzinfo=timezone.utc).timestamp() * 1e9 - B0
        dec = r.get("osl", 2048) * r.get("itl_ms", r.get("itl", 1.0)) * 1e6
        wins.append((m.group(4), end - dec + 0.1e9, end - 0.05e9))
    for src in sorted(set(w[0] for w in wins)):
        msk = np.zeros(S, bool)
        for s_, lo, hi in wins:
            if s_ == src:
                msk |= (t0 >= lo) & (t0 <= hi)
        out[src] = msk
    return out


res = {}
for name, msk in phase_mask().items():
    if msk.sum() < 50:
        print(f"[{name}] {msk.sum()} sites: skipped")
        continue
    x = arr[:, msk]
    d, ii, xe = D[:, msk], I[:, msk], xexit[:, msk]
    fin_mm = float(np.mean(x.max(0) - x.mean(0))) * US
    # load: site-demeaned D on site-demeaned (nv, overflow, rows) of the rank
    nvm, nrm = nv[:, msk].astype(float), nr[:, msk].astype(float)
    ovf = (nvm >= a.ovf).astype(float)
    X = np.stack([nvm - nvm.mean(0), ovf - ovf.mean(0), nrm - nrm.mean(0)], -1).reshape(-1, 3)
    y = (d - np.nanmean(d, 0)).reshape(-1)
    g = np.isfinite(y)
    beta = np.linalg.lstsq(X[g], y[g], rcond=None)[0] if g.sum() > 50 else np.zeros(3)
    load = (X @ beta).reshape(W, -1)
    r2 = 1 - np.nanvar(y[g] - X[g] @ beta) / np.nanvar(y[g]) if g.sum() > 50 else float("nan")
    # Shapley split of max - mean over 4 site-demeaned parts that sum to the arrival spread exactly:
    # exit (when the rank left the ARD), load (D explained by nv / overflow / rows), start (first-arrival time after
    # the exit, minus its own load fit: front + FC engine issue), rest (D residual)
    g2 = np.all(np.isfinite(xe), 0) & np.all(np.isfinite(d), 0)
    xs = x[:, g2]
    cm = lambda z: z - z.mean(0)
    Xi = X.reshape(W, -1, 3)[:, g2].reshape(-1, 3)
    yi = cm(ii[:, g2]).reshape(-1)
    gi = np.isfinite(yi)
    bi = np.linalg.lstsq(Xi[gi], yi[gi], rcond=None)[0] if gi.sum() > 50 else np.zeros(3)
    comp = {"exit": cm(xe[:, g2]), "load": cm(load[:, g2])}
    comp["start"] = cm(ii[:, g2]) - (Xi @ bi).reshape(W, -1)
    comp["rest"] = cm(xs) - comp["exit"] - comp["load"] - comp["start"]
    names = list(comp)
    base = xs.max(0)

    def v(sub):
        z = xs - sum((comp[k] for k in sub), np.zeros_like(xs))
        return float(np.mean(base - z.max(0))) * US

    from itertools import combinations
    from math import factorial
    n = len(names)
    vs = {frozenset(c): v(c) for r_ in range(n + 1) for c in combinations(names, r_)}
    phi = {k: sum(factorial(len(c)) * factorial(n - len(c) - 1) / factorial(n) * (vs[c | {k}] - vs[c])
                  for c in vs if k not in c) for k in names}
    tot = vs[frozenset(names)]
    one = {k: vs[frozenset([k])] for k in names}
    print(f"[{name}] finred sites {msk.sum()} (with exit {g2.sum()}): arrival max-mean {fin_mm:.3f} us/site; "
          f"D max-mean {np.nanmean(np.nanmax(d, 0) - np.nanmean(d, 0)) * US:.3f}; D load fit us/expert "
          f"{beta[0] * US:.3f}, overflow {beta[1] * US:.3f}, per row {beta[2] * US:.3f} (R2 {r2:.2f}); start fit "
          f"{bi[0] * US:.3f} / {bi[1] * US:.3f} / {bi[2] * US:.3f}")
    print(f"   Shapley us/site (sum {tot:.3f}): " + " | ".join(f"{k} {phi[k]:.3f} ({100 * phi[k] / tot:.0f}%)"
                                                        for k in names)
          + f"; x48 us/step: total {48 * tot:.1f}, " + ", ".join(f"{k} {48 * phi[k]:.1f}" for k in names))
    print("   remove-one prices us/site: " + " | ".join(f"{k} {one[k]:.3f}" for k in names)
          + f"; sd per rank-site us: " + ", ".join(f"{k} {np.std(comp[k]) * US:.3f}" for k in names))
    p_load, p_exit, p_issue, p_other, p_loadfree = phi["load"], phi["exit"], phi["start"], phi["rest"], tot - one["load"]
    slow = np.bincount(np.argmax(x, 0), minlength=W) / x.shape[1]
    print(f"   slowest source share per rank {np.round(slow, 3)}; mean D per rank us {np.round(np.nanmean(d, 1) * US, 3)};"
          f" max-rank nv {mx[msk].mean():.2f}, P(>= {a.ovf}) {np.mean(mx[msk] >= a.ovf):.3f}")
    res[name] = dict(n=int(msk.sum()), fin_maxmean=fin_mm, shapley=phi, remove_one=one, tot=tot, beta=(beta * US).tolist(), r2=r2,
                     maxnv=float(mx[msk].mean()), povf=float(np.mean(mx[msk] >= a.ovf)), slow=slow.tolist())
# ARD sites (all phases together and per phase): pair each finred with the next ARD call on every rank
if all(x is not None for x in ard):
    arrA = np.full((W, S), np.nan)
    waitA = np.full((W, S), np.nan)
    for r in range(W):
        wr = ard[r][:, 0].astype(np.float64)  # first CTA past its wait = local pub done
        ref = (dmax[r] if V4 else hdr[r, :, 1]).astype(np.float64)  # v4 has no PDL-wait stamp: all-sources time
        i = np.searchsorted(wr, ref)
        good = (i < len(wr))
        i2 = np.clip(i, 0, len(wr) - 1)
        good &= (wr[i2] - ref < 60e3)
        arrA[r, good] = wr[i2[good]] - off[r, good]
        waitA[r, good] = (ard[r][i2[good], 5] - ard[r][i2[good], 0])
    gA = np.all(np.isfinite(arrA), 0)
    xa = arrA[:, gA]
    da = xa - done[:, gA]
    print(f"ARD sites {gA.sum()}: arrival max-mean {np.mean(xa.max(0) - xa.mean(0)) * US:.3f} us/site; price of finred "
          f"exit offsets {price(xa, done[:, gA]):.3f}; price of attention-segment duration spread "
          f"{price(xa, da):.3f}; rank-local W (poll - wait) mean per rank us {np.round(np.nanmean(waitA, 1) * US, 3)}; "
          f"finred done offsets max-mean {np.mean(done[:, gA].max(0) - done[:, gA].mean(0)) * US:.3f}")
    res["ard"] = dict(n=int(gA.sum()), maxmean=float(np.mean(xa.max(0) - xa.mean(0))) * US,
                      p_exit=price(xa, done[:, gA]), p_dur=price(xa, da))
print("JSON", json.dumps(res))
if a.out:
    np.savez_compressed(a.out, arr=arr, first=first, D=D, xexit=xexit, nv=nv, nr=nr, t0=t0, off=off, done=done)
