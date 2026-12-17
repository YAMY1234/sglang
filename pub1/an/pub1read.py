#!/usr/bin/env python3
"""PUB1 p1 readout: out-pub owner stamps + ARD v2 stamps (SGLANG_HCK4_STAMP dumps of the sglang q38fn-rubin-pub1 probe)
-> d, h, the pub tail and the H2 slope, then the pre-registered call (pub1/README.md).
usage: pub1read.py STAMP_DIR [OUT_PREFIX]      (numpy; run on the cluster, prints a short summary)

Dumps per rank k: pub1-r{r}-d{k}-ards.bin int64 [4096][80 CTAs][4] = ARD pts (0 wait return, 1 last poll, 2 B-ready,
15 start), cta = bx + 5 * by; pub1-r{r}-d{k}-pub.bin int64 [8192][40 owner CTAs][8] = out-pub pts (0 epilogue start,
1 MMA done seen, 2 split-K reduce done, 3 warp 0 local store issued, 4..7 warp w last peer store issued);
pub1-r{r}-d{k}.json ctr_before / ctr_after = [ARD calls, pub calls]. All times rank-local globaltimer (ns).

Per ARD call on rank r: x = min over CTAs of pt 0 (pub grid done -> PDL wait return), p = max over CTAs of pt 1.
Paired pub call = the latest pub record on rank r whose s_last < x with x - s_last < 20 us.
  s_cta = max over warps of pts 4..7 (owner CTA's last peer store issued); s_last / s_first = max / min over CTAs.
  d = x - s_last.  hop_x = W method on W = p - x;  hop_s = W method on Ws = p - s_last (direct h);  h = d + hop_x.
  slope: per call hs = (Ws_L + Ws_2nd) / 2 regressed on (d_L + d_2nd) / 2 (H1 landing tied to stores: ~0;
  H2 weak stores drain only at the grid-end flush: ~1)."""
import glob
import json
import os
import sys

import numpy as np

NA, NP, CA, CP = 4096, 8192, 80, 40
D = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "pub1read")
lines = []
BASE = 0


def say(s=""):
    lines.append(s)
    print(s, flush=True)


def st(v, f=3):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return "n 0"
    return (f"n {len(v):6d} mean {v.mean():.{f}f} med {np.median(v):.{f}f} p10 {np.percentile(v, 10):.{f}f} "
            f"p90 {np.percentile(v, 90):.{f}f}")


def load(rank):
    """ARD: seq -> (x, p) us; pub: list of per-call arrays [s_last, s_first, e0, m_min, m_max, r2_max, l3_max,
    s_med, issue_med] us, sorted by s_last."""
    ard, pub = {}, {}
    for js in sorted(glob.glob(os.path.join(D, f"pub1-r{rank}-d*.json"))):
        meta = json.load(open(js))
        base = js[:-5]
        if not (os.path.exists(base + "-ards.bin") and os.path.exists(base + "-pub.bin")):
            continue
        c0, c1 = meta["ctr_before"], meta["ctr_after"]
        seqs = np.arange(max(c1[0] - NA + 64, 0), c0[0] - 1)
        A = np.fromfile(base + "-ards.bin", dtype=np.int64).reshape(NA, CA, 4)[seqs % NA]
        ok = (A[:, :, :2] > 0).all(axis=(1, 2))
        Ag = (A - BASE).astype(np.float64) / 1000.0
        x = Ag[:, :, 0].min(1)
        ok &= Ag[:, :, 0].max(1) - x < 20.0
        p = Ag[:, :, 1].max(1)
        ok &= (p > x) & (p - x < 40.0)
        for s, k, xx, pp in zip(seqs, ok, x, p):
            if k:
                ard[int(s)] = (xx, pp)
        seqs = np.arange(max(c1[1] - NP + 64, 0), c0[1] - 1)
        P = np.fromfile(base + "-pub.bin", dtype=np.int64).reshape(NP, CP, 8)[seqs % NP]
        ok = (P > 0).all(axis=(1, 2))
        Pg = (P - BASE).astype(np.float64) / 1000.0
        sc = Pg[:, :, 4:8].max(2)  # [n, 40] owner CTA's last peer store issued
        e0 = Pg[:, :, 0].min(1)
        ok &= (Pg.max(axis=(1, 2)) - e0 < 60.0)  # one call per slot (a CTA that read a bumped counter mixes slots)
        rec = np.stack([sc.max(1), sc.min(1), e0, Pg[:, :, 1].min(1), Pg[:, :, 1].max(1), Pg[:, :, 2].max(1),
                        Pg[:, :, 3].max(1), np.median(sc, 1), np.median(sc - Pg[:, :, 2], 1)], 1)
        for s, k, rr in zip(seqs, ok, rec):
            if k:
                pub[int(s)] = rr
    pl = np.array([pub[s] for s in sorted(pub)]) if pub else np.zeros((0, 9))
    pl = pl[np.argsort(pl[:, 0])] if len(pl) else pl
    return ard, pl


def hop_est(W, sel=None):
    o = np.sort(W, axis=1)
    floor = np.percentile(o[:, 0], 5)
    if sel is None:
        sel = o[:, 0] > floor + 0.15
    h = (o[sel, 0] + o[sel, 1]) / 2
    return (float(np.median(h)) if sel.sum() > 20 else float("nan")), int(sel.sum()), floor, sel


def main():
    global BASE
    js = glob.glob(os.path.join(D, "pub1-r*-d*.json"))
    if not js:
        say(f"NO DUMPS in {D}")
        return 3
    ranks = sorted({int(os.path.basename(p).split("-")[1][1:]) for p in js})
    t0 = min(json.load(open(p)).get("t", 0.0) for p in js)
    BASE = int(t0 * 1e9) - 10 ** 12 if t0 > 1e9 else 0
    data = {r: load(r) for r in ranks}
    say(f"PUB1 p1 readout {D}; ranks {ranks}")
    pair = {}
    for r in ranks:
        ard, pl = data[r]
        ok = {}
        if len(pl):
            for s, (x, p) in ard.items():
                k = np.searchsorted(pl[:, 0], x) - 1
                if k >= 0 and 0.0 < x - pl[k, 0] < 20.0:
                    ok[s] = (x, p, *pl[k])
        pair[r] = ok
        say(f"  rank {r}: ARD calls {len(ard)}, pub calls {len(pl)}, paired {len(ok)}")
    seqs = sorted(set.intersection(*[set(pair[r]) for r in ranks]))
    say(f"  common paired ARD calls {len(seqs)}")
    if len(seqs) < 50:
        say("TOO FEW CALLS: no verdict")
        return 4
    T = np.array([[pair[r][s] for r in ranks] for s in seqs])  # [n, R, 11]
    x, p, sl, sf, e0, mmin, mmax, r2, l3, smed, iss = (T[..., i] for i in range(11))
    d = x - sl
    say("\n== out-pub (owner CTAs, rank-local, us)")
    say(f"  GEMM: epilogue start -> last MMA done   {st((mmax - e0).ravel())}")
    say(f"  MMA done spread over owners (max-min)    {st((mmax - mmin).ravel())}")
    say(f"  last MMA done -> last reduce done        {st((r2 - mmax).ravel())}")
    say(f"  per-CTA store issue (reduce -> last peer store), call median {st(iss.ravel())}")
    say(f"  last reduce -> last peer store (s_last)  {st((sl - r2).ravel())}")
    say(f"  owner spread s_last - s_first            {st((sl - sf).ravel())}")
    say(f"  owner lag s_last - median s_cta          {st((sl - smed).ravel())}")
    say(f"  d = s_last -> ARD wait return (x)        {st(d.ravel())}; per rank mean {np.round(d.mean(0), 3).tolist()}")
    W = p - x
    hx, nx, flx, sel = hop_est(W)
    say(f"\n== hop (W method)")
    say(f"  hop_x (from ARD wait return): {hx:.3f} us from {nx} calls (W_L floor {flx:.3f}); W per rank mean "
        f"{np.round(W.mean(0), 3).tolist()}; last counts {np.bincount(W.argmin(1), minlength=len(ranks)).tolist()}")
    Ws = p - sl
    hs, ns, _, _ = hop_est(Ws, sel)
    agree = float((Ws.argmin(1) == W.argmin(1))[sel].mean()) if sel.sum() else float("nan")
    say(f"  hop_s (from pub last store, direct h): {hs:.3f} us on the same {ns} calls; L agrees x/s on {agree:.2f}")
    dm = float(np.median(d))
    h = dm + hx
    say(f"  h = d + hop_x = {dm:.3f} + {hx:.3f} = {h:.3f} us   (HCK4 p1 hop_x 1.552; rig 20 KB G40 T32 round 2.45, "
        f"one-way equiv ~2.2; single-pair push 1.53)")
    o = np.argsort(Ws, 1)
    i = np.arange(len(Ws))
    hcall = (Ws[i, o[:, 0]] + Ws[i, o[:, 1]]) / 2
    dcall = (d[i, o[:, 0]] + d[i, o[:, 1]]) / 2
    hsel, dsel = hcall[sel], dcall[sel]
    slope = float(np.polyfit(dsel, hsel, 1)[0]) if len(hsel) > 20 and np.ptp(dsel) > 0 else float("nan")
    q = np.percentile(dsel, [25, 75]) if len(dsel) else [np.nan, np.nan]
    lo, hi = hsel[dsel <= q[0]], hsel[dsel >= q[1]]
    say(f"  H2 slope: per-call hs on d (top two ranks) = {slope:.3f} ({len(hsel)} calls; d IQR {q[0]:.3f}..{q[1]:.3f}; "
        f"hs median low-d quartile {np.median(lo) if len(lo) else np.nan:.3f}, high-d {np.median(hi) if len(hi) else np.nan:.3f})")
    tail = float(np.median(sl - r2))  # tau: last reduce done -> last peer store issued (the publish on the critical path)
    say("\n== call (pre-registered, pub1/README.md)")
    say(f"  tau (last reduce -> last peer store) {tail:.3f}; owner spread {np.median(sl - sf):.3f}; per-CTA issue "
        f"{np.median(iss):.3f}; d {dm:.3f}; hop_x {hx:.3f}; hop_s {hs:.3f}; h {h:.3f}; slope {slope:.2f}")
    if tail >= 0.3 or (np.isfinite(slope) and slope >= 0.5):
        why = []
        if tail >= 0.3:
            why.append(f"pub tail tau {tail:.3f} us >= 0.3 -> publish earlier / fewer store instructions")
        if np.isfinite(slope) and slope >= 0.5:
            why.append(f"slope {slope:.2f} >= 0.5 -> H2 (stores drain at grid end) -> st.relaxed.sys stores (Q1)")
        call = "(a) tail/H2: " + "; ".join(why)
    elif np.isfinite(h) and h <= 1.9:
        call = f"(c) h {h:.3f} <= 1.9: near the single-pair floor -> close with two prices"
    elif np.isfinite(h) and h <= 2.6:
        call = f"(b) landing-dominated: h {h:.3f} in (1.9, 2.6], slope {slope:.2f} < 0.5, tau {tail:.3f} < 0.3 -> store-form rig"
    else:
        call = f"(?) h {h:.3f} > 2.6 with no tail/H2 signal: above the rig's 20 KB round, re-check pairing / clocks"
    say(f"  CALL {call}")
    with open(OUT + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    np.savez_compressed(OUT + ".npz", seqs=np.array(seqs), T=T, ranks=np.array(ranks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
