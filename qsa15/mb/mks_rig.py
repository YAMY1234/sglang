#!/usr/bin/env python3
"""QSA15 MKS rung 1 + 2 rig (1 GPU, container, overlay qsa14b-c1f9eb6f, kernels from $Y/qsa15/src/mks.py).

u_qsamk rung 1: the fused FG + top-k select form's select stage, measured from scores already on chip. Per verify site
a PDL chain of [scorer stub -> top-k -> consumer stub], 12 sites a CUDA graph, then one epoch bump (no PDL):
  S    scorer stub (stores the logits after its wait, as FG's epilogue) -> served SBI (qsa_topk_fast.launch opt 2)
       -> consumer stub (4 x 33 CTAs take their 16 ids after griddepcontrol.wait: the verify split-K's hand-off)
  M    MKS scorer (also cuts each row per CTA and publishes epoch-tagged candidates) -> MKS selector (8-CTA cluster
       a row, gathers the 48 x SLOTS words by polling, SBI's selection, served fallback after a wait) -> consumer (PDL)
  ML   M with tagged ids and the Lamport consumer (rung 2: ids fanned out to 132 CTAs by polling, no PDL wait)
  M40  M with 40 slots a source (CPS 39) instead of 32 (CPS 31)
Data: QSA9 cap3 verify calls (real indexer logits, rows 4) cut to --lens keys, every --every-th call; each call is one
graph replay of 12 sites with the same rows (per-call fast / fallback classes, as qsa13 tkphase). Paired order
S M ML M40 M40 ML M S per rep, L2 flushed (256 MB) before every replay. A second set of graphs with stamps
(%globaltimer) gives per site: scorer RET (its wait returns), selector ids ready, consumer ids in hand.
Exactness: every arm's ids bitwise equal to S's on every call and site (ML: the tagged copy too), plus synthetic
adversarial rows run eagerly. Fallback: MKS from the selector's dbg word; served from capan.model_row (host model).
Kill lines (README): MKB17 literal: ids ready <= 3.0 us after RET (scoring included: not reachable by a stub, both
numbers printed); economic: M - S <= -1.0 us/site on fast calls at 23250 keys and <= 0 at 50000, MKS fallback share
<= served's; rung 2: ML hand-off (ids in hand - ids ready) <= 0.5 us.
usage: mks_rig.py --out RUNDIR [--lens 23250,50000] [--reps 8] [--every 1] [--cap DIR]"""
import argparse
import importlib.util
import json
import os
import statistics as st
import sys
import time

import torch

Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
sys.path.insert(0, Y + "/bin")
sys.path.insert(0, Y + "/qsa15/src")
from rigserved import served  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--cap", default=Y + "/qsa9/cap/cap3")
ap.add_argument("--lens", default="23250,50000")
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--sites", type=int, default=12)
ap.add_argument("--arms", default="S,M,ML,M40")
ap.add_argument("--maxcalls", type=int, default=0)
a = ap.parse_args()
served("S", "SGLANG_TOPK1_FAST=1 SGLANG_TOPK1_OPT=2 SBI block top-k (qsa_topk_fast.launch opt 2, W 65536) as served "
       "by M15 (topx/items/m15.env); scorer and consumer are stubs in every arm")

import mks as MK  # noqa: E402

_sp = importlib.util.spec_from_file_location("capan", Y + "/qsa9/mb/capan.py")
cap_mod = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(cap_mod)
TK, entries, model_row, deal_served = cap_mod.F, cap_mod.entries, cap_mod.model_row, cap_mod.deal_served

dev = torch.device("cuda")
W, K, ROWS, CS = 65536, 512, 4, 48
SLOTS = {"M": 32, "ML": 32, "M40": 40}
ARMS = [x for x in a.arms.split(",") if x]
ORDER = ARMS + ARMS[::-1]
NS = a.sites


class Chain:
    """One arm's 12-site graph (and a stamped twin) over shared inputs src [4, W] fp32 and lens [4] int32."""

    def __init__(self, arm, src, lens, width, ts):
        self.arm, self.width = arm, width
        self.slots = SLOTS.get(arm, 32)
        self.ep = torch.ones(1, dtype=torch.int32, device=dev)
        self.lg = [torch.full((ROWS, W), float("-inf"), device=dev) for _ in range(NS)]
        self.ids = [torch.full((ROWS, K), -7, dtype=torch.int32, device=dev) for _ in range(NS)]
        self.site = [MK.Site(CS, self.slots, dev, self.ep) for _ in range(NS)]
        self.dbg = torch.zeros(NS, ROWS, dtype=torch.int32, device=dev)
        self.ts = torch.zeros(NS, MK.TS_W, dtype=torch.int64, device=dev) if ts else None
        self.src, self.lens = src, lens

    def run(self):
        for i in range(NS):
            t = self.ts[i] if self.ts is not None else None
            s = self.site[i]
            if self.arm == "S":
                MK.score(self.src, self.lens, self.lg[i], s, CS, self.slots, False, self.width, t)
                TK.launch(self.lg[i], self.lens, self.ids[i], opt=2)
                MK.consume(self.ids[i], s, False, t)
            else:
                MK.score(self.src, self.lens, self.lg[i], s, CS, self.slots, True, self.width, t)
                MK.select(self.lg[i], self.lens, self.ids[i], s, CS, self.slots, self.arm == "ML", t, self.dbg[i])
                MK.consume(self.ids[i], s, self.arm == "ML", t)
        MK.bump(self.ep)

    def capture(self, stream):
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.run()
        torch.cuda.synchronize()
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g, stream=stream):
            self.run()
        torch.cuda.synchronize()

    def tagged_ok(self):
        """ML: the tagged copy carries this replay's epoch (bump ran after it: ep - 1) and the same ids."""
        tag = (int(self.ep.item()) - 1) & 0xFFFF
        for i in range(NS):
            tg = self.site[i].tg.view(ROWS, K)
            idv = tg & 0xFFFF
            idv = torch.where(idv == 0xFFFF, torch.full_like(idv, -1), idv)
            if not (bool(((tg >> 16) & 0xFFFF).eq(tag).all()) and torch.equal(idv, self.ids[i])):
                return False
        return True


def stamps(ch):
    """Per site (1..NS-1; site 0 follows the graph start): selector ids ready and consumer ids in hand, us after the
    scorer's RET (median over its CTAs)."""
    t = ch.ts.cpu().double() / 1000.0
    out = {"sel": [], "cons_med": [], "cons_max": [], "hand": []}
    for i in range(1, NS):
        ret = float(t[i, :CS].median())
        # id-holding consumer CTAs only (the tail split takes no ids: mks._cons_kernel)
        con = t[i, MK.TS_CON:MK.TS_CON + 4 * MK.SPL].view(4, MK.SPL)[:, :MK.K // 16].reshape(-1)
        out["cons_med"].append(float(con.median()) - ret)
        out["cons_max"].append(float(con.max()) - ret)
        if ch.arm != "S":
            sel = float(t[i, MK.TS_SEL:MK.TS_SEL + 32].max())
            out["sel"].append(sel - ret)
            out["hand"].append(float(con.median()) - sel)
    return {k: round(st.median(v), 3) for k, v in out.items() if v}


def served_fallback(lg_rows, lens):
    return any(model_row(lg_rows[r], int(lens[r]), deal_served)[0] != "" for r in range(ROWS))


def adversarial(T):
    """Synthetic rows: ties, constants, clamped negatives, local runs, wide magnitudes, short and mixed lengths."""
    g = torch.Generator(device=dev).manual_seed(T)
    out = {}
    r = torch.randn(ROWS, W, generator=g, device=dev)
    out["ties8"] = (torch.randint(0, 8, (ROWS, W), generator=g, device=dev).float(), [T] * ROWS)
    out["const"] = (torch.ones(ROWS, W, device=dev), [T] * ROWS)
    out["neg"] = (-r.abs() - 1.0, [T] * ROWS)
    run = r.clone()
    run[:, 1000:1700] += 50.0
    out["run700"] = (run, [T] * ROWS)
    out["wide"] = (torch.exp(r * 20.0), [T] * ROWS)
    out["zeros90"] = (torch.where(torch.rand(ROWS, W, generator=g, device=dev) < 0.9, torch.zeros_like(r), r.abs()),
                      [T] * ROWS)
    for n in (1, 100, 512, 513, 600):
        out[f"n{n}"] = (r.clone(), [n] * ROWS)
    out["mixed"] = (r.clone(), [T, T - 1, T - 5, 600])
    return out


def run_eager(arm, src, lens, width, slots):
    ep = torch.ones(1, dtype=torch.int32, device=dev)
    site = MK.Site(CS, slots, dev, ep)
    lg = torch.full((ROWS, W), float("-inf"), device=dev)
    ids = torch.full((ROWS, K), -7, dtype=torch.int32, device=dev)
    dbg = torch.zeros(ROWS, dtype=torch.int32, device=dev)
    for _ in range(2):  # second call checks the epoch path (stale words from call 1 carry epoch - 1)
        if arm == "S":
            MK.score(src, lens, lg, site, CS, slots, False, width)
            TK.launch(lg, lens, ids, opt=2)
        else:
            MK.score(src, lens, lg, site, CS, slots, True, width)
            MK.select(lg, lens, ids, site, CS, slots, arm == "ML", None, dbg)
            MK.consume(ids, site, arm == "ML")
        MK.bump(ep)
        torch.cuda.synchronize()
    return ids.clone(), dbg.clone()


def main():
    os.makedirs(a.out, exist_ok=True)
    files = sorted(os.path.join(a.cap, f) for f in os.listdir(a.cap) if f.endswith(".pt"))
    calls = [(f, c["logits"], c["lens"]) for i, (f, c) in enumerate(entries(files)) if i % a.every == 0]
    if a.maxcalls:
        calls = calls[:a.maxcalls]
    print("MKS_SETUP gpu=%s host=%s files=%d calls=%d arms=%s sites=%d reps=%d" % (
        torch.cuda.get_device_name(), os.uname().nodename, len(files), len(calls), ARMS, NS, a.reps), flush=True)
    res = {"calls": [], "adv": {}, "stamps": {}}
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    stream = torch.cuda.Stream()
    for T in [int(x) for x in a.lens.split(",")]:
        t0 = time.time()
        # adversarial rows, eager, every arm vs S
        bad = []
        for ci, (name, (rows, ln)) in enumerate(adversarial(T).items()):
            lens = torch.tensor(ln, dtype=torch.int32, device=dev)
            src = rows.contiguous()
            ref, _ = run_eager("S", src, lens, max(ln), 32)
            for arm in ARMS[1:]:
                ids, dbg = run_eager(arm, src, lens, max(ln), SLOTS[arm])
                if ci == 0:  # names the arm of a later fault
                    print("MKS_EAGER T=%d arm=%s first case synced" % (T, arm), flush=True)
                ok = torch.equal(ids, ref)
                res["adv"]["%d/%s/%s" % (T, name, arm)] = {"eq": ok, "complete": [int(x) & 1 for x in dbg.tolist()]}
                if not ok:
                    bad.append("%s/%s" % (name, arm))
        print("MKS_ADV T=%d cases=%d bad=%d %s" % (T, len(adversarial(T)), len(bad), bad[:8]), flush=True)
        # captured calls, graphs
        src = torch.full((ROWS, W), float("-inf"), device=dev)
        lens = torch.zeros(ROWS, dtype=torch.int32, device=dev)
        chains = {arm: Chain(arm, src, lens, T, False) for arm in ARMS}
        tchains = {arm: Chain(arm, src, lens, T, True) for arm in ARMS}
        first = True
        recs = []
        for f, lg0, ln0 in calls:
            n = min(lg0.shape[1], T)
            src.fill_(float("-inf"))
            src[:, :n] = lg0[:, :n].to(dev)
            lens.copy_(ln0.to(dev).to(torch.int32).clamp(max=T))
            if first:  # capture after the inputs exist (the warm-up runs are real calls)
                for ch in list(chains.values()) + list(tchains.values()):
                    ch.capture(stream)
                first = False
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            tm = {arm: [] for arm in ARMS}
            for _ in range(a.reps):
                for arm in ORDER:
                    flush.fill_(1)
                    ev[0].record()
                    chains[arm].g.replay()
                    ev[1].record()
                    torch.cuda.synchronize()
                    tm[arm].append(ev[0].elapsed_time(ev[1]) * 1000.0 / NS)
            ref = chains["S"].ids
            eq = {arm: all(torch.equal(chains[arm].ids[i], ref[i]) for i in range(NS)) for arm in ARMS[1:]}
            if "ML" in chains:
                eq["ML_tag"] = chains["ML"].tagged_ok()
            fb = {arm: int(sum(1 for r in range(ROWS) if (int(chains[arm].dbg[0, r]) & 1) == 0)) for arm in ARMS[1:]}
            usz = {arm: [(int(chains[arm].dbg[0, r]) >> 4) & 0xFFF for r in range(ROWS)] for arm in ARMS[1:]}
            sfb = served_fallback(chains["S"].lg[0], lens.tolist())
            sp = {}
            for arm in ARMS:
                flush.fill_(1)
                tchains[arm].g.replay()
                torch.cuda.synchronize()
                sp[arm] = stamps(tchains[arm])
            rec = {"call": f, "T": T, "n": int(lens.max()), "t": {k: round(st.median(v), 3) for k, v in tm.items()},
                   "tpair": {k: [round(x, 3) for x in v] for k, v in tm.items()}, "eq": eq, "mks_fb_rows": fb,
                   "usz": usz, "served_fb": sfb, "stamps": sp}
            recs.append(rec)
            if not all(eq.values()):
                print("MKS_MISMATCH T=%d call=%s eq=%s" % (T, f, eq), flush=True)
        res["calls"] += recs
        # summary
        nc = len(recs)
        mism = sum(1 for r in recs if not all(r["eq"].values()))
        sfb = sum(1 for r in recs if r["served_fb"])
        print("MKS_CHECK T=%d calls=%d mismatched_calls=%d served_fallback_calls=%d (%.0f%%)" % (
            T, nc, mism, sfb, 100.0 * sfb / max(nc, 1)), flush=True)
        for arm in ARMS:
            v = [r["t"][arm] for r in recs]
            line = "MKS_BENCH T=%d arm=%s us_site med=%.3f mean=%.3f" % (T, arm, st.median(v), st.mean(v))
            if arm != "S":
                fbc = sum(1 for r in recs if r["mks_fb_rows"][arm] > 0)
                fbr = sum(r["mks_fb_rows"][arm] for r in recs)
                line += " mks_fallback_calls=%d (%.0f%%) rows=%d/%d" % (fbc, 100.0 * fbc / max(nc, 1), fbr, 4 * nc)
            print(line, flush=True)
        for arm in ARMS[1:]:
            fast = [r for r in recs if not r["served_fb"] and r["mks_fb_rows"][arm] == 0]
            d_all = [st.mean(r["tpair"][arm]) - st.mean(r["tpair"]["S"]) for r in recs]
            d_fast = [st.mean(r["tpair"][arm]) - st.mean(r["tpair"]["S"]) for r in fast]
            se = (st.stdev(d_fast) / len(d_fast) ** 0.5) if len(d_fast) > 1 else float("nan")
            print("MKS_DELTA T=%d %s-S us_site fast(n=%d) mean=%.3f se=%.3f | all(n=%d) mean=%.3f" % (
                T, arm, len(fast), st.mean(d_fast) if d_fast else float("nan"), se, nc, st.mean(d_all)), flush=True)
        if "ML" in ARMS and "M" in ARMS:
            d = [st.mean(r["tpair"]["ML"]) - st.mean(r["tpair"]["M"]) for r in recs
                 if r["mks_fb_rows"]["M"] == 0 and r["mks_fb_rows"]["ML"] == 0]
            if d:
                print("MKS_DELTA T=%d ML-M us_site fast(n=%d) mean=%.3f" % (T, len(d), st.mean(d)), flush=True)
        for arm in ARMS:
            keys = sorted({k for r in recs for k in r["stamps"][arm]})
            fast = [r for r in recs if not r["served_fb"] and (arm == "S" or r["mks_fb_rows"][arm] == 0)]
            sm = {k: round(st.median([r["stamps"][arm][k] for r in fast]), 3) for k in keys} if fast else {}
            res["stamps"]["%d/%s" % (T, arm)] = sm
            print("MKS_STAMP T=%d arm=%s fast(n=%d) us_after_scorer_RET %s" % (T, arm, len(fast), sm), flush=True)
        print("MKS_T T=%d t=%.0fs" % (T, time.time() - t0), flush=True)
        json.dump(res, open(os.path.join(a.out, "mks.json"), "w"))
    print("MKS_DONE", flush=True)


main()
