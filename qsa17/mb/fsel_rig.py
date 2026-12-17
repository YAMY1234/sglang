#!/usr/bin/env python3
"""QSA17 S4 rung 1 rig (1 GPU, container f13 + overlay qsa14b-c1f9eb6f + the M15 qsa_topk_fast / cluster_topk /
fold_score(_fg) and fsel_s4 mounted by tkq17.sh): the fused QSA select cluster (FSEL, srt/.../qsa/fsel_s4.py) against
the served M15 chain.

Part A (FG mode, synthetic layer state with real indexer weights, QSA11 make()): per verify site a PDL chain
  delay(H)  head start: the next kernel's pre-wait runs while it spins H ns (the qkv / idxq GEMM in the server)
  S         served FG C48 PV3 HQ (fold_score_fg) -> served SBI (qsa_topk_fast.launch opt 2) -> consumer stub
  F16/F24   FSEL fg (C16 SMAX12 SL64 / C24 SMAX8-12 SL48: FG body, local cut, st.async exchange, select) -> consumer
consumer stub = fsel_s4.consume: 4 x 33 CTAs take their 16 ids after griddepcontrol.wait (the split-K hand-off).
12 sites (12 layers' weights and states) a CUDA graph, one graph per (arm, H) plus a stamped twin; paired order
S F16 F24 F24 F16 S per rep, L2 flushed (512 MB) before every replay.
Exactness (eager, cloned states, 4 group boundaries per length): FSEL logits / ring / rope / compressed k bitwise to
S, ids of complete rows bitwise to S's SBI ids; after the timed replays the graph ids again (complete rows).
Part B (lg mode, QSA9 cap3 real indexer logits cut to --lglens keys; QSA15 MKS rig form, no head start):
  S        MKS scorer stub (qsa15 mks.py frozen as qsa17/src/mks15.py, mks off) -> served SBI -> consumer stub
  L16/L24  FSEL lg (scores loaded from the captured logits before the wait) -> consumer stub
  fallback share (rows FSEL cannot close: the served SBI would run), exactness of complete rows on every call and on
  QSA15's adversarial rows (FG contract: a group's last row is its longest; 'mixed' is ascending here).
Lines: FSEL_SETUP, FSEL_CHECK, FSEL_BENCH, FSEL_DELTA, FSEL_STAMP, FSEL_LITERAL, FSEL_ECON, FSEL_LG_*, FSEL_DONE.
Kill lines (qsa17/README.md §3): literal (MKB17): F ids ready <= 3.0 us after RET (median over sites) - printed, not
gating; economic (QSA15 precedent): F - S graph time per site at 23250 keys, H 3000 and 8000: PASS <= -1.0 us/site,
KILL > -0.5; plus exactness (any complete-row mismatch kills) and fallback share on cap3 <= 20% of calls (a
fallback site costs ~+3 us against S: above ~25% the fast-call gain no longer clears the -1.0 line).
usage: fsel_rig.py --out RUNDIR [--lcs 23250,35000] [--heads 3000,8000] [--reps 30] [--partb 1] [--lglens 23250]"""
import argparse
import importlib.util
import json
import math
import os
import statistics as st
import sys
import time

import torch

Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
sys.path.insert(0, Y + "/bin")
from rigserved import served  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="/model")
ap.add_argument("--cap", default=Y + "/qsa9/cap/cap3")
ap.add_argument("--lcs", default="23250,35000")
ap.add_argument("--heads", default="3000,8000")
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--sites", type=int, default=12)
ap.add_argument("--check", type=int, default=1)
ap.add_argument("--parta", type=int, default=1)
ap.add_argument("--partb", type=int, default=1)
ap.add_argument("--lglens", default="23250")
ap.add_argument("--lgreps", type=int, default=8)
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--maxcalls", type=int, default=0)
a = ap.parse_args()
served("S", "SGLANG_QSA11_FG=1 FG C48 PV3 HQ (fold_score_fg) -> SGLANG_TOPK1_FAST=1 SGLANG_TOPK1_OPT=2 SBI "
       "(qsa_topk_fast.launch opt 2, W 65536) as served by M15 sglang cde51381 (topx/items/m15.env); the consumer "
       "stub stands in for the verify split-K's PDL hand-off in every arm")

from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as TK  # noqa: E402
from sglang.srt.layers.attention.qsa import fold_score_fg as FG  # noqa: E402
from sglang.srt.layers.attention.qsa import fsel_s4 as FS  # noqa: E402

dev = torch.device("cuda")
torch.cuda.set_device(0)
FP8 = torch.float8_e4m3fn
W, K, ROWS, NS = 65536, 512, 4, a.sites
RD, D, R, MAXP = 64, 128, 4, 4096
TSF = 48 * 16  # FG's per-CTA marks (slot 2 = after the wait)
os.makedirs(a.out, exist_ok=True)
res = {"meta": vars(a), "A": {}, "B": {}}


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def med(v):
    return round(st.median(v), 3) if v else float("nan")


# ---------------------------------------------------------------- Part A state (QSA11 mb_fs11.py make())
def load_weights(model, nl):
    from safetensors import safe_open
    idx = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
    pre = "model.language_model.layers."
    lids = sorted({int(k[len(pre):].split(".")[0]) for k in idx
                   if k.startswith(pre) and k.endswith("indexer.index_qk_proj.weight")})
    out = []
    for i in range(nl):
        lid = lids[i % len(lids)]
        w = {}
        for nm in ("index_qk_proj", "q_layernorm", "k_layernorm"):
            key = f"{pre}{lid}.self_attn.indexer.{nm}.weight"
            with safe_open(os.path.join(model, idx[key]), "pt", device="cuda") as f:
                w[nm] = f.get_tensor(key)
        out.append((lid, w))
    return out


theta, maxpos = 1e7, 4 * 36000 + 64
inv = 1.0 / (theta ** (torch.arange(0, RD, 2, device=dev, dtype=torch.float32) / RD))
ang = torch.arange(maxpos, device=dev, dtype=torch.float32)[:, None] * inv[None, :]
cos_sin = torch.cat([ang.cos(), ang.sin()], 1).contiguous()
axis_map = torch.tensor([i % 3 for i in range(RD // 2)], dtype=torch.int32, device=dev)
scale = math.sqrt(128)


def make(w, lc_last, boundary=1, seed=1):
    """One layer's state: 4 verify rows at positions P .. P + 3; the row at `boundary` closes compressed index
    lc_last - 1 (QSA11 make(), one request; qk from a torch bf16 GEMM: both arms read the same qk)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    n = 4
    d = dict(w=w, n=n)
    P = 4 * lc_last - 1 - boundary
    S_ = P + 8 + 16
    x = torch.randn(n, w["index_qk_proj"].shape[1], device=dev, generator=g).to(torch.bfloat16)
    d["qk"] = (x @ w["index_qk_proj"].t()).contiguous()
    kstd = float(d["qk"][:, 512:].float().std()) or 1.0
    pages = MAXP + 8
    ring = (torch.randn(S_, D, device=dev, generator=g) * kstd).to(torch.bfloat16)
    rope = torch.zeros(S_, 3, dtype=torch.int64, device=dev)
    pos = torch.zeros(3, n, dtype=torch.int64, device=dev)
    cloc = torch.zeros(n, dtype=torch.int64, device=dev)
    gl = torch.zeros(n, R, dtype=torch.int32, device=dev)
    wl = torch.zeros(n, dtype=torch.int32, device=dev)
    L = torch.zeros(n, dtype=torch.int32, device=dev)
    pt = torch.zeros(n, MAXP, dtype=torch.int32, device=dev)
    offs = (0, 5, 11)
    ar = torch.arange(S_, device=dev)
    perm = torch.randperm(pages - 1, device=dev, generator=g).to(torch.int32)[:MAXP] + 1
    for a_ in range(3):
        rope[:, a_] = (ar - offs[a_]).clamp(min=0)
    for t in range(4):
        p = P + t
        pt[t] = perm
        cloc[t] = p
        for a_ in range(3):
            pos[a_, t] = max(p - offs[a_], 0)
        gl[t] = torch.tensor([p - 3 + m for m in range(R)], dtype=torch.int32)
        L[t] = (p + 1) // 4
        if (p + 1) % 4 == 0:
            c = (p + 1) // 4 - 1
            wl[t] = int(perm[c // 16]) * 16 + c % 16
    d.update(ring=ring, rope=rope, pos=pos, cloc=cloc, gl=gl, wl=wl, L=L, pt=pt, P=P)
    d["ck"] = torch.randn(pages * 16, D, device=dev, generator=g).to(FP8)
    d["kc"] = d["ck"].view(pages, 16, 1, D)
    return d


def clone_state(d):
    e = dict(d)
    for k in ("ring", "rope", "ck"):
        e[k] = d[k].clone()
    e["kc"] = e["ck"].view(d["kc"].shape)
    return e


def fg_args(d, lg):
    w = d["w"]
    return (d["qk"], d["pos"], cos_sin, axis_map, w["q_layernorm"], d["cloc"], d["ring"], d["rope"], 1e-6, d["gl"],
            w["k_layernorm"], d["wl"], d["ck"], 1e-6, d["kc"], d["pt"], d["L"], lg, scale, 512)


def variants(lc):
    """FSEL builds that hold lc keys in one cluster (SMAX <= 12: key tiles + select buffers < 232 KB)."""
    out = {}
    for name, c, sl in (("F16", 16, 64), ("F24", 24, 48)):
        sm = FS.smax_for(lc, c)
        if sm <= 12:
            out[name] = (c, sm, sl)
    return out


def run_S(d, lg, ids, sink, tsfg=None, tsc=None):
    FG.fold_score(*fg_args(d, lg), ctas=48, nt=512, hq=True, pv=3, ts=tsfg)
    TK.launch(lg, d["L"], ids, opt=2)
    FS.consume(ids, sink, tsc)


def run_F(d, var, lg, ids, dbg, sink, ts=None):
    c, sm, sl = var
    FS.fsel(*fg_args(d, lg), ids, dbg, c=c, smax=sm, slots=sl, ts=ts)
    FS.consume(ids, sink, ts)


def cmp_rows(iS, iF, dbg):
    """(complete rows, complete rows whose ids differ)."""
    comp = [r for r in range(ROWS) if int(dbg[r]) & 1]
    bad = [r for r in comp if not torch.equal(iS[r], iF[r])]
    return comp, bad


def check_a(Ws, lc):
    out, fails = [], 0
    for b in (0, 1, 2, 3):
        d0 = make(Ws[b % len(Ws)][1], lc, b, seed=100 + b + lc % 97)
        A = clone_state(d0)
        lgA = torch.full((ROWS, W), float("nan"), device=dev)
        iA = torch.full((ROWS, K), -7, dtype=torch.int32, device=dev)
        sink = torch.zeros(4, dtype=torch.int32, device=dev)
        run_S(A, lgA, iA, sink)
        for name, var in variants(lc).items():
            B = clone_state(d0)
            lgB = torch.full((ROWS, W), float("nan"), device=dev)
            iB = torch.full((ROWS, K), -7, dtype=torch.int32, device=dev)
            dbg = torch.zeros(ROWS, dtype=torch.int32, device=dev)
            run_F(B, var, lgB, iB, dbg, sink)
            torch.cuda.synchronize()
            glen = [int(v) for v in d0["L"].tolist()]
            neq = sum(int((lgA[r, :glen[r]].view(torch.int32) != lgB[r, :glen[r]].view(torch.int32)).sum())
                      for r in range(ROWS))
            comp, bad = cmp_rows(iA, iB, dbg)
            r = dict(lc=lc, b=b, arm=name, logit_neq=neq, complete=len(comp), ids_bad=bad,
                     ring_eq=bool(torch.equal(A["ring"][4:].view(torch.int16), B["ring"][4:].view(torch.int16))),
                     rope_eq=bool(torch.equal(A["rope"][4:], B["rope"][4:])),
                     ck_eq=bool(torch.equal(A["ck"][1:].view(torch.uint8), B["ck"][1:].view(torch.uint8))),
                     dbg=[hex(int(x)) for x in dbg.tolist()])
            r["ok"] = neq == 0 and not bad and r["ring_eq"] and r["rope_eq"] and r["ck_eq"]
            fails += 0 if r["ok"] else 1
            out.append(r)
            if not r["ok"]:
                log("FSEL_BAD", json.dumps(r))
    return out, fails


class ChainA:
    """One (arm, H) graph over NS sites; every arm has its own logits / ids, the layer states are shared (both arms
    write the same ring / rope / compressed-k values: checked by check_a)."""

    def __init__(self, arm, var, states, H, ts):
        self.arm, self.var, self.states, self.H = arm, var, states, H
        self.lg = [torch.full((ROWS, W), float("nan"), device=dev) for _ in range(NS)]
        self.ids = [torch.full((ROWS, K), -7, dtype=torch.int32, device=dev) for _ in range(NS)]
        self.dbg = torch.zeros(NS, ROWS, dtype=torch.int32, device=dev)
        self.sink = torch.zeros(4, dtype=torch.int32, device=dev)
        self.ts = torch.zeros(NS, FS.TS_W + TSF, dtype=torch.int64, device=dev) if ts else None

    def run(self):
        for i in range(NS):
            d = self.states[i]
            FS.delay(d["qk"], self.sink, self.H)
            t = self.ts[i] if self.ts is not None else None
            if self.arm == "S":
                run_S(d, self.lg[i], self.ids[i], self.sink, None if t is None else t[FS.TS_W:],
                      None if t is None else t[:FS.TS_W])
            else:
                run_F(d, self.var, self.lg[i], self.ids[i], self.dbg[i], self.sink, None if t is None else t[:FS.TS_W])

    def capture(self, stream):
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.run()
        torch.cuda.synchronize()
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g, stream=stream):
            self.run()
        torch.cuda.synchronize()


def stamps_a(ch):
    """Per site 1..NS-1, us after RET (median over the scoring CTAs' wait returns)."""
    t = ch.ts.cpu().double() / 1000.0
    o = {k: [] for k in ("cons_med", "cons_max", "ret_spread", "fg_end", "epi", "push", "inbox", "ids", "pre_exp")}
    for i in range(1, NS):
        con = t[i, FS.TS_CON:FS.TS_CON + 4 * FS.SPL]
        if ch.arm == "S":
            tf = t[i, FS.TS_W:].view(48, 16)
            rets = tf[:, 2]
            ret = float(rets.median())
            o["fg_end"].append(float(tf[:, 4].max()) - ret)
        else:
            c = ch.var[0]
            rets = t[i, FS.TS_RET:FS.TS_RET + c]
            ret = float(rets.median())
            o["epi"].append(float(t[i, FS.TS_EPI:FS.TS_EPI + c].max()) - ret)
            o["push"].append(float(t[i, FS.TS_PUSH:FS.TS_PUSH + c].max()) - ret)
            o["inbox"].append(float(t[i, FS.TS_INB:FS.TS_INB + 4].max()) - ret)
            o["ids"].append(float(t[i, FS.TS_IDS:FS.TS_IDS + 4].max()) - ret)
            o["pre_exp"].append(float(t[i, FS.TS_PRE:FS.TS_PRE + c].max()) - float(rets.min()))
        o["ret_spread"].append(float(rets.max() - rets.min()))
        o["cons_med"].append(float(con.median()) - ret)
        o["cons_max"].append(float(con.max()) - ret)
    return {k: med(v) for k, v in o.items() if v}


def part_a(Ws, flush, stream):
    for lc in [int(x) for x in a.lcs.split(",") if x]:
        t0 = time.time()
        vs = variants(lc)
        arms = ["S"] + list(vs)
        order = arms + arms[::-1]
        log("FSEL_SETUP part=A lc=%d arms=%s variants=%s sites=%d reps=%d heads=%s" % (lc, arms, vs, NS, a.reps,
                                                                                      a.heads))
        if a.check:
            rows, fails = check_a(Ws, lc)
            res["A"]["check/%d" % lc] = rows
            print("FSEL_CHECK part=A lc=%d cases=%d fails=%d complete_rows=%s" % (
                lc, len(rows), fails, {r["arm"]: sum(x["complete"] for x in rows if x["arm"] == r["arm"])
                                       for r in rows}), flush=True)
        states = [make(Ws[i % len(Ws)][1], lc, 1 + i % 3, seed=7 + i) for i in range(NS)]
        for H in [int(x) for x in a.heads.split(",") if x]:
            ch = {arm: ChainA(arm, vs.get(arm), states, H, False) for arm in arms}
            tch = {arm: ChainA(arm, vs.get(arm), states, H, True) for arm in arms}
            for c in list(ch.values()) + list(tch.values()):
                c.capture(stream)
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            tm = {arm: [] for arm in arms}
            for _ in range(a.reps):
                for arm in order:
                    flush.fill_(1)
                    ev[0].record()
                    ch[arm].g.replay()
                    ev[1].record()
                    torch.cuda.synchronize()
                    tm[arm].append(ev[0].elapsed_time(ev[1]) * 1000.0 / NS)
            eq, fbr = {}, {}
            for arm in arms[1:]:
                bad, comp = 0, 0
                for i in range(NS):
                    cr, br = cmp_rows(ch["S"].ids[i], ch[arm].ids[i], ch[arm].dbg[i])
                    comp += len(cr)
                    bad += len(br)
                eq[arm] = bad
                fbr[arm] = ROWS * NS - comp
            sp = {}
            for arm in arms:
                vals = []
                for _ in range(5):
                    flush.fill_(1)
                    tch[arm].g.replay()
                    torch.cuda.synchronize()
                    vals.append(stamps_a(tch[arm]))
                sp[arm] = {k: med([v[k] for v in vals]) for k in vals[0]}
            key = "%d/%d" % (lc, H)
            rec = {"t": {k: med(v) for k, v in tm.items()}, "tpair": {k: [round(x, 3) for x in v] for k, v in tm.items()},
                   "graph_ids_bad_rows": eq, "fallback_rows": fbr, "stamps": sp}
            res["A"][key] = rec
            for arm in arms:
                print("FSEL_BENCH part=A lc=%d H=%d arm=%s us_site med=%.3f mean=%.3f sd=%.3f%s" % (
                    lc, H, arm, st.median(tm[arm]), st.mean(tm[arm]), st.stdev(tm[arm]),
                    "" if arm == "S" else " graph_ids_bad_rows=%d fallback_rows=%d/%d" % (eq[arm], fbr[arm], ROWS * NS)),
                    flush=True)
                print("FSEL_STAMP part=A lc=%d H=%d arm=%s us_after_RET %s" % (lc, H, arm, sp[arm]), flush=True)
            # paired: rep k of an arm vs rep k of S (same position in the palindrome)
            for arm in arms[1:]:
                dd = [x - y for x, y in zip(tm[arm], tm["S"])]
                se = st.stdev(dd) / len(dd) ** 0.5
                dc = sp[arm]["cons_med"] - sp["S"]["cons_med"]
                rec.setdefault("delta", {})[arm] = {"graph": round(st.mean(dd), 3), "se": round(se, 3),
                                                    "chain": round(dc, 3)}
                print("FSEL_DELTA part=A lc=%d H=%d %s-S us_site graph mean=%.3f se=%.3f | chain (cons-RET) %.3f" % (
                    lc, H, arm, st.mean(dd), se, dc), flush=True)
                lit = sp[arm]["ids"]
                print("FSEL_LITERAL lc=%d H=%d arm=%s ids_after_RET=%.3f line=3.0 %s (printed, not gating)" % (
                    lc, H, arm, lit, "MET" if lit <= 3.0 else "MISSED"), flush=True)
                if lc == 23250:
                    g = st.mean(dd)
                    v = "PASS" if g <= -1.0 else ("KILL" if g > -0.5 else "MARGINAL")
                    if eq[arm]:
                        v = "KILL(exactness)"
                    print("FSEL_ECON lc=%d H=%d arm=%s F-S=%.3f us_site line pass<=-1.0 kill>-0.5 -> %s" % (
                        lc, H, arm, g, v), flush=True)
            json.dump(res, open(os.path.join(a.out, "fsel.json"), "w"))
        log("FSEL_T part=A lc=%d t=%.0fs" % (lc, time.time() - t0))


# ---------------------------------------------------------------- Part B: captured logits (lg mode)
def part_b(flush, stream):
    sp_ = importlib.util.spec_from_file_location("mks15", Y + "/qsa17/src/mks15.py")
    MK = importlib.util.module_from_spec(sp_)
    sp_.loader.exec_module(MK)
    sp_ = importlib.util.spec_from_file_location("capan", Y + "/qsa9/mb/capan.py")
    cap_mod = importlib.util.module_from_spec(sp_)
    sp_.loader.exec_module(cap_mod)
    entries, model_row, deal_served = cap_mod.entries, cap_mod.model_row, cap_mod.deal_served
    CS, SLS = 48, 32
    files = sorted(os.path.join(a.cap, f) for f in os.listdir(a.cap) if f.endswith(".pt"))
    calls = [(f, c["logits"], c["lens"]) for i, (f, c) in enumerate(entries(files)) if i % a.every == 0]
    if a.maxcalls:
        calls = calls[:a.maxcalls]

    def lvars(T):
        out = {}
        for name, c, sl in (("L16", 16, 64), ("L24", 24, 48)):
            sm = FS.smax_for(T, c)
            if sm <= 12:
                out[name] = (c, sm, sl)
        return out

    class ChainB:
        def __init__(self, arm, var, src, lens, T, ts):
            self.arm, self.var, self.src, self.lens, self.T = arm, var, src, lens, T
            self.ep = torch.ones(1, dtype=torch.int32, device=dev)
            self.site = [MK.Site(CS, SLS, dev, self.ep) for _ in range(NS)]
            self.lg = [torch.full((ROWS, W), float("-inf"), device=dev) for _ in range(NS)]
            self.ids = [torch.full((ROWS, K), -7, dtype=torch.int32, device=dev) for _ in range(NS)]
            self.dbg = torch.zeros(NS, ROWS, dtype=torch.int32, device=dev)
            self.sink = torch.zeros(4, dtype=torch.int32, device=dev)
            self.ts = torch.zeros(NS, max(FS.TS_W, MK.TS_W), dtype=torch.int64, device=dev) if ts else None

        def run(self):
            for i in range(NS):
                t = self.ts[i] if self.ts is not None else None
                if self.arm == "S":
                    MK.score(self.src, self.lens, self.lg[i], self.site[i], CS, SLS, False, self.T, t)
                    TK.launch(self.lg[i], self.lens, self.ids[i], opt=2)
                    MK.consume(self.ids[i], self.site[i], False, t)
                else:
                    c, sm, sl = self.var
                    FS.fsel_lg(self.src, self.lens, self.lg[i], self.ids[i], self.dbg[i], c=c, smax=sm, slots=sl,
                               ts=t)
                    FS.consume(self.ids[i], self.sink, t)
            MK.bump(self.ep)

        capture = ChainA.capture

    def stamps_b(ch):
        t = ch.ts.cpu().double() / 1000.0
        o = {k: [] for k in ("cons_med", "ids", "inbox", "push")}
        for i in range(1, NS):
            if ch.arm == "S":
                ret = float(t[i, :CS].median())
                con = t[i, MK.TS_CON:MK.TS_CON + 4 * MK.SPL]
            else:
                c = ch.var[0]
                ret = float(t[i, FS.TS_RET:FS.TS_RET + c].median())
                con = t[i, FS.TS_CON:FS.TS_CON + 4 * FS.SPL]
                o["ids"].append(float(t[i, FS.TS_IDS:FS.TS_IDS + 4].max()) - ret)
                o["inbox"].append(float(t[i, FS.TS_INB:FS.TS_INB + 4].max()) - ret)
                o["push"].append(float(t[i, FS.TS_PUSH:FS.TS_PUSH + c].max()) - ret)
            o["cons_med"].append(float(con.median()) - ret)
        return {k: med(v) for k, v in o.items() if v}

    def adversarial(T):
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
        out["zeros90"] = (torch.where(torch.rand(ROWS, W, generator=g, device=dev) < 0.9, torch.zeros_like(r),
                                      r.abs()), [T] * ROWS)
        for n in (513, 600, 2048):
            out[f"n{n}"] = (r.clone(), [n] * ROWS)
        out["mixed"] = (r.clone(), [600, T - 5, T - 1, T])
        out["verify"] = (r.clone(), [T - 3, T - 2, T - 1, T])
        return out

    for T in [int(x) for x in a.lglens.split(",") if x]:
        t0 = time.time()
        vs = lvars(T)
        arms = ["S"] + list(vs)
        order = arms + arms[::-1]
        log("FSEL_SETUP part=B T=%d arms=%s variants=%s files=%d calls=%d reps=%d" % (T, arms, vs, len(files),
                                                                                     len(calls), a.lgreps))
        adv, nbad = {}, 0
        for name, (rows, ln) in adversarial(T).items():
            lens = torch.tensor(ln, dtype=torch.int32, device=dev)
            src = rows.contiguous()
            lgS = torch.full((ROWS, W), float("-inf"), device=dev)
            iS = torch.full((ROWS, K), -7, dtype=torch.int32, device=dev)
            lgS[:, :T] = src[:, :T]
            TK.launch(lgS, lens, iS, opt=2)
            for arm, (c, sm, sl) in vs.items():
                lg = torch.full((ROWS, W), float("-inf"), device=dev)
                ids = torch.full((ROWS, K), -7, dtype=torch.int32, device=dev)
                dbg = torch.zeros(ROWS, dtype=torch.int32, device=dev)
                FS.fsel_lg(src, lens, lg, ids, dbg, c=c, smax=sm, slots=sl)
                torch.cuda.synchronize()
                comp, bad = cmp_rows(iS, ids, dbg)
                adv["%s/%s" % (name, arm)] = {"complete": len(comp), "bad": bad}
                nbad += len(bad)
        print("FSEL_LG_ADV T=%d cases=%d bad_rows=%d complete=%s" % (
            T, len(adv), nbad, {k: v["complete"] for k, v in adv.items()}), flush=True)
        res["B"]["adv/%d" % T] = adv
        src = torch.full((ROWS, W), float("-inf"), device=dev)
        lens = torch.zeros(ROWS, dtype=torch.int32, device=dev)
        ch = {arm: ChainB(arm, vs.get(arm), src, lens, T, False) for arm in arms}
        tch = {arm: ChainB(arm, vs.get(arm), src, lens, T, True) for arm in arms}
        first, recs = True, []
        for f, lg0, ln0 in calls:
            n = min(lg0.shape[1], T)
            src.fill_(float("-inf"))
            src[:, :n] = lg0[:, :n].to(dev)
            lens.copy_(ln0.to(dev).to(torch.int32).clamp(max=T))
            if first:
                for c in list(ch.values()) + list(tch.values()):
                    c.capture(stream)
                first = False
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            tm = {arm: [] for arm in arms}
            for _ in range(a.lgreps):
                for arm in order:
                    flush.fill_(1)
                    ev[0].record()
                    ch[arm].g.replay()
                    ev[1].record()
                    torch.cuda.synchronize()
                    tm[arm].append(ev[0].elapsed_time(ev[1]) * 1000.0 / NS)
            bad, fb = {}, {}
            for arm in arms[1:]:
                cr, br = cmp_rows(ch["S"].ids[0], ch[arm].ids[0], ch[arm].dbg[0])
                bad[arm], fb[arm] = len(br), ROWS - len(cr)
            sfb = any(model_row(ch["S"].lg[0][r], int(lens[r]), deal_served)[0] != "" for r in range(ROWS))
            sp = {}
            for arm in arms:
                flush.fill_(1)
                tch[arm].g.replay()
                torch.cuda.synchronize()
                sp[arm] = stamps_b(tch[arm])
            recs.append({"call": os.path.basename(f), "n": int(lens.max()), "tpair": tm, "bad": bad, "fb_rows": fb,
                         "served_fb": sfb, "stamps": sp})
            if any(bad.values()):
                print("FSEL_LG_MISMATCH T=%d call=%s bad=%s" % (T, f, bad), flush=True)
        nc = len(recs)
        sfb = sum(1 for r in recs if r["served_fb"])
        print("FSEL_LG_CHECK T=%d calls=%d bad_rows=%s served_fallback_calls=%d" % (
            T, nc, {arm: sum(r["bad"][arm] for r in recs) for arm in arms[1:]}, sfb), flush=True)
        for arm in arms[1:]:
            fbc = sum(1 for r in recs if r["fb_rows"][arm] > 0)
            fast = [r for r in recs if r["fb_rows"][arm] == 0 and not r["served_fb"]]
            dd = [st.mean(r["tpair"][arm]) - st.mean(r["tpair"]["S"]) for r in fast]
            se = st.stdev(dd) / len(dd) ** 0.5 if len(dd) > 1 else float("nan")
            stp = {k: med([r["stamps"][arm][k] for r in fast]) for k in (fast[0]["stamps"][arm] if fast else {})}
            sst = {k: med([r["stamps"]["S"][k] for r in fast]) for k in (fast[0]["stamps"]["S"] if fast else {})}
            print("FSEL_LG_FALLBACK T=%d arm=%s calls=%d/%d (%.1f%%) rows=%d/%d line<=20%% %s" % (
                T, arm, fbc, nc, 100.0 * fbc / max(nc, 1), sum(r["fb_rows"][arm] for r in recs), ROWS * nc,
                "MET" if fbc <= 0.20 * nc else "MISSED"), flush=True)
            print("FSEL_LG_DELTA T=%d %s-S us_site fast(n=%d) mean=%.3f se=%.3f stamps %s vs S %s" % (
                T, arm, len(dd), st.mean(dd) if dd else float("nan"), se, stp, sst), flush=True)
        res["B"][str(T)] = recs
        json.dump(res, open(os.path.join(a.out, "fsel.json"), "w"))
        log("FSEL_T part=B T=%d t=%.0fs" % (T, time.time() - t0))


def main():
    log("FSEL_SETUP gpu=%s host=%s sms=%d" % (torch.cuda.get_device_name(), os.uname().nodename,
                                               torch.cuda.get_device_properties(0).multi_processor_count))
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    stream = torch.cuda.Stream()
    if a.parta:
        Ws = load_weights(a.model, NS)
        log("weights layers", [l for l, _ in Ws])
        part_a(Ws, flush, stream)
    if a.partb:
        part_b(flush, stream)
    json.dump(res, open(os.path.join(a.out, "fsel.json"), "w"))
    print("FSEL_DONE", flush=True)


main()
