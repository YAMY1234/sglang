#!/usr/bin/env python3
"""QSA16 TKS decomposition rig (1 GPU, container + overlay qsa14b-c1f9eb6f). Splits qsa14-tksrig's T-R +0.79 us/site
(93k) into its SBI side and its split-K side, on tks_check.bench's exact data and kernels.
Profiler-off chains (CUDA graph of 12 sites, L2 flushed per replay, arms paired R T P P T R per rep):
  FULL : SBI -> QKF fold split-K -> merge (= tksrig, in-run reference)
  SBI  : SBI only, 12 sites (R = launch, T = launch_ent pf 0, P = pf 1)
  SK   : QKF split-K -> merge only, ids / table precomputed (R = block resolve, T = ent_in)
Then one Kineto pass of FULL (last, so it cannot slow the timed passes): per-site exposed times
  S = end(SBI) - end(prev merge), K = end(split-K) - end(SBI), M = end(merge) - end(split-K).
usage: tks_dec.py --out RUNDIR [--ctx 93000,200000] [--reps 16] [--kreps 4]"""
import argparse
import json
import os
import statistics as st
import sys

import torch

sys.path.insert(0, "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/bin")
from rigserved import served  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--ctx", default="93000,200000")
ap.add_argument("--reps", type=int, default=16)
ap.add_argument("--kreps", type=int, default=4)
a = ap.parse_args()
served("R", "SGLANG_TOPK1_FAST=1 SGLANG_TOPK1_OPT=2 SBI top-k + SGLANG_QSA12_QKF=1 fold split-K (block resolve) + "
       "merge, as served by M14 acafb9ea (topx/items/m14.env)")
from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as tk  # noqa: E402
from sglang.srt.layers.attention.qsa import pool_decode_e4m3 as pde  # noqa: E402
from sglang.srt.layers.attention.qsa import pool_decode_e4m3_qkf as qkf  # noqa: E402
from sglang.srt.layers.attention.qsa import tks_check as tc  # noqa: E402

RATIO, IB, W, MAPW, NREQ, HEADS, DIM = tc.RATIO, tc.IB, tc.W, tc.MAPW, tc.NREQ, tc.HEADS, tc.DIM
dev = torch.device("cuda")
SITES, ROWS = 12, 4


def setup(ctx):
    """tks_check.bench's data, byte for byte (same generators and order)."""
    g = torch.Generator().manual_seed(ctx + SITES)
    ns = ctx + 64
    qpos = torch.arange(ctx - ROWS, ctx, dtype=torch.int32)
    reqs = torch.zeros(ROWS, dtype=torch.int32)
    lens = torch.full((ROWS,), ctx, dtype=torch.int32)
    mp = torch.zeros(NREQ, MAPW, dtype=torch.int32)
    mp[0, :ctx] = torch.arange(32, ctx + 32, dtype=torch.int32)
    loc = (qpos.long() + 32)
    ends = ((qpos + 1) // RATIO).int()
    mp, reqs, qpos, lens, loc, ends = (x.to(dev) for x in (mp, reqs, qpos, lens, loc, ends))
    lay = []
    gd = torch.Generator(device=dev).manual_seed(ctx)
    for _ in range(SITES):
        kc = (torch.randn(ns, 1, DIM, generator=gd, device=dev) * 0.5).to(torch.float8_e4m3fn)
        vc = (torch.randn(ns, 1, DIM, generator=gd, device=dev) * 0.5).to(torch.float8_e4m3fn)
        sc = torch.randn(ROWS, W, generator=g).to(dev)
        qa = qkf.QkfArgs(torch.randn(ROWS, HEADS * 2 * DIM, generator=g).to(torch.bfloat16).to(dev),
                         torch.randn(ROWS, DIM, generator=g).to(torch.bfloat16).to(dev),
                         torch.randn(ROWS, DIM, generator=g).to(torch.bfloat16).to(dev),
                         torch.ones(DIM, dtype=torch.bfloat16, device=dev), torch.ones(DIM, dtype=torch.bfloat16, device=dev),
                         torch.randn(8192, qkf.ROT, generator=g).to(dev), (loc % 8192).contiguous(), None, 1e-6,
                         HEADS, 1, kc, vc, loc, None, None, None)
        lay.append((kc, vc, sc, qa))
    n_ent = pde.ent_width(ROWS, 1, IB, RATIO)
    return dict(mp=mp, reqs=reqs, qpos=qpos, lens=lens, loc=loc, ends=ends, lay=lay, n_ent=n_ent)


def build(d):
    mp, reqs, qpos, lens, loc, ends, lay, n_ent = (d[k] for k in ("mp", "reqs", "qpos", "lens", "loc", "ends", "lay",
                                                                  "n_ent"))
    # Fixed per-site buffers; precomputed ids + table for the SK chain (T's SBI writes them once, eagerly).
    ids = [torch.empty(ROWS, IB, dtype=torch.int32, device=dev) for _ in lay]
    ent = [torch.empty(ROWS, n_ent, dtype=torch.int32, device=dev) for _ in lay]
    pids = [torch.empty(ROWS, IB, dtype=torch.int32, device=dev) for _ in lay]
    pent = [torch.empty(ROWS, n_ent, dtype=torch.int32, device=dev) for _ in lay]
    for i, (kc, vc, sc, qa) in enumerate(lay):
        tk.launch_ent(sc, ends, pids[i], pent[i], mp, reqs, lens, qpos, loc, kc, vc, ratio=RATIO, pf=False, opt=2)
    torch.cuda.synchronize()

    def sbi(arm, i):
        kc, vc, sc, qa = lay[i]
        if arm == "R":
            tk.launch(sc, ends, ids[i], opt=2)
        else:
            tk.launch_ent(sc, ends, ids[i], ent[i], mp, reqs, lens, qpos, loc, kc, vc, ratio=RATIO, pf=arm == "P",
                          opt=2)

    def sk(arm, i, use_pre):
        kc, vc, sc, qa = lay[i]
        ii, ee = (pids[i], pent[i]) if use_pre else (ids[i], ent[i])
        return qkf.sparse_decode_e4m3_qkf(qa, kc, vc, mp, reqs, ii, lens, qpos, loc, 0.0625, ratio=RATIO,
                                          ent=None if arm == "R" else ee)

    chains = {
        "FULL": lambda arm: [(sbi(arm, i), sk(arm, i, False))[1] for i in range(SITES)],
        "SBI": lambda arm: [sbi(arm, i) for i in range(SITES)],
        "SK": lambda arm: [sk(arm, i, True) for i in range(SITES)],
    }
    arms = {"FULL": "RTP", "SBI": "RTP", "SK": "RT"}
    s = torch.cuda.Stream()
    graphs, outs = {}, {}
    for ch, fn in chains.items():
        for arm in arms[ch]:
            with torch.cuda.stream(s):
                for _ in range(2):
                    fn(arm)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, stream=s):
                outs[(ch, arm)] = fn(arm)
            graphs[(ch, arm)] = gr
    return graphs, outs, arms


def timed(graphs, arms, reps, flush):
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    res = {}
    for ch, aa in arms.items():
        order = aa + aa[::-1]
        r = {x: [] for x in aa}
        for _ in range(reps):
            for arm in order:
                flush.fill_(1)
                ev[0].record()
                graphs[(ch, arm)].replay()
                ev[1].record()
                torch.cuda.synchronize()
                r[arm].append(ev[0].elapsed_time(ev[1]) * 1000.0 / SITES)
        res[ch] = {x: [st.mean(r[x][2 * i:2 * i + 2]) for i in range(reps)] for x in aa}
    return res


def role(name):
    n = name.lower()
    if "sbi" in n or "tk1" in n:
        return "S"
    if "splitk" in n or "split_k" in n:
        return "K"
    if "merge" in n:
        return "M"
    return None


def kineto(graphs, kreps, flush, path):
    from torch.profiler import ProfilerActivity, profile
    names = {}
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(kreps):
            for arm in "RTPPTR":
                flush.fill_(1)
                torch.cuda.synchronize()
                graphs[("FULL", arm)].replay()
                torch.cuda.synchronize()
    prof.export_chrome_trace(path)
    ev = [e for e in json.load(open(path))["traceEvents"] if e.get("cat") == "kernel"]
    ev.sort(key=lambda e: e["ts"])
    for e in ev:
        names[e["name"][:120]] = names.get(e["name"][:120], 0) + 1
    seq = [(role(e["name"]), e["ts"], e["ts"] + e["dur"], e["dur"]) for e in ev if role(e["name"])]
    per = 3 * SITES
    reps = [seq[i:i + per] for i in range(0, len(seq) - per + 1, per)]
    out = {x: {"S": [], "K": [], "M": [], "dS": [], "dK": [], "dM": [], "Kpre": []} for x in "RTP"}
    for j, rp in enumerate(reps):
        arm = "RTPPTR"[j % 6]
        if [r[0] for r in rp] != list("SKM") * SITES:
            print("TKS_DEC_KINETO bad order rep %d: %s" % (j, "".join(str(r[0]) for r in rp)), flush=True)
            continue
        for i in range(SITES):
            s, k, m = rp[3 * i:3 * i + 3]
            o = out[arm]
            o["dS"].append(s[3])
            o["dK"].append(k[3])
            o["dM"].append(m[3])
            o["K"].append(k[2] - s[2])
            o["M"].append(m[2] - k[2])
            o["Kpre"].append(s[2] - k[1])  # split-K CTAs resident before the SBI ends (head start)
            if i:
                o["S"].append(s[2] - rp[3 * i - 1][2])
    return out, names


def main():
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    summ = {}
    for ctx in [int(x) for x in a.ctx.split(",")]:
        d = setup(ctx)
        graphs, outs, arms = build(d)
        res = timed(graphs, arms, a.reps, flush)
        same = all(torch.equal(outs[("FULL", "R")][i].view(torch.int16), outs[(c, x)][i].view(torch.int16))
                   for c, aa in (("FULL", "TP"), ("SK", "RT")) for x in aa for i in range(SITES))
        for ch, aa in arms.items():
            for x in aa:
                v = res[ch][x]
                print("TKS_DEC ctx=%d chain=%s arm=%s us_site mean=%.3f sd=%.3f n=%d" % (
                    ctx, ch, x, st.mean(v), st.stdev(v), len(v)), flush=True)
            for x in aa[1:]:
                dd = [p - q for p, q in zip(res[ch][x], res[ch]["R"])]
                print("TKS_DEC_DELTA ctx=%d chain=%s %s-R us_site mean=%.3f se=%.3f" % (
                    ctx, ch, x, st.mean(dd), st.stdev(dd) / len(dd) ** 0.5), flush=True)
        print("TKS_DEC ctx=%d outputs_bitwise_equal=%s (FULL T/P and SK R/T vs FULL R)" % (ctx, same), flush=True)
        kn, names = kineto(graphs, a.kreps, flush, os.path.join(a.out, "kineto-%d.json" % ctx))
        for nm, c in sorted(names.items(), key=lambda t: -t[1])[:8]:
            print("TKS_DEC_KNAME ctx=%d n=%d %s" % (ctx, c, nm), flush=True)
        for x in "RTP":
            o = kn[x]
            if not o["K"]:
                continue
            print("TKS_DEC_KINETO ctx=%d arm=%s exposed S=%.3f K=%.3f M=%.3f | dur S=%.3f K=%.3f M=%.3f | "
                  "K head start=%.3f us (median, n=%d sites)" % (
                      ctx, x, st.median(o["S"]), st.median(o["K"]), st.median(o["M"]), st.median(o["dS"]),
                      st.median(o["dK"]), st.median(o["dM"]), st.median(o["Kpre"]), len(o["K"])), flush=True)
        if kn["R"]["K"] and kn["T"]["K"]:
            for x in "TP":
                print("TKS_DEC_KDELTA ctx=%d %s-R exposed S=%+.3f K=%+.3f M=%+.3f us/site (Kineto medians)" % (
                    ctx, x, *(st.median(kn[x][f]) - st.median(kn["R"][f]) for f in ("S", "K", "M"))), flush=True)
        summ[ctx] = {"timed": res, "same": same, "kineto": kn}
        del graphs, outs
        torch.cuda.synchronize()
    json.dump(summ, open(os.path.join(a.out, "dec.json"), "w"))


main()
