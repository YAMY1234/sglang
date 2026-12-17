#!/usr/bin/env python3
"""QSA15 CM screen (1 GPU, container, overlay qsa14b-c1f9eb6f): prices CM (cluster-merge attention: the verify split-K
in one cluster a row, DSMEM reduce of the partials in the merge kernel's order, merge kernel removed) and its stacking
with QSA14's TKS, from the served kernels only, before anything is built.
Chain per site as tks_check.bench (12 sites, CUDA graph, PDL as served, L2 flushed per replay, verify rows 4, ib 512,
ratio 4): SBI opt 2 -> QKF fold split-K (splits x tiles a split) [-> merge]. Arms:
  R   33 x 1 + merge (served M15)       N   33 x 1, no merge
  T2  17 x 2 + merge (17 partials)      N2  17 x 2, no merge (CM's C17 cluster, 2 tiles a CTA)
  N3  11 x 3, no merge (CM's C11 portable cluster, 3 tiles a CTA)
  E   TKS (launch_ent + ent_in) 33 x 1, no merge      E2  TKS 17 x 2, no merge
Paired order per rep: ARMS then reversed. Prints per arm us/site and the deltas the CM price needs:
  merge exposed = R - N; 2-tile cost = N2 - N; 3-tile cost = N3 - N; TKS saving at 1 / 2 tiles = E - N / E2 - N2.
CM price (C17) = (N2 - N) + reduce - (R - N), reduce = 16-CTA DSMEM gather + merge of a 96-element slice, HOP1-modelled
0.35 [0.2, 0.5] us. Kill (park CM): CM price > -0.5 us/site at 93k (QSA14's CM kill line), or E2 - N2 > 0.5 x (E - N)
(TKS would not stack).
usage: cm_rig.py --out RUNDIR [--ctx 93000,200000] [--reps 24]"""
import argparse
import json
import os
import statistics as st
import sys
import time

import torch

sys.path.insert(0, "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/bin")
from rigserved import served  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--ctx", default="93000,200000")
ap.add_argument("--reps", type=int, default=24)
ap.add_argument("--arms", default="R,N,T2,N2,N3,E,E2")
a = ap.parse_args()
served("R", "SGLANG_TOPK1_FAST=1 SGLANG_TOPK1_OPT=2 SBI top-k + SGLANG_QSA12_QKF=1 fold split-K (33 splits x 1 tile, "
       "block resolve) + merge, as served by M15 (topx/items/m15.env)")
from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as tk  # noqa: E402
from sglang.srt.layers.attention.qsa import pool_decode_e4m3_qkf as qkf  # noqa: E402
from sglang.srt.layers.attention.qsa import tks_check as tc  # noqa: E402

import cuda.bindings.driver as cuda_drv  # noqa: E402
import cutlass  # noqa: E402

RATIO, IB, W, MAPW, NREQ, HEADS, DIM = tc.RATIO, tc.IB, tc.W, tc.MAPW, tc.NREQ, tc.HEADS, tc.DIM
HD, CAP = qkf.HEAD_DIM, qkf.CAP
ROWS, SITES = 4, 12
PLAN = {"R": (33, 1, True), "N": (33, 1, False), "T2": (17, 2, True), "N2": (17, 2, False), "N3": (11, 3, False),
        "E": (33, 1, False), "E2": (17, 2, False)}
ARMS = [x for x in a.arms.split(",") if x]
ORDER = ARMS + ARMS[::-1]
dev = torch.device("cuda")


def qkf_call(qf, kc, vc, mp, reqs, ids, lens, qpos, loc, n_splits, tps, merge, ent=None):
    """sparse_decode_e4m3_qkf with the plan forced to (n_splits, tps) and the merge optional."""
    rows, ib = ids.shape
    heads, kv_heads = qf.heads, kc.shape[1]
    width = ib * RATIO + RATIO - 1
    assert n_splits * tps * CAP >= width
    pos, ax, mrope = qkf._fold_inputs(qf)
    out = torch.empty((rows, heads, HD), dtype=torch.bfloat16, device=dev)
    part = torch.empty((n_splits, rows, heads, HD), dtype=torch.float32, device=dev)
    lse = torch.empty((n_splits, rows, heads), dtype=torch.float32, device=dev)
    fn = qkf._compiled_splitk_f(rows, heads, heads // kv_heads, width, n_splits, tps, 0.0625, ib, RATIO,
                                tuple(mp.shape), kc.shape[0], tuple(kc.stride()[:2]), tuple(vc.stride()[:2]), True,
                                None, False, False, float(qf.eps), mrope, qkf._compile_args(qf, rows), qkf._diag(),
                                ent is not None)
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(qkf._dl(qf.q_gate, 4), qkf._dl(qf.k, 4), qkf._dl(qf.v, 4), qkf._dl(qf.q_weight, 4), qkf._dl(qf.k_weight, 4),
       qkf._dl(qf.cos_sin_cache, 4), qkf._dl(pos, 8), qkf._dl(ax), qkf._ptr(kc, cutlass.Uint8),
       qkf._ptr(vc, cutlass.Uint8), qkf._dl(mp), qkf._dl(ids if ent is None else ent), qkf._dl(reqs), qkf._dl(lens),
       qkf._dl(qpos), qkf._dl(loc, 8), qkf._dl(reqs), qkf._dl(lens), qkf._dl(qpos), qkf._ptr(part, cutlass.Float32),
       qkf._dl(lse), stream)
    if merge:
        mfn = qkf._compiled_merge_f(rows, heads, HD, n_splits, tuple(qf.q_gate.shape), tuple(qf.q_gate.stride()),
                                    torch.bfloat16, True)
        mfn(qkf._dl(part, 16), qkf._dl(lse), qkf._dl(qf.q_gate, 2), qkf._dl(out, 2), stream)
    return out if merge else part


def bench(ctx, reps):
    """tks_check.bench's setup (same seeds, pools, scores), arms per PLAN."""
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

    def site(arm, kc, vc, sc, qa):
        n_splits, tps, merge = PLAN[arm]
        ids = torch.empty(ROWS, IB, dtype=torch.int32, device=dev)
        ent = None
        if arm.startswith("E"):
            ent = torch.empty(ROWS, n_splits * tps * CAP, dtype=torch.int32, device=dev)
            tk.launch_ent(sc, ends, ids, ent, mp, reqs, lens, qpos, loc, kc, vc, ratio=RATIO, pf=False, opt=2)
        else:
            tk.launch(sc, ends, ids, opt=2)
        return qkf_call(qa, kc, vc, mp, reqs, ids, lens, qpos, loc, n_splits, tps, merge, ent)

    graphs, outs = {}, {}
    s = torch.cuda.Stream()
    for arm in ARMS:
        with torch.cuda.stream(s):
            for _ in range(2):
                outs[arm] = [site(arm, *x) for x in lay]
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s):
            outs[arm] = [site(arm, *x) for x in lay]
        graphs[arm] = gr
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    res = {x: [] for x in ARMS}
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(reps):
        for arm in ORDER:
            flush.fill_(1)
            ev[0].record()
            graphs[arm].replay()
            ev[1].record()
            torch.cuda.synchronize()
            res[arm].append(ev[0].elapsed_time(ev[1]) * 1000.0 / SITES)
    # sanity: TKS partials == block-resolve partials at the same plan (bitwise, QSA14's claim)
    same = {}
    if "E" in ARMS and "N" in ARMS:
        same["E=N"] = all(torch.equal(outs["E"][i], outs["N"][i]) for i in range(SITES))
    if "E2" in ARMS and "N2" in ARMS:
        same["E2=N2"] = all(torch.equal(outs["E2"][i], outs["N2"][i]) for i in range(SITES))
    return res, same


def main():
    os.makedirs(a.out, exist_ok=True)
    print("CM_SETUP gpu=%s host=%s arms=%s reps=%d" % (torch.cuda.get_device_name(), os.uname().nodename, ARMS,
                                                         a.reps), flush=True)
    out = {}
    for ctx in [int(x) for x in a.ctx.split(",")]:
        t = time.time()
        res, same = bench(ctx, a.reps)
        pr = {x: [st.mean(res[x][2 * i:2 * i + 2]) for i in range(a.reps)] for x in ARMS}
        for x in ARMS:
            v = pr[x]
            print("CM_BENCH ctx=%d arm=%s us_site med=%.3f mean=%.3f sd=%.3f n=%d" % (
                ctx, x, st.median(v), st.mean(v), st.stdev(v), len(v)), flush=True)
        dl = {}
        for name, p, q in (("merge_exposed", "R", "N"), ("tile2_cost", "N2", "N"), ("tile3_cost", "N3", "N"),
                           ("merge17_exposed", "T2", "N2"), ("tks_1tile", "E", "N"), ("tks_2tile", "E2", "N2")):
            if p in pr and q in pr:
                d = [x - y for x, y in zip(pr[p], pr[q])]
                dl[name] = (st.mean(d), st.stdev(d) / len(d) ** 0.5)
                print("CM_DELTA ctx=%d %s=%s-%s us_site mean=%.3f se=%.3f" % (ctx, name, p, q, *dl[name]), flush=True)
        if "merge_exposed" in dl and "tile2_cost" in dl:
            m, t2 = dl["merge_exposed"][0], dl["tile2_cost"][0]
            print("CM_PRICE ctx=%d C17x2 = tile2_cost %.3f + reduce 0.35 [0.2,0.5] - merge_exposed %.3f = %.3f "
                  "[%.3f, %.3f] us_site" % (ctx, t2, m, t2 + 0.35 - m, t2 + 0.2 - m, t2 + 0.5 - m), flush=True)
        if "merge_exposed" in dl and "tile3_cost" in dl:
            m, t3 = dl["merge_exposed"][0], dl["tile3_cost"][0]
            print("CM_PRICE ctx=%d C11x3 = %.3f us_site" % (ctx, t3 + 0.35 - m), flush=True)
        print("CM_SAME ctx=%d %s t=%.0fs" % (ctx, same, time.time() - t), flush=True)
        out[ctx] = {"res": res, "same": same, "delta": dl}
    json.dump(out, open(os.path.join(a.out, "cm.json"), "w"))
    print("CM_DONE", flush=True)


main()
