"""QSA9 capture analysis rig (1 GPU): the served verify/extend block top-k (TOPK1 SBI, opt 2, W 65536) on real indexer
logits captured in-server (qsa9 cap hook: rank 0 ring of in-graph calls, logits [4, n], lens, served ids).
(a) replay: served SBI on each captured call == the captured ids (capture sanity);
(b) host model of the SBI fast path per row, with the failing check: 'usz' (U holds < k keys), 'tb' (U's threshold
    bin below some CTA's b_s), 'm32' (> 32 keys share the 20-bit prefix at the k-th); per-CTA count of the row's global
    top-k keys (max over CTAs) under the served deal (4-key group g -> CTA g % 8) and under alternative deals;
(c) per-call time (chained CUDA graph of N PDL calls of the same captured call), served SBI vs every ARM in QSA9_ARMS
    ('name:module_path:opt', module = a qsa_topk_fast.py variant), with bitwise checks vs served on every call.
Usage: capan.py OUT.json CAPDIR [CAPDIR...]   env QSA9_ARMS, QSA9_TIME_EVERY (time every k-th call, default 3)."""
import importlib.util
import json
import os
import statistics
import sys
from collections import defaultdict

import torch

from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as F

dev = torch.device("cuda")
K, C, CPS, W, N = 512, 8, 128, 65536, 20
ARMS = []
for a in [x for x in os.environ.get("QSA9_ARMS", "").split(",") if x]:
    name, path, opt = a.split(":")
    sp = importlib.util.spec_from_file_location("qsa9_" + name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    ARMS.append((name, m, int(opt)))
EVERY = int(os.environ.get("QSA9_TIME_EVERY", "3"))
#: QSA9_TRUNC=T: every captured row cut to its first T keys (shorter rows with the real score distribution); the
#: reference is then served SBI on the cut rows instead of the captured ids.
TRUNC = int(os.environ.get("QSA9_TRUNC", "0"))
DEAD = {}


def graph_time(fn, reps=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(N):
            fn()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(e) * 1000 / N)
    return round(statistics.median(ts), 3)


def run(mod, lg, lens, opt):
    out = torch.empty(lg.shape[0], K, dtype=torch.int32, device=dev)
    mod.launch(lg, lens, out, algo="sbi", opt=opt)
    return out


def deal_served(n):
    return (torch.arange(n, device=dev) // 4) % C


def deal_hash(n):
    """The HD kernel's deal (opt bit 16): group g = q * C + r sits on CTA (r + h(q)) % C, h(q) = top 3 bits of
    q * 2654435761 (mod 2^32); only when ceil(n / 4) >= 34 * C, else the served deal."""
    g = torch.arange(n, device=dev) // 4
    if (n + 3) // 4 < 34 * C:
        return g % C
    h = ((g // C) * 2654435761) % (1 << 32) >> 29
    return (g % C + h) % C


def model_row(row, n, deal, cps=CPS, sh=19):
    """Host model of the SBI fast path for one row; returns (fail reason or '', max per-CTA top-k count, stats).
    sh: the local cut's unit, key >> sh (19: served 12-bit bins; 18 / 17: LB 13 / 14-bit; 11: EC 20-bit)."""
    k = row[:n].view(torch.int32).clamp(min=0).long()
    kk = min(n, K)
    if n <= K:
        return "", 0, {}
    ids = torch.arange(n, device=dev)
    comp = (k << 16) | ids  # (value, id) order; ids < 65536
    top = torch.topk(comp, kk).indices
    cta = deal(n)
    per = torch.bincount(cta[top], minlength=C)
    sent, bmax = [], 0
    for c in range(C):
        kc = k[cta == c]
        if kc.numel() <= cps:
            sent.append(kc)
            continue
        v = int(torch.topk(kc, cps + 1).values[-1])
        bs = (v >> sh) + 1
        bmax = max(bmax, bs)
        sent.append(kc[(kc >> sh) >= bs])
    U = torch.cat(sent)
    usz = U.numel()
    st = {"usz": usz, "bmax": bmax, "pos": int((k > 0).sum())}
    if usz < kk:
        return "usz", int(per.max()), st
    kth = int(torch.topk(U, kk).values[-1])
    b12 = kth >> 19
    st["b12"] = b12
    above = int(((U >> 19) > b12).sum())
    inb = int(((U >> 19) == b12).sum())
    rem = kk - above
    if (b12 << (19 - sh) if inb == rem else kth >> sh) < bmax:
        return "tb", int(per.max()), st
    if inb == rem:
        return "", int(per.max()), st
    p20 = kth >> 11
    above20 = int((((U >> 19) == b12) & (((U >> 11) & 255) > (p20 & 255))).sum())
    in20 = int(((U >> 11) == p20).sum())
    if in20 == rem - above20:
        return "", int(per.max()), st
    st["m"] = in20
    return ("m32" if in20 > 32 else ""), int(per.max()), st


def entries(files):
    """Per-call captures: cap1 files (one call each) or cap2 ring dumps (lg [S, 4, W], ln, out, site, sites, ctr),
    each slot once (a slot's call number = the dump's ctr minus its age), rows longer than 512 only."""
    seen = set()
    for f in files:
        cap = torch.load(f, weights_only=False)
        if "lg" not in cap:
            yield f, cap
            continue
        S, c = cap["lg"].shape[0], cap["ctr"]
        for s in range(S):
            age = (c - 1 - s) % S
            call = c - 1 - age
            if call < 0 or call in seen or int(cap["site"][s]) < 0 or int(cap["ln"][s].max()) <= K:
                continue
            seen.add(call)
            n = int(cap["ln"][s].max())
            site = int(cap["site"][s])
            yield f"{os.path.basename(f)}#{s}", {"logits": cap["lg"][s, :, :n], "lens": cap["ln"][s], "out": cap["out"][s],
                                                 "ptr": cap["sites"].get(site, [0])[0], "call": call, "site": site}


def main():
    res = {"env": {"gpu": torch.cuda.get_device_name(), "host": os.uname().nodename}, "calls": [], "arms": [a[0] for a in ARMS]}
    files = []
    for d in sys.argv[2:]:
        files += sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".pt"))
    print("FILES", len(files), flush=True)
    agg = defaultdict(lambda: defaultdict(int))
    for i, (f, cap) in enumerate(entries(files)):
        lg0, lens = cap["logits"], cap["lens"].to(dev).to(torch.int32)
        if TRUNC:
            lg0, lens = lg0[:, :TRUNC], lens.clamp(max=TRUNC)
        m = lg0.shape[1]
        lg = torch.full((lg0.shape[0], W), float("-inf"), device=dev)
        lg[:, :m] = lg0.to(dev)
        lg = lg.contiguous()
        got = run(F, lg, lens, 2)
        ref = got.clone() if TRUNC else cap["out"].to(dev)
        r = {"file": os.path.basename(f), "n": int(lens.max()), "rows": lg.shape[0], "ptr": cap["ptr"],
             "call": cap["call"], "replay_eq": bool(torch.equal(got, ref))}
        rows = []
        for j in range(lg.shape[0]):
            n = int(lens[j])
            why, mx, st = model_row(lg[j], n, deal_served)
            why_h, mx_h, _ = model_row(lg[j], n, deal_hash)
            why_c2, _, _ = model_row(lg[j], n, deal_served, cps=2 * CPS)
            why_e, _, _ = model_row(lg[j], n, deal_served, sh=11)
            why_13, _, _ = model_row(lg[j], n, deal_served, sh=18)
            why_14, _, _ = model_row(lg[j], n, deal_served, sh=17)
            rows.append({"n": n, "why": why, "max_per_cta": mx, "hash_why": why_h, "hash_max": mx_h,
                         "cps256_why": why_c2, "ec_why": why_e, "lb13_why": why_13, "lb14_why": why_14, **st})
        r["rows"] = rows
        r["fail"] = any(x["why"] for x in rows)
        if i % EVERY == 0:
            r["t_served"] = graph_time(lambda: run(F, lg, lens, 2))
        for name, mod, opt in ARMS:
            if name in DEAD:
                r[f"eq_{name}"] = False
                continue
            try:
                r[f"eq_{name}"] = bool(torch.equal(run(mod, lg, lens, opt), ref))
                if i % EVERY == 0:
                    r[f"t_{name}"] = graph_time(lambda: run(mod, lg, lens, opt))
            except Exception as e:  # a variant that fails to build or launch is reported and skipped
                DEAD[name] = repr(e)[:300]
                print("ARM_DEAD", name, DEAD[name], flush=True)
                r[f"eq_{name}"] = False
        b = (r["n"] // 5000) * 5000
        a = agg[(b, r["ptr"])]
        a["calls"] += 1
        a["call_fail"] += int(r["fail"])
        for x in rows:
            a["rows"] += 1
            a["fail_" + (x["why"] or "ok")] += 1
            a["hash_fail"] += int(bool(x["hash_why"]))
            a["cps256_fail"] += int(bool(x["cps256_why"]))
            a["ec_fail"] += int(bool(x["ec_why"]))
            a["lb13_fail"] += int(bool(x["lb13_why"]))
            a["lb14_fail"] += int(bool(x["lb14_why"]))
        a["replay_bad"] += int(not r["replay_eq"])
        for name, _, _ in ARMS:
            a[f"bad_{name}"] += int(not r[f"eq_{name}"])
        res["calls"].append(r)
        print("CALL", json.dumps({k: v for k, v in r.items() if k != "rows"}),
              json.dumps([(x["n"], x["why"], x["max_per_cta"], x.get("usz"), x.get("bmax"), x.get("b12"), x.get("m"),
                           x["hash_why"], x["cps256_why"], x["ec_why"], x["lb13_why"], x["lb14_why"]) for x in rows]),
              flush=True)
    res["agg"] = {f"{b}|{p}": dict(v) for (b, p), v in sorted(agg.items())}
    for kk, v in res["agg"].items():
        print("AGG", kk, json.dumps(v), flush=True)
    res["dead"] = DEAD
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
