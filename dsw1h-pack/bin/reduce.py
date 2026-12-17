#!/usr/bin/env python3
"""dsw1 reducer (desk or claim; standard library). RUN = a run dir with <ARM>/arm/server-*.log, <ARM>/client/{windows.tsv,check.json}.
Step per decode-batch line (one per DP, TP0) = 1000 x running x accept len / gen throughput (the lane's rule). For each arm, point R
and visit: lines inside the measure window with running in [R-2, R+2]; mean and p50 of their steps, mean running, AL. Per arm and
point: mean of the 3 visit means and their spread (max - min); a fit step = a + b x running over all window lines.
Check: outputs equal per request, A/A inside each boot and each arm vs A (first pass); greedy-bitwise verdict per arm.
Writes RUN/summary.md and RUN/summary.json. usage: reduce.py RUN [ARMS...]"""
import json, re, statistics as st, sys
from datetime import datetime, timezone
from pathlib import Path

RUN = Path(sys.argv[1])
ARMS = sys.argv[2:] or sorted(p.name for p in RUN.iterdir() if (p / "arm").is_dir())
RX = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) TP(\d+)[^\]]*\] Decode batch.*?#running-req: (\d+),.*?accept len: ([\d.]+),"
                r".*?#retracted-req: (\d+),.*?gen throughput \(token/s\): ([\d.]+)")
PROOF = ["K31_DSAMETA ENGAGED", "K31_DSAMETA MISS", "K31_DSAMETA SKIP", "K31_MOE_FRONT_MPREF ENGAGED", "wexp S4NS active", "DROPWIDE",
         "ZERO_EMPTY", "FRONT_GRAPH", "OutOfMemoryError", "CUDA out of memory", "Traceback", "Retract"]


def lines(arm):
    out = []
    for f in sorted((RUN / arm / "arm").glob("server-*.log")):
        for ln in open(f, errors="replace"):
            if "Decode batch" not in ln:
                continue
            m = RX.search(ln)
            if m and float(m.group(7)) > 0:
                t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
                r, al, thr = int(m.group(4)), float(m.group(5)), float(m.group(7))
                out.append((t, int(m.group(2)), r, al, 1000.0 * r * al / thr, int(m.group(6))))
    return out


def proofs(arm):
    c = {p: 0 for p in PROOF}
    for f in sorted((RUN / arm / "arm").glob("server-*.log")):
        for ln in open(f, errors="replace"):
            for p in PROOF:
                if p in ln:
                    c[p] += 1
    return c


def fit(xy):
    if len(xy) < 3:
        return None
    mx, my = st.mean(x for x, _ in xy), st.mean(y for _, y in xy)
    sxx = sum((x - mx) ** 2 for x, _ in xy)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in xy) / sxx
    return round(my - b * mx, 3), round(b, 4)


res = {"arms": {}, "check": {}}
for arm in ARMS:
    L = lines(arm)
    wf = RUN / arm / "client" / "windows.tsv"
    W = [l.split("\t") for l in wf.read_text().splitlines()] if wf.exists() else []
    pts, allxy = {}, []
    for w in W:
        R, v, t0, t1 = int(w[0]), int(w[1]), float(w[3]), float(w[4])
        inw = [x for x in L if t0 <= x[0] <= t1]
        allxy += [(x[2], x[4]) for x in inw]
        sel = [x for x in inw if R - 2 <= x[2] <= R + 2]
        pts.setdefault(R, []).append({"visit": v, "n": len(sel), "n_window": len(inw),
                                      "step_mean": round(st.mean(x[4] for x in sel), 3) if sel else None,
                                      "step_p50": round(st.median(x[4] for x in sel), 3) if sel else None,
                                      "run_mean": round(st.mean(x[2] for x in inw), 2) if inw else None,
                                      "al": round(st.mean(x[3] for x in sel), 3) if sel else None})
    agg = {}
    for R, vs in sorted(pts.items()):
        m = [v["step_mean"] for v in vs if v["step_mean"] is not None]
        p = [v["step_p50"] for v in vs if v["step_p50"] is not None]
        agg[R] = {"visits": len(vs), "step_mean": round(st.mean(m), 3) if m else None, "spread": round(max(m) - min(m), 3) if m else None,
                  "step_p50": round(st.mean(p), 3) if p else None, "al": round(st.mean(v["al"] for v in vs if v["al"]), 3) if m else None,
                  "n_lines": sum(v["n"] for v in vs)}
    res["arms"][arm] = {"points": agg, "visits": pts, "fit": fit(allxy), "lines": len(L), "retracted_max": max((x[5] for x in L), default=0),
                        "proofs": proofs(arm), "ready": (RUN / arm / "arm" / "READY").read_text().strip() if (RUN / arm / "arm" / "READY").exists() else None}
    cf = RUN / arm / "client" / "check.json"
    if cf.exists():
        res["check"][arm] = json.loads(cf.read_text())


def same(a, b):
    return sum(1 for x, y in zip(a, b) if x == y and not str(x).startswith("ERR")), len(a)


ver = {}
base = res["check"].get("A")
for arm, c in res["check"].items():
    v = {}
    for ph in ("C1", "C2"):
        v[ph + " A/A"] = "%d/%d" % same(c[ph + "a"]["outs"], c[ph + "b"]["outs"])
        if base and arm != "A":
            v[ph + " vs A"] = "%d/%d" % same(c[ph + "a"]["outs"], base[ph + "a"]["outs"])
    ver[arm] = v
res["check_verdict"] = ver
json.dump(res, open(RUN / "summary.json", "w"), indent=1, default=str)
md = ["# dsw1 summary: %s" % RUN.name, "", "| arm | R/DP | step mean ms | 3-visit spread | step p50 | AL | lines | vs A |", "|---|---|---|---|---|---|---|---|"]
for arm, d in res["arms"].items():
    for R, p in d["points"].items():
        a = res["arms"].get("A", {}).get("points", {}).get(R, {}).get("step_mean")
        dv = ("%+.2f ms (%+.1f %%)" % (p["step_mean"] - a, 100 * (p["step_mean"] - a) / a)) if (a and p["step_mean"] and arm != "A") else ""
        md.append(f"| {arm} | {R} | {p['step_mean']} | {p['spread']} | {p['step_p50']} | {p['al']} | {p['n_lines']} | {dv} |")
md += ["", "Fit step = a + b x running (window lines): " + "; ".join(f"{a}: {d['fit']}" for a, d in res["arms"].items()),
       "Retracted max: " + "; ".join(f"{a}: {d['retracted_max']}" for a, d in res["arms"].items()),
       "Check (equal outputs / requests): " + "; ".join(f"{a}: {v}" for a, v in ver.items()),
       "Proof-line counts: " + "; ".join(f"{a}: " + ", ".join(f"{k}={n}" for k, n in d["proofs"].items() if n) for a, d in res["arms"].items())]
(RUN / "summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
