#!/usr/bin/env python3
"""readout_pd.py OUTDIR CONC GPUS (Rhea login node, stdlib, streamed): PDM2 readout of one srtctl PD AgentX run.
Prints one JSON object: official InferenceX result fields (x = full_response_intvty p90, y = per-GPU total tok/s, TTFT,
errors, duration) for the *_conc<CONC>.json written by this run, plus server-side
  decode: per DP rank (log tag [DPk ...]) mean / p90 / max of #running-req over 'Decode batch' lines inside the profile
          window, cuda graph flag share, gen throughput;
  prefill: per worker busy share over the profile window = sum of batch spans / window (PSIDE 12-15: a batch's span is
          min(log gap, fitted batch time); gap = tokens / logged input throughput, the fit t = a + b*new + c*cached*new/32K
          is least squares over batches logged right after a backlog, gap < 0.6 s), c_p = busy seconds per new token,
          per-minute new tok/s per P (saturated P does ~147k at the PD mix); busy_bucket10s is the old coarse share of
          10 s buckets with >= 1 'Prefill batch' line (reads 0.94-0.98 when true busy is 0.69-0.76), kept to compare.
The profile window comes from profile_export.jsonl (first / last profiling request start / end, ns epoch)."""
import calendar
import glob
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime

OUT, CONC, GPUS = sys.argv[1].rstrip("/"), int(sys.argv[2]), int(sys.argv[3])
TAG = sys.argv[4] if len(sys.argv) > 4 else ""  # e.g. pdm2-pb_: runs finishing together write the same *_conc<CONC>.json pattern
WS = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/w4/repo/inferencex-e2e"
LOGS = OUT + "/logs"
res = {"outdir": OUT}

# official result JSON: newest *_conc<CONC>.json in the workspace written after this run's start
start_mtime = os.path.getmtime(LOGS + "/resource_snapshot.json") if os.path.exists(LOGS + "/resource_snapshot.json") else 0
cands = [f for f in glob.glob(f"{WS}/*{TAG}*_conc{CONC}.json") if os.path.getmtime(f) >= start_mtime]
if cands:
    f = max(cands, key=os.path.getmtime)
    d = json.load(open(f))
    rm = d["request_metrics"]
    lat = rm["latency"]
    res["official"] = {
        "file": f, "x": lat["full_response_intvty"]["p90"], "itl_p90_ms": 1000 * lat["full_response_itl"]["p90"],
        "y": rm["throughput"]["per_gpu"]["total_tput_tps"], "num_gpus": d.get("num_gpus"),
        "ttft_p90": lat["ttft"]["p90"], "ttft_mean": lat["ttft"]["mean"], "e2el_p90": lat["e2el"]["p90"],
        "duration_s": rm["throughput"]["duration_seconds"], "req_total": d.get("num_requests_total"),
        "req_ok": d.get("num_requests_successful"), "acct": d.get("request_accounting"),
        "isl_mean": rm["tokens"]["input"]["mean"], "osl_mean": rm["tokens"]["output_actual"]["mean"],
        "cache": (d.get("server_metrics") or {}).get("cache")}

# profile window from the client export
pe = glob.glob(f"{LOGS}/agentic/conc_{CONC}/aiperf_artifacts/profile_export.jsonl")
w0 = w1 = None
n_prof = n_err = 0
if pe:
    with open(pe[0]) as fh:
        for line in fh:
            if '"profiling"' not in line:
                continue
            r = json.loads(line)
            m = r["metadata"]
            if m.get("benchmark_phase") != "profiling":
                continue
            n_prof += 1
            if r.get("error"):
                n_err += 1
            s, e = m.get("request_start_ns"), m.get("request_end_ns")
            w0 = s if w0 is None or (s and s < w0) else w0
            w1 = e if w1 is None or (e and e > w1) else w1
res["client"] = {"profiling_records": n_prof, "errors": n_err,
                 "window_utc": [datetime.utcfromtimestamp(w0 / 1e9).isoformat() if w0 else None,
                                datetime.utcfromtimestamp(w1 / 1e9).isoformat() if w1 else None]}

TS = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
DEC = re.compile(r"\[(?:\d{4}-\d{2}-\d{2} [\d:]+)(?: (DP\d+)[^\]]*)?\] Decode batch.*?#running-req: (\d+)(?:.*?cuda graph: (\w+))?(?:.*?gen throughput \(token/s\): ([\d.]+))?")
PRE = re.compile(r"\[(\d{4}-\d{2}-\d{2} [\d:]+)[^\]]*\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)"
                 r".*?#queue-req: (\d+), #pending-token: (\d+), (?:#replay-token: (\d+), )?.*?input throughput \(token/s\): ([\d.]+)")
L12P = re.compile(r"\[(\d{4}-\d{2}-\d{2} [\d:]+)[^\]]*\] L12T P .*? xdone=([\d.]+)")


dec = {}
for f in glob.glob(f"{LOGS}/*decode*.out"):
    per = {}
    with open(f, errors="replace") as fh:
        for line in fh:
            if "Decode batch" not in line:
                continue
            m = DEC.search(line)
            if not m:
                continue
            k = m.group(1) or "DP0"
            per.setdefault(k, {"B": [], "graph": [], "gen": []})
            per[k]["B"].append(int(m.group(2)))
            if m.group(3):
                per[k]["graph"].append(m.group(3) == "True")
            if m.group(4):
                per[k]["gen"].append(float(m.group(4)))
    for k, v in sorted(per.items()):
        b = v["B"]
        tail = b[len(b) // 3:]  # drop the warm-up third (rough window cut; worker clocks are not window-aligned here)
        dec[f"{os.path.basename(f)}:{k}"] = {
            "lines": len(b), "B_mean_last2of3": round(statistics.mean(tail), 2) if tail else None,
            "B_p90_last2of3": sorted(tail)[int(0.9 * (len(tail) - 1))] if tail else None, "B_max": max(b) if b else None,
            "graph_share": round(sum(v["graph"]) / len(v["graph"]), 4) if v["graph"] else None,
            "gen_tok_s_mean_last2of3": round(statistics.mean(v["gen"][len(v["gen"]) // 3:]), 1) if v["gen"] else None}
res["decode"] = dec

def _solve3(A, y):  # least squares, 3 unknowns, normal equations (stdlib)
    n = [[sum(r[i] * r[j] for r in A) for j in range(3)] + [sum(r[i] * v for r, v in zip(A, y))] for i in range(3)]
    for c in range(3):
        piv = max(range(c, 3), key=lambda k: abs(n[k][c]))
        n[c], n[piv] = n[piv], n[c]
        for k in range(3):
            if k != c and n[c][c]:
                f = n[k][c] / n[c][c]
                n[k] = [a - f * b for a, b in zip(n[k], n[c])]
    return [n[i][3] / n[i][i] if n[i][i] else 0.0 for i in range(3)]


pre, prows = {}, {}
for f in sorted(glob.glob(f"{LOGS}/*prefill*.out")):
    rows, offs, prev = [], [], None
    with open(f, errors="replace") as fh:
        for line in fh:
            if "L12T P " in line and len(offs) < 50:
                m = L12P.search(line)
                if m:  # log wall clock -> epoch offset (log time zone), from P completion lines
                    naive = calendar.timegm(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timetuple())
                    offs.append(float(m.group(2)) - naive)
                continue
            if "Prefill batch" not in line:
                continue
            m = PRE.search(line)
            if not m:
                continue
            naive = calendar.timegm(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timetuple())
            new, rep_t, thr = int(m.group(3)), int(m.group(7) or 0), float(m.group(8))
            rows.append([naive, new, int(m.group(4)), (new + rep_t) / thr if thr > 0 else 0.0, prev])
            prev = int(m.group(5)) > 0 or int(m.group(6)) > 0  # this batch left a backlog
    off = round(statistics.median(offs) / 900) * 900 if offs else -time.timezone  # no L12T lines: host local time
    for r in rows:
        r[0] += off
    prows[os.path.basename(f)] = rows
# per-batch time fit over every P worker of the run
A, Y = [], []
for rows in prows.values():
    for t, new, cached, gap, backlog in rows:
        if backlog and 0 < gap < 0.6:
            A.append((1.0, new, cached * new / 32768.0)); Y.append(gap)
coef = _solve3(A, Y) if len(A) > 50 else None
ws, we = (w0 / 1e9, w1 / 1e9) if w0 and w1 else (None, None)
for name, rows in prows.items():
    if not rows:
        continue
    t0, t1 = (ws, we) if ws else (rows[0][0], rows[-1][0])
    inw = [r for r in rows if t0 <= r[0] <= t1]
    span = max(t1 - t0, 1.0)
    new = sum(r[1] for r in inw)
    busy = sum(min(r[3], coef[0] + coef[1] * r[1] + coef[2] * r[2] * r[1] / 32768.0) if coef else r[3] for r in inw)
    mins = {}
    for r in inw:
        k = int((r[0] - t0) // 60)
        mins[k] = mins.get(k, 0) + r[1]
    per_min = [round(mins.get(k, 0) / 60) for k in range(int(span // 60) + 1)]
    buckets = set(int(r[0] // 10) for r in inw)
    pre[name] = {"batches": len(inw), "new_tok": new, "cached_tok": sum(r[2] for r in inw),
                 "window": "profile" if ws else "log span", "window_s": round(span, 1),
                 "busy": round(busy / span, 3), "c_p_us_per_new_tok": round(1e6 * busy / new, 2) if new else None,
                 "new_tok_per_s": round(new / span), "new_tok_per_s_per_minute": per_min,
                 "new_tok_per_s_max_minute": max(per_min) if per_min else None,
                 "busy_bucket10s": round(len(buckets) * 10 / span, 3)}
if coef:
    pre["batch_time_fit"] = {"ms": round(1e3 * coef[0], 2), "us_per_new_tok": round(1e6 * coef[1], 3),
                             "ms_per_1k_cached_per_32k_new": round(1e6 * coef[2], 4), "n": len(A)}
    w = [v for k, v in pre.items() if k != "batch_time_fit"]
    pre["all_p"] = {"busy_mean": round(statistics.mean(v["busy"] for v in w), 3),
                    "c_p_us": round(1e6 * sum(v["busy"] * v["window_s"] for v in w) / max(sum(v["new_tok"] for v in w), 1), 2),
                    "new_tok_per_s_per_p": round(statistics.mean(v["new_tok_per_s"] for v in w)),
                    "busy_bucket10s_mean": round(statistics.mean(v["busy_bucket10s"] for v in w), 3)}
res["prefill"] = pre
print(json.dumps(res, indent=1, default=str))
