#!/usr/bin/env python3
"""Build the ISL<=cap AgentX-derived corpus.

Source: an AgentX weka trace corpus (traces.jsonl). A "unit" is one agent conversation: the main
agent's request list of a trace, or one subagent's request list. Inside each unit we take every
maximal run of consecutive requests whose requested context (in + max(out,1), the rule
agentx-harness uses for --max-context-length) is <= cap, and keep runs with >= min_turns requests.
Each kept run becomes one root trace in weka format (lengths, hash_ids, timing untouched; t rebased).
Optional selection by the run's mean ISL (--min-run-mean) tunes the corpus mean ISL.
"""
import argparse, json, os, statistics as st, hashlib

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("--cap", type=int, default=40000)
ap.add_argument("--min-turns", type=int, default=3)
ap.add_argument("--min-run-mean", type=int, default=0)
ap.add_argument("--out", default=None, help="output dir (one <id>.json per trajectory); omit for stats only")
a = ap.parse_args()

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]
def cpfx(x, y):
    n = 0
    for p, q in zip(x, y):
        if p != q: break
        n += 1
    return n
def runs(reqs, cap):
    cur = []
    for r in reqs:
        if r["in"] + max(r["out"], 1) <= cap: cur.append(r)
        else:
            if cur: yield cur
            cur = []
    if cur: yield cur

out = []  # (new_id, kind, trace_dict)
with open(a.src) as f:
    for line in f:
        t = json.loads(line)
        units = [("main", [r for r in t["requests"] if r.get("type") in ("n", "s")])]
        k = 0
        for r in t["requests"]:
            if r.get("type") == "subagent":
                units.append((f"sa{k:03d}", [c for c in r["requests"] if c.get("type") in ("n", "s")])); k += 1
        for name, reqs in units:
            for j, run in enumerate(runs(reqs, a.cap)):
                if len(run) < a.min_turns: continue
                if st.mean(r["in"] for r in run) < a.min_run_mean: continue
                t0 = run[0]["t"]
                new = {"id": f"{t['id']}-{name}-r{j}", "models": sorted({r["model"] for r in run}),
                       "block_size": t["block_size"], "hash_id_scope": "local",
                       "requests": [dict(r, t=round(r["t"] - t0, 3)) for r in run]}
                out.append((new["id"], name == "main", new))

ins = [r["in"] for _, _, t in out for r in t["requests"]]; outs = [r["out"] for _, _, t in out for r in t["requests"]]
turns = [len(t["requests"]) for _, _, t in out]
cached = fresh = 0
for _, _, t in out:
    rs = t["requests"]; fresh += rs[0]["in"]
    for p, q in zip(rs, rs[1:]):
        c = min(cpfx(p["hash_ids"], q["hash_ids"]) * t["block_size"], q["in"]); cached += c; fresh += q["in"] - c
dur = [t["requests"][-1]["t"] + (t["requests"][-1].get("api_time") or 0) for _, _, t in out]
print(f"cap={a.cap} min_turns={a.min_turns} min_run_mean={a.min_run_mean}: trajectories={len(out)} (main-agent {sum(1 for _, m, _ in out if m)}, subagent {sum(1 for _, m, _ in out if not m)}) requests={len(ins)}")
print(f"  ISL mean={st.mean(ins):.0f} p10={pct(ins,.1)} p25={pct(ins,.25)} p50={pct(ins,.5)} p75={pct(ins,.75)} p90={pct(ins,.9)} max={max(ins)} | OSL mean={st.mean(outs):.0f} p50={pct(outs,.5)} p90={pct(outs,.9)} max={max(outs)}")
print(f"  turns/trajectory mean={st.mean(turns):.1f} p50={pct(turns,.5)} p90={pct(turns,.9)} max={max(turns)} | recorded duration s p50={pct(dur,.5):.0f} p90={pct(dur,.9):.0f}")
print(f"  input tokens: total={sum(ins)} cached-prefix share (within trajectory, full replay from turn 1)={cached/(cached+fresh):.1%}")
h = {}
for i in ins: h[i // 5000 * 5000] = h.get(i // 5000 * 5000, 0) + 1
print("  ISL histogram 5K bins:", dict(sorted(h.items())))
if a.out:
    os.makedirs(a.out, exist_ok=True)
    # file order = replay order: sort by a hash of the id so main/subagent and source traces interleave
    for i, (nid, _, t) in enumerate(sorted(out, key=lambda x: hashlib.sha1(x[0].encode()).hexdigest())):
        with open(os.path.join(a.out, f"{i:04d}_{nid}.json"), "w") as f: json.dump(t, f, separators=(",", ":"))
    json.dump({"src": a.src, "cap": a.cap, "min_turns": a.min_turns, "min_run_mean": a.min_run_mean, "trajectories": len(out),
               "requests": len(ins), "mean_isl": st.mean(ins), "mean_osl": st.mean(outs)}, open(os.path.join(a.out, "MANIFEST.txt"), "w"), indent=1)
    print("  wrote", len(out), "files to", a.out)
