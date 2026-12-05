#!/usr/bin/env python3
"""Request-level view of the AgentX corpus: what is left if only requests with in+out <= cap are kept."""
import json, sys, statistics as st
def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]
path = sys.argv[1]; cap = int(sys.argv[2])
par_all = sub_all = 0; par = []; sub = []; par_out = []; sub_out = []
kept_par_per_trace = []; prefix_len = []; runs = []; traces = 0; sub_groups_kept = 0; sub_groups = 0
with open(path) as f:
    for line in f:
        t = json.loads(line); traces += 1
        k = 0; pre = 0; in_prefix = True; nrun = 0; prev = False
        for r in t["requests"]:
            ty = r.get("type")
            if ty in ("n", "s"):
                par_all += 1
                ok = r["in"] + max(r["out"], 1) <= cap
                if ok: par.append(r["in"]); par_out.append(r["out"]); k += 1
                if ok and in_prefix: pre += 1
                if not ok: in_prefix = False
                if ok and not prev: nrun += 1
                prev = ok
            elif ty == "subagent":
                sub_groups += 1; cs = [c for c in r.get("requests", []) if c.get("type") in ("n", "s")]
                sub_all += len(cs)
                okc = [c for c in cs if c["in"] + max(c["out"], 1) <= cap]
                if cs and len(okc) == len(cs): sub_groups_kept += 1
                for c in okc: sub.append(c["in"]); sub_out.append(c["out"])
        kept_par_per_trace.append(k); prefix_len.append(pre); runs.append(nrun)
allk = par + sub
print(f"{path} cap={cap}: traces={traces} parent_req={par_all} sub_req={sub_all}")
print(f" kept parent={len(par)} ({len(par)/par_all:.1%}) mean_isl={st.mean(par):.0f} p50={pct(par,.5)} p90={pct(par,.9)} | mean_osl={st.mean(par_out):.0f}")
print(f" kept subagent={len(sub)} ({len(sub)/max(sub_all,1):.1%}) mean_isl={st.mean(sub):.0f} p50={pct(sub,.5)} p90={pct(sub,.9)} | mean_osl={st.mean(sub_out):.0f}; whole subagent groups under cap: {sub_groups_kept}/{sub_groups}")
print(f" kept all={len(allk)} mean_isl={st.mean(allk):.0f} p10={pct(allk,.1)} p25={pct(allk,.25)} p50={pct(allk,.5)} p75={pct(allk,.75)} p90={pct(allk,.9)} max={max(allk)}")
print(f" per trace kept parent requests: mean={st.mean(kept_par_per_trace):.1f} p10={pct(kept_par_per_trace,.1)} p50={pct(kept_par_per_trace,.5)} p90={pct(kept_par_per_trace,.9)} zero={sum(1 for k in kept_par_per_trace if k==0)}")
print(f" leading prefix under cap (parent turns before first >cap): mean={st.mean(prefix_len):.1f} p50={pct(prefix_len,.5)} p90={pct(prefix_len,.9)}; contiguous kept runs per trace: mean={st.mean(runs):.1f} max={max(runs)}")
for lo in (0, 2000, 5000, 10000, 15000, 20000):
    v = [i for i in allk if i >= lo]
    print(f" ISL in [{lo},{cap}]: n={len(v)} mean={st.mean(v):.0f} p50={pct(v,.5)}")
hist = {}
for i in allk: hist[i // 5000 * 5000] = hist.get(i // 5000 * 5000, 0) + 1
print(" ISL histogram (5K bins):", dict(sorted(hist.items())))
