#!/usr/bin/env python3
"""AgentX trace corpus: per-trace peak context (same rule as agentx-harness 1.0.14
weka_trace._trace_peak_context_length) and per-request ISL distribution under a peak cap."""
import json, sys, statistics as st

def reqs(trace):
    for r in trace["requests"]:
        if r.get("type") in ("n", "s"):
            yield "parent", r["in"], r["out"]
        elif r.get("type") == "subagent":
            for c in r.get("requests", []):
                if c.get("type") in ("n", "s"):
                    yield "sub", c["in"], c["out"]

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]

path = sys.argv[1]; caps = [int(x) for x in sys.argv[2:]] or [40000]
traces = []
with open(path) as f:
    for line in f:
        t = json.loads(line)
        rs = list(reqs(t))
        if not rs: continue
        peak = max(i + max(o, 1) for _, i, o in rs)
        traces.append((t["id"], peak, rs))
allin = [i for _, _, rs in traces for _, i, _ in rs]
print(f"corpus {path}: traces={len(traces)} requests={len(allin)} mean_isl={st.mean(allin):.0f} p50={pct(allin,.5)} p90={pct(allin,.9)} max={max(allin)}")
print("peak-context histogram (traces):", {c: sum(1 for _, p, _ in traces if p <= c) for c in (20000, 30000, 40000, 50000, 64000, 100000, 128000, 200000, 256000, 10**9)})
for cap in caps:
    el = [(tid, p, rs) for tid, p, rs in traces if p <= cap]
    ins = [i for _, _, rs in el for _, i, _ in rs]; outs = [o for _, _, rs in el for _, _, o in rs]
    par = [i for _, _, rs in el for k, i, _ in rs if k == "parent"]; sub = [i for _, _, rs in el for k, i, _ in rs if k == "sub"]
    if not ins: print(f"cap {cap}: no eligible traces"); continue
    print(f"\ncap {cap}: eligible traces={len(el)} requests={len(ins)} (parent {len(par)}, subagent {len(sub)})")
    print(f"  ISL  mean={st.mean(ins):.0f} p10={pct(ins,.1)} p25={pct(ins,.25)} p50={pct(ins,.5)} p75={pct(ins,.75)} p90={pct(ins,.9)} p99={pct(ins,.99)} max={max(ins)}")
    print(f"  ISL token-weighted mean (Σin²/Σin)={sum(i*i for i in ins)/sum(ins):.0f}; parent mean={st.mean(par):.0f}; subagent mean={(st.mean(sub) if sub else 0):.0f}")
    print(f"  OSL  mean={st.mean(outs):.0f} p50={pct(outs,.5)} p90={pct(outs,.9)} p99={pct(outs,.99)} max={max(outs)}")
    print(f"  requests per trace: mean={len(ins)/len(el):.1f} p50={pct([len(rs) for _,_,rs in el],.5)} max={max(len(rs) for _,_,rs in el)}")
    # how the mean moves if small-peak traces are dropped (floor on peak)
    for floor in (0, 10000, 15000, 20000, 25000, 30000):
        e2 = [rs for _, p, rs in el if p >= floor]; i2 = [i for rs in e2 for _, i, _ in rs]
        if i2: print(f"  peak in [{floor},{cap}]: traces={len(e2)} requests={len(i2)} mean_isl={st.mean(i2):.0f} p50={pct(i2,.5)} p90={pct(i2,.9)}")
