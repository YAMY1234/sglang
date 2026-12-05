#!/usr/bin/env python3
"""按「未命中缓存的输入 token 数」分档看 TTFT 和 decode 速度：ttft_by_uncached.py <run_dir> [...]
用 aiperf 的 profile_export.jsonl（只算 profiling 阶段、未取消的请求）。拿来对比 agg 和 PD 在同一类请求上的首 token 时间。"""
import json, sys, os

def pct(xs, q):
    xs = sorted(xs)
    if not xs: return float("nan")
    k = (len(xs) - 1) * q / 100; lo = int(k); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

BINS = [(0, 500), (500, 2000), (2000, 8000), (8000, 20000), (20000, 10**9)]
for run in sys.argv[1:]:
    rows = []
    for line in open(os.path.join(run, "aiperf_artifacts", "profile_export.jsonl")):
        r = json.loads(line); md = r.get("metadata", {})
        if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"):
            continue
        m = r["metrics"]; g = lambda k: (m.get(k) or {}).get("value")
        if g("time_to_first_token") is None:
            continue
        rows.append((g("input_sequence_length") - (g("usage_prompt_cache_read_tokens") or 0), g("time_to_first_token") / 1000, g("full_response_inter_token_latency")))
    print(f"{os.path.basename(run.rstrip('/'))}: n={len(rows)}")
    for lo, hi in BINS:
        sel = [r for r in rows if lo <= r[0] < hi]
        if not sel: continue
        t = [r[1] for r in sel]; itl = [r[2] for r in sel if r[2]]
        print(f"  uncached {lo:>6}-{hi if hi < 10**9 else 'inf':<6} n={len(sel):4d} ({len(sel)/len(rows):4.0%})  TTFT p50 {pct(t,50):5.2f}  p90 {pct(t,90):5.2f} s   TPS/user p50 {1000/pct(itl,50):6.1f}")
