#!/usr/bin/env python3
"""PD 点两侧 server.log 里的 ReqTimeStats → 每个请求的 prefill 排队 / 计算 / 传输、decode 侧等待，按 rid 对齐后给分位数：
  pd_reqstats.py <run_dir>   （run_dir 下有 prefill/server.log、decode/server.log）"""
import re, sys, statistics as st

def parse(path, typ):
    out = {}
    for line in open(path, errors="replace"):
        if "ReqTimeStats(" not in line or f"type={typ}" not in line:
            continue
        rid = re.search(r"rid=([^,]+)", line).group(1)
        if rid.startswith("HEALTH_CHECK"):
            continue
        d = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)(?:ms|,|\)| GB/s| MB)", line) if k not in ("rid",)}
        out[rid] = d
    return out

def pct(xs, q):
    xs = sorted(xs)
    if not xs: return float("nan")
    k = (len(xs) - 1) * q / 100; lo = int(k); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

run = sys.argv[1]
P = parse(f"{run}/prefill/server.log", "prefill"); D = parse(f"{run}/decode/server.log", "decode")
rows = []
for rid, p in P.items():
    d = D.get(rid)
    if d is None or p.get("input_len", 0) < 500:
        continue
    unc = p["input_len"] - p.get("cached_input_len", 0)
    xfer_ms = p["transfer_total"] / 1024 / p["transfer_speed"] * 1000 if p.get("transfer_speed", 0) > 0 else float("nan")
    rows.append(dict(unc=unc, inp=p["input_len"], pq=p["queue_duration"], pf=p["forward_duration"], xfer=xfer_ms, mb=p.get("transfer_total", 0),
                     gbs=p.get("transfer_speed", 0), dt=d["transfer_duration"], dq=d["queue_duration"], da=d["alloc_wait_duration"],
                     gap=d["transfer_duration"] - p["queue_duration"] - p["forward_duration"]))
print(f"requests joined: {len(rows)} (prefill {len(P)}, decode {len(D)})")
def show(name, key, sel=rows):
    xs = [r[key] for r in sel if r[key] == r[key]]
    print(f"  {name:44s} p50 {pct(xs,50):9.1f}  p90 {pct(xs,90):9.1f}  max {max(xs):9.1f}  mean {st.mean(xs):9.1f}")
for label, sel in (("all", rows), ("cold (cached=0)", [r for r in rows if r["unc"] == r["inp"]]), ("warm (cached>0)", [r for r in rows if r["unc"] < r["inp"]])):
    if not sel: continue
    print(f"-- {label}: n={len(sel)}")
    show("uncached input tokens", "unc", sel); show("prefill queue (ms)", "pq", sel); show("prefill forward (ms)", "pf", sel)
    show("KV transfer (ms, total/speed)", "xfer", sel); show("KV transfer size (MB)", "mb", sel); show("KV transfer speed (GB/s)", "gbs", sel)
    show("decode-side transfer_duration (ms)", "dt", sel); show("  minus prefill queue+forward (ms)", "gap", sel)
    show("decode alloc wait (ms)", "da", sel); show("decode queue (ms)", "dq", sel)
tot_unc = sum(r["unc"] for r in rows); tot_pf = sum(r["pf"] for r in rows) / 1000
print(f"prefill: {tot_unc/1e3:.0f}K uncached tokens, sum of per-request forward {tot_pf:.0f} s -> {tot_unc/tot_pf:.0f} tok/s per request-second (requests overlap in a batch)")

# prefill 侧忙闲：每个请求的 forward 区间 [entry+queue, entry+queue+forward] 取并集
iv = []
for rid, p in P.items():
    if "entry_time" in p and p.get("input_len", 0) >= 500:
        s = p["entry_time"] + p["queue_duration"] / 1000; iv.append((s, s + p["forward_duration"] / 1000))
iv.sort(); busy = 0.0; cur_s, cur_e = iv[0]
for s, e in iv[1:]:
    if s > cur_e: busy += cur_e - cur_s; cur_s, cur_e = s, e
    else: cur_e = max(cur_e, e)
busy += cur_e - cur_s
win = iv[-1][1] - iv[0][0]
print(f"prefill busy: union of forward intervals {busy:.0f} s of {win:.0f} s window = {busy/win:.0%}; {tot_unc/busy:.0f} uncached tok per busy second; offered {tot_unc/win:.0f} tok/s")
