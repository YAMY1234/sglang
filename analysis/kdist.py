#!/usr/bin/env python3
"""kdist.py <x.sqlite> <name-regex> [--last 1.5] : 窗口内匹配的 kernel 按时长分桶（launch 数、总时长）。窗口 = trace 最后 --last 秒往前 skip 0.2 s。"""
import sqlite3, sys, re, argparse
from collections import defaultdict
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("rx"); ap.add_argument("--last", type=float, default=1.5); ap.add_argument("--first", type=float, default=0)
a = ap.parse_args()
con = sqlite3.connect(a.db)
rows = con.execute("SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName = s.id").fetchall()
tmax = max(r[1] for r in rows); tmin = min(r[0] for r in rows)
if a.first: lo, hi = tmin, tmin + a.first * 1e9
else: lo, hi = tmax - (a.last + 0.2) * 1e9, tmax - 0.2e9
rx = re.compile(a.rx); b = defaultdict(lambda: [0, 0.0])
for st, en, nm in rows:
    if st < lo or en > hi or not rx.search(nm): continue
    d = (en - st) / 1e3
    edges = [10, 20, 30, 40, 50, 75, 100, 150, 200, 300, 500, 800, 1200, 2000, 5000, 1e9]
    e = next(x for x in edges if d <= x)
    b[e][0] += 1; b[e][1] += d
tot = sum(v[1] for v in b.values())
print(f"window {(hi-lo)/1e9:.2f}s matched total {tot/1e3:.1f} ms")
for e in sorted(b): print(f"  <= {e:>8.0f} us: n={b[e][0]:6d}  sum={b[e][1]/1e3:8.1f} ms  avg={b[e][1]/b[e][0]:7.1f} us")
