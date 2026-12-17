#!/usr/bin/env python3
"""arshare.py PROFDIR [GRID] (DEP1 rung 0, CPU): the AR share of the draft's D6 hcpf_finalize at rows 1 from one
4-rank Kineto window (4 *-TP-<r>-*.trace.json.gz files in PROFDIR).

Per launch k (grid GRID, default 1,5,1 = rows 1), matched across ranks by order and checked by time:
  s_r  kernel start, e_r end, p_r latest end of the kernels started in the 50 us before it (PDL: the kernel may start early),
  a_r = max(s_r, p_r)   when rank r's own data is ready (FC2 done; the shared expert joins by event before launch)
  L    the last-ready rank (max a_r)
  span = max_r e_r - a_L       what the kernel costs the critical path after the last rank is ready
  own  = e_L - a_L             the last rank's own work (its peers' data is already there): local finalize, push
                               issue, 4-way sum and fold; an upper bound on the EP1 local finalize + fold work
  ar_lo = span - own           AR share, conservative (own keeps the push issue and the peer sum)
  ar_hop = ar_lo + max(0, HOP - gap2)  AR share if the last rank's own span still waits out the next rank's hop
Also: dur per rank, end spread, and how often a non-last rank ends before a_L (clock offset check: physically every
rank waits for L's data, so e_r >= a_L for all r).
Prints medians / p10 / p90 over launches. Kineto clocks: one node, one host clock (CUPTI); offsets are unknown, so the
check line above is the evidence the alignment is good enough.
"""
import glob
import gzip
import json
import os
import re
import statistics as st
import sys

d = sys.argv[1]
grid = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "1,5,1").split(",")]
NAME = "hcpf_finalize_kernel"
HOP = 1.53  # ar1 §2 NVLink push one-way: the last rank still waits HOP - gap2 for the next rank's partial


def load(path):
    ev = json.load(gzip.open(path))["traceEvents"]
    ks = [e for e in ev if e.get("cat") == "kernel" and "dur" in e]
    ks.sort(key=lambda e: e["ts"])
    out = []
    for i, e in enumerate(ks):
        if NAME in e["name"] and list(e["args"].get("grid", [])) == grid:
            # inputs ready: the latest end among kernels started in the 50 us before it, any stream (FC2 under PDL,
            # the shared-expert branch, the HC gate stream; graph kernels' stream ids are not the dependency order)
            j, prev = i - 1, None
            while j >= 0 and e["ts"] - ks[j]["ts"] < 50:
                if prev is None or ks[j]["ts"] + ks[j]["dur"] > prev["ts"] + prev["dur"]:
                    prev = ks[j]
                j -= 1
            out.append((e["ts"], e["ts"] + e["dur"], (prev["ts"] + prev["dur"]) if prev else e["ts"],
                        prev["name"][:40] if prev else ""))
    return out


files = {}
for f in glob.glob(os.path.join(d, "*.trace.json.gz")):
    m = re.search(r"-TP-(\d+)-", f)
    if m:
        files[int(m.group(1))] = f
assert sorted(files) == [0, 1, 2, 3], files
L = {r: load(files[r]) for r in range(4)}
n = min(len(v) for v in L.values())
print("launches per rank", {r: len(v) for r, v in L.items()}, "grid", grid)
print("prev kernel names (rank 0):", sorted({x[3] for x in L[0]})[:4])
rows = []
skip = 0
for k in range(n):
    s = [L[r][k][0] for r in range(4)]
    e = [L[r][k][1] for r in range(4)]
    p = [L[r][k][2] for r in range(4)]
    if max(s) - min(s) > 200:  # not the same launch
        skip += 1
        continue
    a = [max(s[r], p[r]) for r in range(4)]
    lr = max(range(4), key=lambda r: a[r])
    span = max(e) - a[lr]
    own = e[lr] - a[lr]
    early = sum(1 for r in range(4) if r != lr and e[r] < a[lr])
    gap2 = a[lr] - sorted(a)[-2]  # last-ready lead over the next rank: > ~3 us means its peers' data is already there
    rows.append(dict(span=span, own=own, ar_lo=span - own, ar_hop=span - own + max(0.0, HOP - gap2), dur=[e[r] - s[r] for r in range(4)],
                     endspread=max(e) - min(e), skew=max(a) - min(a), gap2=gap2, early=early, lr=lr,
                     pdl=sum(1 for r in range(4) if p[r] > s[r])))


def q(xs):
    xs = sorted(xs)
    return "p10 %.2f p50 %.2f p90 %.2f" % (xs[len(xs) // 10], st.median(xs), xs[(9 * len(xs)) // 10])


print("matched", len(rows), "skipped", skip)
for k in ("span", "own", "ar_lo", "ar_hop", "gap2", "endspread", "skew"):
    print("%-9s %s" % (k, q([r[k] for r in rows])))
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 99)):
    b = [r for r in rows if lo <= r["gap2"] < hi]
    if b:
        print("gap2 [%g,%g) n %2d  own p50 %.2f min %.2f  span p50 %.2f" % (
            lo, hi, len(b), st.median(r["own"] for r in b), min(r["own"] for r in b), st.median(r["span"] for r in b)))
print("dur all   ", q([x for r in rows for x in r["dur"]]))
print("dur min/rank", q([min(r["dur"]) for r in rows]), "| max/rank", q([max(r["dur"]) for r in rows]))
print("early-end ranks (clock check, want 0):", sum(r["early"] for r in rows), "of", 3 * len(rows))
print("last-ready rank histogram", {i: sum(1 for r in rows if r["lr"] == i) for i in range(4)},
      "| launches where prev ended after start (PDL early start):", sum(r["pdl"] for r in rows), "of", 4 * len(rows))
