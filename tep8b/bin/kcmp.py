#!/usr/bin/env python3
"""kcmp.py A.trace.json.gz B.trace.json.gz [TOP] [MARK] [STRIDE] (TEP8B; run on a compute node, prints < 6 KB): per decode round
(MARK kernel to MARK kernel, stepbrk.py's definition) on one rank of each trace: median wall / GPU-busy / idle, then
per-kernel-name mean us per round (sum over the round, averaged over rounds) for A and B and the B - A delta, sorted by
|delta| (top TOP). A = reference (served TEP4), B = candidate (hybrid)."""
import gzip
import json
import re
import statistics as st
import sys
from collections import defaultdict

TOP = int(sys.argv[3]) if len(sys.argv) > 3 else 30
MARK = sys.argv[4] if len(sys.argv) > 4 else '_q38_mk_mtp_ple_prepare'
STRIDE = int(sys.argv[5]) if len(sys.argv) > 5 else 1  # MARK occurs STRIDE times per round (e.g. q38_mkgdn_core 36)


def rounds(path):
    ev = json.load(gzip.open(path, 'rt'))['traceEvents']
    g = sorted((e for e in ev if e.get('ph') == 'X' and e.get('cat') == 'kernel'), key=lambda e: e['ts'])
    nm = [re.sub(r'\(.*', '', e['name'])[:80] for e in g]
    mk = [i for i, n in enumerate(nm) if n.startswith(MARK)][::STRIDE]
    if len(mk) < 2:
        c = defaultdict(lambda: [0, 0.0])
        for n, e in zip(nm, g):
            c[n][0] += 1
            c[n][1] += e['dur']
        print(f'{path[-40:]}: {len(g)} kernels, {len(mk)} marks; top by count:')
        for n, (k, d) in sorted(c.items(), key=lambda t: -t[1][0])[:25]:
            print(f'  {k:6d} {d:10.1f}  {n}')
        sys.exit(1)
    out = []
    for lo, hi in zip(mk, mk[1:]):
        busy, cs, ce = 0.0, None, None
        per = defaultdict(float)
        cnt = defaultdict(int)
        for i in range(lo, hi):
            cnt[nm[i]] += 1
            s, e = g[i]['ts'], g[i]['ts'] + g[i]['dur']
            per[nm[i]] += g[i]['dur']
            if cs is None or s > ce:
                if cs is not None:
                    busy += ce - cs
                cs, ce = s, e
            else:
                ce = max(ce, e)
        busy += ce - cs
        out.append((g[hi]['ts'] - g[lo]['ts'], busy, per, cnt))
    return out


ra, rb = rounds(sys.argv[1]), rounds(sys.argv[2])
for lab, r in (('A', ra), ('B', rb)):
    print(f'{lab}: rounds {len(r)} wall med {st.median(x[0] for x in r):.1f} busy med {st.median(x[1] for x in r):.1f} '
          f'idle med {st.median(x[0] - x[1] for x in r):.1f} us')


def mean_per(r):
    m = defaultdict(float)
    c = defaultdict(float)
    for _, _, per, cnt in r:
        for k, v in per.items():
            m[k] += v / len(r)
            c[k] += cnt[k] / len(r)
    return m, c


(ma, ca), (mb, cb) = mean_per(ra), mean_per(rb)
keys = set(ma) | set(mb)
rows = sorted(keys, key=lambda k: -abs(mb.get(k, 0) - ma.get(k, 0)))
print(f'kernel sum A {sum(ma.values()):.1f} B {sum(mb.values()):.1f} us/round')
for k in rows[:TOP]:
    print(f'{ma.get(k, 0):8.1f} {mb.get(k, 0):8.1f} {mb.get(k, 0) - ma.get(k, 0):+8.1f}  n {ca.get(k, 0):5.1f} {cb.get(k, 0):5.1f}  {k[:64]}')
