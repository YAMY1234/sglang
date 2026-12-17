#!/usr/bin/env python3
"""exposed.py TRACE.json.gz [MARK] [TOP]: critical-path attribution on one rank's single decode stream. Kernels in end
order; exposed_i = end_i - max(end_{i-1}, start_i) (PDL launch-ahead and waits are not counted twice). Per round
(MARK kernel to MARK kernel): kernels/round, exposed sum, gaps (idle), and per kernel name median exposed us/round."""
import gzip, json, re, statistics as st, sys
from collections import defaultdict
ev = json.load(gzip.open(sys.argv[1], 'rt'))['traceEvents']
MARK = sys.argv[2] if len(sys.argv) > 2 else '_q38_mk_mtp_ple_prepare'
TOP = int(sys.argv[3]) if len(sys.argv) > 3 else 40
g = sorted((e for e in ev if e.get('ph') == 'X' and e.get('cat') == 'kernel'), key=lambda e: e['ts'] + e['dur'])
nm = [re.sub(r'\(.*', '', e['name'])[:70] for e in g]
mk = [i for i, n in enumerate(nm) if n.startswith(MARK)]
R = []
for lo, hi in zip(mk, mk[1:]):
    per = defaultdict(float); cnt = defaultdict(int); gap = 0.0
    prev = g[lo - 1]['ts'] + g[lo - 1]['dur'] if lo else g[lo]['ts']
    for i in range(lo, hi):
        s, e = g[i]['ts'], g[i]['ts'] + g[i]['dur']
        if s > prev:
            gap += s - prev
        per[nm[i]] += max(0.0, e - max(prev, s)); cnt[nm[i]] += 1
        prev = max(prev, e)
    R.append((hi - lo, sum(per.values()), gap, per, cnt))
print('rounds', len(R), 'kernels/round', st.median(r[0] for r in R), 'exposed med %.1f' % st.median(r[1] for r in R),
      'gap med %.1f' % st.median(r[2] for r in R))
keys = set(k for r in R for k in r[3])
rows = sorted(((st.median(r[3].get(k, 0.0) for r in R), st.median(r[4].get(k, 0) for r in R), k) for k in keys), reverse=True)
for d, c, k in rows[:TOP]:
    print('%8.1f us  x%4.0f  %5.2f us/call  %s' % (d, c, d / c if c else 0, k))
