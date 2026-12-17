#!/usr/bin/env python3
"""stepbrk.py TRACE.json.gz [TOP]: per decode round (between _qwen4_ple_verify_prepare kernels) on one rank: median
round wall, GPU-busy (union of kernel intervals), and per kernel name median us/round and count/round (top TOP)."""
import gzip, json, re, statistics as st, sys
from collections import defaultdict
ev = json.load(gzip.open(sys.argv[1], 'rt'))['traceEvents']
TOP = int(sys.argv[2]) if len(sys.argv) > 2 else 40
g = sorted((e for e in ev if e.get('ph') == 'X' and e.get('cat') == 'kernel'), key=lambda e: e['ts'])
nm = [re.sub(r'\(.*', '', e['name'])[:70] for e in g]
MARK = sys.argv[3] if len(sys.argv) > 3 else '_q38_mk_mtp_ple_prepare'
mk = [i for i, n in enumerate(nm) if n.startswith(MARK)]
rounds = []
for lo, hi in zip(mk, mk[1:]):
    wall = g[hi]['ts'] - g[lo]['ts']
    busy, cur_s, cur_e = 0.0, None, None
    per = defaultdict(lambda: [0.0, 0])
    for i in range(lo, hi):
        s, e = g[i]['ts'], g[i]['ts'] + g[i]['dur']
        per[nm[i]][0] += g[i]['dur']; per[nm[i]][1] += 1
        if cur_s is None or s > cur_e:
            if cur_s is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    rounds.append((wall, busy, dict(per)))
print('rounds', len(rounds), 'wall med %.1f us' % st.median(r[0] for r in rounds), 'busy med %.1f us' % st.median(r[1] for r in rounds),
      'idle med %.1f us' % st.median(r[0] - r[1] for r in rounds))
names = defaultdict(list)
for _, _, per in rounds:
    for k, (d, c) in per.items():
        names[k].append((d, c))
tot = sorted(((st.median(d for d, c in v) if len(v) == len(rounds) else sum(d for d, c in v) / len(rounds), st.median(c for d, c in v), k)
              for k, v in names.items()), reverse=True)
s = 0
for d, c, k in tot[:TOP]:
    s += d
    print('%8.1f us  x%4.0f  %s' % (d, c, k))
print('top sum %.1f of kernel sum %.1f' % (s, sum(d for d, c, k in tot)))
