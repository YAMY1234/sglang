#!/usr/bin/env python3
"""g1cmp.py RESULTS.jsonl: tp4g1 G1c readout for any number of arms/positions. Position 0 is the reference.
Per position: arm, prompts, ids identical (count), logprobs bit-identical (count), first id divergence (min / median
over diverged prompts), mean |dlp| over the common id prefix, real AL mean. BITWISE = every prompt identical in ids and
logprobs to position 0."""
import json
import statistics as st
import sys

rows = [json.loads(x) for x in open(sys.argv[1]) if x.startswith('{')]
g = {}
for r in rows:
    if r.get('kind') == 'g1c':
        g.setdefault(r['pos'], {})[r['i']] = r
ref = g.get(0, {})
for pos in sorted(g):
    cur = g[pos]
    arm = next(iter(cur.values()))['arm']
    same_ids = same_lp = 0
    divs, dl = [], []
    for i, r in cur.items():
        a = ref.get(i)
        if a is None:
            continue
        same_ids += a['ids'] == r['ids']
        same_lp += a['ids'] == r['ids'] and a['lps'] == r['lps']
        k = next((j for j, (x, y) in enumerate(zip(a['ids'], r['ids'])) if x != y), None)
        if k is not None:
            divs.append(k)
        n = k if k is not None else min(len(a['ids']), len(r['ids']))
        dl += [abs(x - y) for x, y in zip(a['lps'][:n], r['lps'][:n])]
    n = len(cur)
    print('pos %d arm %s n %2d ids_same %2d lps_same %2d div %s dlp_mean %.2e al %.3f %s' % (
        pos, arm, n, same_ids, same_lp, (min(divs), st.median(divs)) if divs else '-', st.mean(dl) if dl else 0.0,
        st.mean(r['al'] for r in cur.values() if r['al']), 'BITWISE' if same_lp == n else ''))
