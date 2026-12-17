#!/usr/bin/env python3
"""g1x.py RUNDIR [RUNDIR...] (TOPX9 12-17, run ON the cluster): cross-boot G1c compare for acc-form runs. Reference = position 0
of the first run. Per run and position: prompts, ids identical, logprobs bit-identical, first divergence, real AL; plus passkey."""
import json
import sys


def load(rd):
    g, gate = {}, []
    for x in open(rd + '/results.jsonl'):
        if not x.startswith('{'):
            continue
        r = json.loads(x)
        if r.get('kind') == 'g1c':
            g.setdefault(r['pos'], {})[r['i']] = r
        elif r.get('kind') == 'gate':
            gate.append(r)
    return g, gate


runs = sys.argv[1:]
ref = load(runs[0])[0].get(0, {})
for rd in runs:
    g, gate = load(rd)
    for pos in sorted(g):
        cur = g[pos]
        ids = lps = 0
        divs = []
        for i, r in cur.items():
            a = ref.get(i)
            if a is None:
                continue
            ids += a['ids'] == r['ids']
            lps += a['ids'] == r['ids'] and a['lps'] == r['lps']
            k = next((j for j, (x, y) in enumerate(zip(a['ids'], r['ids'])) if x != y), None)
            if k is not None:
                divs.append(k)
        al = [r.get('al') for r in cur.values() if isinstance(r.get('al'), (int, float))]
        print(f"{rd.rstrip('/').split('/')[-1]} pos {pos} n {len(cur)} ids_same {ids} lps_same {lps} first_div {min(divs) if divs else '-'}"
              f" al {round(sum(al) / len(al), 4) if al else '-'} {'BITWISE' if ids == lps == len(cur) else 'DIFF'}")
    for r in gate:
        print(f"  gate {r.get('part')} {r.get('passed')}/{r.get('total')}")
