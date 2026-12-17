#!/usr/bin/env python3
"""ht8.py DIR [DIR ...] [--skip N] [--lines N] (TEP8C; one shot on Hecate, prints < 10 KB): profiler-off cross-node split of the
TEP8H hybrid from host_trace (SGLANG_Q35MF_HOST_TRACE, GLUE2 GB/GE events), every rank file of each DIR (one boot).

Per rank, cycles V0 -> next V0 with the most common GPU-mark sequence (as hcx4/an/htspan.py):
  vspan  verify graph span (V0's GB -> GE): holds the first 8-rank sync of the round (layer-0 MoE finalize), so a rank
         whose node starts the round early waits there, and its span grows by that node's lead (the skew K)
  xspan  the other graph spans of the cycle (pv1, merged extend+draft), summed
  period V0 -> next V0 (lockstep: equal on every rank)
  lead   host lead at the verify GB: GPU event time - host mark time, minus the minimum of that chunk (each chunk starts
         after an idle gap, where the GPU waits on the host); ~0 = the GPU waited on the host for this graph
Per DIR: node means (node = host in the file name) and K = vspan(node A) - vspan(node B), with the node that starts
late (smaller vspan) as B. One-node DIRs (TEP4 gate) print the node level only."""
import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict

V0, GB, GE = 16, 72, 73
NAMES = {13: 'D0', 14: 'DG', 15: 'D1', 16: 'V0', 17: 'V1', 19: 'X1', 72: 'GB', 73: 'GE', 74: 'PB', 75: 'PE'}
argv = sys.argv[1:]
SKIP, LINES = 50, 0
for opt in ('--skip', '--lines'):
    if opt in argv:
        i = argv.index(opt)
        if opt == '--skip':
            SKIP = int(argv[i + 1])
        else:
            LINES = int(argv[i + 1])  # read only the first LINES json lines per rank file (quick checks)
        del argv[i:i + 2]


def q(v):
    v = sorted(v)
    if not v:
        return '-'
    return '%8.2f [%7.2f %7.2f] n%d' % (st.median(v), v[len(v) // 10], v[9 * len(v) // 10], len(v))


def read_rank(f):
    cyc = defaultdict(list)
    for n, line in enumerate(open(f)):
        if LINES and n >= LINES:
            break
        r = json.loads(line)
        if r.get('kind') != 'chunk' or not r.get('gpu'):
            continue
        m = r['marks']
        trip = [m[i:i + 3] for i in range(0, len(m), 3)]
        g = [x for x in r['gpu'] if x[0] < 200]
        lag = [ns - trip[idx][1] for c, idx, ns in g if idx < len(trip) and trip[idx][0] == c]
        m0 = min(lag) if lag else 0
        vs = [i for i, x in enumerate(g) if x[0] == V0]
        for a, b in zip(vs, vs[1:]):
            codes = tuple(x[0] for x in g[a:b + 1])
            t = [x[2] / 1e3 for x in g[a:b + 1]]
            c, idx, ns = g[a + 1]
            ld = (ns - trip[idx][1] - m0) / 1e3 if c == GB and idx < len(trip) and trip[idx][0] == c else None
            cyc[codes].append((t, ld))
    return cyc


def main():
    for D in argv:
        tag = os.path.basename(D.rstrip('/'))
        per_node = defaultdict(list)
        for f in sorted(glob.glob(os.path.join(D, 'ht-r*.jsonl'))):
            parts = os.path.basename(f).split('-')
            rank, host = parts[1], parts[2].split('.')[0]
            cyc = read_rank(f)
            if not cyc:
                print(f'== {tag} {rank} {host}: no cycles')
                continue
            top, ts = max(cyc.items(), key=lambda kv: len(kv[1]))
            ts = ts[SKIP:]
            n_all = sum(len(v) for v in cyc.values())
            if len(top) < 3 or top[1:3] != (GB, GE) or not ts:
                print(f'== {tag} {rank} {host}: top sequence not V0 GB GE ... ({len(ts)} cycles)')
                continue
            spans = [j for j in range(len(top) - 1) if top[j] == GB and top[j + 1] == GE]
            vsp = [t[2] - t[1] for t, _ in ts]
            xsp = [sum(t[j + 1] - t[j] for j in spans[1:]) for t, _ in ts]
            per = [t[-1] - t[0] for t, _ in ts]
            ld = [x for _, x in ts if x is not None]
            print(f'== {tag} {rank} {host}: {len(ts)}/{n_all} cycles of ' + ' '.join(NAMES.get(c, str(c)) for c in top))
            print(f'   vspan {q(vsp)} | xspan {q(xsp)} | period {q(per)} | lead {q(ld)}')
            per_node[host].append((st.median(vsp), st.median(xsp), st.median(per), st.median(ld) if ld else float('nan')))
        if not per_node:
            continue
        lv = {h: tuple(st.fmean(x[k] for x in v) for k in range(4)) for h, v in per_node.items()}
        for h, (a, b, c, d) in lv.items():
            print(f'  {tag} node {h} ranks {len(per_node[h])}: vspan {a:8.2f} xspan {b:8.2f} period {c:8.2f} lead {d:8.2f} us')
        if len(lv) == 2:
            (ha, a), (hb, b) = sorted(lv.items(), key=lambda kv: -kv[1][0])
            print(f'  {tag} K = vspan {ha} - vspan {hb} = {a[0] - b[0]:+.2f} us/step (xspan diff {a[1] - b[1]:+.2f}, '
                  f'lead {ha} {a[3]:.1f} vs {hb} {b[3]:.1f})')


main()
