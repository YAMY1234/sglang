#!/usr/bin/env python3
"""ksite.py (TEP8C; one shot on Hecate, prints < 20 KB). Kineto per-site readout for the TEP8H finalize pricing.

  ksite.py names TRACE [TOP]            per round (MARK to MARK): count/round, median us/round, median us/call per name
  ksite.py sites TRACE PAT [PAT ...]    every kernel whose name contains PAT: per in-round ordinal, median dur, median
                                        idle gap before it, kernel index in the round, the name of the kernel before it
  ksite.py skew PAT TRACE [TRACE ...]   ranks of one run: per occurrence k of PAT in each round, start and end of each
                                        rank's call relative to the latest end (same-node traces share a host clock; a
                                        cross-node pair is aligned on the sync's end, which all ranks leave together)
MARK = env KS_MARK (default _q38_mk_mtp_ple_prepare)."""
import gzip
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

MARK = os.environ.get('KS_MARK', '_q38_mk_mtp_ple_prepare')


def load(path):
    ev = json.load(gzip.open(path, 'rt'))['traceEvents']
    g = sorted((e for e in ev if e.get('ph') == 'X' and e.get('cat') == 'kernel'), key=lambda e: e['ts'])
    nm = [re.sub(r'\(.*', '', e['name'])[:90] for e in g]
    mk = [i for i, n in enumerate(nm) if n.startswith(MARK)]
    return g, nm, list(zip(mk, mk[1:]))


def med(x):
    x = list(x)
    return st.median(x) if x else float('nan')


def names(path, top=60):
    g, nm, R = load(path)
    per = defaultdict(list)
    for lo, hi in R:
        c = defaultdict(lambda: [0, 0.0])
        for i in range(lo, hi):
            c[nm[i]][0] += 1
            c[nm[i]][1] += g[i]['dur']
        for k, v in c.items():
            per[k].append(v)
    print(f'{os.path.basename(path)}: rounds {len(R)}, kernels/round {med(hi - lo for lo, hi in R)}, '
          f'wall med {med(g[hi]["ts"] - g[lo]["ts"] for lo, hi in R):.1f} us')
    rows = sorted(per.items(), key=lambda kv: -sum(v[1] for v in kv[1]) / len(R))
    for k, v in rows[:top]:
        print(f'{sum(x[1] for x in v) / len(R):9.1f} us/rd  x{sum(x[0] for x in v) / len(R):6.1f}  '
              f'{sum(x[1] for x in v) / max(1, sum(x[0] for x in v)):8.2f} us/call  {k}')


def sites(path, pats):
    g, nm, R = load(path)
    for pat in pats:
        occ = defaultdict(list)
        for lo, hi in R:
            k = 0
            for i in range(lo, hi):
                if pat in nm[i]:
                    prev_end = max(g[j]['ts'] + g[j]['dur'] for j in range(max(lo, i - 8), i)) if i > lo else g[i]['ts']
                    occ[k].append((g[i]['dur'], g[i]['ts'] - prev_end, i - lo, nm[i - 1] if i > lo else '-'))
                    k += 1
        print(f'== {pat}: rounds {len(R)}, calls/round {sum(len(v) for v in occ.values()) / max(1, len(R)):.1f}')
        for k in sorted(occ):
            v = occ[k]
            prevs = defaultdict(int)
            for x in v:
                prevs[x[3][:48]] += 1
            pv = max(prevs, key=prevs.get)
            print(f'  #{k:3d} n {len(v):3d} dur med {med(x[0] for x in v):8.2f} max {max(x[0] for x in v):8.2f}  '
                  f'gap med {med(x[1] for x in v):7.2f}  idx med {med(x[2] for x in v):6.0f}  prev {pv}')


def skew(pat, paths):
    runs = []
    for p in paths:
        g, nm, R = load(p)
        calls = []  # per round: list of (start, end) of PAT occurrences
        for lo, hi in R:
            calls.append([(g[i]['ts'], g[i]['ts'] + g[i]['dur']) for i in range(lo, hi) if pat in nm[i]])
        runs.append((os.path.basename(p), calls))
    nr = min(len(c) for _, c in runs)
    nk = min(min(len(x) for x in c[:nr]) for _, c in runs) if nr else 0
    print(f'== skew {pat}: ranks {len(runs)}, rounds {nr}, occurrences/round {nk}')
    for k in range(nk):
        lat = defaultdict(list)  # rank -> (start - max_end), aligned on the latest end of this occurrence
        for r in range(nr):
            ends = [c[r][k][1] for _, c in runs]
            ref = max(ends)
            for (name, c), e in zip(runs, ends):
                lat[name].append((c[r][k][0] - e, ref - e))
        line = '  '.join(f'{n[-24:-14]} s-e {med(x[0] for x in v):7.1f} e-lag {med(x[1] for x in v):6.1f}'
                         for n, v in lat.items())
        print(f'  #{k:3d} {line}')


def lead(pat, paths):
    """per rank: round mark start / end and the idle and busy time between the mark and the first PAT, all relative to
    that PAT call's end (median over rounds)."""
    print(f'== lead to first {pat}: mark_s, mark_e, idle, busy (us, relative to the first {pat} end), first {pat} dur')
    for p in paths:
        g, nm, R = load(p)
        v = []
        for lo, hi in R:
            j = next((i for i in range(lo, hi) if pat in nm[i]), None)
            if j is None:
                continue
            ref = g[j]['ts'] + g[j]['dur']
            idle, cur = 0.0, g[lo]['ts'] + g[lo]['dur']
            for i in range(lo + 1, j + 1):
                if g[i]['ts'] > cur:
                    idle += g[i]['ts'] - cur
                cur = max(cur, g[i]['ts'] + g[i]['dur'])
            v.append((g[lo]['ts'] - ref, g[lo]['ts'] + g[lo]['dur'] - ref, idle, g[j]['ts'] - g[lo]['ts'] - g[lo]['dur'] - idle,
                      g[j]['dur'], j - lo))
        print(f'  {os.path.basename(p)[-24:-14]} n {len(v)} ' + ' '.join(f'{med(x[k] for x in v):8.1f}' for k in range(6)))


def odiff(pa, pb, top=30):
    """A vs B (same kernel sequence): per (name, in-round ordinal) median dur; delta B - A summed per name and per
    position class: 'pre-W8' = the first kernel after each MoE finalize (FceFront count k, finalize done), else 'other'.
    Prints per-name sums and the top single (name, ordinal) deltas, with the layer (FceFront calls so far) of each."""
    def per(path):
        g, nm, R = load(path)
        d = defaultdict(list)
        for lo, hi in R:
            seen = defaultdict(int)
            lay = 0
            for i in range(lo, hi):
                k = (nm[i], seen[nm[i]])
                seen[nm[i]] += 1
                if 'FceFront' in nm[i]:
                    lay += 1
                d[k].append((g[i]['dur'], lay))
        return {k: (med(x[0] for x in v), med(x[1] for x in v), len(v)) for k, v in d.items()}
    a, b = per(pa), per(pb)
    common = [k for k in a if k in b]
    byname = defaultdict(lambda: [0.0, 0])
    for k in common:
        byname[k[0]][0] += b[k][0] - a[k][0]
        byname[k[0]][1] += 1
    print(f'== odiff (median per ordinal, B - A); A-only names {len(set(n for n, _ in a) - set(n for n, _ in b))}, '
          f'B-only {len(set(n for n, _ in b) - set(n for n, _ in a))}; sum of common deltas '
          f'{sum(v[0] for v in byname.values()):+.1f} us/round')
    for n, (dd, c) in sorted(byname.items(), key=lambda kv: -abs(kv[1][0]))[:top]:
        print(f'  {dd:+8.1f} over {c:4d} ordinals  {n[:80]}')
    print('  top single ordinals:')
    for k in sorted(common, key=lambda k: -abs(b[k][0] - a[k][0]))[:top]:
        print(f'  {b[k][0] - a[k][0]:+8.2f}  A {a[k][0]:7.2f} B {b[k][0]:7.2f}  layer {b[k][1]:4.0f}  #{k[1]:3d} {k[0][:70]}')


def omod(pa, pb, pat, mod, upto):
    """B - A median dur of PAT's in-round ordinals k < upto, grouped by k % mod (sum, mean, n), then ordinals >= upto."""
    def per(path):
        g, nm, R = load(path)
        d = defaultdict(list)
        for lo, hi in R:
            k = 0
            for i in range(lo, hi):
                if pat in nm[i]:
                    d[k].append(g[i]['dur'])
                    k += 1
        return {k: med(v) for k, v in d.items()}
    a, b = per(pa), per(pb)
    ks = sorted(set(a) & set(b))
    grp = defaultdict(list)
    for k in ks:
        grp[k % mod if k < upto else 'tail'].append(b[k] - a[k])
    print(f'== omod {pat} mod {mod} upto {upto}: A n {len(a)} B n {len(b)}')
    for gk, v in grp.items():
        print(f'  {str(gk):5s} n {len(v):4d} sum {sum(v):+8.2f} mean {sum(v) / len(v):+6.3f} us')


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'names':
        names(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 60)
    elif mode == 'sites':
        sites(sys.argv[2], sys.argv[3:])
    elif mode == 'odiff':
        odiff(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 30)
    elif mode == 'omod':
        omod(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
    elif mode == 'lead':
        lead(sys.argv[2], sys.argv[3:])
    elif mode == 'skew':
        skew(sys.argv[2], sys.argv[3:])
