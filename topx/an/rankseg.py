#!/usr/bin/env python3
"""rankseg.py DIR: where the TEP4 rank-0 lead builds up. For every kernel instance (name, occurrence k inside its step)
present on all 4 ranks: start / end relative to the end of the previous collective on the same rank (tep_allreduce or
moe_finalize_all_reduce), its duration and stream. Prints, per kernel name (median over instances): r1..3 mean minus r0
for rel_start, duration and rel_end, plus the order inside the MoE / GDN segments."""
import gzip, json, re, statistics as st, sys
from collections import defaultdict
COL = ('moe_finalize_all_reduce', 'tep_allreduce')
D = sys.argv[1]
R = {}
for r in range(4):
    ev = json.load(gzip.open(f'{D}/tp{r}.json.gz', 'rt'))['traceEvents']
    g = sorted((e for e in ev if e.get('ph') == 'X' and e.get('cat') == 'kernel'), key=lambda e: e['ts'])
    nm = [re.sub(r'\(.*', '', e['name'])[:70] for e in g]
    mk = [i for i, n in enumerate(nm) if n.startswith('_q38_mk_mtp_ple_prepare') or n.startswith('_qwen4_ple_verify_prepare')]
    inst = {}
    for s, (lo, hi) in enumerate(zip(mk, mk[1:])):
        cnt = defaultdict(int)
        last_col_end = None
        for i in range(lo, hi):
            e = g[i]
            k = (s, nm[i], cnt[nm[i]])
            cnt[nm[i]] += 1
            inst[k] = dict(ts=e['ts'], end=e['ts'] + e['dur'], dur=e['dur'], stream=e.get('args', {}).get('stream'),
                           col_end=last_col_end, grid=str(e.get('args', {}).get('grid')))
            if any(c in nm[i] for c in COL):
                last_col_end = e['ts'] + e['dur']
    R[r] = inst
keys = [k for k in R[0] if all(k in R[r] for r in range(1, 4)) and all(R[r][k]['col_end'] for r in range(4))]
print('instances on all ranks', len(keys), 'of', len(R[0]))
agg = defaultdict(lambda: defaultdict(list))
for k in keys:
    name = k[1]
    for f in ('rs', 'dur', 're'):
        v = [(R[r][k]['ts'] - R[r][k]['col_end']) if f == 'rs' else R[r][k]['dur'] if f == 'dur' else
             (R[r][k]['end'] - R[r][k]['col_end']) for r in range(4)]
        agg[name][f].append(st.mean(v[1:]) - v[0])
        agg[name][f + '0'].append(v[0])
    agg[name]['stream'].append(R[0][k]['stream'])
    agg[name]['grid'].append(R[0][k]['grid'])
nst = len({k[0] for k in keys})
rows = []
for name, a in agg.items():
    rows.append((st.median(a['re0']), name, len(a['re']) / nst, st.median(a['rs0']), st.median(a['dur0']), st.median(a['re0']),
                 st.median(a['rs']), st.median(a['dur']), st.median(a['re']), st.mode(a['stream']), st.mode(a['grid'])))
print(f"{'name':70s} {'n/st':>5s} | r0: {'start':>6s} {'dur':>6s} {'end':>6s} | r123-r0: {'start':>6s} {'dur':>6s} {'end':>6s} | stream grid")
for re0, name, n, rs0, d0, e0, drs, dd, de, s, gr in sorted(rows):
    if n >= 1:
        print(f"{name:70s} {n:5.1f} | {rs0:6.2f} {d0:6.2f} {e0:6.2f} | {drs:+6.2f} {dd:+6.2f} {de:+6.2f} | {s} {gr}")
