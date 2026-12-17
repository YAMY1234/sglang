#!/usr/bin/env python3
"""cmp.py RUN [RUN ...] (TEP8B, runs ON Hecate, one shot via gpool-ssh; prints < 10 KB): tp4mb / tp4acc3 readout across runs.
Per run and arm: boot_s, step_ms per ISL over reps >= 1 (mean, median, n), AL mean. Greedy probes: bitwise ids + logprobs of
every (run, arm) against the first. G1c: per run, pos k vs pos 0 inside the run and vs the first run's pos 0 (ids equal,
logprobs equal, first divergence). Server logs (node 0 server.log + node 1 server-n1.log when present): counts of the
TEP8B engaged / REPCHECK / error lines."""
import json
import re
import statistics as st
import sys
from pathlib import Path

PATS = ['Q38_TEP_PUB_ENGAGED', 'HCPF_ENGAGED', 'Q38_FCE_ENGAGED', 'Q38_FIN_F_ENGAGED', 'Q38_LMHEAD_WSK_ENGAGED',
        'CTX_ALL_GPUS: context holder', 'TEP8H_REPCHECK DIVERGE', 'Traceback',
        'CAPTURE_MISS', 'FALLBACK']


def load(run):
    rows = []
    p = Path(run) / 'results.jsonl'
    if p.exists():
        for line in open(p):
            if line.startswith('{'):
                rows.append(json.loads(line))
    return rows


runs = sys.argv[1:]
data = {r: load(r) for r in runs}
for r, rows in data.items():
    print(f'== {r}  rows {len(rows)}  done {(Path(r) / "DONE").exists()}')
    arms = sorted({d.get('arm') for d in rows if d.get('arm')})
    for a in arms:
        boot = [d['boot_s'] for d in rows if d.get('arm') == a and d.get('kind') == 'boot']
        line = f'  {a}: boot {boot}'
        for isl in sorted({d['isl'] for d in rows if d.get('kind') == 'pass'}):
            v = [d['step_ms'] for d in rows if d.get('arm') == a and d.get('kind') == 'pass' and d['isl'] == isl
                 and d.get('rep', 0) >= 1 and d.get('step_ms')]
            al = [d['al'] for d in rows if d.get('arm') == a and d.get('kind') == 'pass' and d['isl'] == isl and d.get('al')]
            if v:
                line += f' | {isl}: mean {st.mean(v):.4f} med {st.median(v):.4f} sd {st.pstdev(v):.4f} n {len(v)} al {st.mean(al):.3f}'
        print(line)
        ad = Path(r) / a.replace('+', '_')
        for fn in ('server.log', 'server-n1.log'):
            f = ad / fn
            if f.exists():
                txt = open(f, errors='replace').read()
                c = {k: txt.count(k) for k in PATS if txt.count(k)}
                for cv in ('0', '1'):
                    nrc = len(re.findall(r'TEP8H_REPCHECK DIVERGE.*capture=' + cv, txt))
                    if nrc:
                        c['repcheck_capture=' + cv] = nrc
                last = re.findall(r'TEP8H_REPCHECK (?:ok|DIVERGE) checks=\d+ diverged=\d+', txt)
                if last:
                    c['repcheck_last'] = last[-1]
                print(f'    {fn}: {c}')
                for k in ('Traceback', 'TEP8H_REPCHECK DIVERGE'):
                    for m in list(re.finditer(re.escape(k) + r'.*', txt))[:3]:
                        print('      ', m.group(0)[:200])
# greedy probes
ref = None
for r, rows in data.items():
    for a in sorted({d.get('arm') for d in rows if d.get('kind') == 'greedy'}):
        g = {d['i']: d for d in rows if d.get('kind') == 'greedy' and d.get('arm') == a}
        if ref is None:
            ref = (r, a, g)
            print(f'greedy ref {Path(r).name}/{a}: {len(g)} probes')
            continue
        ids = sum(1 for i in g if i in ref[2] and g[i]['ids'] == ref[2][i]['ids'])
        lps = sum(1 for i in g if i in ref[2] and g[i]['lp'] == ref[2][i]['lp'])
        fd = [next((t for t, (x, y) in enumerate(zip(g[i]['ids'], ref[2][i]['ids'])) if x != y), None) for i in g if i in ref[2]]
        print(f'greedy {Path(r).name}/{a} vs ref: ids {ids}/{len(g)} lps {lps}/{len(g)} first-div {fd}')
# G1c
g0 = None
for r, rows in data.items():
    g = {(d['pos'], d['i']): d for d in rows if d.get('kind') == 'g1c'}
    if not g:
        continue
    pos = sorted({p for p, _ in g})
    n = len({i for _, i in g})
    if g0 is None:
        g0 = (r, g)
    for p in pos:
        for lab, base in (('in-run pos0', g), ('first-run pos0', g0[1])):
            if base is g and p == 0:
                continue
            ide = sum(1 for i in range(n) if (p, i) in g and (0, i) in base and g[(p, i)]['ids'] == base[(0, i)]['ids'])
            lpe = sum(1 for i in range(n) if (p, i) in g and (0, i) in base and g[(p, i)]['lps'] == base[(0, i)]['lps'])
            print(f'g1c {Path(r).name} pos {p} vs {lab}: ids {ide}/{n} lps {lpe}/{n}')
    for d in rows:
        if d.get('kind') == 'gate':
            print(f'gate {Path(r).name}: {d}')
