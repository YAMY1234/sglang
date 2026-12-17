"""rb1read.py RUNDIR [RUNDIR...] (TOPX8 12-17, run ON the cluster; prints a short text summary): tp4g1 B1-form readout.
Per run: step_ms of passes with rep >= 1 (mean, sd, n), AL, boot_s, G1c ids / logprobs bit-identical vs the first run,
and engagement line counts in g_A/server.log. Then pairwise step differences vs the first run and ABBA-style means."""
import json
import re
import statistics as st
import sys

ENG = ['Q38_FCE_ENGAGED', 'Q38_FIN_F_ENGAGED', 'EAGER2_R3', 'SAMP1 K1', 'SAMP1 K2', 'rs-d1', 'QSA11', 'GLUE8',
       'Traceback', 'NaN']


def load(rd):
    p, g = [], {}
    boot = None
    for l in open(rd + '/results.jsonl'):
        if not l.startswith('{'):
            continue
        d = json.loads(l)
        if d.get('kind') == 'pass' and int(d.get('rep', 0)) >= 1:
            p.append((float(d['step_ms']), float(d['al'])))
        elif d.get('kind') == 'g1c':
            g[(d['pos'], d['i'])] = (d['ids'], d['lps'])
        elif d.get('kind') == 'boot':
            boot = d.get('boot_s')
    eng = {}
    try:
        txt = open(rd + '/g_A/server.log', errors='replace').read()
        eng = {k: len(re.findall(re.escape(k), txt)) for k in ENG}
    except OSError:
        pass
    return p, g, boot, eng


runs = sys.argv[1:]
data = {r: load(r) for r in runs}
ref = data[runs[0]][1]
means = {}
for r in runs:
    p, g, boot, eng = data[r]
    s = [x for x, _ in p]
    means[r] = st.mean(s) if s else float('nan')
    ids = sum(1 for k in ref if k in g and g[k][0] == ref[k][0])
    lps = sum(1 for k in ref if k in g and g[k][1] == ref[k][1])
    print(f'{r.rstrip("/").split("/")[-1]} step {means[r]:.4f} sd {st.pstdev(s) if s else 0:.4f} n {len(s)} '
          f'AL {st.mean(a for _, a in p) if p else 0:.4f} boot_s {boot} G1c ids {ids}/{len(ref)} lps {lps}/{len(ref)} '
          f'eng {",".join(f"{k}:{v}" for k, v in eng.items() if v)}')
    print('   reps', [round(x, 4) for x in s])
names = [r.rstrip('/').split('/')[-1] for r in runs]
for r, n in zip(runs[1:], names[1:]):
    print(f'{n} - {names[0]}: {means[r] - means[runs[0]]:+.4f}')
