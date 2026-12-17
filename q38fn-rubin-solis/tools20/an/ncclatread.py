#!/usr/bin/env python3
"""ncclatread.py SUMMARY (TOOLS20, one shot, text only): small-collective latency readout of a T20_LAT=1 ncclinit run.
Per case (op-dtype-elements) and arm: rank-mean eager and CUDA-graph us/call; then pip (lazy*) vs sm_107 build (b107*):
mean of the arm means, build - pip, and the arm-to-arm spread inside each group."""
import ast
import re
import statistics as st
import sys

arm, rows = None, {}
for ln in open(sys.argv[1]):
    m = re.match(r'ARM (\S+)', ln)
    if m:
        arm = m.group(1)
        continue
    if 'lat (eager us/call, graph us/call)' in ln and arm:
        d = ast.literal_eval(ln.split(')', 1)[1].strip())
        for k, (e, g) in d.items():
            rows.setdefault(k, {}).setdefault(arm, []).append((e, g))
for k, per in rows.items():
    am = {a: (st.fmean(x[0] for x in v), st.fmean(x[1] for x in v)) for a, v in per.items()}
    print(k, ' '.join('%s %.2f/%.2f' % (a, e, g) for a, (e, g) in am.items()))
    grp = {'pip': [v for a, v in am.items() if a.startswith('lazy')], 'b107': [v for a, v in am.items() if a.startswith('b107')]}
    if grp['pip'] and grp['b107']:
        for i, name in ((0, 'eager'), (1, 'graph')):
            p, b = [x[i] for x in grp['pip']], [x[i] for x in grp['b107']]
            print('   %s pip %.2f (spread %.2f) build %.2f (spread %.2f) build-pip %+.2f us' % (
                name, st.fmean(p), max(p) - min(p), st.fmean(b), max(b) - min(b), st.fmean(b) - st.fmean(p)))
