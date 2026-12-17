"""p4m11.py RESULTS.jsonl: plain-boot ABBA read (A = D = base, B = C = candidate; TOPX7 m11p4 form). Per rep k >= 1 present in
all four boots: (B+C)/2 - (A+D)/2, plus D - A (drift) and C - B (candidate A/A). Mean, se and median of each."""
import json
import statistics as st
import sys

by = {}
for l in open(sys.argv[1]):
    if l.strip().startswith('{'):
        r = json.loads(l)
        if r.get('kind') == 'pass':
            by.setdefault(r['arm'], {})[r['rep']] = r['step_ms']
for a in sorted(by):
    v = [by[a][k] for k in sorted(by[a]) if k >= 1]
    print(a, len(v), 'mean %.4f median %.4f sd %.4f' % (st.mean(v), st.median(v), st.stdev(v)))
ks = sorted(set.intersection(*(set(by.get(a, {})) for a in ('g+A', 'g+B', 'g+C', 'g+D'))) - {0})
g = lambda a, k: by[a][k]
for name, f in (('(B+C)/2-(A+D)/2', lambda k: (g('g+B', k) + g('g+C', k) - g('g+A', k) - g('g+D', k)) / 2),
                ('D-A', lambda k: g('g+D', k) - g('g+A', k)), ('C-B', lambda k: g('g+C', k) - g('g+B', k))):
    v = [f(k) for k in ks]
    print('%-16s mean %+.4f se %.4f median %+.4f n %d' % (name, st.mean(v), st.stdev(v) / len(v) ** .5, st.median(v), len(v)))
