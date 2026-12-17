"""g1pm.py RUN.jsonl [REF.jsonl ...] (TOPX3, lead ruling 18:1x 12-16): G1c drift, reg (pos 0) vs base (pos 1), two readouts.
standard = pooled over each prompt's own common id prefix (the historical bar: mean <= 0.026, p99 <= 0.35, first-div
median >= 12). position-matched = the same token positions for every run given: per prompt, up to the earliest first
divergence over all runs (base arms must be byte-identical). GATE ON POSITION-MATCHED (lead 12-16): a later divergence
pools more late tokens and inflates the standard p99 without any regression."""
import json
import statistics as st
import sys


def load(p):
    g = {}
    for line in open(p):
        if line.startswith('{'):
            r = json.loads(line)
            if r.get('kind') == 'g1c':
                g[(r['pos'], r['i'])] = r
    return g


def fd(g, i):
    r, b = g[(0, i)], g[(1, i)]
    for t, (x, y) in enumerate(zip(r['ids'], b['ids'])):
        if x != y:
            return t
    return len(r['ids'])


def q(v, f):
    return v[int(f * (len(v) - 1))]


runs = {p: load(p) for p in sys.argv[1:]}
n = len({i for (_, i) in next(iter(runs.values()))})
first = next(iter(runs.values()))
for p, g in runs.items():
    assert all(g[(1, i)]['ids'] == first[(1, i)]['ids'] and g[(1, i)]['lps'] == first[(1, i)]['lps'] for i in range(n)), \
        f'{p}: base arm differs from {sys.argv[1]}; position-matched needs identical base arms'
cut = {i: min(fd(g, i) for g in runs.values()) for i in range(n)}
for p, g in runs.items():
    s = sorted(abs(g[(0, i)]['lps'][t] - g[(1, i)]['lps'][t]) for i in range(n) for t in range(fd(g, i)))
    m = sorted(abs(g[(0, i)]['lps'][t] - g[(1, i)]['lps'][t]) for i in range(n) for t in range(cut[i]))
    print(f'{p}\n  standard        n {len(s)} mean {st.mean(s):.4f} p99 {q(s, .99):.3f} first-div median '
          f'{st.median([fd(g, i) for i in range(n)]):.1f}\n  position-matched n {len(m)} mean {st.mean(m):.4f} '
          f'p99 {q(m, .99):.3f} max {m[-1]:.3f}')
