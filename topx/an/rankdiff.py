#!/usr/bin/env python3
"""rankdiff.py DIR: kernel names whose count differs across the 4 ranks over the whole trace, and the longest kernels
per rank (stream, dur) -> finds rank-specific GPU work (e.g. a spinning collective) that could occupy SMs."""
import gzip, json, re, sys
from collections import Counter
D = sys.argv[1]
C, L, S = {}, {}, {}
for r in range(4):
    ev = json.load(gzip.open(f'{D}/tp{r}.json.gz', 'rt'))['traceEvents']
    g = [e for e in ev if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
    C[r] = Counter(re.sub(r'\(.*', '', e['name'])[:80] for e in g)
    L[r] = sorted(g, key=lambda e: -e['dur'])[:8]
    S[r] = Counter(e.get('args', {}).get('stream') for e in g)
    t = [e['ts'] for e in g]
    print(f'rank {r}: {len(g)} gpu events, span {(max(t) - min(t)) / 1e3:.1f} ms, streams {dict(S[r])}')
names = set().union(*C.values())
print('--- names with unequal counts')
for n in sorted(names):
    v = [C[r][n] for r in range(4)]
    if len(set(v)) > 1:
        print(v, n)
print('--- longest per rank')
for r in range(4):
    for e in L[r]:
        print(r, round(e['dur'], 1), e.get('args', {}).get('stream'), e['cat'], re.sub(r'\(.*', '', e['name'])[:80])
