#!/usr/bin/env python3
"""segmed.py DIR COL: median over all segments ending in collective COL (substring), per kernel position (k-th kernel
of the segment in start order, rank 0's order), start/end relative to the previous collective's end, per rank."""
import gzip, json, re, statistics as st, sys
COLS = ('moe_finalize_all_reduce', 'tep_allreduce')
D, WANT = sys.argv[1], sys.argv[2]
segs = {}
for r in range(4):
    ev = json.load(gzip.open(f'{D}/tp{r}.json.gz', 'rt'))['traceEvents']
    g = sorted((e for e in ev if e.get('ph') == 'X' and e.get('cat') == 'kernel'), key=lambda e: e['ts'])
    nm = [re.sub(r'\(.*', '', e['name']) for e in g]
    mk = [i for i, n in enumerate(nm) if n.startswith('_q38_mk_mtp_ple_prepare') or n.startswith('_qwen4_ple_verify_prepare')]
    out = []
    for lo, hi in zip(mk, mk[1:]):
        cols = [i for i in range(lo, hi) if any(c in nm[i] for c in COLS)]
        for a, b in zip(cols, cols[1:]):
            if WANT not in nm[b]:
                continue
            t0 = g[a]['ts'] + g[a]['dur']
            out.append([(nm[i][:58], g[i]['ts'] - t0, g[i]['ts'] + g[i]['dur'] - t0) for i in range(a + 1, b + 1)])
    segs[r] = out
n = min(len(segs[r]) for r in range(4))
sig = lambda s: tuple(x[0] for x in s)
ok = [i for i in range(n) if len({sig(segs[r][i]) for r in range(4)}) == 1]
print('segments', n, 'same kernel sequence on all ranks', len(ok))
from collections import Counter
common = Counter(sig(segs[0][i]) for i in ok).most_common(1)[0]
use = [i for i in ok if sig(segs[0][i]) == common[0]]
print('most common sequence used:', len(use), 'segments')
print(f"{'kernel':58s} | " + ' | '.join(f'r{r} start   end' for r in range(4)))
for p, name in enumerate(common[0]):
    cells = []
    for r in range(4):
        s = st.median(segs[r][i][p][1] for i in use)
        e = st.median(segs[r][i][p][2] for i in use)
        cells.append(f'{s:6.2f} {e:6.2f}')
    print(f'{name:58s} | ' + ' | '.join(cells))
