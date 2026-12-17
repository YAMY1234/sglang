#!/usr/bin/env python3
"""rankseg1.py DIR STEP SITE: one segment (between collective SITE-1 and SITE of step STEP) on all 4 ranks side by side:
kernel, stream, start/end relative to the previous collective's end on that rank."""
import gzip, json, re, sys
COL = ('moe_finalize_all_reduce', 'tep_allreduce')
D, S, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = {}
for r in range(4):
    ev = json.load(gzip.open(f'{D}/tp{r}.json.gz', 'rt'))['traceEvents']
    g = sorted((e for e in ev if e.get('ph') == 'X' and e.get('cat') == 'kernel'), key=lambda e: e['ts'])
    nm = [re.sub(r'\(.*', '', e['name']) for e in g]
    mk = [i for i, n in enumerate(nm) if n.startswith('_q38_mk_mtp_ple_prepare') or n.startswith('_qwen4_ple_verify_prepare')]
    lo, hi = mk[S], mk[S + 1]
    cols = [i for i in range(lo, hi) if any(c in nm[i] for c in COL)]
    a, b = cols[K - 1], cols[K]
    t0 = g[a]['ts'] + g[a]['dur']
    out[r] = [(nm[i][:60], g[i].get('args', {}).get('stream'), g[i]['ts'] - t0, g[i]['ts'] + g[i]['dur'] - t0)
              for i in range(a, b + 1)]
for r in range(4):
    print(f'--- rank {r}')
    for n, s, t1, t2 in out[r]:
        print(f'{n:60s} s{s:<5} {t1:7.2f} {t2:7.2f}')
