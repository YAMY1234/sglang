#!/usr/bin/env python3
"""engaged.py RUNDIR (TOOLS19 12-17, lead 06:4x; AGENT-COMMON: no in-server arm is read without its ENGAGED line on all
ranks): per arm (RUNDIR/g_*/server.log*), every *_ENGAGED key with its first k=v token and its count per TP rank.
Prints one short text line per arm; '!' marks a key not seen on every rank. Lines with no rank tag count as 'u'.
ENGAGED-DIFF lines name keys that some arms lack."""
import glob
import os
import re
import sys

KEY = re.compile(r"\b([A-Z][A-Z0-9_]*_ENGAGED)\b([^\n]*)")
KV = re.compile(r"\b(\w+)=([^\s,;)]{1,16})")
RANK = re.compile(r"\bTP(\d+)\b")
RKV = re.compile(r"\b(?:tp_)?rank=(\d+)")
RKEYS = {'rank', 'tp_rank', 'tp', 'ep_rank', 'local_rank', 'gpu'}
# TOOLS20 (AUDIT35 F4): q38_engaged count lines "<KEY>_ENGAGED rank=r sites a=47 b=1 (graph g[, ab i][: ctx])" -> the
# variant is the whole label=count set (plus the q38_ab arm), so arms or ranks that engage at different sites differ
SITES = re.compile(r"\s+(?:(?:tp_)?rank=\d+\s+)?sites\s+([^()]*?)\s*\(graph \d+(?:, ab (\d+))?")

run = sys.argv[1]
short = '--short' in sys.argv  # step.log form: counts per arm + ENGAGED-DIFF lines (full form goes to RUNDIR/engaged.txt)
seen = {}
var = {}
for d in sorted(glob.glob(os.path.join(run, 'g_*'))):
    cnt, ranks = {}, set()
    for f in sorted(glob.glob(os.path.join(d, 'server.log*'))):
        with open(f, errors='replace') as fh:
            for ln in fh:
                if '_ENGAGED' not in ln:
                    continue
                pre = ln.split(']', 1)[0] if ln.startswith('[') else ''
                m = RANK.search(pre) or RKV.search(ln)
                r = m.group(1) if m else 'u'
                if m:
                    ranks.add(r)
                for k, rest in KEY.findall(ln)[:1]:
                    sm = SITES.match(rest)
                    kv = (('ab%s ' % sm.group(2) if sm.group(2) else '') + 'sites:' + ','.join(sm.group(1).split())) if sm \
                        else next(('%s=%s' % x for x in KV.findall(rest) if x[0] not in RKEYS), '')
                    c = cnt.setdefault(k + ('[%s]' % kv if kv else ''), {})
                    c[r] = c.get(r, 0) + 1
    rs = sorted(ranks, key=int) or ['u']
    parts = []
    for k in sorted(cnt):
        c = cnt[k]
        tagged = [c.get(r, 0) for r in rs if r != 'u']
        if tagged and 'u' not in c and len(set(tagged)) == 1:
            parts.append('%s=%d' % (k, tagged[0]))
        elif tagged and 'u' not in c:
            parts.append('!%s %s' % (k, '/'.join(map(str, tagged))))
        else:
            parts.append('%s u%d' % (k, c.get('u', 0)))
    arm = os.path.basename(d)[2:].replace('_', '+', 1) if os.path.basename(d).startswith('g_') else os.path.basename(d)
    seen['g+' + arm] = {k.split('[')[0] for k in cnt}
    for k in cnt:  # TOOLS20: site-count variants per base key, for ENGAGED-VAR
        if '[' in k and 'sites:' in k:
            var.setdefault(k.split('[')[0], {}).setdefault('g+' + arm, set()).add(k.split('[', 1)[1][:-1])
    line = 'ENGAGED g+%s ranks %s | %s' % (arm, ','.join('TP' + r for r in rs if r != 'u') or '-', '; '.join(parts) or 'NONE')
    bad = [p.split(' ')[0] for p in parts if p.startswith('!')]
    print('ENGAGED g+%s ranks %d keys %d%s' % (arm, len([r for r in rs if r != 'u']), len(seen['g+' + arm]),
                                               (' rank-mismatch ' + ','.join(bad))[:300] if bad else '') if short else line[:1500])
allk = set().union(*seen.values()) if seen else set()
for k in sorted(allk):
    no = [a for a in seen if k not in seen[a]]
    if no:
        print('ENGAGED-DIFF %s missing in %s (present in %s)' % (k, ','.join(no), ','.join(a for a in seen if a not in no)))
for k in sorted(var):  # TOOLS20: arms whose site counts differ (e.g. pub=47 nonpub=1 in one arm, nonpub=48 in another)
    if len({tuple(sorted(v)) for v in var[k].values()}) > 1:
        print(('ENGAGED-VAR %s ' % k + ' | '.join('%s %s' % (a, ' '.join(sorted(v))) for a, v in sorted(var[k].items())))[:600])
