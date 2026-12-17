#!/usr/bin/env python3
"""tp1read.py RUN [--ref TEP4_SERVER_LOG] (MIDX2; cluster, one shot, text only, < 20 KB out).

Readout of a tp1ab.sh run (tp4mb.py arms g_<tag>, one TP1 server each):
  SRV  server-side decode step per batch B (#running-req), from 'Decode batch' lines before the Kineto window:
       step_ms = 1000 * B * accept_len / gen_throughput; median [p25, p75] (n lines of 10 decode rounds each).
  CLI  client step = full-response ITL x AL per stream (tp4mb 'pass' / 'pass_b2' / 'pass_b3' records), median.
  ENG  served-path line templates (topx/m16/bin/logtpl.py keywords + the TP1 key lines below): present at TP1; and with
       --ref the templates on all 4 ranks of the M16 TEP4 B1 boot log that are absent at TP1 (= gated off at TP1).
  KIN  Kineto window (B1, after the timed passes): GPU kernel time per step by kernel name, top 30 + total.
  VERDICT  x ~= 2242 / B1 (MKB21 midx anchor scale); bars B1 <= 2.99 (x 750), 2.64 (x 850), 2.24 (x 1000).
"""
import glob
import gzip
import json
import os
import re
import statistics
import sys

ARGV = sys.argv[1:]
REF = None
if '--ref' in ARGV:
    i = ARGV.index('--ref')
    REF = ARGV[i + 1]
    del ARGV[i:i + 2]
RUN = ARGV[0]
sys.path.insert(0, os.environ.get('Q38_Y', '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis') + '/topx/m16/bin')
from logtpl import tpl  # noqa: E402

PAT = re.compile(r"Decode batch[^\n]*?#running-req: (\d+)[^\n]*?accept len: ([\d.]+)[^\n]*?"
                 r"gen throughput \(token/s\): ([\d.]+)")
TP1KEYS = ['Q38_TP1_LOWM_ROUTES on', 'Q38_QKV_T32 compiled', 'Q38_KV_PRESTORE_ACTIVE', 'RUBIN_LM_HEAD_ENGAGED',
           'die-local', 'die_local', 'DIE_LOCAL', 'Qwen4-Exp', 'MK_GDN', 'MK_QSA', 'MK_MTP', 'GDN verify path engaged',
           'QKF fold', 'Spec scalar cache', 'Q38_EAGER2_R', 'L67_DRAFT_LAST', 'MTP draft MoE FlashInfer module',
           'FC engine runner', 'map_pf', 'one-warp-a-row', 'Q38_SHARED_DOWN_TGV_ENGAGED', 'Q38_SHARED_OUT',
           'GEMMTAC_ENGAGED', 'SMALLM', 'TP1_SERVE']
NUM = re.compile(r'0x[0-9a-f]+|\d+(?:\.\d+)?')


def q(v, f):
    s = sorted(v)
    return s[min(len(s) - 1, int(f * len(s)))]


def srv(log):
    per, cut = {}, False
    with open(log, errors='replace') as fh:
        for ln in fh:
            if 'Profiling starts' in ln:
                cut = True
                break
            m = PAT.search(ln)
            if m and float(m[3]) > 0:
                b, al, g = int(m[1]), float(m[2]), float(m[3])
                per.setdefault(b, []).append(1000 * b * al / g)
    return per, cut


def keylines(log):
    out = {}
    with open(log, errors='replace') as fh:
        for ln in fh:
            for k in TP1KEYS:
                if k in ln:
                    t = re.sub(r'\s+', ' ', NUM.sub('#', ln.split('] ', 1)[-1].strip()))[:140]
                    out[t] = out.get(t, 0) + 1
    return out


def kineto(d, steps):
    fs = sorted(glob.glob(os.path.join(d, 'prof', '**', '*.trace.json*'), recursive=True))
    if not fs:
        return None
    f = fs[0]
    op = gzip.open if f.endswith('.gz') else open
    with op(f, 'rt') as fh:
        tr = json.load(fh)
    ev = [e for e in tr.get('traceEvents', []) if e.get('cat') == 'kernel' and e.get('ph') == 'X']
    tot = {}
    for e in ev:
        n = e.get('name', '?')
        n = re.sub(r'<.*', '<..>', n)[:70]
        a = tot.setdefault(n, [0.0, 0])
        a[0] += e.get('dur', 0)
        a[1] += 1
    span = (max(e['ts'] + e.get('dur', 0) for e in ev) - min(e['ts'] for e in ev)) if ev else 0
    return f, tot, sum(v[0] for v in tot.values()), span, len(ev), steps


recs = []
try:
    recs = [json.loads(x) for x in open(os.path.join(RUN, 'results.jsonl')) if x.strip()]
except OSError:
    print('NO results.jsonl')
arms = sorted({r['arm'] for r in recs if isinstance(r.get('arm'), str) and r['arm'].startswith(('g', 'e'))})
best = {}
reft = tpl(REF) if REF and os.path.exists(REF) else None
R4 = {'0', '1', '2', '3'}
for arm in arms:
    d = os.path.join(RUN, arm.replace('+', '_'))
    boot = [r.get('boot_s') for r in recs if r.get('arm') == arm and r.get('kind') == 'boot']
    fail = [r.get('err') for r in recs if r.get('arm') == arm and r.get('kind') == 'failed']
    print(f'ARM {arm} boot_s {boot} failed {fail[:1]}')
    log = os.path.join(d, 'server.log')
    if not os.path.exists(log):
        print(f'SRV {arm} no server.log')
        continue
    per, cut = srv(log)
    for b in sorted(per):
        v = per[b]
        print(f'SRV {arm} B{b} median {statistics.median(v):.4f} ms [p25 {q(v, .25):.4f}, p75 {q(v, .75):.4f}] '
              f'n {len(v)}{"" if cut else " (no Kineto cut)"}')
        if b == 1 and len(v) >= 10:
            best[arm] = statistics.median(v)
    for kind, b in (('pass', 1), ('pass_b2', 2), ('pass_b3', 3)):
        v = [r['step_ms'] for r in recs if r.get('arm') == arm and r.get('kind') == kind and r.get('step_ms')]
        al = [r.get('al') for r in recs if r.get('arm') == arm and r.get('kind') == kind and r.get('al')]
        if v:
            print(f'CLI {arm} B{b} client step median {statistics.median(v):.4f} ms n {len(v)} '
                  f'AL {statistics.median(al) if al else "?"}')
    kl = keylines(log)
    print(f'ENG {arm} TP1 key lines ({len(kl)} templates):')
    for t, c in sorted(kl.items())[:45]:
        print(f'ENG   {c:5d} | {t}')
    if reft is not None:
        mine = tpl(log)
        full = {t for t, r in reft.items() if R4 <= r}
        miss = sorted(full - set(mine))
        extra = sorted(set(mine) - set(reft))
        print(f'ENG {arm} TEP4-only (on 4 ranks in ref, absent at TP1): {len(miss)}')
        for t in miss[:60]:
            print(f'ENG   - {t}')
        print(f'ENG {arm} TP1-only (absent from ref): {len(extra)}')
        for t in extra[:40]:
            print(f'ENG   + {t}')
    steps = next((r.get('steps') for r in recs if r.get('arm') == arm and r.get('kind') == 'prof'), None)
    try:
        k = kineto(d, steps)
    except Exception as e:  # noqa: BLE001  a bad trace must not hide the timings above
        k = None
        print(f'KIN {arm} trace read error {e!r}'[:300])
    if k:
        f, tot, s, span, ne, st = k
        st = st or 1
        print(f'KIN {arm} {os.path.basename(f)} steps {st} kernels {ne} sum {s / st:.1f} us/step span {span / st:.1f} us/step')
        for n, (t, c) in sorted(tot.items(), key=lambda x: -x[1][0])[:30]:
            print(f'KIN   {t / st:8.1f} us/step {c / st:6.1f} calls/step {t / max(c, 1):7.2f} us/call | {n}')
if best:
    arm, b1 = min(best.items(), key=lambda x: x[1])
    lvl = 'x1000' if b1 <= 2.24 else 'x850' if b1 <= 2.64 else 'x750' if b1 <= 2.99 else 'below-x750'
    nxt = ('queue the 1N 1P+3D TP1 cap-1 C30 screen m2pd30f (or m2pd30k if F is void/slower; midx2/HANDOFF.md s2)' if b1 <= 2.99
           else 'TP1 port list (midx2/PORT.md s3 step 1) before any PD run')
    print(f'VERDICT best B1 {b1:.4f} ms ({arm}); x ~= 2242/B1 = {2242 / b1:.0f}; band {lvl}; next: {nxt}')
else:
    print('VERDICT no B1 reading')
