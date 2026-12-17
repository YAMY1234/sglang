"""remread.py BOOT [BOOT ...] (SERV4 12-17; Hecate, stdlib, prints < 10 KB): readout of the remainder / tail test.
BOOT = OUTDIR (a fixdrv.py run dir holding requests.jsonl, phases.json and worker.log copied by s4seq.sh).
Server step (gap3 basis): TP0 'Decode batch' lines with #running-req 1, step = 1000 * accept_len / gen_throughput,
inside request segments whose prefill chunks sum to ISL >= 80k and that carry >= 15 decode lines (the step phase: 88 at
decode-log-interval 10; the warm request has ~11), first line after the prefill dropped. Time-zone free: segments come from the log's own order.
Tail = client end of stream - last content chunk (aiperf full_decode - decode), fast < 0.05 ms, per tail block mode.
Decision lines (serv4/README.md s1, set 13:2x before any run; pooled over every boot given):
  H-P step >= +0.0055 ms -> the hour form costs step time (bisect: H-N push egress; rest = frontend/telemetry/warmup)
  H-P step <= +0.0015 ms -> boot luck: the +0.004..0.007 remainder is boot offset, close it
  between -> inconclusive, run one more palindrome
  H-N step >= +0.004 -> push egress costs step time; |H-N| < 0.002 -> step-neutral
  tail: B (frontend pinned beside the worker) fast share >= 0.7 in a boot whose A share <= 0.3 -> placement is the cause."""
import json
import re
import statistics as S
import sys

DEC = re.compile(r'TP0[^\]]*\] Decode batch, #running-req: (\d+),.*accept len: ([\d.]+).*'
                 r'cuda graph: (\w+), gen throughput \(token/s\): ([\d.]+)')
PRE = re.compile(r'TP0[^\]]*\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)')


def step_of(log):
    segs, cur, pend, pc = [], None, 0, 0
    for l in open(log, errors='replace'):
        if 'TP0' not in l:
            continue
        m = PRE.search(l)
        if m:
            if cur is not None:
                segs.append(cur)
                cur = None
            pend += int(m[2])  # chunked prefill: one request's chunks are consecutive Prefill lines
            pc = max(pc, int(m[3]))
            continue
        m = DEC.search(l)
        if not m:
            continue
        if cur is None:
            cur = {'isl': pend + pc, 'steps': [], 'n': 0}
            pend = pc = 0
        cur['n'] += 1
        if int(m[1]) == 1 and cur['n'] > 1 and float(m[4]) > 0:
            cur['steps'].append(1000 * float(m[2]) / float(m[4]))
    if cur is not None:
        segs.append(cur)
    st = [s for s in segs if s['isl'] >= 80000 and s['n'] >= 15]
    xs = [x for s in st for x in s['steps']]
    per = [S.median(s['steps']) for s in st if s['steps']]
    return (S.median(xs) if xs else None, S.mean(per) if per else None, len(st), len(xs))


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


rows = []
for d in sys.argv[1:]:
    ph = json.load(open(d + '/phases.json'))
    rq = [json.loads(l) for l in open(d + '/requests.jsonl')]
    try:
        med, mean_seg, nseg, nlines = step_of(d + '/worker.log')
    except OSError:
        med = mean_seg = None
        nseg = nlines = 0
    stp = [r for r in rq if r['kind'] == 'step' and r.get('itl_ms')]
    tl = [r for r in rq if r['kind'] == 'tail' and r.get('tail_ms') is not None]
    by = {}
    for r in tl:
        by.setdefault(r['mode'], []).append(r['tail_ms'])
    fs = {m: sum(1 for x in v if x < 0.05) / len(v) for m, v in by.items()}
    row = {'boot': ph['tag'], 'arm': ph['arm'], 'host': ph['host'], 'job': ph.get('job'), 'step_med': med,
           'step_segmean': mean_seg, 'nseg': nseg, 'nlines': nlines,
           'client_step': S.median([r['itl_ms'] * r['osl'] / max(r['osl'] - 1, 1) for r in stp]) if stp else None,
           'tail_step_p50': q([r['tail_ms'] for r in stp], .5), 'tail_A_p50': q(by.get('A', []), .5),
           'tail_A_p90': q(by.get('A', []), .9), 'tail_B_p50': q(by.get('B', []), .5), 'fast_A': fs.get('A'),
           'fast_B': fs.get('B'), 'pin': [str(b['pin'])[:70] for b in ph.get('tail_blocks', []) if b['mode'] == 'B'][:1],
           'err': ph.get('error'), 'done': 't_end' in ph}
    rows.append(row)


def f(x, n=4):
    return '-' if x is None else (f'{x:.{n}f}' if isinstance(x, float) else str(x))


print('boot arm host        step_med  segmean  nseg lines client  tailstep tailA50 tailA90 tailB50 fastA fastB done')
for r in rows:
    print(f"{r['boot']:6} {r['arm']}  {r['host']:11} {f(r['step_med'])}  {f(r['step_segmean'])}  {r['nseg']:3} {r['nlines']:5} "
          f"{f(r['client_step'])} {f(r['tail_step_p50'], 3)} {f(r['tail_A_p50'], 3)} {f(r['tail_A_p90'], 3)} "
          f"{f(r['tail_B_p50'], 3)} {f(r['fast_A'], 2)} {f(r['fast_B'], 2)} {r['done']} {r['err'] or ''}")
for r in rows:
    if r['pin']:
        print('  pin', r['boot'], r['pin'][0])
arm = {}
for r in rows:
    if r['step_med'] is not None:
        arm.setdefault(r['arm'], []).append(r['step_med'])
print('ARM means (server step ms):', {a: (round(S.mean(v), 5), len(v)) for a, v in sorted(arm.items())})


def diff(a, b):
    if a in arm and b in arm:
        return S.mean(arm[a]) - S.mean(arm[b])


grp = {}  # within-item contrasts: one item = one node and one holder job, arms booted back to back
for r in rows:
    if r['step_med'] is not None:
        grp.setdefault((r['host'], r['job']), {}).setdefault(r['arm'], []).append(r['step_med'])
for c1, c2 in (('H', 'P'), ('H', 'N'), ('N', 'P')):
    v = [S.mean(g[c1]) - S.mean(g[c2]) for g in grp.values() if c1 in g and c2 in g]
    if v:
        print(f'within-item {c1}-{c2}: mean {S.mean(v):+.5f} over {len(v)} items: ' + ' '.join(f'{x:+.4f}' for x in v))
hp, hn = diff('H', 'P'), diff('H', 'N')
if hp is not None:
    v = 'FORM (hour setup costs step time)' if hp >= 0.0055 else ('BOOT LUCK (close the remainder)' if hp <= 0.0015
                                                                 else 'INCONCLUSIVE (one more palindrome)')
    print(f'H-P {hp:+.5f} ms -> {v}')
if hn is not None:
    v = 'push egress costs step' if hn >= 0.004 else ('step-neutral' if abs(hn) < 0.002 else 'unclear')
    print(f'H-N {hn:+.5f} ms -> {v}')
for r in rows:
    if r['arm'] in 'HN' and r['fast_A'] is not None and r['fast_B'] is not None:
        tag = 'PLACEMENT' if r['fast_B'] >= 0.7 and r['fast_A'] <= 0.3 else ('fast-boot' if r['fast_A'] >= 0.5 else 'slow-boot, pin no help' if r['fast_B'] < 0.3 else 'mixed')
        print(f"tail {r['boot']} A fast {r['fast_A']:.2f} B fast {r['fast_B']:.2f} -> {tag}")
