"""sf1read.py BOOT [BOOT ...] (SERVF1 12-17; Hecate, stdlib, prints < 10 KB): readout of the Dynamo stream-end fix A/B.
BOOT = a sf1drv.py run dir (requests.jsonl, phases.json; engaged.txt written by sf1seq.sh). Arm X = fix off, Y = on
(DYN_ENABLE_STREAM_END_ON_FINISH=1), one rebuilt runtime SO in both.
Tail = client end of stream - last content chunk (aiperf full_decode - decode), per tail request (OSL 112, cached 4096).
Decision (servf1/README.md, set before any run; pooled over every boot given):
  VOID     a Y boot without its frontend ENGAGED line, or an X boot with one (engagement gate)
  KILL     any token / usage mismatch: a Y request failing a check (completion_tokens, prompt_tokens, finish, one usage,
           one [DONE], order finish -> usage -> [DONE]), or Y greedy text != X greedy text while the X boots agree
  KILL     mean tail X - Y < 0.15 ms while the X boots' mean tail >= 0.15 ms (there was a tail to remove)
  INCONCL  mean tail X - Y < 0.15 ms and the X boots' mean tail < 0.15 ms (OFF boots landed in fast mode)
  PASS     mean tail X - Y >= 0.15 ms and no mismatch; expect Y p90 <= 0.05 ms in every Y boot."""
import json
import os
import statistics as S
import sys


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float('nan')


def boot(d):
    ph = json.load(open(f'{d}/phases.json'))
    rows = [json.loads(l) for l in open(f'{d}/requests.jsonl')]
    eng = {}
    if os.path.exists(f'{d}/engaged.txt'):
        for l in open(f'{d}/engaged.txt'):
            k, _, v = l.strip().partition(' ')
            eng[k] = v
    tail = [r for r in rows if r['kind'] == 'tail' and r.get('tail_ms') is not None]
    t = [r['tail_ms'] for r in tail]
    bad = [(r['kind'], r['bad']) for r in rows if r.get('bad') and r['kind'] != 'smoke']
    b = {'dir': d, 'arm': ph['arm'], 'tag': ph['tag'], 'n': len(t), 'mean': S.mean(t) if t else float('nan'),
         'p50': pct(t, 0.5), 'p90': pct(t, 0.9), 'fast': sum(x < 0.05 for x in t) / max(len(t), 1),
         'done': S.mean([r['done_ms'] for r in tail if r.get('done_ms') is not None] or [float('nan')]),
         'itl': S.mean([r['itl_ms'] for r in tail] or [float('nan')]), 'bad': bad, 'greedy': ph.get('greedy') or [],
         'engaged': int(eng.get('engaged') or 0), 'late': eng.get('late_errors'), 'numa': eng.get('numa_warn'),
         'complete': os.path.exists(f'{d}/DONE'), 'tails': t}
    print(f"BOOT {b['tag']} arm={b['arm']} n={b['n']} tail_ms mean={b['mean']:.4f} p50={b['p50']:.4f} "
          f"p90={b['p90']:.4f} fast<0.05={b['fast']:.2f} done-last={b['done']:.4f} itl_ms={b['itl']:.4f} "
          f"bad={len(bad)} engaged={b['engaged']} late_err={b['late']} numa_warn={b['numa']} complete={b['complete']}")
    for k, m in bad[:5]:
        print('  BAD', k, m)
    return b


bs = [boot(d.rstrip('/')) for d in sys.argv[1:]]
X = [b for b in bs if b['arm'] == 'X']
Yb = [b for b in bs if b['arm'] == 'Y']
if not X or not Yb:
    print('DECISION none: need both arms')
    sys.exit(0)
for name, g in (('X', X), ('Y', Yb)):
    allt = [x for b in g for x in b['tails']]
    print(f"ARM {name} boots={len(g)} n={len(allt)} tail_ms mean={S.mean(allt):.4f} p50={pct(allt, .5):.4f} "
          f"p90={pct(allt, .9):.4f} fast={sum(x < 0.05 for x in allt) / len(allt):.2f} "
          f"itl_ms={S.mean([b['itl'] for b in g]):.4f} per-boot means={[round(b['mean'], 4) for b in g]}")
mx = S.mean([x for b in X for x in b['tails']])
my = S.mean([x for b in Yb for x in b['tails']])
red = mx - my
print(f'REDUCTION mean tail X - Y = {red:+.4f} ms (kill line 0.15); itl Y - X = '
      f"{S.mean([b['itl'] for b in Yb]) - S.mean([b['itl'] for b in X]):+.4f} ms")
gx = {tuple(b['greedy']) for b in X}
gy = {tuple(b['greedy']) for b in Yb}
greedy_note = ('X boots agree' if len(gx) == 1 else 'X boots disagree (greedy check inconclusive)')
greedy_bad = len(gx) == 1 and any(g != next(iter(gx)) for g in gy)
print(f'GREEDY {greedy_note}; Y vs X {"MISMATCH" if greedy_bad else "match" if len(gx) == 1 else "n/a"}')
void = [b['tag'] for b in Yb if b['engaged'] < 1] + [b['tag'] for b in X if b['engaged'] > 0]
ybad = [b['tag'] for b in Yb if b['bad']]
if void:
    print('DECISION VOID: engagement gate failed in', void)
elif ybad or greedy_bad:
    print('DECISION KILL: token/usage mismatch in', ybad or 'greedy text')
elif red >= 0.15:
    print(f'DECISION PASS: tail cut {red:.4f} ms; Y p90 per boot {[round(b["p90"], 4) for b in Yb]} (expect <= 0.05)')
elif mx < 0.15:
    print(f'DECISION INCONCLUSIVE: X boots had little tail (mean {mx:.4f} ms < 0.15); rerun X arms')
else:
    print(f'DECISION KILL: tail cut {red:.4f} ms < 0.15 with X mean {mx:.4f} ms')
