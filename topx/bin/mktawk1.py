"""mktawk1.py: TOPX6 tawk1 (12-17 05:0x). Same-boot TAW on/off Kineto pair on stk31 (MKB12 open lead: led31 vs led30 showed
FCE->finred post +0.38 us/site GDN, +0.56 QSA, ~+20 us/step, but cross-boot and cross-node 0338 -> 0356).
One boot g+A = stk31 ON, q38_ab arms [{}, TAW 0]; MB_REPS 16 (same-boot block A/B as a by-product), then four 12-step
Kineto windows pinned to arms 0 1 1 0 (tp4mb MB_PROF_PINS, traces in g_A/prof/w<i>_arm<k>)."""
import json

L = '/home/yangminl/Documents/Projects/current/q38fn-rubin-solis/topx/items/'


def rd(f):
    return open(L + f).read().splitlines()


def envkv(lines, var):
    for l in lines:
        if l.startswith(var + '='):
            return dict(i.split('=', 1) for i in l.split('=', 1)[1].strip("'").split(';'))


src = rd('stk31p.env')
on = envkv(src, 'MB_ENV_A')
assert on['SGLANG_PDLR1_TAW'] == '1'
on['SGLANG_Q38_AB_ARMS'] = json.dumps([{}, {'SGLANG_PDLR1_TAW': '0'}], separators=(',', ':'))
sets = {'MB_ARMS': 'g+A', 'MB_PROF_STEPS': '12', 'MB_PROF_PINS': '0 1 1 0', 'MB_REPS': '16',
        'MB_ENV_A': ';'.join(f'{k}={v}' for k, v in sorted(on.items()))}
out = [l for l in src if not l.startswith('#') and l.split('=', 1)[0] not in sets and not l.startswith('MB_ENV_B=')]
hdr = ['# TOPX6 tawk1 (12-17 05:0x): same-boot TAW on/off Kineto pair on stk31 (MKB12 FCE->finred lead). One boot, q38_ab',
       '# arms [stk31, stk31 - TAW]; 16 reps (block A/B by-product), then Kineto windows pinned 0 1 1 0 -> g_A/prof/w<i>_arm<k>.',
       '# Generator topx/bin/mktawk1.py. Needs tp4mb.py with MB_PROF_PINS (TOPX6 05:07).']
open(L + 'tawk1.env', 'w').write('\n'.join(hdr + out + [f"{k}='{v}'" for k, v in sets.items()]) + '\n')
print(len(on), 'keys')
