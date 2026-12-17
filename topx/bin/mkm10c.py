"""mkm10c.py FUSE OVL: TOPX6 m10c (12-17 05:1x). M10 decision pair: stk32 (= stk31 + SAMP2 SGLANG_SAMP1_FUSE=FUSE) vs stk30g
(= M9 step: FUSE 0 + TAW 0) in one 2-boot slot-swapped pair, A [ON, OFF, ON] / B [OFF, ON, OFF], 24 reps. Measures the whole
registered gain since M9 in-pair (TAW -0.0101 3-node + SAMP2 ab1 -0.0050 summed from separate pairs) and checks additivity.
Lead rule 04:57: M10 = M9 + TAW (+ SAMP2) only if the registered gain since M9 >= ~0.015 ms."""
import json
import sys

L = '/home/yangminl/Documents/Projects/current/q38fn-rubin-solis/topx/items/'
FUSE, OVL = sys.argv[1], sys.argv[2]
src = open(L + 'stk31p.env').read().splitlines()


def envkv(lines, var):
    for l in lines:
        if l.startswith(var + '='):
            return dict(i.split('=', 1) for i in l.split('=', 1)[1].strip("'").split(';'))


on = envkv(src, 'MB_ENV_A')
assert on['SGLANG_PDLR1_TAW'] == '1' and 'SGLANG_SAMP1_FUSE' not in on
on['SGLANG_SAMP1_FUSE'] = FUSE
off = {'SGLANG_SAMP1_FUSE': '0', 'SGLANG_PDLR1_TAW': '0'}
arms = lambda x: json.dumps(x, separators=(',', ':'))
a, b = dict(on), dict(on)
a['SGLANG_Q38_AB_ARMS'] = arms([{}, off, {}])
b['SGLANG_Q38_AB_ARMS'] = arms([off, {}, off])
join = lambda kv: ';'.join(f'{k}={v}' for k, v in sorted(kv.items()))
sets = {'MB_FOV': OVL, 'MB_ENV_A': join(a), 'MB_ENV_B': join(b)}
out = [l for l in src if not l.startswith('#') and l.split('=', 1)[0] not in sets]
hdr = [f'# TOPX6 m10c{FUSE} (12-17 05:1x): M10 decision pair, stk32 (stk31 + SAMP1_FUSE={FUSE}) vs stk30g (FUSE 0, TAW 0 = M9 step),',
       '# A [ON, OFF, ON] / B [OFF, ON, OFF], 24 reps. Overlay ' + OVL.rsplit('/', 1)[1] + '. Generator topx/bin/mkm10c.py.',
       '# Pred = TAW -0.0101 + SAMP2 (ab1 v2 -0.0050 / ab2 v3); lead M10 bar: gain >= ~0.015.']
open(L + f'm10c{FUSE}.env', 'w').write('\n'.join(hdr + out + [f"{k}='{v}'" for k, v in sets.items()]) + '\n')
print('keys', len(a))
