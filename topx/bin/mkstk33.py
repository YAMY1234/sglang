"""mkstk33.py: TOPX6 stk33 pair env (12-17 05:2x, built, NOT queued: TOPX7 queues it after the MKB12 blind).
stk33 = stk32 + PWA1 S10 (SGLANG_KAUD1_SK_TACTIC 3 entries, '|' separated; fork v4b 06be3f98) + SAMP2 7030a2f1 (race verify
skips the redundant VerifyTreeGreedy after SAMP1 K1; TOPX6 050d489f adds SGLANG_SAMP2_VTG_RERUN=1 to restore it for the A/B).
Overlay stk33c-a360ac92 (104 files, sha1 = fork q38fn-rubin-topx-v4c 050d489f). OFF = stk32 (old single KAUD1 entry + RERUN 1).
items/stk33p.env: 2-boot slot-swapped A [ON, OFF, ON] / B [OFF, ON, OFF], 24 reps."""
import json

L = '/home/yangminl/Documents/Projects/current/q38fn-rubin-solis/topx/items/'
OVL = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/topx/ovl/stk33c-a360ac92'
OLD_SK = '4,3584,2560=64,8,2,10'
NEW_SK = '4,3584,2560=64,8,2,10|4,2560,2560=64,8,2,10|1,3584,2560=64,8,2,10'


def envkv(lines, var):
    for l in lines:
        if l.startswith(var + '='):
            return dict(i.split('=', 1) for i in l.split('=', 1)[1].strip("'").split(';'))


srv = envkv(open(L + 'led32.env').read().splitlines(), 'MB_ENV_A')  # stk32 served keys
assert srv['SGLANG_SAMP1_FUSE'] == '2' and srv['SGLANG_PDLR1_TAW'] == '1' and srv['SGLANG_KAUD1_SK_TACTIC'] == OLD_SK
on = dict(srv, SGLANG_KAUD1_SK_TACTIC=NEW_SK)
off = {'SGLANG_KAUD1_SK_TACTIC': OLD_SK, 'SGLANG_SAMP2_VTG_RERUN': '1'}
arms = lambda x: json.dumps(x, separators=(',', ':'))
a, b = dict(on), dict(on)
a['SGLANG_Q38_AB_ARMS'] = arms([{}, off, {}])
b['SGLANG_Q38_AB_ARMS'] = arms([off, {}, off])
join = lambda kv: ';'.join(f'{k}={v}' for k, v in sorted(kv.items()))
src = open(L + 'stk31p.env').read().splitlines()
sets = {'MB_FOV': OVL, 'MB_ENV_A': join(a), 'MB_ENV_B': join(b)}
out = [l for l in src if not l.startswith('#') and l.split('=', 1)[0] not in sets]
hdr = ['# TOPX6 stk33p (12-17 05:2x): stk33 = stk32 + PWA1 S10 + SAMP2 VTG skip vs stk32, 2-boot slot-swapped A [ON,OFF,ON] / B [OFF,ON,OFF].',
       '# Overlay stk33c-a360ac92 (fork v4c 050d489f). Pred -0.0027 (VTG -0.0022 + S10 -0.0005). Generator topx/bin/mkstk33.py.']
open(L + 'stk33p.env', 'w').write('\n'.join(hdr + out + [f"{k}='{v}'" for k, v in sets.items()]) + '\n')
print('keys', len(a))
