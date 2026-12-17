"""mkqkn1k.py (TOPX10 12-17 09:1x): QKN1 in-server Kineto diagnosis after stk46pf KILL (+0.031 ms/step, rig said -0.016).
One boot, m13 + SGLANG_QKN1_EPI=1 on overlay q51a-2be3f442, q38_ab arms [ON, QKN1 0], four 12-step Kineto windows pinned
0 1 1 0 on the same prompt (93k). Read TP0/TP2 per window with topx/an/exposed.py and stepbrk.py, diff ON vs OFF per kernel."""
import json

C = '/home/yangminl/Documents/Projects/current/q38fn-rubin-solis/'
OVL = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/topx/ovl/q51a-2be3f442'


def envkv(lines, var):
    for l in lines:
        if l.startswith(var + '='):
            return dict(i.split('=', 1) for i in l.split('=', 1)[1].strip("'").split(';'))


join = lambda kv: ';'.join(f'{k}={v}' for k, v in sorted(kv.items()))
m13 = envkv(open(C + 'topx/items/m13.env').read().splitlines(), 'MB_ENV_A')
m13.pop('SGLANG_Q38_AB_ARMS', None)
on = dict(m13, SGLANG_QKN1_EPI='1')
on['SGLANG_Q38_AB_ARMS'] = json.dumps([{}, {'SGLANG_QKN1_EPI': '0'}], separators=(',', ':'))
src = open(C + 'topx/items/stk49q.env').read().splitlines()
sets = {'MB_ARMS': 'g+A', 'MB_FOV': OVL, 'MB_ISL': '93000', 'MB_REPS': '3', 'MB_COLLAPSE': '0', 'MB_PROF_STEPS': '12',
        'MB_PROF_PINS': '0 1 1 0', 'MB_PROF_SAME_IDS': '1', 'MB_ENV_A': join(on)}
body = [l for l in src if l and not l.startswith('#') and l.split('=', 1)[0] not in sets and not l.startswith('MB_ENV_B')]
hdr = ['# TOPX10 qkn1k: QKN1 in-server Kineto diagnosis (stk46pf KILL +0.031 ms/step vs rig -0.016). One boot, m13 + QKN1 1, arms',
       '# [ON, QKN1 0], 12-step windows pinned 0 1 1 0, same prompt, 93k. Launcher topx/bin/tep4ab.sh TEP4_TASK=TOPX10-qkn1k. Gen mkqkn1k.py.']
open(C + 'topx/items/qkn1k.env', 'w').write('\n'.join(hdr + body + [f"{k}='{v}'" for k, v in sets.items()]) + '\n')
