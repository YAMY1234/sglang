"""mkq51.py (TOPX10 12-17 09:0x): items on the M14 line q51 dfbdef0f = q49 + QSA13 G8P (qsa_topk_fast.py from 73995a1c).
Overlay q51a-2be3f442 (q49a + 1 file, IBYTECMP PASS 22/22). Base = M13 served keys (topx/items/m13.env): QKN1 was killed by
stk46pf (+0.031 ms/step) and pg read null in stk49p with QKN1 on in both arms, so neither is in the base. Writes:
- items/acc30.env: acc29 form, ON = m13 + SGLANG_Q38_FCE_PG=1 + SGLANG_TOPK1_OPT=65538; arms [ON, OPT 2, PG 0], MB_SEQ 0 1 2 0.
- items/stk51p.env: G8P pair (OPT 65538 vs 2) on m13, A [ON,OFF,ON] / B [OFF,ON,OFF], ISL 240k/200k/93k x 12; islpair.py per ISL.
- items/stk49q.env: pg re-pair (PG 1 vs 0) on m13 without QKN1, A [ON,OFF,ON] / B [OFF,ON,OFF], 93k x 24 agentx."""
import json

C = '/home/yangminl/Documents/Projects/current/q38fn-rubin-solis/'
OVL = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/topx/ovl/q51a-2be3f442'


def envkv(lines, var):
    for l in lines:
        if l.startswith(var + '='):
            return dict(i.split('=', 1) for i in l.split('=', 1)[1].strip("'").split(';'))


join = lambda kv: ';'.join(f'{k}={v}' for k, v in sorted(kv.items()))
arms = lambda x: json.dumps(x, separators=(',', ':'))
m13 = envkv(open(C + 'topx/items/m13.env').read().splitlines(), 'MB_ENV_A')
m13.pop('SGLANG_Q38_AB_ARMS', None)
assert m13['SGLANG_TOPK1_OPT'] == '2' and 'SGLANG_QKN1_EPI' not in m13 and 'SGLANG_Q38_FCE_PG' not in m13
src = open(C + 'topx/items/stk49p.env').read().splitlines()


def pair(name, on, off, isl, reps, hdr):
    a, b = dict(on), dict(on)
    a['SGLANG_Q38_AB_ARMS'] = arms([{}, off, {}])
    b['SGLANG_Q38_AB_ARMS'] = arms([off, {}, off])
    sets = {'MB_FOV': OVL, 'MB_ISL': isl, 'MB_REPS': reps, 'MB_PROF_STEPS': '0', 'MB_ENV_A': join(a), 'MB_ENV_B': join(b)}
    body = [l for l in src if l and not l.startswith('#') and l.split('=', 1)[0] not in sets]
    open(C + f'topx/items/{name}.env', 'w').write('\n'.join(hdr + body + [f"{k}='{v}'" for k, v in sets.items()]) + '\n')


g8 = dict(m13, SGLANG_TOPK1_OPT='65538')
pair('stk51p', g8, {'SGLANG_TOPK1_OPT': '2'}, '240000 200000 93000', '12',
     ['# TOPX10 stk51p: 2-boot slot-swapped pair for QSA13 G8P (SGLANG_TOPK1_OPT=65538 vs 2) on the M14 line q51 dfbdef0f, overlay',
      '# q51a-2be3f442 on M12 sqsh; ON = m13.env + OPT 65538 (no QKN1, no PG); ISL 240k/200k/93k x 12, read per ISL with',
      '# topx/an/islpair.py. Launcher topx/bin/tep4ab.sh TEP4_TASK=TOPX10-stk51p. Generator topx/bin/mkq51.py.'])
pg = dict(m13, SGLANG_Q38_FCE_PG='1')
pair('stk49q', pg, {'SGLANG_Q38_FCE_PG': '0'}, '93000', '24',
     ['# TOPX10 stk49q: MOEC14 pg re-pair (SGLANG_Q38_FCE_PG=1 vs 0) on m13 WITHOUT QKN1 (stk49p had QKN1 on in both arms, +0.03 ms/step),',
      '# overlay q51a-2be3f442 (q49 line + G8P file, OPT 2 path unchanged) on M12 sqsh; 93k x24 agentx. Launcher topx/bin/tep4ab.sh',
      '# TEP4_TASK=TOPX10-stk49q. Generator topx/bin/mkq51.py.'])

acc = dict(m13, SGLANG_Q38_FCE_PG='1', SGLANG_TOPK1_OPT='65538')
acc['SGLANG_Q38_AB_ARMS'] = arms([{}, {'SGLANG_TOPK1_OPT': '2'}, {'SGLANG_Q38_FCE_PG': '0'}])
tpl = open(C + 'topx/items/acc29.env').read().splitlines()
sets = {'MB_FOV': OVL, 'MB_SEQ': '0 1 2 0', 'MB_ENV_A': join(acc)}
body = [l for l in tpl if l and not l.startswith('#') and l.split('=', 1)[0] not in sets]
hdr = ['# TOPX10 acc30: numerics gate for QSA13 G8P on the M14 line q51 dfbdef0f, overlay q51a-2be3f442 on M12 sqsh fff414d (IBYTECMP 22/22).',
       '# ON = m13.env + SGLANG_Q38_FCE_PG=1 + SGLANG_TOPK1_OPT=65538 (QKN1 killed, not in ON); arms [ON, OPT 2, PG 0], MB_SEQ 0 1 2 0.',
       '# Pass: G1c ids+logprobs 16/16 bitwise at all 4 positions and cross-run vs acc29, passkey 15/15, AL equal, "TOPK1 fast top-k',
       '# engaged ... opt=65538" x4, FCE_PG_ENGAGED x4, engaged.py. Launcher topx/bin/tep4ab.sh TEP4_TASK=TOPX10-acc30. Generator mkq51.py.']
open(C + 'topx/items/acc30.env', 'w').write('\n'.join(hdr + body + [f"{k}='{v}'" for k, v in sets.items()]) + '\n')
print('m13 keys', len(m13))
