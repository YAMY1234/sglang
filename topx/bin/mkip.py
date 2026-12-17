"""mkip.py (TOPX8 12-17): items in the image-base form (MB_IMG = an official M image sqsh, MB_FOV = the M..stack files only).
Launch with topx/bin/tep4ab8.sh (reads MB_IMG; Slurm comment task=TOPX8).

  mkip.py pair NAME OVL ON_KEYS OFF_KEYS [--isl '93000'] [--reps 24] [--img SQSH]
      2-boot slot-swapped q38_ab pair, boot env = m11.env MB_ENV_A + ON_KEYS (K=V;K=V), A [ON,OFF,ON] / B [OFF,ON,OFF],
      OFF arm = OFF_KEYS. Read 93k-only pairs with pairread.py, several ISLs with topx/an/islpair.py.
  mkip.py plain NAME OVL BASE_KEYS NEW_KEYS [--reps 24] [--img SQSH]
      plain boots A = D = m11.env + BASE_KEYS, B = C = m11.env + BASE_KEYS + NEW_KEYS (no q38_ab arms); read topx/an/p4m11.py.
  mkip.py acc NAME OVL ON_KEYS OFF_KEYS [--img SQSH]
      acc20 form (one boot, real verify, G1c with logprobs [ON, OFF, ON, OFF] + passkey on arm 0).
A key value '-' deletes the key. Writes topx/items/NAME.env."""
import argparse
import json

C = '/home/yangminl/Documents/Projects/current/q38fn-rubin-solis/'
Y = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/'
IMG = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/img/sglang-f13-rubin-b390a5f.sqsh'
ap = argparse.ArgumentParser()
ap.add_argument('kind', choices=['pair', 'plain', 'acc'])
ap.add_argument('name')
ap.add_argument('ovl')
ap.add_argument('a')
ap.add_argument('b')
ap.add_argument('--isl', default='93000')
ap.add_argument('--reps', default='24')
ap.add_argument('--img', default=IMG)
o = ap.parse_args()


def envkv(path, var):
    for l in open(path):
        if l.startswith(var + '='):
            return dict(i.split('=', 1) for i in l.split('=', 1)[1].strip().strip("'").split(';') if i)


def kv(s):
    return dict(i.split('=', 1) for i in s.split(';') if i)


def apply(base, upd):
    out = dict(base)
    for k, v in upd.items():
        if v == '-':
            out.pop(k, None)
        else:
            out[k] = v
    return out


join = lambda d: ';'.join(f'{k}={v}' for k, v in sorted(d.items()))
arms = lambda x: json.dumps(x, separators=(',', ':'))
m11 = envkv(C + 'topx/items/m11.env', 'MB_ENV_A')
assert not any(k.startswith('SGLANG_Q38_AB') or k in ('SGLANG_SAMP1_CHECK', 'SGLANG_Q38_RACE_ARGMAX') for k in m11)
assert m11.get('SGLANG_SPEC_ROW_ARGMAX', '0') == '0'
ovl = o.ovl if o.ovl.startswith('/') else Y + 'topx/ovl/' + o.ovl
sets = {'MB_IMG': o.img, 'MB_FOV': ovl}
if o.kind == 'acc':
    tpl = C + 'topx/items/acc20.env'
    on, off = apply(m11, kv(o.a)), kv(o.b)
    a = dict(on, SGLANG_Q38_AB_ARMS=arms([{}, off]))
    sets['MB_ENV_A'] = join(a)
    drop = ('MB_ENV_B',)
    hdr = f'# TOPX8 {o.name}: acc20 form on the image base ({o.img.split("/")[-1]} + {ovl.split("/")[-1]}); ON = m11.env + {o.a}; arm 1 = {o.b}.'
else:
    tpl = C + 'topx/items/stk35p.env'
    drop = ()
    sets.update({'MB_ISL': o.isl, 'MB_REPS': o.reps, 'MB_PROF_STEPS': '0', 'MB_COLLAPSE': '0'})
    if o.kind == 'pair':
        on, off = apply(m11, kv(o.a)), kv(o.b)
        sets.update({'MB_ARMS': 'g+A,g+B', 'MB_ENV_A': join(dict(on, SGLANG_Q38_AB_ARMS=arms([{}, off, {}]))),
                     'MB_ENV_B': join(dict(on, SGLANG_Q38_AB_ARMS=arms([off, {}, off])))})
        hdr = f'# TOPX8 {o.name}: 2-boot slot-swapped pair on the image base ({o.img.split("/")[-1]} + {ovl.split("/")[-1]}); ON = m11.env + {o.a}; OFF arm {o.b}; ISL {o.isl} x {o.reps}.'
    else:
        base, new = apply(m11, kv(o.a)), apply(apply(m11, kv(o.a)), kv(o.b))
        sets.update({'MB_ARMS': 'g+A,g+B,g+C,g+D', 'MB_ENV_A': join(base), 'MB_ENV_B': join(new), 'MB_ENV_C': join(new),
                     'MB_ENV_D': join(base)})
        hdr = f'# TOPX8 {o.name}: plain boots A=D=m11.env+{o.a or "-"}, B=C=+{o.b} on the image base ({o.img.split("/")[-1]} + {ovl.split("/")[-1]}); ISL {o.isl} x {o.reps}.'
src = open(tpl).read().splitlines()
body = [l for l in src if l and not l.startswith('#') and l.split('=', 1)[0] not in sets and not l.startswith(drop or '@')]
if o.kind != 'acc':
    body = [l for l in body if not l.startswith('MB_ENV_')]
open(C + f'topx/items/{o.name}.env', 'w').write('\n'.join([hdr, '# Generator topx/bin/mkip.py; launcher topx/bin/tep4ab8.sh.'] + body + [f"{k}='{v}'" for k, v in sets.items()]) + '\n')
print('wrote', f'topx/items/{o.name}.env', 'keys', len(on if o.kind != 'plain' else new))
