"""mkpf5.py ITEM[@ENVPATH[@EXTRA]] ... (TOPX5 12-17, Hecate login node): the generic section of mkpf.py (md5 362b832c) only, with the
base env/args from items/tep4b.env as there; skips the fixed tp1v3 / p4hc / g1hc / c1b sections (tp1v3 reads a Rhea-only render)."""
import json
import shlex
import yaml

Y = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis'


def envfile(p):
    out = {}
    for line in open(p):
        if line.startswith('#') or '=' not in line:
            continue
        k, v = line.rstrip('\n').split('=', 1)
        out[k] = shlex.split(v)[0] if v not in ("''",) else ''
    return out


def pairs(s):
    return [kv for kv in (s or '').split(';') if kv]


t = envfile(f'{Y}/topx/items/tep4b.env')
role = yaml.safe_load(open(t['MB_CFG']))['roles']['agg']
env = {k: str(v) for k, v in role['env'].items()} | {'SGLANG_SIMULATE_ACC_LEN': '2.32',
       'SGLANG_SIMULATE_ACC_METHOD': 'match-expected', 'SGLANG_SIMULATE_ACC_TOKEN_MODE': 'real-draft-token',
       'SGLANG_SPEC_ROW_ARGMAX': '0'}
for kv in pairs(t['MB_ENV_B']):
    k, v = kv.split('=', 1)
    env[k] = v
args = dict(role['args'])
for k in ('enable-decode-warmup', 'decode-warmup-batch-sizes', 'decode-warmup-prompt-len',
          'weight-loader-drop-cache-after-load'):
    args.pop(k, None)
gbs = [int(x) for x in t['MB_GRAPH_BS'].split()]
args['cuda-graph-bs-decode'], args['cuda-graph-max-bs-decode'] = gbs, max(gbs)
# generic (14:4x): mkpf.py ITEM [ITEM...] -> pf/ITEM.json from items/ITEM.env (MB_FOV overlay, MB_ENV_A, top-level
# SGLANG_Q38_AB_* lines); MB_REAL=1 drops SIMULATE_*
import sys
for it in sys.argv[1:]:
    it, _, extra = it.partition('@')  # ITEM[@ENVPATH[@src:dst,src:dst]] (EXTRA as tep4ab.sh takes it)
    envp, _, extra = extra.partition('@')
    q = envfile(envp or f'{Y}/topx/items/{it}.env')
    ov = q['MB_FOV']
    en = {k: v for k, v in env.items() if k != 'SGLANG_Q38_HC_REAL_SMEM'}
    if q.get('MB_REAL') == '1':
        en = {k: v for k, v in en.items() if not k.startswith('SGLANG_SIMULATE_')}
    for kv in pairs(q['MB_ENV_A']):
        k, v = kv.split('=', 1)
        en[k] = v
    for k, v in q.items():
        if k.startswith('SGLANG_'):
            en[k] = v
    fl = [l.strip() for l in open(f'{ov}/FILES') if l.strip().startswith('python/')]
    xm = dict(kv.split(':')[::-1] for kv in extra.split(',') if kv)
    mts = [f'{ov}/{f}:/sgl-workspace/sglang/{f}:ro' for f in fl if f'/sgl-workspace/sglang/{f}' not in xm]
    json.dump({'env': en, 'args': args, 'mounts': mts + [f'{s}:{d}:ro' for d, s in xm.items()]},
              open(f'{Y}/topx/pf/{it}.json', 'w'), indent=1)
    print(it, 'env', len(en), 'mounts', len(fl), 'arms', en.get('SGLANG_Q38_AB_ARMS'), 'repl', en.get('SGLANG_ENABLE_EMBED_REPLICATION'))
