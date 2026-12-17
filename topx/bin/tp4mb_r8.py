"""tp4mb_r8.py = topx/bin/tp4mb.py (md5 e09e1a52) + ROWS8 MB_PROF_BN (Kineto window while MB_PROF_BN streams decode).
tp4mb.py RUN_DIR (inside the V6f container on one 4-GPU node; go_mb.py starts it): LOWLAT1 TP4 B1 decode microbench.
One server boot per arm (MB_ARMS, default g,e; decode graphs MB_GRAPH_BS "1 2 4", cap = max(2, graphs); MB_B2=1 adds 2-stream B2 passes). Server = the published c1 TP4 point (agg-c1-variants.yaml base args/env)
+ synthetic AL 2.32 (match-expected, real draft tokens) + SGLANG_SPEC_ROW_ARGMAX 0. Arm e adds --disable-cuda-graph (eager,
module map). Arm name "g+TAG" adds env MB_ENV_<TAG> ("K=V;K=V") to arm g.
Per arm: MB_REPS (3) single-request decode passes per ISL in MB_ISL ("93000"), OSL MB_OSL (2048), random ids (seeded),
T 1 / top-k 20 / top-p 0.95, ignore_eos, streamed /generate. Readings per pass: full-response ITL = (t_end - t_first) /
(OSL - 1) (AgentX formula), AL = OSL / spec_verify_ct, step_ms = ITL * AL. Then one Kineto window (MB_PROF_STEPS, 12; e: 6)
during a decode at the first ISL, via /start_profile into RUN/<arm>/prof. Writes RUN/<arm>/server.log, RUN/results.jsonl.
TOOLS15 (12-16): /health polled every MB_POLL_S (1 s, was 10); the server's process tree is SIGKILLed once an arm's work
is saved (MB_FASTKILL=0: the old SIGTERM path, where the server sleeps 5 s); MB_PREP_RC / MB_OVLPRE_RC (tep4ab.sh): wait
for the background prep step before the first boot, and end rc 4 once the background ovlpre FAILs; MB_PROF_ARM=k pins
q38_ab arm k (SGLANG_Q38_AB_PIN_FILE, written while idle) for the Kineto window; collapse (MB_COLLAPSE=0 to keep): an arm
g+B whose env is arm g+A's minus SGLANG_Q38_AB_* is not booted; boot A's one Kineto window runs pinned to A's first {}
arm and lands in RUN/g_B/prof (record arm g+B, booted g+A); g_A/prof stays empty; g_B/server.log, launch.json link to
g_A's. MB_PIN_REPS=n adds n pinned-arm passes (kind pass_pin) before that window.
TOOLS16 (12-16): exact boot caches, recorded warm/cold per arm (kind 'cache'). (1) CuTe DSL compile cache (MB_DSLCC=0
off): tep4ab.sh mounts BOOT2's dslcc2 compiler.py/dsl.py (cute.compile keeps the DSL file cache); entries are keyed by
the DSL's own hash of the traced IR module + DSL env + compile options, under /q38jit/cute-dsl-t16/<tool key>, so a
changed kernel, constant or toolchain can only miss. (2) FlashInfer autotune (MB_ATK=1 on; off by default since TOOLS17 val16b: warm autotune slowed the HC_ARD-on
arm by +0.011 ms on two nodes, cold matched the old harness; off = the live dir is emptied before every boot): the live dir
$SGLANG_CACHE_DIR/flashinfer/autotune is emptied before each boot and filled from /q38jit/atk/<key> if that exists; a
cold boot's tuning is copied there once READY (tmp + rename, never rewritten). key = sha256(tool key, every file of the
served sglang tree, /model configs, the arm's server env, q38_ab arm 0, argv), so any code / env / arg change starts
cold. Tool key (DSL dir too) = image identity + content of every mount outside the sglang tree (MB_MOUNTS) + driver. MB_PROMPTS (agentx default since TOOLS18 12-17 05:3x, random before | random | 'random,agentx' alternating in ABBA
order per rep): agentx = real code text from a frozen corpus (tools16/prompts, chat template around it) at each MB_ISL,
seeded by MB_SEED so every arm gets identical requests; records carry src."""
import array
import hashlib
import json
import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

import yaml

RUN = Path(sys.argv[1])
Y = Path('/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis')
PUB = Y / 'lowlat/agg-c1-variants.yaml'
ARMS = os.environ.get('MB_ARMS', 'g,e').split(',')
ISLS = [int(x) for x in os.environ.get('MB_ISL', '93000').split()]
OSL = int(os.environ.get('MB_OSL', '2048'))
REPS = int(os.environ.get('MB_REPS', '3'))
PROF = int(os.environ.get('MB_PROF_STEPS', '12'))
DEADLINE = float(os.environ.get('MB_DEADLINE', time.time() + 3600))
PY = '/opt/sglang/bin/python3' if os.path.exists('/opt/sglang/bin/python3') else 'python3'
POLL = float(os.environ.get('MB_POLL_S', '1'))
FASTKILL = os.environ.get('MB_FASTKILL', '1') == '1'
PIN_REPS = int(os.environ.get('MB_PIN_REPS', '0'))
SRCS = os.environ.get('MB_PROMPTS', 'agentx').split(',')  # TOOLS18 12-17 05:3x: default agentx (was random)
PACK = os.environ.get('MB_PROMPT_PACK', str(Y / 'tools16/prompts/agentx-v1'))
CORPUS = Y / 'tools16/prompts/corpus-v1.txt'
SIM = {'SGLANG_SIMULATE_ACC_LEN': '2.32', 'SGLANG_SIMULATE_ACC_METHOD': 'match-expected',
       'SGLANG_SIMULATE_ACC_TOKEN_MODE': 'real-draft-token', 'SGLANG_SPEC_ROW_ARGMAX': '0'}
RUN.mkdir(parents=True, exist_ok=True)
GREEDY_N = int(os.environ.get('MB_GREEDY_N', '0'))  # TOOLS19 (from TOOLS17 tp4mb3g): greedy probe requests per boot
GREEDY_ISL = int(os.environ.get('MB_GREEDY_ISL', '2048'))
GREEDY_OSL = int(os.environ.get('MB_GREEDY_OSL', '64'))



def say(*a):
    line = time.strftime('%H:%M:%SZ', time.gmtime()) + ' ' + ' '.join(str(x) for x in a)
    print(line, flush=True)


def record(**kw):
    with open(RUN / 'results.jsonl', 'a') as f:
        f.write(json.dumps(kw) + '\n')


def env_kv(tag):
    return dict(kv.split('=', 1) for kv in os.environ.get(f'MB_ENV_{tag}', '').split(';') if kv)


def ab_arms(tag):
    v = env_kv(tag).get('SGLANG_Q38_AB_ARMS')
    try:
        return json.loads(v) if v else []
    except ValueError:
        return []


def collapse_plan(arms):
    """TOOLS15: {B: (A, k)} for arms g+B whose boot only repeats g+A's boot env without q38_ab arms (QSA5 *ab1, TAIL1
    t1ab1: boot B = Kineto of the all-on arm). g+A then takes the window pinned to its arm k = the first {} overlay."""
    out = {}
    if os.environ.get('MB_COLLAPSE', '1') != '1' or PROF <= 0:
        return out
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith('SGLANG_Q38_AB_')}
    for b in arms:
        bb, _, tb = b.partition('+')
        if bb != 'g' or not tb or ab_arms(tb):
            continue
        for a in arms:
            ba, _, ta = a.partition('+')
            if a == b or ba != 'g' or not ta or a in out or not ab_arms(ta):
                continue
            same = all(os.environ.get(f'{p}_{ta}') == os.environ.get(f'{p}_{tb}') for p in ('MB_CFG', 'MB_SEED'))
            ks = [i for i, o in enumerate(ab_arms(ta)) if o == {}]
            if same and ks and strip(env_kv(ta)) == strip(env_kv(tb)):
                out[b] = (a, ks[0])
                break
    return out


def tree(pid):
    """pid and all its descendants (from /proc), parents first."""
    kids = {}
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                with open(f'/proc/{d}/stat') as f:
                    pp = int(f.read().rsplit(')', 1)[1].split()[1])
                kids.setdefault(pp, []).append(int(d))
            except (OSError, ValueError, IndexError):
                pass
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids.get(p, [])
    return out


def alive(pid):
    try:
        with open(f'/proc/{pid}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[0] != 'Z'
    except OSError:
        return False


def gpu_pids(gpus):
    try:
        out = subprocess.run(['nvidia-smi', '-i', gpus, '--query-compute-apps=pid', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=10).stdout
        return [int(x) for x in out.split() if x.strip().isdigit()]
    except (OSError, subprocess.SubprocessError):
        return None


def stop_server(proc, gpus):
    """TOOLS15: SIGKILL the server's whole process tree (its work is saved), then wait until every one of them is gone
    and no compute process holds our GPUs (<= 30 s), so the next boot sees free memory. MB_FASTKILL=0: SIGTERM path."""
    t0 = time.time()
    if not FASTKILL:
        for sig, w in ((signal.SIGTERM, 40), (signal.SIGKILL, 15)):
            try:
                os.killpg(proc.pid, sig)
                proc.wait(timeout=w)
                break
            except ProcessLookupError:
                break
            except subprocess.TimeoutExpired:
                pass
        return round(time.time() - t0, 1)
    pids = tree(proc.pid)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    for p in pids:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    while time.time() - t0 < 30 and any(alive(p) for p in pids):
        time.sleep(0.2)
    left = gpu_pids(gpus)
    while left and time.time() - t0 < 30:
        time.sleep(0.5)
        left = gpu_pids(gpus)
    if left or any(alive(p) for p in pids):
        say('WARN teardown', f'alive={[p for p in pids if alive(p)]}', f'gpu_pids={left}')
    return round(time.time() - t0, 1)


class OvlFailed(Exception):
    pass


def ovl_state():
    """None while the background ovlpre runs, else 'ok' | 'fail' | 'warn' (no verdict: only warns, as in TOOLS13)."""
    rcf = os.environ.get('MB_OVLPRE_RC')
    if not rcf:
        return 'ok'
    if not os.path.exists(rcf):
        return None
    try:
        ok = json.load(open(RUN / 'preflight.json')).get('ok')
    except (OSError, ValueError):
        return 'warn'
    return 'fail' if ok is False else 'ok'


def wait_prep():
    rcf = os.environ.get('MB_PREP_RC')
    t0 = time.time()
    while rcf and not os.path.exists(rcf) and time.time() - t0 < 300:
        time.sleep(0.2)
    if rcf:
        say('PREP', f'waited {time.time() - t0:.1f} s', open(rcf).read().strip() if os.path.exists(rcf) else 'no rc')


def argv_of(args):
    out = []
    for k, v in args.items():
        if v is False or v is None:
            continue
        if v is True:
            out.append('--' + k)
        elif isinstance(v, list):
            out += ['--' + k] + [str(x) for x in v]
        else:
            out += ['--' + k, str(v)]
    return out


def free_port():
    for p in range(32100, 33000, 13):
        try:
            with socket.socket() as s:
                s.bind(('127.0.0.1', p))
            return p
        except OSError:
            pass
    raise RuntimeError('no port')


def post(url, body, timeout=600):
    req = Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}, method='POST')
    with urlopen(req, timeout=timeout) as r:
        raw = r.read()
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode(errors='replace')


def stream_gen(url, ids, osl, on_first=None):
    body = {'input_ids': ids, 'stream': True, 'sampling_params': {
        'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'max_new_tokens': osl, 'ignore_eos': True}}
    req = Request(url + '/generate', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'},
                  method='POST')
    t0 = time.time()
    t_first = last = None
    meta = {}
    with urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode(errors='replace').strip()
            if not line.startswith('data:') or line == 'data: [DONE]':
                continue
            d = json.loads(line[5:])
            now = time.time()
            m = d.get('meta_info', {})
            if t_first is None and m.get('completion_tokens', 0) >= 1:
                t_first = now
                if on_first:
                    on_first.set()
            last, meta = now, m
    n = meta.get('completion_tokens', 0)
    vct = meta.get('spec_verify_ct') or 0
    itl = (last - t_first) / max(n - 1, 1)
    al = n / vct if vct else None
    return {'ttft_s': round(t_first - t0, 4), 'osl': n, 'verify_ct': vct, 'al': al and round(al, 4),
            'itl_ms': round(1000 * itl, 4), 'step_ms': al and round(1000 * itl * al, 4)}


def _sha_tree(root):
    """sha256 over (relative path, bytes) of every file under root (no __pycache__ / .pyc), sorted."""
    h = hashlib.sha256()
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(d for d in dn if d != '__pycache__')
        for f in sorted(fn):
            if f.endswith('.pyc'):
                continue
            q = os.path.join(dp, f)
            h.update(os.path.relpath(q, root).encode() + b'\0')
            try:
                with open(q, 'rb') as fh:
                    h.update(hashlib.sha256(fh.read()).digest())
            except OSError as e:
                h.update(repr(e).encode())
    return h.hexdigest()


_KEYS = {}


def _sha_path(p):
    if os.path.isdir(p):
        return _sha_tree(p)
    try:
        with open(p, 'rb') as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError as e:
        return repr(e)


def _keys():
    """Image + mounts + driver (tool key) and served sglang tree; computed once, in a thread started at import."""
    img = os.environ.get('MB_IMG', '')
    try:
        st = os.stat(img)
        ident = f'{img}|{st.st_size}|{st.st_mtime_ns}'
    except OSError:
        ident = f'{img}|nostat|{time.time()}'  # unknown image: a key no later boot can hit
    parts = [ident]
    # every mount outside the sglang tree, /model, the Lustre root and the JIT slot, by content (e.g. dslcc2, site-packages
    # overrides); MB_MOUNTS unset: a key no later boot can hit
    mounts = os.environ.get('MB_MOUNTS')
    if mounts is None:
        parts.append(f'nomounts|{time.time()}')
    for m in sorted(x for x in (mounts or '').split(',') if x):
        src, _, rest = m.partition(':')
        dst = rest.split(':')[0] or src
        if dst.startswith(('/sgl-workspace/sglang/python/', '/model', '/q38jit')) or dst == src == str(Y.parent):
            continue
        parts.append(f'{dst}={_sha_path(dst)}')
    try:
        parts.append(open('/proc/driver/nvidia/version').readline().strip())
    except OSError:
        parts.append('nodriver')
    t0 = time.time()
    tree = _sha_tree('/sgl-workspace/sglang/python')
    model = {f: _sha_path(f'/model/{f}') for f in ('config.json', 'hf_quant_config.json', 'generation_config.json')}
    _KEYS.update(tool=hashlib.sha256('\n'.join(parts).encode()).hexdigest()[:16], tree=tree, model=model,
                 tree_s=round(time.time() - t0, 1), tool_parts=len(parts))


def _keys_safe():
    try:
        _keys()
    except Exception as e:  # noqa: BLE001  no key: both caches off for this run (cache_env)
        say('KEYS failed', repr(e)[:300])


_KEYT = threading.Thread(target=_keys_safe, daemon=True)
_KEYT.start()
AT_LIVE = Path(os.environ.get('SGLANG_CACHE_DIR', '/q38jit/sglang')) / 'flashinfer' / 'autotune'
ATK = Path('/q38jit/atk')


def cache_env(env_add, args):
    """TOOLS16: exact CuTe DSL compile cache dir and FlashInfer autotune key for this arm; warm / cold state."""
    _KEYT.join()
    if not _KEYS:
        return {}, {'dsl': 'off (no key)', 'autotune': 'cold (no key; emptied before each boot)'}
    out, state = {}, {'tool': _KEYS['tool'], 'tree_s': _KEYS['tree_s']}
    # TOOLS20: an arm whose MB_ENV_<tag> sets CUTE_DSL_Q38_COMPILE_CACHE=0 boots without the DSL cache (per-arm A/A)
    if os.environ.get('MB_DSLCC', '1') != '0' and os.environ.get('MB_DSLCC_MOUNTED') == '1' \
            and env_add.get('CUTE_DSL_Q38_COMPILE_CACHE') != '0':
        d = f'/q38jit/cute-dsl-t16/{_KEYS["tool"]}'
        out |= {'CUTE_DSL_Q38_COMPILE_CACHE': '1', 'CUTE_DSL_CACHE_DIR': d}
        n = sum(len(f) for _, _, f in os.walk(d)) if os.path.isdir(d) else 0
        state['dsl'] = f'warm ({n} files)' if n else 'cold'
    else:
        state['dsl'] = 'off (arm)' if env_add.get('CUTE_DSL_Q38_COMPILE_CACHE') == '0' else 'off'
    if os.environ.get('MB_ATK', '0') == '1':
        # tuning-time env = the whole server env (q38_ab arm 0's overlay applies before the draft runners tune; the other
        # SGLANG_Q38_AB_* keys never reach the tuner) minus per-job / per-run keys; MB_* reach the server only as env_add
        vol = ('SLURM', 'PMIX', 'PMI_', 'OMPI', 'ENROOT', 'PYXIS', 'SGLANG_Q38_AB_', 'MB_')
        one = ('SGLANG_TORCH_PROFILER_DIR', 'HOSTNAME', 'PWD', 'OLDPWD', 'SHLVL', '_', 'TERM', 'TMPDIR')
        kenv = {k: v for k, v in (dict(os.environ) | env_add).items() if not (k.startswith(vol) or k in one)}
        arms = json.loads(env_add.get('SGLANG_Q38_AB_ARMS') or '[]')
        k = hashlib.sha256(json.dumps({'tool': _KEYS['tool'], 'tree': _KEYS['tree'], 'model': _KEYS['model'],
                                       'env': kenv, 'arm0': arms[0] if arms else None, 'args': args},
                                      sort_keys=True).encode()).hexdigest()[:20]
        state['atk'] = k
        js = sorted(str(f.relative_to(ATK / k)) for f in (ATK / k).rglob('rank_*.json')) if (ATK / k).is_dir() else []
        state['autotune'] = f'warm ({len(js)} rank files)' if js else 'cold'
    else:
        state['autotune'] = 'cold (emptied before each boot; MB_ATK=1 keys it)'
    return out, state


def atk_stage(state):
    """Before every boot: the live autotune dir holds exactly this arm's keyed entry (MB_ATK=1, warm) or nothing (cold).
    TOOLS17: emptied also with MB_ATK off; node-prep empties it only once per item, so boots 2+ tuned warm from boot 1."""
    subprocess.run(['rm', '-rf', str(AT_LIVE)], check=True)
    if 'atk' in state and state['autotune'].startswith('warm'):
        AT_LIVE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['cp', '-a', str(ATK / state['atk']), str(AT_LIVE)], check=True)


def atk_keep(state):
    """After a cold boot is READY (tuning saved): publish the live dir as the immutable keyed entry (tmp + rename)."""
    if state.get('autotune') != 'cold' or not AT_LIVE.is_dir():
        return None
    dst = ATK / state['atk']
    tmp = ATK / f'.{state["atk"]}.tmp{os.getpid()}'
    ATK.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rm', '-rf', str(tmp)], check=True)
    subprocess.run(['cp', '-a', str(AT_LIVE), str(tmp)], check=True)
    try:
        os.rename(tmp, dst)  # an entry already there (another boot, same key) stays: never rewritten
    except OSError:
        subprocess.run(['rm', '-rf', str(tmp)], check=True)
        return 'exists'
    return sum(1 for _ in dst.rglob('rank_*.json'))


_PACK = None


def pack():
    """TOOLS16 agentx prompt pack: (ids uint32 array, meta). Built once from the frozen corpus with /model's tokenizer."""
    global _PACK
    if _PACK is None:
        meta_f, ids_f = Path(PACK + '.json'), Path(PACK + '.u32')
        if not meta_f.exists():
            r = subprocess.run([PY, str(Y / 'tools16/bin/mkprompts.py'), str(CORPUS), PACK], capture_output=True,
                               text=True, timeout=900)
            say('PACK built', r.returncode, (r.stdout + r.stderr)[-300:])
        meta = json.loads(meta_f.read_text())
        ids = array.array('I')
        with open(ids_f, 'rb') as fh:
            ids.frombytes(fh.read())
        assert len(ids) == meta['n'], (len(ids), meta['n'])
        _PACK = (ids, meta)
    return _PACK


def src_of(rep):
    """Prompt source of pass `rep`: MB_PROMPTS sources in ABBA order (r a a r r a ...)."""
    n = len(SRCS)
    cyc = list(range(n)) + list(reversed(range(n)))
    return SRCS[cyc[rep % len(cyc)]] if n > 1 else SRCS[0]


def make_ids(src, rng, arng, isl):
    if src == 'random':
        return [rng.randrange(1000, 150000) for _ in range(isl)]
    ids, meta = pack()
    pre, suf = meta['prefix'], meta['suffix']
    body = isl - len(pre) - len(suf)
    off = arng.randrange(0, len(ids) - body)
    return pre + ids[off:off + body].tolist() + suf


def arm_cfg(arm):
    base, _, tag = arm.partition('+')
    cfg = os.environ.get(f'MB_CFG_{tag}', os.environ.get('MB_CFG', '')) if tag else os.environ.get('MB_CFG', '')
    if cfg and cfg != 'pub':  # LLC1: per-arm MB_CFG_<tag> (pub = the published c1 TP4 render) for TP4-vs-TEP4 in one run
        role = yaml.safe_load(open(cfg))['roles']['agg']
    else:
        role = next(yaml.safe_load_all(open(PUB)))['base']['roles']['agg']
    env = {k: str(v) for k, v in role['env'].items()} | SIM
    if tag:  # MB_ENV_<tag> "K=V;K=V"; V = <unset> drops K (e.g. a SIM key) from the server env
        for k, v in (kv.split('=', 1) for kv in os.environ.get(f'MB_ENV_{tag}', '').split(';') if kv):
            if v == '<unset>':
                env.pop(k, None)
            else:
                env[k] = v
    args = dict(role['args'])
    args.pop('enable-decode-warmup', None)
    args.pop('decode-warmup-batch-sizes', None)
    args.pop('decode-warmup-prompt-len', None)
    args.pop('weight-loader-drop-cache-after-load', None)
    if base == 'e':
        args['disable-cuda-graph'] = True
    gbs = [int(x) for x in os.environ.get('MB_GRAPH_BS', '1 2 4').split()]
    args['cuda-graph-bs-decode'], args['cuda-graph-max-bs-decode'] = gbs, max(gbs)
    args['max-running-requests'] = max(2, max(gbs))
    for kv in os.environ.get('MB_ARGS', '').split(';'):  # e.g. "tensor-parallel-size=2;ep-size=2", "max-running-requests=1"
        if kv:
            k, v = kv.split('=', 1)
            args[k] = int(v) if v.lstrip('-').isdigit() else v
    return env, args


def run_arm(arm, pin=None, ovl_check=False, prof_arm=None):
    d = RUN / arm.replace('+', '_')
    d.mkdir(exist_ok=True)
    (d / 'prof').mkdir(exist_ok=True)
    pd = RUN / (prof_arm or arm).replace('+', '_') / 'prof'  # TOOLS15 collapse: B's Kineto taken in boot A
    pd.mkdir(parents=True, exist_ok=True)
    env_add, args = arm_cfg(arm)
    port = free_port()
    url = f'http://127.0.0.1:{port}'
    env = dict(os.environ) | env_add | {'SGLANG_TORCH_PROFILER_DIR': str(d / 'prof'), 'CUDA_VISIBLE_DEVICES': os.environ.get('MB_GPUS', '0,1,2,3')}
    cenv, cstate = cache_env(env_add, args)
    env |= cenv
    atk_stage(cstate)
    record(arm=arm, kind='cache', **cstate)
    say('CACHE', arm, cstate)
    wins = [int(x) for x in os.environ.get('MB_PROF_PINS', '').replace(',', ' ').split()]  # TOPX6: one Kineto window per pinned arm
    if wins and pin is None:
        pin = wins[0]
    pinf = None
    if pin is not None:  # TOOLS15: node-local pin file, absent (ABBA order) until the Kineto window
        pinf = Path(f'/tmp/tp4mb-pin-{os.getpid()}-{arm.replace("+", "_")}')
        pinf.unlink(missing_ok=True)
        env['SGLANG_Q38_AB_PIN_FILE'] = env_add['SGLANG_Q38_AB_PIN_FILE'] = str(pinf)
    cmd = [PY, '-m', 'sglang.launch_server', '--model-path', '/model', '--host', '127.0.0.1', '--port', str(port)] + argv_of(args)
    (d / 'launch.json').write_text(json.dumps({'cmd': cmd, 'env_add': env_add, 'gpus': env['CUDA_VISIBLE_DEVICES'],
                                               'cache_env': cenv, 'cache': cstate}, indent=1))
    log = open(d / 'server.log', 'ab')
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0 = time.time()
    td = None
    try:
        while True:
            if time.time() > DEADLINE:
                raise TimeoutError('deadline')
            if proc.poll() is not None:
                raise RuntimeError(f'server exited {proc.returncode}')
            if ovl_check and ovl_state() == 'fail':
                raise OvlFailed('ovlpre FAIL (RUN/preflight.log)')
            try:
                with urlopen(url + '/health', timeout=5) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(POLL)
        while ovl_check and ovl_state() is None and time.time() < DEADLINE:  # no reps before the overlay verdict
            time.sleep(0.5)
        if ovl_check and ovl_state() == 'fail':
            raise OvlFailed('ovlpre FAIL (RUN/preflight.log)')
        boot = time.time() - t0
        post(url + '/generate', {'input_ids': [100, 200, 300], 'sampling_params': {'max_new_tokens': 8}})
        say('READY', arm, f'boot_s={boot:.0f}')
        record(arm=arm, kind='boot', boot_s=round(boot))
        for gi in range(GREEDY_N):  # TOOLS17: opt-in greedy probe (cross-boot weight/numerics check), right after READY
            grng = random.Random(f'greedy-{gi}')
            gids = [grng.randrange(1000, 100000) for _ in range(GREEDY_ISL)]
            try:
                gr = post(url + '/generate', {'input_ids': gids, 'return_logprob': True, 'sampling_params': {
                    'temperature': 0.0, 'max_new_tokens': GREEDY_OSL, 'ignore_eos': True}})
            except Exception as e:  # noqa: BLE001  a probe error must not cost the arm's load timings and passes
                say('GREEDY-ERR', arm, gi, repr(e)[:300])
                record(arm=arm, kind='greedy_err', i=gi, err=repr(e)[:300])
                break
            gm = gr.get('meta_info', {}) if isinstance(gr, dict) else {}
            olp = gm.get('output_token_logprobs') or []
            oid = (gr.get('output_ids') if isinstance(gr, dict) else None) or [t[1] for t in olp]
            lps = [t[0] for t in olp if t and t[0] is not None]
            rec = {'i': gi, 'n': len(oid), 'ids_sha': hashlib.sha256(json.dumps(oid).encode()).hexdigest()[:16],
                   'lp_sum': round(sum(lps), 6), 'lp': [round(x, 6) for x in lps[:GREEDY_OSL]], 'ids': oid[:GREEDY_OSL]}
            say('GREEDY', arm, gi, rec['n'], rec['ids_sha'], rec['lp_sum'])
            record(arm=arm, kind='greedy', **rec)
        kept = atk_keep(cstate)
        if kept is not None:
            say('ATK', arm, cstate['atk'], 'kept', kept)
            record(arm=arm, kind='atk_kept', atk=cstate['atk'], rank_files=kept)
        seed = int(os.environ.get('MB_SEED_' + arm.partition('+')[2], '35'))
        rng = random.Random(seed)  # LLC1: per-arm prompt seed
        arng = random.Random(f'agentx-{seed}')  # TOOLS16: agentx offsets, own stream (random ids stay as before)
        for isl in ISLS:
            for rep in range(REPS):
                if time.time() > DEADLINE - 300:
                    break
                src = src_of(rep)
                ids = make_ids(src, rng, arng, isl)
                r = stream_gen(url, ids, OSL)
                say('PASS', arm, isl, rep, src, r)
                record(arm=arm, kind='pass', isl=isl, rep=rep, src=src, **r)
        bns = [int(x) for x in os.environ.get('MB_BN', '2' if os.environ.get('MB_B2', '1') == '1' else '').split()]
        for bn in bns:  # MB_BN "2 3 4": bn concurrent streams (decode batch bn), ISL = first MB_ISL
            for rep in range(REPS):
                if time.time() > DEADLINE - 300:
                    break
                pr = [[rng.randrange(1000, 150000) for _ in range(ISLS[0])] for _ in range(bn)]
                res2 = [{} for _ in range(bn)]
                ths = [threading.Thread(target=lambda i=i: res2[i].update(stream_gen(url, pr[i], OSL))) for i in range(bn)]
                for t in ths:
                    t.start()
                for t in ths:
                    t.join()
                say('PASS%d' % bn, arm, ISLS[0], rep, res2)
                for i in range(bn):
                    record(arm=arm, kind='pass_b%d' % bn, isl=ISLS[0], rep=rep, stream=i, **res2[i])
        if pinf is not None:  # written while the server is idle, so every rank takes arm `pin` at its next round
            pinf.write_text(str(pin))
            time.sleep(0.3)
            say('PIN', arm, pin)
            for rep in range(PIN_REPS):
                if time.time() > DEADLINE - 300:
                    break
                r = stream_gen(url, make_ids(SRCS[0], rng, arng, ISLS[0]), OSL)
                say('PASSPIN', arm, pin, ISLS[0], rep, r)
                record(arm=arm, kind='pass_pin', pin=pin, isl=ISLS[0], rep=rep, **r)
        for wi, wk in enumerate(wins or [pin]):
            if not PROF or time.time() > DEADLINE - 300:
                break
            pdw = pd
            if wins:  # MB_PROF_PINS "0 1 1 0": window wi pinned to q38_ab arm wk, traces in prof/w<wi>_arm<wk>
                pinf.write_text(str(wk))
                time.sleep(0.3)
                pdw = pd / f'w{wi}_arm{wk}'
                pdw.mkdir(parents=True, exist_ok=True)
            pbn = int(os.environ.get('MB_PROF_BN', '1'))  # ROWS8: Kineto window while pbn streams decode together
            res = {}
            firsts = [threading.Event() for _ in range(pbn)]
            outs = [{} for _ in range(pbn)]
            idss = [make_ids(SRCS[0], rng, arng, ISLS[0]) for _ in range(pbn)]
            ths = [threading.Thread(target=lambda i=i: outs[i].update(stream_gen(url, idss[i], 2 * OSL, firsts[i])))
                   for i in range(pbn)]
            for t_ in ths:
                t_.start()
            for f_ in firsts:
                f_.wait(600)
            th = type('J', (), {'join': lambda self: [t_.join() for t_ in ths]})()
            time.sleep(1.0)
            steps = PROF if arm.startswith('g') else max(4, PROF // 2)
            out = post(url + '/start_profile', {'num_steps': steps, 'activities': ['CPU', 'GPU'],
                                                'output_dir': str(pdw)})
            th.join()
            res = outs[0] if pbn == 1 else {'streams': outs}
            say('PROF', prof_arm or arm, wi, wk, str(out)[:200], res)
            record(arm=prof_arm or arm, kind='prof', booted=arm, steps=steps, resp=str(out)[:300], pin=wk, win=wi, **res)
            t1 = time.time()  # the scheduler saves the traces inside the window; give a slow Lustre write 15 s
            while len(list(pdw.glob('*.trace.json*'))) < len(env['CUDA_VISIBLE_DEVICES'].split(',')) \
                    and time.time() - t1 < 15:
                time.sleep(0.5)
    finally:
        td = stop_server(proc, env['CUDA_VISIBLE_DEVICES'])
        record(arm=arm, kind='teardown', s=td, fastkill=FASTKILL)
        if pinf is not None:
            pinf.unlink(missing_ok=True)


PLAN = collapse_plan(ARMS)
PIN_FOR = {a: k for b, (a, k) in PLAN.items()}
if os.environ.get('MB_PROF_ARM', '').isdigit():
    for a in ARMS:
        if ab_arms(a.partition('+')[2]):
            PIN_FOR.setdefault(a, int(os.environ['MB_PROF_ARM']))
if any(s != 'random' for s in SRCS):  # TOOLS16: build / load the prompt pack before the first boot
    pk = pack()[1]
    say('PROMPTS', SRCS, PACK, {k: pk[k] for k in ('n', 'corpus_sha', 'tokenizer_sha')})
record(kind='harness', ver='tp4mb3-tools20', prompts=SRCS, dslcc=os.environ.get('MB_DSLCC_MOUNTED') == '1'
       and os.environ.get('MB_DSLCC', '1') != '0', atk=os.environ.get('MB_ATK', '0') == '1', poll_s=POLL, fastkill=FASTKILL, collapse={b: list(v) for b, v in PLAN.items()},
       pin=PIN_FOR, ovl_bg=bool(os.environ.get('MB_OVLPRE_RC')), prep_bg=bool(os.environ.get('MB_PREP_RC')))
for b, (a, k) in PLAN.items():
    say('COLLAPSE', b, f'-> {a} (boot B = boot A without q38_ab arms; A\'s Kineto pinned to arm {k} into {b}; MB_COLLAPSE=0 keeps it)')
wait_prep()
nok = nfail = 0
first = True
for a in ARMS:
    if a in PLAN:
        continue
    into = [b for b, (src, _) in PLAN.items() if src == a]
    try:
        run_arm(a, PIN_FOR.get(a), ovl_check=first, prof_arm=into[0] if into else None)
        nok += 1
        for b in into:
            db, da = RUN / b.replace('+', '_'), a.replace('+', '_')
            for f in ('server.log', 'launch.json'):
                if not (db / f).exists():
                    (db / f).symlink_to(f'../{da}/{f}')
            record(arm=b, kind='collapsed', into=a, pin=PLAN[b][1])
    except OvlFailed as e:
        say('OVL-FAILED', a, str(e))
        record(arm=a, kind='failed', err='ovlpre FAIL')
        sys.exit(4)
    except Exception as e:  # noqa: BLE001  next arm still runs
        nfail += 1
        say('ARM_FAILED', a, repr(e)[:400])
        record(arm=a, kind='failed', err=repr(e)[:400])
        if nok == 0 and nfail >= 2:  # LLC1: two boots failed and none passed: stop so the step ends and frees the GPUs
            break
    first = False
say('DONE' if nok else 'ALL_ARMS_FAILED')
(RUN / 'DONE').write_text('done\n' if nok else 'failed\n')
sys.exit(0 if nok else 3)
