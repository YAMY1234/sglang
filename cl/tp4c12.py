"""tp4c12.py RUN_DIR: CURVE-INT (12-18) copy of topx/bin/tp4g1.py (md5 8fd98aca) + MB_C12=1, the c12 regression phase.
The c12 point = the c1 server (PR recipe pareto-agg-tp4-ep4-b1-mtp.yaml: max-running-requests 1, decode B 1, graphs 1/2,
no host KV tier) at client concurrency 12. What c12 runs that G1c does not: turns that extend a long cached prefix
(radix hit, mamba checkpoint restore at the track interval, chunked prefill of the new part), several sessions resident
at once, and a non-empty waiting queue. MB_C12=1 runs, after G1c (cache flushed before and after):
  phase S (bitwise): MB_C12_SESS (12) sessions x MB_C12_TURNS (4) turns of raw-token corpus text (seed 4242): turn 0 =
    8K x (2 + 3s mod 7) tokens (16K-64K), turn t+1 = turn t prompt + its output ids + a new 1K-4K corpus chunk; one
    request in flight, round-robin over sessions (the same cache sequence on every boot); greedy, MB_C12_OSL (128)
    tokens, logprobs; kind c12s (ids, lps, lat_s, cached, prompt).
  phase Q (queue smoke): the same structure on new text (seed 4243), all sessions in flight at once (12 lanes into the
    max-running-1 server); kind c12q (ok, lat_s, cached). Service order is timing-dependent: not compared bitwise.
Everything else is tp4g1.py unchanged (its doc follows).
tp4g1.py RUN_DIR (TOPX1 copy of tp4mb.py afa217c3 + MB_G1 / MB_REAL; below: the tp4mb doc)
MB_G1=1: after READY, for each position p of MB_SEQ (q38_ab arm per position, default "0 1 0 1") pin the arm
(SGLANG_Q38_AB_PIN_FILE, written only while the server is idle so all 4 ranks switch together), warm, flush,
then G1c as fp8g1/bin/g1mb.py: MB_G1C_N (16) raw-token corpus prompts of 1K-16K tokens (seed 1234), greedy,
MB_G1C_OSL (256) new tokens, one request at a time (b 1), records kind g1c (ids, logprobs, al) for g1read.py.
MB_REAL=1 drops the SIMULATE_* keys (real verify). Set MB_REPS=0, MB_BN='', MB_PROF_STEPS=0 for a G1-only boot.
tp4mb.py RUN_DIR (inside the V6f container on one 4-GPU node; go_mb.py starts it): LOWLAT1 TP4 B1 decode microbench.
One server boot per arm (MB_ARMS, default g,e; decode graphs MB_GRAPH_BS "1 2 4", cap = max(2, graphs); MB_B2=1 adds 2-stream B2 passes). Server = the published c1 TP4 point (agg-c1-variants.yaml base args/env)
+ synthetic AL 2.32 (match-expected, real draft tokens) + SGLANG_SPEC_ROW_ARGMAX 0. Arm e adds --disable-cuda-graph (eager,
module map). Arm name "g+TAG" adds env MB_ENV_<TAG> ("K=V;K=V") to arm g.
Per arm: MB_REPS (3) single-request decode passes per ISL in MB_ISL ("93000"), OSL MB_OSL (2048), random ids (seeded),
T 1 / top-k 20 / top-p 0.95, ignore_eos, streamed /generate. Readings per pass: full-response ITL = (t_end - t_first) /
(OSL - 1) (AgentX formula), AL = OSL / spec_verify_ct, step_ms = ITL * AL. Then one Kineto window (MB_PROF_STEPS, 12; e: 6)
during a decode at the first ISL, via /start_profile into RUN/<arm>/prof. Writes RUN/<arm>/server.log, RUN/results.jsonl."""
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
SIM = {'SGLANG_SIMULATE_ACC_LEN': '2.32', 'SGLANG_SIMULATE_ACC_METHOD': 'match-expected',
       'SGLANG_SIMULATE_ACC_TOKEN_MODE': 'real-draft-token', 'SGLANG_SPEC_ROW_ARGMAX': '0'}
RUN.mkdir(parents=True, exist_ok=True)
G1 = os.environ.get('MB_G1') == '1'
REAL = os.environ.get('MB_REAL') == '1'
SEQ = [int(x) for x in os.environ.get('MB_SEQ', '0 1 0 1').split()]
G1C_N = int(os.environ.get('MB_G1C_N', '16'))
G1C_OSL = int(os.environ.get('MB_G1C_OSL', '256'))
C12 = os.environ.get('MB_C12') == '1'
C12_S = int(os.environ.get('MB_C12_SESS', '12'))
C12_T = int(os.environ.get('MB_C12_TURNS', '4'))
C12_OSL = int(os.environ.get('MB_C12_OSL', '128'))
CORPUS = os.environ.get('MB_CORPUS', '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/w4/repo/inferencex-e2e')


def say(*a):
    line = time.strftime('%H:%M:%SZ', time.gmtime()) + ' ' + ' '.join(str(x) for x in a)
    print(line, flush=True)


def record(**kw):
    with open(RUN / 'results.jsonl', 'a') as f:
        f.write(json.dumps(kw) + '\n')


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


def arm_cfg(arm):
    base, _, tag = arm.partition('+')
    cfg = os.environ.get(f'MB_CFG_{tag}', os.environ.get('MB_CFG', '')) if tag else os.environ.get('MB_CFG', '')
    if cfg and cfg != 'pub':  # LLC1: per-arm MB_CFG_<tag> (pub = the published c1 TP4 render) for TP4-vs-TEP4 in one run
        role = yaml.safe_load(open(cfg))['roles']['agg']
    else:
        role = next(yaml.safe_load_all(open(PUB)))['base']['roles']['agg']
    env = {k: str(v) for k, v in role['env'].items()} | ({} if REAL else SIM)
    if REAL:
        env = {k: v for k, v in env.items() if not k.startswith('SGLANG_SIMULATE_')} | {'SGLANG_SPEC_ROW_ARGMAX': '0'}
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


def corpus():
    import hashlib
    from transformers import AutoTokenizer
    files = sorted(p for p in Path(CORPUS).rglob('*') if p.is_file() and p.suffix in ('.md', '.py') and '/.git/' not in str(p))
    text = '\n\n'.join(p.read_text(errors='replace') for p in files)
    ids = AutoTokenizer.from_pretrained('/model', trust_remote_code=True)(text, add_special_tokens=False)['input_ids']
    record(kind='corpus', root=CORPUS, files=len(files), chars=len(text), tokens=len(ids),
           sha256=hashlib.sha256(text.encode()).hexdigest())
    return ids


def g1c(url):
    pin = Path(os.environ['SGLANG_Q38_AB_PIN_FILE'])
    ids = corpus()
    rc = random.Random(1234)
    pc = []
    for i in range(G1C_N):
        n = 1024 * (1 + (i * 5) % 16)
        o = rc.randrange(0, len(ids) - n - 1)
        pc.append(ids[o:o + n])
    record(kind='g1prompts', g1c_lens=[len(p) for p in pc])
    for pos, k in enumerate(SEQ):
        pin.write_text(str(k))
        time.sleep(0.5)
        post(url + '/generate', {'input_ids': [100, 200, 300], 'sampling_params': {'temperature': 0, 'max_new_tokens': 32}})
        with urlopen(url + '/flush_cache', timeout=60) as r:
            r.read()
        for i, p in enumerate(pc):
            if time.time() > DEADLINE - 120:
                return
            m = post(url + '/generate', {'input_ids': p, 'return_logprob': True, 'sampling_params': {
                'temperature': 0, 'max_new_tokens': G1C_OSL, 'ignore_eos': True}}, timeout=1800)['meta_info']
            lp = m['output_token_logprobs']
            vct = m.get('spec_verify_ct') or 0
            record(kind='g1c', pos=pos, arm=k, b=1, i=i, ids=[x[1] for x in lp], lps=[x[0] for x in lp],
                   al=vct and round(len(lp) / vct, 4))
        say('G1C', 'pos', pos, 'arm', k, 'done')



def c12(url):
    ids = corpus()

    def flush():
        with urlopen(url + '/flush_cache', timeout=60) as r:
            r.read()

    def one(p):
        t0 = time.time()
        m = post(url + '/generate', {'input_ids': p, 'return_logprob': True, 'sampling_params': {
            'temperature': 0, 'max_new_tokens': C12_OSL, 'ignore_eos': True}}, timeout=1800)['meta_info']
        lp = m['output_token_logprobs']
        return [x[1] for x in lp], [x[0] for x in lp], round(time.time() - t0, 4), m.get('cached_tokens')

    for phase, seed in (('s', 4242), ('q', 4243)):
        rc = random.Random(seed)
        prompts = []
        for s in range(C12_S):
            n = 8192 * (2 + (s * 3) % 7)
            o = rc.randrange(0, len(ids) - n - 1)
            prompts.append(ids[o:o + n])
        flush()
        if phase == 's':
            for t in range(C12_T):
                for s in range(C12_S):
                    if time.time() > DEADLINE - 300:
                        return
                    o_ids, lps, lat, cached = one(prompts[s])
                    record(kind='c12s', t=t, s=s, prompt=len(prompts[s]), cached=cached, lat_s=lat, ids=o_ids, lps=lps)
                    k = 1024 * (1 + (s + t) % 4)
                    o = rc.randrange(0, len(ids) - k - 1)
                    prompts[s] = prompts[s] + o_ids + ids[o:o + k]
            say('C12', 'phase S done', C12_S * C12_T)
        else:
            def lane(s):
                for t in range(C12_T):
                    if time.time() > DEADLINE - 300:
                        return
                    try:
                        o_ids, lps, lat, cached = one(prompts[s])
                        record(kind='c12q', t=t, s=s, ok=True, prompt=len(prompts[s]), cached=cached, lat_s=lat)
                    except Exception as e:  # noqa: BLE001  one failed lane request is a recorded result
                        record(kind='c12q', t=t, s=s, ok=False, err=repr(e)[:200])
                        return
                    k = 1024 * (1 + (s + t) % 4)
                    o = random.Random(seed * 1000 + s * 10 + t).randrange(0, len(ids) - k - 1)
                    prompts[s] = prompts[s] + o_ids + ids[o:o + k]
            ths = [threading.Thread(target=lane, args=(s,)) for s in range(C12_S)]
            for th in ths:
                th.start()
            for th in ths:
                th.join()
            say('C12', 'phase Q done')
    flush()


def run_arm(arm):
    d = RUN / arm.replace('+', '_')
    d.mkdir(exist_ok=True)
    (d / 'prof').mkdir(exist_ok=True)
    env_add, args = arm_cfg(arm)
    port = free_port()
    url = f'http://127.0.0.1:{port}'
    if G1:
        env_add['SGLANG_Q38_AB_PIN_FILE'] = os.environ['SGLANG_Q38_AB_PIN_FILE'] = f'/tmp/topx-pin-{os.getpid()}'
        Path(env_add['SGLANG_Q38_AB_PIN_FILE']).write_text(str(SEQ[0]))
    env = dict(os.environ) | env_add | {'SGLANG_TORCH_PROFILER_DIR': str(d / 'prof'), 'CUDA_VISIBLE_DEVICES': os.environ.get('MB_GPUS', '0,1,2,3')}
    cmd = [PY, '-m', 'sglang.launch_server', '--model-path', '/model', '--host', '127.0.0.1', '--port', str(port)] + argv_of(args)
    (d / 'launch.json').write_text(json.dumps({'cmd': cmd, 'env_add': env_add, 'gpus': env['CUDA_VISIBLE_DEVICES']}, indent=1))
    log = open(d / 'server.log', 'ab')
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0 = time.time()
    try:
        while True:
            if time.time() > DEADLINE:
                raise TimeoutError('deadline')
            if proc.poll() is not None:
                raise RuntimeError(f'server exited {proc.returncode}')
            try:
                with urlopen(url + '/health', timeout=5) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            time.sleep(10)
        boot = time.time() - t0
        post(url + '/generate', {'input_ids': [100, 200, 300], 'sampling_params': {'max_new_tokens': 8}})
        say('READY', arm, f'boot_s={boot:.0f}')
        record(arm=arm, kind='boot', boot_s=round(boot), real=REAL, g1=G1)
        if G1:
            g1c(url)
        if C12:
            c12(url)
        rng = random.Random(int(os.environ.get('MB_SEED_' + arm.partition('+')[2], '35')))  # LLC1: per-arm prompt seed
        for isl in ISLS:
            for rep in range(REPS):
                if time.time() > DEADLINE - 300:
                    break
                ids = [rng.randrange(1000, 150000) for _ in range(isl)]
                r = stream_gen(url, ids, OSL)
                say('PASS', arm, isl, rep, r)
                record(arm=arm, kind='pass', isl=isl, rep=rep, **r)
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
        if PROF and time.time() < DEADLINE - 300:
            ids = [rng.randrange(1000, 150000) for _ in range(ISLS[0])]
            res = {}
            first = threading.Event()
            th = threading.Thread(target=lambda: res.update(stream_gen(url, ids, 2 * OSL, first)))
            th.start()
            first.wait(600)
            time.sleep(1.0)
            steps = PROF if arm.startswith('g') else max(4, PROF // 2)
            out = post(url + '/start_profile', {'num_steps': steps, 'activities': ['CPU', 'GPU'],
                                                'output_dir': str(d / 'prof')})
            th.join()
            say('PROF', arm, str(out)[:200], res)
            record(arm=arm, kind='prof', steps=steps, resp=str(out)[:300], **res)
    finally:
        for sig, w in ((signal.SIGTERM, 40), (signal.SIGKILL, 15)):
            try:
                os.killpg(proc.pid, sig)
                proc.wait(timeout=w)
                break
            except ProcessLookupError:
                break
            except subprocess.TimeoutExpired:
                pass


nok = nfail = 0
for a in ARMS:
    try:
        run_arm(a)
        nok += 1
    except Exception as e:  # noqa: BLE001  next arm still runs
        nfail += 1
        say('ARM_FAILED', a, repr(e)[:400])
        record(arm=a, kind='failed', err=repr(e)[:400])
        if nok == 0 and nfail >= 2:  # LLC1: two boots failed and none passed: stop so the step ends and frees the GPUs
            break
say('DONE' if nok else 'ALL_ARMS_FAILED')
(RUN / 'DONE').write_text('done\n' if nok else 'failed\n')
sys.exit(0 if nok else 3)
