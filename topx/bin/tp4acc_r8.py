"""ROWS8 tp4acc_r8.py (12-17 09:2x PT) = topx/bin/tp4acc3.py + B2 forms for verify rows 8:
- MB_G1C_B "1 2" (default "1"): per MB_SEQ position, G1c at b 1 (unchanged), then b 2 = each corpus prompt i and a twin
  of the same length (offset from seed 4321) sent together (two threads behind a barrier), so decode runs at batch 2
  (k3 verify rows 8); records kind g1c with b 2 and stream s (0: the b-1 prompt, 1: the twin).
- MB_GATE 'pk2': passkey_fast twice at once (same seed, so the same prompts in the same order; the second one's prefill
  hits the prefix cache and both answers decode together at batch 2); passed = both processes' sum.
tp4acc3.py RUN_DIR (TOPX1: tp4acc2.py + MB_AL_SEQ: real-AL A/B, the al gate (MB_AL_N sampled chat requests) once per
q38_ab pinned arm in MB_AL_SEQ order, records kind al_ab; tp4acc2.py = tp4acc.py + DRAFTK1 boot guard MB_BOOT_S with hang_dump (py-spy --native + nvidia-smi); tp4g1.py + MB_GATE from fp8g1/bin/g1mb.py gate(); accuracy ladder for the registered C1 stack)
MB_GATE=pk,al,gsm runs after G1c with the q38_ab pin on arm MB_GATE_ARM (0): pk = passkey_fast 15, al = real AL on 32 sampled
chat requests, gsm = infx GSM8K (lm-eval b315ef3b, 5-shot chat, greedy, max_tokens 16384), one pass per MB_GATE_CONC entry.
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
import re
import shutil
import statistics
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
G1C_B = [int(x) for x in os.environ.get('MB_G1C_B', '1').split()]
CORPUS = os.environ.get('MB_CORPUS', '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/w4/repo/inferencex-e2e')
GATE = [x for x in os.environ.get('MB_GATE', '').split(',') if x]
GATE_CONC = [int(x) for x in os.environ.get('MB_GATE_CONC', '4').split()]
GATE_ARM = os.environ.get('MB_GATE_ARM', '0')
AL_SEQ = [x for x in os.environ.get('MB_AL_SEQ', '').split()]
AL_N = int(os.environ.get('MB_AL_N', '32'))
LMREF = 'b315ef3b05176acc9732bb7fdec116abe1ecc476'  # infx lm_eval.py REF
INFX = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/w4/repo/inferencex-e2e'
PKF = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/pdrun/passkey_fast.py'
SERVED = 'nvidia/Qwen3.8-Flash-Next-NVFP4'
ALPAT = re.compile(r"Decode batch[^\n]*?accept len: ([\d.]+)")
AL_PROMPTS = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did "
    "Natalia sell altogether in April and May? Let's think step by step.",
    "Write a Python function that returns the n-th Fibonacci number using an iterative loop, then explain its complexity.",
    "A train leaves at 9:40 and travels 210 km at 84 km/h. At what time does it arrive? Show the calculation.",
    "Explain in three short paragraphs why the sky is blue, mentioning Rayleigh scattering.",
    "List the first ten prime numbers and give their sum.",
    "Translate into French: 'The library opens at eight and closes at six on weekdays.' Then explain the grammar.",
    "Prove that the square root of 2 is irrational, step by step.",
    "Plan a three-day trip to Kyoto on a budget and justify each choice.",
]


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
    r2 = random.Random(4321)   # ROWS8: same-length twins for the b 2 pairs
    tw = []
    for p in pc:
        o = r2.randrange(0, len(ids) - len(p) - 1)
        tw.append(ids[o:o + len(p)])
    for pos, k in enumerate(SEQ):
        pin.write_text(str(k))
        time.sleep(0.5)
        post(url + '/generate', {'input_ids': [100, 200, 300], 'sampling_params': {'temperature': 0, 'max_new_tokens': 32}})
        with urlopen(url + '/flush_cache', timeout=60) as r:
            r.read()
        for b in G1C_B:
            for i, p in enumerate(pc):
                if time.time() > DEADLINE - 120:
                    return
                ps = [p] if b == 1 else [p, tw[i]]
                outs = [None] * len(ps)
                bar = threading.Barrier(len(ps))

                def one(s, q):
                    bar.wait()
                    outs[s] = post(url + '/generate', {'input_ids': q, 'return_logprob': True, 'sampling_params': {
                        'temperature': 0, 'max_new_tokens': G1C_OSL, 'ignore_eos': True}}, timeout=1800)['meta_info']
                ths = [threading.Thread(target=one, args=(s, q)) for s, q in enumerate(ps)]
                for t in ths:
                    t.start()
                for t in ths:
                    t.join()
                for s, m in enumerate(outs):
                    if m is None:
                        continue
                    lp = m['output_token_logprobs']
                    vct = m.get('spec_verify_ct') or 0
                    record(kind='g1c', pos=pos, arm=k, b=b, s=s, i=i, ids=[x[1] for x in lp], lps=[x[0] for x in lp],
                           al=vct and round(len(lp) / vct, 4))
            say('G1C', 'pos', pos, 'arm', k, 'b', b, 'done')


def al_of(log, off0, off1):
    with open(log, 'rb') as f:
        f.seek(off0)
        v = [float(x) for x in ALPAT.findall(f.read(off1 - off0).decode(errors='replace'))]
    return {'n': len(v), 'mean': round(statistics.fmean(v), 4) if v else None}


def gate(url, d, logp):
    """fp8g1/bin/g1mb.py gate() (pk, al, gsm), unchanged apart from the AL prompt list."""
    ev = {k: v for k, v in os.environ.items() if k not in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE')}
    inst = None
    if 'gsm' in GATE:
        inst = subprocess.Popen([PY, '-m', 'pip', 'install', '-q', '--no-cache-dir',
                                 f'lm-eval[api] @ git+https://github.com/EleutherAI/lm-evaluation-harness.git@{LMREF}',
                                 'huggingface-hub>=1.5,<2'], stdout=open(d / 'lmeval-install.log', 'w'),
                                stderr=subprocess.STDOUT, env=ev)
    if 'pk' in GATE:
        o0 = logp.stat().st_size
        r = subprocess.run([PY, PKF, str(d / 'passkey.json'), url], capture_output=True, text=True, env=ev, timeout=3600)
        (d / 'passkey.log').write_text(r.stdout + r.stderr)
        pk = json.loads((d / 'passkey.json').read_text()) if (d / 'passkey.json').exists() else {}
        a = al_of(logp, o0, logp.stat().st_size)
        say('GATE pk', f"{pk.get('passed')}/{pk.get('total')}", 'al', a)
        record(kind='gate', part='pk', passed=pk.get('passed'), total=pk.get('total'), al=a)
    if 'pk2' in GATE:   # ROWS8: two passkey_fast runs at once (same prompts in the same order)
        o0 = logp.stat().st_size
        ps = [subprocess.Popen([PY, PKF, str(d / f'passkey{j}.json'), url], stdout=open(d / f'passkey{j}.log', 'w'),
                               stderr=subprocess.STDOUT, env=ev) for j in (0, 1)]
        for p_ in ps:
            p_.wait(timeout=3600)
        pks = [json.loads((d / f'passkey{j}.json').read_text()) if (d / f'passkey{j}.json').exists() else {}
               for j in (0, 1)]
        a = al_of(logp, o0, logp.stat().st_size)
        pa, tt = sum(p_.get('passed') or 0 for p_ in pks), sum(p_.get('total') or 0 for p_ in pks)
        say('GATE pk2', f"{pa}/{tt}", [f"{p_.get('passed')}/{p_.get('total')}" for p_ in pks], 'al', a)
        record(kind='gate', part='pk2', passed=pa, total=tt, each=[[p_.get('passed'), p_.get('total')] for p_ in pks], al=a)
    if 'al' in GATE:
        o0 = logp.stat().st_size
        work = [AL_PROMPTS[i % len(AL_PROMPTS)] for i in range(32)]
        outs = []
        lock = threading.Lock()

        def worker():
            while True:
                with lock:
                    if not work:
                        return
                    q = work.pop()
                u = post(url + '/v1/chat/completions', {'model': SERVED, 'messages': [{'role': 'user', 'content': q}],
                                                       'temperature': 1.0, 'top_p': 0.95, 'top_k': 20,
                                                       'max_tokens': 2048}).get('usage', {})
                with lock:
                    outs.append(u.get('completion_tokens'))
        ths = [threading.Thread(target=worker) for _ in range(GATE_CONC[0])]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        time.sleep(1.5)
        a = al_of(logp, o0, logp.stat().st_size)
        say('GATE al', a, 'tokens', sum(x or 0 for x in outs))
        record(kind='gate', part='al', al=a, n=len(outs), tokens=sum(x or 0 for x in outs))
    if 'gsm' in GATE:
        inst.wait()
        patch = d / 'lmpatch'
        patch.mkdir(exist_ok=True)
        shutil.copyfile(f'{INFX}/infx/evals/patches/lm_eval_sitecustomize.py', patch / 'sitecustomize.py')
        for pi, conc in enumerate(GATE_CONC):
            o0 = logp.stat().st_size
            out = d / f'gsm8k-p{pi}-c{conc}'
            margs = (f'model={SERVED},base_url={url}/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,'
                     f'num_concurrent={conc},timeout=1800,tokenized_requests=False,max_length=262144')
            argv = [PY, '-m', 'lm_eval', '--model', 'local-chat-completions', '--apply_chat_template', '--tasks',
                    'infx/evals/gsm8k.yaml', '--output_path', str(out), '--log_samples', '--model_args', margs,
                    '--gen_kwargs', 'max_tokens=16384,temperature=0']
            if os.environ.get('MB_GATE_LIMIT'):
                argv += ['--limit', os.environ['MB_GATE_LIMIT']]
            t0 = time.time()
            r = subprocess.run(argv, cwd=INFX, env=ev | {'OPENAI_API_KEY': 'EMPTY', 'PYTHONPATH': f'{patch}:{INFX}'},
                               stdout=open(f'{out}.log', 'w'), stderr=subprocess.STDOUT, timeout=7200)
            res = {}
            for f in sorted(out.rglob('results*.json')):
                g = json.loads(f.read_text()).get('results', {}).get('gsm8k', {})
                res = {k: g[k] for k in g if k.startswith('exact_match')}
            a = al_of(logp, o0, logp.stat().st_size)
            say('GATE gsm', pi, conc, r.returncode, res, 'al', a, f'{time.time() - t0:.0f}s')
            record(kind='gate', part='gsm', p=pi, conc=conc, rc=r.returncode, res=res, al=a, s=round(time.time() - t0))


def hang_dump(proc, d):
    """DRAFTK1: before the boot guard kills a hung server, py-spy (with --native) every process in its group, plus nvidia-smi."""
    out = open(d / 'hang_dump.txt', 'w')
    pids = subprocess.run(['ps', '-o', 'pid=,args=', '-g', str(proc.pid)], capture_output=True, text=True).stdout
    out.write(pids + '\n')
    for line in pids.splitlines():
        pid = line.split(None, 1)[0]
        for flags in (['--native'], []):
            r = subprocess.run(['py-spy', 'dump'] + flags + ['--pid', pid], capture_output=True, text=True, timeout=60)
            out.write(f'=== py-spy {flags} {line[:160]}\n{r.stdout}{r.stderr}\n')
            if r.returncode == 0:
                break
    out.write(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
    out.close()
    say('HANG_DUMP', str(d / 'hang_dump.txt'))


def al_ab(url, logp):
    pin = Path(os.environ['SGLANG_Q38_AB_PIN_FILE'])
    for pos, k in enumerate(AL_SEQ):
        pin.write_text(k)
        time.sleep(0.5)
        post(url + '/generate', {'input_ids': [100, 200, 300], 'sampling_params': {'temperature': 0, 'max_new_tokens': 32}})
        o0 = logp.stat().st_size
        work = [AL_PROMPTS[i % len(AL_PROMPTS)] for i in range(AL_N)]
        outs = []
        lock = threading.Lock()

        def worker():
            while True:
                with lock:
                    if not work:
                        return
                    q = work.pop()
                u = post(url + '/v1/chat/completions', {'model': SERVED, 'messages': [{'role': 'user', 'content': q}],
                                                       'temperature': 1.0, 'top_p': 0.95, 'top_k': 20,
                                                       'max_tokens': 2048}).get('usage', {})
                with lock:
                    outs.append(u.get('completion_tokens'))
        ths = [threading.Thread(target=worker) for _ in range(GATE_CONC[0])]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        time.sleep(1.5)
        a = al_of(logp, o0, logp.stat().st_size)
        say('AL_AB pos', pos, 'arm', k, a, 'tokens', sum(x or 0 for x in outs))
        record(kind='al_ab', pos=pos, arm=k, al=a, n=len(outs), tokens=sum(x or 0 for x in outs))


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
            if time.time() - t0 > float(os.environ.get('MB_BOOT_S', '1e9')):  # DRAFTK1: K3a hung with /health 503
                try:
                    hang_dump(proc, d)
                except Exception as e:  # the dump must not keep the server alive
                    say('HANG_DUMP_FAILED', repr(e))
                raise TimeoutError('boot > MB_BOOT_S')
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
        if AL_SEQ:
            al_ab(url, d / 'server.log')
        if GATE:
            if G1:
                Path(os.environ['SGLANG_Q38_AB_PIN_FILE']).write_text(GATE_ARM)
                time.sleep(0.5)
                post(url + '/generate', {'input_ids': [100, 200, 300], 'sampling_params': {'temperature': 0, 'max_new_tokens': 32}})
            record(kind='gate_start', arm_pin=GATE_ARM if G1 else None)
            gate(url, d, d / 'server.log')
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
