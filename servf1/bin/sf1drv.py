"""sf1drv.py --arm X|Y --tag V [--port 8000] (SERVF1 12-17): end-of-stream tail driver for the Dynamo stream-end fix
A/B (servf1/README.md). Terminal host-native srtctl service of renders sf1{x,y}<i> (servf1/stage_sf1.py), so the job
ends when it exits. Stdlib only; derived from serv4/bin/fixdrv.py (same request form: streaming /v1/completions,
token-id prompts from the tp4mb agentx pack, ignore_eos, include_usage), without the step phase and without pinning.
Phases: ready -> smoke (8 tokens) -> warm (3 x tail prompt, untimed) -> greedy (4 prompts, T 0, OSL 112: text hash per
prompt, for token equality across arms) -> tail (BLOCKS x N requests, 4096-token cached prompt, OSL 112, T 1.0 /
top-p 0.95 / top-k 20, 50 ms gaps). Every request records client times of the last content chunk, the finish chunk,
the usage chunk, [DONE] and end of stream, its usage, the order of events and an x-request-id (OTel join).
Writes OUT/{requests.jsonl, phases.json, DONE}; OUT = $Y/servf1/ab/runs/<tag>-<job>-<unix>, pointer
$Y/servf1/ab/latest-<tag>. Exit 0 ok, 4 not ready, 5 smoke failed, 6 a request failed twice."""
import argparse
import array
import hashlib
import json
import os
import random
import socket
import sys
import time
import urllib.error
import urllib.request

Y = os.environ.get('SF1_Y', '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis')  # SF1_*: desktop mock
PACK = os.environ.get('SF1_PACK', Y + '/tools16/prompts/agentx-v1')
ap = argparse.ArgumentParser()
ap.add_argument('--arm', required=True, choices=['X', 'Y'])  # X: fix off, Y: DYN_ENABLE_STREAM_END_ON_FINISH=1
ap.add_argument('--tag', required=True)
ap.add_argument('--port', type=int, default=8000)
ap.add_argument('--blocks', type=int, default=16)
ap.add_argument('--n', type=int, default=25)
ap.add_argument('--isl', type=int, default=4096)
ap.add_argument('--osl', type=int, default=112)
ap.add_argument('--greedy', type=int, default=4)
ap.add_argument('--ready-s', type=int, default=1800)
A = ap.parse_args()
URL = f'http://127.0.0.1:{A.port}'
OUT = f"{Y}/servf1/ab/runs/{A.tag}-{os.environ.get('SLURM_JOB_ID', 'nojob')}-{int(time.time())}"
os.makedirs(OUT, exist_ok=True)
with open(f'{Y}/servf1/ab/latest-{A.tag}.tmp', 'w') as fh:
    fh.write(OUT + '\n')
os.replace(f'{Y}/servf1/ab/latest-{A.tag}.tmp', f'{Y}/servf1/ab/latest-{A.tag}')
RQ = open(f'{OUT}/requests.jsonl', 'a')
PH = {'arm': A.arm, 'tag': A.tag, 'host': socket.gethostname(), 'job': os.environ.get('SLURM_JOB_ID'), 'args': vars(A)}


def say(*a):
    print(time.strftime('%H:%M:%S'), 'SF1DRV', *a, flush=True)


def dump_phases():
    with open(f'{OUT}/phases.json.tmp', 'w') as fh:
        json.dump(PH, fh, indent=1)
    os.replace(f'{OUT}/phases.json.tmp', f'{OUT}/phases.json')


meta = json.load(open(PACK + '.json'))
ids = array.array('I')
with open(PACK + '.u32', 'rb') as fh:
    ids.frombytes(fh.read())
assert len(ids) == meta['n']
PRE, SUF = meta['prefix'], meta['suffix']
TAIL_PROMPT = PRE + ids[0:A.isl - len(PRE) - len(SUF)].tolist() + SUF
GREEDY = [PRE + ids[o:o + 1024 - len(PRE) - len(SUF)].tolist() + SUF
          for o in random.Random('sf1-greedy').sample(range(0, len(ids) - 1024), A.greedy)]
MODEL = None
FORM = 'top'  # sampling fields top-level (sglang / Dynamo CommonExt); 'nvext' fallback if the frontend rejects them


def body_of(prompt, osl, greedy):
    samp = {'top_k': 1 if greedy else 20, 'ignore_eos': True}
    b = {'model': MODEL, 'prompt': prompt, 'max_tokens': osl, 'stream': True,
         'temperature': 0.0 if greedy else 1.0, 'top_p': 1.0 if greedy else 0.95,
         'stream_options': {'include_usage': True}}
    if FORM == 'top':
        b.update(samp)
    else:
        b['nvext'] = samp
    return b


def stream(prompt, osl, kind, extra=None, greedy=False, timeout=900):
    """One streaming completion: client times of every event that bounds the tail, usage, event order."""
    rid = f'sf1-{A.tag}-{kind}-{int(time.time() * 1e6)}'
    req = urllib.request.Request(URL + '/v1/completions', data=json.dumps(body_of(prompt, osl, greedy)).encode(),
                                 headers={'Content-Type': 'application/json', 'x-request-id': rid}, method='POST')
    r = {'kind': kind, 'rid': rid, 'isl': len(prompt), 'osl_req': osl, 't0': time.time(), 'order': ''}
    r.update(extra or {})
    n_content, text, n_usage, n_done, n_fin = 0, [], 0, 0, 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        r['t_hdr'] = time.time()
        for raw in resp:
            now = time.time()
            line = raw.decode(errors='replace').strip()
            if not line.startswith('data:'):
                continue
            pl = line[5:].strip()
            if pl == '[DONE]':
                r['t_done'] = now
                n_done += 1
                r['order'] += 'D'
                continue
            d = json.loads(pl)
            ch = d.get('choices') or []
            if ch:
                c = ch[0]
                if c.get('text'):
                    n_content += 1
                    text.append(c['text'])
                    r.setdefault('t_first', now)
                    r['t_last'] = now
                    r['order'] += 'c'
                if c.get('finish_reason'):
                    r['t_fin'] = now
                    r['finish'] = c['finish_reason']
                    n_fin += 1
                    r['order'] += 'F'
            if d.get('usage'):
                u = d['usage']
                r['t_usage'] = now
                r['osl'] = u.get('completion_tokens')
                r['prompt_tokens'] = u.get('prompt_tokens')
                r['cached'] = (u.get('prompt_tokens_details') or {}).get('cached_tokens')
                n_usage += 1
                r['order'] += 'U'
    r['t_eof'] = time.time()
    r['n_content'], r['n_usage'], r['n_done'], r['n_fin'] = n_content, n_usage, n_done, n_fin
    r['text_sha'] = hashlib.sha256(''.join(text).encode()).hexdigest()[:16]
    r['order'] = r['order'][-8:]  # c content, F finish, U usage, D [DONE]: the last events only
    if r.get('t_first') and r.get('osl'):
        r['itl_ms'] = round(1000 * (r['t_last'] - r['t_first']) / max(r['osl'] - 1, 1), 4)
        r['tail_ms'] = round(1000 * (r['t_eof'] - r['t_last']), 4)  # aiperf end - last content
        r['done_ms'] = round(1000 * (r['t_done'] - r['t_last']), 4) if r.get('t_done') else None
        r['ttft_s'] = round(r['t_first'] - r['t0'], 4)
    bad = []
    if r.get('osl') != osl:
        bad.append(f"completion_tokens {r.get('osl')} != {osl}")
    if r.get('prompt_tokens') != len(prompt):
        bad.append(f"prompt_tokens {r.get('prompt_tokens')} != {len(prompt)}")
    if r.get('finish') != 'length':
        bad.append(f"finish {r.get('finish')}")
    if (n_usage, n_done, n_fin) != (1, 1, 1):
        bad.append(f'usage/done/finish counts {n_usage}/{n_done}/{n_fin}')
    if not r['order'].endswith('FUD'):
        bad.append(f"order {r['order'][-6:]}")
    r['bad'] = bad
    RQ.write(json.dumps(r) + '\n')
    RQ.flush()
    return r


def stream2(prompt, osl, kind, extra=None, greedy=False):
    for k in range(2):
        try:
            return stream(prompt, osl, kind, extra, greedy)
        except (urllib.error.URLError, OSError, ValueError) as e:
            say('REQ-ERR', kind, k, repr(e)[:300])
            time.sleep(2)
    say('REQ-FAILED twice', kind)
    PH['error'] = f'request failed: {kind}'
    dump_phases()
    sys.exit(6)


PH['t_start'] = time.time()
dump_phases()
say('start', A.arm, A.tag, OUT)
t_end = time.time() + A.ready_s
while True:
    try:
        with urllib.request.urlopen(URL + '/v1/models', timeout=10) as r:
            dd = json.loads(r.read())
            if dd.get('data'):
                MODEL = dd['data'][0]['id']
                break
    except (urllib.error.URLError, OSError, ValueError):
        pass
    if time.time() > t_end:
        PH['error'] = 'not ready'
        dump_phases()
        sys.exit(4)
    time.sleep(3)
PH['t_ready'] = time.time()
PH['model'] = MODEL
say('ready', MODEL, round(PH['t_ready'] - PH['t_start'], 1), 's')
ok = False
for form in ('top', 'nvext'):
    FORM = form
    for k in range(3):
        try:
            r = stream(PRE + list(range(1000, 1064)) + SUF, 8, 'smoke', {'form': form})
            if r.get('osl') == 8:
                ok = True
                break
            say('SMOKE osl', r.get('osl'), form)
        except urllib.error.HTTPError as e:
            say('SMOKE http', e.code, e.read()[:300], form)
            break
        except (urllib.error.URLError, OSError, ValueError) as e:
            say('SMOKE err', repr(e)[:200], form)
            time.sleep(5)
    if ok:
        break
if not ok:
    PH['error'] = 'smoke failed'
    dump_phases()
    sys.exit(5)
PH['form'] = FORM
for i in range(3):
    stream2(TAIL_PROMPT, A.osl, 'warm', {'rep': i})
PH['greedy'] = []
for i, p in enumerate(GREEDY):
    r = stream2(p, A.osl, 'greedy', {'rep': i}, greedy=True)
    PH['greedy'].append(r['text_sha'])
    say('GREEDY', i, r['text_sha'], r.get('tail_ms'), r['bad'])
PH['t_tail0'] = time.time()
dump_phases()
for bi in range(A.blocks):
    tails = []
    for j in range(A.n):
        r = stream2(TAIL_PROMPT, A.osl, 'tail', {'block': bi})
        tails.append(r.get('tail_ms') or 0.0)
        time.sleep(0.05)
    say('BLOCK', bi, 'tail_ms mean', round(sum(tails) / len(tails), 4), 'max', max(tails))
PH['t_end'] = time.time()
dump_phases()
open(f'{OUT}/DONE', 'w').write('ok\n')
say('done', OUT)
