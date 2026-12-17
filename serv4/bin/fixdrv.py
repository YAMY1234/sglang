"""fixdrv.py --arm P|H|N --tag V [--port 8000] (SERV4 12-17): fixed-prompt driver for the hour-vs-bench remainder test and
the end-of-stream tail test. Runs as the terminal host-native srtctl service of renders s4{p,h,n}<i> (serv4/stage_s4rem.py),
so the job ends when it exits. Stdlib only. Same request form in every arm: streaming /v1/completions with token-id prompts
(tp4mb agentx pack, seed 35 offsets = the bench's first passes), T 1.0 / top-p 0.95 / top-k 20, ignore_eos, include_usage.
Phases: ready (/v1/models) -> smoke (8 tokens) -> warm (1 x 93k, OSL 256, untimed) -> step (REPS x 93k, OSL 2048, B1)
-> tail (8 blocks x 25 requests, 4096-token cached prompt, OSL 112, 50 ms gaps; blocks A B B A A B B A, where B pins the
Dynamo frontend's threads to CPUs next to the worker main process and A restores them; P arm: B is a no-op).
Server step comes from the worker log (serv4/bin/remread.py, TP0 Decode-batch lines inside the step window written here).
Writes OUT/{requests.jsonl, phases.json, diag.jsonl, DONE}; OUT = $Y/serv4/rem/runs/<tag>-<job>-<unix>, pointer
$Y/serv4/rem/latest-<tag>. Exit 0 ok, 4 not ready, 5 smoke failed, 6 a request failed twice."""
import argparse
import array
import json
import os
import random
import re
import socket
import sys
import time
import urllib.error
import urllib.request

Y = os.environ.get('S4_Y', '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis')  # S4_*: desktop mock test
PACK = os.environ.get('S4_PACK', Y + '/tools16/prompts/agentx-v1')
ap = argparse.ArgumentParser()
ap.add_argument('--arm', required=True, choices=['P', 'H', 'N'])
ap.add_argument('--tag', required=True)
ap.add_argument('--port', type=int, default=8000)
ap.add_argument('--reps', type=int, default=10)
ap.add_argument('--isl', type=int, default=93000)
ap.add_argument('--osl', type=int, default=2048)
ap.add_argument('--tail-blocks', default='ABBAABBA')
ap.add_argument('--tail-n', type=int, default=25)
ap.add_argument('--tail-isl', type=int, default=4096)
ap.add_argument('--tail-osl', type=int, default=112)
ap.add_argument('--ready-s', type=int, default=1800)
A = ap.parse_args()
URL = f'http://127.0.0.1:{A.port}'
OUT = f"{Y}/serv4/rem/runs/{A.tag}-{os.environ.get('SLURM_JOB_ID', 'nojob')}-{int(time.time())}"
os.makedirs(OUT, exist_ok=True)
with open(f'{Y}/serv4/rem/latest-{A.tag}.tmp', 'w') as fh:
    fh.write(OUT + '\n')
os.replace(f'{Y}/serv4/rem/latest-{A.tag}.tmp', f'{Y}/serv4/rem/latest-{A.tag}')
RQ = open(f'{OUT}/requests.jsonl', 'a')
DG = open(f'{OUT}/diag.jsonl', 'a')
PH = {'arm': A.arm, 'tag': A.tag, 'host': socket.gethostname(), 'job': os.environ.get('SLURM_JOB_ID'), 'args': vars(A)}


def say(*a):
    print(time.strftime('%H:%M:%S'), 'FIXDRV', *a, flush=True)


def dump_phases():
    with open(f'{OUT}/phases.json.tmp', 'w') as fh:
        json.dump(PH, fh, indent=1)
    os.replace(f'{OUT}/phases.json.tmp', f'{OUT}/phases.json')


# ---- prompts: the tp4mb agentx pack, same offsets as tp4mb's passes (arng = Random('agentx-35'))
meta = json.load(open(PACK + '.json'))
ids = array.array('I')
with open(PACK + '.u32', 'rb') as fh:
    ids.frombytes(fh.read())
assert len(ids) == meta['n']
PRE, SUF = meta['prefix'], meta['suffix']
ARNG = random.Random('agentx-35')


def agentx(isl, rng=ARNG):
    body = isl - len(PRE) - len(SUF)
    off = rng.randrange(0, len(ids) - body)
    return PRE + ids[off:off + body].tolist() + SUF


TAIL_PROMPT = PRE + ids[0:A.tail_isl - len(PRE) - len(SUF)].tolist() + SUF
MODEL = None
FORM = 'top'  # sampling fields top-level (sglang / Dynamo CommonExt); 'nvext' fallback if the frontend rejects them


def body_of(prompt, osl):
    samp = {'top_k': 20, 'ignore_eos': True}
    b = {'model': MODEL, 'prompt': prompt, 'max_tokens': osl, 'stream': True, 'temperature': 1.0, 'top_p': 0.95,
         'stream_options': {'include_usage': True}}
    if FORM == 'top':
        b.update(samp)
    else:
        b['nvext'] = samp
    return b


def stream(prompt, osl, kind, extra=None, timeout=900):
    """One streaming completion; client timestamps of every event that matters for ITL and the tail."""
    req = urllib.request.Request(URL + '/v1/completions', data=json.dumps(body_of(prompt, osl)).encode(),
                                 headers={'Content-Type': 'application/json'}, method='POST')
    r = {'kind': kind, 'isl': len(prompt), 'osl_req': osl, 't0': time.time()}
    r.update(extra or {})
    n_content = 0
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
                continue
            d = json.loads(pl)
            ch = d.get('choices') or []
            if ch:
                c = ch[0]
                if c.get('text'):
                    n_content += 1
                    r.setdefault('t_first', now)
                    r['t_last'] = now
                if c.get('finish_reason'):
                    r['t_fin'] = now
                    r['finish'] = c['finish_reason']
            if d.get('usage'):
                r['t_usage'] = now
                r['osl'] = d['usage'].get('completion_tokens')
    r['t_eof'] = time.time()
    r['n_content'] = n_content
    if r.get('t_first') and r.get('osl'):
        r['itl_ms'] = round(1000 * (r['t_last'] - r['t_first']) / max(r['osl'] - 1, 1), 4)
        r['tail_ms'] = round(1000 * (r['t_eof'] - r['t_last']), 4)  # aiperf end - last content
        r['ttft_s'] = round(r['t_first'] - r['t0'], 4)
    RQ.write(json.dumps(r) + '\n')
    RQ.flush()
    return r


def stream2(prompt, osl, kind, extra=None):
    for k in range(2):
        try:
            return stream(prompt, osl, kind, extra)
        except (urllib.error.URLError, OSError, ValueError) as e:
            say('REQ-ERR', kind, k, repr(e)[:300])
            time.sleep(2)
    say('REQ-FAILED twice', kind)
    PH['error'] = f'request failed: {kind}'
    dump_phases()
    sys.exit(6)


# ---- process diagnostics and the frontend pin (own processes only; affinity is restored after every B block)
def procs():
    me, out = os.getuid(), {}
    for p in os.listdir('/proc'):
        if not p.isdigit():
            continue
        try:
            if os.stat(f'/proc/{p}').st_uid != me:
                continue
            av = open(f'/proc/{p}/cmdline', 'rb').read().decode(errors='replace').split('\0')
            comm = open(f'/proc/{p}/comm').read().strip()
        except OSError:
            continue
        mod = av[av.index('-m') + 1] if 'python' in os.path.basename(av[0]) and '-m' in av[:-1] else ''
        role = None  # python -m <module> only: srun / bash wrappers carry the module name in their argv too
        if mod == 'dynamo.frontend':
            role = 'frontend'
        elif mod in ('dynamo.sglang', 'sglang.launch_server'):
            role = 'worker'
        elif comm.startswith('sglang::') or av[0].startswith('sglang::'):
            role = comm
        if role:
            out.setdefault(role, []).append(int(p))
    return out


def cpu_node():
    m = {}
    for d in os.listdir('/sys/devices/system/node'):
        if re.fullmatch(r'node\d+', d):
            for c in expand(open(f'/sys/devices/system/node/{d}/cpulist').read()):
                m[c] = int(d[4:])
    return m


def expand(s):
    out = []
    for part in s.strip().split(','):
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def threads(pid):
    out = []
    try:
        for t in os.listdir(f'/proc/{pid}/task'):
            try:
                st = open(f'/proc/{pid}/task/{t}/stat').read()
                f = st[st.rindex(')') + 2:].split()
                out.append((int(t), int(f[36]), f[0]))  # tid, processor (field 39), state
            except (OSError, ValueError, IndexError):
                pass
    except OSError:
        pass
    return out


def allowed(pid):
    try:
        for ln in open(f'/proc/{pid}/status'):
            if ln.startswith('Cpus_allowed_list'):
                return ln.split(':', 1)[1].strip()
    except OSError:
        return None


def diag(when):
    nm, ps = cpu_node(), procs()
    d = {'when': when, 't': time.time(), 'roles': {}}
    for role, pids in ps.items():
        for pid in pids:
            th = threads(pid)
            byn = {}
            for _, cpu, _ in th:
                byn[nm.get(cpu, -1)] = byn.get(nm.get(cpu, -1), 0) + 1
            run = sorted({cpu for _, cpu, s in th if s == 'R'})
            d['roles'].setdefault(role, []).append({'pid': pid, 'threads': len(th), 'by_node': byn, 'running_cpus': run,
                                                    'main_cpu': next((c for t, c, _ in th if t == pid), None),
                                                    'allowed': allowed(pid)})
    DG.write(json.dumps(d) + '\n')
    DG.flush()
    return d, ps, nm


def host_diag():
    def rd(p):
        try:
            return open(p).read().strip()
        except OSError:
            return None
    st = []
    base = '/sys/devices/system/cpu/cpu0/cpuidle'
    if os.path.isdir(base):
        for s in sorted(os.listdir(base)):
            st.append({'state': s, 'name': rd(f'{base}/{s}/name'), 'disable': rd(f'{base}/{s}/disable'),
                       'latency': rd(f'{base}/{s}/latency')})
    nodes = {d: rd(f'/sys/devices/system/node/{d}/cpulist') for d in sorted(os.listdir('/sys/devices/system/node'))
             if re.fullmatch(r'node\d+', d)}
    return {'cmdline': rd('/proc/cmdline'), 'governor': rd('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'),
            'cpuidle': st, 'nodes': nodes, 'nproc': os.cpu_count(), 'uname': ' '.join(os.uname()),
            'self_allowed': allowed(os.getpid())}


SAVED = {}


def pin_frontend(ps, nm):
    """B: pin every frontend thread to free CPUs on the worker main process's NUMA node (not under a scheduler thread
    or its SMT sibling). Returns the CPU list used, or a reason string."""
    fe = ps.get('frontend') or []
    wk = ps.get('worker') or []
    if not fe or not wk:
        return 'no-frontend' if not fe else 'no-worker'
    wth = threads(wk[0])
    nodes = [nm.get(c, -1) for _, c, _ in wth]
    tnode = max(set(nodes), key=nodes.count)
    busy = set()
    for role, pids in ps.items():
        if role.startswith('sglang::'):
            for pid in pids:
                for _, c, s in threads(pid):
                    busy.add(c)
    sib = set()
    for c in busy:
        try:
            sib.update(expand(open(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read()))
        except OSError:
            pass
    fa = set(expand(allowed(fe[0]) or ''))
    cand = sorted(c for c, n in nm.items() if n == tnode and c not in busy and c not in sib and c in fa)[:16]
    if not cand:
        return f'no-free-cpu node{tnode}'
    for pid in fe:
        for tid, _, _ in threads(pid):
            try:
                SAVED.setdefault(tid, os.sched_getaffinity(tid))
                os.sched_setaffinity(tid, cand)
            except OSError:
                pass
    return {'node': tnode, 'cpus': cand, 'busy_sched_cpus': sorted(busy)}


def unpin():
    n = 0
    for tid, cpus in list(SAVED.items()):
        try:
            os.sched_setaffinity(tid, cpus)
            n += 1
        except OSError:
            pass
    return n


# ---- run
PH['host_diag'] = host_diag()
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
diag('ready')
stream2(agentx(A.isl, random.Random('warm')), 256, 'warm')
PH['t_step0'] = time.time()
for i in range(A.reps):
    r = stream2(agentx(A.isl), A.osl, 'step', {'rep': i})
    say('STEP', i, r.get('itl_ms'), r.get('tail_ms'), r.get('osl'))
PH['t_step1'] = time.time()
dump_phases()
d, ps, nm = diag('after-step')
PH['tail_blocks'] = []
for bi, mode in enumerate(A.tail_blocks):
    if mode == 'B':
        res = pin_frontend(procs(), nm) if A.arm != 'P' else 'P-arm-noop'
    else:
        res = {'restored': unpin()}
    tb0 = time.time()
    if bi == 2:
        diag('tail-B-block')
    for j in range(A.tail_n):
        stream2(TAIL_PROMPT, A.tail_osl, 'tail', {'block': bi, 'mode': mode})
        time.sleep(0.05)
    PH['tail_blocks'].append({'block': bi, 'mode': mode, 'pin': res, 't0': tb0, 't1': time.time()})
    dump_phases()
PH['unpinned_end'] = unpin()
diag('end')
PH['t_end'] = time.time()
dump_phases()
open(f'{OUT}/DONE', 'w').write('ok\n')
say('done', OUT)
