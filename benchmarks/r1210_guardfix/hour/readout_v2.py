#!/usr/bin/env python3
"""Observe one native AgentX hour and read its original InferenceX aggregate.

v2 (r1210 guardfix 12-13; rbh2 pack/hour/readout.py 08c43741 stays): the start-time diff runs starttime_diff-v5.py
against the Hecate site reference the lead named for that class (hsuc3, starttime_diff-v4.py:37), and the worker-config
proof is worker_proof.prove(): dump values where the dump shows them, the pre-window node capture
(logs/count-guards/worker-env/<host>.json from worker_env_capture.py) for the settings the dump omits or redacts, and the
worker's launch command for redacted values only when no capture is bound. CLAIM_GPUS stays None until the lead rules.

Both modes read shared login-node files. Neither invokes Slurm or contacts a
server. The native client owns warm-up, profiling, drain and result publication.
"""
import argparse
from collections import Counter
import datetime as dt
import hashlib
import gzip
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from types import SimpleNamespace
import yaml
from zoneinfo import ZoneInfo
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import official_hour_guard as historical
import s21_readonly as s21
import worker_proof
from transport import RELEVANT, transport_kind
from turns import open_export, summarize

X = Path('/lustre/fsw/coreai_comparch_inferencex/yangminl/aria-op')
DEPLOY = X / 'r1210/rb9'
ATRIUM = '3bed2d0ef84a6713b124cfad2dafa20759448169'
PATCH = '83cdf1869f8a6be2855ae182dfcae79391cfdb70ba9b33354a08ec66488012ac'
OLD_ATRIUM = '3e0e47d93cc1901f6f1c3459121e385463bf8840'
OLD_PATCH = 'ce2507482c8b1f6345e6dafa39d272fc97e59fdd923c6a88c64bf056c151983a'
OLD_ATRIUM_MANIFEST = 'a36d95b9ff6112e7b0b22f5f8e63f78e861eb148461bfe16ea58b1cbf93bd43a'
COLLECTOR = '95b4ac51d51ec9d82360f7ad2889dcde0991a268550104a33244efdf24acd8f0'
REQUESTS = {'rhea': '1213T231240-3f7026', 'hecate': '1214T000232-5dece1'}
PT = ZoneInfo('America/Los_Angeles')
START = re.compile(r'^\s*(\d\d:\d\d:\d\d\.\d+)\s+NOTICE\s+Phase profiling \(profiling\) started.*target: ([\d,.]+)s duration', re.M)
WARM_START = re.compile(r'^\s*\d\d:\d\d:\d\d\.\d+\s+NOTICE\s+Phase warmup \(warmup\) started.*target: ([\d,]+) requests', re.M)
WARM_END = re.compile(r'^\s*\d\d:\d\d:\d\d\.\d+\s+NOTICE\s+Phase warmup \(warmup\) complete[^\n]+', re.M)
COUNTERS = re.compile(r'\b(completed|cancelled|errors)=([\d,]+)')
REFERENCE = {
    'rhea': ('kimi31pro-rhea-atrium-port/c960-atr-a5bk3np9hfcs-c960-iter21r', '224291.10'),
    'hecate': ('kimi31pro-hecate-atrium-port/c900-atr-a5bk3n-c900-hsuc3', '1408562.138'),
}
COMPARATOR = 'starttime_diff-v5.py'
CLAIM_GPUS = None  # lead ruling: e.g. '0,1,2,3' classes the gpool claim's CUDA_VISIBLE_DEVICES binding (v5 C1)


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def contract(run):
    plan = read(run/'site.json')
    arm, duration = plan['arm'], plan['duration']
    if arm not in ('A','B') or duration not in (1200,3600):
        raise ValueError('Expected arm A or B and a 1200- or 3600-second window')
    lane = 10 if arm=='A' and duration==3600 else 1
    # The launcher recorded an early c960-based estimate for mandatory primers.
    # The native deterministic seed-42 trace at 1024 lanes expands to 1,099.
    warm = 1099 + 1024*lane
    if (plan['warmup_requests_per_lane'] != lane or
            json.loads((run/'config.yaml').read_text())['benchmark']['env']['CONC'] != '1024'):
        raise ValueError('Native per-lane warm-up policy or client concurrency differs')
    return arm, duration, lane, warm


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.part')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    with path.open('rb') as source:
        h = hashlib.sha256()
        for block in iter(lambda: source.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def proof(logs, name, ok, evidence):
    atomic(logs/'count-guards'/(name+'.json'),
           dict(logs=str(logs), status='PASS' if ok else 'NOT_COUNTED', evidence=evidence))


def artifact(logs, name):
    parent = logs/'agentic/aiperf_artifacts'
    paths = [path for folder in (parent, *sorted(parent.glob('*/'))) for path in
             (folder/name, folder/(name+'.gz')) if path.is_file()]
    if len(paths) != 1:
        raise ValueError(f'Expected one {name} in native client artifacts, found {paths}')
    return paths[0]


def official(aggregate):
    rate = aggregate['request_metrics']['throughput']
    total, y = rate['total']['tokens_per_second'], rate['per_gpu']['total_tput_tps']
    duration = rate['duration_seconds']
    p90 = aggregate['request_metrics']['latency']['ttft']['p90']
    numbers = (duration, total, y, p90)
    if not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in numbers):
        raise ValueError('Invalid numbers in the original InferenceX aggregate')
    if not (aggregate['conc'] == 1024 and aggregate['num_gpus'] == 32 and
            aggregate['num_prefill_gpu'] == aggregate['num_decode_gpu'] == 16 and
            aggregate['num_requests_successful'] > 0 and duration > 0 and total > 0):
        raise ValueError('Official aggregate has wrong serving shape or no completed requests')
    if abs(total/32 - y) > .000011:
        raise ValueError('Aggregate per-GPU throughput disagrees with its total/32')
    return dict(total_tok_s_gpu=y, total_tok_s=total, observed_duration_s=duration,
                ttft_p90_s=p90, serving_gpus=32, successful=aggregate['num_requests_successful'],
                accounting=aggregate['request_accounting'])


def client_flags(text):
    # The native pinned benchmark_lib.sh prints the exact replay invocation.
    # Compare every flag, including empty switches and multi-endpoint arguments.
    invocations = set()
    for line in text.splitlines():
        if re.match(r"^\+ echo '\S*/aiperf profile ",line):
            invocations.add(shlex.split(line)[-1])
    if len(invocations)!=1:
        raise ValueError(f'Expected one distinct native replay command, saw {len(invocations)}')
    words = shlex.split(invocations.pop())
    if len(words)<3 or Path(words[0]).name!='aiperf' or words[1]!='profile':
        raise ValueError('Malformed native aiperf replay command')
    flags = {}
    key = None
    for word in words[2:]:
        if word.startswith('--'):
            if word in flags:
                raise ValueError('Repeated native replay flag '+word)
            key = word
            flags[key] = []
        elif key:
            flags[key].append(word)
        else:
            raise ValueError('Unexpected positional replay argument')
    return flags


def match_reference_cli(bench, duration, lane):
    ref=json.loads(gzip.decompress((HERE/'s21r-reference.json.gz').read_bytes()))
    want, got = client_flags(ref['output/logs/benchmark.out']), client_flags(bench)
    differences={}
    for key in sorted(set(want)|set(got)):
        before, after = want.get(key), got.get(key)
        if before==after:
            continue
        if key=='--concurrency' and before==['960'] and after==['1024']:
            continue
        if key=='--warmup-requests-per-lane' and before==['10'] and after==[str(lane)]:
            continue
        if key=='--benchmark-duration' and before==['3600'] and after==[str(duration)]:
            continue
        if key in ('--url','--server-metrics') and before and after and len(before)==len(after):
            def shape(url):
                p=urlsplit(url)
                return p.scheme,p.path,p.query,p.fragment,bool(p.hostname),p.port is not None
            if list(map(shape,before))==list(map(shape,after)):
                continue
        if key=='--output-artifact-dir' and before and after and len(after)==1 and after[0].endswith('/agentic/aiperf_artifacts'):
            continue
        differences[key]={'reference':before,'observed':after}
    return differences


def client_epoch(clock, anchor):
    # On Rubin client output uses Pacific time. Also support an explicitly
    # UTC-formatted image. A timestamp further than 90 s from observed first
    # profiling traffic is never used as a surrogate client T0.
    tod = dt.time.fromisoformat(clock)
    candidates = []
    for zone in (PT, dt.timezone.utc):
        day = dt.datetime.fromtimestamp(anchor, zone).date()
        for offset in (-1, 0, 1):
            value = dt.datetime.combine(day+dt.timedelta(days=offset), tod, zone)
            candidates.append(value)
    marker = min(candidates, key=lambda value: abs(value.timestamp()-anchor))
    if abs(marker.timestamp() - anchor) > 90:
        raise ValueError(f'Client clock {clock} could not be bound to first profiling traffic near {anchor}')
    return marker


def client_anchor(profile):
    # Records finish out of order. Use the earliest profiling *start* among the
    # first completed records for the date/zone; only the client NOTICE gives T0.
    anchors = []
    with open_export(profile) as source:
        for raw in source:
            m = json.loads(raw)['metadata']
            if m.get('benchmark_phase') == 'profiling' and m.get('request_start_ns'):
                anchors.append(m['request_start_ns']/1e9)
                if len(anchors) == 128:
                    break
    if not anchors:
        raise ValueError('No profiling records with a start timestamp')
    return min(anchors)


def input_files(run, logs):
    arm, _, _, _ = contract(run)
    paths = [run/k for k in ('point.env', 'recipe.yaml', 'config.yaml', 'site.json', 'grant.json')]
    paths.extend((logs.parent/'config.yaml', logs.parent/'recipe.lock.yaml'))
    paths.extend(sorted(logs.glob('*_config.json')))
    paths.extend(sorted(logs.glob('fingerprint*.json')))
    paths.extend([HERE/'collect_arm.py', Path(read(run/'site.json')['overlay_patch_path'])])
    if arm=='B':
        paths.append(logs/'rb9-preflight/boot.json')
    else:
        paths.extend([DEPLOY/'old/atrium.tree', run/'original-input.yaml'])
    return {str(p): digest(p) if p.is_file() else None for p in paths}


def diff_reference(run, logs, site, label):
    ref = logs/'count-guards/reference-S21R'
    values = json.loads(gzip.decompress((HERE/'s21r-reference.json.gz').read_bytes()))
    sources = read(HERE/'s21r-reference-sources.json')
    for name, raw in values.items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or name not in sources:
            raise ValueError('Invalid S21R reference file path')
        data = raw.encode()
        if hashlib.sha256(data).hexdigest() != sources[name]['extracted_sha256']:
            raise ValueError('S21R readout reference checksum mismatch for '+name)
        dest = ref/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.is_file():
            dest.write_bytes(data)
        if digest(dest) != sources[name]['extracted_sha256']:
            raise ValueError('Unmatched S21R comparison input '+str(dest))
    step_id = ''
    cmd = [sys.executable, '-I', '-B', str(HERE/COMPARATOR),
           '--ref-recipe', str(ref/'recipe.yaml'), str(logs.parent),
           str(ref/'output'/step_id), str(run/'recipe.yaml')]
    if site=='hecate':
        route, job = REFERENCE['hecate']
        site_ref = X/'runs'/route/'output'/job
        if (site_ref/'recipe.lock.yaml').is_file():
            cmd[4:4] = ['--site-ref',str(site_ref)]
    if CLAIM_GPUS:
        cmd[4:4] = ['--claim-gpus', CLAIM_GPUS]
    env = dict(os.environ)
    env.pop('STARTDIFF_NO_CLIENT', None)
    result = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True)
    # Raw host environments may contain credentials. Retain the raw read's hash,
    # its verdict, and field names without copying environment values.
    lines = result.stdout.decode(errors='replace').splitlines()
    verdicts = [line for line in lines if line.startswith('STARTDIFF ')]
    report = dict(site=site, reference=str(ref/'output'/step_id), argv=cmd,
        status='PASS' if result.returncode == 0 and verdicts == ['STARTDIFF CLEAN'] else 'REVIEW',
        rc=result.returncode, verdicts=verdicts, stdout_sha256=hashlib.sha256(result.stdout).hexdigest(),
        stderr_sha256=hashlib.sha256(result.stderr).hexdigest(),
        sections=[line for line in lines if ' field' in line and '|' not in line][:200],
        other_fields=[line.split('|')[:2] for line in lines if ' | ' in line][:500])
    atomic(logs/'count-guards'/(label+'-comparison.json'), report)
    return report


def watch(run, site):
    # The controller publishes the actual JOB.STEP in iteration.json. Only this
    # grant's log directory is observed, including during warm-up.
    while True:
        try:
            iteration = read(run/'iteration.json')
            step = str(iteration['job_id'])
            if re.fullmatch(r'\d+\.\d+', step):
                break
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(1)
    logs = run/'output'/step/'logs'
    guard = logs/'count-guards'
    captured = False
    started = False
    def observe(now, bench):
        nonlocal captured, started
        marker = START.search(bench)
        if marker and not started:
            when = client_epoch(marker[1], now)
            atomic(guard/'client-start.json', dict(epoch=when.timestamp(), clock=marker[1],
                seen_epoch=now, log=str(logs/'benchmark.out'), utc_offset_s=when.utcoffset().total_seconds()))
            started = True
        if captured or started or not bench or len(list(logs.glob('*_config.json'))) != 8:
            return
        # A printed actual aiperf argv is evidence the executable was resolved.
        # Look at the whole small startup log once earlier chatter leaves its tail.
        if 'aiperf profile ' not in bench and 'Phase warmup' not in bench:
            return
        source = logs/'benchmark.out'
        all_lines = source.read_text(errors='replace')
        if START.search(all_lines) or not ('aiperf profile ' in all_lines and '--random-seed 42' in all_lines):
            return
        files = input_files(run, logs)
        checks = [m.group() for m in re.finditer(r'--(?:benchmark-duration|concurrency|random-seed|warmup-requests-per-lane) [\d.]+', all_lines)]
        record = dict(epoch=now, files=files, flags=sorted(set(checks)), step=step,
            config_files=len(list(logs.glob('*_config.json'))), source=str(source))
        atomic(guard/'pre-t0.json', record)
        captured = True
        diff_reference(run, logs, site, 'pre-t0')
    return historical.watch(SimpleNamespace(logs=logs, output=guard/'guard-live.jsonl',
                                             duration=contract(run)[1], interval=40, observe=observe))


def source_proofs(run, logs, site, t0):
    guard = logs/'count-guards'
    pre = read(guard/'pre-t0.json') if (guard/'pre-t0.json').is_file() else {}
    current = input_files(run, logs)
    initial = pre.get('files', {})
    changed = [p for p, value in current.items() if not value or value != initial.get(p)]
    pre_comp = read(guard/'pre-t0-comparison.json') if (guard/'pre-t0-comparison.json').is_file() else {}
    final_comp = diff_reference(run, logs, site, 'final')
    comparison_ok = (pre.get('epoch', float('inf')) < t0 and initial and not changed
                     and pre_comp.get('status') == final_comp.get('status') == 'PASS')
    proof(logs, 'starttime-diff', comparison_ok,
          dict(pre_t0_epoch=pre.get('epoch'), t0=t0, changed=changed,
               before=pre_comp.get('status'), after=final_comp['status'],
               pre_t0= str(guard/'pre-t0.json'), after_files=current))
    grant = read(run/'grant.json')
    plan = read(run/'site.json')
    arm, duration, lane, warm = contract(run)
    step = str(read(run/'iteration.json')['job_id'])
    nodes = grant.get('nodes', [])
    expected = {str(HERE/'collect_arm.py'): COLLECTOR}
    if arm=='A':
        identity = read(HERE.parent/'old/reference/identity.json')
        tree = X/'atrium-port-1201/rt/atrium-posters'
        patch = DEPLOY/'old/overlay.patch'
        manifest = DEPLOY/'old/atrium.tree'
        expected.update({str(manifest):OLD_ATRIUM_MANIFEST, str(patch):OLD_PATCH,
                         str(run/'original-input.yaml'):identity['input.yaml']['sha256']})
        # The original poster port is an exported source directory without a
        # .git checkout. Bind every deployed blob to the canonical git ls-tree.
        head = None
        if manifest.is_file() and digest(manifest)==OLD_ATRIUM_MANIFEST:
            verified = 0
            for record in manifest.read_bytes().split(b'\0'):
                if not record:
                    continue
                info, filename = record.split(b'\t',1)
                mode, kind, oid = info.split()
                path = tree/os.fsdecode(filename)
                data = os.fsencode(os.readlink(path)) if mode==b'120000' else path.read_bytes()
                blob = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
                verified += int(kind==b'blob' and blob.encode()==oid)
            if verified==86:
                head = OLD_ATRIUM
        source_identity = (head==OLD_ATRIUM and plan['sglang_commit']==identity['sglang_commit'] and
            plan['source_recipe_sha256']==identity['input.yaml']['sha256'] and
            plan['source_render_sha256']==identity['recipe.yaml']['sha256'])
    else:
        tree = DEPLOY/'artifacts'/ATRIUM/'tree'
        patch = DEPLOY/'staging/overlay.patch'
        expected[str(patch)] = PATCH
        git = subprocess.run(['git','-C',str(tree),'rev-parse','HEAD'],text=True,
                             stdin=subprocess.DEVNULL,capture_output=True)
        head = git.stdout.strip() if git.returncode==0 else None
        source_identity = (head==ATRIUM and plan['sglang_commit']=='fa40c7fd7f1d28f5c09f55f44701db6f53eae0d7'
            and plan['source_recipe_sha256']==read(HERE.parent/'render/reference/source-sha256.json')['recipe.yaml'])
    flags = {f'--benchmark-duration {duration}', '--concurrency 1024', '--random-seed 42', f'--warmup-requests-per-lane {lane}'}
    source_ok = all(initial.get(path) == checksum == current.get(path) for path, checksum in expected.items())
    source_ok = (source_ok and source_identity and plan['atrium_tree_path']==str(tree)
                 and plan['overlay_patch_path']==str(patch) and plan['atrium_commit']==head)
    valid_grant = (grant.get('scored') is True and grant.get('request_id') == REQUESTS[site] and
                   grant.get('site') == site and str(grant.get('job')) == step.split('.')[0]
                   and str(grant.get('id')) == '7f10d672' and len(set(nodes)) == 9
                   and grant.get('arm') == arm and grant.get('duration') == duration)
    stable_user_files = all(current.get(str(run/k)) and current[str(run/k)] == initial.get(str(run/k))
                            for k in ('point.env','config.yaml','recipe.yaml','site.json','grant.json'))
    lineage = bool(source_ok and valid_grant and stable_user_files and flags <= set(pre.get('flags', ())))
    proof(logs, 'lineage', lineage, dict(grant=str(run/'grant.json'), step=step, request=grant.get('request_id'),
          valid_scored_grant=valid_grant, pre_t0_flags=pre.get('flags'), stable_recipe=stable_user_files,
          arm=arm, duration=duration, warmup=warm, source_commit=head, hash_requirements=expected,
          meta=str(guard/'pre-t0.json')))
    return lineage


def current_arm(run, logs, t0):
    site = read(run/'site.json')
    arm, _, _, _ = contract(run)
    grant = read(run/'grant.json')
    cfg = yaml.safe_load((logs.parent/'config.yaml').read_text())
    boot_file = logs/'rb9-preflight/boot.json'
    boot = read(boot_file) if boot_file.is_file() else {}
    roles = cfg['roles']
    look = site['lookahead']
    expected = {
        'prefill': {'ATRIUM_ROLE':'ctx', 'SGLANG_DISAGG_PREFILL_START_LOOKAHEAD':str(look),
            'ATRIUM_DSTORE_STAGE_SLOTS':'4', 'ATRIUM_DSTORE_STAGE_BUDGET':'3',
            'ATRIUM_SGL_P_DESTINATION_HOLD':'1', 'ATRIUM_SGL_P_RETAIN':'0',
            'ATRIUM_SGL_P_VOID_RECOMPUTE':'1', 'ATRIUM_DSTORE':'1'},
        'decode': {'ATRIUM_ROLE':'gen', 'SGLANG_KDA_SNAPSHOT_CAPACITY':'132',
            'ATRIUM_DSTORE_REST_EVICT':'1', 'ATRIUM_DSTORE_SELECTED_CUSTODY':'1','ATRIUM_DSTORE':'1'},
    }
    if arm=='A':
        common = {'SGLANG_SIMULATE_ACC_LEN':'3.681','SGLANG_SIMULATE_ACC_METHOD':'match-expected',
                  'SGLANG_SIMULATE_ACC_TOKEN_MODE':'real-draft-token','SGLANG_K31_BASISB_MXFP8':'1'}
        expected = {'decode':common, 'prefill': dict(common, ATRIUM_ROLE='ctx',
            SGLANG_K31_PREFILL_MOE_A4W4='1', SGLANG_HICACHE_COW_PER_LAYER='1', ATRIUM_SGL_P_HBM='1',
            ATRIUM_SGL_P_HBM_DEMOTE='1',ATRIUM_SGL_P_STORE='1',ATRIUM_SGL_NIC_POSTERS='4',
            ATRIUM_SGL_NIC_POST_SPLIT='count', SGLANG_PP_LAYER_PARTITION='12,12,12,12,12,12,12,9')}
    bad = []
    for role, fields in expected.items():
        env = roles[role]['env']
        if any(str(env.get(key)) != value for key,value in fields.items()):
            bad.append('step config ' + role)
    hosts = grant.get('nodes', [])
    observed = {}
    pairs = [(host, 'prefill' if i < 4 else 'decode') for i, host in enumerate(hosts[:8])]
    workers = worker_proof.prove(logs, pairs, expected, t0, capture_dir=logs/'count-guards'/'worker-env',
                                 launch_trace=run/'srun.jsonl')
    for host, role in pairs:
        path = logs/(host+'_config.json')
        if not path.exists():
            bad.append('missing ' + path.name)
            continue
        env = worker_proof.read_dump(path).get('environment', {})
        drift = [key for key, e in workers['hosts'][host]['entries'].items() if e['state'] != 'PROVEN']
        if str(env.get('SGLANG_WARMUP_FILL', '0')).lower() not in ('0','false',''):
            drift.append('SGLANG_WARMUP_FILL')
        if drift:
            bad.append([host, drift])
        observed[host] = {'role':role, 'config_file':str(path)}
    directory = [svc for svc in cfg['services'] if svc['name']=='atrium-directory']
    command = ' '.join(directory[0]['command']) if len(directory)==1 else ''
    service = all(x in command for x in ('--set dstore_write_at_finish=1','--gc-mode paced','--pick-lane-first'))
    drafts = [roles[r]['args'].get('speculative-draft-model-path') for r in expected]
    dflash = all(isinstance(d, str) and 'dflash2' in d.lower() for d in drafts) and all(
        roles[r]['args'].get('speculative-algorithm')=='DFLASH' for r in expected)
    landing = boot.get('landing', {})
    boot_ok = bool(boot and boot.get('status')=='PASS' and boot.get('claim')==grant.get('id')
            and str(boot.get('holder'))==str(grant.get('job')) and boot_file.stat().st_mtime < t0
            and len(boot.get('registration',{}))==32 and len(boot.get('prefill_idle',{}))==16
            and all(pair==[18,206] for pair in boot['prefill_idle'].values())
            and len(boot.get('decode_memory',{}))==16 and boot['directory']['gc']=='paced'
            and landing.get('landed',0)>0 and landing.get('failed')==0 and landing.get('cached',0)>0)
    if arm=='A':
        names={item['name'] for item in cfg['services']}
        service={'atrium-svc','atrium-arena-p0','atrium-arena-p1','atrium-arena-d0','atrium-arena-d1'} <= names
        arm_ok = look is None and service
    else:
        arm_ok = look in (4,8) and service and boot_ok
    return dict(status='PASS' if arm_ok and dflash and len(observed)==8 and not bad else 'FAIL',
        arm=arm, lookahead=look, service_mode_match=service, dflash2=dflash, draft_model_paths=drafts,
        preflight=str(boot_file), preflight_ok=boot_ok, landing=landing, worker_configs=observed, drift=bad,
        worker_proof=workers)


def engine_proofs(run, logs):
    # Same critical READ signatures as n9prep, plus the combo12e transport
    # signatures from ds-m67. Scan each physical worker/rank log independently.
    prefill = sorted(logs.glob('*_prefill_w*.out'))
    workers = prefill + sorted(logs.glob('*_decode_w*.out'))
    ranklogs = sorted((logs/'atrium').glob('rank-*.log'))
    totals = Counter()
    examples = {}
    n_tree, n_fence, on_site_packages, overlay_init = set(), set(), [], []
    backend_warnings = 0
    for path in workers + ranklogs:
        is_prefill = path in prefill
        worker = re.search(r'_prefill_w(\d+)', path.name) if is_prefill else None
        with path.open(errors='replace') as stream:
            for number, line in enumerate(stream, 1):
                fault = None
                if historical.FAULT.search(line):
                    fault = 'critical_read'
                if 'Disk quota exceeded' in line:
                    fault = 'edquot'
                if fault:
                    totals[fault] += 1
                    examples.setdefault(fault, f'{path}:{number}')
                if RELEVANT.search(line):
                    kind = transport_kind(line)
                    if kind in ('failed_post','failed_state'):
                        totals[kind] += 1
                        examples.setdefault(kind, f'{path}:{number}')
                if not is_prefill:
                    continue
                if s21.FENCE_BACKEND in line:
                    backend_warnings += 1
                if s21.FIX_INIT in line and path.name not in overlay_init:
                    overlay_init.append(path.name)
                if s21.FIX_SITEPKG in line and path.name not in on_site_packages:
                    on_site_packages.append(path.name)
                if s21.FIX_TREE in line or s21.FENCE_LINE in line:
                    rank = historical.RANK.search(line)
                    if rank:
                        key = (worker[1], int(rank[1]))
                        (n_tree if s21.FIX_TREE in line else n_fence).add(key)
    proof(logs, 'void-guard', len(workers)==8 and not totals['critical_read'],
        dict(worker_logs=list(map(str,workers)), rank_log_count=len(ranklogs),
             critical_lines=totals['critical_read'], examples=examples))
    plan = read(run/'site.json')
    tree = Path(plan['overlay_source_path'])
    patch_file = Path(plan['overlay_patch_path'])
    src = tree/'sglang/srt/disaggregation/prefill.py'
    matched = sum(line.startswith('def _send_before_checkpoint(') for line in src.read_text().splitlines()) if src.is_file() else None
    config = (logs.parent/'config.yaml').read_text() if (logs.parent/'config.yaml').is_file() else ''
    sets = {(str(w),s) for w in range(2) for s in range(8)}
    mounted = str(tree)+':'+s21.FIX_MOUNT in config
    proof(logs,'fix-fence', n_tree == n_fence == sets and len(overlay_init)==4 and not on_site_packages
          and not backend_warnings and matched == 1 and mounted and patch_file.is_file()
          and digest(patch_file) == (OLD_PATCH if plan['arm']=='A' else PATCH),
          dict(mount_in_step=mounted, file=str(src), definitions=matched, tree_ranks=sorted(n_tree),
               fence_ranks=sorted(n_fence), backend_warnings=backend_warnings, overlay_log_hosts=overlay_init, unexpected_imports=on_site_packages))
    return dict(cumulative_worker_and_rank_log_lines={k:totals[k] for k in ('failed_post','failed_state','critical_read','edquot')},
        examples=examples, note='pre-drain fix, not checkable: native failed-post/state counters are unavailable. Separate log lines can describe the same operation.')


def readout(run, site, logs):
    arm, duration, lane, warm_target = contract(run)
    guard = logs/'count-guards'
    guard.mkdir(exist_ok=True)
    aggregate_path = logs/'agentx_c960.json'
    native = official(read(aggregate_path))
    raw = artifact(logs, 'profile_export.jsonl')
    client_config = artifact(logs, 'profile_export_aiperf.json')
    with open_export(client_config) as src:
        exported = json.load(src)
    config = exported['input_config']
    metadata = exported.get('metadata', {})
    bench = (logs/'benchmark.out').read_text(errors='replace')
    argv_drift = match_reference_cli(bench, duration, lane)
    starts, warm_start, warm_end = list(START.finditer(bench)), list(WARM_START.finditer(bench)), list(WARM_END.finditer(bench))
    completes = list(historical.COMPLETE.finditer(bench))
    if len(starts) != 1 or len(warm_start) != 1 or len(warm_end) != 1 or len(completes)!=1:
        raise ValueError(f'Expected one native warm and profiling start/complete pair, got {len(warm_start)}/{len(warm_end)}, {len(starts)}/{len(completes)}')
    signed = read(guard/'client-start.json') if (guard/'client-start.json').is_file() else None
    anchor = signed['epoch'] if signed else client_anchor(raw)
    t0 = client_epoch(starts[0][1], anchor)
    manifest = dict(windows=[dict(name='rb9-score' if duration==3600 else 'rb9-ab', start=t0.timestamp(), end=t0.timestamp()+duration,
                                  concurrency=1024)], client_exports=[str(raw)],
                    log_utc_offset_seconds=-t0.utcoffset().total_seconds())
    atomic(guard/'window.json', manifest)
    warm = {k:int(v.replace(',','')) for k,v in COUNTERS.findall(warm_end[0][0].split('| sessions:')[0])}
    phase, = config['phases']
    client_valid = (config.get('scenario') == 'inferencex-agentx-mvp' and
                    not config.get('unsafe_override') and metadata.get('submission_valid') is True)
    active = current_arm(run, logs, t0.timestamp())
    seeds = [ds.get('random_seed') for ds in config['datasets']]
    target = float(starts[0][2].replace(',',''))
    bounds = (warm_start[0].start()<warm_end[0].start()<starts[0].start()<completes[0].start())
    budget = re.findall(r'WARMUP count budget: (\d+) additional requests per lane after ([\d,]+) mandatory snapshot primers', bench)
    warm_ok = (budget == [(str(lane),'1099')] and int(warm_start[0][1].replace(',',''))==warm_target and warm==dict(completed=warm_target,cancelled=0,errors=0)
               and native['accounting']['records_warmup_dropped']==warm_target)
    shape = (target==duration and phase['kind']=='profiling' and phase['duration']==duration and
             phase['concurrency']==1024 and phase['warmup_requests_per_lane']==lane and
             phase.get('timing_mode')=='agentic_replay' and seeds==[42])
    complete_line = bench[completes[0].start():].splitlines()[0]
    complete = float(completes[0][3])>=duration and 'was_cancelled=True' not in complete_line
    td = summarize(raw, t0.timestamp(), duration, guard/'session-turns.json.gz')
    accounting = native['accounting']
    cross = td['official_record_crosscheck']
    complete_export = (cross['observed_duration_s'] is not None and
                       abs(cross['observed_duration_s'] - native['observed_duration_s']) <= .000006 and
                       abs(cross['total_tok_s'] - native['total_tok_s']) <= .000006 and
                       cross['rows'] == native['successful'] and
                       td['counts']['records']==accounting['records_total'] and
                       td['counts']['warmup']==warm_target and native['successful']==accounting['records_profiled'])
    lineage = source_proofs(run, logs, site, t0.timestamp())
    errors = engine_proofs(run, logs)
    with (guard/'historical-proof.out').open('w') as out, (guard/'historical-proof.err').open('w') as err:
        subprocess.run([sys.executable,'-I','-B',str(HERE/'collect_proofs.py'),'--run',str(run),
            '--logs',str(logs),'--proofs',str(guard)], stdin=subprocess.DEVNULL, stdout=out, stderr=err)
    history = historical.readout(SimpleNamespace(manifest=guard/'window.json', logs=logs, proofs=guard,
            duration=duration, nccl=historical.NCCL_REF if site=='rhea' else {'NCCL_IB_SL':'1'}, log_utc_offset=28800))
    atomic(guard/'s21r-guards.json', history)
    # S21R's 10.5M+ PP KV range and original M2 gate are arm-specific.
    # Preserve those verdicts; the native aggregate remains separately readable.
    checks = {r['name']:r['status'] for r in history['checks']}
    timing_names = (f'one-{duration}s-window','client-target-complete','client-line-T0','one-original-client-export',
                    f'{duration//600}x600s-bins','client-error-le-1pct','no-120s-standstill-own-watcher','X2-NOT-ACTED',
                    'NCCL-IB-EQUAL-SITE','void-guard')
    if arm=='A':
        timing_names += ('COW-16-stages','prefill-CUDA-graph-off-16-stages','prefill-KV-16-stages','partition','fix-fence')
    good_form = all((warm_ok, shape, client_valid, not argv_drift, active['status']=='PASS', bounds, complete, complete_export, lineage, not errors['cumulative_worker_and_rank_log_lines']['edquot'],
                    all(checks.get(k)=='PASS' for k in timing_names)))
    sla = native['ttft_p90_s']<=10 and checks['whole-run-TTFT-p90-le-10s']=='PASS'
    counted = bool(duration==3600 and good_form and sla and history['counted'])
    status = 'COUNTED' if counted else 'NOT_COUNTED' if duration==3600 else 'AB_WINDOW' if good_form else 'INVALID_AB_WINDOW'
    return dict(status=status, counted=counted, arm=arm, duration=duration,
                current_arm_hour_eligible=bool(duration==3600 and good_form and sla),
                comparison_window_valid=bool(duration==1200 and good_form), current_arm_proof=active,
                timing_form='PASS' if good_form else 'FAIL', ttft_sla='PASS' if sla else 'FAIL',
                original_aggregate=str(aggregate_path), aggregate_sha256=digest(aggregate_path), measured=native,
                client_target_s=target,t0=t0.isoformat(),cutoff_epoch=t0.timestamp()+duration,seeds=seeds,
                phase=phase,unapproved_client_flag_differences=argv_drift,submission_valid=client_valid,submission_invalid_reasons=metadata.get('submission_invalid_reasons'),
                warmup=warm,completed_in_order=bounds,full_warmup_ok=warm_ok,
                complete_export=complete_export, lineage_ok=lineage, historical_guards=checks,
                historical_detail=str(guard/'s21r-guards.json'),session_turns=str(guard/'session-turns.json.gz'),
                session_summary=td, transport=errors, original_comparator=dict(official_total_tok_s_gpu=152278.13903,
                ttft_p90_s=3.51267, warmup_per_lane=10, warmup_completed=10625, measured_duration_s=3629.38483))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--site',required=True,choices=sorted(REQUESTS))
    p.add_argument('--logs',type=Path)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--output',type=Path)
    a = p.parse_args()
    run = a.run.resolve()
    if a.watch:
        return watch(run,a.site)
    target = a.output or run/'hour-result.json'
    try:
        step = str(read(run/'iteration.json')['job_id'])
        if not re.fullmatch(r'\d+\.\d+', step):
            raise ValueError('Invalid native controller step')
        logs = run/'output'/step/'logs'
        if a.logs and a.logs.resolve()!=logs:
            raise ValueError('Provided logs do not belong to this native controller step')
        result = readout(run,a.site,logs)
    except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        result = dict(status='NOT_COUNTED', counted=False, error=str(exc))
        if 'logs' in locals() and (logs/'agentx_c960.json').is_file():
            try:
                result.update(original_aggregate=str(logs/'agentx_c960.json'),
                              measured=official(read(logs/'agentx_c960.json')))
            except (OSError, ValueError, KeyError, TypeError):
                pass
    result.update(run=str(run),site=a.site,read_at=stamp())
    atomic(target,result)
    print(f"{result['status']} {target}")
    return 0 if 'historical_guards' in result else 3


if __name__=='__main__':
    sys.exit(main())
