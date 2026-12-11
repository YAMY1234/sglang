#!/usr/bin/env python3
"""One-boot native AgentX control service; changes no client or engine math."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.request


def atomic(path, obj):
    path = Path(path)
    tmp = path.with_suffix('.part-' + str(os.getpid()))
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def set_arm(path, name, candidate='late'):
    atomic(path, {'arm': name, 'SGLANG_PP_SENDWIN_LATE_ADMISSION': '1' if name == 'B' and candidate == 'late' else '0',
                  'SGLANG_PP_DECOUPLE_TENSOR_WINDOW': '4' if name == 'B' and candidate == 'window' else '2'})


def baseline(logs, start, end):
    paths = list(logs.rglob('fwd-pp0-*.csv'))
    rows = []
    sources = []
    for path in paths:
        sources.append(str(path))
        with path.open() as f:
            for line, row in enumerate(csv.DictReader(f), 2):
                try:
                    wall = float(row['wall_s'])
                    if start <= wall < end and row['arm'] == 'A1':
                        rows.append({k: float(row[k]) for k in ('wall_s', 'send_commit_ms', 'gate_ready_ms', 'gate_slot_ms', 'gate_queue_ms', 'gate_enqueue_ms', 'gate_wake_ms', 'gate_wait_ms', 'new_tokens')})
                except (ValueError, KeyError, TypeError):
                    continue
    def reduce(rs):
        return {'forwards': len(rs), **({k: sum(r[k] for r in rs)/len(rs) for k in rs[0] if k != 'wall_s'} if rs else {})}
    result = reduce(rows)
    result.update(start=start, end=end, sources=sources, blocks=[reduce([r for r in rows if start+i*200 <= r['wall_s'] < start+(i+1)*200]) for i in range(3)])
    result['reproduced'] = len(rows) > 0 and result['send_commit_ms'] >= 5
    result['largest_gate_component'] = max(('gate_ready_ms', 'gate_slot_ms', 'gate_queue_ms', 'gate_enqueue_ms', 'gate_wake_ms'), key=lambda k: result.get(k, 0))
    return result


PROBES = [
    'Complete this exact sequence with only its next four integers: 1, 2, 3, 4,',
    'Return exactly the word blue.',
    'What is 19 plus 23? Give only the integer.',
    'Copy this text exactly: pipeline slot ownership is unchanged.',
]


def probes(url, arm, logs):
    def one(pair):
        index, prompt = pair
        body = dict(model='moonshotai/Kimi-K3.1-Pro', prompt=prompt, max_tokens=32, temperature=0, seed=42)
        rec = {'index': index, 'request': body, 'start': time.time(), 'arm': arm}
        try:
            req = urllib.request.Request(url+'/v1/completions', data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req, timeout=300) as response:
                data = json.load(response)
            rec.update(status='ok', text=data['choices'][0]['text'], finish_reason=data['choices'][0].get('finish_reason'), usage=data.get('usage'))
            rec['output_sha256'] = hashlib.sha256(rec['text'].encode()).hexdigest()
        except Exception as exc:
            rec.update(status='error', error=repr(exc))
        rec['end'] = time.time()
        return rec
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, enumerate(PROBES)))
    atomic(logs/('pp-sendwin-probes-'+arm+'.json'), rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logs', type=Path, default=Path('/logs'))
    ap.add_argument('--ctl', type=Path, default=Path('/ppsendwin/ctl.json'))
    args = ap.parse_args()
    logs = args.logs
    logs.mkdir(parents=True, exist_ok=True)
    manifest = {'status':'WAITING_FOR_PROFILE', 'windows':[], 'writes':[], 'diagnostic_only':True,
                'conditions':{'gpu':'GB300', 'cluster':'LHR', 'shape':'P8+D8, PP8 on two prefill nodes, two decode nodes', 'concurrency':480, 'boot':'single', 'kernels':'native served 63be424223; H8/indexer_vport disabled'}}
    def save(): atomic(logs/'pp-sendwin-windows.json', manifest)
    def arm(name, candidate='late'):
        set_arm(args.ctl, name, candidate)
        manifest['writes'].append(dict(arm=name, candidate=candidate, epoch=time.time()))
        save()
    arm('A1')
    print('PP_SENDWIN_MONITOR_READY', flush=True)
    benchmark = logs/'benchmark.out'
    offset = 0
    fragment = ''
    start = None
    endpoint = os.environ.get('PP_SENDWIN_PROBE_URL')
    # This CPU service only observes real benchmark output; never makes keepalive GPU load.
    while start is None:
        if benchmark.exists():
            with benchmark.open(errors='replace') as f:
                f.seek(offset)
                text = f.read()
                offset = f.tell()
            fragment += text
            lines = fragment.split('\n')
            fragment = lines.pop()
            for line in lines:
                match = re.search(r'--url\s+(http://[^\s\x27\x22]+)', line)
                if match and not endpoint: endpoint = match.group(1)
                if 'Phase profiling (profiling) started' in line:
                    start = time.time()
                    manifest.update(status='A1', profiling_marker=line, marker_observed_epoch=start,
                                    poll_interval_seconds=1, marker_flush_delay_verified=False, probe_endpoint=endpoint)
                    save()
                    break
        time.sleep(1)
    # Fixed 600s windows. The 10s post-write exclusions are experimental:
    # observed arm acknowledgements and stage CSV must confirm settling.
    plan = [('A1', 0, 600), ('B', 640, 1240), ('A2', 1255, 1855)]
    for name, lo, hi in plan:
        manifest['windows'].append(dict(name=name, arm=name, start=start+lo, end=start+hi))
    save()
    def wait_until(offset):
        while True:
            remaining = start+offset-time.time()
            if remaining <= 0:
                return
            time.sleep(min(1, remaining))
    wait_until(120)
    probe_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    probe_a = probe_pool.submit(probes, endpoint, 'A1', logs) if endpoint else None
    wait_until(600)
    if probe_a: manifest['probes_A1'] = probe_a.result()
    # Existing CSV flush interval is 10s. Read after 12s without including newer rows.
    wait_until(612)
    gate = baseline(logs, start, start+600)
    atomic(logs/'pp-sendwin-baseline-gate.json', gate)
    manifest['baseline_gate'] = gate
    if not gate['reproduced']:
        manifest.update(status='BLOCKED', reason='PP0 send-commit <5ms/forward or missing baseline rows', windows=manifest['windows'][:1])
        save()
        return
    # Root can atomically set candidate=window before this boundary after reading A.
    choice = args.ctl.parent/'decision.json'
    wait_until(630)
    candidate = json.loads(choice.read_text()).get('candidate', 'late') if choice.exists() else 'late'
    if candidate not in ('late', 'window'): raise ValueError('candidate must be late or window')
    arm('B', candidate)
    manifest.update(status='B', candidate=candidate)
    save()
    wait_until(760)
    probe_b = probe_pool.submit(probes, endpoint, 'B', logs) if endpoint else None
    wait_until(1240)
    if probe_b: manifest['probes_B'] = probe_b.result()
    wait_until(1245)
    arm('A2')
    manifest['status'] = 'A2'
    save()
    wait_until(1375)
    probe_a2 = probe_pool.submit(probes, endpoint, 'A2', logs) if endpoint else None
    wait_until(1855)
    if probe_a2: manifest['probes_A2'] = probe_a2.result()
    probe_pool.shutdown()
    manifest['status'] = 'ARMS_COMPLETE'
    a = manifest.get('probes_A1', [])
    b = manifest.get('probes_B', [])
    a2 = manifest.get('probes_A2', [])
    manifest['probe_exact'] = len(a)==len(b)==len(a2)==len(PROBES) and all(
        x['status']==y['status']==z['status']=='ok' and x['text']==y['text']==z['text']
        for x,y,z in zip(a,b,a2))
    save()

if __name__ == '__main__': main()
