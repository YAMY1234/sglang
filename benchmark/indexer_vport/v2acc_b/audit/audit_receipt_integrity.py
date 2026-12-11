#!/usr/bin/env python3
"""Independent traffic/provenance checks against completed, local-only receipts."""
import argparse
import hashlib
import json
from pathlib import Path

ARMS = ('off1', 'v2', 'off2')
PASSES = ('T1', 'L', 'T2', 'L.r1', 'T3', 'L.c', 'TT.r1')
EXPECTED_FILES = {
    'prompts.json': '8fc635e67fa7d07ba1d0b8b92743811286ea6db9ca1e822100639d3db6705bde',
    'prompts.meta.json': '95ba90d51465dafc128b39bafc8bc3850a644ad3ac8ecafd3d12812237821f87',
}


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    evidence = args.evidence
    run = evidence / 'accuracy-runs/final'
    failures = []
    inventory = read(evidence / 'download-manifest.json')
    for name, expected in inventory.items():
        raw = (evidence / name).read_bytes()
        if len(raw) != expected['bytes'] or hashlib.sha256(raw).hexdigest() != expected['sha256']:
            failures.append('download hash/size mismatch: ' + name)
    manifest = read(run / 'pack-manifest.json')
    if manifest['files'] != EXPECTED_FILES:
        failures.append('derived prompt pack differs from registration')
    if hashlib.sha256((evidence / 'pack/prompts.meta.json').read_bytes()).hexdigest() != EXPECTED_FILES['prompts.meta.json']:
        failures.append('downloaded prompt metadata differs from registration')
    driver = lines(run / 'driver.jsonl')
    if driver[0]['event'] != 'start' or driver[0]['pack'] != manifest:
        failures.append('driver start pack receipt')
    starts = {r['arm']: r for r in driver if r['event'] == 'arm_start'}
    ends = {r['arm']: r for r in driver if r['event'] == 'arm_end'}
    traffic = {}
    for arm in ARMS:
        root = run / arm / 'eval_pre/tok'
        names = sorted(p.stem for p in root.glob('*.jsonl'))
        if names != sorted(PASSES):
            failures.append(arm + ': extra or absent request pass files')
        done = read(root / 'DONE.json')
        for key in ('rc_pass', 'shr_pass'):
            if done.get(key):
                failures.append(arm + ': optional traffic present: ' + key)
        previous = read(root / 'probe.json')['t_end']
        traffic[arm] = {}
        for name in PASSES:
            records = lines(root / (name + '.jsonl'))
            first = min(r['t_start'] for r in records)
            last = max(r['t_end'] for r in records)
            if first < previous or first < starts[arm]['epoch'] or last > ends[arm]['epoch']:
                failures.append(arm + '/' + name + ': request/pass/arm ordering')
            previous = last
            events = sorted([(r['t_start'], 1) for r in records] + [(r['t_end'], -1) for r in records])
            active = maximum = 0
            for _, delta in events:
                active += delta
                maximum = max(maximum, active)
            limit = 32 if name == 'L.c' else 1
            if maximum > limit or active:
                failures.append(arm + '/' + name + ': observed concurrency exceeds registration')
            traffic[arm][name] = dict(requests=len(records), max_inflight=maximum,
                                      first_epoch=first, last_epoch=last)
    final = read(run / 'final-probe.json')
    dumps = [r for r in driver if r['event'] == 'final_dump']
    if (len(dumps) != 1 or dumps[0].get('counted') is not False or dumps[0].get('status') != 200 or
        dumps[0].get('error') or final.get('status') != 200 or final.get('error') or
        len(final.get('tokens', [])) != 1 or final['t_start'] < ends['off2']['epoch']):
        failures.append('separate final counter-dump probe invalid')
    for name in ('client-final.RC', 'reader.RC'):
        if (evidence / name).read_text().strip() not in ('0', '1', '2'):
            failures.append(name + ': invalid terminal status')
    if (evidence / 'client-final.RC').read_text().strip() != '0':
        failures.append('client failed')
    result = dict(verdict='INVALID' if failures else 'PASS', failures=failures,
                  downloaded_files=len(inventory), checked_sha256=True,
                  manifest=manifest, traffic=traffic,
                  final_probe=dict(status=final['status'], completion_tokens=len(final['tokens']),
                                   counted=False, t_start=final['t_start'], t_end=final['t_end']))
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('verdict', 'failures', 'downloaded_files')}, indent=2))


if __name__ == '__main__':
    main()
