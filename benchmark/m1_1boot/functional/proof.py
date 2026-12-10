"""Read complete logs for one-boot M1 functional checks; never infer throughput."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

ATRIUM_COMMIT = 'e4baaa451c290b1506bcc110c30b9ce876b26ad6'
ATRIUM_TREE = '309818993208282467986112bfa0456d39813482'
COUNTERS = ('load_batches', 'native_batches', 'python_batches', 'native_refused',
            'ids_fenced', 'ids_unfenced', 'native_flips')


def read_logs(root):
    root = Path(root)
    result = {'m1': [], 'r1210': [], 'atrium': [], 'native_changes': [],
              'native_probes': [], 'errors': [], 'sources': {}}
    for name in ('prefill.out', 'prefill.err', 'decode.out', 'decode.err',
                 'service.out', 'service.err', 'arena.out', 'arena.err'):
        path = root / name
        if not path.exists():
            continue
        raw = path.read_bytes()
        result['sources'][name] = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
        for number, line in enumerate(raw.decode(errors='replace').splitlines(), 1):
            evidence = {'source': name, 'line': number, 'excerpt': line}
            for marker, key in (('[k31-m1] ', 'm1'), ('[k31-r1210] ', 'r1210')):
                if marker in line:
                    try:
                        row = json.JSONDecoder().raw_decode(line.split(marker, 1)[1])[0]
                    except ValueError:
                        result['errors'].append(dict(evidence, problem='malformed proof record'))
                    else:
                        result[key].append(dict(evidence, record=row))
            match = re.search(r'ATRIUM_SGL P stage (\d+) stats (\{.*?\})', line)
            if match:
                stats = ast.literal_eval(match[2])
                result['atrium'].append(dict(evidence, stage=int(match[1]),
                    counts={key: int(stats.get(key, 0)) for key in COUNTERS}))
            if 'ATRIUM_SGL P: native poster ' in line and 'from the next load batch' in line:
                result['native_changes'].append(evidence)
            if 'ATRIUM_SGL native poster on (' in line and 'probe ' in line:
                result['native_probes'].append(evidence)
            if (re.search(r'\b(?:ERROR|CRITICAL)\b', line)
                    or 'Traceback (most recent call last)' in line
                    or '[k31-f2] LATCH' in line or '[k31-f2] UNSAFE' in line
                    or '[k31-f2] switch failed' in line
                    or ('[k31-r1210]' in line and '"REJECTED"' in line)
                    or 'posted in Python:' in line):
                result['errors'].append(evidence)
    return result


def latest_counts(logs):
    """Prefer complete Atrium periodic counters over earlier engine samples."""
    rows = {}
    for evidence in logs['atrium']:
        rows[str(evidence['stage'])] = evidence
    for evidence in logs['m1']:
        row = evidence['record']
        stage = str(row['stage'])
        counts = {key: int(row.get('stats', {}).get(key, 0)) for key in COUNTERS}
        old = rows.get(stage)
        if old is None or all(counts[key] >= old['counts'][key] for key in COUNTERS):
            rows[stage] = dict(evidence, stage=row['stage'], counts=counts)
    return rows


def snapshot(root, arm):
    logs = read_logs(root)
    proof = {}
    ack = {}
    for item in logs['m1']:
        row = item['record']
        if row['arm'] == arm:
            proof[str(row['stage'])] = item
    for item in logs['r1210']:
        row = item['record']
        if row.get('arm') == arm and row.get('event') == 'ACK':
            ack[str(row['stage'])] = item
    return {'counts': latest_counts(logs), 'proof': proof, 'ack': ack,
            'sources': logs['sources'], 'errors': logs['errors']}


def validate(result, logs):
    issues = []
    stages = ('0', '1')
    identities = {stage: set() for stage in stages}
    if result.get('atrium_commit') != ATRIUM_COMMIT:
        issues.append('incorrect Atrium commit')
    if result.get('posters') != 4 or result.get('post_split') != 'count':
        issues.append('incorrect native poster topology')
    if result.get('server_starts') != {'service': 1, 'arena': 1, 'prefill': 1, 'decode': 1}:
        issues.append('not exactly one boot of each server')
    if [phase['arm'] for phase in result.get('phases', [])] != ['OFF1', 'ON', 'OFF2']:
        issues.append('missing OFF1/ON/OFF2 phase sequence')
    for phase in result.get('phases', []):
        arm, enabled = phase['arm'], phase['enabled']
        if len(phase.get('requests', [])) != 6 or any(
                not isinstance(turn.get('D', {}).get('output_ids'), list)
                or len(turn['D']['output_ids']) != 8 for turn in phase.get('requests', [])):
            issues.append(arm + ': six eight-token decode completions absent')
        phase['deltas'] = {}
        for stage in stages:
            start = phase.get('baseline', {}).get('counts', {}).get(stage)
            end = phase.get('final', {}).get('counts', {}).get(stage)
            ack = phase.get('final', {}).get('ack', {}).get(stage, {}).get('record', {})
            proof = phase.get('final', {}).get('proof', {}).get(stage, {}).get('record', {})
            prefix = arm + '/PP' + stage + ': '
            if ack.get('m1') != enabled or ack.get('h8') is not False or ack.get('indexer') != '':
                issues.append(prefix + 'ACK absent or wrong switch tuple')
            if (proof.get('state') != ('B' if enabled else 'A') or proof.get('safe') != enabled
                    or proof.get('armed') != [enabled, enabled] or proof.get('latched') is not False
                    or any(proof.get(key) != enabled for key in ('m1', 'finish_at_result', 'cow_no_wait'))
                    or proof.get('poster_ready') is not True or proof.get('native_requested') != enabled
                    or proof.get('transition') is not False or proof.get('failure') is not None):
                issues.append(prefix + 'final M1/F2 proof absent or mixed')
            if proof:
                identities[stage].add(proof['pid'])
                if proof.get('pid') != ack.get('pid'):
                    issues.append(prefix + 'ACK/proof PID mismatch')
            if start is None or end is None:
                issues.append(prefix + 'counter baseline/final absent')
                continue
            delta = {key: end['counts'][key] - start['counts'][key] for key in COUNTERS}
            phase['deltas'][stage] = delta
            if any(value < 0 for value in delta.values()):
                issues.append(prefix + 'counter decreased')
            if delta['load_batches'] <= 0 or delta['native_refused'] != 0:
                issues.append(prefix + 'no real loads or native refusal')
            if enabled:
                if (delta['native_batches'] <= 0 or delta['ids_unfenced'] <= 0
                        or delta['python_batches'] or delta['ids_fenced']):
                    issues.append(prefix + 'ON native/unfenced-only path failed')
            elif delta['native_batches'] or delta['ids_unfenced']:
                issues.append(prefix + 'OFF default Python-only path failed')
            delta['default_python_batches_derived'] = (delta['load_batches']
                - delta['native_batches'] - delta['python_batches'])
            if enabled and delta['default_python_batches_derived'] != 0:
                issues.append(prefix + 'ON default Python posting observed')
            if not enabled and delta['default_python_batches_derived'] <= 0:
                issues.append(prefix + 'OFF default Python posting absent')
        if phase.get('processes_before') != phase.get('processes_after'):
            issues.append(arm + ': server identity changed')
    for stage in stages:
        if len(identities[stage]) != 1:
            issues.append('PP' + stage + ': worker restarted or missing')
        series = [x['counts'] for x in logs['atrium'] if str(x['stage']) == stage]
        if any(any(cur[key] < prev[key] for key in COUNTERS) for prev, cur in zip(series, series[1:])):
            issues.append('PP' + stage + ': cumulative Atrium counter reset')
        if not any('PP' + stage + ']' in x['excerpt'] for x in logs['native_probes']):
            issues.append('PP' + stage + ': native startup probe absent')
    # The stage increments native_flips in BOTH directions, including ON -> OFF.
    # Check boundary-to-boundary deltas, since the first load applies the file.
    phases = result.get('phases', [])
    if len(phases) == 3:
        for stage in stages:
            for index in (1, 2):
                prior = phases[index - 1].get('final', {}).get('counts', {}).get(stage)
                current = phases[index].get('final', {}).get('counts', {}).get(stage)
                if prior and current and current['counts']['native_flips'] - prior['counts']['native_flips'] != 1:
                    issues.append(phases[index]['arm'] + '/PP' + stage + ': expected one native flip')
    if logs['errors']:
        issues.append('error/rejection/native fallback log lines present')
    return {'schema': 'm1-1boot-functional-log-proof/1', 'passed': not issues,
            'issues': issues, 'stage_pids': {key: sorted(values) for key, values in identities.items()},
            'phases': result.get('phases', []), 'sources': logs['sources'],
            'native_changes': logs['native_changes'], 'native_probes': logs['native_probes'],
            'errors': logs['errors'], 'performance_measured': False,
            'native_flip_contract': 'native_flips counts ON and OFF transitions, including first read if state changes'}
