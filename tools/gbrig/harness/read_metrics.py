#!/usr/bin/env python3
"""Read official AgentX results and matching prefill/decode log windows.

Missing metrics remain null, never zero. This reports rig smoke, not scored y.
No server execution, profiling, allocation or external service access occurs.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shlex
import statistics


def metric(value, source, definition, **extra):
    return {'value': value, 'source': source, 'definition': definition, **extra}


def nested(value, *path):
    for part in path:
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def epoch(value, tz):
    if isinstance(value, (float, int)):
        return float(value)
    if not value:
        return None
    parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        if tz is None:
            return None
        parsed = parsed.replace(tzinfo=tz)
    return parsed.timestamp()


def parse_offset(value):
    match = re.fullmatch(r'([+-])(\d\d):?(\d\d)', value.strip())
    if not match or int(match[2]) > 23 or int(match[3]) > 59:
        raise ValueError('UTC offset must be +HH:MM, -HH:MM, +HHMM or -HHMM')
    return timezone((1 if match[1] == '+' else -1) * timedelta(hours=int(match[2]), minutes=int(match[3])))


def profile_clock_receipt(root, aggregate, export_path):
    """Recover the clock only when both export endpoints match one phase's ns."""
    try:
        local = [datetime.fromisoformat(aggregate[key]) for key in ('start_time', 'end_time')]
    except (KeyError, TypeError, ValueError):
        return None
    if any(value.tzinfo is not None for value in local):
        return None
    receipts = {}
    for path in sorted(root.rglob('benchmark.out')):
        with path.open(errors='replace') as handle:
            for number, line in enumerate(handle, 1):
                if 'PhaseRecordsStats(phase=CreditPhase.PROFILING,' not in line:
                    continue
                start = re.search(r'\bstart_ns=(\d+)', line)
                end = re.search(r'\brequests_end_ns=(\d+)', line)
                if start and end:
                    receipts.setdefault((int(start[1]), int(end[1])), []).append(f'{path}:{number}')
    if len(receipts) != 1:
        return None
    nanoseconds, sources = next(iter(receipts.items()))
    start, end = (value / 1e9 for value in nanoseconds)
    if end <= start:
        return None
    walls = [value.replace(tzinfo=timezone.utc).timestamp() for value in local]
    offset = round((walls[0] - start) / 60) * 60
    # Export rounds ns to microseconds. Both endpoints must independently agree
    # within 1 ms, including the duration; never infer a zone from cluster name.
    if abs((walls[1] - walls[0]) - (end - start)) > .001:
        return None
    if abs(offset) >= 86400 or any(abs(wall - instant - offset) > .001
                                for wall, instant in zip(walls, (start, end))):
        return None
    source = ', '.join(sources) + f'; matched {export_path}: start_time/end_time'
    return timezone(timedelta(seconds=offset)), start, end, source


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * p / 100
    lo = int(index)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (index - lo)


def replay_receipt(root):
    """Read the executed official CLI, not intermediate REPLAY_CMD assignments."""
    fields = ('scenario', 'public-dataset', 'random-seed', 'trajectory-start-min-ratio',
              'trajectory-start-max-ratio', 'trace-idle-gap-cap-seconds',
              'warmup-requests-per-lane', 'concurrency', 'benchmark-duration',
              'num-dataset-entries', 'max-context-length', 'tokenizer')
    receipts = {}
    for path in sorted(root.rglob('benchmark.out')):
        with path.open(errors='replace') as handle:
            for number, line in enumerate(handle, 1):
                if 'aiperf profile ' not in line or 'REPLAY_CMD=' in line:
                    continue
                try:
                    words = shlex.split(line)
                except ValueError:
                    continue
                positions = [i for i, word in enumerate(words[:-1])
                             if Path(word).name == 'aiperf' and words[i + 1] == 'profile']
                if not positions:
                    continue
                words = words[positions[-1] + 2:]
                flags = {}
                for field in fields:
                    flag = '--' + field
                    values = [words[i + 1] for i, word in enumerate(words[:-1]) if word == flag]
                    flags[field.replace('-', '_')] = values[-1] if values else None
                if any(flags[key] is None for key in ('scenario', 'random_seed', 'benchmark_duration')):
                    continue
                for field in ('burst-phase-starts', 'ignore-trace-delays'):
                    flags[field.replace('-', '_')] = '--' + field in words
                key = json.dumps(flags, sort_keys=True)
                receipts.setdefault(key, {'value': flags, 'source': []})['source'].append(f'{path}:{number}')
    if len(receipts) != 1:
        return {'value': None, 'source': [], 'status': f'{len(receipts)} distinct replay commands; one required'}
    return {**next(iter(receipts.values())), 'status': 'one unambiguous executed official replay command'}


def phase_completion_receipts(root):
    """Credit cancellations need not produce records; use final phase counters."""
    pattern = re.compile(
        r'Phase \S+ \((warmup|profiling)\) complete\s*\|\s*'
        r'completed=([\d,]+),\s*cancelled=([\d,]+),\s*errors=([\d,]+)')
    phases = {'warmup': {}, 'profiling': {}}
    for path in sorted(root.rglob('benchmark.out')):
        with path.open(errors='replace') as handle:
            for number, line in enumerate(handle, 1):
                match = pattern.search(line)
                if not match:
                    continue
                values = dict(zip(('completed', 'cancelled', 'errors'),
                                  (int(value.replace(',', '')) for value in match.groups()[1:])))
                values['grace_period_timeout_triggered'] = 'grace_period_timeout=True' in line
                values['was_cancelled'] = 'was_cancelled=True' in line
                key = json.dumps(values, sort_keys=True)
                phases[match[1]].setdefault(key, {'value': values, 'source': []})['source'].append(f'{path}:{number}')
    return {phase: ({**next(iter(receipts.values())), 'status': 'one unambiguous final phase receipt'}
                    if len(receipts) == 1 else
                    {'value': None, 'source': [], 'status': f'{len(receipts)} distinct final phase receipts; one required'})
            for phase, receipts in phases.items()}


def zero_failure_verdict(errors, successes, phase_receipts):
    """Exported errors alone cannot establish zero failures after grace expiry."""
    if not isinstance(errors, (int, float)) or not isinstance(successes, (int, float)):
        return None
    values = [receipt['value'] for receipt in phase_receipts]
    if any(value is None for value in values):
        return None
    return errors == 0 and successes > 0 and all(
        value['cancelled'] == 0 and value['errors'] == 0 and not value['was_cancelled']
        for value in values)


def boot_cache_receipts(root):
    """Read production host-setup state, including each role's own tactics key."""
    pattern = re.compile(r'jit cache on ([^:]+): kernels (\S+) \((warm|cold)[^)]*\), '
                         r'tactics (\S+) \((warm|cold)([^)]*)\), ([^,]+), at ')
    nodes = {}
    for path in sorted(root.rglob('host_setup_*.out')):
        with path.open(errors='replace') as handle:
            for number, line in enumerate(handle, 1):
                node_match = re.search(r'jit cache on ([^:]+):', line)
                if not node_match:
                    continue
                entry = nodes.setdefault(node_match[1], {'receipts': {}, 'issues': []})
                source = f'{path}:{number}'
                if 'private copy' in line or 'no local root' in line:
                    entry['issues'].append({'source': source, 'receipt': line.strip()})
                match = pattern.search(line)
                if not match:
                    continue
                roles = {key: state for key, state in re.findall(
                    r'\b([\w.-]+-[0-9a-f]{8}) (warm|cold)\b', match[6])}
                values = {'kernel_path': match[2], 'kernel_state': match[3],
                          'tactics_path': match[4], 'tactics_state': match[5],
                          'filesystem': match[7], 'role_tactics': roles}
                key = json.dumps(values, sort_keys=True)
                receipt = entry['receipts'].setdefault(key, {'value': values, 'source': [], 'receipt': line.strip()})
                receipt['source'].append(source)
    return {node: ({**next(iter(entry['receipts'].values())), 'issues': entry['issues']}
                  if len(entry['receipts']) == 1 else
                  {'value': None, 'source': [], 'issues': entry['issues'],
                   'status': f'{len(entry["receipts"])} distinct boot-cache receipts; one required'})
            for node, entry in nodes.items()}


def read_arm(name, directory, override, tz):
    root = Path(directory).resolve()
    warnings = []
    timezone_source = 'explicit --log-utc-offset' if tz is not None else None
    if tz is None:
        offsets = sorted(root.rglob('agentic_power_timezone_offset.txt'))
        if len(offsets) == 1:
            try:
                tz = parse_offset(offsets[0].read_text())
                timezone_source = str(offsets[0])
            except ValueError:
                warnings.append('captured AgentX timezone offset is invalid')
        else:
            warnings.append('captured AgentX timezone offset absent or ambiguous; checking profiling clock receipt')
    paths = sorted(root.rglob('agentx_c*.json'))
    if len(paths) > 1:
        raise ValueError(f'{name}: {len(paths)} AgentX aggregates under {root}; use the individual logs directory')
    result_path = paths[0] if paths else None
    result = json.loads(result_path.read_text()) if result_path else {}
    source = str(result_path) if result_path else None
    if not result_path:
        warnings.append('official agentx_c*.json absent: throughput, TTFT and failure verdict unavailable')
    throughput = nested(result, 'request_metrics', 'throughput', 'per_gpu', 'total_tput_tps')
    ttft = nested(result, 'request_metrics', 'latency', 'ttft', 'p90')
    accounting = result.get('request_accounting') or {}
    all_failed = accounting.get('records_error_dropped')
    profiled = accounting.get('records_profiled', result.get('num_requests_successful'))
    measured_failed = None
    if all(isinstance(accounting.get(k), (int, float)) for k in
           ('records_total', 'records_warmup_dropped', 'records_profiled')):
        measured_failed = accounting['records_total'] - accounting['records_warmup_dropped'] - accounting['records_profiled']
        if measured_failed < 0:
            warnings.append('negative measured failure accounting; verdict unavailable')
            measured_failed = None
    warmup_failed = None
    warmup_rows = accounting.get('records_warmup_dropped')
    if isinstance(all_failed, (int, float)) and isinstance(measured_failed, (int, float)):
        warmup_failed = all_failed - measured_failed
        if warmup_failed < 0:
            warnings.append('total failure count is smaller than measured failures; phase verdicts unavailable')
            warmup_failed = measured_failed = None
    replay = replay_receipt(root)
    if replay['value'] is None:
        warnings.append('executed AgentX replay settings unavailable or ambiguous')
    phases = phase_completion_receipts(root)
    cancelled = {phase: receipt['value']['cancelled'] if receipt['value'] is not None else None
                 for phase, receipt in phases.items()}
    all_cancelled = sum(cancelled.values()) if all(value is not None for value in cancelled.values()) else None
    for phase, receipt in phases.items():
        if receipt['value'] is None:
            warnings.append(f'{phase} final cancellation receipt unavailable or ambiguous; zero-failure verdict unavailable')
    window_source = None
    start, end = None, None
    if override:
        start, end = epoch(override.get('start'), tz), epoch(override.get('end'), tz)
        window_source = override.get('source', 'explicit per-arm --windows file')
    else:
        exports = sorted(root.rglob('profile_export_aiperf.json'))
        if len(exports) == 1:
            aggregate = json.loads(exports[0].read_text())
            start, end = epoch(aggregate.get('start_time'), tz), epoch(aggregate.get('end_time'), tz)
            window_source = str(exports[0]) + ': start_time/end_time'
            if tz is None:
                receipt = profile_clock_receipt(root, aggregate, exports[0])
                if receipt is not None:
                    tz, start, end, timezone_source = receipt
                    window_source = timezone_source + '; profiling start_ns/requests_end_ns'
                    warnings = [warning for warning in warnings
                                if warning != 'captured AgentX timezone offset absent or ambiguous; checking profiling clock receipt']
        elif len(exports) > 1:
            warnings.append('multiple aiperf exports: pass the exact profiling boundaries with --windows')
    valid_window = tz is not None and start is not None and end is not None and end > start
    if not valid_window:
        warnings.append('profiling window unavailable: prefill cache fraction and running batch stay null')
    timestamp = re.compile(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?:[,.]\d+)?([^\]]*)\]')
    prefill, decode = defaultdict(list), defaultdict(list)
    consumed = defaultdict(lambda: {'first_line': None, 'last_line': None, 'matched': 0})
    excerpted = []
    if valid_window:
        # Read actual worker logs only; do not double count the controller's copies.
        worker_paths = sorted({*root.rglob('*_prefill_w*.out'), *root.rglob('*_decode_w*.out')})
        if not worker_paths:
            worker_paths = sorted({*root.rglob('prefill*.log'), *root.rglob('decode*.log')})
        for path in worker_paths:
            with path.open(errors='replace') as handle:
                for number, line in enumerate(handle, 1):
                    if '[aria-op excerpt:' in line:
                        excerpted.append(str(path))
                        break
                    match = timestamp.search(line)
                    if not match or not start <= epoch(match[1], tz) < end:
                        continue
                    key = str(path) + ':' + ('/'.join(re.findall(r'(?:PP|DP|TP|EP)\d+', match[2])) or 'rank-unlabelled')
                    if 'Prefill batch' in line:
                        new = re.search(r'#new-token:\s*(\d+)', line)
                        cached = re.search(r'#cached-token:\s*(\d+)', line)
                        if not new or not cached:
                            continue
                        prefill[key].append((int(new[1]), int(cached[1])))
                    elif 'Decode batch' in line:
                        running = re.search(r'#running-req:\s*(\d+)', line)
                        if not running:
                            continue
                        decode[key].append(int(running[1]))
                    else:
                        continue
                    entry = consumed[str(path)]
                    entry['first_line'] = entry['first_line'] or number
                    entry['last_line'], entry['matched'] = number, entry['matched'] + 1
        if excerpted:
            warnings.append('worker logs are slim-fetch excerpts; run the reader on the complete remote logs')
            prefill.clear()
            decode.clear()
            consumed.clear()
    # A PP batch appears at multiple stages; stage 0 is the source of token counts.
    pp_ranks_present = any(re.search(r'(?:^|[:/])PP\d+(?:/|$)', key) for key in prefill)
    selected = {key: rows for key, rows in prefill.items()
                if not pp_ranks_present or re.search(r'(?:^|[:/])PP0(?:/|$)', key)}
    total_new = sum(n for rows in selected.values() for n, _ in rows)
    total_cached = sum(c for rows in selected.values() for _, c in rows)
    denominator = total_new + total_cached
    cache_fraction = total_cached / denominator if denominator else None
    per_prefill = {}
    for key, rows in sorted(prefill.items()):
        n, c = sum(r[0] for r in rows), sum(r[1] for r in rows)
        per_prefill[key] = {'rows': len(rows), 'new_tokens': n, 'cached_tokens': c,
                            'cached_fraction': c / (n + c) if n + c else None,
                            'included_in_fraction': key in selected}
    per_decode = {key: {'samples': len(values), 'mean': statistics.mean(values),
                        'median': statistics.median(values), 'p90': percentile(values, 90),
                        'min': min(values), 'max': max(values)}
                  for key, values in sorted(decode.items())}
    if valid_window and not prefill:
        warnings.append('no prefill batch token counters in the profiling window')
    if valid_window and not decode:
        warnings.append('no decode batch counters in the profiling window')
    return {
        'arm': name, 'label': 'rig smoke, not y', 'root': str(root),
        'serving_gpus': metric(result.get('num_gpus'), source, 'official aggregate num_gpus, including P and D'),
        'tok_s_per_gpu': metric(throughput, source, 'request_metrics.throughput.per_gpu.total_tput_tps; input + output over all serving GPUs'),
        'ttft_p90_s': metric(ttft, source, 'request_metrics.latency.ttft.p90, seconds'),
        'failed_requests': metric(all_failed, source, 'request_accounting.records_error_dropped; exported warmup + profiling errors; credit cancellations may have no record'),
        'failed_measured_requests': metric(measured_failed, source, 'records_total - records_warmup_dropped - records_profiled; exported profiling errors; credit cancellations reported separately'),
        'failed_warmup_requests': metric(warmup_failed, source, 'records_error_dropped - failed_measured_requests; errored warmup rows count in both official dropped counters'),
        'cancelled_requests': metric(all_cancelled, [source for receipt in phases.values() for source in receipt['source']],
            'sum of final warmup and profiling cancelled credit counters; may be omitted from exported records'),
        'cancelled_measured_requests': metric(cancelled['profiling'], phases['profiling']['source'],
            'Phase profiling complete cancelled counter, including benchmark-grace cancellation'),
        'cancelled_warmup_requests': metric(cancelled['warmup'], phases['warmup']['source'],
            'Phase warmup complete cancelled counter'),
        'phase_completion': phases,
        'warmup_requests': metric(warmup_rows, source, 'request_accounting.records_warmup_dropped, including warmup errors'),
        'successful_profiled_requests': metric(profiled, source, 'request_accounting.records_profiled, fallback num_requests_successful'),
        'zero_failed_requests_proven': zero_failure_verdict(all_failed, profiled, list(phases.values())),
        'zero_failed_measured_requests_proven': zero_failure_verdict(measured_failed, profiled, [phases['profiling']]),
        'zero_failed_warmup_requests_proven': zero_failure_verdict(warmup_failed, warmup_rows, [phases['warmup']]),
        'zero_failure_verdict_definition': 'requires exported errors=0, nonempty records, and unambiguous final phase errors=0/cancelled=0/was_cancelled=false; missing final receipts yield null',
        'replay_cli': replay,
        'boot_cache': boot_cache_receipts(root),
        'official_server_cache_hit_fraction': metric(
            nested(result, 'server_metrics', 'cache', 'overall_cache_hit_rate'), source,
            'official server_metrics.cache.overall_cache_hit_rate; server aggregate scope, not guaranteed prefill-only; SGLang adapter uses cached_tokens/prompt_tokens or cache_hit_rate gauge fallback'),
        'official_cached_tokens_by_source': metric(
            nested(result, 'server_metrics', 'cache', 'cached_tokens_by_source'), source,
            'official server_metrics.cache.cached_tokens_by_source; keep separate from scheduler-window token counts'),
        'prefill_cached_token_fraction': metric(cache_fraction, list(selected),
            'sum(#cached-token) / sum(#new-token + #cached-token), profiling window, PP0 only when PP is labelled',
            new_tokens=total_new if selected else None, cached_tokens=total_cached if selected else None),
        'prefill_per_rank': per_prefill,
        'decode_running_batch': metric(per_decode or None, list(decode), '#running-req sampled from decode logs within profiling window'),
        'window': {'start_epoch': start, 'end_epoch': end, 'source': window_source,
                   'definition': 'AIPerf profiling aggregate boundaries, as consumed by the pinned InferenceX agentic/power_adapter.py build_power_window; warmup records excluded by agentic/artifacts.py',
                   'log_utc_offset': str(tz) if tz is not None else None,
                   'log_timezone_source': timezone_source},
        'log_evidence': dict(consumed), 'excerpted_worker_logs': excerpted, 'warnings': warnings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', action='append', required=True, help='LABEL=individual arm result directory')
    parser.add_argument('--windows', type=Path, help='JSON mapping LABEL to start/end ISO8601 or epoch and source')
    parser.add_argument('--log-utc-offset', default='auto',
                        help='auto reads agentic_power_timezone_offset.txt; or explicit timezone of naive SGLang timestamps')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    tz = None if args.log_utc_offset == 'auto' else parse_offset(args.log_utc_offset)
    overrides = json.loads(args.windows.read_text()) if args.windows else {}
    arms = [read_arm(name, path, overrides.get(name), tz)
            for name, path in (item.split('=', 1) for item in args.arm)]
    # Only repeated native arms get a descriptive median/range; one Atrium run is
    # not claimed to establish a speedup or satisfy three repetitions.
    native = [arm for arm in arms if arm['arm'].startswith('native')]
    repeated = {}
    for key in ('tok_s_per_gpu', 'ttft_p90_s'):
        values = [arm[key]['value'] for arm in native if isinstance(arm[key]['value'], (int, float))]
        repeated[key] = {'n': len(values), 'median': statistics.median(values) if values else None,
                         'min': min(values) if values else None, 'max': max(values) if values else None,
                         'status': 'descriptive only; three repetitions required for a performance claim'}
    data = {'label': 'rig smoke, not y', 'arms': arms, 'native_repeat_summary': repeated}
    text = json.dumps(data, indent=2, sort_keys=True) + '\n'
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
