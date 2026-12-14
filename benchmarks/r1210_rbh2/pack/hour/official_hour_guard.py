#!/usr/bin/env python3
"""Log-only S21R hour acceptance. Missing evidence is NOT COUNTED; no GPU actions.

Run on the Rhea login node or inside the benchmark callback. --watch tails only
Lustre log files, records standstill observations, and exits at client complete.
The result is a counting readout, never a performance or accuracy launch gate.
"""
import argparse
import datetime as dt
import json
import gzip
import math
from pathlib import Path
import re
import sys
import time

NCCL_REF = {'NCCL_IB_GID_INDEX': '3', 'NCCL_IB_SL': '1', 'NCCL_IB_TC': '96',
            'NCCL_IB_HCA': 'roce_vf0_r1::0:0,roce_vf0_r2::1:0,roce_vf0_r3::2:0,roce_vf0_r4::3:0,roce_vf1_r1::0:1,roce_vf1_r2::1:1,roce_vf1_r3::2:1,roce_vf1_r4::3:1'}
START = re.compile(r'(\d\d:\d\d:\d\d\.\d+).*Phase profiling \(profiling\) started.*target: ([\d.]+)s')
COMPLETE = re.compile(r'Phase profiling \(profiling\) complete.*completed=([\d,]+).*errors=([\d,]+).*elapsed=([\d.]+)s')
REALTIME = re.compile(r'\[realtime (\d+(?::\d\d){1,2}) profiling\]')
DONE = re.compile(r'done=([\d,]+)')
DEC = re.compile(r'^\[([^]]+) DP\d+ TP\d+ EP\d+\] Decode batch, #running-req: (\d+)')
RANK = re.compile(r'\bPP([0-7])\]')
FAULT = re.compile(r'ATRIUM_SGL P load batch.*(reads still in flight|load thread is stuck)|ATRIUM_SGL mover.*(could not be made in .* tries:|cannot connect to .*reads and writes naming it fail)')
EXTERNAL = ('lineage', 'starttime-diff', 'fix-fence', 'partition', 'cow-m2', 'void-guard')


def text(path):
    return path.read_text(errors='replace')


def tail(path, size=256 * 1024):
    with path.open('rb') as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - size))
        return stream.read().decode(errors='replace')


def seconds(token):
    value = 0
    for item in token.split(':'):
        value = value * 60 + int(item)
    return value


def client_files(logs):
    return [logs / 'benchmark.out']


def progress_pairs(bench):
    pairs, stamp = [], None
    for line in bench.splitlines():
        match = REALTIME.search(line)
        if match:
            stamp = seconds(match.group(1))
        done = DONE.search(line)
        if done and stamp is not None:
            pairs.append((stamp, int(done.group(1).replace(',', ''))))
            stamp = None
    return sorted(pairs)


def watch(args):
    """Adapted log predicates from served_watch_v10; no remote calls or actions."""
    last_done, rt_inc, rt_last, wall_line = -1, None, None, None
    decode, t0_wall = {}, None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('a', buffering=1) as output:
        while True:
            now = time.time()
            bench = '\n'.join(tail(path) for path in client_files(args.logs) if path.exists())
            if getattr(args, 'observe', None):
                args.observe(now, bench)
            for rt, done in progress_pairs(bench):
                if rt_last is not None and rt < rt_last:
                    continue
                if done > last_done:
                    last_done, rt_inc = done, rt
                if rt_last != rt:
                    wall_line = now
                rt_last = rt
                if t0_wall is None:
                    t0_wall = now - rt
            # This is the same client's own profiling clock as the S21R catcher.
            client_stall = 0.0
            if None not in (rt_inc, rt_last, wall_line) and last_done > 0:
                client_stall = rt_last - rt_inc
                if now - wall_line > 180:
                    client_stall += now - wall_line
            for path in sorted(args.logs.glob('*_decode_w*.out')):
                lines = [line for line in tail(path).splitlines() if DEC.match(line)]
                if not lines:
                    continue
                line = lines[-1]
                match = DEC.match(line)
                signature, running = match.group(1), int(match.group(2))
                old = decode.get(path.name)
                decode[path.name] = (signature, now if old is None or old[0] != signature else old[1], running)
            stalls = {name: now - value[1] if value[2] >= 2 else 0 for name, value in decode.items()}
            complete = bool(COMPLETE.search(bench))
            inside = rt_last is not None and rt_last <= getattr(args,'duration',3600) and not complete
            row = dict(epoch=now, profiling_seconds=rt_last, done=last_done, inside=inside,
                       client_stall_s=client_stall, decode_stall_s=stalls, complete=complete,
                       status='ALERT' if inside and (client_stall is not None and client_stall >= 120 or any(v >= 120 for v in stalls.values())) else 'OBSERVATION')
            output.write(json.dumps(row, sort_keys=True) + '\n')
            if complete:
                return 0
            time.sleep(args.interval)


def readout(args):
    checks = []
    duration = getattr(args, 'duration', 3600)
    if duration not in (1200,3600):
        raise ValueError('Unexpected profiling duration')

    def add(name, ok, evidence, missing=False):
        checks.append(dict(name=name, status='PASS' if ok else ('MISSING' if missing else 'FAIL'), evidence=evidence))

    manifest = json.loads(text(args.manifest)) if args.manifest.exists() else {}
    windows = manifest.get('windows', [])
    window = windows[0] if len(windows) == 1 else {}
    start, end = window.get('start'), window.get('end')
    interval_ok = isinstance(start, (int, float)) and isinstance(end, (int, float)) and math.isfinite(start) and math.isfinite(end) and abs(end - start - duration) <= 1
    add(f'one-{duration}s-window', interval_ok and len(windows) == 1, {'manifest': str(args.manifest), 'windows': windows}, not windows)
    bench_paths = client_files(args.logs)
    bench_path = bench_paths[0]
    bench = '\n'.join(text(path) for path in bench_paths if path.exists())
    starts, completes = START.findall(bench), COMPLETE.findall(bench)
    # The callback may print more than one literal record; distinct client T0s
    # must never be collapsed to a successful hour.
    starts = list(dict.fromkeys(starts))
    add('client-target-complete', len(starts) == 1 and float(starts[0][1]) == duration and bool(completes) and float(completes[-1][2]) >= duration,
        {'file': str(bench_path), 'starts': starts, 'completes': completes}, not starts or not completes)
    if interval_ok and starts:
        client_tod = starts[0][0]
        offset = manifest.get('log_utc_offset_seconds', args.log_utc_offset)
        stamped = dt.datetime.fromtimestamp(start - offset, dt.timezone.utc).strftime('%H:%M:%S.%f')
        def tod(s):
            h, m, sec = s.split(':'); return 3600 * int(h) + 60 * int(m) + float(sec)
        mismatch = abs(tod(client_tod) - tod(stamped))
        mismatch = min(mismatch, abs(86400 - mismatch))
        add('client-line-T0', mismatch <= 1, {'client': client_tod, 'manifest': stamped, 'delta_s': mismatch})
    else:
        add('client-line-T0', False, 'missing client line or manifest epoch', True)

    named_exports = manifest.get('client_exports', [])
    if named_exports:
        exports = [args.logs / Path(name).relative_to('/logs') if name.startswith('/logs/') else Path(name) for name in named_exports]
    else:
        exports = list((args.logs / 'n9-client-c960').rglob('profile_export.jsonl')) if (args.logs / 'n9-client-c960').exists() else [args.logs / 'agentic/aiperf_artifacts/profile_export.jsonl']
    add('one-original-client-export', len(exports) == 1, [str(path) for path in exports], not exports)
    export = exports[0] if len(exports) == 1 else args.logs / '__missing_original_export__'
    bins, ttfts, errors, total, malformed = [0] * (duration//600), [], 0, 0, 0
    if export.exists() and interval_ok:
        opener = gzip.open if export.suffix == '.gz' else open
        with opener(export, 'rt', errors='strict') as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                    md, metrics = record.get('metadata') or {}, record.get('metrics') or {}
                    if md.get('benchmark_phase') != 'profiling':
                        continue
                    total += 1
                    if record.get('error'):
                        errors += 1
                        continue
                    timestamp = float(md['request_start_ns']) / 1e9
                    value = metrics.get('time_to_first_token', {}).get('value')
                    if value is not None:
                        value = float(value) / 1000
                        if not math.isfinite(value) or value < 0:
                            raise ValueError('bad TTFT')
                        ttfts.append(value)
                    if start <= timestamp < end and value is not None:
                        bins[min(len(bins)-1, int((timestamp - start) // 600))] += 1
                except (ValueError, TypeError, KeyError):
                    malformed += 1
    ttfts.sort()
    p90 = ttfts[min(len(ttfts) - 1, int(.9 * len(ttfts)))] if ttfts else None
    add(f'{len(bins)}x600s-bins', all(bins) and not malformed, {'file': str(export), 'bins': bins, 'malformed': malformed}, not export.exists())
    add('whole-run-TTFT-p90-le-10s', p90 is not None and p90 <= 10 and not malformed,
        {'seconds': p90, 'records': len(ttfts), 'method': 'collect_arm sorted[floor(0.9*n)] on successful profiling records'}, not ttfts)
    reported_errors = int(completes[-1][1].replace(',', '')) if completes else None
    reported_n = int(completes[-1][0].replace(',', '')) if completes else 0
    error_ratio = max(errors / total if total else 1, reported_errors / max(1, reported_n + reported_errors) if reported_errors is not None else 1)
    add('client-error-le-1pct', bool(total) and error_ratio <= .01 and not malformed,
        {'fraction': error_ratio, 'export_errors': errors, 'export_profiling': total, 'complete_errors': reported_errors}, not total)

    cow, nograph, kv, faults = set(), set(), {}, []
    prefill_files = sorted(args.logs.glob('*_prefill_w*.out'))
    for path in prefill_files:
        worker = re.search(r'_prefill_w(\d+)', path.name).group(1)
        with path.open(errors='replace') as stream:
            for number, line in enumerate(stream, 1):
                rank = RANK.search(line)
                key = (worker, int(rank.group(1))) if rank else None
                if key and 'HiCache: Mamba COW copies per layer behind load-back' in line:
                    cow.add(key)
                if key and "Disable prefill CUDA graph because cuda_graph_config resolved prefill.backend='disabled'" in line:
                    nograph.add(key)
                found = re.search(r'max_total_num_tokens[ =:]+(\d+)', line)
                if key and found:
                    kv[key] = int(found.group(1))
                if FAULT.search(line):
                    faults.append(dict(file=str(path), line=number, text=line.strip()[:400]))
    required = {(str(w), s) for w in range(2) for s in range(8)}
    add('COW-16-stages', cow == required, {'seen': sorted(cow)}, not cow)
    add('prefill-CUDA-graph-off-16-stages', nograph == required, {'seen': sorted(nograph)}, not nograph)
    add('prefill-KV-16-stages', set(kv) == required and all(10500000 <= n <= 10720000 for n in kv.values()),
        {'tokens': {f'w{k[0]}PP{k[1]}': v for k, v in kv.items()}}, not kv)
    add('prefill-no-critical-READ-fault', len(prefill_files) == 4 and not faults, {'files': len(prefill_files), 'hits': faults}, not prefill_files)

    configs, bad = sorted(args.logs.glob('*_config.json')), []
    for path in configs:
        try:
            obj = json.loads(text(path))  # reject even parseable JSON tails
            env = obj['environment']
            values = {k: v for k, v in env.items() if k.startswith('NCCL_IB_')}
            if values != getattr(args, 'nccl', NCCL_REF):
                bad.append({'file': str(path), 'values': values})
        except (ValueError, KeyError, TypeError) as exc:
            bad.append({'file': str(path), 'error': str(exc)})
    add('NCCL-IB-EQUAL-SITE', len(configs) == 8 and not bad, {'files': len(configs), 'reference': getattr(args, 'nccl', NCCL_REF), 'bad': bad}, not configs)
    config = args.logs.parent / 'config.yaml'
    lock = args.logs.parent / 'recipe.lock.yaml'
    if not config.exists():
        config = args.logs / 'config.yaml'
    x2_missing = [str(p) for p in (config, lock) if not p.exists()]
    if not any(path.exists() for path in bench_paths):
        x2_missing += [str(path) for path in bench_paths]
    x2 = any('ARIA_AIPERF_NOCONTENT_RAW' in text(p) for p in (config, lock) if p.exists()) or 'ARIA_AIPERF_NOCONTENT_RAW' in bench
    checks_aiperf = [line for line in bench.splitlines() if line.startswith("ARIA agentx: aiperf's ")]
    x2 = x2 or '; X2:' in bench or any('src/aiperf/records/record_processor_service.py' in line for line in checks_aiperf)
    add('X2-NOT-ACTED', not x2 and not x2_missing and bool(checks_aiperf), {'missing': x2_missing, 'aiperf_checks': checks_aiperf, 'acted': x2}, bool(x2_missing) or not checks_aiperf)

    watch_file = args.proofs / 'guard-live.jsonl'
    polls = [json.loads(line) for line in text(watch_file).splitlines()] if watch_file.exists() else []
    observed = [p for p in polls if p.get('inside')]
    bounded = sorted([p['epoch'] for p in observed if interval_ok and start <= p['epoch'] <= end])
    coverage = bool(bounded) and bounded[0] <= start + 90 and bounded[-1] >= end - 90 and max([b-a for a,b in zip(bounded, bounded[1:])] or [0]) <= 90
    bad_polls = [p for p in observed if p.get('status') == 'ALERT' or p.get('client_stall_s') is None or len(p.get('decode_stall_s', {})) != 4]
    add('no-120s-standstill-own-watcher', coverage and not bad_polls,
        {'file': str(watch_file), 'polls': len(observed), 'coverage': coverage, 'bad_polls': bad_polls[:10]}, not polls)
    for name in EXTERNAL:
        path = args.proofs / (name + '.json')
        proof = json.loads(text(path)) if path.exists() else {}
        same_run = proof.get('logs') == str(args.logs)
        add(name, proof.get('status') == 'PASS' and same_run and bool(proof.get('evidence')),
            {'file': str(path), 'proof': proof}, not proof)
    ok = duration==3600 and all(check['status'] == 'PASS' for check in checks)
    return dict(schema='n9hour-counted-guard/1', status='COUNTED_GUARDS_PASS' if ok else 'NOT_COUNTED',
                logs=str(args.logs), checks=checks, counted=ok,
                note='No guard changes, stops or releases a run. Accuracy is a separate non-gating readout.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--proofs', type=Path)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--interval', type=float, default=40)
    parser.add_argument('--log-utc-offset', type=int, default=28800)
    args = parser.parse_args()
    if args.proofs is None:
        args.proofs = args.manifest.parent / 'counted-guards'
    if args.watch:
        if args.output is None:
            args.output = args.proofs / 'guard-live.jsonl'
        if not 1 <= args.interval <= 60:
            parser.error('--interval must be 1..60 seconds')
        return watch(args)
    try:
        report = readout(args)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        report = dict(schema='n9hour-counted-guard/1', status='NOT_COUNTED', counted=False, error=str(exc))
    rendered = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end='')
    return 0 if report['counted'] else 3


if __name__ == '__main__':
    sys.exit(main())
