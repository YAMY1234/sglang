#!/usr/bin/env python3
"""Compare c1024 and c1100 engine windows on the same live S21R servers."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine
import decode_extract


def start_epoch(value):
    try:
        return float(value)
    except ValueError:
        return dt.datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def ranges(start, seconds):
    cuts = [(0, seconds)]
    if seconds > 900:
        cuts.append((seconds - 900, seconds))
    return {f'{left}-{right}': {'offset_s': [left, right], 'start_epoch': start + left,
                                'end_epoch': start + right, 'decode': {}, 'prefill': {}}
            for left, right in cuts}


def read_prefill(logs, windows):
    pp0 = {}
    for path in engine.paths(logs, '*_prefill_w*.out'):
        worker, stage_pid, queue, diags = engine.pp_source(path)
        if stage_pid is not None:
            pp0[stage_pid] = str(worker)
        for win in windows:
            start, end = win['start_epoch'], win['end_epoch']
            native = engine.window_queue(queue, start, end)
            intervals = [r for r in diags if start <= r[0] < end]
            if not native['forwards'] and not intervals:
                continue
            passes = sum(r[3] for r in intervals)
            win['prefill'][str(worker)] = {
                'native_queue': native, 'log_source': str(path), 'scheduler_passes': passes,
                'requests_per_pass': engine.ratio(sum(r[1] for r in intervals), passes),
                'nonempty_pass_pct': engine.pct(sum(r[2] for r in intervals), passes),
            }
    for path in sorted((logs / 'ppdiag').rglob('fwd-pp0-*.csv*')):
        match = re.fullmatch(r'fwd-pp0-(\d+)\.csv(?:\.gz)?', path.name)
        if not match or (path.suffix == '.gz' and path.with_suffix('').is_file()):
            continue
        pid = int(match[1])
        if pid not in pp0:
            continue
        rows = engine.fwd_data(path)
        for win in windows:
            start, end = win['start_epoch'], win['end_epoch']
            subset = [r for r in rows if start <= r[0] < end]
            if not subset:
                continue
            queues = [r[2] for r in subset]
            data = win['prefill'].setdefault(pp0[pid],{})
            data.update(duty_pct=sum(r[1] for r in subset) / (10 * (end - start)),
                        forwards=len(subset), queue_mean=engine.avg(queues), queue_p90=engine.p90(queues),
                        nonempty_forward_pct=engine.pct(sum(q > 0 for q in queues), len(queues)),
                        stage_pid=pid, csv_source=str(path))


def read_decode(logs, epoch, windows):
    streams, _, _, sources = decode_extract.load(engine.paths(logs, '*_decode_w*.out'), epoch, engine.LOCAL_PST)
    for win in windows:
        start, end = win['start_epoch'] - epoch, win['end_epoch'] - epoch
        for key, rows in sorted(streams.items()):
            dp, tp, ep, path = key
            if str(dp) in win['decode']:
                continue
            row = engine.pressure(rows, start, end)
            if row:
                row.update(tp=tp, ep=ep, source=path)
                win['decode'][str(dp)] = row
    return sources


def compare(logs, w1_t0, w1_s, w2_t0, w2_s):
    outer = {'c1024': ranges(w1_t0, w1_s), 'c1100': ranges(w2_t0, w2_s)}
    windows = [w for group in outer.values() for w in group.values()]
    sources = read_decode(logs, w1_t0, windows)
    read_prefill(logs, windows)
    return {'logs': str(logs), 'updated': dt.datetime.now(dt.timezone.utc).isoformat(),
            'decode_files': sources, 'windows': outer}


def show(data):
    lines = ['| Engine measure | c1024 full | c1024 final 900 s | c1100 full | c1100 final 900 s |',
             '|---|---:|---:|---:|---:|']
    columns = []
    for name in ('c1024', 'c1100'):
        group = list(data['windows'][name].values())
        columns += [group[0], group[-1] if group[-1]['offset_s'][1] - group[-1]['offset_s'][0] == 900 else None]
    rows = [('Profiling interval, seconds after T0', 'offset', '', 0),
            ('D running requests, time-weighted DP0/1/2/3', 'decode', 'mean_running_time_weighted', 2),
            ('PP0 queue, requests per scheduler pass P0/P1', 'prefill', 'requests_per_pass', 2),
            ('PP0 queue, requests per forward P0/P1', 'prefill', 'queue_mean', 2),
            ('PP0 passes with a nonempty queue, % P0/P1', 'prefill','nonempty_pass_pct', 2),
            ('PP0 CUDA-event forward duty, % P0/P1', 'prefill', 'duty_pct', 2)]
    for label, role, field, decimals in rows:
        cells = []
        for w in columns:
            if w is None:
                cells.append('unavailable')
            elif role == 'offset':
                cells.append('–'.join(str(e) for e in w['offset_s']))
            else:
                n = 4 if role == 'decode' else 2
                vals = [w[role].get(str(i), {}).get(field) for i in range(n)]
                cells.append(' / '.join(f'{v:.{decimals}f}' if v is not None else 'unavailable' for v in vals))
        lines.append('| ' + ' | '.join([label] + cells) + ' |')
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    cmd = ap.add_subparsers(dest='action', required=True)
    rd = cmd.add_parser('read')
    rd.add_argument('--logs', type=Path, required=True, help='original controller native worker logs, shared across both clients')
    rd.add_argument('--w1-t0', type=start_epoch, required=True)
    rd.add_argument('--w1-duration', type=int, default=3600)
    rd.add_argument('--w2-t0', type=start_epoch, required=True)
    rd.add_argument('--w2-duration', type=int, required=True)
    fmt = cmd.add_parser('table')
    fmt.add_argument('json', type=Path)
    a = ap.parse_args()
    if a.action == 'read':
        if min(a.w1_duration,a.w2_duration) <= 0:
            ap.error('profiling durations must be positive')
        json.dump(compare(a.logs.resolve(),a.w1_t0,a.w1_duration,a.w2_t0,a.w2_duration),sys.stdout,
                  separators=(',',':'),allow_nan=False)
        print()
    else:
        print(show(json.loads(a.json.read_text())))
