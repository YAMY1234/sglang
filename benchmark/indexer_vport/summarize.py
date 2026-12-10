#!/usr/bin/env python3
"""Render idx-vport JSONL evidence as Markdown without mixing devices or modes."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import statistics


def fmt(value, digits=4):
    return '—' if value is None else f'{value:.{digits}f}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('files', nargs='+', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--all-capture-rows', action='store_true', help='include per-file capture tables in addition to pooled aggregates')
    a = p.parse_args()
    groups = collections.defaultdict(list)
    overlaps = []
    aggregates = []
    errors = []
    for path in a.files:
        env = {}
        for line_no, line in enumerate(path.read_text().splitlines(), 1):
            if not line.startswith('{'):
                continue
            row = json.loads(line)
            if row.get('part') == 'environment':
                env = row
            elif row.get('part') == 'summary':
                key = (env.get('gpu_uuid'), env.get('gpu'), env.get('cluster'), row.get('execution'))
                groups[key].append((row, path, line_no))
            elif row.get('part') == 'overlap':
                overlaps.append((row, path, line_no, env))
            elif row.get('part') == 'overlap_aggregate':
                aggregates.append((row, path, line_no, env))
            elif row.get('part') == 'error':
                errors.append((row, path, line_no))
    lines = []
    for (uuid, gpu, cluster, execution), entries in groups.items():
        lines.extend([f'GPU: {gpu}; cluster: {cluster}; UUID: `{uuid}`; execution: {execution}.', '',
                      '| shape / kind | arm | median ms | min–max ms | reps | cycles/pair/SM | MHz | W / cap W | evidence |',
                      '|---|---|---:|---:|---:|---:|---:|---:|---|'])
        by_case = collections.defaultdict(dict)
        for row, path, line_no in entries:
            by_case[(row['shape'], row['kind'])][row['arm']] = row
            lines.append(f"| {row['shape']} / {row['kind']} | {row['arm']} | {fmt(row['median_ms'])} | "
                         f"{fmt(row['min_ms'])}–{fmt(row['max_ms'])} | {row['reps']} | "
                         f"{fmt(row.get('median_cycles_per_pair_per_sm'))} | {fmt(row.get('median_clock_mhz'), 0)} | "
                         f"{fmt(row.get('median_power_w'), 0)} / {fmt(row.get('power_limit_w'), 0)} | `{path}:{line_no}` |")
        lines.extend(['', '| shape / kind | port | layer gain ms | 3-layer stage gain ms (estimate) | versus served |',
                      '|---|---|---:|---:|---|'])
        for (shape, kind), arms in by_case.items():
            if 'served' not in arms:
                continue
            served = arms['served']
            for mode in ('vport1', 'vport2'):
                candidate = arms.get(mode + '_total')
                if candidate is None:
                    continue
                gain = served['median_ms'] - candidate['median_ms']
                tied = max(served['min_ms'], candidate['min_ms']) <= min(served['max_ms'], candidate['max_ms'])
                verdict = 'tied' if tied else ('faster' if gain > 0 else 'slower')
                lines.append(f'| {shape} / {kind} | {mode} | {fmt(gain)} | {fmt(3 * gain)} | {verdict} |')
        lines.append('')
    if aggregates:
        lines.extend(['| capture group | arm | reference | pooled min / p1 / mean | rows / chunks | normalized-gate proxy chunks | evidence |',
                      '|---|---|---|---:|---:|---:|---|'])
        for row, path, line_no, env in aggregates:
            if row['category'] not in ('all', 'gate_source', 'layer', 'prompt'):
                continue
            lines.append(f"| {row['category']}:{row['group']} | {row['arm']} | {row['reference']} | "
                         f"{fmt(row['min'])} / {fmt(row['p1'])} / {fmt(row['mean'])} | "
                         f"{row['rows']} / {row['chunks']} | {row['proxy_chunks']} | "
                         f"`{path}:{line_no}` ({env.get('gpu')}, {env.get('cluster')}) |")
        lines.extend(['', 'Pooled p1 uses all integer per-row intersections and linear interpolation; per-file percentiles are not averaged.', ''])
    displayed_overlaps = overlaps if a.all_capture_rows else [row for row in overlaps if row[0]['kind'] != 'real_capture_reconstructed']
    if displayed_overlaps:
        lines.extend(['| shape / kind | arm | reference | min / p1 / mean | rows checked | coverage / raw gates | evidence |',
                      '|---|---|---|---:|---:|---|---|'])
        for row, path, line_no, env in displayed_overlaps:
            value = row['overlap']
            lines.append(f"| {row['shape']} / {row['kind']} | {row['arm']} | {row['reference']} | "
                         f"{fmt(value['min'])} / {fmt(value['p1'])} / {fmt(value['mean'])} | "
                         f"{row['checked_rows']} / {row['total_rows']} | {'partial' if row['partial'] else 'all input rows'}; "
                         f"{'missing raw-weight proxy' if row.get('missing_raw_weight_proxy') else 'raw weights available'} | "
                         f"`{path}:{line_no}` ({env.get('gpu')}, {env.get('cluster')}) |")
        lines.extend(['', 'FP32 reference uses original BF16 q/k with TF32 off; V1 keys are reencoded from the served FP8 store.',
                      'I2 MX4A comparison: 0.794 / 0.791 from CHECKPOINT.md item 3; different input populations. Accuracy pending.', ''])
    if errors:
        lines.append('Incomplete runs:')
        lines.append('')
        for row, path, line_no in errors:
            lines.append(f"- `{path}:{line_no}`: {row['error']}")
    result = '\n'.join(lines) + '\n'
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(result)
    else:
        print(result, end='')


if __name__ == '__main__':
    main()
