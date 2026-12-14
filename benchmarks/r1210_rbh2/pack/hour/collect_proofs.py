#!/usr/bin/env python3
"""Read-only log reductions for rb9; writes only named proof artifacts.

Run on the site login node: --run PACKAGE --logs LOGS
--proofs OUTPUT. Does not contact nodes, send requests, or invoke Slurm/gpool.
Missing start-time classification/lineage remains NOT COUNTED for review.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s21_readonly as s21


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--proofs', type=Path, required=True)
    args = parser.parse_args()
    args.proofs.mkdir(parents=True, exist_ok=True)

    def save(name, ok, evidence):
        path = args.proofs / (name + '.json')
        path.write_text(json.dumps(dict(status='PASS' if ok else 'NOT_COUNTED', logs=str(args.logs), evidence=evidence), indent=2) + '\n')

    selected = []
    wanted = re.compile(r'Load weight end|KV Cache is allocated|Mamba Cache is allocated|max_total_num_tokens=|PP CE push on PP')
    for path in sorted(args.logs.glob('*_prefill_w*.out')):
        with path.open(errors='replace') as stream:
            selected.extend(path.name + ':' + line for line in stream if wanted.search(line))
    ok, record = s21.pp_boot_proof(''.join(selected), s21.P9_PROOF)
    save('partition', ok, record)

    # Run the S21 M2 reader with PP0 PIDs proved by own-boot logs.
    workers = []
    for worker in range(2):
        candidates = []
        for path in args.logs.glob(f'*_prefill_w{worker}.out'):
            # Only startup lines are needed to bind a stack/csv PID to PP0.
            with path.open(errors='replace') as stream:
                start = ''.join(next(stream, '') for _ in range(5000))
            for csv in (args.logs / 'ppdiag').glob('fwd-pp0-*.csv'):
                pid = csv.stem.rsplit('-', 1)[-1]
                if re.search(r'\bpid=' + re.escape(pid) + r'\b', start) and (args.logs / 'ppdiag' / ('stacks-pp0-' + pid + '.txt')).exists():
                    candidates.append(path.name.split('_', 1)[0] + ':' + pid)
        if len(candidates) == 1:
            workers.append(candidates[0])
    if len(workers) == 2 and (args.logs.parent / 'logs').resolve() == args.logs.resolve():
        result = subprocess.run([sys.executable, '-I', '-B', str(HERE / 'm2_read.py'), str(args.logs.parent), 'rb9-score', *workers],
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
        (args.proofs / 'M2.txt').write_text(result.stdout)
        (args.proofs / 'M2.err').write_text(result.stderr)
        try:
            rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
            ref = [json.loads(line) for line in (HERE / 'S12A-M2.txt').read_text().splitlines() if line.startswith('{')]
            def metric(records, field):
                return sum(row['win']['t3'][field] for row in records) / 2
            complete = len(rows) == 2 and {row['w'] for row in rows} == {'w0', 'w1'}
            gates = complete and all(row.get('t0') is not None and row['win']['t3']['lines'] >= 1000
                and abs(row['win']['t3']['fwd_rows'] - row['win']['t3']['lines']) <= .01 * row['win']['t3']['lines']
                and 18.7 <= row['win']['t3']['hz'] <= 19.9 and row['win']['t3']['samples'] >= 20000
                and row['win']['t3']['busy'] >= .95 for row in rows)
            d1 = round(metric(rows, 'cow_ms') - metric(ref, 'cow_ms'), 4)
            d3 = round(metric(rows, 'linker_ms') - metric(ref, 'linker_ms'), 4)
            save('cow-m2', result.returncode == 0 and gates and d1 < 1.346 and d3 < 2.223,
                 dict(d1_ms=d1, d3_ms=d3, complete=complete, sampler_gates=gates, workers=workers,
                      raw=str(args.proofs/'M2.txt'), reference=str(HERE/'S12A-M2.txt'),
                      source='S21R key NOT COUNTED clause (5); same cow_word_v5 late-bin thresholds'))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            save('cow-m2', False, {'error': str(exc)})
    else:
        save('cow-m2', False, {'error': 'PP0 PID mapping or OUT/logs layout not uniquely readable', 'workers': workers})
    print('Historical partition and M2 proofs written.')


if __name__ == '__main__':
    main()
