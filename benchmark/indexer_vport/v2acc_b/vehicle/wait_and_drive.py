#!/usr/bin/env python3
"""Wait for this boot's health receipt, then execute the registered three arms."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path('/v2acc')
parser = argparse.ArgumentParser()
parser.add_argument('--run', default='v2acc-final')
parser.add_argument('--out', default='final')
args = parser.parse_args()
run = root / 'runs' / args.run
deadline = time.monotonic() + 2400
while not (run / 'HEALTHY.json').exists():
    if list(run.glob('FAILED-*.json')):
        raise SystemExit('NO READ: server failed before accuracy traffic')
    if time.monotonic() >= deadline:
        raise SystemExit('NO READ: health deadline exceeded')
    time.sleep(5)
health = json.loads((run / 'HEALTHY.json').read_text())
cmd = [sys.executable, '-I', '-B', str(root / 'accuracy/drive.py'),
       '--endpoint', health['url'], '--control', str(root / 'control.json'),
       '--pack', str(root / 'pack'), '--out', str(root / 'accuracy-runs' / args.out),
       '--v2-ready-file', str(root / 'step1/PASS.json'), '--gate-timeout', '1800']
result = subprocess.run(cmd)
(root / ('client-' + args.out + '.RC')).write_text(str(result.returncode) + '\n')
raise SystemExit(result.returncode)
