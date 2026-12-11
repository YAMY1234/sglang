#!/usr/bin/env python3
"""Run the unchanged descriptive c37 reader against the finalized evidence read."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
source = HERE / 'accuracy/read_c37.py'
spec = importlib.util.spec_from_file_location('frozen_c37', source)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
runs = {
    'v1': HERE.parents[1] / 'v1acc/final-evidence/accuracy-runs/final',
    'v2': HERE / 'evidence/accuracy-runs/final',
}
output = {
    'scope': 'Descriptive T2/c37.t2 and TT.r1/c37.t2 comparison. Each experiment uses its own registered OFF/OFF floor. V2 uses the complete-evidence frozen read; the initial NO READ is retained separately.',
    'source_reader_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'experiments': {},
}
for mode, run in runs.items():
    result_path = run / ('read-complete-evidence/result.json' if mode == 'v2' else 'read/result.json')
    raw = result_path.read_bytes()
    result = json.loads(raw)
    assert not result['invalid'], result['invalid']
    output['experiments'][mode] = {
        'read': {'path': str(result_path), 'sha256': hashlib.sha256(raw).hexdigest(), 'verdict': result['verdict']},
        'cases': [reader.read_case(run, mode, name, result) for name in ('T2', 'TT.r1')],
    }
out = HERE / 'c37-comparison.json'
out.write_text(json.dumps(output, indent=2) + '\n')
print(out)
