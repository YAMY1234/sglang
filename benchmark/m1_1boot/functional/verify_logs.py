#!/usr/bin/env python3
"""Recompute the functional proof from copied complete logs."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from proof import read_logs, validate

parser = argparse.ArgumentParser()
parser.add_argument('--evidence', required=True)
parser.add_argument('--out', required=True)
args = parser.parse_args()
root = Path(args.evidence)
result = json.loads((root/'RESULT.json').read_text())
proof = validate(result, read_logs(root))
if not result.get('passed'):
    proof['issues'].append('harness did not pass: '+str(result.get('error')))
    proof['passed'] = False
Path(args.out).write_text(json.dumps(proof, indent=2)+'\n')
print(json.dumps({'passed': proof['passed'], 'issues': proof['issues']}))
raise SystemExit(0 if proof['passed'] else 1)
