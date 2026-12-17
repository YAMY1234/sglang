#!/usr/bin/env python3
"""g1merge.py OUT.jsonl REG_RESULTS.jsonl[:POS] BASE_RESULTS.jsonl[:POS] (TEP8B, runs on Hecate): cross-run G1c input for
topx/an/g1pm.py: g1c records of REG at POS (default 0) become pos 0, BASE at POS (default 0) become pos 1. Prints counts."""
import json
import sys


def take(spec, newpos):
    path, _, pos = spec.partition(':')
    pos = int(pos or 0)
    out = []
    for line in open(path):
        if line.startswith('{'):
            r = json.loads(line)
            if r.get('kind') == 'g1c' and r['pos'] == pos:
                r['pos'] = newpos
                out.append(r)
    return out


reg, base = take(sys.argv[2], 0), take(sys.argv[3], 1)
assert len(reg) == len(base) and reg, (len(reg), len(base))
with open(sys.argv[1], 'w') as f:
    for r in reg + base:
        f.write(json.dumps(r) + '\n')
print('g1merge', len(reg), 'prompts', sys.argv[2], 'vs', sys.argv[3])
