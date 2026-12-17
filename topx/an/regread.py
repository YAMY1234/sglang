"""regread.py RUN [RUN...] (desktop): read a registered 2-boot tp4mb run (topx/runs/RUN/results.jsonl on Rhea).
Prints per-arm step_ms reps 1-3, their mean, x = 1000*2.32/(r*step) at r 1.05 and 1.037, and A - B."""
import json
import subprocess
import sys

G = '/home/yangminl/Documents/Projects/gpu-pool/bin/gpool-ssh'
Y = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis'
for run in sys.argv[1:]:
    out = subprocess.run([G, 'rhea', f'cat {Y}/topx/runs/{run}/results.jsonl; ls {Y}/topx/runs/{run}'],
                         capture_output=True, text=True, timeout=90).stdout
    arms = {}
    for line in out.splitlines():
        if not line.startswith('{'):
            continue
        d = json.loads(line)
        if d.get('kind') == 'pass' and d.get('rep', 0) >= 1:
            arms.setdefault(d['arm'], []).append(d['step_ms'])
    print(run, 'DONE' if '\nDONE' in '\n' + out else 'not DONE')
    m = {}
    for a, v in arms.items():
        m[a] = sum(v) / len(v)
        print(f'  {a}: reps {" / ".join(f"{x:.4f}" for x in v)} mean {m[a]:.4f}  '
              f'x {2320 / (1.05 * m[a]):.1f} @r1.05, {2320 / (1.037 * m[a]):.1f} @r1.037')
    if 'g+A' in m and 'g+B' in m:
        print(f'  A - B = {m["g+A"] - m["g+B"]:+.4f}')
