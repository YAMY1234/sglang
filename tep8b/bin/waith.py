#!/usr/bin/env python3
"""waith.py RUNDIR [MAX_MIN] (TEP8B, desktop): wait for a t8ab2 2N run to reach READY / end / fail. One gpool-ssh call per
60 s (small text): run.log, the follower tail, READY / GREEDY / PASS lines and non-benign error lines of both server logs.
Exits 0 on READY (prints the state), 1 on ended / failure, 2 on timeout."""
import subprocess
import sys
import time

GS = "/home/yangminl/Documents/Projects/gpu-pool/bin/gpool-ssh"
rd = sys.argv[1]
mx = float(sys.argv[2]) if len(sys.argv) > 2 else 40
q = (f"cd {rd} 2>/dev/null || {{ echo NO_RUNDIR; exit 0; }}; cat run.log 2>/dev/null | cut -c1-250; tail -n 3 2n/follow.log 2>/dev/null "
     f"| cut -c1-250; grep -h -E 'READY|GREEDY|PASS|ARM_FAILED|DONE' mb.log step.log 2>/dev/null | cut -c1-200 | tail -4; "
     f"for f in */server.log */server-n1.log; do [ -e $f ] && echo \"$f $(wc -l < $f) lines; err $(grep -c -E 'Error|Traceback' $f)\" "
     f"&& grep -E 'Error|Traceback' $f | grep -v -E 'monokernels|minimax|load_plugins' | cut -c1-250 | tail -4; done")
t0 = time.time()
last = None
while time.time() - t0 < mx * 60:
    r = subprocess.run([GS, "--timeout", "60", "hecate", q], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    s = r.stdout.strip()
    if s != last:
        print(time.strftime("%H:%M:%S"), "\n" + s[-2500:], flush=True)
        last = s
    if "READY" in s:
        sys.exit(0)
    if "ended t8ab2" in s or "ARM_FAILED" in s or "OVL-FAILED" in s:
        sys.exit(1)
    time.sleep(60)
sys.exit(2)
