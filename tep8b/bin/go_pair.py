#!/usr/bin/env python3
"""go_pair.py JOB N0,N1 TAG [S_MIN H_MIN] (TEP8B, desktop): the faithful TEP8H pair on one 2N job.
1. arm S: served TEP4 (tep8b/items/pS.env) on N0 alone, tep8b/bin/tep4ab8b.sh through hec1/bin/onnode.sh --wait
   (run dir $Y/topx/runs/tep8b-<TAG>S-<N0>, Slurm comment task=TEP8B-<TAG>S).
2. arm H: hybrid (tep8b/items/pH.env) on both nodes, TEP8L's tep8l/bin/go_t8ab2.py with HOLD_OWNER=TEP8B
   (run dir $Y/tep8l/runs/tep8b-<TAG>H-<N0>).
3. readout: tep8b/bin/cmp.py over both run dirs (one gpool-ssh call, small text) -> tep8b/results/<TAG>.txt."""
import os
import subprocess
import sys

GS = "/home/yangminl/Documents/Projects/gpu-pool/bin/gpool-ssh"
Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
LANE = "/home/yangminl/Documents/Projects/current/q38fn-rubin-solis"
job, nodes, tag = sys.argv[1:4]
smin = int(sys.argv[4]) if len(sys.argv) > 4 else 20
hmin = int(sys.argv[5]) if len(sys.argv) > 5 else 25
n0 = nodes.split(",")[0]
os.makedirs(f"{LANE}/tep8b/results", exist_ok=True)
log = open(f"{LANE}/tep8b/results/{tag}.txt", "a")


def out(s):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


rs = f"{Y}/topx/runs/tep8b-{tag}S-{n0}"
cmd = (f"bash {Y}/hec1/bin/onnode.sh --wait --hold-owner TEP8B {n0} {Y}/tep8b/onnode/{tag}S-{n0} env TEP4_TASK=TEP8B-{tag}S "
       f"bash {Y}/tep8b/bin/tep4ab8b.sh {job} {n0} tep8b-{tag}S {Y}/tep8b/items/pS.env {smin}; echo ONNODE_RC $?; "
       f"cat {rs}/run.log | cut -c1-300")
r = subprocess.run([GS, "--timeout", str(smin * 60 + 300), "hecate", cmd], stdin=subprocess.DEVNULL,
                   capture_output=True, text=True)
out(f"== arm S rc {r.returncode}\n{(r.stdout + r.stderr)[-3000:]}")
env = dict(os.environ, HOLD_OWNER="TEP8B")
r = subprocess.run(["python3", f"{LANE}/tep8l/bin/go_t8ab2.py", job, nodes, f"tep8b-{tag}H", f"{LANE}/tep8b/items/pH.env",
                    str(hmin)], cwd=LANE, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True)
out(f"== arm H rc {r.returncode}\n{(r.stdout + r.stderr)[-3000:]}")
rh = f"{Y}/tep8l/runs/tep8b-{tag}H-{n0}"
r = subprocess.run([GS, "--timeout", "120", "hecate", f"python3 -I {Y}/tep8b/bin/cmp.py {rs} {rh} 2>&1 | head -80"],
                   stdin=subprocess.DEVNULL, capture_output=True, text=True)
out(f"== readout\n{r.stdout}{r.stderr[-500:]}")
