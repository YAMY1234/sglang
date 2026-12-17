#!/usr/bin/env python3
"""MOEC16 cc16.py BASE_OVL NEW_OVL OUT (inside the V6f image): FceFront PTX md5 for the image kernels tree + BASE_OVL's
kernel files vs + NEW_OVL's, for the served and neighbouring forms (s0t off: must be IDENTICAL) and the s0t probe forms
(new tree only: must compile). One process per compile (cc_fce.py), 6 at a time. Prints CC / CCCMP lines and CCSUM."""
import concurrent.futures as cf
import os
import re
import shutil
import subprocess
import sys

BO, NO, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
HERE = os.path.dirname(os.path.abspath(__file__))
B = "/sgl-workspace/sglang/python"
T = f"/tmp/m16cc-{os.getpid()}"
os.makedirs(OUT, exist_ok=True)


def tree(name, ovl):
    d = f"{T}/{name}/python"
    shutil.copytree(f"{B}/sglang/kernels", f"{d}/sglang/kernels")
    for rel in open(f"{ovl}/FILES").read().split():
        if rel.startswith("python/sglang/kernels/"):
            shutil.copy2(f"{ovl}/{rel}", f"{d}/{rel[len('python/'):]}")
    return d


SRC = {"base": tree("base", BO), "new": tree("new", NO)}
E = "tmpf,w2mid,xu,pq"
SV = f"{E},ll,pub,tk,tq,tr,vp,vs"
SAME = [(4, 40, SV, ""), (4, 40, SV, "ts"), (4, 40, f"{SV},pg", ""), (4, 40, f"{E},ll,tk,tq,tr", ""),
        (5, 50, f"{E},ll,pub,vp,vs", ""), (6, 60, f"{E},ll", ""), (8, 80, SV, "")]
NEW = [(4, 40, f"{SV},s0t", "ts"), (4, 40, f"{SV},s0t,xnc", "ts")]


def cc(job):
    tr, m, maxt, o, ts = job
    d = f"{OUT}/{tr}-{m}-{o.replace(',', '.')}{'-ts' if ts else ''}"
    shutil.rmtree(d, ignore_errors=True)
    r = subprocess.run([sys.executable, f"{HERE}/cc_fce.py", SRC[tr], d, str(m), str(maxt), o, "212"] + ([ts] if ts else []),
                       capture_output=True, text=True, timeout=1200)
    line = [x for x in r.stdout.splitlines() if x.startswith("CC ")]
    if not line:
        err = (r.stderr.strip().splitlines() or ["?"])[-1][:300]
        return job, None, f"CC-FAIL {tr} M={m} ts={ts} opts={o} rc={r.returncode} {err}"
    return job, re.search(r"md5=(\S+)", line[0]).group(1), f"{tr} {re.sub(r' ptx=\S+', '', line[0])}"


jobs = [("base",) + f for f in SAME] + [("new",) + f for f in SAME] + [("new",) + f for f in NEW]
res = {}
with cf.ThreadPoolExecutor(6) as ex:
    for job, h, msg in ex.map(cc, jobs):
        print(msg, flush=True)
        res[job] = h
ok = True
for f in SAME:
    a, b = res[("base",) + f], res[("new",) + f]
    same = a is not None and a == b
    ok &= same
    print(f"CCCMP M={f[0]} ts={f[3] or '-'} {f[2]}: {'IDENTICAL' if same else 'DIFFERENT'}", flush=True)
for f in NEW:
    ok &= res[("new",) + f] is not None
print(f"CCSUM {'PASS' if ok else 'FAIL'} (s0t-off forms PTX identical base vs new; s0t forms compile)", flush=True)
shutil.rmtree(T, ignore_errors=True)
