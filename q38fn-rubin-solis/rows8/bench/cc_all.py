#!/usr/bin/env python3
"""ROWS8 cc_all.py OVL OUT (inside the served image, 1 GPU): FceFront compile + PTX md5 for the image tree (base) and the
image tree with OVL's python/sglang/kernels files (new), rows 4 / 5 / 6 forms (must match) and rows 8 forms (new only),
via cc_fce.py (one process per compile). Prints one CC line per compile and a CCSUM verdict."""
import os
import re
import shutil
import subprocess
import sys

OVL, OUT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
B = "/sgl-workspace/sglang/python"
NEW = f"/tmp/r8cc-{os.getpid()}/python"
os.makedirs(OUT, exist_ok=True)
shutil.copytree(f"{B}/sglang/kernels", f"{NEW}/sglang/kernels")
for rel in open(f"{OVL}/FILES").read().split():
    if rel.startswith("python/sglang/kernels/"):
        shutil.copy2(f"{OVL}/{rel}", f"{NEW}/{rel[len('python/'):]}")
E = "tmpf,w2mid,xu,pq"
M4 = [(4, 40, f"{E},ll,pub,tk,tq,tr,vp,vs"), (4, 40, f"{E},ll,tk,tq,tr"), (4, 40, f"{E},ll,pub,tk,tq,tr"),
      (4, 40, f"{E},ll"), (4, 40, f"{E},ll,pub"), (4, 40, E), (5, 50, f"{E},ll,pub,vp,vs"), (6, 60, f"{E},ll")]
M8 = [(8, 80, E), (8, 80, f"{E},ll,tk,tq,tr"), (8, 80, f"{E},ll,pub,tk,tq,tr"), (8, 80, f"{E},ll,pub,tk,tq,tr,vp,vs")]


def cc(tree, src, m, maxt, opts):
    d = f"{OUT}/{tree}-{m}-{opts.replace(',', '.')}"
    shutil.rmtree(d, ignore_errors=True)
    r = subprocess.run([sys.executable, f"{HERE}/cc_fce.py", src, d, str(m), str(maxt), opts], capture_output=True,
                       text=True, timeout=900)
    line = [x for x in r.stdout.splitlines() if x.startswith("CC ")]
    if not line:
        err = (r.stderr.strip().splitlines() or ["?"])[-1][:300]
        print(f"CC-FAIL {tree} M={m} opts={opts} rc={r.returncode} {err}", flush=True)
        return None
    print(tree, re.sub(r" ptx=\S+", "", line[0]), flush=True)
    return re.search(r"md5=(\S+)", line[0]).group(1), re.search(r"smem=(\S+)", line[0]).group(1)


ok = True
for m, maxt, o in M4:
    a, b = cc("base", B, m, maxt, o), cc("new", NEW, m, maxt, o)
    same = a is not None and a == b
    ok &= same
    print(f"CCCMP M={m} {o}: {'IDENTICAL' if same else 'DIFFERENT'}", flush=True)
for m, maxt, o in M8:
    ok &= cc("new", NEW, m, maxt, o) is not None
print(f"CCSUM {'PASS' if ok else 'FAIL'} (rows 4-6 PTX identical base vs new; rows 8 forms compile)", flush=True)
shutil.rmtree(os.path.dirname(NEW), ignore_errors=True)
