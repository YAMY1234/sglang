#!/usr/bin/env python3
"""RBFIX1 v5 sampler check (CPU): runs the probe tree's sample() on the served call order (ARD then FCE/finred per
layer, 47 pub layers + 1 non-pub layer last, 3 steps) and prints which finred / ARD sites stamp. usage: v5sim.py TREE K PH"""
import ast
import os
import sys

tree, k, ph = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(f"{tree}/python/sglang/kernels/ops/gemm/hcpf_finred.py").read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "sample")
ns = {"os": os}
exec(compile(ast.Module([fn], []), "sample", "exec"), ns)
sample = ns["sample"]
os.environ.update(SGLANG_SKEW2_EVERY=k, SGLANG_SKEW2_PHASE=ph)
NL, NONPUB = 48, 47
lid, last, fin, ard = {}, -1, [], []
for step in range(3):
    for L in range(NL):
        n = len(lid)
        if n > 0 and (sample((last + 1) % n) or sample(last)):
            ard.append((step, L))
        if L != NONPUB:
            last = lid.setdefault(L, len(lid))
            if sample(last):
                fin.append((step, L))
for s in range(3):
    f = [L for st, L in fin if st == s]
    a = [L for st, L in ard if st == s]
    print(f"step {s}: finred stamped layers {f} (QSA = L%4==3: {[L for L in f if L % 4 == 3]}); ARD stamped {a}")
ok = all(L in [x for st, x in ard if st == s] and (L + 1) in [x for st, x in ard if st == s] for s in (1, 2)
         for st2, L in fin if st2 == s and L + 1 < NL)
print("V5SIM", "PASS" if ok else "FAIL", "(every stamped finred has its ARD before and after, steps 1-2)")
