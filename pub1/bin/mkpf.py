#!/usr/bin/env python3
"""PUB1: build the microbench preflight json for pub1-p1 (env = p1.env MB_ENV_A, mounts = MB_FOV FILES with the
EXTRA destinations replaced, as tep4ab.sh does). Run on the Hecate login node (Lustre paths). usage: mkpf.py OUT.json"""
import json
import re
import sys

Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
ENVF = Y + "/pub1/items/p1.env"
O = Y + "/pub1/ovl/p1-1848905c/python/sglang"
D = "/sgl-workspace/sglang/python/sglang"
EXTRA = [(f"{O}/kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_pub.py", f"{D}/kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_pub.py"),
         (f"{O}/srt/layers/q38_hcpf.py", f"{D}/srt/layers/q38_hcpf.py")]
kv = dict(re.findall(r"^(MB_\w+)='?([^'\n]*)'?$", open(ENVF).read(), flags=re.M))
env = dict(x.split("=", 1) for x in kv["MB_ENV_A"].split(";") if x)
fov = kv["MB_FOV"]
xd = {d for _, d in EXTRA}
mounts = []
for f in open(fov + "/FILES").read().split():
    if f.startswith("python/") and "/sgl-workspace/sglang/" + f not in xd:
        mounts.append(f"{fov}/{f}:/sgl-workspace/sglang/{f}:ro")
mounts += [f"{s}:{d}:ro" for s, d in EXTRA]
json.dump({"env": env, "args": {}, "mounts": mounts}, open(sys.argv[1], "w"), indent=1)
print(f"mkpf: env {len(env)} mounts {len(mounts)} (fov {len(mounts) - len(EXTRA)} + extra {len(EXTRA)})")
