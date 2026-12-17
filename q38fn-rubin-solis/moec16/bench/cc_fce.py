#!/usr/bin/env python3
"""ROWS8 desktop compile check (no GPU; hck5 venv: nvidia-cutlass-dsl 4.8.0 + cpu torch): compile FceFront from the
python tree SRC for M rows / maxt / opts and keep the PTX in OUT (CUTE_DSL_ARCH sm_107a). Prints smem, the PTX md5
(the kernel-name line and debug paths stripped) and the compile time.
usage: cc_fce.py SRC OUT M MAXT OPTS(comma) [GRID] [ts]
MOEC16 copy of rows8/bench/cc_fce.py: optional 7th argument ts builds the stamped kernel (FceFront ts=True)."""
import glob
import hashlib
import importlib
import os
import re
import sys
import time
import types

SRC, OUT, M, MAXT, OPTS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
GRID = int(sys.argv[6]) if len(sys.argv) > 6 else 212
TS = len(sys.argv) > 7 and sys.argv[7] == 'ts'
os.makedirs(OUT, exist_ok=True)
for _p in ("CUTE_DSL", "CUTE_EXPERIMENTAL_DSL"):
    os.environ[f"{_p}_ARCH"] = "sm_107a"
    os.environ[f"{_p}_KEEP"] = "ptx"
    os.environ[f"{_p}_DUMP_DIR"] = OUT
os.environ["CUTE_DSL_CACHE_DIR"] = OUT + "/cache"
# package stubs: import the kernel modules without sglang/__init__ (torch-heavy runtime imports)
for name in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.moe", "sglang.kernels.ops.gemm",
             "sglang.kernels.ops.trtllm_cute"):
    m = types.ModuleType(name)
    m.__path__ = [os.path.join(SRC, *name.split("."))]
    sys.modules[name] = m
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
from cutlass import Int32, Int64  # noqa: E402

ff = importlib.import_module("sglang.kernels.ops.moe.q38fce_front")
opts = tuple(o for o in OPTS.split(",") if o)
k = ff.FceFront(GRID, M, MAXT, ts=TS, opts=opts)
t0 = time.time()
try:
    import cuda.bindings.driver as cuda
    st = cuda.CUstream(0)
except Exception:  # noqa: BLE001
    st = None
cute.compile(k, *([Int64(0)] * 22), Int32(2560), st)
dt = time.time() - t0
ptx = sorted(glob.glob(OUT + "/**/*.ptx", recursive=True), key=os.path.getmtime)
h = "-"
if ptx:
    txt = open(ptx[-1]).read()
    txt = re.sub(r"^\s*//.*$", "", txt, flags=re.M)              # comments (paths, versions)
    txt = re.sub(r"\.file\s+\d+.*$", "", txt, flags=re.M)        # debug file table
    h = hashlib.md5(txt.encode()).hexdigest()
print(f"CC M={M} maxt={MAXT} grid={GRID} ts={int(TS)} opts={'.'.join(opts)} smem={k.L.smem} nj={getattr(k, 'nj', '-')} "
      f"ptx={os.path.basename(ptx[-1]) if ptx else '-'} md5={h} t={dt:.1f}s", flush=True)
