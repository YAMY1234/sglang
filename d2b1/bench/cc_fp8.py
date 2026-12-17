#!/usr/bin/env python3
"""D2B1 desktop compile check (no GPU, no torch; hck5 venv: nvidia-cutlass-dsl 4.8.0): compile q38fce_fp8.Fp8Fc1 from the
python tree SRC for cluster CL / tile tokens NT / ts and keep the PTX (+ SASS if ptxas is found) in OUT
(CUTE_DSL_ARCH sm_107a). Prints smem, the PTX md5 and the compile time.
usage: cc_fp8.py SRC OUT CL NT TS [GRID]"""
import glob
import hashlib
import importlib
import os
import re
import sys
import time
import types

SRC, OUT, CL, NT, TS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
GRID = int(sys.argv[6]) if len(sys.argv) > 6 else 212
os.makedirs(OUT, exist_ok=True)
for _p in ("CUTE_DSL", "CUTE_EXPERIMENTAL_DSL"):
    os.environ[f"{_p}_ARCH"] = "sm_107a"
    os.environ[f"{_p}_KEEP"] = "ptx"
    os.environ[f"{_p}_DUMP_DIR"] = OUT
os.environ["CUTE_DSL_CACHE_DIR"] = OUT + "/cache"
# torch stub (the kernel modules only touch torch in host helpers and annotations)
tm = types.ModuleType("torch")
tm.Tensor = object
tm.__getattr__ = lambda name: object  # noqa: E731
sys.modules["torch"] = tm
for name in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.moe"):
    m = types.ModuleType(name)
    m.__path__ = [os.path.join(SRC, *name.split("."))]
    sys.modules[name] = m
import cutlass.cute as cute  # noqa: E402
from cutlass import Int32, Int64  # noqa: E402

f8 = importlib.import_module("sglang.kernels.ops.moe.q38fce_fp8")
k = f8.Fp8Fc1(GRID, CL, NT, bool(TS))
t0 = time.time()
try:
    import cuda.bindings.driver as cuda
    st = cuda.CUstream(0)
except Exception:  # noqa: BLE001
    st = None
I64, I32 = Int64(0), Int32(0)
cute.compile(k, I64, I64, I64, I64, I32, I64, I64, I64, I64, I64, I32, I64, I64, I32, I32, I64, I64, st)
dt = time.time() - t0
ptx = sorted(glob.glob(OUT + "/**/*.ptx", recursive=True), key=os.path.getmtime)
h = "-"
if ptx:
    txt = open(ptx[-1]).read()
    txt = re.sub(r"^\s*//.*$", "", txt, flags=re.M)
    txt = re.sub(r"\.file\s+\d+.*$", "", txt, flags=re.M)
    h = hashlib.md5(txt.encode()).hexdigest()
print(f"CC cl={CL} nt={NT} ts={TS} grid={k.G} smem={k.L.smem} ptx={os.path.basename(ptx[-1]) if ptx else '-'} md5={h} "
      f"t={dt:.1f}s", flush=True)
