#!/usr/bin/env python3
"""ROWS8 desktop compile check (no GPU; hck5 venv: nvidia-cutlass-dsl 4.8.0 + cpu torch): compile FceFront from the
python tree SRC for M rows / maxt / opts and keep the PTX in OUT (CUTE_DSL_ARCH sm_107a). Prints smem, the PTX md5
(the kernel-name line and debug paths stripped) and the compile time.
usage: cc_fce.py SRC OUT M MAXT OPTS(comma) [GRID]
SX1 copy (12-17 13:4x): env CCKEEP (default ptx) sets [DSL]_KEEP, e.g. ptx,cubin,sass for SASS VOTEU / ELECT counts.
MOEC18 copy (12-17 12:1x): env BDL=<point>:<clk> passes FceFront bdl. MOEC17 copy (12-17 10:4x): a stub torch module (the hck5 venv has no torch; the kernel classes only touch torch in
host runners)."""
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
os.makedirs(OUT, exist_ok=True)
for _p in ("CUTE_DSL", "CUTE_EXPERIMENTAL_DSL"):
    os.environ[f"{_p}_ARCH"] = "sm_107a"
    os.environ[f"{_p}_KEEP"] = os.environ.get("CCKEEP", "ptx")   # SX1: CCKEEP=ptx,cubin,sass for SASS counts
    os.environ[f"{_p}_DUMP_DIR"] = OUT
os.environ["CUTE_DSL_CACHE_DIR"] = OUT + "/cache"
class _TorchStub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _TorchStub(f"torch.{name}")

    def __call__(self, *a, **k):
        return _TorchStub("torch.call")


for _t in ("torch", "torch.nn", "torch.nn.functional", "torch.distributed", "torch.cuda"):
    sys.modules[_t] = _TorchStub(_t)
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
BDL = os.environ.get("BDL", "")
k = ff.FceFront(GRID, M, MAXT, opts=opts, **({"bdl": tuple(int(t) for t in BDL.split(":"))} if BDL else {}))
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
print(f"CC M={M} maxt={MAXT} grid={GRID} opts={'.'.join(opts)} smem={k.L.smem} nj={getattr(k, 'nj', '-')} "
      f"ptx={os.path.basename(ptx[-1]) if ptx else '-'} md5={h} t={dt:.1f}s", flush=True)
