#!/usr/bin/env python3
"""Desktop compile check of fc1bw.py (hck5 venv, no GPU, no torch): compile every distinct arm kernel for sm_107a and
print smem, PTX md5 and the counts of TMA / bulk / mbarrier / trap instructions. usage: cc_fc1bw.py OUT_DIR"""
import glob
import hashlib
import importlib.util
import os
import re
import sys
import types

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
for _p in ("CUTE_DSL", "CUTE_EXPERIMENTAL_DSL"):
    os.environ[f"{_p}_ARCH"] = "sm_107a"
    os.environ[f"{_p}_KEEP"] = "ptx"
    os.environ[f"{_p}_DUMP_DIR"] = OUT
os.environ["CUTE_DSL_CACHE_DIR"] = OUT + "/cache"


class _TorchStub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _TorchStub(f"torch.{name}")

    def __call__(self, *a, **k):
        return _TorchStub("torch.call")


sys.modules["torch"] = _TorchStub("torch")
spec = importlib.util.spec_from_file_location("fc1bw", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fc1bw.py"))
fb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fb)
import cuda.bindings.driver as cuda  # noqa: E402
import cutlass.cute as cute  # noqa: E402
from cutlass import Int64  # noqa: E402

seen = set()
for name, nv, G, form, U, nslot, C, hot in fb.ARMS:
    key = (G, U, nslot, form == "job", C)
    if key in seen:
        continue
    seen.add(key)
    k = fb.Fc1Bw(G, U, nslot, form == "job", C)
    import time as _t
    t0 = _t.time()
    cute.compile(k, Int64(0), Int64(0), Int64(0), Int64(0), cuda.CUstream(0))
    new = sorted((f for f in glob.glob(OUT + "/**/*.ptx", recursive=True) if os.path.getmtime(f) >= t0 - 1),
                 key=os.path.getmtime)
    txt = open(new[-1]).read() if new else ""
    body = re.sub(r"^\s*//.*$", "", txt, flags=re.M)
    cnt = {t: len(re.findall(t, txt)) for t in (r"cp\.async\.bulk\.tensor", r"cp\.async\.bulk\.shared", r"mbarrier\.try_wait",
                                                r"expect_tx", r"\btrap;", r"globaltimer")}
    print(f"CC {name:20s} G={G} U={U} nslot={nslot} sfdup={form == 'job'} C={C} smem={k.smem} "
          f"md5={hashlib.md5(body.encode()).hexdigest()[:8]} {cnt}", flush=True)
