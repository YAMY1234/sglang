"""dv2 d1t (DV2R138.1, 12-03, Claude Code; RIG ONLY until its unit and a bundle arm read it): d1m_rollout.cu with a 12-CTA cluster
form (d1t_rollout.cu, apply_d1t.py; -DD1B_NC=12 -DD1M_POOL_WROW): 14 clusters of 12 at once on VR200 (D1CL), for RSR16 rows 9-14
a rank. Same plan layout (5), Params, exchange sequence and ordering form as d1m; uneven slices.

Based on: dv2 d1m: the v2 Domino corrector rollout with 8-CTA clusters (d1m_rollout.cu = kit/d1m1 d1m.cu 68c8462f built -DD1B_NC=8
-DD1M_POOL_WROW), for MID batches: 22 clusters at once instead of d1b's 8 (K 7 kernel only, 1 GPU: B 9-22 one wave 192-202 us vs d1b
283-427; B 32 404 vs 588; LEDGER DV2-1123-d1m0 / -d1m1). Same plan layout (5) and Params as d1b; the SPARSE ordering form and exchange
sequence are d1b's (REVIEW_BRIEF_D1M.md: a 12b review is owed before served use). Lane dv2, V2PORT v0.22, 11-23; VR200 internal.
"""

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile

import torch

from sglang.kernels.ops.speculative.d1b_rollout import D1bDecline, D1bRollout, _Params, dv2_build_words, dv2_lib_line

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1t_rollout.cu")
_NC = int(os.environ.get("SGLANG_TEST_DV2_D1T_NC", "12") or 12)  # test-only: 8 builds the same file at NC 8 (the d1m control)
if _NC not in (12, 8):
    raise D1bDecline(f"SGLANG_TEST_DV2_D1T_NC={_NC}: 12 or 8")
_FLAGS = [f"-DD1B_NC={_NC}", "-DD1M_POOL_WROW"]
_LIB = None


def _lib_d1t():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        raise D1bDecline(f"d1t needs compute capability 10.7, got {torch.cuda.get_device_capability() if torch.cuda.is_available() else None}")
    src = open(_SRC, "rb").read()
    flags = _FLAGS + dv2_build_words()  # v0.27c: + the env-chosen forms (MB / PDL)
    tag = hashlib.md5(src + " ".join(flags).encode()).hexdigest()[:12]
    cache = os.environ.get("SGLANG_DV2_D1B_CACHE", os.path.join(tempfile.gettempdir(), "sglang_dv2_d1b"))
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"libd1t_{tag}_sm107a.so")
    if not os.path.exists(so):
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
        os.close(fd)
        cmd = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-gencode", "arch=compute_107a,code=sm_107a", *flags, "-o", tmp, _SRC]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise D1bDecline("d1t build failed: " + r.stderr[-2000:])
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)  # RTLD_LOCAL: its d1b_launch / kernel stub stay private to this handle (d1b's library is a separate handle)
    lib.d1b_launch.argtypes = [ctypes.POINTER(_Params), ctypes.c_int, ctypes.c_void_p]
    lib.d1b_launch.restype = ctypes.c_int
    lib.d1b_nc.restype = ctypes.c_int
    if int(lib.d1b_nc()) != _NC:
        raise D1bDecline(f"d1t build NC {int(lib.d1b_nc())} != {_NC}")
    if int(lib.d1b_layout()) != 5:
        raise D1bDecline(f"d1t layout {int(lib.d1b_layout())} != 5")
    lib.d1b_xwar_form.restype = ctypes.c_int
    want = (5,) if os.environ.get("SGLANG_DV2_D1B_MB", "0") == "1" else (3,)  # v0.27g: REVIEW_S5 / S5SR C1 (>= 16 = test-only)
    if int(lib.d1b_xwar_form()) not in want:
        raise D1bDecline(f"d1t build X-WAR form {int(lib.d1b_xwar_form())} not in {want}")
    for _probe in ("d1b_schedchk", "d1b_jitter"):  # REVIEW_D1M N2: test-only builds never serve
        if hasattr(lib, _probe):
            getattr(lib, _probe).restype = ctypes.c_int
            if int(getattr(lib, _probe)()) != 0:
                raise D1bDecline(f"{_probe}() != 0: a test-only build (REVIEW_D1M N2)")
    lib.d1b_max_active_clusters.restype = ctypes.c_int
    n = int(lib.d1b_max_active_clusters())  # co-resident 12-CTA clusters (14 on VR200, D1CL; 22 at the NC 8 control)
    if n <= 0:
        raise D1bDecline(f"d1t cluster occupancy {n} <= 0")
    lib.dv2_max_clusters = n
    dv2_lib_line("d1t" if _NC == 12 else "d1t_nc8", lib, flags)
    _LIB = lib
    return lib


class D1tRollout(D1bRollout):
    """D1bRollout with the NC 12 kernel (same plan layout 5)."""

    NAME = "d1t"

    @staticmethod
    def _lib_fn():
        return _lib_d1t()


def d1t_max_rows() -> int:
    """Rows a rank one wave holds (co-resident 12-CTA clusters); builds the library on first use."""
    return int(_lib_d1t().dv2_max_clusters)
