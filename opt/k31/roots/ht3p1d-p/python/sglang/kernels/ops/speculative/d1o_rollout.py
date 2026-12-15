"""dv2 d1o: the v2 Domino corrector rollout with ONE CTA a request (d1o_rollout.cu = kit/d1o2 d1o5.cu), for batches above d1b's
co-resident cluster count (MID / HT decode). Same Params, plan, buffers and propose() as D1bRollout (d1b_rollout.py); plan layout 6 (every
block weight in mma.sync B-fragment order). No cluster, no DSMEM, no mbarrier, no async copy: phases are ordered by __syncthreads only,
so the module accepts the build's 'no cross-CTA exchange' form (36). Numerics (campaign rule 7): BF16 products with FP32 accumulation
(tensor-core MMA for every block GEMV; FP32 FMA state GEMV), FP32 norm statistics, FP32 head / scores / softmax / draw, the reference
rounding points; reorder class, gated on the rig (PREREG_D1O bars, E1 FP64 reference + mutants; LEDGER DV2-1123-d1o5: K 7 / 8 PASS).
Lane dv2, 11-23; VR200 internal."""

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile

import torch

from sglang.kernels.ops.speculative.d1b_rollout import D1bDecline, D1bRollout, _Params

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d1o_rollout.cu")
_LIB = None


def _lib_d1o():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        raise D1bDecline(f"d1o needs compute capability 10.7, got {torch.cuda.get_device_capability() if torch.cuda.is_available() else None}")
    src = open(_SRC, "rb").read()
    tag = hashlib.md5(src).hexdigest()[:12]
    cache = os.environ.get("SGLANG_DV2_D1B_CACHE", os.path.join(tempfile.gettempdir(), "sglang_dv2_d1b"))
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"libd1o_{tag}_sm107a.so")
    if not os.path.exists(so):
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
        os.close(fd)
        cmd = [nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-gencode", "arch=compute_107a,code=sm_107a", "-o", tmp, _SRC]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise D1bDecline("d1o build failed: " + r.stderr[-2000:])
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    lib.d1b_launch.argtypes = [ctypes.POINTER(_Params), ctypes.c_int, ctypes.c_void_p]
    lib.d1b_launch.restype = ctypes.c_int
    if int(lib.d1b_layout()) != 6:
        raise D1bDecline(f"d1o layout {int(lib.d1b_layout())} != 6")
    lib.d1b_xwar_form.restype = ctypes.c_int
    if int(lib.d1b_xwar_form()) != 36:  # d1o v5: no cross-CTA exchange (any other value = a different build)
        raise D1bDecline(f"d1o build form {int(lib.d1b_xwar_form())} != 36")
    lib.d1b_max_active_clusters.restype = ctypes.c_int
    n = int(lib.d1b_max_active_clusters())  # co-resident CTAs (one a request)
    if n <= 0:
        raise D1bDecline(f"d1o occupancy {n} <= 0")
    _LIB = lib
    return lib


class D1oRollout(D1bRollout):
    """D1bRollout with the d1o kernel and plan layout 6."""

    PERM_ALL = True
    NAME = "d1o"

    @staticmethod
    def _lib_fn():
        return _lib_d1o()
