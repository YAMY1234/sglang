"""L5 S1 pf64: L2 prefetch of a trunk MoE layer's local FC1 NVFP4 codes at attention-DP (DEP8) decode.

At the packed-gather block start (before the shared expert fork, the router and the Lamport pack), a 16-CTA kernel
on a side stream issues `cp.async.bulk.prefetch.L2` over all local experts' FC1 codes (`experts.w13_weight`; not
the scales: adding them, or prefetching with no front to hide behind, cost +31..+85 us/layer in S1). The routed
FC1 then reads its weights from L2. The side stream joins the main stream after the experts (`join`).
SGLANG_Q38_MOE_FC1_L2PF=1 enables it, only at world size 8 and gathered rows in [_MIN_ROWS, _MAX_ROWS].
"""
import ctypes
import logging
import os

import torch

logger = logging.getLogger(__name__)
ENABLED = os.environ.get("SGLANG_Q38_MOE_FC1_L2PF", "0") == "1"
MIN_ROWS = int(os.environ.get("SGLANG_Q38_MOE_FC1_L2PF_MIN_ROWS", "384"))  # gathered rows (S1: 384 and 448 win)
MAX_ROWS = int(os.environ.get("SGLANG_Q38_MOE_FC1_L2PF_MAX_ROWS", "448"))  # DEP4 912 loses (+8.6 us/layer)
WORLD = 8  # 64 local experts (105 MB of FC1 codes) fit L2; DEP4's 128 do not
CHUNK, CTAS, THREADS = 16384, 16, 256  # as S1's mb_s1moe.py pf_launch
_SRC = r'''
extern "C" __global__ void l2pf(const char* base, unsigned long long bytes, unsigned int chunk) {
  unsigned long long n = (bytes + chunk - 1) / chunk;
  for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
       i += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long off = i * chunk, rem = bytes - off;
    unsigned int sz = rem < chunk ? (unsigned int)rem : chunk;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base + off), "r"(sz) : "memory");
  }
}'''
_S = {"fn": None, "stream": None, "pending": None, "logged": set()}


def _build():
    from sglang.kernels.ops.moe import q38_router_jit as rj

    major, minor = torch.cuda.get_device_capability()
    cubin = rj.compile_source(_SRC, "q38_fc1_l2pf", f"sm_{major}{minor}a", ("-std=c++17",))
    _S["fn"] = rj.load(cubin, "l2pf", (THREADS, 1, 1), 0).function
    _S["stream"] = torch.cuda.Stream()
    logger.warning(f"Q38_FC1_L2PF_BUILT rows={MIN_ROWS}..{MAX_ROWS} world={WORLD} ctas={CTAS} chunk={CHUNK}")


def _launch(ptr: int, nbytes: int, stream) -> None:
    from sglang.kernels.ops.moe import q38_router_jit as rj

    cu = rj.driver()
    args = [ctypes.c_void_p(ptr), ctypes.c_ulonglong(nbytes), ctypes.c_uint(CHUNK)]
    arr = (ctypes.c_void_p * 3)(*[ctypes.addressof(v) for v in args])
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = CTAS, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = THREADS, 1, 1
    cfg.sharedMemBytes = 0
    cfg.hStream = cu.CUstream(stream.cuda_stream)
    cfg.attrs = []
    cfg.numAttrs = 0
    rj.check(cu.cuLaunchKernelEx(cfg, _S["fn"], ctypes.addressof(arr), 0), "q38_fc1_l2pf launch")


def issue(mlp, rows: int, world: int) -> None:
    """At the block start of the layer whose experts are `mlp.experts`: fork the side stream and prefetch."""
    if not ENABLED:
        return
    cap = torch.cuda.is_current_stream_capturing()
    if _S["fn"] is None:
        if cap:
            return
        _build()
    g = rows * world
    if world != WORLD or not MIN_ROWS <= g <= MAX_ROWS:
        return
    w = mlp.experts.w13_weight
    nbytes = w.numel() * w.element_size()
    pfs = _S["stream"]
    pfs.wait_stream(torch.cuda.current_stream())
    _launch(w.data_ptr(), nbytes, pfs)
    _S["pending"] = pfs
    if (g, cap) not in _S["logged"]:
        _S["logged"].add((g, cap))
        logger.warning(f"Q38_FC1_L2PF_ENGAGED rows={rows} gathered={g} mb={nbytes / 1e6:.1f} "
                       f"shape={tuple(w.shape)} {w.dtype} capturing={cap}")


def join() -> None:
    """After the experts: the main stream waits for the prefetch kernel (graph capture needs the fork joined)."""
    s, _S["pending"] = _S["pending"], None
    if s is not None:
        torch.cuda.current_stream().wait_stream(s)
