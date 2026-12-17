"""Warp split-K lm_head for decode rows (SGLANG_Q38_LMHEAD_WSK=1, default off).

For rows <= SGLANG_Q38_LMHEAD_WSK_MAX_ROWS the lm_head GEMM runs as one CuTe DSL warp split-K kernel
(dense_bf16_gemm_warp_splitk: K split across the CTA's warps, reduced in smem, FP32 accumulate, one BF16 rounding)
instead of cuBLAS split-K + its reduce launch. Same dtype, different K order (Q2).

SGLANG_Q38_LMHEAD_WSK_LD=1 also copies the target lm_head weight into one K39 VMM range (first half on LD 0, rest on
LD 1) at load and splits every lm_head GEMM at a 256-aligned N0 into two launches on the per-LD green streams, each
writing its column slice of one logits buffer: warp split-K for decode rows, torch.mm above them (an unsplit GEMM on
LD-placed memory streams one die at a time, so a placed weight never takes it).

SGLANG_Q38_LMHEAD_L2PIN_MB=S (LMH1, default 0 = off) keeps S MB of the weight resident in L2 across the 4 lm_head reads
of a step: the warp split-K loads take an L2 range policy, evict_last on the first S * n_half / vocab MB of each half
(whole 32-row tiles) and evict_first on the rest (the stock kernel streams tiles 1.. evict_first). Same bytes, same
math (Q1). SGLANG_Q38_LMHEAD_L2PIN_SETASIDE_MB (default: the pin size; 0 = leave the limit alone; arm = follow the
q38_ab arm's pin) sets the context's persisting-L2 set-aside at load. SGLANG_Q38_LMHEAD_L2PIN_T0=1 issues tile 0
hinted too (after the CTA barrier).
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_Q38_LMHEAD_WSK", "0") == "1"
DIE_LOCAL = ENABLED and os.environ.get("SGLANG_Q38_LMHEAD_WSK_LD", "0") == "1"
MAX_ROWS = int(os.environ.get("SGLANG_Q38_LMHEAD_WSK_MAX_ROWS", "8"))
_TACTIC = tuple(int(v) for v in os.environ.get("SGLANG_Q38_LMHEAD_WSK_TACTIC", "32,8,128,4,2").split(","))
_PDL = os.environ.get("SGLANG_Q38_LMHEAD_WSK_PDL", "1") == "1"
PIN_MB = float(os.environ.get("SGLANG_Q38_LMHEAD_L2PIN_MB") or 0)  # q38_ab key: read per call (capture)
_SETASIDE_MB = os.environ.get("SGLANG_Q38_LMHEAD_L2PIN_SETASIDE_MB", "")
_T0 = os.environ.get("SGLANG_Q38_LMHEAD_L2PIN_T0", "0") == "1"
_HINT = os.environ.get("SGLANG_Q38_LMHEAD_L2HINT", "")  # rig only: "none" = plain loads (access-window arms)
_split: dict[int, int] = {}  # data_ptr of a placed weight -> N0
_keep: list = []
_logged: set = set()
_sa = [0]  # last set-aside request (bytes)


def place_model(model) -> bool:
    lm_head = getattr(model, "lm_head", None)
    w = getattr(lm_head, "weight", None)
    if w is None or w.dim() != 2 or w.dtype != torch.bfloat16 or not w.is_cuda or not w.is_contiguous():
        logger.warning("Q38_LMHEAD_WSK die-local: not placed (no contiguous bf16 CUDA lm_head.weight)")
        return False
    from sglang.srt.layers.moe.moe_runner import k39_die_local as K

    mod = K._module()
    t = w.data
    v, h = t.shape
    n = t.numel() * t.element_size()
    base, c0, c1, o0, o1, gran = mod.ld_alloc2(n)
    if (o0, o1) != (0, 1):
        raise RuntimeError(f"Q38_LMHEAD_WSK die-local: LD ordinals {o0}/{o1}")
    dst = mod.from_ptr(base, n).view(t.dtype).view(v, h)
    dst.copy_(t)
    torch.cuda.synchronize()
    _keep.append((base, dst))
    w.data = dst
    n0 = (c0 // (h * t.element_size())) // 256 * 256
    _split[w.data_ptr()] = n0
    torch.cuda.empty_cache()
    K.streams()
    logger.info("Q38_LMHEAD_WSK die-local: %d x %d, rows [0, %d) on LD 0, %d on LD 1", v, h, n0, v - n0)
    setaside = PIN_MB if _SETASIDE_MB in ("", "arm") else float(_SETASIDE_MB)
    if setaside > 0:
        set_persisting_l2(int(setaside * 1e6))
    return True


def set_persisting_l2(nbytes: int) -> int:
    """Set the persisting-L2 set-aside (clamped to the device maximum); returns the limit read back."""
    from cuda.bindings import runtime as rt

    dev = torch.cuda.current_device()
    err, prop = rt.cudaGetDeviceProperties(dev)
    want = min(nbytes, prop.persistingL2CacheMaxSize)
    (err1,) = rt.cudaDeviceSetLimit(rt.cudaLimit.cudaLimitPersistingL2CacheSize, want)
    err2, got = rt.cudaDeviceGetLimit(rt.cudaLimit.cudaLimitPersistingL2CacheSize)
    logger.info("Q38_LMHEAD_L2PIN setaside want=%d set=%d got=%d max=%d l2=%d window_max=%d (%s %s %s)", nbytes, want,
                got, prop.persistingL2CacheMaxSize, prop.l2CacheSize, prop.accessPolicyMaxWindowSize, err, err1, err2)
    _sa[0] = nbytes
    return int(got)


def l2_reset() -> None:
    """q38_ab arm switch (never during capture): demote persisting L2 lines to normal; with
    SGLANG_Q38_LMHEAD_L2PIN_SETASIDE_MB=arm the set-aside follows the arm's PIN_MB (0 = M15's limit)."""
    if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
        from cuda.bindings import runtime as rt

        rt.cudaCtxResetPersistingL2Cache()
        if _SETASIDE_MB == "arm" and _sa[0] != int(PIN_MB * 1e6):
            set_persisting_l2(int(PIN_MB * 1e6))


@functools.cache
def _compiled(device_index: int, m: int, n: int, ldc: int, k: int, pdl: bool, pin: int = 0, hint: str = "",
              t0: bool = False):
    """The warp split-K kernel compiled for a [m, n] output with row stride ldc (a column slice when ldc > n); pin > 0
    keeps the weight's first pin bytes evict_last in L2, hint "none" issues plain loads."""
    from cutlass.cute import experimental as cute_ext

    from sglang.kernels.ops.gemm import dense_bf16_gemm_warp_splitk as W

    tactic = W.WarpSplitKTactic(*_TACTIC)
    W.validate_tactic(tactic, m, n, k)
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        out = torch.empty((m, ldc), device=device, dtype=torch.bfloat16)[:, :n]
        args = (
            W._from_dlpack(torch.empty((n, k), device=device, dtype=torch.bfloat16)),
            W._from_dlpack(torch.empty((m, k), device=device, dtype=torch.bfloat16)),
            W._from_dlpack(torch.empty((n,), device=device, dtype=torch.bfloat16)),
            W._from_dlpack(out),
        )
        import cuda.bindings.driver as _cuda

        stream = _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        if pin:
            kern = W.CpAsyncWarpSplitKKernel(tactic, pdl, False, l2_hint="pin", l2_pin_bytes=pin,
                                             l2_total_bytes=n * k * 2, l2_tile0_hinted=t0)
        elif hint == "none":
            kern = W.CpAsyncWarpSplitKKernel(tactic, pdl, False, l2_hint="none")
        else:
            kern = W.CpAsyncWarpSplitKKernel(tactic, pdl, False)
        return cute_ext.compile(kern, *args, stream)


def _pin_bytes(rows: int, k: int, vocab: int) -> int:
    """This weight slice's share of PIN_MB, in whole output tiles."""
    tile = _TACTIC[0] * k * 2
    return min(rows * k * 2, int(PIN_MB * 1e6 * rows / vocab) // tile * tile) if PIN_MB > 0 else 0


def _run(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, vocab: Optional[int] = None) -> None:
    import cuda.bindings.driver as _cuda

    from sglang.kernels.ops.gemm import dense_bf16_gemm_warp_splitk as W

    pin = _pin_bytes(w.shape[0], x.shape[1], vocab or w.shape[0])
    c = _compiled(x.device.index, x.shape[0], w.shape[0], out.stride(0), x.shape[1], _PDL, pin, _HINT, _T0 and pin > 0)
    c(W._from_dlpack(w), W._from_dlpack(x), W._from_dlpack(out[0]), W._from_dlpack(out),
      _cuda.CUstream(torch.cuda.current_stream().cuda_stream))


def matmul(hidden_states: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    m = hidden_states.shape[0]
    n0 = _split.get(weight.data_ptr())
    if hidden_states.dim() != 2 or m == 0 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return None
    small = m <= MAX_ROWS
    if n0 is None and not small:
        return None
    x = hidden_states.to(weight.dtype).contiguous()
    v = weight.shape[0]
    out = torch.empty(m, v, dtype=weight.dtype, device=weight.device)
    key = (m, n0 is not None)
    if key not in _logged and not torch.cuda.is_current_stream_capturing():
        _logged.add(key)
        logger.info("Q38_LMHEAD_WSK_ENGAGED rows=%d vocab=%d die_local=%s kernel=%s tactic=%s pdl=%s", m, v,
                    n0 is not None, "wsk" if small else "torch.mm", _TACTIC, _PDL)
    if PIN_MB > 0 and small:
        ckey = (m, PIN_MB, torch.cuda.is_current_stream_capturing())
        if ckey not in _logged:
            _logged.add(ckey)
            halves = [(n0, _pin_bytes(n0, x.shape[1], v)), (v - n0, _pin_bytes(v - n0, x.shape[1], v))] if (
                n0 is not None) else [(v, _pin_bytes(v, x.shape[1], v))]
            logger.info("Q38_LMHEAD_L2PIN_ENGAGED rows=%d pin_mb=%g captured=%d halves=%s t0=%d", m, PIN_MB,
                        int(ckey[2]), halves, int(_T0))
    if n0 is None:
        _run(x, weight, out)
        return out
    from sglang.srt.layers.moe.moe_runner import k39_die_local as K

    s0, s1 = K.streams()
    cur = torch.cuda.current_stream()
    s0.wait_stream(cur)
    s1.wait_stream(cur)
    with torch.cuda.stream(s0):
        if small:
            _run(x, weight[:n0], out[:, :n0], v)
        else:
            torch.mm(x, weight[:n0].T, out=out[:, :n0])
    with torch.cuda.stream(s1):
        if small:
            _run(x, weight[n0:], out[:, n0:], v)
        else:
            torch.mm(x, weight[n0:].T, out=out[:, n0:])
    cur.wait_stream(s0)
    cur.wait_stream(s1)
    return out
