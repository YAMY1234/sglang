# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""dv2 STAGE-FUSE v2 (SGLANG_DV2_STAGE_FUSE=1, default off; dv2 DV2R332.19 / .20, Claude Code): CorrectorDraftSampler.stage_sampling_params
as ONE kernel. The stock path runs four kernels before every draft-graph replay (.float(), clamp_min, le, two copy_ into the static
buffers); this writes the same bits straight into the static rows [:bs]:
    temperatures[i] = clamp_min(float(t[i]), 1e-5)   (a NaN keeps its exact bits, -0.0 -> 1e-5, as torch's clamp_min)
    greedy_mask[i]  = top_ks[i] <= 1
with the stock broadcast rule (a one-element source fills every row). Anything the stock path would not accept exactly as here
(other shapes, dtypes, devices, sampling_info None) returns False and the caller runs the stock path unchanged.
v2: the clamp runs on the fp32 bits (integer compare + integer select). v1's float select differed from stock on about one row in 21
(run fe5f, fp32 and bf16 sources only); a float select / max may be rewritten by the compiler and need not keep a NaN's bits. fp32 and
bf16 sources are read as integers (bf16 widened by the 16-bit shift torch uses); fp16 / fp64 sources take the same cvt as torch."""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
WORD = "SGLANG_DV2_STAGE_FUSE"
_T_DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64)
_K_DTYPES = (torch.int32, torch.int64)
_LOGGED = set()


def requested() -> bool:
    """Fail-closed parse: unset / '' / '0' off, '1' on, anything else refused."""
    v = os.environ.get(WORD, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{WORD}={v!r}: expected 0 or 1")


@triton.jit
def _stage_kernel(t_ptr, t_stride, k_ptr, k_stride, temps_ptr, greedy_ptr, bs,
                  T_BCAST: tl.constexpr, K_BCAST: tl.constexpr, T_MODE: tl.constexpr, BLOCK: tl.constexpr, PLANT: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < bs
    if PLANT == 3:  # PLANT P3: one row past bs
        m = i <= bs
    if T_BCAST:
        x = tl.load(t_ptr + i * 0, mask=m)
    else:
        x = tl.load(t_ptr + i * t_stride, mask=m)
    # b = the fp32 bits of torch's .float(), with no float op for the compiler to rewrite on the fp32 / bf16 paths
    if T_MODE == 0:  # fp32 source read as int32
        b = x
    elif T_MODE == 1:  # bf16 source read as int16; torch widens bf16 by a 16-bit shift (keeps every NaN payload)
        b = x.to(tl.int32) << 16
    else:  # fp16 / fp64 source: the same cvt torch's .float() runs
        b = x.to(tl.float32).to(tl.int32, bitcast=True)
    # ordered t < 1e-5 on the bits: 0 <= b < bits(1e-5) (+0, denormals, small positives), or sign set and not NaN (-0.0, -inf included)
    lt = ((b >= 0) & (b < 0x3727C5AC)) | ((b < 0) & ((b & 0x7FFFFFFF) <= 0x7F800000))
    if PLANT == 1:  # PLANT P1: fmax swallows NaN
        c = tl.maximum(b.to(tl.float32, bitcast=True), 1e-5).to(tl.int32, bitcast=True)
    elif PLANT == 4:  # PLANT P4: wrong floor (1e-6)
        c = tl.where(((b >= 0) & (b < 0x358637BD)) | ((b < 0) & ((b & 0x7FFFFFFF) <= 0x7F800000)), 0x358637BD, b)
    elif PLANT == 5:  # PLANT P5: no clamp
        c = b
    else:
        c = tl.where(lt, 0x3727C5AC, b)  # bits(fp32(1e-5)): clamp_min's floor after .float()
    if K_BCAST:
        k = tl.load(k_ptr + i * 0, mask=m)
    else:
        k = tl.load(k_ptr + i * k_stride, mask=m)
    if PLANT == 2:  # PLANT P2: strict compare
        g = k < 1
    else:
        g = k <= 1
    tl.store(temps_ptr + i, c, mask=m)
    tl.store(greedy_ptr + i, g, mask=m)


def stage(temperatures: torch.Tensor, greedy_mask: torch.Tensor, bs: int, sampling_info, plant: int = 0) -> bool:
    """Write rows [:bs] of the static ``temperatures`` (fp32) / ``greedy_mask`` (bool) buffers; False = not handled (stock path)."""
    if sampling_info is None or bs <= 0:
        return False
    t, k = getattr(sampling_info, "temperatures", None), getattr(sampling_info, "top_ks", None)
    if not isinstance(t, torch.Tensor) or not isinstance(k, torch.Tensor):
        return False
    if t.dtype not in _T_DTYPES or k.dtype not in _K_DTYPES or temperatures.dtype != torch.float32 or greedy_mask.dtype != torch.bool:
        return False
    dev = temperatures.device
    if not (t.device == dev and k.device == dev and greedy_mask.device == dev and dev.type == "cuda"):
        return False
    if not (temperatures.is_contiguous() and greedy_mask.is_contiguous()) or temperatures.numel() < bs or greedy_mask.numel() < bs:
        return False
    try:
        tv, kv = t.view(-1), k.view(-1)
    except RuntimeError:
        return False
    tn, kn = min(int(tv.numel()), bs), int(kv.numel())
    if tn not in (bs, 1) or kn not in (bs, 1):
        return False
    if t.dtype == torch.float32:
        targ, mode = tv.view(torch.int32), 0
    elif t.dtype == torch.bfloat16:
        targ, mode = tv.view(torch.int16), 1
    else:
        targ, mode = tv, 2
    block = 256
    _stage_kernel[(triton.cdiv(bs, block),)](
        targ, targ.stride(0), kv, kv.stride(0), temperatures.view(torch.int32), greedy_mask, bs,
        T_BCAST=(tn == 1 and bs > 1), K_BCAST=(kn == 1 and bs > 1), T_MODE=mode, BLOCK=block, PLANT=int(plant),
    )
    if bs not in _LOGGED:
        _LOGGED.add(bs)
        logger.info("DV2_STAGE_FUSE ENGAGED bs %d: one kernel stages temperatures + greedy_mask (t %s, top_ks %s)", bs, t.dtype, k.dtype)
    return True
