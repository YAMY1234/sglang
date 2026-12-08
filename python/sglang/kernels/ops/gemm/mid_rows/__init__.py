"""TensorRT-LLM's mid-rows bf16 GEMM (vendored from the qwen4_exp modeling_v2 ops, image TRT_LLM_GIT_COMMIT 96033e95,
Apache-2.0; imports rewritten to this package) at TRT's DEP8 dispatch plans, for the 17..256-row decode GEMMs whose
weight streams before griddepcontrol.wait. SGLANG_L48_MID=1."""
import os

import torch

from .mid_rows_mm import Plan, mid_mm_raw, mma_rows

# (rows hi, mpad rule, plan): modeling.py _INPROJ_RELEASE_PLANS (GDN / attention in_proj, K=2560)
_INPROJ = ((64, "op", Plan(1, 8, 5, 2, 16)), (96, "fine", Plan(1, 4, 8, 4, 16)), (128, "op", Plan(1, 4, 6, 4, 16)), (256, "fine", Plan(1, 4, 5, 1, 16)))
# (rows lo, hi, mpad, plan): modeling.py _OUT_PROJ_TABLE (N=2560, K=6144)
_OUT = ((17, 28, 32, Plan(12, 2, 8, 2)), (29, 32, 32, Plan(6, 4, 10, 1)), (33, 36, 48, Plan(6, 4, 10, 1)), (37, 40, 48, Plan(6, 4, 8, 2)),
        (41, 48, 48, Plan(6, 4, 10, 1)), (49, 64, 64, Plan(6, 4, 8, 2)), (65, 80, 80, Plan(6, 4, 4, 2)), (81, 96, 96, Plan(6, 4, 8, 2)),
        (97, 112, 112, Plan(6, 4, 8, 2)), (113, 128, 128, Plan(6, 4, 6, 2)), (129, 144, 144, Plan(6, 4, 6, 2)))
_INPROJ_N = (16480, 14080, 13312)  # GDN in; TRT attn in (qkv + index qk); SGLang attn qkv (index qk is separate)
# in_proj rows up to which mid_rows runs (and the up kernel in front releases early). Behind SGLang's Triton up kernel
# mid loses to cuBLAS at 120 rows (+0.7 us) and wins at 48 (-0.3..-0.7 us); behind the L42 TRT up kernel it wins at both.
INPROJ_MAX_ROWS = int(os.environ.get("SGLANG_L48_MID_INPROJ_MAX_ROWS", "256"))


def mid_plan(m: int, n: int, k: int):
    """(mpad, plan) for an [m, k] x [n, k]^T bf16 GEMM, or None where TRT's DEP8 run does not use mid_rows_mm."""
    if m < 17:
        return None
    if k == 2560 and n in _INPROJ_N and m <= INPROJ_MAX_ROWS:
        for hi, rule, p in _INPROJ:
            if m <= hi:
                return (mma_rows(m) if rule == "op" else -(-m // 16) * 16), p
    if n == 2560 and k == 6144:
        for lo, hi, mp, p in _OUT:
            if lo <= m <= hi:
                return mp, p
    return None


_engaged = set()


def mid_gemm(x: torch.Tensor, w: torch.Tensor, mp_plan) -> torch.Tensor:
    if w.shape not in _engaged:
        _engaged.add(w.shape)
        print(f"L48_MID_ENGAGED n={w.shape[0]} k={w.shape[1]} rows={x.shape[0]}", flush=True)
    return mid_mm_raw(x, w, mp_plan[1], mpad=mp_plan[0], pdl=True)
