# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT-LLM's mid-rows bf16 GEMM (vendored from the qwen4_exp modeling_v2 ops) at TRT's DEP8 dispatch plans,
for the 17..256-row decode GEMMs whose weight streams before griddepcontrol.wait. SGLANG_Q38_MID_ROWS_GEMM=1."""
import dataclasses
import os

import torch

from .mid_rows_mm import Plan, default_plan, mid_mm_raw, mid_mm_rt, mma_rows

# (rows hi, mpad rule, plan): modeling.py _INPROJ_RELEASE_PLANS (GDN / attention in_proj, K=2560)
_INPROJ = ((64, "op", Plan(1, 8, 5, 2, 16)), (96, "fine", Plan(1, 4, 8, 4, 16)), (128, "op", Plan(1, 4, 6, 4, 16)), (256, "fine", Plan(1, 4, 5, 1, 16)))
# (rows lo, hi, mpad, plan): modeling.py _OUT_PROJ_TABLE (N=2560, K=6144)
_OUT = ((17, 28, 32, Plan(12, 2, 8, 2)), (29, 32, 32, Plan(6, 4, 10, 1)), (33, 36, 48, Plan(6, 4, 10, 1)), (37, 40, 48, Plan(6, 4, 8, 2)),
        (41, 48, 48, Plan(6, 4, 10, 1)), (49, 64, 64, Plan(6, 4, 8, 2)), (65, 80, 80, Plan(6, 4, 4, 2)), (81, 96, 96, Plan(6, 4, 8, 2)),
        (97, 112, 112, Plan(6, 4, 8, 2)), (113, 128, 128, Plan(6, 4, 6, 2)), (129, 144, 144, Plan(6, 4, 6, 2)))
# SGLANG_Q38_MID_ROWS_OUT_KS8=1: 8-way split-K (160 CTAs) at 17-28 and 49-96 rows, -0.2..-0.4 us/call in the late
# chain (dense/README.md D1b; split-K sum order changes, deterministic).
if os.environ.get("SGLANG_Q38_MID_ROWS_OUT_KS8", "0") == "1":
    _OUT = tuple((lo, hi, mp, Plan(8, 4, 9, 2) if (hi <= 28 or 49 <= lo <= 96) else p) for lo, hi, mp, p in _OUT)
# SGLANG_Q38_MID_ROWS_INPROJ_DEEP=1: at <= 64 rows a deeper ring of half-size stages (kpb 4; same k order, bitwise).
# The post-wait stream is bound by ring bytes in flight, not by the MMAs (dres/A2-README.md).
if os.environ.get("SGLANG_Q38_MID_ROWS_INPROJ_DEEP", "0") == "1":
    _INPROJ = ((32, "op", Plan(1, 4, 11, 2, 16)), (64, "op", Plan(1, 4, 9, 2, 16))) + _INPROJ[1:]
# SGLANG_Q38_MID_ROWS_RING107=1 (DENSE4 R107): KS = 1 rings at MMA rows <= 64 may use sm_107's 327 KB (mid_rows_mm
# RING107_CAP), and the in_proj plans up to 64 rows ask for 16 stages (they get what fits: 16 at MMA rows 32, 13 at
# 64); same k order, bitwise. Chain bench (DENSE4.md §2): GDN -0.61 / -0.73 us/layer at 64 / 48 rows, ~0 at 96.
# =2 extends both to MMA rows <= 96 (the 80 / 96-row in_proj plans: 12 / 11 stages).
RING107_ROWS = {"1": 64, "2": 96}.get(os.environ.get("SGLANG_Q38_MID_ROWS_RING107", "0"), 0)


def ring107_inproj(table, rows=64):
    return tuple((hi, rule, dataclasses.replace(p, stages=16) if hi <= rows and p.ks == 1 else p) for hi, rule, p in table)


if RING107_ROWS:
    _INPROJ = ring107_inproj(_INPROJ, RING107_ROWS)
_INPROJ_N = (16480, 14080, 13312)  # GDN in; TRT attn in (qkv + index qk); SGLang attn qkv (index qk is separate)
# in_proj rows up to which mid_rows runs (and the up kernel in front releases early).
INPROJ_MAX_ROWS = int(os.environ.get("SGLANG_Q38_MID_ROWS_INPROJ_MAX_ROWS", "256"))
# Below 17 rows, GDN out_proj from this row count runs TRT's 32-row plan (used with the HC out_proj fold).
_OUT_LO = int(os.environ.get("SGLANG_Q38_MID_ROWS_OUT_MIN_ROWS", "17"))
# The MoE router (N=512; TRT's DEP8 MidMm plan, grid 10x4) and the QSA index qk projection (N=640) on mid_rows at
# every row count; cuBLAS split-K otherwise.
_MID_ROUTER = os.environ.get("SGLANG_Q38_MID_ROWS_ROUTER", "0") == "1"
MID_ROUTER_MAX_ROWS = int(os.environ.get("SGLANG_Q38_MID_ROWS_ROUTER_MAX_ROWS", "256"))
# N values the router key covers: 512 = MoE router, 640 = QSA index_qk_proj (side stream).
_MID_ROUTER_NS = tuple(int(v) for v in os.environ.get("SGLANG_Q38_MID_ROWS_ROUTER_NS", "512,640").split(","))
# SGLANG_Q38_MID_ROWS_ROUTER_RT=R (ROUTER1): the MoE router (N 512) at R+1..256 rows on 32-row tiles (`mid_mm_rt`,
# Plan(8,4,5,0): cuBLAS's 8 x 320 K cut), so a CTA's split-K partial stays 16 KB at any M. 0: off.
_MID_ROUTER_RT = int(os.environ.get("SGLANG_Q38_MID_ROWS_ROUTER_RT", "0"))


def mid_plan(m: int, n: int, k: int):
    """(mpad, plan) for an [m, k] x [n, k]^T bf16 GEMM, or None where TRT's DEP8 run does not use mid_rows_mm."""
    if _MID_ROUTER_RT and n == 512 and k == 2560 and _MID_ROUTER_RT < m <= 256:
        return 32, Plan(8, 4, 5, 0), "rt"  # (row tile, plan, row-tiled): only mid_gemm takes this form
    if _MID_ROUTER and k == 2560 and n in _MID_ROUTER_NS and m <= MID_ROUTER_MAX_ROWS:
        return mma_rows(m), (Plan(10, 4, 4, 0) if n == 512 else default_plan(n, k, m, False))
    if n == 2560 and k == 6144 and _OUT_LO <= m < 17:
        return 32, Plan(6, 4, 10, 1)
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


def mid_gemm(x: torch.Tensor, w: torch.Tensor, mp_plan) -> torch.Tensor:
    if len(mp_plan) == 3:
        return mid_mm_rt(x, w, mp_plan[1], mtile=mp_plan[0], pdl=True)
    return mid_mm_raw(x, w, mp_plan[1], mpad=mp_plan[0], pdl=True)
