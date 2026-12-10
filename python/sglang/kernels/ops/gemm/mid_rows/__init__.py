"""TensorRT-LLM's mid-rows bf16 GEMM (vendored from the qwen4_exp modeling_v2 ops, image TRT_LLM_GIT_COMMIT 96033e95,
Apache-2.0; imports rewritten to this package) at TRT's DEP8 dispatch plans, for the 17..256-row decode GEMMs whose
weight streams before griddepcontrol.wait. SGLANG_L48_MID=1."""
import os

import torch

from .mid_rows_mm import Plan, default_plan, mid_mm_raw, mma_rows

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
_OUT_LO = int(os.environ.get("SGLANG_L69_OUT_LO", "17"))  # L69: GDN out_proj at 12..16 rows on TRT's 32-row plan (HC fold)
# L41: the MoE router (N=512; TRT's DEP8 MidMm plan, grid 10x4) and the QSA index qk projection (N=640) on mid_rows at
# every row count; cuBLAS nvjet split-K + splitKreduce otherwise. Same top-10 expert sets on 2304/2304 test rows.
_L41_ROUTER = os.environ.get("SGLANG_L41_MID_ROUTER", "0") == "1"
MID_ROUTER_MAX_ROWS = int(os.environ.get("SGLANG_L41_MID_ROUTER_MAX_ROWS", "256"))


def mid_plan(m: int, n: int, k: int):
    """(mpad, plan) for an [m, k] x [n, k]^T bf16 GEMM, or None where TRT's DEP8 run does not use mid_rows_mm."""
    if _L41_ROUTER and k == 2560 and n in (512, 640) and m <= MID_ROUTER_MAX_ROWS:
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


_engaged = set()


def mid_gemm(x: torch.Tensor, w: torch.Tensor, mp_plan) -> torch.Tensor:
    if w.shape not in _engaged:
        _engaged.add(w.shape)
        print(f"L48_MID_ENGAGED n={w.shape[0]} k={w.shape[1]} rows={x.shape[0]}", flush=True)
        if _L41_ROUTER and w.shape[1] == 2560 and w.shape[0] in (512, 640):
            print(f"L41_MID_ROUTER_ENGAGED n={w.shape[0]} rows={x.shape[0]} plan={mp_plan[1]}", flush=True)
    out = mid_mm_raw(x, w, mp_plan[1], mpad=mp_plan[0], pdl=True)
    if _L41_CHECK and w.shape[0] == 512 and w.shape[1] == 2560:
        _l41_router_check(x, w, out)
    return out


# SGLANG_L41_MID_ROUTER_CHECK=1 (accuracy arm only): every router call also runs the cuBLAS GEMM and counts, on device,
# rows whose top-10 expert set / order differs and the distinct experts each path selects; a side thread logs every 60 s.
_L41_CHECK = _L41_ROUTER and os.environ.get("SGLANG_L41_MID_ROUTER_CHECK", "0") == "1"
_L41_CNT: dict = {}


def _l41_router_check(x, w, out):
    if "c" not in _L41_CNT:
        if torch.cuda.is_current_stream_capturing():
            return
        _L41_CNT["c"] = torch.zeros(6, dtype=torch.int64, device=x.device)
        _l41_check_thread(x.device)
    ref = torch.nn.functional.linear(x, w)
    tm, tr = torch.topk(out.float(), 10, dim=-1).indices, torch.topk(ref.float(), 10, dim=-1).indices
    set_diff = (tm.sort(-1).values != tr.sort(-1).values).any(-1).sum()
    ord_diff = (tm != tr).any(-1).sum()
    act_m = torch.zeros(512, dtype=torch.int64, device=x.device).index_fill_(0, tm.reshape(-1), 1).sum()
    act_r = torch.zeros(512, dtype=torch.int64, device=x.device).index_fill_(0, tr.reshape(-1), 1).sum()
    one = torch.ones((), dtype=torch.int64, device=x.device)
    rows = torch.full((), x.shape[0], dtype=torch.int64, device=x.device)
    _L41_CNT["c"].add_(torch.stack([one, rows, set_diff, ord_diff, act_m, act_r]))


def _l41_check_thread(dev):
    import threading
    import time

    def loop():
        torch.cuda.set_device(dev)
        st = torch.cuda.Stream(dev)
        while True:
            time.sleep(60)
            with torch.cuda.stream(st):
                c = _L41_CNT["c"].tolist()
            print(f"L41_ROUTER_CHECK calls={c[0]} rows={c[1]} set_differ={c[2]} order_differ={c[3]} "
                  f"active_mid_per_call={c[4] / max(c[0], 1):.2f} active_cublas_per_call={c[5] / max(c[0], 1):.2f}", flush=True)

    threading.Thread(target=loop, daemon=True, name="l41-router-check").start()
