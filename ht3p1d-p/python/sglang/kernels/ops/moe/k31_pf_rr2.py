"""K31PF RR2 v0.1 (prefill-k PFKG336.8, 12-05 PST, Claude Code; K3.1 campaign, VR200 internal; plain ASCII). Default OFF.

A warp-a-row MoE router (jit/csrc/moe/k31_rr2w.cuh) that returns the same bytes as the served route_radix for fp32 scores with
sorted=False. moe_route_radix.route_radix calls route() only when K31PF_RR2=1 (read once at import there), scores are fp32,
sorted=False and topk == 16; every other call keeps the served kernel. The first K31PF_RR2_LOG_FIRST (default 2) calls of each process
log one 'K31PF RR2 call' line (K-BOOT engagement term). module_planted(p) is for the unit only (separately named module, never used by
route()).
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

VER = "v0.1"
logger = logging.getLogger(__name__)
_LOG_FIRST = int(os.environ.get("K31PF_RR2_LOG_FIRST", "2") or 0)
_N = [0]


def _build(plant: int) -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    flags = ["-O3"] + (["-DK31_RR2_PLANT=%d" % plant] if plant else [])
    return load_jit(
        "k31_pf_rr2" + ("_plant%d" % plant if plant else ""),
        *args,
        cuda_files=["moe/k31_rr2w.cuh"],
        cuda_wrappers=[("run", f"K31Rr2wKernel<{args}>::run")],
        # No fast-math: the selection and the weights must stay bit-identical to the served router.
        extra_cuda_cflags=flags,
    )


@cache_once
def _module() -> Module:
    return _build(0)


def module_planted(plant: int) -> Module:
    """Unit only: the same kernel with K31_RR2_PLANT=plant (1 radix tie-break, 2 sum order, 3 fast-path tie-break)."""
    if plant not in (1, 2, 3):
        raise ValueError(plant)
    return _build(plant)


def route(
    scores: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_scale: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Same contract as moe_route_radix.route_radix(..., sorted=False) for fp32 scores: (weights [M, 16] fp32, ids [M, 16] int32)."""
    M = scores.shape[0]
    out_w = torch.empty((M, topk), dtype=torch.float32, device=scores.device)
    out_i = torch.empty((M, topk), dtype=torch.int32, device=scores.device)
    _module().run(scores, bias, out_w, out_i, topk, float(routed_scaling_factor), bool(renormalize), bool(apply_scale))
    _N[0] += 1
    if _N[0] <= _LOG_FIRST:
        logger.warning("K31PF RR2 %s call n=%d pid=%d M=%d stride=%d renorm=%d apply=%d", VER, _N[0], os.getpid(), M,
                       scores.stride(0), int(bool(renormalize)), int(bool(apply_scale)))
    return out_w, out_i


def calls() -> int:
    return _N[0]
