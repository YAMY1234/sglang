"""Prefill HyperConnection boundary without the normalized copy (TP1, hc 4, hidden 2560, rank 320, bf16).

One write-back and the next read's mix in three launches, TRT-LLM's rstd pipeline (vendored in ``_trt``):
  1. qwen4_exp_hc_inject_rstd: combined = residual + a * block_output (a = 2 sigmoid(total / 4) in fp32 from this
     read's gate totals, so the combined streams are hc_combine_extend's bits) and the next read's per-(row,
     branch) fp32 rstd; the [rows, 10240] normalized streams are never written;
  2. qwen4_exp_hc_first_rescale_tc: [W_down; W_inject] times bf16(combined * rstd * (1 + w)) formed on chip (2-CTA
     tcgen05): t = silu(x / 4) and the next gate's fp32 dot totals;
  3. qwen4_exp_hc_up_gate_mean_rstd: the up GEMM whose epilogue gates the normalized streams (fp32, formed in
     registers) and averages the branches.
Numerics against hc_combine_extend + the torch.compile mix: the combined streams are bitwise; rstd, the K order of
both GEMMs and the gate's tanh.approx sigmoid differ (Q2 order changes; tanh.approx is the decode boundary's default).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

HC, HS, LOWRANK = 4, 2560, 320
_FIRST_ROWS = 352  # [W_down (320); W_inject (4); zeros], the first projection's padded N
# K18: the write-back folded into the first projection (qwen4_exp_hc_first_fused) from this many rows (0 = off).
FUSED_MIN_ROWS = int(os.environ.get("SGLANG_HC_FUSED_FIRST_MIN_ROWS", "0"))
# K30: the fused first projection with the stream reduction in an 8-CTA cluster (DSMEM; no partials in HBM, no
# combine kernel, the next gate written by the same kernel) from this many rows (0 = off).
DSMEM_MIN_ROWS = int(os.environ.get("SGLANG_HC_DSMEM_FIRST_MIN_ROWS", "0"))
_GATE_STASH: list = []  # [(next totals, its gate)] of the last fused site
_FUSED_LOGGED: list = []
_DSMEM_LOGGED: list = []


@dataclass
class Site:
    """One read's weights in the layouts the kernels take, built once outside graph capture."""

    first: torch.Tensor  # [352, 10240] bf16
    up_t: torch.Tensor  # [320, 10240] transposed view of the [10240, 320] up weight
    norm_weight: torch.Tensor  # [10240] bf16
    norm_w1: torch.Tensor  # [10240] fp32, 1 + norm weight


def supported(hc_count: int, hidden_size: int, lowrank: int, dtype: torch.dtype) -> bool:
    return (hc_count, hidden_size, lowrank) == (HC, HS, LOWRANK) and dtype == torch.bfloat16


def prepare_site(w_down: torch.Tensor, w_inject: torch.Tensor, w_up: torch.Tensor, norm_weight: torch.Tensor) -> Site:
    first = torch.zeros((_FIRST_ROWS, HC * HS), dtype=torch.bfloat16, device=w_down.device)
    first[:LOWRANK] = w_down
    first[LOWRANK:LOWRANK + HC] = w_inject
    return Site(
        first=first,
        up_t=w_up.t(),
        norm_weight=norm_weight.contiguous(),
        norm_w1=(1.0 + norm_weight.float()).contiguous(),
    )


_inject = None


def warmup() -> None:
    """Import the vendored kernels (CuTe DSL compiles on the first call of each split)."""
    global _inject
    if _inject is None:
        from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_inject_rstd import (
            Qwen4ExpHcInjectRstd,
        )

        _inject = Qwen4ExpHcInjectRstd()


def prefill_boundary(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    partials: torch.Tensor,
    site: Site,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(combined, next_partials, mixed)``: the write-back gated by ``partials`` ([rows, 4] fp32 dot
    totals), the next read's [rows, 4] fp32 gate dot totals and its mixed input [rows, 2560]."""
    from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_first_rescale_tc import (
        hc_first_rescale,
    )
    from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_up_gate_mean_rstd import (
        hc_up_gate_mean_rstd,
    )

    warmup()
    rows = residual.shape[0]
    if DSMEM_MIN_ROWS > 0 and rows >= DSMEM_MIN_ROWS:
        from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_first_dsmem import (
            hc_first_dsmem,
        )
        from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_first_fused import (
            gate_from_totals,
        )

        if _GATE_STASH and _GATE_STASH[0][0] is partials:
            gate = _GATE_STASH[0][1]
        else:
            gate = gate_from_totals(partials, HC)
        gate_next = torch.empty_like(partials)
        combined, low, next_partials, rstd = hc_first_dsmem(
            residual, block_output, gate, site.norm_weight, site.first, HC, LOWRANK, eps, gate_out=gate_next
        )
        _GATE_STASH[:] = [(next_partials, gate_next)]
        if not _DSMEM_LOGGED:
            _DSMEM_LOGGED.append(True)
            import logging

            logging.getLogger(__name__).info("HC DSMEM first projection on (K30): rows >= %d, first rows=%d",
                                             DSMEM_MIN_ROWS, rows)
        mixed = hc_up_gate_mean_rstd(low, site.up_t, combined, rstd, site.norm_w1, HC)
        return combined, next_partials, mixed
    if FUSED_MIN_ROWS > 0 and rows >= FUSED_MIN_ROWS:
        from sglang.kernels.ops.gemm.hc_rstd._trt.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_first_fused import (
            gate_from_totals,
            hc_first_fused,
        )

        # The previous fused site's combine already wrote this site's gate from the totals it returned.
        if _GATE_STASH and _GATE_STASH[0][0] is partials:
            gate = _GATE_STASH[0][1]
        else:
            gate = gate_from_totals(partials, HC)
        gate_next = torch.empty_like(partials)
        combined, low, next_partials, rstd = hc_first_fused(
            residual, block_output, gate, site.norm_weight, site.first, HC, LOWRANK, eps, gate_out=gate_next
        )
        _GATE_STASH[:] = [(next_partials, gate_next)]
        if not _FUSED_LOGGED:
            _FUSED_LOGGED.append(True)
            import logging

            logging.getLogger(__name__).info("HC fused first projection on (K18): rows >= %d, first rows=%d",
                                             FUSED_MIN_ROWS, rows)
        mixed = hc_up_gate_mean_rstd(low, site.up_t, combined, rstd, site.norm_w1, HC)
        return combined, next_partials, mixed
    # The gate from this read's totals inside the combine: hc_combine_extend's a = 2 / (1 + exp(-total / hc)).
    combined, rstd = _inject(residual, block_output, partials, eps, HC, inject_totals=True)
    low, next_partials = hc_first_rescale(combined, rstd, site.norm_weight, site.first, HC, LOWRANK, True)
    mixed = hc_up_gate_mean_rstd(low, site.up_t, combined, rstd, site.norm_w1, HC)
    return combined, next_partials, mixed
