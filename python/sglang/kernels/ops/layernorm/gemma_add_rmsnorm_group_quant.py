"""CUDA JIT Gemma fused add + RMSNorm that also emits the 1x128 block-FP8 input
of a DeepGEMM linear (column-major, TMA-aligned fp32 scales). Bitwise equal to
flashinfer ``gemma_fused_add_rmsnorm`` followed by
``sglang_per_token_group_quant_fp8(..., column_major_scales=True,
scale_tma_aligned=True)``; see ``elementwise/gemma_add_rmsnorm_group_quant.cuh``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.quantization.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module(dim: int, write_bf16: bool) -> Module:
    args = make_cpp_args(dim, write_bf16)
    return load_jit(
        "gemma_add_rmsnorm_group_quant",
        *args,
        cuda_files=["elementwise/gemma_add_rmsnorm_group_quant.cuh"],
        cuda_wrappers=[("run", f"GemmaAddRMSNormGroupQuantKernel<{args}>::run")],
    )


def covered(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> bool:
    d = x.shape[-1]
    return (
        x.dim() == 2
        and x.dtype == residual.dtype == weight.dtype == torch.bfloat16
        and x.shape == residual.shape
        and x.is_contiguous()
        and residual.is_contiguous()
        and d % 512 == 0
    )


def gemma_add_rmsnorm_group_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    write_bf16: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``residual += x``; returns the FP8 norm output and its scales. With
    ``write_bf16`` the bf16 norm output also overwrites ``x``."""
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = create_per_token_group_quant_fp8_output_scale(
        x.shape,
        x.device,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=False,
    )
    _jit_module(x.shape[-1], write_bf16).run(
        x, residual, weight, q, scale, eps
    )
    return q, scale
