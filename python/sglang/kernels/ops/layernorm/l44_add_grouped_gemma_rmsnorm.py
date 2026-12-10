"""SGLANG_L44_ELFOLD: broadcast residual add folded into grouped_gemma_rmsnorm (bit-identical to the pair)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module(group_size: int, dtype: torch.dtype) -> Module:
    if dtype not in (torch.bfloat16, torch.float16) or group_size <= 0 or group_size % 512:
        raise RuntimeError(f"unsupported dtype {dtype} / group_size {group_size}")
    args = make_cpp_args(group_size, is_arch_support_pdl(), dtype)
    return load_jit(
        "l44_add_grouped_gemma_rmsnorm",
        *args,
        cuda_files=["elementwise/l44_add_grouped_gemma_rmsnorm.cuh"],
        cuda_wrappers=[
            ("l44_add_grouped_gemma_rmsnorm", f"L44AddGroupedGemmaRMSNormKernel<{args}>::run")
        ],
    )


def add_grouped_gemma_rmsnorm(hidden, addend, weight, group_size, eps):
    """hidden [M, G*group_size] += addend [M, group_size] broadcast over G (in place, bf16-rounded as
    torch's add); returns grouped_gemma_rmsnorm(hidden, weight, group_size, eps)."""
    out = torch.empty_like(hidden)
    _jit_module(group_size, hidden.dtype).l44_add_grouped_gemma_rmsnorm(hidden, addend, weight, out, eps)
    return out
