from __future__ import annotations

import os

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_activation_cuda_cflags,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


def _make_name(*args):
    return "kimi_k3_" + "_".join(str(a) for a in args)


@cache_once
def _jit_situ_and_mul_module(in_dtype: torch.dtype, out_dtype: torch.dtype) -> Module:
    """Compile and cache the JIT SiTU-and-mul module for an (in, out) dtype pair."""
    args = make_cpp_args(in_dtype, out_dtype, is_arch_support_pdl())
    return load_jit(
        _make_name("situ_and_mul"),
        *args,
        cuda_files=["kimi_k3/situ_and_mul.cuh"],
        cuda_wrappers=[("run", f"SituAndMulKernel<{args}>::run")],
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


def situ_and_mul(
    input: torch.Tensor,
    out: Optional[torch.Tensor],
    beta: float,
    linear_beta: Optional[float],
) -> torch.Tensor:
    """Fused SiTU (SoftCap-GLU) activation.

    gate_out = beta * tanh(gate / beta) * sigmoid(gate)
    up_out   = linear_beta * tanh(up / linear_beta)  [if linear_beta is not None]
    output   = gate_out * up_out

    Parameters
    ----------
    input       : bf16 or fp32 CUDA tensor [*, 2*D]
    out         : optional pre-allocated CUDA tensor [*, D]; its dtype selects
                  the output dtype (bf16 for an fp32 input)
    beta        : gate softcap scalar (e.g. 4.0)
    linear_beta : up softcap scalar (e.g. 25.0), or None to skip
    """
    hidden_size = input.shape[-1] // 2
    if out is None:
        out_dtype = torch.bfloat16 if input.dtype == torch.float32 else input.dtype
        out = input.new_empty(*input.shape[:-1], hidden_size, dtype=out_dtype)

    # 2D inputs may be row-strided (e.g. a slice of a fused-GEMM output) when
    # the row stride is a whole number of the kernel's 32-byte vectors of the
    # wider dtype; other inputs keep the dense-view path.
    widest = max(input.element_size(), out.element_size())
    if input.dim() == 2 and input.stride(1) == 1 and input.stride(0) * widest % 32 == 0:
        input_2d = input
    else:
        input_2d = input.contiguous().view(-1, hidden_size * 2)
    out_2d = out.view(-1, hidden_size)

    has_linear_beta = linear_beta is not None
    module = _jit_situ_and_mul_module(input_2d.dtype, out_2d.dtype)
    module.run(
        input_2d,
        out_2d,
        float(beta),
        float(linear_beta) if has_linear_beta else 0.0,
        has_linear_beta,
    )
    return out


@cache_once
def _jit_situ_and_mul_mxfp8_module(vec: int, block: int = 256) -> Module:
    if block == 256:
        args = make_cpp_args(vec, is_arch_support_pdl())
        name = _make_name("situ_and_mul_mxfp8", vec)
    else:
        args = make_cpp_args(vec, is_arch_support_pdl(), block)
        name = _make_name("situ_and_mul_mxfp8", vec, block)
    return load_jit(
        name,
        *args,
        cuda_files=["kimi_k3/situ_and_mul.cuh"],
        cuda_wrappers=[("run", f"SituAndMulMxfp8Kernel<{args}>::run")],
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


def situ_and_mul_mxfp8(
    input: torch.Tensor, beta: float, linear_beta: Optional[float], vec: int = 16
) -> Tuple[torch.Tensor, torch.Tensor]:
    """situ_and_mul (bf16 [N, 2*D] -> bf16 [N, D]) then FlashInfer
    mxfp8_quantize(is_sf_swizzled_layout=True) in one kernel; returns the same
    bytes: e4m3 [N, D] and 128x4-swizzled UE8M0 scales [round_up(N, 128) * D / 32].
    Needs D % 128 == 0 and a row stride that is a multiple of vec (8 or 16 outputs a thread)."""
    n, hidden_size = input.shape[0], input.shape[1] // 2
    q = input.new_empty((n, hidden_size), dtype=torch.uint8)
    sf = input.new_empty(((n + 127) // 128 * 128 * hidden_size // 32,), dtype=torch.uint8)
    has_linear_beta = linear_beta is not None
    block = 256
    if (
        os.environ.get("SGLANG_R1210_KDANORM_SITU", "0") == "1"
        and input.shape == (16384, 12288)
        and input.dtype == torch.bfloat16
        and input.is_contiguous()
        and vec == 16
    ):
        block = 128
    _jit_situ_and_mul_mxfp8_module(vec, block).run(
        input,
        q,
        sf,
        float(beta),
        float(linear_beta) if has_linear_beta else 0.0,
        has_linear_beta,
    )
    return q.view(torch.float8_e4m3fn), sf
