# SPDX-License-Identifier: Apache-2.0
"""Squared ReLU written straight as MXFP8: byte-exact against ``relu2(x,
fast_math=False)`` followed by ``mxfp8_quantize(..., is_sf_swizzled_layout=True)``,
without the BF16 activation in between."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.mxfp8_epilogue import mxfp8_empty, mxfp8_epilogue


@triton.jit
def _relu2_mxfp8_kernel(x_ptr, q_ptr, scale_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(axis=0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * K + offsets, mask=offsets < K, other=0.0).to(tl.float32)
    # The CUDA act_kernel: fmaxf(x, 0) squared in fp32, rounded to BF16.
    r = tl.maximum(x, 0.0)
    groups: tl.constexpr = K // 32
    mxfp8_epilogue(
        (r * r).to(tl.bfloat16), row, q_ptr, scale_ptr, K, BLOCK, groups, 0, groups
    )


def relu2_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``mxfp8_quantize(relu2(x, fast_math=False), is_sf_swizzled_layout=True)``
    of BF16 ``[rows, k]``, k a multiple of 32."""
    rows, k = x.shape
    if x.dtype != torch.bfloat16 or k % 32:
        raise ValueError(
            f"expected BF16 [rows, k % 32 == 0]; got {x.dtype} {tuple(x.shape)}"
        )
    q, scale = mxfp8_empty(rows, k, x.device)
    if rows:
        _relu2_mxfp8_kernel[(rows,)](
            x.contiguous(),
            q,
            scale,
            K=k,
            BLOCK=triton.next_power_of_2(k),
            num_warps=max(min(triton.next_power_of_2(triton.cdiv(k, 256)), 32), 4),
        )
    return q, scale
