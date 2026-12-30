# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time GLM projection weights."""

import torch


def _pack_scales(scale: torch.Tensor) -> torch.Tensor:
    """Pack four K-block exponents per int32, replicating each over 128 rows."""
    nb, kb = scale.shape
    words = (kb + 3) // 4
    exponents = torch.zeros((nb, words * 4), dtype=torch.uint8, device=scale.device)
    exponents[:, :kb] = scale.view(torch.int32) >> 23
    packed = torch.empty((words, nb * 128), dtype=torch.int32, device=scale.device)
    packed.view(words, nb, 128).copy_(exponents.view(torch.int32).t().unsqueeze(-1))
    return packed.t()


@torch.no_grad()
def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert BF16 [N, K] to E4M3 and DeepGEMM-packed UE8M0 block scales."""
    if (
        weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or any(d % 128 for d in weight.shape)
    ):
        raise ValueError("expected a BF16 matrix with both dimensions divisible by 128")
    n, k = weight.shape
    blocks = weight.contiguous().view(n // 128, 128, k // 128, 128)

    # One rounding, straight to the power-of-two scale: rounding to a free scale first adds a second FP8 rounding error.
    amax = blocks.abs().amax((1, 3), keepdim=True).float().clamp_min_(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    codes = (blocks * (1.0 / scale)).to(torch.float8_e4m3fn)
    return codes.view(n, k), _pack_scales(scale.view(n // 128, k // 128))


def prepare_weight(layer: torch.nn.Module) -> bool:
    """Replace a loaded, bias-free projection once. Return whether it was converted."""
    if "glm_fp8_scale" in layer._buffers:
        return False
    codes, scale = quantize_weight(layer.weight)
    layer.register_buffer("glm_fp8_scale", scale)
    layer.weight = torch.nn.Parameter(codes, requires_grad=False)
    return True
