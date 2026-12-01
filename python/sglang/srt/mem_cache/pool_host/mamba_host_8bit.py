"""8-bit host copies of the Mamba temporal state (SGLANG_HICACHE_MAMBA_HOST_8BIT, default off).

Lossy: not for counted runs until its accuracy is accepted. Per layer, a host slot holds
mu-law codes (int8, mu=255) followed by one bf16 absmax per (head, K) taken over V.
The pool quantizes on the device before the copy out and dequantizes after the copy in,
on the copy's own stream; conv and side states keep their dtype.
"""

import math
import os

import torch

ENABLED = os.environ.get("SGLANG_HICACHE_MAMBA_HOST_8BIT", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

MU = 255.0
QMAX = 127
_LOG1P_MU = math.log1p(MU)


def packed_bytes(state_shape) -> int:
    n = math.prod(state_shape)
    return n + n // state_shape[-2] * torch.bfloat16.itemsize


def _scale_shape(state_shape):
    return (*state_shape[:-2], 1, state_shape[-1])


def quantize_into(x: torch.Tensor, out: torch.Tensor) -> None:
    """x: [n, *state_shape]; out: [n, packed_bytes(state_shape)] uint8."""
    n, codes = x.shape[0], x[0].numel()
    xf = x.float()
    amax = xf.abs().amax(dim=-2, keepdim=True).clamp(min=1e-30).to(torch.bfloat16)
    y = torch.sign(xf) * torch.log1p(MU * (xf / amax.float()).abs().clamp(max=1.0))
    q = torch.round(y / _LOG1P_MU * QMAX).clamp(-QMAX, QMAX)
    out[:, :codes].view(torch.int8).copy_(q.reshape(n, codes))
    out[:, codes:].view(torch.bfloat16).copy_(amax.reshape(n, -1))


def dequantize(packed: torch.Tensor, state_shape, dtype: torch.dtype) -> torch.Tensor:
    n, codes = packed.shape[0], math.prod(state_shape)
    q = packed[:, :codes].view(torch.int8).reshape(n, *state_shape).float()
    amax = packed[:, codes:].view(torch.bfloat16).reshape(n, *_scale_shape(state_shape))
    x = torch.sign(q) * amax.float() * torch.expm1(q.abs() / QMAX * _LOG1P_MU) / MU
    return x.to(dtype)
