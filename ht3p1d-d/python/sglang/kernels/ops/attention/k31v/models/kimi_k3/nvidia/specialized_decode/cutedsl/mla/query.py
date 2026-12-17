# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Partial port from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/mla/query.py (l.178-192):
# Modified by NVIDIA (wattn L-DSAIDX, 12-02-2026, K3.1 internal): only pow2_ceil and half_warp_max (what dsa/index.py imports), code unchanged.
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Uint32

from ..common.primitives import bits_float, float_bits


@cute.jit
def pow2_ceil(value: Float32):
    """exp2(ceil(log2(value))) of a positive normal FP32, bit-exact."""
    bits = Uint32(float_bits(value))
    exponent = bits >> 23
    if bits & 0x7FFFFF:
        exponent += 1
    return bits_float(exponent << 23)


@cute.jit
def half_warp_max(value: Float32):
    for shift in cutlass.range_constexpr(3, -1, -1):
        value = cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, 1 << shift))
    return value
