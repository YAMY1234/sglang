# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/index.py (DsaIndex.kernel, MXFP4 branch).
# Modified by NVIDIA (wattn L-DSAIDX, 12-02-2026, K3.1 internal): MXFP4 index cache only, and one added store of the head weights as
# FP32 [B, 32] (Float32 of the same BF16 value) beside the BF16 ones; every other line is the vendored kernel's FP4 branch.
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32

from sglang.kernels.ops.attention.k31v.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import at, load_bf16x8
from sglang.kernels.ops.attention.k31v.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.index import (
    DIM,
    FP4_WEIGHT,
    DsaIndex,
    fp4_query_rows,
    insert_key,
    quantize_fp4_query,
)


class DsaIndexW32(DsaIndex):
    """DsaIndex on an MXFP4 index cache that also writes the head weights as FP32 [B, 32]."""

    @cute.kernel
    def kernel(self, args):
        projected, iq, norm_w, norm_b, cache, slots, q_out, w_out, w32_out, eps = args
        tid, _, _ = cute.arch.thread_idx()
        token, _, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        half, column = lane // 16, (lane % 16) * 8
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        row, scales = fp4_query_rows(q_out, token)
        for p in cutlass.range_constexpr(2):
            head = p * 16 + warp * 2 + half
            values = load_bf16x8(at(iq, token, head * DIM + column), mutable=True)
            quantize_fp4_query(values, 8, row, scales, head, lane % 16, lane)
            if lane % 16 == 0:
                wv = Float32(projected[token, self.weight + head])
                wb = BFloat16(wv * Float32(FP4_WEIGHT))
                w_out[token, head] = wb
                w32_out[token, head] = Float32(wb)
        if warp == 0:
            key = projected, self.key, norm_w, norm_b, cache, slots, token, eps
            insert_key(*key, self.mx, lane)
