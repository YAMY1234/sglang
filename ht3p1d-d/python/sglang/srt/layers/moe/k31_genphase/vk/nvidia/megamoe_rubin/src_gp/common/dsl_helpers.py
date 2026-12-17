# Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/megamoe_rubin/src_gp/common/dsl_helpers.py (vllm.* imports rewritten to sglang.srt.layers.moe.k31_genphase.vk; code otherwise unchanged)
"""Tensor annotations shared by kernel families."""

import cutlass.cute as cute


@cute.jit
def mark_alignment(tensor: cute.Tensor, byte_alignment: int) -> cute.Tensor:
    pointer = tensor.iterator
    return cute.make_tensor(
        cute.make_ptr(pointer.dtype, pointer.toint(), pointer.memspace, assumed_align=byte_alignment), tensor.layout
    )
