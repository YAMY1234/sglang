# Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/megamoe_rubin/src/sources/__init__.py (vllm.* imports rewritten to sglang.srt.layers.moe.k31_genphase.vk; code otherwise unchanged)
"""Exported MegaMoE KernelClass entry points."""

from .kernel_src.rubin.inference.mega.block_scaled_swap_ab_mega_moe_kernel_gen_specialized import (
    BlockScaledSwapAbGenphaseMoeKernel as RubinInferenceGenphaseMegaMoE,
)
from .kernel_src.rubin.inference.mega.block_scaled_swap_ab_mega_moe_kernel import (
    BlockScaledSwapAbMegaMoeKernel as RubinInferenceMegaMoE,
)

__all__ = [
    "RubinInferenceGenphaseMegaMoE",
    "RubinInferenceMegaMoE",
]
