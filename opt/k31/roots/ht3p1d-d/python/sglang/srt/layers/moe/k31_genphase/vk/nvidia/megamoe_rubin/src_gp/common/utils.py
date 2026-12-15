# Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/megamoe_rubin/src_gp/common/utils.py (vllm.* imports rewritten to sglang.srt.layers.moe.k31_genphase.vk; code otherwise unchanged)
"""Integer arithmetic shared by host and DSL callers."""


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def round_up(value, alignment):
    return ceil_div(value, alignment) * alignment
