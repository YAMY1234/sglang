# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time GLM projection weights, adapted from TensorRT-LLM's quantize_weight."""

import torch


# W8GLM/lowm/weights.py with the final scale packing changed for MXFP8.
def _pack_scales(scale: torch.Tensor) -> torch.Tensor:
    # A 128x128 block has one exponent across all 128 rows and four MX groups.
    exp = (scale.view(torch.int32) >> 23).to(torch.uint8)
    return exp[:, :, None, None].expand(-1, -1, 128, 4).contiguous().flatten()


@torch.no_grad()
def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert BF16 [N, K] to E4M3 and MXFP8-packed UE8M0 block scales."""
    n, k = weight.shape
    # The last KV block of qkv_a has just 64 rows.
    if n % 128:
        weight = torch.nn.functional.pad(weight, (0, 0, 0, -n % 128))
    blocks = weight.contiguous().view(-1, 128, k // 128, 128)

    # DeepGEMM per_block_cast_to_fp8(use_ue8m0=False). Keep the first FP8 rounding.
    scale = blocks.abs().amax((1, 3), keepdim=True).float().clamp_min_(1e-4) / 448.0
    first = (blocks * (1.0 / scale)).to(torch.float8_e4m3fn)

    # TensorRT-LLM resmooth_to_fp8_e8m0 recomputes amax on the decoded values.
    decoded = first.float().mul_(scale)
    del first
    amax = decoded.abs().amax((1, 3), keepdim=True).clamp_min_(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    codes = decoded.mul_(1.0 / scale).to(torch.float8_e4m3fn)
    return codes.view(-1, k)[:n], _pack_scales(scale.view(-1, k // 128))


_ATTN = {
    "q_b_proj": "self_attn.q_b_proj",
    "o_proj": "self_attn.o_proj",
    "qkv_a": "self_attn.fused_qkv_a_proj_with_mqa",
}
_DENSE = {"dense_gate_up": "mlp.gate_up_proj", "dense_down": "mlp.down_proj"}
_SHARED = {
    "shared_gate_up": "mlp.shared_experts.gate_up_proj",
    "shared_down": "mlp.shared_experts.down_proj",
}


def install(model, selection, logger):
    from sglang.kernels.ops.gemm.glm_fp8_dense import GlmFp8Linear

    names = {name.strip() for name in selection.split(",")}
    methods = {}
    before = after = count = 0
    for i in range(model.start_layer, min(model.end_layer, 78)):
        block = model.layers[i]
        for name, path in (_ATTN | (_DENSE if i < 3 else _SHARED)).items():
            if name not in names and "all" not in names:
                continue
            layer = block.get_submodule(path)
            before += layer.weight.nbytes
            codes, scale = quantize_weight(layer.weight)
            layer.weight = torch.nn.Parameter(codes, requires_grad=False)
            layer.register_buffer("glm_fp8_scale", scale)
            after += codes.untyped_storage().nbytes() + scale.nbytes
            if name not in methods:
                methods[name] = GlmFp8Linear(layer)
            layer.quant_method = methods[name]
            if name == "qkv_a":
                block.input_layernorm.fuse_input_quant(layer)
            elif name in ("dense_gate_up", "shared_gate_up"):
                block.post_attention_layernorm.fuse_input_quant(layer)
            count += 1
    logger.info(
        "GLM FP8 prefill dense stage=%d modules=%d bytes=%d->%d layers=%s",
        model.pp_group.rank_in_group,
        count,
        before,
        after,
        ",".join(methods),
    )
