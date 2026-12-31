# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time GLM projection weights in MXFP8."""

import torch

from sglang.kernels.ops.gemm.glm_fp8_dense import silu_mul_quant
from sglang.srt.environ import envs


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

    # One rounding, straight to the power-of-two scale: rounding to a free scale first adds a second FP8 rounding error.
    amax = blocks.abs().amax((1, 3), keepdim=True).float().clamp_min_(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    codes = (blocks * (1.0 / scale)).to(torch.float8_e4m3fn)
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


class _SiluMulQuant(torch.nn.Module):
    """act_fn of an MLP whose down_proj is on the FP8 path: returns down_proj's operand, no BF16 output."""

    def forward(self, gate_up):
        return silu_mul_quant(gate_up)


def _value_direct(attn):
    """o_proj's input straight from the value GEMM: nothing may read the BF16 value projection in between."""
    from sglang.kernels.ops.gemm import glm_v_fp8_gemm
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
        _SGLANG_EXPERIMENTAL_LORA_OPTI,
        is_kv_b_lora_active,
    )

    return (
        attn.dcp_size == 1
        and not attn.use_deep_gemm_bmm
        and not is_kv_b_lora_active(attn)
        and not _SGLANG_EXPERIMENTAL_LORA_OPTI
        and not hasattr(attn, "prepare_attention_output_gate")
        and glm_v_fp8_gemm.accepts_w_vc(attn.w_vc)
    )


def _act_direct(mlp):
    from sglang.srt.layers.activation import SiluAndMul

    return (
        mlp.swiglu_limit is None
        and not mlp.use_fused_clamp_act_mul
        and type(mlp.act_fn) is SiluAndMul
        and mlp.act_fn._forward_method in (None, mlp.act_fn.forward_cuda)
    )


def install(model, selection, logger):
    from sglang.kernels.ops.gemm.glm_fp8_dense import GlmFp8Linear

    names = {name.strip() for name in selection.split(",")}
    direct = {name.strip() for name in envs.SGLANG_GLM_P_FP8_DIRECT.get().split(",")}
    if "all" in direct:
        direct = {"v", "q_b", "shared_down"}
    direct_count = dict.fromkeys(sorted(direct - {""}), 0)
    methods = {}
    before = after = count = 0
    # A stage may hold a layer's attention or FFN only (SGLANG_PP_FFN_HANDOFF_STAGES).
    attn, ffn = range(model.start_layer, model.end_layer), model.ffn_layers
    for i in range(min(attn.start, ffn.start), min(max(attn.stop, ffn.stop), 78)):
        block = model.layers[i]
        modules = (_ATTN if i in attn else {}) | (
            (_DENSE if i < 3 else _SHARED) if i in ffn else {}
        )
        for name, path in modules.items():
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
            elif name == "q_b_proj" and "q_b" in direct:
                block.self_attn.q_a_layernorm.fuse_input_quant(layer)
                direct_count["q_b"] += 1
            elif name == "o_proj" and "v" in direct and _value_direct(block.self_attn):
                block.self_attn.glm_v_fp8 = True
                direct_count["v"] += 1
            elif name in ("dense_down", "shared_down") and "shared_down" in direct:
                mlp = block.get_submodule(path.rsplit(".", 1)[0])
                if _act_direct(mlp):
                    mlp.act_fn = _SiluMulQuant()
                    direct_count["shared_down"] += 1
            count += 1
    logger.info(
        "GLM FP8 prefill dense stage=%d modules=%d bytes=%d->%d layers=%s direct=%s",
        model.pp_group.rank_in_group,
        count,
        before,
        after,
        ",".join(methods),
        ",".join(f"{k}:{v}" for k, v in direct_count.items()) or "off",
    )
