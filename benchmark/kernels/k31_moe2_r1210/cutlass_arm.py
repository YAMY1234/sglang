"""Native FlashInfer CUTLASS NVFP4 SiTU comparison arm.

Call ``prepare_raw(w13, s13, w2, s2, weights)`` before releasing the
checkpoint-order inputs used by ``cutedsl_a4w4_prefill.prepare_weights``.
The packed E2M1 values and dequantization scales are unchanged. The installed
FlashInfer ``prepare_cutlass_nvfp4_weights`` consumes contiguous [up, gate]
rows and swizzled group-16 E4M3 scales, whereas the served CuTe DSL path takes
alternating 64-row [up, gate] groups and MMA-layout scales.

The installed core.py has a separate optional ``backend="cake"`` dispatcher.
This arm explicitly selects ``backend="cutlass"`` and native ActivationType.Situ.
Input quantization is the served function, including its unit global scale.
FC1 activation/quantization and FC2 combination belong to CUTLASS and must pass
the harness's numerical check before any speedup is accepted.
"""

from dataclasses import dataclass, field

import torch


@dataclass
class _Prepared:
    # Retaining the source also prevents cache-key pointer reuse.
    source: object
    w13: torch.Tensor
    w2: torch.Tensor
    quant_scales: list[torch.Tensor]
    beta: torch.Tensor
    linear_beta: torch.Tensor
    workspaces: dict = field(default_factory=dict)


_prepared: dict[tuple, _Prepared] = {}


def _key(weights):
    return (weights.w13.device, weights.w13.data_ptr(), weights.w2.data_ptr())


def prepare_raw(w13, s13, w2, s2, weights):
    """Cache the exact CUTLASS layout and return the original served weights."""
    from sglang.srt.layers.moe.moe_runner import cutedsl_a4w4_prefill as served
    from sglang.srt.layers.quantization.utils import swizzle_blockscale

    key = _key(weights)
    if key in _prepared:
        return weights
    expected1 = (weights.num_experts, 2 * weights.inter, weights.hidden // 2)
    expected2 = (weights.num_experts, weights.hidden, weights.inter // 2)
    if tuple(w13.shape) != expected1 or tuple(w2.shape) != expected2:
        raise ValueError("Raw weights do not match the served expert geometry")
    sf13, g13 = served._nvfp4_scales(w13, s13)
    sf2, g2 = served._nvfp4_scales(w2, s2)
    # This checks the global exponents against the actual served preparation;
    # all block-scale conversion uses the same exact routine as that path.
    if not torch.equal(torch.exp2(g13.float()), weights.w1_alpha):
        raise ValueError("FC1 raw/served global scales differ")
    if not torch.equal(torch.exp2(g2.float()), weights.w2_alpha):
        raise ValueError("FC2 raw/served global scales differ")
    # Installed FlashInfer prepare.py:prepare_cutlass_nvfp4_weights documents
    # [up, gate] as its canonical input and quantizes it without a row swap.
    # Our synthetic/checkpoint source is [gate, up]. Rearrange bytes only.
    gate, up = w13.view(torch.uint8).chunk(2, dim=1)
    w13_cutlass = torch.cat((up, gate), dim=1)
    gate_sf, up_sf = sf13.chunk(2, dim=1)
    sf13 = torch.cat((up_sf, gate_sf), dim=1)
    sf13 = swizzle_blockscale(sf13.view(torch.float8_e4m3fn))
    sf2 = swizzle_blockscale(sf2.view(torch.float8_e4m3fn))
    prepared = _Prepared(
        source=weights,
        w13=w13_cutlass.view(torch.int64),
        w2=w2.view(torch.uint8).contiguous().view(torch.int64),
        quant_scales=[
            weights.unit_scale.reshape(()),
            sf13.view(torch.int32),
            weights.w1_alpha,
            weights.unit_scale.reshape(()),
            sf2.view(torch.int32),
            weights.w2_alpha,
        ],
        beta=torch.full_like(weights.w1_alpha, weights.beta),
        linear_beta=torch.full_like(weights.w1_alpha, weights.lbeta),
    )
    _prepared[key] = prepared
    return weights


def prepare(weights):
    """Return the cached layout; raw sources are required for first preparation."""
    try:
        return _prepared[_key(weights)]
    except KeyError:
        raise RuntimeError("Call cutlass_arm.prepare_raw before deleting raw weights") from None


def _workspace(prepared, num_tokens, top_k, output_dtype):
    from flashinfer.fused_moe.core import (
        ActivationType,
        cutlass_fused_moe_workspace_size,
    )

    weights = prepared.source
    stream = torch.cuda.current_stream(weights.w13.device).cuda_stream
    key = (num_tokens, top_k, output_dtype, stream)
    if key not in prepared.workspaces:
        size = cutlass_fused_moe_workspace_size(
            num_tokens,
            weights.hidden,
            weights.inter,
            weights.num_experts,
            top_k,
            x_dtype=torch.uint8,
            weight_dtype=torch.int64,
            output_dtype=output_dtype,
            activation_type=ActivationType.Situ,
            use_fused_finalize=True,
            device=weights.w13.device,
            backend="cutlass",
        )
        prepared.workspaces[key] = torch.empty(
            size, dtype=torch.uint8, device=weights.w13.device
        )
    return prepared.workspaces[key]


def run(weights, x, ids, route_w, output):
    """Full expert call; weight conversion/workspace setup are cached outside timing."""
    from flashinfer.fused_moe.core import ActivationType, cutlass_fused_moe
    from sglang.srt.layers.moe.moe_runner import cutedsl_a4w4_prefill as served

    prepared = prepare(weights)
    workspace = _workspace(prepared, x.shape[0], ids.shape[1], output.dtype)
    x_fp4, x_sf = served._quantize_tokens(weights, x)
    cutlass_fused_moe(
        input=x_fp4,
        input_sf=x_sf,
        swizzled_input_sf=False,
        token_selected_experts=ids.to(torch.int32),
        token_final_scales=route_w.to(torch.float32),
        fc1_expert_weights=prepared.w13,
        fc2_expert_weights=prepared.w2,
        quant_scales=prepared.quant_scales,
        output_dtype=output.dtype,
        output=output,
        activation_type=ActivationType.Situ,
        situ_beta=prepared.beta,
        situ_linear_beta=prepared.linear_beta,
        tune_max_num_tokens=x.shape[0],
        use_fused_finalize=True,
        workspace_buffer=workspace,
        backend="cutlass",
    )
    return output
