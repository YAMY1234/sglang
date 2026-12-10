"""TRT-LLM-gen NVFP4 routed MoE adapter, exact static weight representation.

Uses the serving tree's offline weight transformation and FlashInfer's public
routed entry. Synthetic source scale conversion is identical to served CuTe.
"""
import torch

_state = {}


def prepare_raw(w13, s13, w2, s2, weights):
    from sglang.srt.layers.moe.moe_runner import cutedsl_a4w4_prefill as a4w4
    from sglang.srt.layers.quantization.utils import prepare_static_weights_for_trtllm_fp4_moe

    sf13, _ = a4w4._nvfp4_scales(w13, s13)
    sf2, _ = a4w4._nvfp4_scales(w2, s2)
    # TRT-LLM's gated-act preparation expects [up, gate], unlike the checkpoint.
    order = torch.cat((torch.arange(weights.inter, 2 * weights.inter, device=w13.device),
                       torch.arange(weights.inter, device=w13.device)))
    w13 = w13.index_select(1, order)
    sf13 = sf13.index_select(1, order)
    a, sa, b, sb = prepare_static_weights_for_trtllm_fp4_moe(
        w13, w2, sf13, sf2, weights.hidden, weights.inter, weights.num_experts,
        is_gated=True)
    _state[id(weights)] = dict(w13=a, sf13=sa, w2=b, sf2=sb,
        beta=torch.full_like(weights.w1_alpha, weights.beta),
        lbeta=torch.full_like(weights.w1_alpha, weights.lbeta),
        ones=torch.ones_like(weights.w1_alpha))
    return weights


def run(weights, x, ids, route_w, *, output):
    from sglang.srt.layers.moe.moe_runner import cutedsl_a4w4_prefill as a4w4
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
    from flashinfer.tllm_enums import ActivationType, RoutingMethodType

    s = _state[id(weights)]
    xq, xs = a4w4._quantize_tokens(weights, x)
    trtllm_fp4_block_scale_routed_moe(
        topk_ids=(ids, route_w), routing_bias=None,
        hidden_states=xq, hidden_states_scale=xs,
        gemm1_weights=s["w13"], gemm1_weights_scale=s["sf13"],
        gemm1_bias=None, gemm1_alpha=s["beta"], gemm1_beta=s["lbeta"],
        gemm1_clamp_limit=None, gemm2_weights=s["w2"],
        gemm2_weights_scale=s["sf2"], gemm2_bias=None,
        output1_scale_scalar=s["ones"], output1_scale_gate_scalar=weights.w1_alpha,
        output2_scale_scalar=weights.w2_alpha, num_experts=weights.num_experts,
        top_k=ids.shape[1], n_group=0, topk_group=0,
        intermediate_size=weights.inter, local_expert_offset=0,
        local_num_experts=weights.num_experts, routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.TopK.value, do_finalize=True, enable_pdl=True,
        activation_type=ActivationType.Situ.value, output=output,
        tune_max_num_tokens=x.shape[0])
    return output
