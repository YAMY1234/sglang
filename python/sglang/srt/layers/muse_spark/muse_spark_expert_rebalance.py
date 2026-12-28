"""Bind Muse Spark DEP decode's post-load tensors to online expert rebalancing."""

import os

import torch
from sglang.srt.eplb.online_rebalance import (
    OnlineLayer,
    OnlineRebalance,
    exchange_group,
)


def online_layer(moe) -> OnlineLayer:
    experts = moe.experts
    tensors = [experts.gate_up_proj, experts.down_proj]
    if moe.nvfp4_checkpoint:
        # The two *_input_scale_quant tensors are layer-wide scalars.
        tensors.extend(
            [
                experts.gate_up_proj_weight_scale,
                experts.down_proj_weight_scale,
                experts.gate_up_proj_weight_scale_2,
                experts.down_proj_weight_scale_2,
                experts.gate_up_proj_input_scale,
                experts.down_proj_input_scale,
                experts.g1_alphas,
                experts.g1_alphas_up,
                experts.g2_alphas,
                experts.g1_scale_c,
            ]
        )

    gate = moe.gate

    def permute_router(order: torch.Tensor) -> None:
        for rows in (gate.weight, gate.e_score_correction_bias):
            rows.copy_(rows.index_select(0, order))
        # The split-BF16 router caches transposed copies, also held by graphs.
        if gate._split2_hi is not None:
            for columns in (gate._split2_hi, gate._split2_lo):
                columns.copy_(columns.index_select(1, order))

    return OnlineLayer(tensors, permute_router)


def make_online_rebalance(moe_layers, group) -> OnlineRebalance:
    try:
        schedule = tuple(map(int, os.environ["MSPARK_EPLB"].split(",")))
        if len(schedule) not in (4, 5):
            raise ValueError
    except ValueError as exc:
        raise ValueError(
            "Expected MSPARK_EPLB=first,period,swaps,later_swaps[,pairs]"
        ) from exc

    for moe in moe_layers:
        if moe.nvfp4_checkpoint and moe._dp_route is None:
            raise ValueError(
                "MSPARK_EPLB requires fused TRT-LLM FP4 routing with "
                "SGLANG_MUSE_DEP_A2A_PTFP4=1 and MSPARK_A2A_SCALEBITS=1"
            )

    manager = OnlineRebalance(
        [online_layer(moe) for moe in moe_layers],
        exchange_group(group),
        schedule,
        moe_layers[0].top_k,
        check_ties=os.environ.get("MSPARK_EPLB_CHECK_TIES") == "1",
    )
    for i, moe in enumerate(moe_layers):
        moe.online_picks = manager.stats.picks[i]
        if manager.stats.ties is not None:
            moe.online_ties = manager.stats.ties[i]
    return manager
