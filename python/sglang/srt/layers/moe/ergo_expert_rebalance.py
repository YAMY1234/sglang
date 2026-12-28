"""Bind Ergo's DeepGEMM expert storage and slot-ordered router to online EP."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from sglang.srt.environ import envs
from sglang.srt.eplb.online_rebalance import OnlineLayer, OnlineRebalance

if TYPE_CHECKING:
    from sglang.srt.models.ergo import ErgoMoEFeedForward


def online_layer(module: ErgoMoEFeedForward) -> OnlineLayer:
    experts = module.experts
    tensors = []
    for weight, scale in (experts.mega_l1_weights, experts.mega_l2_weights):
        # Localized weights are domain-major. Packed scales stay MN-major.
        tensors.extend(weight.unbind(0) if weight.ndim == 4 else (weight,))
        tensors.append(scale if scale.is_contiguous() else scale.transpose(1, 2))

    def permute_router(order: torch.Tensor) -> None:
        for rows in (
            module.gate_kernel,
            module.router_bias,
            module.expert_output_norm.scale,
        ):
            rows.copy_(rows.index_select(0, order))

    return OnlineLayer(tensors, permute_router)


def make_ergo_online_rebalance(model, group) -> OnlineRebalance:
    from sglang.srt.runtime_context import get_exec

    schedule = tuple(map(int, envs.SGLANG_ERGO_ONLINE_EPLB.get().split(",")))
    if len(schedule) not in (4, 5):
        raise ValueError(
            "Expected SGLANG_ERGO_ONLINE_EPLB=first,period,swaps,later_swaps[,pairs]"
        )

    modules = [
        block.feed_forward
        for block in model.model.layers[model.config.num_dense_blocks :]
    ]
    if group.size() == 1:
        raise ValueError("Online expert placement requires EP size > 1")
    if get_exec().moe.init_expert_location != "trivial" or any(
        m.local_logical_expert_ids is not None for m in modules
    ):
        raise ValueError("Online expert placement requires trivial initial placement")
    if any(m.persistent_experts is not None for m in modules):
        raise ValueError("Online expert placement cannot use persistent experts")
    if not modules or not all(
        m.use_mega_moe and m.experts._mega_moe_weights_built for m in modules
    ):
        raise ValueError("Online expert placement requires DeepGEMM MegaMoE")

    manager = OnlineRebalance(
        [online_layer(m) for m in modules],
        group,
        schedule,
        model.config.num_experts_per_tok,
        dtype=torch.int32,
    )
    for module, row in zip(modules, manager.stats.picks):
        module.online_stats = {"cumulative_local_expert_recv_stats": row}
    return manager
