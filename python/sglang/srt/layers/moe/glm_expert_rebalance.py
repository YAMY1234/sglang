"""Online placement for GLM decode with SM107 FlashInfer MegaMoE."""

import torch
import torch.distributed as dist
from sglang.srt.eplb.online_rebalance import (
    OnlineLayer,
    OnlineRebalance,
    PickStatistics,
)


def check_config(value, moe, parallel, model_config):
    schedule = tuple(map(int, value.split(",")))
    if len(schedule) not in (5, 6):
        raise ValueError(
            "Expected SGLANG_GLM_ONLINE_EPLB=first,period,swaps,later_swaps,pairs[,sample]"
        )
    # Core passes are layer-atomic, so one layer must fit the pair budget.
    _, _, swaps, later, pairs, *sample = schedule
    if pairs < max(1, swaps, later) or (sample and sample[0] < 1):
        raise ValueError(
            "Require positive sample and pairs >= max(1, swaps, later_swaps)"
        )
    if (
        moe.init_expert_location != "trivial"
        or moe.ep_num_redundant_experts
        or moe.enable_eplb
        or moe.ep_dispatch_algorithm is not None
        or moe.elastic_ep_backend
    ):
        raise ValueError(
            "GLM online EPLB requires fixed EP and trivial initial placement"
        )
    if (
        moe.moe_a2a_backend != "flashinfer_megamoe"
        or moe.moe_runner_backend != "flashinfer_megamoe"
        or model_config.quantization != "modelopt_fp4"
    ):
        raise ValueError("GLM online EPLB requires FlashInfer MegaMoE and ModelOpt FP4")
    config = model_config.hf_config
    ep = parallel.moe_ep_size
    if (
        ep < 2
        or ep != parallel.tp_size
        or ep != parallel.num_dp_ranks
        or parallel.attn_tp_size != 1
        or not parallel.attn_dp_enabled
        or parallel.pp_size != 1
        or config.n_routed_experts % ep
    ):
        raise ValueError("GLM online EPLB requires equal EP shards and TP = DP = EP")
    if (
        config.num_experts_per_tok != 8
        or config.n_group != 1
        or config.topk_group != 1
        or config.moe_layer_freq != 1
    ):
        raise ValueError("Expected consecutive single-group top-8 MoE layers")
    return schedule


def online_layer(moe) -> OnlineLayer:
    experts = moe.experts
    local = experts.num_local_experts
    tensors = []
    for tensor in (
        experts.w13_weight,
        experts.w13_weight_scale,
        experts.w2_weight,
        experts.w2_weight_scale,
        experts.w13_weight_scale_2,
        experts.w2_weight_scale_2,
        experts.g1_alphas,
        experts.g1_alphas_up,
        experts.g2_alphas,
        experts.w2_input_scale_quant,
    ):
        # Undo view transposes in stride order. Exchange the transformed bytes
        # without materializing a contiguous copy behind FlashInfer's back.
        axes = sorted(range(tensor.ndim), key=tensor.stride, reverse=True)
        rows = tensor.permute(axes)
        if not rows.is_contiguous() or rows.size(0) != local:
            raise ValueError(
                f"Unsupported expert layout {tensor.shape}, {tensor.stride()}"
            )
        tensors.append(rows)

    gate = moe.gate
    bias = gate.e_score_correction_bias
    if bias is None or moe.topk.topk_config.correction_bias is not bias:
        raise ValueError("GLM TopK must use the live gate correction bias")
    # The two checkpoint input scales are replicated across EP ranks.
    replicated = (gate.weight, bias, experts.w13_input_scale, experts.w2_input_scale)
    if any(len(t) != experts.num_experts for t in replicated):
        raise ValueError("Expected one router and input scale row per global expert")

    def permute_router(order: torch.Tensor) -> None:
        for rows in replicated:
            rows.copy_(rows.index_select(0, order))

    return OnlineLayer(tensors, permute_router)


class SenderStatistics(PickStatistics):
    """Count physical ids on the sender and sum both placement windows over EP."""

    def __init__(self, receiver, max_rows, top_k):
        self.receiver = receiver
        layers = len(receiver.picks)
        self.local = receiver.local * len(receiver.gathered) + 1
        self.counters = receiver.counters.new_zeros(layers * self.local)
        self.picks = self.counters.view(layers, self.local)
        self.base = torch.empty_like(self.counters)
        self.window = self.counters.new_zeros((2, self.counters.numel()))
        self.ids = self.counters.new_empty((layers, max_rows, top_k), dtype=torch.int32)
        ids = self.ids.flatten(1)
        indices = self.counters.new_empty(ids.shape)
        ones = self.counters.new_ones(()).expand_as(ids)
        # Prepare views once so sampling only dispatches the add and scatter.
        self.samples = [
            (ids[:, :n], indices[:, :n], ones[:, :n])
            for n in range(0, ids.size(1) + 1, top_k)
        ]

    def count(self, rows):
        ids, indices, ones = self.samples[rows]
        # Column zero discards masked (-1) ids without dynamic compaction.
        torch.add(ids, 1, out=indices)
        self.picks.scatter_add_(1, indices, ones)

    def gather(self):
        torch.sub(self.counters, self.base, out=self.window[1])
        self.snapshot()
        dst = self.receiver
        dist.all_reduce(self.window, group=dst.group)
        slots = self.window.view(2, len(self.picks), self.local)[:, :, 1:]
        # Restore the core's [owner, window, layer, local slot] order.
        by_owner = slots.unflatten(2, (-1, dst.local)).permute(2, 0, 1, 3)
        dst.gathered.view_as(by_owner).copy_(by_owner)
        dst.host.copy_(dst.gathered, non_blocking=True)
        dst.ready.record()

    def read(self, previous, current):
        return self.receiver.read(previous, current)


class GlmOnlineRebalance(OnlineRebalance):
    def __init__(self, modules, group, schedule, max_rows):
        self.sample = schedule[5] if len(schedule) == 6 else 8
        super().__init__([online_layer(m) for m in modules], group, schedule[:5], 8)
        self.stats = SenderStatistics(self.stats, max_rows, self.top_k)
        self.serving = False
        _check_start(self.exchange, modules)
        for moe, ids in zip(modules, self.stats.ids):
            moe.experts.online_topk_ids = ids
            # Only the SM107 kernel stages routes itself; elsewhere the hook's copy is captured.
            fused = moe.experts._flashinfer_megamoe_sm107_variant is not None
            moe.topk.register_forward_hook(_save_unfused_ids(ids, fused))

    def after_target(self, rows):
        if not self.serving:
            return
        self.start()
        if rows and (self.step + 1) % self.sample == 0:
            self.stats.count(rows)
        self.on_forward_pass_end()


def _save_unfused_ids(buffer, fused=True):
    def save(module, inputs, output):
        # Before the first workspace exists the regular router owns its ids.
        ids = output.topk_ids
        if ids.data_ptr() != buffer.data_ptr():
            if fused and ids.is_cuda and torch.cuda.is_current_stream_capturing():
                raise ValueError("GLM online EPLB requires fused routes during capture")
            buffer[: len(ids)].copy_(ids)

    return save


def make_glm_online_rebalance(model, group, schedule, max_rows):
    config = model.config
    blocks = model.model.layers
    first = config.first_k_dense_replace
    if len(blocks) != config.num_hidden_layers or first >= len(blocks):
        raise ValueError("Expected the complete target stack without MTP layers")
    modules = [blocks[i].mlp for i in range(first, len(blocks))]
    for i, moe in enumerate(modules, first):
        if moe.is_nextn or moe.layer_id != i:
            raise ValueError("Only target MoE layers can be rebalanced")
        experts = moe.experts
        if (
            not moe._stages_megamoe_route_quant
            or experts._flashinfer_megamoe_sm107_variant not in (None, "inference")
            or experts.w13_input_scale_quant.ndim != 0
        ):
            raise ValueError("Expected NVFP4 MegaMoE without SM107 training kernels")
        if (
            experts.num_experts != config.n_routed_experts
            or experts.num_local_experts * group.size() != config.n_routed_experts
        ):
            raise ValueError("Expected equal local expert counts on every layer")
    return GlmOnlineRebalance(modules, group, schedule, max_rows)


@torch.no_grad()
def _check_start(exchange, modules):
    import logging

    # Compare adjacent EP ranks around a ring. Reuse the exchange buffers
    # before graph capture and reduce the mismatch count once at startup.
    ep, rank = exchange.ep, exchange.rank
    bad = torch.zeros(1, dtype=torch.int32, device=exchange.send.device)
    sends, receives = [0] * ep, [0] * ep
    for moe in modules:
        tables = (
            moe.gate.weight,
            moe.gate.e_score_correction_bias,
            moe.experts.w13_input_scale,
            moe.experts.w2_input_scale,
        )
        size = sum(t.nbytes for t in tables)
        send, recv = exchange.send[:size], exchange.recv[:size]
        torch.cat([t.contiguous().view(torch.uint8).flatten() for t in tables], out=send)
        sends[(rank + 1) % ep] = receives[(rank - 1) % ep] = size
        dist.all_to_all_single(recv, send, receives, sends, group=exchange.group)
        bad.add_((send != recv).any())
    dist.all_reduce(bad, group=exchange.group)
    if rank == 0:
        logging.getLogger(__name__).info(
            "EPLB_CHECK start layers=%d slots=%d tensors=%d tables=%d same_on_all_ranks=%s",
            len(modules), exchange.local * ep, len(exchange.layers[0].tensors),
            len(tables), bad.item() == 0,
        )
