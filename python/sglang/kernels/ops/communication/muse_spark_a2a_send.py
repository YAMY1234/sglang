"""Source side of the Muse Spark per-token NVFP4 fence round."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _jit_module():
    return load_jit(
        "muse_spark_a2a_send",
        cuda_files=["muse_spark/a2a_send.cuh"],
        cuda_wrappers=[("run", "MuseSparkA2ASend::run")],
    )


def send_fused(a2a, scratch, x, norm, ids, weights, rows, sanitize):
    from flashinfer.moe_ep.backends.split.comm.nvlink_one_sided.communication import (
        MoEEpDispatchResult,
        check_round_owner,
    )

    state, index, meta = a2a._state, a2a._index, a2a.metainfo
    check_round_owner(a2a, state)
    rows = a2a._resolve_runtime_max_tokens_per_rank(rows)
    ep = a2a.ep_size
    offset = int(meta[index.DISPATCH_PAYLOAD_OFFSET_INDEX])
    offsets, recv = [], []
    for width, dtype in (
        (2048, torch.uint8),
        (256, torch.uint8),
        (8, torch.int32),
        (8, torch.float32),
    ):
        offsets.append(offset)
        recv.append(a2a._workspace_view(offset, dtype, (ep, rows, width)))
        offset = (offset + ep * rows * width * dtype.itemsize + 127) & ~127

    _jit_module().run(
        a2a.workspace,
        scratch,
        x,
        norm._get_effective_weight(),
        norm.eps,
        ids,
        weights,
        a2a.ep_rank,
        rows,
        int(meta[index.FLAG_VAL_OFFSET_INDEX]),
        int(meta[index.LOCAL_TOKEN_COUNTER_OFFSET_INDEX]),
        int(meta[index.SEND_COUNTERS_OFFSET_INDEX]),
        int(meta[index.RECV_COUNTERS_OFFSET_INDEX]),
        int(meta[index.DISPATCH_COMPLETION_FLAGS_OFFSET_INDEX]),
        int(meta[index.TOPK_TARGET_RANKS_OFFSET_INDEX]),
        int(meta[index.TOPK_TARGET_INDICES_OFFSET_INDEX]),
        *offsets,
        int(a2a.config.timeout_sec * 2_000_000_000),
    )
    if sanitize:
        a2a._module.moe_a2a_sanitize_expert_ids(
            recv[2],
            a2a.workspace,
            meta,
            a2a.ep_rank,
            a2a.params.invalid_expert_id,
            a2a._enable_pdl,
        )
    a2a._round = {
        "tokens_per_rank": rows,
        "local_num_tokens": x.shape[0],
        "combine_offset": int(meta[index.COMBINE_INPUT_OFFSET_INDEX]),
        "sentinel": False,
    }
    state["round_owner"] = a2a
    return MoEEpDispatchResult(
        hidden_states=recv[0].flatten(0, 1),
        hidden_states_scale=recv[1].flatten(0, 1),
        topk_ids=recv[2].flatten(0, 1),
        topk_weights=recv[3].flatten(0, 1),
        tokens_per_rank=rows,
        eplb_gathered_stats=None,
    )
