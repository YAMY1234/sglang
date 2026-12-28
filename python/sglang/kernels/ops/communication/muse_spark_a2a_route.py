"""Received expert ids -> FlashInfer routing metadata in one kernel (MSPARK_ROUTE_FUSED).

After a fence dispatch that skipped FlashInfer's sanitize, ``route_received`` waits for each
peer's rows, masks the ids of rows past the peer's count, unpacks the per-token scales from the
block scales' sign bits and writes one tile's ``TrtllmMoERoutingMetadataSlot``; the FP4 MoE then
runs with ``routing_metadata=`` and skips its routing kernel
(``jit/csrc/muse_spark/a2a_route.cuh``).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# FlashInfer's timeoutCycles(): seconds times an assumed 2 GHz clock64().
_ASSUMED_CLOCK_HZ = 2_000_000_000
# Tile-N candidates of the TRT-LLM gen FP4 MoE; buffers are sized for the largest need.
_TILES = (8, 16, 32, 64, 128, 192, 256)
NUM_LOCAL_EXPERTS = 16
MAX_ROWS_PER_PEER = 1024


@cache_once
def _jit_module(top_k: int, live_only: bool = False) -> Module:
    args = make_cpp_args(top_k, is_arch_support_pdl())
    if live_only:
        args.append("true")
    return load_jit(
        "muse_spark_a2a_route",
        *args,
        cuda_files=["muse_spark/a2a_route.cuh"],
        cuda_wrappers=[("run", f"MuseSparkA2ARoute<{args}>::run")],
    )


def _max_ctas(num_tokens: int, top_k: int, num_experts: int, tile: int) -> int:
    # Routing::getMaxNumCtasInBatchDim (flashinfer/trtllm/fused_moe/runner.h).
    remaining = num_tokens * top_k
    filled = min(num_experts, remaining)
    return filled + (remaining - filled) // tile


class RouteBuffers:
    """Graph-stable routing metadata storage for up to `max_rows` received rows, shared by every
    layer of one rank (each layer's MoE has consumed it before the next layer's route writes)."""

    def __init__(self, max_rows: int, top_k: int, num_experts: int, device) -> None:
        max_ctas = max(_max_ctas(max_rows, top_k, num_experts, t) for t in _TILES)
        max_padded = max(
            _max_ctas(max_rows, top_k, num_experts, t) * t for t in _TILES
        )

        def ints(n: int) -> torch.Tensor:
            return torch.zeros(n, dtype=torch.int32, device=device)

        self.top_k, self.num_experts = top_k, num_experts
        self.padded_tokens = ints(1)
        self.expanded_to_permuted = ints(max_rows * top_k)
        self.permuted_to_token = ints(max_padded + 1)
        self.histogram = ints(max(2 * num_experts, 512))
        self.tokens_per_expert = ints(num_experts)
        self.cta_to_batch = ints(max_ctas)
        self.cta_to_mn_limit = ints(max_ctas)
        self.live_ctas = ints(1)


@functools.cache
def route_buffers(device: int, max_rows: int, top_k: int, num_experts: int) -> RouteBuffers:
    return RouteBuffers(max_rows, top_k, num_experts, torch.device("cuda", device))


def route_received(
    a2a,
    buffers: RouteBuffers,
    ids: torch.Tensor,
    sf: torch.Tensor,
    pts: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_offset: int,
    tile: int,
    picks: torch.Tensor | None = None,
    live_only: bool = False,
):
    """Run the route kernel on the open fence round of `a2a` (ids [ep*T, top_k] int32 and
    sf [ep*T, H/16] uint8 are its receive views; pts [ep*T] fp32 gets the per-token scales)
    and return the routing metadata slot of `tile`."""
    from flashinfer.fused_moe.core import TrtllmMoERoutingMetadataSlot

    state, index, meta = a2a._round, a2a._index, a2a.metainfo
    rows = ids.shape[0]
    b = buffers
    _jit_module(b.top_k, live_only).run(
        a2a.workspace,
        ids,
        sf,
        pts,
        b.expanded_to_permuted,
        b.permuted_to_token,
        b.tokens_per_expert,
        b.cta_to_batch,
        b.cta_to_mn_limit,
        b.padded_tokens,
        b.live_ctas,
        a2a.ep_rank,
        state["tokens_per_rank"],
        int(meta[index.FLAG_VAL_OFFSET_INDEX]),
        int(meta[index.DISPATCH_COMPLETION_FLAGS_OFFSET_INDEX]),
        int(meta[index.RECV_COUNTERS_OFFSET_INDEX]),
        expert_offset,
        tile,
        a2a.params.invalid_expert_id,
        a2a.config.timeout_sec * _ASSUMED_CLOCK_HZ,
        picks,
    )
    max_ctas = _max_ctas(rows, b.top_k, b.num_experts, tile)
    return TrtllmMoERoutingMetadataSlot(
        tile_n=tile,
        total_num_padded_tokens=b.padded_tokens,
        expanded_idx_to_permuted_idx=b.expanded_to_permuted[: rows * b.top_k],
        permuted_idx_to_token_idx=b.permuted_to_token[: max_ctas * tile + 1],
        expert_weights=topk_weights,
        expert_count_histogram=b.histogram,
        num_tokens_per_expert=b.tokens_per_expert,
        cta_idx_xy_to_batch_idx=b.cta_to_batch[:max_ctas],
        cta_idx_xy_to_mn_limit=b.cta_to_mn_limit[:max_ctas],
        num_non_exiting_ctas=b.live_ctas,
    )
