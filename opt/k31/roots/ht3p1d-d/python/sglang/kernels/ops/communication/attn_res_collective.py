"""Kimi-K3 attention-residual aggregation fused with an NVLS pull reduce-scatter
or a direct multicast all-gather (the collective variants of attn_res_fused_tma)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.attention.attn_res import _jit_fused_tma_module, _tuning
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from sglang.kernels.ops.communication.all_reduce import Communicator

_COMM_MAP: dict[int, Communicator] = {}


def register_comm(comm: Communicator) -> None:
    # One communicator per world_size per process -- see the note in
    # communication/all_reduce_residual.py::register_comm. The ops key only on world_size, so an
    # overwrite here would hand the old group's callers the new group's peer
    # pointers.
    prev = _COMM_MAP.get(comm.world_size)
    assert prev is None or prev is comm, (
        f"a different communicator is already registered for world_size="
        f"{comm.world_size}"
    )
    _COMM_MAP[comm.world_size] = comm


@register_custom_op(mutates_args=["out", "prefix_out"])
def _attn_res_fused_pull_rs_op(
    world_size: int,
    input: torch.Tensor,
    residual: torch.Tensor | None,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    prefix_out: torch.Tensor,
    nvb: int,
    eps: float,
    input_mc_ptr: int,
    max_blocks: int,
    chunk_rows: int,
    occupancy: int,
    consumer_regs: int,
) -> None:
    _jit_fused_tma_module(chunk_rows, occupancy, consumer_regs).run_pull_rs(
        _COMM_MAP[world_size],
        input,
        residual,
        bank,
        cw,
        ow,
        out,
        prefix_out,
        nvb,
        eps,
        input_mc_ptr,
        max_blocks,
    )


@register_custom_op(mutates_args=["bank", "out"])
def _attn_res_fused_direct_ag_op(
    world_size: int,
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    nvb: int,
    eps: float,
    output_mc_ptr: int,
    max_blocks: int,
    write_prefix: bool,
    chunk_rows: int,
    occupancy: int,
    consumer_regs: int,
) -> None:
    _jit_fused_tma_module(chunk_rows, occupancy, consumer_regs).run_direct_ag(
        _COMM_MAP[world_size],
        prefix_sum,
        bank,
        cw,
        ow,
        out,
        nvb,
        eps,
        output_mc_ptr,
        max_blocks,
        write_prefix,
    )


def attn_res_fused_direct_ag(
    world_size: int,
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    output_mc_ptr: int,
    max_blocks: int = 128,
    write_prefix: bool = False,
) -> torch.Tensor:
    """Fuse local attention-residual aggregation with direct multicast AG.

    `out` is the full symmetric [world * local_tokens, H] output. Each rank
    aggregates its local token shard and multicast-stores normalized vectors
    directly from consumer registers into that rank's slice on every peer.
    """
    _attn_res_fused_direct_ag_op(
        world_size,
        prefix_sum,
        bank,
        cw,
        ow,
        out,
        nvb,
        eps,
        output_mc_ptr,
        max_blocks,
        write_prefix,
        *_tuning(nvb, prefix_sum.shape[0]),
    )
    return out


def attn_res_fused_pull_rs(
    world_size: int,
    input: torch.Tensor,
    residual: torch.Tensor | None,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    prefix_out: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    input_mc_ptr: int,
    max_blocks: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused NVLS pull RS + local residual + TMA attention aggregation.

    `input` is the full TP-partial o_proj tensor in multicast symmetric
    memory. Every rank reduces only its contiguous token shard, optionally
    adds its already-local residual, materializes that prefix in `prefix_out`,
    and feeds it directly to the fused attention-residual aggregation/norm.
    """
    _attn_res_fused_pull_rs_op(
        world_size,
        input,
        residual,
        bank,
        cw,
        ow,
        out,
        prefix_out,
        nvb,
        eps,
        input_mc_ptr,
        max_blocks,
        # prefix_out, not input: the shard this rank actually aggregates.
        *_tuning(nvb, prefix_out.shape[0]),
    )
    return out, prefix_out


@register_custom_op(mutates_args=["bank", "out_q", "out_sf"])
def _attn_res_fused_direct_ag_mxfp8_op(
    world_size: int,
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out_q: torch.Tensor,
    out_sf: torch.Tensor,
    nvb: int,
    eps: float,
    data_mc_ptr: int,
    sf_mc_ptr: int,
    max_blocks: int,
    write_prefix: bool,
    chunk_rows: int,
    occupancy: int,
    consumer_regs: int,
) -> None:
    _jit_fused_tma_module(chunk_rows, occupancy, consumer_regs).run_direct_ag_mx(
        _COMM_MAP[world_size],
        prefix_sum,
        bank,
        cw,
        ow,
        out_q,
        out_sf,
        nvb,
        eps,
        data_mc_ptr,
        sf_mc_ptr,
        max_blocks,
        write_prefix,
        1,
    )


def attn_res_fused_direct_ag_mxfp8(
    world_size: int,
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out_q: torch.Tensor,
    out_sf: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    data_mc_ptr: int,
    sf_mc_ptr: int,
    max_blocks: int = 128,
    write_prefix: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """F2': attn_res_fused_direct_ag whose epilogue casts each normalized row to MXFP8 (bit-exact with flashinfer
    mxfp8_quantize(backend="cute-dsl", 128x4 swizzled scales, alignment 32) on the BF16 rows the stock op gathers) and multicasts
    7,168 FP8 bytes + 224 scale bytes a row instead of 14,336 BF16 bytes.

    out_q  : [world * T, 7168] uint8 view of a symmetric region (FP8 E4M3 data), multicast base data_mc_ptr
    out_sf : [ceil(world * T / 128) * 128 * 224] uint8 view of a symmetric region (swizzled E8M0), multicast base sf_mc_ptr;
             padding rows are never written (the GEMM reads rows < M only).
    Returns (q, sf) as the MXFP8 linear's input_scale path takes them: (out_q.view(float8_e4m3fn), out_sf).
    Direct (barrier) form only: the push all-gather's Lamport +0 sentinel is not safe for FP8 / E8M0 bytes.
    """
    _attn_res_fused_direct_ag_mxfp8_op(
        world_size,
        prefix_sum,
        bank,
        cw,
        ow,
        out_q,
        out_sf,
        nvb,
        eps,
        data_mc_ptr,
        sf_mc_ptr,
        max_blocks,
        write_prefix,
        *_tuning(nvb, prefix_sum.shape[0]),
    )
    return out_q.view(torch.float8_e4m3fn), out_sf
