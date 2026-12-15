"""Write-back encoder of the compressed HiCache host tier
(``kvcacheio/hicache_compress_encode.cuh``; used by ``srt/mem_cache/pool_host/compressed.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _kv_module(layers: int) -> Module:
    """The KV encoder for pools of ``layers`` layers (one warp per block, 2 * layers warps per page)."""
    args = make_cpp_args(layers)
    return load_jit(
        "hicache_compress_encode_kv",
        *args,
        cuda_files=["kvcacheio/hicache_compress_encode.cuh"],
        cuda_wrappers=[("encode_kv", f"&HiCacheCompressEncodeKv<{args}>::encode_kv")],
    )


@cache_once
def _idx_module(layers: int) -> Module:
    args = make_cpp_args(layers)
    return load_jit(
        "hicache_compress_encode_idx",
        *args,
        cuda_files=["kvcacheio/hicache_compress_encode.cuh"],
        cuda_wrappers=[("encode_idx", f"&HiCacheCompressEncodeIdx<{args}>::encode_idx")],
    )


def prebuild_idx(layers: int) -> None:
    _idx_module(layers)


def encode_kv(
    *,
    k_ptrs: torch.Tensor,
    v_ptrs: torch.Tensor,
    dev_tok: torch.Tensor,
    host_page: torch.Tensor,
    tail_id: torch.Tensor,
    enc: torch.Tensor,
    grp: torch.Tensor,
    stats: torch.Tensor,
    slots: torch.Tensor,
    slot_bytes: int,
    tails: torch.Tensor,
    tail_stride: int,
    src_stride: int,
    table_tag: int,
    block_quota: int,
) -> None:
    """Encode KV pages into their host slots on the current stream. ``dev_tok``: int64 first device token
    row of each page; ``host_page``: int64 host page ids; ``tail_id``: int32 reserved tails (CUDA). The layer count
    is ``k_ptrs.numel()``."""
    _kv_module(k_ptrs.numel()).encode_kv(
        k_ptrs, v_ptrs, dev_tok, host_page, tail_id, enc, grp, stats,
        slots.data_ptr(), slot_bytes, tails.data_ptr(), tail_stride, src_stride, table_tag, block_quota,
        torch.cuda.current_stream(dev_tok.device).cuda_stream,
    )


def encode_idx(
    *,
    layer_ptrs: torch.Tensor,
    dev_page: torch.Tensor,
    host_page: torch.Tensor,
    tail_id: torch.Tensor,
    enc: torch.Tensor,
    grp: torch.Tensor,
    stats: torch.Tensor,
    slots: torch.Tensor,
    slot_bytes: int,
    tails: torch.Tensor,
    tail_stride: int,
    item_bytes: int,
    table_tag: int,
    block_quota: int,
) -> None:
    """Encode indexer pages ([L layers][2048 B] device page rows, L = ``layer_ptrs.numel()``) into their host slots."""
    _idx_module(layer_ptrs.numel()).encode_idx(
        layer_ptrs, dev_page, host_page, tail_id, enc, grp, stats,
        slots.data_ptr(), slot_bytes, tails.data_ptr(), tail_stride, item_bytes, table_tag, block_quota,
        torch.cuda.current_stream(dev_page.device).cuda_stream,
    )
