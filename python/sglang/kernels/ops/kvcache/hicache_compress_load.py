"""HiCache compressed host pool: load-back entry points (C4 read path, c4/INTERFACE.md section 6).

The decoder reads the compressed host slots in place (pinned, device-addressable) and writes the device KV / indexer
pages, so it replaces the stock per-layer copy kernel at the same call site and keeps the per-layer overlap with the
forward. `SGLANG_HICACHE_COMPRESS_DEC_CTAS` caps its CTAs (one 1024-thread CTA per SM; default 64).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

DEC_CTAS = int(os.environ.get("SGLANG_HICACHE_COMPRESS_DEC_CTAS", "64"))
KV_ROW_BYTES = 512
IDX_ROW_BYTES = 2048

# Per-pool device pointer tables of the 13 indexer layer buffers (pools live for the server lifetime).
_idx_dst_tabs: dict[int, torch.Tensor] = {}


@cache_once
def _module() -> Module:
    return load_jit(
        "hicache_compress_load",
        cuda_files=["kvcacheio/hicache_compress_load.cuh"],
        cuda_wrappers=[
            ("run_kv", "&HiCacheCompressLoad::run_kv"),
            ("run_idx", "&HiCacheCompressLoad::run_idx"),
        ],
    )


def _rows(buf: torch.Tensor, row_bytes: int) -> torch.Tensor:
    """A device layer buffer ([rows, ...], each row contiguous) as a [rows, row_bytes] uint8 view."""
    flat = buf.view(torch.uint8)
    assert flat[0].is_contiguous() and flat[0].numel() == row_bytes, (buf.shape, buf.stride())
    return flat.as_strided((flat.shape[0], row_bytes), (flat.stride(0), 1))


def load_kv_layer(pool, host_indices, device_indices, layer_id, *, is_draft: bool) -> None:
    """Decode one layer's K and V pages of a load: same call contract as the stock load_to_device_per_layer."""
    if not is_draft and not 0 <= layer_id < pool.target_layer_num:
        return
    if host_indices.numel() == 0:
        return
    _module().run_kv(
        pool.slots,
        pool.tails,
        host_indices,
        device_indices,
        pool.codec.lut,
        pool.codec.grp,
        _rows(pool.device_k_buffers[layer_id], KV_ROW_BYTES),
        _rows(pool.device_v_buffers[layer_id], KV_ROW_BYTES),
        layer_id,
        pool.page_size,
        DEC_CTAS,
    )


def load_idx_layer(pool, host_indices, device_indices, layer_id, *, is_draft: bool) -> None:
    """The indexer block is a whole page (13 layers): decode it on the first target layer, no-op on the others.

    The L2 engine issues the target transfer's local layer 0 before any draft transfer of the same submission and
    before on_layer_done(0), so every indexer layer is on the device by the first layer event.
    """
    if is_draft or layer_id != 0 or host_indices.numel() == 0:
        return
    tab = _idx_dst_tabs.get(id(pool))
    if tab is None:
        tab = torch.tensor(
            [b.data_ptr() for b in pool.device_buffers],
            dtype=torch.uint64,
            device=pool.device_buffers[0].device,
        )
        _idx_dst_tabs[id(pool)] = tab
    _module().run_idx(
        pool.slots,
        pool.tails,
        host_indices,
        device_indices,
        pool.codec.lut,
        pool.codec.grp,
        tab,
        IDX_ROW_BYTES,
        pool.page_size,
        DEC_CTAS,
    )
