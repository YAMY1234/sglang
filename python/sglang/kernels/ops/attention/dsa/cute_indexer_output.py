# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Map completed CuTe indexer selections from window-relative keys to KV slots.

The mapping matches ``fstk_select_kernel`` / ``fstk_select2_kernel`` in
``fused_indexer_topk.cuh``: ``(page_table[batch, rel >> bits] << bits) |
(rel & (page_size - 1))``. Invoke this once after boundary recovery and any
overflow repair, while both of those steps still use relative indices.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _map_relative_indices_kernel(
    Relative,
    RowToBatch,
    PageTable,
    Mapped,
    TOPK: tl.constexpr,
    PAGE_BITS: tl.constexpr,
    INPUT_ROW_STRIDE: tl.constexpr,
    INPUT_COL_STRIDE: tl.constexpr,
    BATCH_STRIDE: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr,
    OUTPUT_ROW_STRIDE: tl.constexpr,
    OUTPUT_COL_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    rel = tl.load(
        Relative + row * INPUT_ROW_STRIDE + col * INPUT_COL_STRIDE,
        col < TOPK,
        other=-1,
    )
    batch = tl.load(RowToBatch + row * BATCH_STRIDE).to(tl.int64)
    valid = (col < TOPK) & (rel >= 0)
    page = tl.load(
        PageTable + batch * TABLE_ROW_STRIDE + (rel >> PAGE_BITS),
        valid,
        other=0,
    )
    slot = (page << PAGE_BITS) | (rel & ((1 << PAGE_BITS) - 1))
    tl.store(
        Mapped + row * OUTPUT_ROW_STRIDE + col * OUTPUT_COL_STRIDE,
        tl.where(valid, slot, -1),
        col < TOPK,
    )


def map_relative_indices(
    out: torch.Tensor,
    row_to_batch: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    out_mapped: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Map int32 ``out[rows, topk]`` to served physical slots; preserve -1.

    Valid selections are relative to each request's key window, regardless of
    its start in concatenated K storage. ``page_table`` is int32 with contiguous
    columns and may have a padded row stride. ``row_to_batch`` is int32 [rows].
    The caller supplies valid batch/page indices. No device-to-host read occurs.

    Supplying ``out_mapped`` avoids an allocation. Exact in-place mapping
    (``out_mapped=out``) is supported; partially overlapping views are not.
    """
    if page_size <= 0 or page_size & (page_size - 1):
        raise ValueError("page_size must be a positive power of two")
    assert out.ndim == 2 and out.dtype == torch.int32 and out.is_cuda
    assert row_to_batch.shape == (out.shape[0],) and row_to_batch.dtype == torch.int32
    assert page_table.ndim == 2 and page_table.dtype == torch.int32
    assert page_table.stride(1) == 1
    assert row_to_batch.device == out.device and page_table.device == out.device
    if out_mapped is None:
        out_mapped = torch.empty_like(out)
    assert out_mapped.shape == out.shape and out_mapped.dtype == torch.int32
    assert out_mapped.device == out.device
    rows, topk = out.shape
    if rows == 0 or topk == 0:
        return out_mapped
    block = min(triton.next_power_of_2(topk), 2048)
    _map_relative_indices_kernel[(rows, triton.cdiv(topk, block))](
        out,
        row_to_batch,
        page_table,
        out_mapped,
        TOPK=topk,
        PAGE_BITS=page_size.bit_length() - 1,
        INPUT_ROW_STRIDE=out.stride(0),
        INPUT_COL_STRIDE=out.stride(1),
        BATCH_STRIDE=row_to_batch.stride(0),
        TABLE_ROW_STRIDE=page_table.stride(0),
        OUTPUT_ROW_STRIDE=out_mapped.stride(0),
        OUTPUT_COL_STRIDE=out_mapped.stride(1),
        BLOCK=block,
        num_warps=4,
    )
    return out_mapped
