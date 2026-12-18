from typing import Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_mla_rows_into_pack_kernel(
    src_metadata,
    row_indices,
    pack,
    num_rows,
    BLOCK_SIZE: tl.constexpr,
):
    layer_id = tl.program_id(0)
    block_id = tl.program_id(1)
    metadata_offset = layer_id * 4
    src = tl.load(src_metadata + metadata_offset).to(pack.dtype)
    row_nbytes = tl.load(src_metadata + metadata_offset + 1)
    pack_offset = tl.load(src_metadata + metadata_offset + 2)
    src_row_stride = tl.load(src_metadata + metadata_offset + 3)

    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    layer_nbytes = num_rows * row_nbytes
    mask = offsets < layer_nbytes
    row = offsets // row_nbytes
    byte = offsets % row_nbytes
    src_row = tl.load(row_indices + row, mask=mask, other=0)
    values = tl.load(src + src_row * src_row_stride + byte, mask=mask)
    tl.store(pack + pack_offset + offsets, values, mask=mask)


def copy_mla_rows_into_pack(
    kv_data_ptrs: Sequence[int],
    row_indices: torch.Tensor,
    pack: torch.Tensor,
    token_item_lens: Sequence[int],
    src_token_item_lens: Optional[Sequence[int]] = None,
) -> None:
    if src_token_item_lens is None:
        src_token_item_lens = token_item_lens
    if not (len(kv_data_ptrs) == len(token_item_lens) == len(src_token_item_lens)):
        raise ValueError(
            "KV pointers, copy widths, and source strides length mismatch: "
            f"{len(kv_data_ptrs)}, {len(token_item_lens)}, {len(src_token_item_lens)}"
        )
    if not kv_data_ptrs:
        return

    n = int(row_indices.numel())
    metadata = []
    offset = 0
    for ptr, item_len, src_item_len in zip(
        kv_data_ptrs, token_item_lens, src_token_item_lens
    ):
        item_len = int(item_len)
        if item_len <= 0:
            raise ValueError(f"MLA token item length must be positive, got {item_len}")
        metadata.extend((int(ptr), item_len, offset, int(src_item_len)))
        offset += n * item_len

    src_metadata = torch.tensor(metadata, dtype=torch.int64, device=pack.device)
    max_item_len = max(int(item_len) for item_len in token_item_lens)
    grid = (len(kv_data_ptrs), triton.cdiv(n * max_item_len, 1024))
    _copy_mla_rows_into_pack_kernel[grid](
        src_metadata,
        row_indices,
        pack,
        n,
        BLOCK_SIZE=1024,
    )



@triton.jit
def _copy_paged_rows_into_pack_kernel(
    metadata,
    src_rows,
    out_rows,
    pack,
    num_rows,
    PAGE_ROWS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    entry = tl.program_id(0)
    block_id = tl.program_id(1)
    src = tl.load(metadata + entry * 4).to(pack.dtype)
    row_nbytes = tl.load(metadata + entry * 4 + 1)
    pack_offset = tl.load(metadata + entry * 4 + 2)
    page_nbytes = tl.load(metadata + entry * 4 + 3)

    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_rows * row_nbytes
    row = offsets // row_nbytes
    byte = offsets % row_nbytes
    src_row = tl.load(src_rows + row, mask=mask, other=0)
    out_row = tl.load(out_rows + row, mask=mask, other=0)
    src_at = (src_row // PAGE_ROWS) * page_nbytes + (src_row % PAGE_ROWS) * row_nbytes
    out_at = (out_row // PAGE_ROWS) * page_nbytes + (out_row % PAGE_ROWS) * row_nbytes
    values = tl.load(src + src_at + byte, mask=mask)
    tl.store(pack + pack_offset + out_at + byte, values, mask=mask)


def copy_paged_rows_into_pack(
    entries: Sequence[Tuple[int, int, int]],
    src_rows: torch.Tensor,
    out_rows: torch.Tensor,
    pack: torch.Tensor,
    *,
    page_rows: int,
    page_nbytes: int,
) -> None:
    """Copy rows between paged buffers of one page layout, slot for slot.

    A page holds ``page_rows`` rows, and each piece of a row (an index key, its
    scale) sits at ``page * page_nbytes + piece offset + slot * piece bytes``.
    ``entries`` holds (source address of the piece, piece bytes, its offset in
    ``pack``), one per buffer and piece. Row ``src_rows[i]`` of each source
    lands in row ``out_rows[i]`` of its region of ``pack``.
    """
    n = int(src_rows.numel())
    if not entries or n == 0:
        return
    metadata = []
    for src, row_nbytes, pack_offset in entries:
        if int(row_nbytes) <= 0:
            raise ValueError(f"Paged row piece must be positive, got {row_nbytes}")
        metadata.extend((int(src), int(row_nbytes), int(pack_offset), int(page_nbytes)))
    metadata = torch.tensor(metadata, dtype=torch.int64, device=pack.device)
    max_row_nbytes = max(int(row_nbytes) for _, row_nbytes, _ in entries)
    grid = (len(entries), triton.cdiv(n * max_row_nbytes, 1024))
    _copy_paged_rows_into_pack_kernel[grid](
        metadata, src_rows, out_rows, pack, n, PAGE_ROWS=page_rows, BLOCK_SIZE=1024
    )
