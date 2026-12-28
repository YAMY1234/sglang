"""Widen only active E4M3 key pages, preserving their physical addresses."""

import torch
import triton
import triton.language as tl

from .tiles import D, PAGE

KV_HEADS = 2
_PAGE_ELEMS = PAGE * KV_HEADS * D
_BLOCK = 4096


def page_ids(page_table, seq_lens):
    """Keep padding as -1 so the GPU never has to report a list size to the host."""
    starts = torch.arange(
        0, page_table.shape[1] * PAGE, PAGE, device=page_table.device, dtype=torch.int32
    )
    return page_table.masked_fill(starts >= seq_lens[:, None], -1).flatten()


@triton.jit
def _widen(k, scratch, ids, PAGE_ELEMS: tl.constexpr, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    page = tl.load(ids + block // (PAGE_ELEMS // BLOCK))
    if page < 0:
        return
    start = page.to(tl.int64) * PAGE_ELEMS + block % (PAGE_ELEMS // BLOCK) * BLOCK
    # Eight elements per vector align a 64-bit load with a 128-bit store.
    rows = start + tl.arange(0, BLOCK // 8) * 8
    offsets = rows[:, None] + tl.arange(0, 8)[None, :]
    tl.store(scratch + offsets, tl.load(k + offsets).to(tl.bfloat16))


def widen(k, scratch, ids):
    grid = (ids.numel() * (_PAGE_ELEMS // _BLOCK),)
    _widen[grid](k, scratch, ids, _PAGE_ELEMS, _BLOCK, num_warps=4)
