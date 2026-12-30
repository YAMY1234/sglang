"""Widen only active E4M3 key pages, preserving their physical addresses."""

import os

import torch
import triton
import triton.language as tl

from .tiles import D, PAGE

KV_HEADS = 2
_PAGE_ELEMS = PAGE * KV_HEADS * D
_BLOCK = 4096
_COMPACT = os.environ.get("SGLANG_ERGO_P_COMPACT_K") == "1"


@triton.jit
def _compact(table, lens, seen, ids, stride, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    pages = tl.cdiv(tl.load(lens + row), SIZE)
    if start >= pages:
        return
    col = start + tl.arange(0, BLOCK)
    page = tl.load(table + row * stride + col, col < pages, -1)
    # Only the first reference to each physical page reserves a slot.
    prev = tl.atomic_xchg(seen + page, 1, mask=page >= 0, sem="relaxed")
    first = ((page >= 0) & (prev == 0)).to(tl.int32)
    base = tl.atomic_add(ids, tl.sum(first, 0), sem="relaxed")
    tl.store(ids + base + tl.cumsum(first, 0), page, first != 0)


def page_ids(page_table, seq_lens, pool_pages):
    if _COMPACT:
        # ids[0] stays on device. Shared prefixes can only reduce the count.
        ids = page_table.new_empty(1 + min(pool_pages, page_table.numel()))
        ids[:1].zero_()
        seen = page_table.new_zeros(pool_pages)
        grid = (len(seq_lens), triton.cdiv(page_table.shape[1], 256))
        _compact[grid](page_table, seq_lens, seen, ids, page_table.stride(0), PAGE, 256)
        return ids

    starts = torch.arange(
        0, page_table.shape[1] * PAGE, PAGE, device=page_table.device, dtype=torch.int32
    )
    return page_table.masked_fill(starts >= seq_lens[:, None], -1).flatten()


@triton.jit
def _convert(k, scratch, page, block, PAGE_ELEMS: tl.constexpr, BLOCK: tl.constexpr):
    start = page.to(tl.int64) * PAGE_ELEMS + block % (PAGE_ELEMS // BLOCK) * BLOCK
    # Eight elements per vector align a 64-bit load with a 128-bit store.
    rows = start + tl.arange(0, BLOCK // 8) * 8
    offsets = rows[:, None] + tl.arange(0, 8)[None, :]
    tl.store(scratch + offsets, tl.load(k + offsets).to(tl.bfloat16))


@triton.jit
def _widen(
    k,
    scratch,
    ids,
    PAGE_ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPACT: tl.constexpr,
):
    pid = tl.program_id(0)
    parts: tl.constexpr = PAGE_ELEMS // BLOCK
    if COMPACT:
        for block in range(pid, tl.load(ids) * parts, tl.num_programs(0)):
            page = tl.load(ids + 1 + block // parts)
            _convert(k, scratch, page, block, PAGE_ELEMS, BLOCK)
    else:
        page = tl.load(ids + pid // parts)
        if page >= 0:
            _convert(k, scratch, page, pid, PAGE_ELEMS, BLOCK)


def widen(k, scratch, ids):
    blocks = ids.numel() * (_PAGE_ELEMS // _BLOCK)
    grid = (min(1024, blocks) if _COMPACT else blocks,)
    _widen[grid](k, scratch, ids, _PAGE_ELEMS, _BLOCK, _COMPACT, num_warps=4)
