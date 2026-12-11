# SPDX-License-Identifier: Apache-2.0
"""Equivalent record SelectivePlan with one small metadata H2D transfer.

The record constructor in indexer.py is the contract. Request descriptors and
its stably sorted eight-query work items are built on the CPU; row metadata and
sample positions are expanded on the current CUDA stream. No CPU per-row tensor,
GPU readback, or auxiliary stream is used. Record scorer/selection code is intact.
"""

import math

import numpy as np
import torch
import triton
import triton.language as tl

from . import indexer as record


@triton.jit(do_not_specialize=["S"])
def _fill_plan(
    META, ITEMS, ROW_LEN, ROW_BASE, N_ITEMS, CAND_BASE, SAMPLE_IDX,
    S_ITEMS, N_S_ITEMS, S_ROW_LEN, S_ROW_BASE, RANK, ROW_BIN, S_BIN,
    S, TILE: tl.constexpr, BQ: tl.constexpr,
    REGION: tl.constexpr, CAP: tl.constexpr, BLOCK: tl.constexpr,
):
    req = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Header: total rows, work items, end of real logits rows, requests.
    t = tl.load(META)
    n_items = tl.load(META + 1)
    scratch_end = tl.load(META + 2)
    n_requests = tl.load(META + 3)
    m = META + 4 + req * 10
    token = tl.load(m)
    rows = tl.load(m + 1)
    last = tl.load(m + 2)
    key_base = tl.load(m + 3)
    pitch = tl.load(m + 4)
    scratch_base = tl.load(m + 5)
    span = tl.load(m + 6)
    request_rank = tl.load(m + 7)
    first_item = tl.load(m + 8)
    request_items = tl.load(m + 9)

    row = token + i
    valid = i < rows
    length = last - rows + 1 + i
    tl.store(ROW_LEN + row, length, valid)
    tl.store(ROW_BASE + row, scratch_base + i.to(tl.int64) * pitch, valid)
    tl.store(CAND_BASE + row, row * (REGION * 2), valid)
    tl.store(S_ROW_LEN + row, S, valid)
    tl.store(S_ROW_BASE + row, row * S, valid)
    tl.store(RANK + row, tl.where(length <= CAP, -1, request_rank), valid)
    for c in tl.static_range(3):
        tl.store(ROW_BIN + row * 3 + c, 0, valid)
        tl.store(S_BIN + row * 3 + c, 0, valid)

    # Match ((torch.arange(S) + .5) * span / S).long(): FP32 add,
    # FP32 multiply, FP32 divide, then truncate. In particular, do not replace
    # this with a host FP64 formula or combine arithmetic into an FMA.
    midpoint = (i.to(tl.float32) + 0.5) * span.to(tl.float32)
    pos = tl.div_rn(midpoint, S.to(tl.float32)).to(tl.int64)
    pos = tl.where(last > CAP, pos, 0)
    tl.store(SAMPLE_IDX + req * S + i, key_base + pos, i < S)

    item = first_item + i
    q = i.to(tl.int64) * BQ
    item_valid = i < request_items
    tl.store(S_ITEMS + item * 4, token + q, item_valid)
    tl.store(S_ITEMS + item * 4 + 1, tl.minimum(BQ, rows - q), item_valid)
    tl.store(S_ITEMS + item * 4 + 2, req * S, item_valid)
    tl.store(S_ITEMS + item * 4 + 3, S // TILE, item_valid)

    if req == 0:
        # The CPU work-item sort is stable and has the record's exact order.
        src = META + 4 + n_requests * 10 + i.to(tl.int64) * 4
        for c in tl.static_range(4):
            value = tl.load(src + c, i < n_items, 0)
            tl.store(ITEMS + i.to(tl.int64) * 4 + c, value, i < n_items)
        if tl.program_id(0) == 0:
            tl.store(N_ITEMS, n_items)
            tl.store(N_S_ITEMS, n_items)
            tl.store(ROW_BASE + t, scratch_end)
            tl.store(CAND_BASE + t, t * (REGION * 2))
            tl.store(S_ROW_BASE + t, t * S)
            tl.store(ROW_BIN + 3 * t, 0x7FC0)
            tl.store(ROW_BIN + 3 * t + 1, 0)
            tl.store(ROW_BIN + 3 * t + 2, 0)
            for c in tl.static_range(3):
                tl.store(S_BIN + 3 * t + c, 0)


class SelectivePlan:
    """The record SelectivePlan API, with device expansion of row metadata."""

    def __init__(self, row_counts, row_lens_last, key_bases, device, topk=2048,
                 *, key_metadata=None):
        counts = list(map(int, row_counts))
        lasts = list(map(int, row_lens_last))
        keys = list(map(int, key_bases))
        if not counts or len(counts) != len(lasts) or len(counts) != len(keys):
            raise ValueError("SelectivePlan requires equally sized nonempty request lists")
        if any(rows < 0 for rows in counts):
            raise ValueError("SelectivePlan requires nonnegative row counts")
        if any(kb % record.TILE for kb in keys):
            raise AssertionError("request key bases must be 128-aligned")
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("Record sample arithmetic requires the FP32 torch default")

        self.topk = topk
        self.t = t = sum(counts)
        pitches = [(last + record.TILE - 1) // record.TILE * record.TILE for last in lasts]
        max_pitch = max(pitches)
        scratch_end = sum(rows * pitch for rows, pitch in zip(counts, pitches))
        self.scratch = scratch_end + max_pitch
        self.words = max_pitch // 32
        self.samples = samples = record.samples_for(
            max(max(last - rows + 1, record.CAP + 1) for rows, last in zip(counts, lasts)),
            topk,
        )
        work_counts = [(rows + record.BQ - 1) // record.BQ for rows in counts]
        n_items = sum(work_counts)
        item_offset = 4 + len(counts) * 10
        plan_words = item_offset + n_items * 4
        key_offset = (plan_words + 1) // 2 * 2
        n_keys = len(key_metadata[0]) if key_metadata is not None else 0
        key_stride = (n_keys + 1) // 2 * 2
        key_words = 2 * key_stride + (n_keys + 3) // 4 * 2
        self._host_metadata = torch.empty(key_offset + key_words, dtype=torch.int64,
                                          device="cpu", pin_memory=True)
        host = self._host_metadata.numpy()
        host[:4] = t, n_items, scratch_end, len(counts)
        work = host[item_offset:plan_words].reshape(n_items, 4)
        token = scratch_base = item_start = 0
        for req, (rows, last, kb, pitch, nw) in enumerate(zip(counts, lasts, keys, pitches, work_counts)):
            first = last - rows + 1
            span = max(first, record.CAP + 1)
            need = int(record.MARGIN * topk * samples / span + 0.999)
            rank = min(max(need, 1), samples) - 1 if last > record.CAP else 0
            host[4 + req * 10:4 + (req + 1) * 10] = (
                token, rows, last, kb, pitch, scratch_base, span, rank, item_start, nw
            )
            # Only one element per eight-query work item is built on the host.
            # Unlike the record constructor, there is no per-query Python list.
            offset = np.arange(nw, dtype=np.int64) * record.BQ
            n = np.minimum(record.BQ, rows - offset)
            group = work[item_start:item_start + nw]
            group[:, 0] = token + offset
            group[:, 1] = n
            group[:, 2] = kb
            group[:, 3] = (first + offset + n - 1 + record.TILE - 1) // record.TILE
            token += rows
            scratch_base += rows * pitch
            item_start += nw
        if n_items:
            work[:] = work[np.argsort(-work[:, 3], kind="stable")]

        # Keep the host tensor alive with the plan: the sole H2D transfer can
        # enqueue without a host synchronization. Output views are disjoint and
        # retain the byte allocation through normal Tensor ownership.
        if key_metadata is not None:
            host[key_offset:key_offset + n_keys] = key_metadata[0]
            host[key_offset + key_stride:key_offset + key_stride + n_keys] = key_metadata[1]
            host[key_offset + 2 * key_stride:].view(np.int32)[:n_keys] = key_metadata[2]
        self._metadata = self._host_metadata.to(device=device, non_blocking=True)
        if key_metadata is not None:
            self.key_metadata = (
                self._metadata[key_offset:key_offset + n_keys],
                self._metadata[key_offset + key_stride:key_offset + key_stride + n_keys],
                self._metadata[key_offset + 2 * key_stride:].view(torch.int32)[:n_keys],
            )
        fields = (
            ("items", (n_items, 4), torch.int32),
            ("row_len", (t,), torch.int32),
            ("row_base", (t + 1,), torch.int64),
            ("n_items", (1,), torch.int32),
            ("cand_base", (t + 1,), torch.int64),
            ("sample_idx", (len(counts) * samples,), torch.int64),
            ("s_items", (n_items, 4), torch.int32),
            ("n_s_items", (1,), torch.int32),
            ("s_row_len", (t,), torch.int32),
            ("s_row_base", (t + 1,), torch.int64),
            ("rank", (t,), torch.int32),
            ("row_bin", (3 * (t + 1),), torch.int32),
            ("s_bin", (3 * (t + 1),), torch.int32),
        )
        offset = 0
        views = []
        for name, shape, dtype in fields:
            # Record CuTe fake tensors promise assumed_align=16, including
            # scalar counts and odd-row arrays. Preserve that for every view.
            offset = (offset + 15) // 16 * 16
            nbytes = math.prod(shape) * (8 if dtype == torch.int64 else 4)
            views.append((name, shape, dtype, offset, nbytes))
            offset += nbytes
        self._storage = torch.empty(offset, dtype=torch.uint8, device=device)
        for name, shape, dtype, offset, nbytes in views:
            setattr(self, name, self._storage.narrow(0, offset, nbytes).view(dtype).view(shape))
        extent = max(max(counts), samples, n_items)
        _fill_plan[(triton.cdiv(extent, 256), len(counts))](
            self._metadata, self.items, self.row_len, self.row_base, self.n_items,
            self.cand_base, self.sample_idx, self.s_items, self.n_s_items,
            self.s_row_len, self.s_row_base, self.rank, self.row_bin, self.s_bin,
            samples, record.TILE, record.BQ, record.REGION, record.CAP, 256,
            num_warps=4, enable_fp_fusion=False,
        )
