# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Device-gated served fallback for the experimental CuTe prefill indexer.

Rows with a nonzero compact-selector overflow flag are rescored with the
served FP8 compacting filter and selected with the served exact radix top-k.
The empty-list path launches the same kernels, which read the device count
and do no score work. No dense FP32 score matrix or host readback is used.

This is the repair_prep -> MODE_FILTER_COMPACT -> select sequence from
fused_indexer_topk.py, with the selector's flags supplying the repair list.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=1)
def _served():
    # Keep the served module/JIT dependency out of the compact selector import.
    return importlib.import_module("sglang.kernels.ops.attention.dsa.fused_indexer_topk")


@triton.jit
def _prepare_repair_list(
    Overflow,
    RepairRows,
    NumRepair,
    CandCount,
    Tau,
    ROWS: tl.constexpr,
    SUB_LISTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One CTA builds a stable list and publishes its final count. This fuses
    # count reset, tau initialization, and list construction without an atomic
    # counter-reset race or another launch. At the target 16K rows it scans
    # sixteen small tiles and never allocates a row-sized register vector.
    lane = tl.arange(0, BLOCK)
    cursor = tl.full((), 0, tl.int32)
    for block in range(tl.cdiv(ROWS, BLOCK)):
        row = block * BLOCK + lane
        valid = row < ROWS
        flag = tl.load(Overflow + row, valid, other=0) != 0
        slot = cursor + tl.cumsum(flag.to(tl.int32), 0) - 1
        tl.store(RepairRows + slot, row, flag)
        cursor += tl.sum(flag.to(tl.int32), 0)
        tl.store(Tau + row, float("-inf"), valid)
        for sub in tl.static_range(SUB_LISTS):
            tl.store(CandCount + row * SUB_LISTS + sub, 0, valid)
    tl.store(NumRepair, cursor)


@dataclass
class ServedOverflowWorkspace:
    """Reusable served repair buffers; allocate once for a fixed row count.

    ``stats`` uses the served NUM_STATS layout and accumulates across calls.
    ``num_repair`` and ``repair_rows`` describe the most recent invocation.
    Candidate storage is bounded per warp and the served compacting filter
    retains an exact top-k superset whenever a sub-list fills.
    """

    rows: int
    num_keys: int
    topk: int
    sub_cap: int
    sms: int
    cand_key: torch.Tensor
    cand_count: torch.Tensor
    repair_rows: torch.Tensor
    num_repair: torch.Tensor
    q_c: torch.Tensor
    w_c: torch.Tensor
    ks_c: torch.Tensor
    ke_c: torch.Tensor
    tau: torch.Tensor
    tau_c: torch.Tensor
    identity_pages: torch.Tensor
    identity_row_to_batch: torch.Tensor
    stats: torch.Tensor
    empty_i32: torch.Tensor
    empty_f32: torch.Tensor

    @classmethod
    def allocate(
        cls,
        rows: int,
        num_keys: int,
        device: torch.device,
        *,
        topk: int = 2048,
        cand_cap: int = 16384,
        q_dtype: torch.dtype = torch.float8_e4m3fn,
    ) -> "ServedOverflowWorkspace":
        served = _served()
        if rows < 0 or num_keys < 1 or topk < 1:
            raise ValueError("rows must be nonnegative; num_keys and topk must be positive")
        if cand_cap % served.SUB_LISTS or cand_cap // served.SUB_LISTS < topk + 64:
            raise ValueError("cand_cap must divide into four sub-lists of at least topk + 64 keys")
        device = torch.device(device)
        sub_cap = cand_cap // served.SUB_LISTS

        def alloc(shape, dtype=torch.int32):
            return torch.empty(shape, device=device, dtype=dtype)

        return cls(
            rows=rows,
            num_keys=num_keys,
            topk=topk,
            sub_cap=sub_cap,
            sms=served._num_sms(device),
            cand_key=alloc((rows, served.SUB_LISTS, sub_cap), torch.int64),
            cand_count=alloc((rows, served.SUB_LISTS)),
            repair_rows=alloc((rows,)),
            num_repair=torch.zeros((1,), device=device, dtype=torch.int32),
            q_c=alloc((rows, 32, 128), q_dtype),
            w_c=alloc((rows, 32), torch.float32),
            ks_c=alloc((rows,)),
            ke_c=alloc((rows,)),
            tau=alloc((rows,), torch.float32),
            tau_c=alloc((rows,), torch.float32),
            identity_pages=torch.arange(triton.cdiv(num_keys, 64), device=device, dtype=torch.int32).view(1, -1),
            identity_row_to_batch=torch.zeros((rows,), device=device, dtype=torch.int32),
            stats=torch.zeros((served.NUM_STATS,), device=device, dtype=torch.int64),
            empty_i32=alloc((0,)),
            empty_f32=alloc((0,), torch.float32),
        )


def repair_overflow(
    q: torch.Tensor,
    keys: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    lengths: torch.Tensor,
    overflow: torch.Tensor,
    out: torch.Tensor,
    *,
    workspace: ServedOverflowWorkspace,
    row_to_batch: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    page_size: int = 64,
    stats: Optional[torch.Tensor] = None,
    cuh_path: Optional[str] = None,
    serving: bool = False,
) -> torch.Tensor:
    """Overwrite only flagged output rows using the served exact repair path.

    q is contiguous E4M3 [rows,32,128], keys is E4M3 [num_keys,128], scales
    is FP32 [num_keys], weights is FP32 [rows,32], ks/ke give each row's
    flattened-key window, and lengths/overflow are int32 [rows]. All tensors
    reside on the workspace's CUDA device. Weights may retain the served
    row stride, but their head dimension must have unit stride.

    With no page_table/row_to_batch, the workspace's identity mapping and
    page_size=64 produce window-relative indices directly in out. Supplying
    both uses the served physical-page mapping; unflagged out rows must
    already use that same mapping. The overflow flags remain unchanged as
    evidence of which rows needed fallback.

    The initial eager call may compile the served JIT module. Warm it before
    timing or graph capture, as with fused_indexer_topk itself. This function
    does not inspect device values or allocate new tensor buffers per call.
    """
    ws = workspace
    if q.shape != (ws.rows, 32, 128) or q.dtype != ws.q_c.dtype or not q.is_contiguous():
        raise ValueError("q must match the workspace's contiguous FP8 [rows,32,128] shape")
    if keys.shape != (ws.num_keys, 128) or keys.dtype != q.dtype:
        raise ValueError("keys must match the workspace's FP8 [num_keys,128] shape")
    if out.shape != (ws.rows, ws.topk) or out.dtype != torch.int32 or not out.is_contiguous():
        raise ValueError("out must be contiguous int32 [rows,topk]")
    if any(t.shape != (ws.rows,) or t.dtype != torch.int32 or not t.is_contiguous()
           for t in (ks, ke, lengths, overflow)):
        raise ValueError("ks, ke, lengths and overflow must be contiguous int32 [rows]")
    if (row_to_batch is None) != (page_table is None):
        raise ValueError("row_to_batch and page_table must be supplied together")
    if page_table is None:
        if page_size != 64:
            raise ValueError("the workspace's default identity page table uses page_size=64")
        row_to_batch = ws.identity_row_to_batch
        page_table = ws.identity_pages
    if ws.rows == 0:
        return out

    served = _served()
    jit = served._jit_module(cuh_path, serving)
    st = ws.stats if stats is None else stats
    _prepare_repair_list[(1,)](
        overflow,
        ws.repair_rows,
        ws.num_repair,
        ws.cand_count,
        ws.tau,
        ROWS=ws.rows,
        SUB_LISTS=served.SUB_LISTS,
        BLOCK=1024,
        num_warps=4,
    )
    jit.repair_prep(
        ws.repair_rows, ws.num_repair, q, weights, ks, ke,
        ws.q_c, ws.w_c, ws.ks_c, ws.ke_c, ws.tau, ws.tau_c,
        ws.cand_count, st, ws.sub_cap, 4 * ws.sms,
    )
    # Same argument contract as served.score, using reusable empty tensors for
    # unused optional arguments instead of allocating empty tensors every call.
    jit.score(
        ws.q_c, keys, scales, ws.w_c, ws.ks_c, ws.ke_c,
        ws.empty_i32, ws.empty_f32, ws.tau_c, ws.cand_key, ws.cand_count,
        ws.empty_f32, ws.empty_i32, ws.repair_rows, ws.num_repair, st,
        ws.topk, 0, 0, 1, served.MODE_FILTER_COMPACT, 0,
        served.DEFAULT_LAYOUT, 0, ws.sms,
    )
    jit.select(
        ws.cand_key, ws.cand_count, lengths, row_to_batch, page_table, out,
        ws.empty_i32, ws.empty_i32, ws.repair_rows, ws.num_repair, st,
        page_size, 4 * ws.sms, served.SELECT_REPAIR_KEYS,
    )
    return out
