# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Prepared scalar-FP32 CuTe prefill indexer with exact boundary recovery.

All tensor buffers and CPU-derived segment metadata are prepared before graph
capture. Run one eager call before capture/timing to compile the CuTe, Triton,
and served fallback kernels. This module does not change the served call path.
"""

from __future__ import annotations

from typing import Optional

import torch

from .cute_indexer_boundary import rescore_boundary
from .cute_indexer_fallback import ServedOverflowWorkspace, repair_overflow
from .cute_indexer_output import map_relative_indices
from .cute_indexer_select import finish_boundary
from .cute_indexer_select_packedcmp import (
    make_fast_selection_workspace,
    select_compact_fast,
)
from .cutedsl_prefill_indexer import ScorePlan


class PreparedPrefillIndexer:
    """Reusable workspace for fixed query windows and FP8 key-storage size.

    ``startsCPU`` / ``endsCPU`` are CPU integer sequences describing each
    query's half-open window in concatenated K storage. The tensors passed to
    a call are contiguous, on one CUDA device: E4M3 Q [rows,32,128], E4M3 K
    [num_keys,128], FP32 K scales [num_keys], and FP32 weights [rows,32]. Q
    scales and the head/softmax factors must already be folded into weights
    exactly as in serving. These four input pointers must be 16-byte aligned,
    including when contiguous views are supplied. Computed scores must be finite, as required by the
    compact selector. This API currently supports topk=2048.

    ``num_keys`` must be positive, including when every row window is empty,
    because the served overflow workspace requires a physical key buffer.
    Zero-row calls bypass the scorer's zero-dimension TMA descriptors. For
    nonempty batches, zero-length windows are legal: ScorePlan emits no KV
    tiles for an all-empty group, writes zero histograms, and the selector's
    short-row path supplies -1 padding.

    The instance owns mutable scratch and a reusable output. Its calls must
    be ordered on one stream; use separate instances for concurrent calls.
    The default returned output is overwritten by the next call. An ``out``
    supplied by the caller receives the final physical slots instead.
    """

    def __init__(
        self,
        startsCPU,
        endsCPU,
        num_keys: int,
        device,
        topk: int = 2048,
        coarse_cap: int = 8192,
        boundary_cap: int = 4096,
    ):
        if topk != 2048:
            raise ValueError("PreparedPrefillIndexer currently supports topk=2048")
        if num_keys < 1:
            raise ValueError("num_keys must be positive for the served overflow workspace")
        for bounds in (startsCPU, endsCPU):
            if torch.is_tensor(bounds) and bounds.device.type != "cpu":
                raise ValueError("startsCPU and endsCPU must be CPU sequences")
        starts, ends = list(map(int, startsCPU)), list(map(int, endsCPU))
        if len(starts) != len(ends):
            raise ValueError("startsCPU and endsCPU must have the same length")
        if any(start < 0 or end < start or end > num_keys for start, end in zip(starts, ends)):
            raise ValueError("every window must satisfy 0 <= start <= end <= num_keys")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("PreparedPrefillIndexer requires a CUDA device")

        self.rows = len(starts)
        self.num_keys = num_keys
        self.topk = topk
        self.max_row_len = max((end - start for start, end in zip(starts, ends)), default=0)
        # Scalar FP32 head math is explicit; no environment-dependent numeric
        # variant is selected by this prepared API.
        self.plan = ScorePlan(starts, ends, device, packed=False)
        self.device = self.plan.starts.device
        self.ends = torch.tensor(ends, dtype=torch.int32, device=self.device)
        self.fast_workspace = make_fast_selection_workspace(
            self.rows,
            self.max_row_len,
            self.device,
            topk=topk,
            coarse_cap=coarse_cap,
            boundary_cap=boundary_cap,
            threads=128,
            loads=8,
        )
        self.selection = self.fast_workspace.selection
        self.boundary_ordered32 = torch.empty_like(self.selection.boundary_idx)
        self.fallback = ServedOverflowWorkspace.allocate(
            self.rows, num_keys, self.device, topk=topk
        )
        self.output = torch.empty(
            (self.rows, topk), dtype=torch.int32, device=self.device
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        weights: torch.Tensor,
        row_to_batch: torch.Tensor,
        page_table: torch.Tensor,
        page_size: int = 64,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if q.shape != (self.rows, 32, 128) or k.shape != (self.num_keys, 128):
            raise ValueError("q and k must match prepared [rows,32,128] and [num_keys,128] shapes")
        if q.dtype != torch.float8_e4m3fn or k.dtype != torch.float8_e4m3fn:
            raise ValueError("q and k must have dtype float8_e4m3fn")
        if k_scale.shape != (self.num_keys,) or weights.shape != (self.rows, 32):
            raise ValueError("k_scale and weights must match prepared [num_keys] and [rows,32] shapes")
        if k_scale.dtype != torch.float32 or weights.dtype != torch.float32:
            raise ValueError("k_scale and weights must have dtype float32")
        if any(t.device != self.device or not t.is_contiguous() for t in (q, k, k_scale, weights)):
            raise ValueError("q, k, k_scale, and weights must be contiguous on the prepared CUDA device")

        if self.rows:
            self.plan.score(q, k, k_scale, weights)
            select_compact_fast(
                self.plan.logits,
                self.plan.hist,
                self.plan.row_len,
                self.plan.row_base,
                workspace=self.fast_workspace,
            )
            rescore_boundary(
                q, k, k_scale, weights, self.plan.starts,
                self.selection.boundary_idx, self.selection.boundary_count,
                out_ordered32=self.boundary_ordered32,
                overflow=self.selection.overflow,
            )
            finish_boundary(self.selection, self.boundary_ordered32)
            # Do not pass the caller's page table here. Unflagged rows are
            # relative; repair must use its own identity pages (page_size=64)
            # so that both repaired and unrepaired rows remain relative.
            repair_overflow(
                q, k, k_scale, weights, self.plan.starts, self.ends,
                self.plan.row_len, self.selection.overflow, self.selection.out,
                workspace=self.fallback,
                serving=True,
            )
        return map_relative_indices(
            self.selection.out, row_to_batch, page_table, page_size,
            out_mapped=self.output if out is None else out,
        )
