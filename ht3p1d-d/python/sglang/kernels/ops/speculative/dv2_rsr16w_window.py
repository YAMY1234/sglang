# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""dv2 RSR16W FW (DV2R131.15, 12-01 PST, Claude Code; VR200 internal; RIG ONLY; used only with SGLANG_DV2_RSR16W_FW=1).

_d1x_dense_window's ~13 small torch launches (arange, casts, the min_pos index, compare, remainder, adds, index_select, not, clone,
masked_fill) as ONE Triton kernel: program (b, w) computes position = anchor[b] - rows + w, valid = position >= min_pos[slot[b]],
ring row = sink_rows + slot[b] * rows + (position mod rows, non-negative as torch.remainder), and copies that ring row's bits (valid) or
writes +0.0 (invalid), the masked_fill result. Same bits as the served function (unit: dv2 kit rsr16w). Returns None (the caller runs
the served function) when the layout is not the kernel's.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

# dv2 ANCSTRIDE v0.1 (DV2R335.6, 12-06, Claude Code; default off; RIG ONLY until its unit and in-situ smoke pass). SGLANG_DV2_ANCSTRIDE=1:
# the window's anchor positions may be a strided view (positions.view(bs, block)[:, 0]); the kernel reads anc[b * stride]. Word off:
# the host check refuses a non-contiguous tensor as before and the stride passed is 1 (the same values either way).
_ANCSTRIDE = os.environ.get("SGLANG_DV2_ANCSTRIDE", "0") == "1"
_ANCSTRIDE_SAID = []


@triton.jit
def _rsr16w_window_k(kv_ptr, rpi_ptr, anc_ptr, minpos_ptr, out_ptr, valid_ptr, sink_rows, anc_stride,
                     ROWS: tl.constexpr, E: tl.constexpr, BLOCK_E: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    w = tl.program_id(1).to(tl.int64)
    slot = tl.load(rpi_ptr + b).to(tl.int64)
    pos = tl.load(anc_ptr + b * anc_stride).to(tl.int64) - ROWS + w
    ok = pos >= tl.load(minpos_ptr + slot).to(tl.int64)
    r = pos % ROWS
    r = tl.where(r < 0, r + ROWS, r)
    loc = sink_rows + slot * ROWS + r
    offs = tl.arange(0, BLOCK_E)
    m = offs < E
    x = tl.load(kv_ptr + loc * E + offs, mask=m & ok, other=0.0)
    tl.store(out_ptr + (b * ROWS + w) * E + offs, x, mask=m)
    if tl.program_id(2) == 0:
        tl.store(valid_ptr + b * ROWS + w, ok.to(tl.uint8))


def rsr16w_dense_window(window, rows: int):
    """``_d1x_dense_window(window, rows)`` in one launch: (context [n, rows, *kv.shape[1:]], valid [n, rows] bool), or None."""
    kv, rpi, anc, mp = window.kv, window.req_pool_indices, window.anchor_positions, window.min_pos
    if not (kv.is_cuda and kv.is_contiguous() and kv.dtype in (torch.bfloat16, torch.float16) and rpi.dim() == 1 and anc.dim() == 1
            and rpi.is_contiguous() and (anc.is_contiguous() or (_ANCSTRIDE and anc.stride(0) >= 1)) and mp.is_contiguous() and rpi.numel() == anc.numel()):
        return None
    n = int(rpi.numel())
    e = int(kv[0].numel())
    out = torch.empty((n, rows, *kv.shape[1:]), dtype=kv.dtype, device=kv.device)
    valid = torch.empty((n, rows), dtype=torch.uint8, device=kv.device)
    a_st = int(anc.stride(0)) if n > 1 else 1  # dv2 ANCSTRIDE v0.1 (1 unless the word let a strided view through)
    if a_st != 1 and not _ANCSTRIDE_SAID:
        _ANCSTRIDE_SAID.append(a_st)
        print("DV2_ANCSTRIDE ENGAGED v0.1 window stride %d n %d" % (a_st, n), flush=True)
    if n:
        _rsr16w_window_k[(n, rows, 1)](kv, rpi, anc, mp, out, valid, int(window.sink_rows), a_st, ROWS=rows, E=e,
                                       BLOCK_E=triton.next_power_of_2(e))
    return out, valid.view(torch.bool)
