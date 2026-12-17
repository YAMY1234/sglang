# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_DV2_DWIN16 (dv2 DV2R129.12; v3 DV2R129.14 adds MIN_SPLIT; default off = stock; VR200 internal; RIG ONLY until gated).

The DFlash draft's sliding-window MLA call (TRTLLMMLABackend._forward_sliding_window, draft scope without DCP, draft KV ring
on) runs the exact dense per-request kernel kernels/ops/attention/mla_window_dense_cute.py (the MID / HT K31HT_DRAFT_DENSE
kernel, md5 86daeaa9: one 2-CTA group per request and split, the request's window read once) instead of the per-row
trtllm-gen sparse call (one CTA per row, each row gathering its own 1,024 keys).

The cute form packs a request's q_len x heads rows into one 128-row MMA tile. When q_len x heads > 128 (the E16 decode form:
96 draft heads at attention TP4 = 24 heads, q_len 8 -> 192), each request runs as k equal token slices on the same ring slot:
req_pool_indices is repeated k times, so the kernel sees k x bs requests of q_len / k tokens; q and out keep their
[rows, heads, 576] / [rows, heads, 512] layouts (no copies). Each row keeps its own exact window
[max(p - window_left, 0, min_pos[slot]), p], as _window_sparse_indices at dcp 1 with the ring. Not bitwise to the sparse call
(different kernel; FP8 P for P.V in both).

Empty windows (v2, DV2R129.13): a row whose ring floor min_pos[slot] is above its position p has no key. The kernel then
processes no tile for that request and leaves its rows undefined (MEASURED, smoke 20261130-233224 + diag 20261130-234011: eager
calls on the same inputs disagree there). Real requests never have one (record_floors / reset_floor set min_pos <= every block
position); padded CUDA-graph rows can. The served sparse call zeroes such rows (fixup_zero_kv); the MID / HT dense root
(K31HT_DRAFT_DENSE) does not. SGLANG_DV2_DWIN16_ZERO_EMPTY=1 zeroes them here too (one masked fill a layer, mask built once a
forward); default 0 = the MID / HT root's behaviour.

Minimum split (v3, DV2R129.14): SGLANG_DV2_DWIN16_MIN_SPLIT=N (0 = default = the kernel's own pick_split) raises the KV split
to at least N (capped at 8). Why (MEASURED, synthetic FP8 cells, FP64 reference, gpool rhea 20261201-001046-dv2-dwin16sc-5d4c):
the dense kernel's error over the sparse call's grows with the keys a CTA handles: forced split 1 gives D/S 1.08-1.16 at r 16-48,
split 2 0.99-1.06, split 3 0.94-1.02; the auto pick is split 1 from r 35 on (D/S about 1.09). The split is a host value fixed at
graph capture (one per row count).

Path proof: one 'DV2_DWIN16 engaged: ...' line per row count, one 'DV2_DWIN16 declined ...' line per reason.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_WORD = os.environ.get("SGLANG_DV2_DWIN16", "0").strip()
if _WORD not in ("0", "1"):
    raise ValueError(f"SGLANG_DV2_DWIN16 must be 0 or 1, got {_WORD!r}")
ENABLED = _WORD == "1"
_ZE = os.environ.get("SGLANG_DV2_DWIN16_ZERO_EMPTY", "0").strip()
if _ZE not in ("0", "1"):
    raise ValueError(f"SGLANG_DV2_DWIN16_ZERO_EMPTY must be 0 or 1, got {_ZE!r}")
ZERO_EMPTY = _ZE == "1"
_MS = os.environ.get("SGLANG_DV2_DWIN16_MIN_SPLIT", "0").strip()
if not _MS.isdigit() or int(_MS) > 8:
    raise ValueError(f"SGLANG_DV2_DWIN16_MIN_SPLIT must be 0..8, got {_MS!r}")
MIN_SPLIT = int(_MS)
TILE_ROWS = 128
HEAD_DIM = 576
_MOD = None
_SEEN: set = set()


def _module():
    global _MOD
    if _MOD is None:
        from sglang.kernels.ops.attention import mla_window_dense_cute

        _MOD = mla_window_dense_cute
    return _MOD


def token_slices(q_len: int, heads: int, cap: int = TILE_ROWS) -> int:
    """Smallest k dividing q_len with (q_len // k) * heads <= cap; 0 if none (heads > cap)."""
    for k in range(1, q_len + 1):
        if q_len % k == 0 and (q_len // k) * heads <= cap:
            return k
    return 0


def _once(key, msg: str, *args) -> None:
    if key in _SEEN:
        return
    _SEEN.add(key)
    text = msg % args
    logger.info("DV2_DWIN16 %s", text)
    print(f"DV2_DWIN16 {text} pid={os.getpid()}", flush=True)


def decline_reason(backend, q: torch.Tensor, kv_cache: torch.Tensor, forward_batch) -> Optional[str]:
    bs, q_len, heads, head_dim = q.shape
    runner = getattr(backend, "_draft_runner", None)
    ring = getattr(runner, "draft_kv_ring", None) if runner is not None else None
    if ring is None:
        return "no draft KV ring"
    if getattr(backend, "_compact_draft_window", None) is not None:
        return "compact draft window (local key positions)"
    if head_dim != HEAD_DIM or q.dtype != torch.float8_e4m3fn or kv_cache.dtype != torch.float8_e4m3fn:
        return f"q {q.dtype} kv {kv_cache.dtype} head_dim {head_dim}"
    if forward_batch.req_pool_indices.shape[0] != bs or forward_batch.positions.shape[0] != bs * q_len:
        return f"batch shape req {tuple(forward_batch.req_pool_indices.shape)} pos {tuple(forward_batch.positions.shape)} bs {bs} q_len {q_len}"
    if token_slices(q_len, heads) == 0:
        return f"{heads} heads > {TILE_ROWS}"
    return None


def forward(backend, q: torch.Tensor, kv_cache: torch.Tensor, layer, forward_batch) -> Optional[torch.Tensor]:
    """Dense window attention for one draft sliding-window layer: [rows, heads * 512] BF16, or None (the caller runs the
    sparse call). q [bs, q_len, heads, 576] FP8; kv_cache = the layer's draft ring (any view whose rows are 576 FP8)."""
    bs, q_len, heads, head_dim = q.shape
    rows = bs * q_len
    reason = decline_reason(backend, q, kv_cache, forward_batch)
    if reason is not None:
        _once(("declined", reason), "declined (sparse call runs): %s", reason)
        return None
    ring = backend._draft_runner.draft_kv_ring
    k = token_slices(q_len, heads)
    # Per-forward inputs, built at the first sliding layer and reused by the next ones (as _window_index_cache).
    prep = getattr(backend, "_dv2_dwin16_prep", None)
    if prep is None or prep[0] is not forward_batch or prep[1] != layer.layer_id - 1 or prep[2] != k:
        rpi = forward_batch.req_pool_indices.to(torch.int32)
        if k > 1:
            rpi = rpi.repeat_interleave(k)
        pos = forward_batch.positions
        pos = pos if pos.dtype == torch.int64 else pos.to(torch.int64)
        mp = ring.min_pos
        if mp is not None and mp.dtype != torch.int64:
            mp = mp.to(torch.int64)
        empty = None
        if ZERO_EMPTY and mp is not None:
            # window [max(p - window_left, 0, floor), p] is empty iff floor > p (p >= 0)
            slots = forward_batch.req_pool_indices.to(torch.int64).repeat_interleave(q_len)
            empty = (mp[slots] > pos).view(rows, 1, 1)
        prep = [forward_batch, layer.layer_id, k, rpi, pos, mp, empty]
    else:
        prep[1] = layer.layer_id
    backend._dv2_dwin16_prep = prep
    _, _, _, rpi, pos, mp, empty = prep
    mod = _module()
    cfg = None
    if MIN_SPLIT > 1:
        nreq_k, qk = bs * k, q_len // k
        dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
        auto = mod.pick_split(nreq_k, -(-(layer.sliding_window_size + qk + 1) // 128) + 1, mod.max_active_clusters(dev))
        cfg = {"SPLIT": min(8, max(auto, MIN_SPLIT))}
    out = mod.dense_window_mla(
        q.reshape(rows, heads, head_dim),
        kv_cache.reshape(-1, head_dim),
        pos,
        rpi,
        window_left=layer.sliding_window_size,
        ring_rows_per_req=ring.rows_per_req,
        sm_scale=backend._compute_decode_bmm1_scale(layer),
        min_pos=mp,
        cfg=cfg,
    )
    if empty is not None:
        out.masked_fill_(empty, 0)
    _once(
        ("engaged", rows),
        "engaged: %d rows (%d req x %d), %d heads, %d token slices, split %s, ring %d, window_left %d, zero_empty %d, min_split %d",
        rows, bs, q_len, heads, k, mod.LAST.get("split"), ring.rows_per_req, layer.sliding_window_size, int(empty is not None),
        MIN_SPLIT,
    )
    return out.reshape(rows, -1)
