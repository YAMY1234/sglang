# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_DV2_DWIN16_DUMP=<dir> (dv2 DV2R129.14 v2; RIG ONLY, UNTIMED arms only; unset = no code runs; VR200 internal).

Real draft tensors for the D-3 gate of SGLANG_DV2_DWIN16 (C-3 D/S at the draft window attention output). Run with
SGLANG_DV2_DWIN16=0, so the served sparse call runs and its output is dumped next to its inputs.

capture(): in TRTLLMMLABackend._forward_sliding_window (no DCP, served sparse path), every call copies q, the output, positions
and req_pool_indices into persistent per-(rows, layer) buffers and bumps a device tick. Under the draft CUDA graph these copies
are captured, so every replay refreshes the buffers (about 25 small copies a step: never on a timed arm). The host values the
served kernel launch was built with (metadata.max_seq_len_k, need_lse, the skip-softmax factor) are recorded at the Python call,
which for a graph bucket is its capture.
after_draft(): called by the worker after each draft forward. On ranks in _RANKS, from call _SKIP on, every _EVERY-th call
(up to _MAX dumps): the call before a dump snapshots the ticks; the dump call synchronizes, takes the buffers whose tick moved
(this call's graph bucket, one per draft layer), and saves the real rows (bs x q_len), each layer's ring rows of the slots
used ([bs, rows_per_req, row bytes]), min_pos of those slots, window_left, bmm1 scale and the launch values per layer.
The gate recomputes the served call on the dumped inputs at the bucket's row count (dwin16_recompute.py) and keeps only requests
whose rows match the dumped output bit for bit (the ring may have moved between the attention and the save; the check finds it).
v2 (DV2R129.14, before any GPU run of v1): q kept in its own dtype (v1 forced a uint8 view, wrong for a non-FP8 q); max_seq_len,
need_lse, skip-softmax and q dtype recorded (the trtllm-gen multi-CTA split depends on the launch's rows and max_seq_len, so a
bitwise recompute needs them); any error disables the dump with one line instead of raising into the serving step; the ring
gather runs on a uint8 view (FP8 advanced indexing is not implemented everywhere).
Lines: 'DV2_DWIN16_DUMP armed ...' per buffer, 'DV2_DWIN16_DUMP saved ...' per file, 'DV2_DWIN16_DUMP skip ...' per refusal,
'DV2_DWIN16_DUMP error ...' once (dump off from then on).
"""

from __future__ import annotations

import os
import time
import traceback

import torch

DIR = os.environ.get("SGLANG_DV2_DWIN16_DUMP", "").strip()
_SKIP = int(os.environ.get("SGLANG_DV2_DWIN16_DUMP_SKIP", "64"))
_EVERY = max(2, int(os.environ.get("SGLANG_DV2_DWIN16_DUMP_EVERY", "32")))
_MAX = int(os.environ.get("SGLANG_DV2_DWIN16_DUMP_MAX", "8"))
_RANKS = {int(x) for x in os.environ.get("SGLANG_DV2_DWIN16_DUMP_RANKS", "0").split(",") if x.strip()}
_SINK_ROWS = 1  # DFlashDraftKVRing at dcp 1: row 0 is the write sink
_BUF: dict = {}
_STATE = dict(calls=0, dumps=0, snap=None, dead=False)


def _rank() -> int:
    try:
        import torch.distributed as dist

        return dist.get_rank() if dist.is_initialized() else 0
    except Exception:
        return 0


def _say(text: str) -> None:
    print(f"DV2_DWIN16_DUMP {text} pid={os.getpid()}", flush=True)


def _die(where: str) -> None:
    _STATE["dead"] = True
    _say(f"error in {where}; dump off from now on: {traceback.format_exc()[-1500:]!r}")


def _skip_softmax():
    try:
        from sglang.srt.environ import envs

        return envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get()
    except Exception:
        return os.environ.get("SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR", "unread")


def capture(backend, q: torch.Tensor, kv_cache: torch.Tensor, layer, forward_batch, out2d: torch.Tensor,
            max_seq_len=None) -> None:
    if not DIR or _STATE["dead"]:
        return
    try:
        bs, q_len, heads, head_dim = q.shape
        rows = bs * q_len
        key = (rows, layer.layer_id)
        b = _BUF.get(key)
        if b is None:
            ring = backend._draft_runner.draft_kv_ring if backend._draft_runner else None
            if ring is None:
                return
            dev = q.device
            b = dict(
                q=torch.empty((rows, heads, head_dim), dtype=q.dtype, device=dev),
                out=torch.empty(out2d.shape, dtype=out2d.dtype, device=dev),
                pos=torch.empty((rows,), dtype=forward_batch.positions.dtype, device=dev),
                rpi=torch.empty((bs,), dtype=forward_batch.req_pool_indices.dtype, device=dev),
                tick=torch.zeros((1,), dtype=torch.int64, device=dev),
                kv=kv_cache, ring=ring, layer_id=layer.layer_id, window=int(layer.sliding_window_size),
                sm_scale=float(backend._compute_decode_bmm1_scale(layer)), bs=bs, q_len=q_len, heads=heads,
                head_dim=head_dim, q_dtype=str(q.dtype), kv_dtype=str(kv_cache.dtype), py_calls=0,
            )
            _BUF[key] = b
            _say(f"armed rows={rows} bs={bs} q_len={q_len} heads={heads} layer={layer.layer_id} ring={ring.rows_per_req} "
                 f"q={q.dtype} kv={kv_cache.dtype} max_seq_len={max_seq_len}")
        b["max_seq_len"] = None if max_seq_len is None else int(max_seq_len)
        b["need_lse"] = bool(getattr(backend, "_swa_need_lse", True))
        b["skip_softmax"] = _skip_softmax()
        b["py_calls"] += 1
        b["q"].copy_(q.reshape(rows, heads, head_dim))
        b["out"].copy_(out2d)
        b["pos"].copy_(forward_batch.positions[:rows])
        b["rpi"].copy_(forward_batch.req_pool_indices[:bs])
        b["tick"].add_(1)
    except Exception:
        _die("capture")


def _ticks() -> dict:
    return {k: int(b["tick"].item()) for k, b in _BUF.items()}


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.element_size() == 1 and t.dtype != torch.uint8 else t


def after_draft(worker, forward_batch, bs: int) -> None:
    if not DIR or _STATE["dead"]:
        return
    try:
        _after_draft(bs)
    except Exception:
        _die("after_draft")


def _after_draft(bs: int) -> None:
    st = _STATE
    st["calls"] += 1
    c = st["calls"]
    if st["dumps"] >= _MAX or c < _SKIP - 1 or _rank() not in _RANKS:
        return
    phase = (c - _SKIP) % _EVERY
    if phase == _EVERY - 1:  # the call before a dump call: snapshot the ticks
        torch.cuda.synchronize()
        st["snap"] = _ticks()
        return
    if phase != 0 or c < _SKIP:
        return
    torch.cuda.synchronize()
    now = _ticks()
    snap = st.get("snap") or {}
    moved = sorted(k for k, t in now.items() if t != snap.get(k, 0))
    st["snap"] = None
    if not moved:
        _say(f"skip call={c} bs={bs}: no buffer moved")
        return
    rows_set = {k[0] for k in moved}
    if len(rows_set) != 1:
        _say(f"skip call={c} bs={bs}: buffers of {sorted(rows_set)} rows moved")
        return
    layers = {}
    first = None
    for key in moved:
        b = _BUF[key]
        n_rows = bs * b["q_len"]
        if bs > b["bs"]:
            _say(f"skip call={c}: bs {bs} > bucket {b['bs']}")
            return
        slots = b["rpi"][:bs].to(torch.int64)
        ring = b["ring"]
        rpr = int(ring.rows_per_req)
        idx = _SINK_ROWS + slots.unsqueeze(1) * rpr + torch.arange(rpr, device=slots.device).unsqueeze(0)
        kvf = _bytes(b["kv"].reshape(-1, b["kv"].shape[-1]))  # gather on bytes: FP8 advanced indexing is not portable
        kv = kvf[idx.reshape(-1)].reshape(bs, rpr, -1)
        layers[b["layer_id"]] = dict(
            q=_bytes(b["q"][:n_rows]).cpu(), out=b["out"][:n_rows].cpu(), kv=kv.cpu(), window=b["window"],
            sm_scale=b["sm_scale"], pos=b["pos"][:n_rows].cpu(), rpi=b["rpi"][:bs].cpu(), max_seq_len=b["max_seq_len"],
            need_lse=b["need_lse"], skip_softmax=b["skip_softmax"], py_calls=b["py_calls"], tick=int(b["tick"].item()),
        )
        if first is None:
            first = b
            min_pos = ring.min_pos[slots].cpu()
    l0 = layers[moved[0][1]]
    same = all(torch.equal(v["pos"], l0["pos"]) and torch.equal(v["rpi"], l0["rpi"]) for v in layers.values())
    rank = _rank()
    obj = dict(version=2, call=c, bs=bs, bucket_bs=first["bs"], q_len=first["q_len"], heads=first["heads"],
               head_dim=first["head_dim"], q_dtype=first["q_dtype"], kv_dtype=first["kv_dtype"],
               rows_per_req=int(first["ring"].rows_per_req), sink_rows=_SINK_ROWS, min_pos=min_pos, rank=rank,
               layers=layers, pos_rpi_same_across_layers=bool(same), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(DIR, exist_ok=True)
    path = os.path.join(DIR, f"dwin16_dump_r{rank}_c{c}_bs{bs}.pt")
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)
    st["dumps"] += 1
    _say(f"saved {path} call={c} bs={bs} bucket={first['bs']} layers={sorted(layers)} same_pos_rpi={same} n={st['dumps']}")
