# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Draft window attention through Prims-TS sparse MLA (dv2 DV2R290.3 PTSWIN v0.1, v0.2 DV2R303.1; VR200 internal; RIG ONLY until its rule 7
natural-acceptance rider reads within noise of the served form).

Two words, both default off (unset = no code here runs):
- SGLANG_DV2_PTSWIN=1: every draft sliding-window call (TRTLLMMLABackend._forward_sliding_window, draft scope, no DCP) runs
  PrimsTSSparseMLA (the target's served DSA decode kernel, srt/layers/attention/dsa/prims_ts.py) on the same per-row index lists
  and counts the stock trtllm-gen sparse call uses, with the same BMM1 scale (q_scale * k_scale * softmax scale) and output scale
  1.0 (the stock call passes no BMM2 scale). Same dtypes (E4M3 q and KV, BF16 out), different accumulation order: a same-dtype
  order change under MUSTREAD D-3.
- SGLANG_DV2_PTSAL_SWITCH=<file>: the natural-acceptance rider. The draft CUDA-graph runner captures every draft graph twice,
  under the attention-variant labels 'served' (stock call) and 'pts' (Prims-TS), and each replay runs the label the file names.
  The file holds one word, 'served' or 'pts'; missing, unreadable or any other content means 'served'. Flip it only while the
  server is idle between windows. Eager draft calls follow the capture label when one of ours is set, else the file.
  Refused (ValueError at import) together with SGLANG_DV2_PTSWIN=1: the 'served' label must stay stock.

A call the kernel cannot take (q not E4M3, head dim not 576, KV not FP8, index lists not int32, KV not contiguous) declines and
the stock call runs; each decline prints a 'DV2_PTSWIN DECLINE' line. Path proof: 'DV2_PTSWIN WORDS ...' at import, 'DV2_PTSWIN
engaged rows=<r> heads=<h> width=<w> label=<l>' at the first Prims-TS call of each row count in a process, 'DV2_PTSAL CAPTURE
labels=served,pts' once per draft runner and 'DV2_PTSAL ON variant=<v> step=<n>' at every change of the replayed label.

v0.2 (DV2R303.1): prewarm(runner), called by the draft CUDA-graph runner before it captures anything, plans (compiles) the Prims-TS
call of every captured draft row count on every rank, then waits for the whole TP group (gloo barrier on its CPU group). Why (M + CR,
lanes/dv2/PROGRESS.md DV2R303.1): v0.1 crashed the draft capture at 192 rows in both word-on smoke forms. A cold Prims-TS spec costs
75-110 s a process on this image and the ranks finished their plans tens of seconds apart (ptswsmk s0: 512-row plan 41 / 41 / 106 /
172 s after import on TP0..3); rows 32..208 take a second spec (keep, nonpersistent; rows >= 212 keep with the CLC scheduler; rows
8 / 16 swap, ptspad policy scan), so the first 192-row call compiled again, and at <= 212 rows K31HT_DRAFT_ARNORM engages, whose peer
wait traps after 2**28 polls (k31ht_draft_arnorm2.cuh kSpinTrap): both smokes died 38-39 s after their first ranks entered 192 rows,
while a peer was still compiling. The Prims-TS call itself is clean there (ptspad: compute-sanitizer memcheck 0 errors at 192 rows on
capture-like lists). Lines: 'DV2_PTSWIN PREWARM planned ...' and 'DV2_PTSWIN PREWARM barrier passed ...' once per draft runner, and
'DV2_PTSWIN LATE_PLAN rows=<r> heads=<h> width=<w>' for an eager call whose plan was not prewarmed (it compiles in the forward, as v0.1).
"""

from __future__ import annotations

import logging
import os
import time
from typing import ClassVar

import torch

logger = logging.getLogger(__name__)

_WORD = os.environ.get("SGLANG_DV2_PTSWIN", "0").strip()
if _WORD not in ("", "0", "1"):
    raise ValueError(f"SGLANG_DV2_PTSWIN must be 0 or 1, got {_WORD!r}")
ON = _WORD == "1"
SWITCH = os.environ.get("SGLANG_DV2_PTSAL_SWITCH", "").strip()
RIDER = bool(SWITCH)
if ON and RIDER:
    raise ValueError("SGLANG_DV2_PTSAL_SWITCH needs SGLANG_DV2_PTSWIN unset or 0 (the 'served' label must stay stock)")
SERVED, PTS = "served", "pts"
LABELS = (SERVED, PTS)
HEAD_DIM, V_DIM = 576, 512
_state = {"key": None, "label": SERVED, "step": 0, "last": None}
_seen_rows = set()
_declines = set()
_pts_by_dev = {}
LAST = {}  # the last Prims-TS call's shape (units read it as path proof)
_PREWARMED = set()  # (rows, heads, width) planned by prewarm()
_late = set()


def _say(tag: str, text: str) -> None:
    logger.info("%s %s", tag, text)
    print(f"{tag} {text} pid={os.getpid()}", flush=True)


if ON or RIDER:
    _say("DV2_PTSWIN", f"WORDS ptswin={int(ON)} rider={int(RIDER)} switch={SWITCH or '-'}")


def read_switch() -> str:
    """The word in the switch file ('served' unless the file holds exactly 'pts'); re-read only when mtime / size change."""
    try:
        st = os.stat(SWITCH)
        key = (st.st_mtime_ns, st.st_size)
        if key != _state["key"]:
            with open(SWITCH) as f:
                word = f.read().strip()
            _state["label"] = word if word in LABELS else SERVED
            _state["key"] = key
    except OSError:
        _state["label"], _state["key"] = SERVED, None
    return _state["label"]


def _capture_label():
    from sglang.srt.model_executor.runner_utils.capture_mode import get_capture_attention_variant

    return get_capture_attention_variant()


def want() -> bool:
    """True when this draft window call must run Prims-TS."""
    if ON:
        return True
    if not RIDER:
        return False
    label = _capture_label()
    if label in LABELS:
        return label == PTS
    return read_switch() == PTS


def _decline(why: str):
    if why not in _declines:
        _declines.add(why)
        _say("DV2_PTSWIN", f"DECLINE {why} (stock sparse call runs)")
    return None


def _pts(device: torch.device):
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    obj = _pts_by_dev.get(device)
    if obj is None:
        from sglang.srt.layers.attention.dsa.prims_ts import PrimsTSSparseMLA

        obj = _pts_by_dev[device] = PrimsTSSparseMLA(device)
    return obj


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _barrier(group) -> None:
    import torch.distributed as dist

    dist.barrier(group=group)


def _find_mla(obj, depth: int = 2):
    """The TRTLLMMLABackend under the draft runner's attention backend (itself, or one level or two down in a hybrid wrapper)."""
    if hasattr(obj, "_window_sparse_indices") and hasattr(obj, "num_q_heads"):
        return obj
    if depth == 0 or not hasattr(obj, "__dict__"):
        return None
    for v in list(vars(obj).values()):
        for it in (v if isinstance(v, (list, tuple)) else (v,)):
            if hasattr(it, "__dict__") and type(it).__module__.startswith("sglang.srt.layers.attention"):
                found = _find_mla(it, depth - 1)
                if found is not None:
                    return found
    return None


def draft_window_shape(runner):
    """(heads, width, why): the draft window call's heads and index-list width as the backend builds them (num_q_heads; width =
    mla_window_top_k(window, 1), window = the draft's sliding window, narrowed to the compact draft window when the backend has one)."""
    from sglang.kernels.ops.attention.mla_window_indices import mla_window_top_k

    mla = _find_mla(getattr(runner, "attn_backend", None) or runner.model_runner.attn_backend)
    if mla is None:
        return None, None, "no TRTLLMMLABackend under the draft runner's attention backend"
    window = getattr(runner.model_runner, "sliding_window_size", None)
    if window is None or window < 0:
        return None, None, f"draft sliding window {window!r}"
    compact = getattr(mla, "_compact_draft_window", None)
    if compact is not None:
        window = min(window, compact)
    return int(mla.num_q_heads), int(mla_window_top_k(window, 1)), None


def prewarm(runner):
    """Plan every captured draft row count's Prims-TS call on this rank, then wait for the TP group (see v0.2 in the module text).
    Draft runner with a word set only; returns the planned (rows, heads, width) keys."""
    if not (ON or RIDER) or not getattr(runner.model_runner, "is_draft_worker", False):
        return []
    from sglang.srt.runtime_context import get_parallel

    par = get_parallel()
    if par.dcp_enabled:
        _say("DV2_PTSWIN", "PREWARM SKIP dcp (the Prims-TS window path is non-DCP only)")
        return []
    heads, width, why = draft_window_shape(runner)
    keys = []
    t0 = time.time()
    if why is not None:
        _say("DV2_PTSWIN", f"PREWARM SKIP {why}")
    else:
        rows_list = sorted({int(bs) * int(runner.captured_req_width) for bs in runner.capture_bs})
        pts = _pts(_device())
        for rows in rows_list:
            pts._wrapper(rows=rows, heads=heads, width=width)
            keys.append((rows, heads, width))
        _PREWARMED.update(keys)
        _say("DV2_PTSWIN", f"PREWARM planned n={len(keys)} rows={rows_list[0]}..{rows_list[-1]} heads={heads} width={width} "
                          f"s={time.time() - t0:.1f}")
    t1 = time.time()
    _barrier(par.tp_group.cpu_group)
    _say("DV2_PTSWIN", f"PREWARM barrier passed wait_s={time.time() - t1:.1f} total_s={time.time() - t0:.1f}")
    return keys


def forward(backend, q, kv_cache, layer, indices, counts):
    """Prims-TS run of one draft window call: q [bs, q_len, H, 576], the stock call's index lists [rows, K] and counts [rows].
    Returns BF16 [rows, H * 512] like the stock non-DCP return, or None (declined: the caller runs the stock call)."""
    bs, q_len, heads, head_dim = q.shape
    rows = bs * q_len
    if q.dtype != torch.float8_e4m3fn:
        return _decline(f"q_dtype={q.dtype}")
    if head_dim != HEAD_DIM:
        return _decline(f"head_dim={head_dim}")
    if kv_cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return _decline(f"kv_dtype={kv_cache.dtype}")
    if getattr(backend, "data_type", None) not in (torch.float8_e4m3fn, torch.uint8):
        return _decline(f"backend_data_type={getattr(backend, 'data_type', None)}")
    if not kv_cache.is_contiguous():
        return _decline("kv_cache_not_contiguous")
    if indices.dtype != torch.int32 or counts.dtype != torch.int32 or indices.dim() != 2 or indices.shape[0] != rows:
        return _decline(f"indices={indices.dtype}{tuple(indices.shape)} counts={counts.dtype}")
    key = (rows, heads, int(indices.shape[1]))
    if key not in _PREWARMED and key not in _late and not torch.cuda.is_current_stream_capturing():
        _late.add(key)
        _say("DV2_PTSWIN", f"LATE_PLAN rows={rows} heads={heads} width={key[2]} (not prewarmed; planned in this call)")
    out, _lse = _pts(q.device).forward(
        q=q.reshape(rows, heads, head_dim),
        kv_cache=kv_cache,
        indices=indices,
        lengths=counts,
        sm_scale=backend._compute_decode_bmm1_scale(layer),
        kv_scale=1.0,
    )
    LAST.update(rows=rows, heads=heads, width=int(indices.shape[1]), n=LAST.get("n", 0) + 1)
    if rows not in _seen_rows:
        _seen_rows.add(rows)
        label = _capture_label() if RIDER else "word"
        _say("DV2_PTSWIN", f"engaged rows={rows} heads={heads} width={int(indices.shape[1])} label={label}")
    return out.reshape(rows, heads * V_DIM)


class PtsalVariants:
    """AttentionGraphVariants for the draft runner: 'served' is captured first, then 'pts'."""

    capture_labels: ClassVar[tuple[str, ...]] = LABELS

    def select(self, forward_batch) -> str:
        label = read_switch()
        _state["step"] += 1
        if label != _state["last"]:
            _say("DV2_PTSAL", f"ON variant={label} step={_state['step']}")
            _state["last"] = label
        return label


def maybe_variants(runner, existing):
    """Hook for DecodeCudaGraphRunner.__init__: the draft runner gets the two labels; any other runner keeps its own."""
    if not RIDER or not getattr(runner.model_runner, "is_draft_worker", False):
        return existing
    if existing is not None:
        raise RuntimeError(f"SGLANG_DV2_PTSAL_SWITCH: the draft runner already has attention variants {existing!r}")
    _say("DV2_PTSAL", f"CAPTURE labels={','.join(LABELS)} switch={SWITCH} now={read_switch()}")
    return PtsalVariants()
