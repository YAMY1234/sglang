# SPDX-License-Identifier: Apache-2.0
"""wcore DSAMETA Form H v0.1 (WCORER336.5, 12-08 PST, Claude Code; VR200 internal; RIG ONLY until its unit and K-BOOT smoke pass).

Word SGLANG_K31_DSAMETA_HOIST (default 0: nothing imports this module and the served code runs). Design: lanes/wcore/DESIGN_AUXSIDE.md,
Term B and addendum WCORER336.4.

What it moves. On the K31_IDXK4_VARLEN target-verify path with DCP > 1, the first DSA layer of every forward runs two serial step
setups before its index logits, both from the step's context lengths only (metadata.paged_mqa_ctx_lens_2d, made outside the graph):
  (1) the LPT row map of the pushed DCP top-k (DcpTopKMerge.prepare_step -> topk_lpt_row_map into the persistent lpt_row_map);
  (2) idxmx.varlen_step_ops: idx = arange(rows) // next_n and deep_gemm.get_paged_mqa_logits_metadata(ctx_rows, 64, nsm, idx).
Under the word, KimiK3LinearModel.forward calls hoist() at its start: the same kernels on the same inputs run on a side stream forked
from the current stream, so they overlap the embedding and the KDA layers before the first DSA layer. At that layer the two sites call
take_lpt() / take_vstep(): the consuming stream waits on the side stream, and the site skips its own launch when the armed key matches
(layer id, rows, next_n, device, SM count, the lengths tensor's pointer and the map buffer). Any mismatch waits first, logs once and
returns 'not taken', so the site runs today's in-layer code. join_backstop() at the end of the forward waits on the side stream when
no take did (a CUDA-graph capture must join every fork) and disarms, so nothing armed outlives its forward.

Not memory-flag synchronization: host stream ordering only (wait_stream fork / join), as AUXSIDE.
Proof lines (stderr): 'K31_DSAMETA ENGAGED ... graph 0|1' once per capture flag, 'K31_DSAMETA SKIP reason=...' once a reason,
'K31_DSAMETA MISS site=...' once a site, 'K31_DSAMETA STATS ...' at 1, 10, 100, 1000 hoists, then every 10000,
'K31_DSAMETA CHECK site=... ok 0|1' (SGLANG_K31_DSAMETA_CHECK=N: the first N eager takes recomputed in place and compared bit for bit).
"""
from __future__ import annotations

import os
import sys

import torch

ENABLED = os.environ.get("SGLANG_K31_DSAMETA_HOIST", "0") == "1"
CHECK = int(os.environ.get("SGLANG_K31_DSAMETA_CHECK", "0") or "0")
# unit only, never served (the unit sets them in-process): MUT 1 take without the wait, 2 take without the key / pointer check,
# 3 no per-forward disarm, 4 armed for the next layer id, 5 SM count without the COLDW N1 step; DELAY = torch.cuda._sleep cycles
# on the side stream before the step ops (makes a missing wait visible).
MUT = [0]
DELAY = [0]
STATS = {"calls": 0, "hoist": 0, "skip": 0, "take_v": 0, "take_l": 0, "miss_v": 0, "miss_l": 0, "unconsumed": 0, "check": 0,
         "check_bad": 0}
_H: dict = {}
_SIDE: dict = {}
_SAID: set = set()


def _who() -> str:
    r = -1
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            r = dist.get_rank()
    except Exception:
        pass
    return f"rank {r} pid {os.getpid()}"


def _say(key: str, msg: str) -> None:
    if key in _SAID:
        return
    _SAID.add(key)
    print(f"K31_DSAMETA {msg} {_who()}", file=sys.stderr, flush=True)


def _stats_line() -> None:
    n = STATS["hoist"]
    if n in (1, 10, 100, 1000) or (n and n % 10000 == 0):
        print("K31_DSAMETA STATS " + " ".join(f"{k} {v}" for k, v in STATS.items()) + " " + _who(), file=sys.stderr, flush=True)


def _side(dev: torch.device):
    s = _SIDE.get(dev.index)
    if s is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # made only outside a capture (the warmup forwards before a capture make it)
        s = torch.cuda.Stream(device=dev)
        _SIDE[dev.index] = s
    return s


def _wait(h: dict) -> None:
    if h.get("waited") or MUT[0] == 1:
        return
    torch.cuda.current_stream().wait_stream(h["side"])
    h["waited"] = True


def _begin() -> None:
    h = _H
    if h.get("armed") and not h.get("waited"):
        _say("unjoined_prev", "UNJOINED_PREV a forward ended without join_backstop (dropped)")
    if MUT[0] != 3:
        h.clear()


def hoist(forward_batch) -> None:
    """KimiK3LinearModel.forward start (word on): arm this forward's first-DSA-layer step ops on the side stream, or say why not."""
    _begin()
    STATS["calls"] += 1
    why = _arm_from_batch(forward_batch)
    if why is not None:
        STATS["skip"] += 1
        _say("skip " + why, f"SKIP reason={why}")


def _arm_from_batch(fb):
    mode = getattr(fb, "forward_mode", None)
    if mode is None or not mode.is_target_verify():
        return "not target verify"
    from sglang.srt.layers.attention.dsa import dsa_dcp_sharded as ds
    from sglang.srt.layers.attention.dsa import dsa_indexer as di

    mx = di._k31ht_idxmx
    if mx is None or not mx.VARLEN:
        return "K31_IDXK4_VARLEN off"
    layer = mx._VSTEP["layer"]
    if layer is None:
        return "first DSA layer not seen yet"
    if di._index_k_dcp()[0] <= 1:
        return "DCP 1"
    if not di.get_platform().is_sm100:
        return "not sm100"
    md = di.get_attn_backend().get_indexer_metadata(layer, fb)
    if md is None:
        return "no indexer metadata"
    ctx = getattr(md, "paged_mqa_ctx_lens_2d", None)
    b = md.get_seqlens_int32().shape[0]
    rows = sum(md.get_dsa_extend_len_cpu())
    nn = rows // b if b > 0 else 0
    if (nn < 2 or ctx is None or tuple(ctx.shape) != (b, nn) or ctx.dtype != torch.int32 or not ctx.is_contiguous()
            or rows != b * nn):
        return f"shape rows {rows} B {b} ctx {None if ctx is None else tuple(ctx.shape)}"
    return arm(ctx, rows, nn, layer, ds._TOPK_MERGE, mx)


def arm(ctx_2d: torch.Tensor, rows: int, next_n: int, layer: int, merge, mx):
    """Launch the step ops on the side stream from ctx_2d ([B, next_n] int32, the indexer's seqlens_32_2d) and arm the takes.
    Returns None when armed, else the reason."""
    import deep_gemm

    ns = getattr(deep_gemm, "get_num_sms", None)
    if ns is None:
        return "deep_gemm.get_num_sms missing"
    nsm = int(ns())  # = varlen_logits: DeepGEMM's SM count, one fewer under K31 COLDW N1
    if mx.COLDW_N1[0] and hasattr(deep_gemm, "set_num_sms") and MUT[0] != 5:
        nsm -= 1
    side = _side(ctx_2d.device)
    if side is None:
        return "side stream not made before capture"
    lpt = bool(merge is not None and getattr(merge, "push", False) and merge.usable(rows) and merge.lpt_row_map is not None
               and 1 <= rows <= min(1024, merge.max_rows) and merge._lpt_layer == layer)
    cur = torch.cuda.current_stream(ctx_2d.device)
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        if DELAY[0]:
            torch.cuda._sleep(DELAY[0])
        if lpt:
            from sglang.kernels.ops.attention.dsv4.topk import topk_lpt_row_map

            topk_lpt_row_map(ctx_2d.view(-1)[:rows], merge.lpt_row_map)
        idx = torch.arange(rows, dtype=torch.int32, device=ctx_2d.device) // next_n
        sched = deep_gemm.get_paged_mqa_logits_metadata(ctx_2d.reshape(rows, 1), mx.PAGE, nsm, idx)
    lay = layer + 1 if MUT[0] == 4 else layer
    _H.clear()
    _H.update(armed=True, waited=False, layer=lay, key=(rows, next_n, ctx_2d.device.index, nsm), ptr=ctx_2d.data_ptr(), rows=rows,
              idx=idx, sched=sched, page=mx.PAGE, lpt=lpt, buf=merge.lpt_row_map if lpt else None, side=side, took_v=False,
              took_l=False)
    STATS["hoist"] += 1
    cap = int(torch.cuda.is_current_stream_capturing())
    _say(f"engaged{cap}", f"ENGAGED layer {lay} rows {rows} next_n {next_n} num_sms {nsm} lpt {int(lpt)} graph {cap}")
    _stats_line()
    return None


def take_vstep(ctx_rows: torch.Tensor, key, layer_id: int):
    """idxmx.varlen_step_ops at a recompute point: the armed (idx, sched) when they match, else None (the site computes)."""
    h = _H
    if not h.get("armed") or (h.get("took_v") and MUT[0] != 3):
        return None
    _wait(h)
    if MUT[0] != 3:
        h["took_v"] = True
    ok = layer_id == h["layer"] and (MUT[0] == 2 or (tuple(key) == h["key"] and ctx_rows.data_ptr() == h["ptr"]
                                                     and ctx_rows.shape[0] == h["rows"]))
    if not ok:
        STATS["miss_v"] += 1
        _say("miss_v", f"MISS site=varlen layer {layer_id} armed {h['layer']} key {tuple(key)} armed {h['key']} "
                       f"same_ptr {int(ctx_rows.data_ptr() == h['ptr'])}")
        return None
    STATS["take_v"] += 1
    if STATS["check"] < CHECK and not torch.cuda.is_current_stream_capturing():
        _check_v(ctx_rows, h)
    return h["idx"], h["sched"]


def take_lpt(local_lens: torch.Tensor, layer_id: int, buf: torch.Tensor) -> bool:
    """DcpTopKMerge.prepare_step at the step's first DSA layer: True when the armed map stands (the site skips its launch)."""
    h = _H
    if not h.get("armed") or not h.get("lpt") or (h.get("took_l") and MUT[0] != 3):
        return False
    _wait(h)
    if MUT[0] != 3:
        h["took_l"] = True
    ok = layer_id == h["layer"] and buf is h["buf"] and (MUT[0] == 2 or (local_lens.data_ptr() == h["ptr"]
                                                                        and local_lens.shape[0] == h["rows"]))
    if not ok:
        STATS["miss_l"] += 1
        _say("miss_l", f"MISS site=lpt layer {layer_id} armed {h['layer']} rows {local_lens.shape[0]} armed {h['rows']} "
                       f"same_ptr {int(local_lens.data_ptr() == h['ptr'])} same_buf {int(buf is h['buf'])}")
        return False
    STATS["take_l"] += 1
    if STATS["check"] < CHECK and not torch.cuda.is_current_stream_capturing():
        _check_l(local_lens, buf, h)
    return True


def join_backstop() -> None:
    """KimiK3LinearModel.forward end (word on): join the side stream if no take did, then disarm."""
    h = _H
    if h.get("armed"):
        if not h.get("waited"):
            torch.cuda.current_stream().wait_stream(h["side"])
            h["waited"] = True
            if not (h.get("took_v") or h.get("took_l")):
                STATS["unconsumed"] += 1
                _say("unconsumed", "UNCONSUMED armed step ops joined at the forward end (no site took them)")
        if MUT[0] != 3:
            h.clear()


def _check_v(ctx_rows, h) -> None:
    import deep_gemm

    STATS["check"] += 1
    rows, next_n, nsm = h["key"][0], h["key"][1], h["key"][3]
    idx = torch.arange(rows, dtype=torch.int32, device=ctx_rows.device) // next_n
    sched = deep_gemm.get_paged_mqa_logits_metadata(ctx_rows, h["page"], nsm, idx)
    ok = bool(torch.equal(idx, h["idx"]) and torch.equal(sched, h["sched"]))
    STATS["check_bad"] += 0 if ok else 1
    print(f"K31_DSAMETA CHECK site=varlen ok {int(ok)} rows {rows} num_sms {nsm} {_who()}", file=sys.stderr, flush=True)


def _check_l(local_lens, buf, h) -> None:
    from sglang.kernels.ops.attention.dsv4.topk import topk_lpt_row_map

    STATS["check"] += 1
    rows = h["rows"]
    ref = torch.zeros_like(buf)
    topk_lpt_row_map(local_lens, ref)
    ok = bool(torch.equal(ref[: 1 + rows], buf[: 1 + rows]))
    STATS["check_bad"] += 0 if ok else 1
    print(f"K31_DSAMETA CHECK site=lpt ok {int(ok)} rows {rows} {_who()}", file=sys.stderr, flush=True)
