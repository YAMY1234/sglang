"""DV2 VHEAD v1.1: pinned cuBLASLt algorithms for the TARGET verify LM head (default off).

Word SGLANG_DV2_VHEAD=1 (dv2 DV2R129.36, 12-01, K3.1 E16 decode; Claude Code). The target's logits processor computes the verify
logits with torch.matmul(hidden, lm_head.weight.T) (the plain branch of LogitsProcessor._compute_lm_head). On one VR200 GPU the
cuBLAS default on the LM-head shard (N 40960, K 7168, BF16) changes nvjet tile at some row counts: 256 / 288 / 384 / 416 rows take
77.5 / 115.8 / 97.0 / 135.0 us (dv2 dgpin3 / dgpin4, throttled clocks), so the verify head jumps where the busiest rank's graph
bucket crosses 32 -> 36 and 48 -> 52 at K7 (8 rows a request).

VHEAD serves the rows in its table with a searched cuBLASLt pick, through DGPIN's caller (sglang.srt.models.dflash_dgpin: the
cuBLASLt library torch loaded, called by ctypes, F.linear's descriptors). Nothing is trusted blindly: at attach a pin serves a row
count only when cublasLtMatmulAlgoCheck accepts it AND its output bits equal torch.matmul(x, W.T) on two probe inputs AND a
must-differ plant (the product over two K halves, each rounded to BF16) differs from those bits (else the probe is blind and the
row is refused). Every other call keeps torch.matmul, so the logits are bit-identical with the word on or off.

Attach runs on the first eager call (never during CUDA-graph capture: the checks synchronize); graph warm-up runs are eager, so the
graphs capture the pinned call. One 'DV2_VHEAD ENGAGED v1 rows ...' line per process, or 'DV2_VHEAD OFF v1 <why>'.
Table: VHEAD_PINS below (keyed by cublasLtGetVersion()), or a JSON file named by SGLANG_DV2_VHEAD_TABLE (same format as DGPIN's).
"""

import json
import os
import sys

import torch

WORD = "SGLANG_DV2_VHEAD"
TABLE_WORD = "SGLANG_DV2_VHEAD_TABLE"
VERSION = "v1.1"

# Rows of the LM-head shard (40960 x 7168) for cuBLASLt 130801. v1.1 = DGPIN v2's (40960, 7168) cells (pins_v2.json e7916655,
# dgpin3 / dgpin4, v1 rule) with dgpin5's cells added or replacing (gpool rhea 20261201-091224-dv2-dgpin5-4b4e, two-regime rule:
# cool and soaked clocks; rows 128, 256, 288, 320, 352, 364, 392, 416, 420, 448, 480; 384 has no pick that passes).
VHEAD_PINS = {
    "130801": {
        "40960,7168": {
            "80": "000000d4000000420000000100000023000000000000000000020000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "96": "000000dd000000420000000100000023000000000000000000040000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "128": "000000d4000000420000000100000023000000000000000000020000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "144": "00000196000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "160": "0000001d000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "168": "00000199000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "192": "00000020000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "256": "000000d7000000420000000100000023000000000000000000060000000000000001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "280": "000001a4000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "288": "0000023c000000420000000100000023000000000000000000060000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "308": "000000d8000000420000000100000023000000000000000000070000000000000001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "320": "00000146000000420000000100000023000000000000000000040000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "336": "000000d8000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "352": "000000d8000000420000000100000023000000000000000000050000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "364": "000000d8000000420000000100000023000000000000000000070000000000020001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "392": "0000014b000000420000000100000023000000000000000000060000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "416": "00000211000000420000000100000023000000000000000000030000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "420": "0000014d000000420000000100000023000000000000000000030000000000010001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "448": "0000001e000000420000000100000023000000000000000000060000000000000001fef1000000010000000e0000000e00000044000e000e0000000000000000",
            "480": "0000001e000000420000000100000023000000000000000000060000000000000001fef1000000010000000e0000000e00000044000e000e0000000000000000",
        }
    }
}

_ON = os.environ.get(WORD, "0") == "1"
_ATTR = "_dv2_vhead"  # the Pinned object, set on the lm_head module after a successful attach
_TRIED = "_dv2_vhead_tried"  # set after one eager attach attempt (success or not); capture-time calls never set it


def enabled():
    return _ON


def _say(msg):
    print("DV2_VHEAD %s pid=%d" % (msg, os.getpid()), file=sys.stderr, flush=True)


def _table(version):
    path = os.environ.get(TABLE_WORD, "")
    src = VHEAD_PINS
    if path:
        with open(path) as f:
            src = json.load(f)
    tab = src.get(str(version)) or {}
    return {tuple(int(v) for v in nk.split(",")): {int(r): h for r, h in rows.items()} for nk, rows in tab.items()}


@torch.no_grad()
def attach(lm_head):
    """Check and attach the verify-head pins on ``lm_head`` (outside graph capture); returns the Pinned object or None."""
    d = lm_head.__dict__
    if d.get(_ATTR) is not None:
        return d[_ATTR]
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None  # never check under capture; a later eager call attaches
    d[_TRIED] = True
    from sglang.srt.models import dflash_dgpin as dg

    w = getattr(lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or not dg._eligible(w):
        _say("OFF %s weight_not_eligible" % VERSION)
        return None
    try:
        lt = dg._Lt.get()
        tab = _table(lt.version)
    except Exception as exc:  # noqa: BLE001
        _say("OFF %s cublaslt_unavailable %r" % (VERSION, exc))
        return None
    rows_pins = tab.get((int(w.shape[0]), int(w.shape[1]))) or {}
    if not rows_pins:
        _say("OFF %s no_pins shape=%dx%d cublasLt=%d" % (VERSION, w.shape[0], w.shape[1], lt.version))
        return None
    p = dg.Pinned(lt, w, "verify_head")
    refused = {}
    for r, hx in sorted(rows_pins.items()):
        why = p.add(r, hx, dg.served_matmul)
        if why is not None:
            refused[r] = why
    if not p.plans:
        _say("OFF %s all_refused %s" % (VERSION, json.dumps(refused, sort_keys=True)))
        return None
    d[_ATTR] = p
    _say("ENGAGED %s rows %s refused %d %s shape=%dx%d cublasLt=%d" % (
        VERSION, ",".join(str(r) for r in sorted(p.plans)), len(refused), json.dumps(refused, sort_keys=True), w.shape[0],
        w.shape[1], lt.version))
    return p


def logits(lm_head, hidden_states, out=None):
    """The pinned verify-head product, or None (the caller keeps torch.matmul). Same bits as torch.matmul(hidden, W.T).
    ``out`` (SGLANG_K31_GRAPH_SHARED_OUT): a [rows, N] BF16 view to write instead of a new tensor."""
    if not _ON:
        return None
    d = lm_head.__dict__
    p = d.get(_ATTR)
    if p is None:
        if d.get(_TRIED):
            return None
        p = attach(lm_head)
        if p is None:
            return None
    w = getattr(lm_head, "weight", None)
    if w is None or w.data_ptr() != p.w.data_ptr() or tuple(w.shape) != (p.n, p.k):
        return None  # the weight moved or was replaced after attach: keep the served path
    return p.try_run(hidden_states, out=out)
