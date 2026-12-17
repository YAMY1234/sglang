# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_DV2_JLMID v0.1 (dv2 DV2R332.16, 12-05 PST; VR200 internal; RIG ONLY; default 0 = served code).

The draft's join on the aux stream (DFlashWorkerV2._join_aux, called in the draft prep right before the draft forward) moves
to the draft's first GPU work that may read what the aux stream writes: right before the draft decode graph's replay
(DecodeCudaGraphRunner.execute, after load_batch and the attention-metadata prep), or, for an eager draft, before any of its
work (ModelRunner._forward_raw, right after the graph branch). The draft prelude on the main stream (the graph runner's input
staging: DRAFTSTAGE _ds2 / fill_from, the input_embeds copy, the attention metadata: flashmla kv indices or the glue graph,
fills) then runs beside the aux tail instead of after it. Same kernels, same inputs: bitwise by construction.

Why it is safe (CR on r40f: worker df41d16f, decode_cuda_graph_runner, model_runner, dv2_auxearly 09eee118):
- the aux stream writes the draft KV context rows and the corrector context window (B), and reads only its own buffers (stock
  graph: torch.empty_like statics; AUXEARLY: the e.loc / e.pos / e.commit / e.corr clones, A outputs in its own graph pools) and
  the target verify's hidden output;
- the prelude reads the request-to-token rows, seq lens, positions and block ids, and writes the draft runner's static input
  slots and its attention backend's metadata buffers;
- neither side reads what the other writes; every draft KV and corrector-context read sits inside the graph (or the eager
  forward), after the join; the next writers of the aux inputs (the next verify forward, the next append's copies) run after
  this draft on the main stream.
- The verify prep beside the draft keeps its wait on the aux stream: its side stream also waits on _aux_done (before, its
  ready event was recorded after the join).

Declines (logged once; the join stays in the worker): word off; no aux pending (nothing to move); the draft runner's
_forward_raw or its graph runner's execute is not a patched one (an override, an EagerRunner); the draft model has a
prepare_for_forward (it runs before the hook sites).

Plants (rig unit / smoke only, never served): SGLANG_DV2_JLMID_PLANT=spin: a spin of SGLANG_DV2_JLMID_SPIN cycles (default
2000000) on the aux stream right before B (stock overlap graph, AUXEARLY graph form or BSIDE), so B lands late; =nojoin: the
same spin, and with the word on the late join is skipped (must-fail control; after() then joins, so later steps keep their
order).

Counters: arm / graph / eager / side / miss / idle / decline / nojoin; a STATS line at 64 / 1024 / 16384 arms;
'DV2_JLMID ENGAGED' once.
"""
import logging
import os

import torch

logger = logging.getLogger(__name__)
ENABLED = os.environ.get("SGLANG_DV2_JLMID", "0") == "1"
PLANT = os.environ.get("SGLANG_DV2_JLMID_PLANT", "")
CHECK = os.environ.get("SGLANG_DV2_JLMID_CHECK", "0") == "1"  # raise on a missed late join (rig)
_JLG_CHECK = os.environ.get("SGLANG_DV2_JLG_CHECK", "0") == "1"  # dv2 DV2R334.4 JLG v0.2 CHECK (rig only)
if PLANT not in ("", "spin", "nojoin"):
    raise RuntimeError("SGLANG_DV2_JLMID_PLANT must be unset, spin or nojoin, got %r" % PLANT)
SPIN = int(os.environ.get("SGLANG_DV2_JLMID_SPIN", "2000000")) if PLANT else 0
N = {"arm": 0, "graph": 0, "eager": 0, "side": 0, "miss": 0, "idle": 0, "decline": 0, "nojoin": 0, "ingraph": 0}
_SEEN = set()
_ATTR = "_dv2_jlmid"


def _once(key, level, msg, *args):
    if key not in _SEEN:
        _SEEN.add(key)
        logger.log(level, msg, *args)


def decline_reason(w):
    """Why the join stays in the worker (None = it may move); computed once and cached on the worker."""
    r = getattr(w, "_dv2_jlmid_reason", "unset")
    if r != "unset":
        return r
    r = None
    runner = getattr(w, "draft_model_runner", None)
    if runner is None:
        r = "no draft model runner"
    elif not getattr(getattr(type(runner), "_forward_raw", None), "_dv2_jlmid_site", False):
        r = "draft runner %s: _forward_raw is not the patched one" % type(runner).__name__
    else:
        g = getattr(runner, "decode_cuda_graph_runner", None)
        if g is not None and not getattr(getattr(type(g), "execute", None), "_dv2_jlmid_site", False):
            r = "draft graph runner %s: execute is not the patched one" % type(g).__name__
        elif getattr(getattr(runner, "model", None), "prepare_for_forward", None) is not None:
            r = "the draft model has prepare_for_forward (runs before the hook sites)"
        elif getattr(w, "_megakernel_aux", None) is not None:
            r = "megakernel aux"
    w._dv2_jlmid_reason = r
    logger.info("DV2_JLMID %s", "ENGAGED: the draft joins the aux stream right before its graph replay" if r is None
                else "DECLINED: %s (the join stays in the worker)" % r)
    return r


def arm(w, forward_batch) -> bool:
    """In the worker, in place of _join_aux() before the draft forward. True = the join moved into the draft forward."""
    if not ENABLED:
        return False
    if not getattr(w, "_aux_pending", False):
        N["idle"] += 1
        return False
    if decline_reason(w) is not None:
        N["decline"] += 1
        return False
    setattr(forward_batch, _ATTR, w)
    N["arm"] += 1
    if N["arm"] in (64, 1024, 16384):
        logger.info("DV2_JLMID STATS arm %d graph %d eager %d side %d miss %d idle %d decline %d nojoin %d ingraph %d",
                    N["arm"], N["graph"], N["eager"], N["side"], N["miss"], N["idle"], N["decline"], N["nojoin"],
                    N["ingraph"])
    return True


def fire(forward_batch, path: str) -> None:
    """At a hook site (path 'graph' or 'eager'): the late join, once per armed forward."""
    w = getattr(forward_batch, _ATTR, None)
    if w is None:
        return
    setattr(forward_batch, _ATTR, None)
    if PLANT == "nojoin":
        N["nojoin"] += 1
        _once(("nojoin",), logging.WARNING, "DV2_JLMID PLANT nojoin: late join skipped (must-fail control)")
        return
    if path == "graph" and _jlg_engaged(w):  # dv2 DV2R334.3 JLG: the replayed draft graph holds the wait
        N["ingraph"] += 1
        _once(("ingraph",), logging.INFO, "DV2_JLMID graph site: the join is in the draft graph (DV2_JLG)")
        if _JLG_CHECK:  # dv2 DV2R334.4 JLG v0.2 CHECK: EXP = the newest aux stamp (main stream, before the replay)
            from sglang.srt.speculative import dv2_jlg

            dv2_jlg.check_arm(w)
        return
    w._join_aux()
    N[path] += 1
    _once(("fire", path), logging.INFO, "DV2_JLMID late join at the %s site", path)


def _jlg_engaged(w) -> bool:
    """dv2 DV2R334.3 JLG: True when the draft graphs hold an in-graph wait on w._aux_done (dv2_jlg.after_capture)."""
    from sglang.srt.speculative import dv2_jlg

    return dv2_jlg.engaged(w)


def side_wait(w) -> None:
    """The verify prep's side stream keeps its wait on the aux stream (its ready event no longer follows the join)."""
    w._verify_prep_side[0].wait_event(w._aux_done)
    N["side"] += 1


def after(w, forward_batch) -> None:
    """After the draft forward: a hook that never fired is a miss; the backstop join keeps later work ordered."""
    if getattr(forward_batch, _ATTR, None) is not None:
        setattr(forward_batch, _ATTR, None)
        N["miss"] += 1
        _once(("miss",), logging.ERROR, "DV2_JLMID MISS: the draft forward ran without reaching a hook site")
        w._join_aux()
        if CHECK:
            raise RuntimeError("DV2_JLMID MISS: the draft forward ran without its aux join")
        return
    w._join_aux()  # no-op after a late join; joins after a nojoin plant


def plant_spin() -> None:
    """On the aux stream (caller's context), right before B: the plant's spin (0 = nothing)."""
    if SPIN:
        torch.cuda._sleep(SPIN)
    if _JLG_CHECK:  # dv2 DV2R334.4 JLG v0.2 CHECK (rig only): the aux stamp after the spin, before B
        from sglang.srt.speculative import dv2_jlg

        dv2_jlg.aux_stamp()
