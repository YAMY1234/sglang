# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_DV2_JLG v0.3 (dv2 DV2R334.3 v0.1, DV2R334.4 v0.2 CHECK, DV2R334.7 v0.3 review nits N1-N3 of REVIEW_JLG_1206; 12-06 PST,
Claude Code; VR200 internal; RIG ONLY; plain ASCII; default 0 = served code).

Join in graph. With JLMID (SGLANG_DV2_JLMID=1) the draft's join on the aux stream sits right before the draft decode graph's
replay. This word moves it once more, into the graph: one external event-wait node on the worker's _aux_done, captured right
before the first draft layer's ROPEKV launch (TRTLLMMLABackend._dv2_ropekv, the draft's first KV-cache write). The layer-0
prefix (input norm, the KSFOLD conv / kernel projection, the fused q_a + kv_a GEMM, the q / kv norms, q_b, the w_kc bmm) then
runs beside the aux tail. At replay the JLMID graph-site join is skipped; the post-forward backstop join stays.

Why the order holds (CR on r41m e4132cc4: dflash.py f07f61ca, trtllm_mla_backend 8ebe05d6, worker e05b7d46, dv2_jlmid 2485a4b1):
- the aux stream (stock overlap graph, AUXEARLY BSIDE B, CTXKV_FUSE) writes the draft KV context rows of every draft layer and
  the corrector context window; it reads the target verify's hidden rows and its own static buffers;
- the prefix reads the staged draft inputs (input ids / embeds, positions), the L0HOIST side-stream indices and weights; it
  writes only its own activations. Every KV-cache access (ROPEKV's block-row write, the window / full MLA reads) and the
  corrector / sampler tail come after the wait node in stream order, so after every aux kernel has completed
  (CUDA PG 4.2.2.1.2: cudaStreamWaitEvent with cudaEventWaitExternal captures an external event-wait node).
- PDL (v0.3, N1: the guarantee is each reader's own in-edge, not start order): ROPEKV is launched with programmatic stream
  serialization, but its in-edge from the wait node is a full (default) dependency with memory synchronizing behaviour (CUDA PG
  4.2.1.2; a programmatic edge only joins two kernel nodes, PG 4.5.3). Every later reader of aux-written bytes is ordered by its
  own in-edge or by a griddepcontrol.wait ahead of its reads: the base-path draft MLA reads (SGLANG_DV2_DRAFT_MLA_PDL=0 in r42c)
  and the RSR16W window, DWIN16 and DPOOL kernels launch without PDL (full in-edges); the DCP full-attention draft MLA
  (CuteDslMLABackend, cp_world > 1 -> flashinfer cute-dsl monolithic, enable_pdl left None = device_support_pdl, _core.py
  l.4396 in image a42079a8d129) and the D1X rollouts (PDL builds) read KV / the corrector context window only after
  griddepcontrol.wait (monolithic/mla_decode_fp8.py l.1334-1335: all threads, before the load warps), whose chain leads back to
  ROPEKV's full in-edge from the wait node (W2, formal bucket 3 per REVIEW_JLG_1206 / _VERIFY NEW-2). Start order alone (every
  later grid starts after the wait completed) is not a memory guarantee.
Open by design, settled by the unit (kit/jlg, QUESTION.md): that the wait node binds the event's record made before the graph
launch (not a later one made while the graph is still queued: that would deadlock, since the next aux record waits on main).

Engage rule (fail closed): prepare() pre-creates the worker's aux stream and _aux_done (one record, so the CUDA event exists at
capture) before the draft graphs are captured; the hook inserts one wait per captured forward (the draft pool's first layer);
after_capture() engages only when the number of hook fires under capture equals the number of captured draft decode graphs, the
fires came from as many distinct stream captures (v0.3, N2: capture ids from cuStreamGetCaptureInfo at each fire; an unreadable
id declines) and the worker still holds the same event. Otherwise DECLINED (logged once): the waits in the graphs are then
redundant with the JLMID join, which stays. engaged() (v0.3, N2) also pins the draft graph runner, its graph dict object and the
graph count seen at engage; any change after engage (a recapture) disengages for good, logged once as DV2_JLG DISENGAGED, and the
JLMID join returns. Eager forwards (bs above the largest graph) keep JLMID's eager join; the hook acts only under capture.

Plants (rig unit / smoke only, never served): SGLANG_DV2_JLG_PLANT=nowait: the hook counts but inserts no wait, so the replay
runs with no join at all (must-fail control under JLMID's spin plant).
Counters: fires / waits / skipped (in dv2_jlmid: ingraph); 'DV2_JLG ENGAGED' or 'DV2_JLG DECLINED: <reason>' once.

CHECK (v0.2, rig only, never served): SGLANG_DV2_JLG_CHECK=1 adds an in-situ ordering canary. On the aux stream, right after
JLMID's plant spin (dv2_jlmid.plant_spin, just before B), aux_stamp() writes the host's aux-pass count k into a device word ST.
At the JLMID graph site (host, main stream, before the replay) check_arm() writes the newest k into EXP. Inside every captured
draft graph, right after the wait node (or where it would be under the nowait plant), BAD += (ST != EXP). With the wait bound
to this step's _aux_done record (recorded after B, so after the stamp), the probe reads k: BAD stays 0. Without the wait and
with the JLMID spin plant (B and the stamp land about 1 ms late), the probe reads k - 1: BAD counts. A step whose aux pass did
not stamp (no plant_spin call) compares two equal old values and is not a fresh check. 'DV2_JLG CHECK fresh <n> stale <m>' at
fresh 16 / 64 / 256 / 1024 / 4096 / 16384 (one .item() read each).
"""
import ctypes
import logging
import os

import torch

logger = logging.getLogger(__name__)
VERSION = "0.3"
ENABLED = os.environ.get("SGLANG_DV2_JLG", "0") == "1"
PLANT = os.environ.get("SGLANG_DV2_JLG_PLANT", "")
if os.environ.get("SGLANG_DV2_JLG", "0") not in ("0", "1"):
    raise RuntimeError("SGLANG_DV2_JLG must be 0 or 1, got %r" % os.environ.get("SGLANG_DV2_JLG"))
if os.environ.get("SGLANG_DV2_JLG_CHECK", "0") not in ("0", "1"):
    raise RuntimeError("SGLANG_DV2_JLG_CHECK must be 0 or 1, got %r" % os.environ.get("SGLANG_DV2_JLG_CHECK"))
CHECK = ENABLED and os.environ.get("SGLANG_DV2_JLG_CHECK", "0") == "1"
if PLANT not in ("", "nowait"):
    raise RuntimeError("SGLANG_DV2_JLG_PLANT must be unset or nowait, got %r" % PLANT)
CU_EVENT_WAIT_EXTERNAL = 0x1
N = {"fires": 0, "waits": 0, "skipped": 0}
NC = {"stamps": 0, "fresh": 0, "last": 0, "probes": 0}  # v0.2 CHECK host counters
_CK = None  # v0.2 CHECK device words {"st", "exp", "bad"} (allocated in prepare, before capture)
_LOG_AT = (16, 64, 256, 1024, 4096, 16384)


class _State:
    __slots__ = ("worker", "event", "engaged", "reason", "capids", "capid_err", "runner", "graphs", "ngraphs")

    def __init__(self, worker, event):
        self.worker, self.event, self.engaged, self.reason = worker, event, False, "not captured yet"
        self.capids, self.capid_err = set(), None  # v0.3 N2: one capture id per hook fire
        self.runner, self.graphs, self.ngraphs = None, None, -1  # v0.3 N2: pinned at engage


_S = None
_CU = None
_CAPID = None


def _cu_wait():
    global _CU
    if _CU is None:
        lib = ctypes.CDLL("libcuda.so.1")
        fn = lib.cuStreamWaitEvent
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        _CU = fn
    return _CU


def _cu_capid():
    """v0.3 N2: fn(stream_ptr) -> (rc, status, capture id) via cuStreamGetCaptureInfo_v3, else _v2 (fixed ABIs; the optional
    outputs are NULL); (-1, -1, 0) when the driver exports neither (the fire then declines the engage)."""
    global _CAPID
    if _CAPID is None:
        lib = ctypes.CDLL("libcuda.so.1")
        fn, nextra = None, 0
        for name, k in (("cuStreamGetCaptureInfo_v3", 4), ("cuStreamGetCaptureInfo_v2", 3)):
            try:
                f = getattr(lib, name)
            except AttributeError:
                continue
            f.restype = ctypes.c_int
            f.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64)] + [ctypes.c_void_p] * k
            fn, nextra = f, k
            break

        def call(stream_ptr):
            if fn is None:
                return -1, -1, 0
            st, cid = ctypes.c_int(0), ctypes.c_uint64(0)
            rc = fn(ctypes.c_void_p(stream_ptr), ctypes.byref(st), ctypes.byref(cid), *([None] * nextra))
            return int(rc), int(st.value), int(cid.value)

        _CAPID = call
    return _CAPID


def prepare(w) -> None:
    """In the worker, before the draft decode graphs are captured: own the aux stream and event from here on."""
    global _S
    if not ENABLED:
        return
    from sglang.srt.speculative import dv2_jlmid

    if not dv2_jlmid.ENABLED:
        logger.info("DV2_JLG DECLINED: SGLANG_DV2_JLMID is off (no late join to move)")
        return
    if getattr(w, "_megakernel_aux", None) is not None:
        logger.info("DV2_JLG DECLINED: megakernel aux")
        return
    dev = getattr(w, "device", None) or torch.device("cuda", torch.cuda.current_device())
    if getattr(w, "_aux_stream", None) is None:
        w._aux_stream = torch.cuda.Stream(device=dev)
        w._aux_done = torch.cuda.Event()
    if getattr(w, "_aux_done", None) is None:
        logger.info("DV2_JLG DECLINED: aux stream without an event")
        return
    w._aux_done.record(w._aux_stream)  # creates the CUDA event before any capture; nothing pending (worker _aux_pending unchanged)
    torch.cuda.current_stream(dev).wait_event(w._aux_done)
    if not w._aux_done.cuda_event:
        logger.info("DV2_JLG DECLINED: _aux_done has no CUDA event after a record")
        return
    _S = _State(w, w._aux_done)
    if CHECK:
        global _CK
        _CK = {"st": torch.zeros(1, dtype=torch.int64, device=dev), "exp": torch.zeros(1, dtype=torch.int64, device=dev),
               "bad": torch.zeros(1, dtype=torch.int32, device=dev)}
        logger.info("DV2_JLG CHECK on (rig only): aux stamp after the JLMID plant spin, in-graph compare after the wait node")


def in_graph_wait(layer_id: int, pool) -> None:
    """At the top of TRTLLMMLABackend._dv2_ropekv (draft runner): under capture, at the draft pool's first layer, one external
    event-wait node on _aux_done on the capturing stream."""
    s = _S
    if s is None or not torch.cuda.is_current_stream_capturing():
        return
    inner = getattr(pool, "full_kv_pool", pool)
    first = getattr(inner, "start_layer", getattr(pool, "start_layer", None))
    if first is None or int(layer_id) != int(first):
        return
    N["fires"] += 1
    rc, st, cid = _cu_capid()(torch.cuda.current_stream().cuda_stream)  # v0.3 N2 (1 = CU_STREAM_CAPTURE_STATUS_ACTIVE)
    if rc != 0 or st != 1:
        s.capid_err = s.capid_err or "cuStreamGetCaptureInfo rc %d status %d" % (rc, st)
    else:
        s.capids.add(cid)
    if PLANT == "nowait":
        N["skipped"] += 1
    else:
        cur = torch.cuda.current_stream()
        rc = _cu_wait()(ctypes.c_void_p(cur.cuda_stream), ctypes.c_void_p(s.event.cuda_event), CU_EVENT_WAIT_EXTERNAL)
        if rc != 0:
            raise RuntimeError("DV2_JLG: cuStreamWaitEvent(external) under capture returned %d" % rc)
        N["waits"] += 1
    if _CK is not None:  # v0.2 CHECK probe (rig only): counts a read of an older aux stamp than the host expects
        _CK["bad"].add_((_CK["st"] != _CK["exp"]).to(torch.int32))
        NC["probes"] += 1


def after_capture(w) -> None:
    """In the worker, after the draft decode graphs are captured: engage iff every captured draft graph got exactly one hook
    fire and the worker still holds the event the graphs wait on."""
    s = _S
    if s is None:
        return
    runner = getattr(getattr(w, "draft_model_runner", None), "decode_cuda_graph_runner", None)
    graphs = getattr(getattr(runner, "backend", None), "_graphs", None)
    if graphs is None:
        s.reason = "draft graph backend %s has no _graphs" % type(getattr(runner, "backend", None)).__name__
    elif len(graphs) == 0:
        s.reason = "no draft decode graph captured"
    elif N["fires"] != len(graphs):
        s.reason = "hook fires %d under capture != %d captured draft graphs" % (N["fires"], len(graphs))
    elif s.capid_err is not None:
        s.reason = "capture id unread at a fire (%s)" % s.capid_err
    elif len(s.capids) != N["fires"]:
        s.reason = "hook fires %d under capture came from %d distinct captures" % (N["fires"], len(s.capids))
    elif w._aux_done is not s.event:
        s.reason = "the worker replaced _aux_done after prepare"
    else:
        s.engaged, s.reason = True, None
        s.runner, s.graphs, s.ngraphs = runner, graphs, len(graphs)  # v0.3 N2 pin
    if s.engaged:
        logger.info("DV2_JLG ENGAGED: %d draft graphs wait on _aux_done in graph (fires %d waits %d plant %r); the JLMID "
                    "graph-site join is skipped (v0.3: %d distinct capture ids; runner, graph dict and count pinned)", len(graphs),
                    N["fires"], N["waits"], PLANT, len(s.capids))
    else:
        logger.info("DV2_JLG DECLINED: %s (the JLMID join stays)", s.reason)


def engaged(w) -> bool:
    """For dv2_jlmid.fire at the graph site: True = the replayed graph holds the wait, skip the late join."""
    s = _S
    if s is None or not s.engaged or s.worker is not w or w._aux_done is not s.event:
        return False
    runner = getattr(getattr(w, "draft_model_runner", None), "decode_cuda_graph_runner", None)  # v0.3 N2 pin check
    graphs = getattr(getattr(runner, "backend", None), "_graphs", None)
    if runner is s.runner and graphs is s.graphs and len(graphs) == s.ngraphs:
        return True
    s.engaged = False
    s.reason = "draft graph set changed after engage (runner same %s, graph dict same %s, graphs %d -> %s)" % (
        runner is s.runner, graphs is s.graphs, s.ngraphs, None if graphs is None else len(graphs))
    logger.warning("DV2_JLG DISENGAGED: %s; the JLMID graph-site join returns", s.reason)
    return False


def aux_stamp() -> None:
    """v0.2 CHECK, from dv2_jlmid.plant_spin on the aux stream (caller's context) after the spin, before B: ST = k."""
    if _CK is None or torch.cuda.is_current_stream_capturing():
        return
    NC["stamps"] += 1
    _CK["st"].fill_(NC["stamps"])


def check_arm(w) -> None:
    """v0.2 CHECK, from dv2_jlmid.fire at the graph site when engaged (host, main stream, before the replay): EXP = newest k."""
    if _CK is None or not engaged(w):
        return
    _CK["exp"].fill_(NC["stamps"])
    if NC["stamps"] != NC["last"]:
        NC["last"] = NC["stamps"]
        NC["fresh"] += 1
        if NC["fresh"] in _LOG_AT:
            logger.info("DV2_JLG CHECK fresh %d stale %d stamps %d probes %d plant %r", NC["fresh"], int(_CK["bad"].item()),
                        NC["stamps"], NC["probes"], PLANT)


def check_bad() -> int:
    """v0.2 CHECK: the device stale count (a sync read; rig / unit use)."""
    return -1 if _CK is None else int(_CK["bad"].item())
