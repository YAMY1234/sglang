# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_DV2_AUXEARLY v4 (dv2 DV2R135.3, 12-02 PST: BSIDE, see below; v3 dv2 DV2R132.26: zero-copy A in the eager form; v2 dv2 DV2R132.24: eager form for the R5+ base,
whose decode aux append runs eagerly on the main stream; there A replays on the aux stream right after the verify forward as
in v1, and at the append site the main stream waits on the aux stream and B replays on the main stream, so the draft keeps its
program order; v1 dv2 DV2R131.12, v1 DV2R131.13: early / late / capture counters and a STATS line; the late line no longer
fires on the capture call; VR200 internal; RIG ONLY; default 0 = served code).

v3 (eager form only; SGLANG_DV2_AUXEARLY_DIRECT, default 1 when the word is on, 0 = the v2 copy path): every decode graph size
shares one aux hidden output buffer (worker comment at the append site), so A is also captured directly on the live buffer
(graph gd, outputs outs_d, B graph gbd reading outs_d) and replays with no staging copy whenever the hidden it is given has the
captured data pointer, shape, stride, dtype and device; any other hidden takes the v2 path (copy into the static input, ga, gb).
gd shares ga's memory pool and gbd shares gb's: only one A and its own B run per step, in that order on one stream order, so
the shared intermediates never overlap in time; the held outputs (outs, outs_d) are never reused by a later capture. No
reference to the captured buffer is kept: a hidden that matches the signature is the buffer gd reads, whatever tensor owns it.
Counters direct / copy count A launches by path (the STATS line carries them).
v4 (eager form only; SGLANG_DV2_AUXEARLY_BSIDE, default 0 = v3 exactly): B replays on the aux stream right after A instead
of on main after main waits on aux; _aux_done is recorded on the aux stream and _aux_pending set, so the draft's existing
_join_aux waits for B before the draft forward, and the step result carries side_stream_done (the scheduler's KV frees wait
on it, as in the graph form). B's four index inputs are still copied on main, before the aux stream waits on main, as one
try_small_copy launch (falls back to four copy_ calls): step n+1's draft prep rewrites the source buffers (the draft block
position buffer) before its _join_aux, so the copies must stay ordered before that write on main. Declines (logged once,
v3 path runs): overlap scheduler off, unified memory, hierarchical cache (the graph form's _aux_overlap conditions, without
the graph), graph form. Counters bside / bcopy (B launches on aux / batched copies). Same ops on the same inputs; only the
stream of B and the copy launch change.

v5 LEAN (dv2 DV2R400.1, 12-10 PST; SGLANG_DV2_AUXEARLY_LEAN, default 0 = v4 exactly; eager form with DIRECT on only): the
served HT D form captures A + B lazily at every new raw batch size and each entry held a clone of the target hidden rows
([6 bs, 43008] BF16, 84 KiB a row), the ga / gb graphs (never replayed there: STATS direct == calls, copy 0), two private
pools of its own (allocator segments of 2 / 20 MiB each) and two sets of A outputs (wkda H-TAIL-GROWTH-OWNER: +6.2..+6.9 GB
a GPU over about 79 new sizes at R 88). With LEAN an entry captures only gd + gbd, on the live hidden buffer, with no hidden
clone and no ga / gb; every entry's gd is captured into ONE worker-wide A pool and every gbd into ONE B pool, all on ONE
worker-wide capture stream (the caching allocator reuses a freed block only on the stream that freed it), and gd's outputs
are released after gbd is captured, so later captures reuse their blocks: the A pool holds about the largest entry's
working set instead of the sum over sizes. Aliasing argument: a gd's outputs are read only by its own gbd; per step one
entry runs A then B, both in order on the aux stream (or B on main after main waits on aux), and the next A of any entry
is launched after that B (launch_a / run_b wait on the main stream, which follows the draft that joins on B), so no
other A-pool graph runs between an entry's gd and its gbd. A call whose hidden does not match the entry's captured
signature (pointer, shape, stride, dtype, device; never seen in served logs) returns False: the stock eager append runs
for that call (logged once). Same ops on the same inputs as v4's direct path; the unit checks bits against v4 and stock.
Counter lean counts LEAN captures (STATS line).

The decode aux append (DFlashWorkerV2._append_target_hidden_decode, K31HT_DRAFT_CTXKV_FUSE form) runs as one CUDA graph on
the aux stream after the accept: fc projection + hidden norm, corrector project_context, the layers' kv_a GEMM (wcat), then
the corrector window write and _k31ht_ctxkv_kernel. Only the last two read the accept (corrector verify_locs and
commit_lens). With the word on, the graph is split:
- A (launch_a, called right after the verify forward): project_target_hidden, corrector.project_context, F.linear(ctx, wcat)
  on a static copy of the target hidden rows (v3 eager form: on the live buffer itself), replayed on the aux stream beside the
  logits gather / sampling / accept;
- B (run_b, called where the stock aux graph replays): corrector_context.write + _k31ht_ctxkv_kernel on A's outputs, then
  the worker's _aux_done record (the draft's existing join waits on it); eager form: B on the main stream after main waits on
  the aux stream.
Same ops, same shapes, same inputs as the stock graph, in a different launch order; the unit checks bits.
Declines (logged once, stock path runs): megakernel aux, lilicorr, ctxkv fuse not engaged, TP-split fc, aux overlap off (graph
form), tail graph on. The first call of each shape captures A and B and runs them in order (no early start).
Ordering: A(n) waits on the main stream at the verify forward's end; B(n) follows A(n) (graph form: on the aux stream, the
draft waits on _aux_done; eager form: on main after main waits on aux); A(n+1) is launched after the next verify forward,
which runs after that draft, so A's outputs (and, in v3, the live hidden buffer A reads) are never overwritten while A, B or
the draft use them.
"""
import logging
import os
from typing import Optional

import torch
import torch.nn.functional as F

from sglang.srt.speculative.k31ht_ctxkv_fuse import _k31ht_ctxkv_kernel, _served_dcp_owner
from sglang.srt.speculative.spec_utils import draft_tp_context
from sglang.srt.speculative.dv2_jlmid import plant_spin as _jlmid_plant_spin  # dv2 DV2R332.16 JLMID plant

logger = logging.getLogger(__name__)
ENABLED = os.environ.get("SGLANG_DV2_AUXEARLY", "0") == "1"
DIRECT = os.environ.get("SGLANG_DV2_AUXEARLY_DIRECT", "1") == "1"  # v3 zero-copy A (eager form); 0 = v2 copy path
BSIDE = os.environ.get("SGLANG_DV2_AUXEARLY_BSIDE", "0") == "1"  # v4: B on the aux stream in the eager form; 0 = v3
_LEAN_WORD = os.environ.get("SGLANG_DV2_AUXEARLY_LEAN", "0")
if _LEAN_WORD not in ("0", "1"):
    raise RuntimeError("dv2 AUXEARLY: SGLANG_DV2_AUXEARLY_LEAN=%r (only 0 or 1)" % _LEAN_WORD)
LEAN = _LEAN_WORD == "1"  # v5: gd + gbd only, shared pools and capture stream, no hidden clone; 0 = v4
_SEEN = set()
AUXFOLD_HOOK = 1  # dv2 AUXFOLD v0.1: run_b skips the BSIDE copy when this step's verify-locs launch wrote the four buffers


def _af_taken(w, e, cache_loc, positions, commit_lens, corrector_locs) -> bool:
    if w.__dict__.get("_dv2_auxfold_tok") is None:
        return False
    from sglang.srt.speculative.dv2_auxfold import taken

    return taken(w, e, cache_loc, positions, commit_lens, corrector_locs)


def _once(key, msg, *args):
    if key not in _SEEN:
        _SEEN.add(key)
        logger.info(msg, *args)


def _eager(w) -> bool:
    return not getattr(w, "_use_aux_graph", False)


def decline_reason(w) -> Optional[str]:
    eager = _eager(w)  # v2: the eager append has no aux graph, overlap or megakernel aux
    if not eager and getattr(w, "_megakernel_aux", None) is not None:
        return "megakernel aux"
    if getattr(w, "lilicorr", None) is not None:
        return "lilicorr"
    if getattr(w, "_k31ht_ctxkv", None) is None:
        return "K31HT ctxkv fuse not engaged"
    if getattr(w.draft_model, "fc_tp_columns", None) is not None:
        return "TP-split fc"
    if not eager and not getattr(w, "_aux_overlap", False):
        return "aux overlap off"
    if getattr(w, "_tail_graph", False):
        return "tail graph on"
    return None


def _bside_reason(w) -> Optional[str]:
    """v4: why BSIDE declines for this worker (None = engaged); computed once and cached on the worker."""
    r = getattr(w, "_dv2_bside_reason", "unset")
    if r != "unset":
        return r
    r = None
    if not _eager(w):
        r = "graph form"
    else:
        try:
            from sglang.srt.speculative.dflash_worker_v2 import get_memory, get_schedule  # the accessors _aux_overlap reads
            if get_schedule().disable_overlap_schedule:
                r = "overlap scheduler off"
            elif get_memory().enable_unified_memory:
                r = "unified memory"
            elif get_memory().enable_hierarchical_cache:
                r = "hierarchical cache"
        except Exception as ex:  # noqa: BLE001
            r = "config accessors: %r" % (ex,)
    w._dv2_bside_reason = r
    logger.info("DV2_AUXEARLY BSIDE %s", "ENGAGED" if r is None else "DECLINED: %s (v3 path runs)" % r)
    return r


def _small_copy(dsts, srcs) -> bool:
    try:
        from sglang.kernels.ops.memory.small_copy import try_small_copy
    except Exception:  # noqa: BLE001
        return False
    return bool(try_small_copy(dsts, srcs))


class _Entry:
    __slots__ = ("hidden", "loc", "pos", "commit", "corr", "outs", "ga", "gb", "shape2d", "gd", "gbd", "outs_d", "dsig")


def _entries(w):
    d = getattr(w, "_dv2_auxearly", None)
    if d is None:
        d = w._dv2_auxearly = {"entries": {}, "pending": None,
                               "n": {"calls": 0, "early": 0, "late": 0, "capture": 0, "direct": 0, "copy": 0, "bside": 0, "bcopy": 0}}
    return d


def _sig(t):
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


def _direct_ok(e, h) -> bool:
    """v3: h is the buffer gd was captured on (same data pointer, shape, stride, dtype, device)."""
    return e.gd is not None and h.data_ptr() == e.dsig[0] and _sig(h)[1:] == e.dsig[1:]


def _phase_a(w, hidden):
    with torch.inference_mode():
        with draft_tp_context(w.draft_parallel_layout):
            ctx = w.draft_model.project_target_hidden(hidden)
            proj = w.corrector.project_context(ctx) if w.corrector is not None else None
            y = F.linear(ctx, w._k31ht_ctxkv.wcat)
    return ctx, proj, y


def _phase_b(w, e, outs):
    k = w._k31ht_ctxkv
    with torch.inference_mode():
        with draft_tp_context(w.draft_parallel_layout):
            _, proj, y = outs
            if e.corr is not None:
                w.corrector_context.write(e.corr, proj)
            loc2d = e.loc.view(e.shape2d)
            loc2d = loc2d if loc2d.stride(1) == 1 else loc2d.contiguous()
            pos = e.pos if e.pos.is_contiguous() else e.pos.contiguous()
            cs = k.rot.cos_sin_cache
            world, rank = _served_dcp_owner(k.pool)
            m = int(y.shape[0])
            _k31ht_ctxkv_kernel[(m, k.num_layers)](
                y, y.stride(0), k.nw, k.eps, pos, cs, cs.stride(0), loc2d, loc2d.stride(0), e.commit,
                int(e.shape2d[1]), k.ptrs, k.row_stride,
                NOPE_D=k.nope, HALF=k.rope // 2, IS_NEOX=k.is_neox, SKIP=0, DCPW=world, DCPR=rank, num_warps=4,
            )  # fmt: skip


def _a_on_aux(w, e, h, n) -> str:
    """On the aux stream (caller's context): replay A on h. 'd' = gd on the live buffer, 'c' = staged copy + ga."""
    if _direct_ok(e, h):
        e.gd.replay()
        n["direct"] += 1
        return "d"
    if e.hidden.data_ptr() != h.data_ptr():
        e.hidden.copy_(h)
    e.ga.replay()
    n["copy"] += 1
    return "c"


def _fits(w, hidden, cache_loc, positions, cache_loc_2d, commit_lens) -> Optional[str]:
    k = w._k31ht_ctxkv
    m = int(hidden.shape[0])
    if hidden.dim() != 2 or cache_loc.dim() != 1 or positions.dim() != 1 or cache_loc_2d is None or commit_lens is None:
        return "input ranks"
    if int(cache_loc.numel()) != m or int(positions.numel()) != m or int(cache_loc_2d.numel()) != m:
        return "row counts"
    if cache_loc.dtype != torch.int64 or positions.dtype != torch.int64 or commit_lens.dtype != torch.int32:
        return "index dtypes"
    if int(commit_lens.shape[0]) != int(cache_loc_2d.shape[0]) or int(k.wcat.shape[1]) != int(w.draft_model.config.hidden_size):
        return "shapes"
    return None


def launch_a(w, hidden_states, bs: int, block: int) -> None:
    """Replay phase A on the aux stream now (after the verify forward), if this shape is captured."""
    d = _entries(w)
    d["pending"] = None
    if hidden_states is None or decline_reason(w) is not None:
        return
    h = hidden_states.reshape(bs * block, -1) if hidden_states.dim() != 2 else hidden_states
    key = (tuple(h.shape), (bs, block))
    e = d["entries"].get(key)
    if e is None:
        return
    if e.ga is None and not _direct_ok(e, h):  # v5 LEAN entry and a moved hidden: no early A (run_b decides)
        return
    n = d["n"]
    current = torch.cuda.current_stream(h.device)
    if w._aux_stream is None:
        w._aux_stream = torch.cuda.Stream(device=h.device)
        w._aux_done = torch.cuda.Event()
    w._aux_stream.wait_stream(current)
    with torch.cuda.stream(w._aux_stream):
        form = _a_on_aux(w, e, h, n)
    d["pending"] = (key, h.data_ptr(), form)
    _once(("early", key), "DV2_AUXEARLY ENGAGED early A rows=%d bs=%d block=%d", key[0][0], bs, block)


def run_b(w, target_hidden, cache_loc, positions, cache_loc_2d, commit_lens, corrector_locs, *,
          precapture=False, check=None) -> bool:
    """At the stock aux-graph site: replay B after this step's A; False = stock path runs."""
    why = decline_reason(w)
    if why is None:
        why = _fits(w, target_hidden, cache_loc, positions, cache_loc_2d, commit_lens)
    if why is not None:
        _once(("decline", why), "DV2_AUXEARLY DECLINED: %s (stock aux graph runs)", why)
        return False
    d = _entries(w)
    bs, block = int(cache_loc_2d.shape[0]), int(cache_loc_2d.shape[1])
    key = (tuple(target_hidden.shape), (bs, block))
    e = d["entries"].get(key)
    if e is None and w.__dict__.get("_k31_precaptured"):
        logger.warning("LATE CAPTURE DV2_AUXEARLY bs=%d avoided, using eager append", bs)
        d["pending"] = None
        return False
    if e is not None and e.ga is None and not _direct_ok(e, target_hidden):
        d["n"]["leanmiss"] = d["n"].get("leanmiss", 0) + 1
        d["pending"] = None
        if e.hidden is None:
            _once(("leanmiss", key), "DV2_AUXEARLY LEAN: hidden moved rows=%d (stock eager append runs for such calls)", key[0][0])
            return False
        # A moved prefix missed launch_a. Stage it on main before the auxiliary stream waits.
        with torch.inference_mode():
            e.hidden.copy_(target_hidden)
        target_hidden = e.hidden
    pend, d["pending"] = d["pending"], None
    current = torch.cuda.current_stream(target_hidden.device)
    n = d["n"].copy() if precapture else d["n"]
    n["calls"] += 1
    fresh = e is None
    if e is None and LEAN and _eager(w) and DIRECT:  # v5 LEAN capture (module doc)
        e = _Entry()
        e.hidden = target_hidden if precapture else None
        e.ga = e.gb = e.outs = e.outs_d = None
        e.loc, e.pos, e.commit = cache_loc.clone(), positions.clone(), commit_lens.clone()
        e.corr = corrector_locs.clone() if corrector_locs is not None else None
        e.shape2d = tuple(cache_loc_2d.shape)
        p = w.__dict__.get("_dv2_aux_lean")
        if p is None:
            p = w._dv2_aux_lean = {"stream": torch.cuda.Stream(device=target_hidden.device), "pa": None, "pb": None}
        s = p["stream"]
        s.wait_stream(current)
        with torch.cuda.stream(s):  # warm cuBLAS / Triton before capture; the prefix writes are idempotent
            _phase_b(w, e, _phase_a(w, target_hidden))
        current.wait_stream(s)
        e.gd, e.gbd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(e.gd, pool=p["pa"], stream=s, capture_error_mode="thread_local"):
            outs_d = _phase_a(w, target_hidden)
        with torch.cuda.graph(e.gbd, pool=p["pb"], stream=s, capture_error_mode="thread_local"):
            _phase_b(w, e, outs_d)
        if p["pa"] is None:
            p["pa"] = e.gd.pool()
        if p["pb"] is None:
            p["pb"] = e.gbd.pool()
        current.wait_stream(s)
        if check is not None:
            from sglang.srt.speculative.k31_check_aux import check_aux

            with torch.inference_mode():
                check_aux(w, target_hidden, e, outs_d, check)
        del outs_d  # released into the A pool: later captures may reuse these blocks (aliasing argument, module doc)
        e.dsig = _sig(target_hidden)
        d["entries"][key] = e
        logger.info("DV2_AUXEARLY captured A + B rows=%d bs=%d block=%d form=eager direct=on lean=1", key[0][0], bs, block)
        n["capture"] += 1
        n["lean"] = n.get("lean", 0) + 1
        pend = None
    if e is None:
        e = _Entry()
        e.gd = e.gbd = e.outs_d = e.dsig = None
        e.hidden = target_hidden.clone()
        e.loc, e.pos, e.commit = cache_loc.clone(), positions.clone(), commit_lens.clone()
        e.corr = corrector_locs.clone() if corrector_locs is not None else None
        e.shape2d = tuple(cache_loc_2d.shape)
        s = torch.cuda.Stream(device=target_hidden.device)
        s.wait_stream(current)
        with torch.cuda.stream(s):  # warm cuBLAS / Triton before capture; the prefix writes are idempotent
            e.outs = _phase_a(w, e.hidden)
            _phase_b(w, e, e.outs)
        current.wait_stream(s)
        e.ga, e.gb = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(e.ga, stream=s, capture_error_mode="thread_local"):
            e.outs = _phase_a(w, e.hidden)
        with torch.cuda.graph(e.gb, stream=s, capture_error_mode="thread_local"):
            _phase_b(w, e, e.outs)
        if _eager(w) and DIRECT:  # v3: A on the live hidden buffer, no staging copy; pools shared (one A + its B a step)
            e.gd, e.gbd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(e.gd, pool=e.ga.pool(), stream=s, capture_error_mode="thread_local"):
                e.outs_d = _phase_a(w, target_hidden)
            with torch.cuda.graph(e.gbd, pool=e.gb.pool(), stream=s, capture_error_mode="thread_local"):
                _phase_b(w, e, e.outs_d)
            e.dsig = _sig(target_hidden)
        current.wait_stream(s)
        d["entries"][key] = e
        logger.info("DV2_AUXEARLY captured A + B rows=%d bs=%d block=%d form=%s direct=%s", key[0][0], bs, block,
                    "eager" if _eager(w) else "graph", "on" if e.gd is not None else "off")
        n["capture"] += 1
        pend = None
    bside = BSIDE and _eager(w) and _bside_reason(w) is None
    dsts = [e.loc, e.pos, e.commit] + ([e.corr] if e.corr is not None else [])
    srcs = [cache_loc, positions, commit_lens] + ([corrector_locs] if e.corr is not None else [])
    if bside and _af_taken(w, e, cache_loc, positions, commit_lens, corrector_locs):  # dv2 AUXFOLD: already written
        n["bfold"] = n.get("bfold", 0) + 1
    elif bside and _small_copy(dsts, srcs):  # v4: one launch on main, still before the aux stream waits on main
        n["bcopy"] += 1
    else:
        e.loc.copy_(cache_loc)
        e.pos.copy_(positions)
        e.commit.copy_(commit_lens)
        if e.corr is not None:
            e.corr.copy_(corrector_locs)
    if w._aux_stream is None:
        w._aux_stream = torch.cuda.Stream(device=target_hidden.device)
        w._aux_done = torch.cuda.Event()
    w._aux_stream.wait_stream(current)
    with torch.cuda.stream(w._aux_stream):
        if pend is None or pend[0] != key or pend[1] != target_hidden.data_ptr():
            form = _a_on_aux(w, e, target_hidden, n)  # no early A this step: A then B, in stock order
            if not fresh:
                n["late"] += 1
                _once(("late", key), "DV2_AUXEARLY late A (no early launch) rows=%d", key[0][0])
        else:
            form = pend[2]
            n["early"] += 1
        gb = e.gbd if form == "d" else e.gb
        if not _eager(w) or bside:
            _jlmid_plant_spin()  # dv2 DV2R332.16 JLMID plant (rig only; 0 = nothing): B lands late
            gb.replay()
    if _eager(w) and not bside:  # v2/v3: B on the main stream after A; the draft follows main in program order
        current.wait_stream(w._aux_stream)
        gb.replay()
        _once(("eagerform",), "DV2_AUXEARLY eager form: B on the main stream after A")
    else:
        w._aux_done.record(w._aux_stream)
        w._aux_pending = True
        if bside:
            n["bside"] += 1
            _once(("bside",), "DV2_AUXEARLY BSIDE: B on the aux stream; the draft joins on _aux_done")
    if n["calls"] in (64, 1024, 16384):
        logger.info("DV2_AUXEARLY STATS calls %d early %d late %d capture %d direct %d copy %d bside %d bcopy %d bfold %d",
                    n["calls"], n["early"], n["late"], n["capture"], n["direct"], n["copy"], n["bside"], n["bcopy"],
                    n.get("bfold", 0))
    return True
