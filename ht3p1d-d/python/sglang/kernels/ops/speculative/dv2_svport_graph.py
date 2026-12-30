# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_DV2_SVPORT_GRAPH v3 (dv2 DV2R332.10, 12-05 PST, Claude Code, from v2 0708144f; VR200 internal; RIG ONLY;
default 0 = the eager svport v2 calls, same order).

v3 adds SGLANG_DV2_SVPORT_EAGERU=1 (EAGERU, default 0; read only when this module replays graphs): when the call runs SVF
(wire FUSE on and _fuse_ok) and the wire takes uniforms (wire v7.2 UNIFORMS_IN), the accept's two uniform draws run
EAGERLY right before the replay, into per-signature static buffers (uniform_(0, 1) on a [bs, gamma] and a [bs] float32
buffer, in that order; torch.rand(shape) is empty(shape).uniform_(0, 1)), and the captured graph reads them instead of
drawing. The graph then holds no RNG op, so CUDAGraph.replay launches no RNG prologue (PyTorch fills the generator's int64
seed / offset tensors, two FillFunctor<long> kernels, before every replay of a graph that captured RNG; SVPRE0 M). Same
generator, same shapes and order as the in-graph draws: same values and the same generator state after the call.
K-BOOT lines (rank 0, once per signature): 'DV2_SVPORT EAGERU ENGAGED bs=.. gamma=..' or
'DV2_SVPORT EAGERU DECLINED reason=<fuse_off|wire_no_uniforms> bs=..' (then the v2 graph with in-graph draws runs).
PLANT 6 (harness only): EAGERU skips the eager draw on replays (stale uniforms); PLANT 7: unif drawn before uni.

v2 (unchanged below):

v2 adds two uses (v1's code runs when both are off):
- SVTAIL: when the graph commits and the wire's TAIL word is on (wire v6), the graph holds dv2_svport_wire.accept_commit
  (SVF + its one-kernel tail) instead of accept() + commit_fn; same outputs bit for bit (the unit checks them).
- SGLANG_DV2_SVPORT_INPLACE=1 (default 0, SVIN): the graph reads temperatures, candidates, candidate ids and q rows in place
  instead of copying them into static buffers. Each of the four is read in place while it arrives at the same data pointer
  and strides as at its first graphed call of the signature (the served E16 D tree passes the draft sampler's static
  candidate_out[:bs] / q_out[:bs] and _draft_block_tokens_buf[:bs], so those keep one pointer); an input that arrives
  anywhere else once is copied into its static buffer from then on (that signature only), and the graph key carries each
  input's pointer or 'copy'. A pointer match means the live input sits at the captured address, so a replay reads it as it
  is at replay time, in stream order, as v1's copy did. Outputs are still copied out (lifetime as eager).
PLANT 5 (harness only): inputs are keyed by their first pointer even after they move (a stale read).

v1 (unchanged below):

With SGLANG_DV2_SVPORT=1 and this word 1, DFlashWorkerV2's svport branch replays one CUDA graph per call signature instead
of launching the svport accept eagerly. The graph holds dv2_svport_wire.accept (the two uniform draws, the stats / decide /
partial / total / scan kernels, the 2 all_gather + 1 all_reduce MAX exchanges, and the uniform broadcast when PACKU is 0)
and, when the caller says the decision is rank-uniform (SKIPSYNC), the commit (_commit_accept). When the decision is not
rank-uniform the graph holds the accept only and the caller keeps its rank-0 sync + commit, eagerly, as in v2.

Signature: worker, bs, block, input shapes and dtypes, commit, and the wire words. Inputs:
- the verify shard is read in place: graphs are keyed by its data pointer and strides (at most MAXPTR per signature,
  SGLANG_DV2_SVPORT_GRAPH_MAXPTR, default 4); a signature that has seen more pointers copies the shard into one static
  buffer and replays a graph captured on that buffer;
- temperatures (as float32, the wire's own cast), candidates, candidate ids and q rows are copied into static buffers
  before every replay (one batched small copy where the tensors allow it).
Outputs are copied out of the graph pool into fresh tensors after the replay, so their lifetime is the eager path's.

Randomness: torch.rand inside the graph uses the default CUDA generator through PyTorch's graph-safe philox state, so a
replay draws the same values and advances the generator by the same offset as the eager calls (the unit checks both).

Eager fallback: the first call of each signature (it compiles the Triton kernels and creates the exchanges'
communicators), CHECK mode calls (SGLANG_DV2_SVPORT_CHECK), and non-CUDA shards.
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.kernels.ops.speculative import dv2_svport_wire as _w

logger = logging.getLogger(__name__)

GRAPH = os.environ.get("SGLANG_DV2_SVPORT_GRAPH", "0").strip() == "1"
SHARED_POOL = os.environ.get("SGLANG_DV2_SVPORT_SHARED_POOL", "0") == "1"
MAXPTR = max(1, int(os.environ.get("SGLANG_DV2_SVPORT_GRAPH_MAXPTR", "4") or 4))
INPLACE = os.environ.get("SGLANG_DV2_SVPORT_INPLACE", "0").strip() == "1"  # v2 SVIN
EAGERU = os.environ.get("SGLANG_DV2_SVPORT_EAGERU", "0").strip() == "1"  # v3
PLANT = 0  # unit harness only: 5 = v2 stale in-place key (module doc); 1 = candidates not refreshed, 2 = shard pointer ignored, 3 = one extra draw after replay,
# 4 = the graph pool's outputs returned without the copy-out
STATS = {"eager_first": 0, "eager_check": 0, "capture": 0, "replay": 0, "copy_sigs": 0, "tail": 0, "inplace_moved": 0,
         "eageru_draws": 0, "eageru_declined": 0}
_INPUTS = ("temps", "cand", "cids", "q")
_SIGS = {}

try:
    from sglang.kernels.ops.memory.small_copy import try_small_copy as _small_copy
except Exception:  # pragma: no cover - older trees
    _small_copy = None


class _Sig:
    __slots__ = ("static", "graphs", "pool", "copy_shard", "nptr", "first", "moved", "shards", "ubuf")

    def __init__(self):
        self.static = None
        self.graphs = {}
        self.pool = None
        self.copy_shard = None
        self.nptr = 0
        self.first = {}
        self.moved = set()
        self.shards = set()
        self.ubuf = None  # v3 EAGERU: (uni [bs, gamma], unif [bs]) float32, or None


def _fallback(worker, name, src):
    shape, dtype = ((src.shape[0],), torch.float32) if name == "temps" else (src.shape, src.dtype)
    if not SHARED_POOL:
        return torch.empty(shape, dtype=dtype, device=src.device)
    buffers = worker.__dict__.setdefault("_svport_fallback", {})
    key = (name, shape[1:], dtype, src.device)
    if key not in buffers:
        rows = worker.model_runner.max_running_requests
        if name == "shard":
            rows *= worker.block_size
        buffers[key] = torch.empty((rows, *shape[1:]), dtype=dtype, device=src.device)
    return buffers[key][:shape[0]]


def _copy_all(dsts, srcs):
    """dst.copy_(src) for every pair; the 1-2 D tensors of at most 8192 elements go in one batched small copy."""
    small_d, small_s = [], []
    for d, s in zip(dsts, srcs):
        if d.dtype == s.dtype and d.dim() <= 2 and d.numel() <= 8192 and s.shape == d.shape:
            small_d.append(d)
            small_s.append(s)
        else:
            d.copy_(s)
    if len(small_d) >= 2 and _small_copy is not None and _small_copy(small_d, small_s):
        return
    for d, s in zip(small_d, small_s):
        d.copy_(s)


def _eager(worker, shard, temps, candidates, candidate_ids, q_rows, commit, commit_fn, uniforms=None):
    ukw = {} if uniforms is None else {"uniforms": uniforms}  # v3 EAGERU (a v7.1 wire never gets the kwarg)
    if commit and getattr(_w, "TAIL", False):
        res = _w.accept_commit(worker, shard=shard, temperatures=temps, candidates=candidates,
                               candidate_ids=candidate_ids, q_rows=q_rows, **ukw)
        if res is not None:
            STATS["tail"] += 1
            return res
    na, bonus = _w.accept(worker, shard=shard, temperatures=temps, candidates=candidates, candidate_ids=candidate_ids,
                          q_rows=q_rows, **ukw)
    if commit:
        out_tokens, commit_lens = commit_fn(candidates, na, bonus)
        return na, bonus, out_tokens, commit_lens
    return na, bonus, None, None


def _capture(worker, st, shard, commit, commit_fn, ins=None, uniforms=None):
    s = st.static
    if ins is None:
        ins = {k: s[k] for k in _INPUTS}
    g = torch.cuda.CUDAGraph()
    if SHARED_POOL:
        # Independent accepts replay on the worker's forward stream. Both paths
        # copy all live outputs out on that stream before the next replay.
        if "_svport_pool" not in worker.__dict__:
            worker._svport_pool = torch.cuda.graph_pool_handle()
        st.pool = worker._svport_pool
    with torch.cuda.graph(g, pool=st.pool, capture_error_mode="thread_local"):
        outs = _eager(worker, shard, ins["temps"], ins["cand"], ins["cids"], ins["q"], commit, commit_fn,
                      uniforms=uniforms)
    st.pool = g.pool()
    STATS["capture"] += 1
    _w._once(("graph_capture", id(worker), tuple(s["cand"].shape), commit),
             "DV2_SVPORT GRAPH captured bs=%d block=%d commit=%d maxptr=%d", s["cand"].shape[0], s["cand"].shape[1],
             int(commit), MAXPTR)
    return g, outs


def _eageru_buf(worker, st, sig, candidates):
    """v3 EAGERU: the signature's static (uni, unif) buffers when EAGERU runs for this call, else None (v2 form)."""
    if not EAGERU:
        return None
    bs, block = int(candidates.shape[0]), int(candidates.shape[1])
    why = None
    if not (getattr(_w, "FUSE", False) and _w._fuse_ok(worker)):
        why = "fuse_off"
    elif not getattr(_w, "UNIFORMS_IN", False):
        why = "wire_no_uniforms"
    if why is not None:
        STATS["eageru_declined"] += 1
        _w._once(("eageru_decl", sig), "DV2_SVPORT EAGERU DECLINED reason=%s bs=%d", why, bs)
        return None
    if st.ubuf is None:
        dev = candidates.device
        st.ubuf = (torch.empty((bs, block - 1), dtype=torch.float32, device=dev),
                   torch.empty((bs,), dtype=torch.float32, device=dev))
        _w._once(("eageru_on", sig), "DV2_SVPORT EAGERU ENGAGED bs=%d gamma=%d (graph holds no RNG)", bs, block - 1)
    return st.ubuf


def _eageru_draw(st, ub):
    """v3 EAGERU: the served accept's two draws, eagerly, same shapes and order (torch.rand == empty().uniform_(0, 1))."""
    if ub is None:
        return
    if PLANT == 6 and st.graphs:
        return
    if PLANT == 7:
        ub[1].uniform_(0.0, 1.0)
        ub[0].uniform_(0.0, 1.0)
    else:
        ub[0].uniform_(0.0, 1.0)
        ub[1].uniform_(0.0, 1.0)
    STATS["eageru_draws"] += 1


def run(worker, *, shard, temperatures, candidates, candidate_ids, q_rows, commit, commit_fn):
    """Returns (accept_len int32 [bs], bonus int64 [bs], out_tokens or None, commit_lens or None); out_tokens and
    commit_lens are set only when commit is True."""
    bs = int(candidates.shape[0])
    temps = temperatures.reshape(-1)[:bs].to(torch.float32)
    plans = worker.__dict__.get("_k31_svport")
    if plans is not None:
        st, ent = plans[bs]
        st.static["temps"].copy_(temps)
        for key, src in (("shard", shard), ("cand", candidates), ("cids", candidate_ids), ("q", q_rows)):
            dst = st.static[key]
            if src.data_ptr() != dst.data_ptr() or src.stride() != dst.stride():
                # The zero-unary sampler broadcasts one candidate pool across all slots.
                if key == "cids" and dst.stride(1) == 0:
                    dst, src = dst[:, 0], src[:, 0]
                with torch.inference_mode():
                    dst.copy_(src)
        return _replay(st, ent, st.ubuf, commit)
    if not GRAPH or not shard.is_cuda:
        return _eager(worker, shard, temps, candidates, candidate_ids, q_rows, commit, commit_fn)
    if _w._STATE["check_left"] > 0:
        STATS["eager_check"] += 1
        return _eager(worker, shard, temps, candidates, candidate_ids, q_rows, commit, commit_fn)
    sig = (id(worker), tuple(candidates.shape), candidates.dtype, tuple(candidate_ids.shape), candidate_ids.dtype,
           tuple(q_rows.shape), q_rows.dtype, tuple(shard.shape), shard.dtype, bool(commit), bool(_w.PACKU),
           bool(_w.SKIPSYNC), int(_w.PLANT_U), bool(INPLACE), bool(getattr(_w, "TAIL", False)), bool(_w.FUSE), bool(EAGERU))
    st = _SIGS.get(sig)
    if st is None:
        _SIGS[sig] = _Sig()
        STATS["eager_first"] += 1
        return _eager(worker, shard, temps, candidates, candidate_ids, q_rows, commit, commit_fn)
    if st.static is None:
        st.static = {
            "temps": _fallback(worker, "temps", candidates),
            "cand": _fallback(worker, "cand", candidates),
            "cids": _fallback(worker, "cids", candidate_ids),
            "q": _fallback(worker, "q", q_rows),
        }
    s = st.static
    ub = _eageru_buf(worker, st, sig, candidates)  # v3 EAGERU (None = v2 form)
    if INPLACE:
        return _run_inplace(worker, st, sig, shard, temps, candidates, candidate_ids, q_rows, commit, commit_fn, ub)
    skey = (shard.data_ptr(), tuple(shard.stride()))
    if PLANT == 2 and st.graphs:
        skey = next(iter(st.graphs))
    ent = st.graphs.get(skey)
    use_copy = False
    if ent is None and st.nptr >= MAXPTR:
        use_copy = True
        skey = "copy"
        ent = st.graphs.get(skey)
        if st.copy_shard is None:
            st.copy_shard = _fallback(worker, "shard", shard)
            STATS["copy_sigs"] += 1
            _w._once(("graph_copy", sig), "DV2_SVPORT GRAPH copy mode bs=%d (more than %d shard pointers)", bs, MAXPTR)
    elif skey == "copy":
        use_copy = True
    dsts = [s["temps"], s["cand"], s["cids"], s["q"]]
    srcs = [temps, candidates, candidate_ids, q_rows]
    if PLANT == 1 and ent is not None:
        dsts, srcs = dsts[:1] + dsts[2:], srcs[:1] + srcs[2:]
    _copy_all(dsts, srcs)
    if use_copy:
        st.copy_shard.copy_(shard)
    if ent is None:
        ent = _capture(worker, st, st.copy_shard if use_copy else shard, commit, commit_fn, uniforms=ub)
        st.graphs[skey] = ent
        if not use_copy:
            st.nptr += 1
    graph, outs = ent
    _eageru_draw(st, ub)
    graph.replay()
    STATS["replay"] += 1
    if PLANT == 3:
        torch.rand((1,), device=shard.device)
    if PLANT == 4:
        return outs
    live = [t for t in outs if t is not None]
    fresh = [torch.empty_like(t) for t in live]
    _copy_all(fresh, live)
    if commit:
        return tuple(fresh)
    return fresh[0], fresh[1], None, None


def _run_inplace(worker, st, sig, shard, temps, candidates, candidate_ids, q_rows, commit, commit_fn, ub=None):
    """v2 SVIN replay (module doc): the shard as in v1 (in place for up to MAXPTR pointers a signature, then one static
    copy); each small input in place while it keeps its first pointer and strides, else copied from then on."""
    s = st.static
    skey = (shard.data_ptr(), tuple(shard.stride()))
    use_copy = False
    if skey not in st.shards:
        if st.nptr >= MAXPTR:
            use_copy = True
            skey = "copy"
            if st.copy_shard is None:
                st.copy_shard = _fallback(worker, "shard", shard)
                STATS["copy_sigs"] += 1
                _w._once(("graph_copy", sig), "DV2_SVPORT GRAPH copy mode bs=%d (more than %d shard pointers)",
                         int(candidates.shape[0]), MAXPTR)
        else:
            st.shards.add(skey)
            st.nptr += 1
    cur = {"temps": temps, "cand": candidates, "cids": candidate_ids, "q": q_rows}
    ins, kparts, dsts, srcs = {}, [], [], []
    for k in _INPUTS:
        t = cur[k]
        key = (t.data_ptr(), tuple(t.stride()))
        first = st.first.setdefault(k, key)
        if key != first and k not in st.moved and PLANT != 5:
            st.moved.add(k)
            STATS["inplace_moved"] += 1
            _w._once(("graph_moved", sig, k), "DV2_SVPORT GRAPH inplace %s moved bs=%d: copied from now on", k,
                     int(candidates.shape[0]))
        if k in st.moved:
            ins[k] = s[k]
            kparts.append((k, "copy"))
            dsts.append(s[k])
            srcs.append(t)
        else:
            ins[k] = t
            kparts.append((k, first))
    gkey = (skey, tuple(kparts))
    if dsts:
        _copy_all(dsts, srcs)
    if use_copy:
        st.copy_shard.copy_(shard)
    ent = st.graphs.get(gkey)
    if ent is None:
        ent = _capture(worker, st, st.copy_shard if use_copy else shard, commit, commit_fn, ins=ins, uniforms=ub)
        st.graphs[gkey] = ent
    return _replay(st, ent, ub, commit)


def _replay(st, ent, ub, commit):
    graph, outs = ent
    _eageru_draw(st, ub)
    graph.replay()
    STATS["replay"] += 1
    live = [t for t in outs if t is not None]
    fresh = [torch.empty_like(t) for t in live]
    _copy_all(fresh, live)
    if commit:
        return tuple(fresh)
    return fresh[0], fresh[1], None, None
