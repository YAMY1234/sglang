"""GRAPH1 (STRAT5 design 2): the target verify graph and the post-verify graph launched as one parent graph at bs 1.

SGLANG_GRAPH1_COMPOSE (q38_ab key, read per round; boot SGLANG_GLUE5_KEEP=1 so the graphs keep their cudaGraph_t):
  W  the verify graph alone as a child of a parent launched at the post-verify point (wrap / deferral control)
  V  verify -> post-verify graph, with the post-verify input load (small_field_copy) as a root branch beside the verify
  F  V, then the mamba-commit graph as a branch and the draft extend QSA metadata -> GLUE4 merged graph (GLUE5 mode 3)
The verify replay is deferred from FullCudaGraphBackend.replay to the post-verify launch. Nothing enqueued in between
reads the verify outputs (graph1/README.md §1); flush() replays a deferred verify wherever the parent does not run.
The load branch is a one-kernel graph captured per source-pointer set and swapped into the parent's exec with
cudaGraphExecChildGraphNodeSetParams, so its per-round pointers need no new parent.
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.srt.speculative import g5_compose

logger = logging.getLogger(__name__)

MODES = ("W", "V", "F")
STATS = {"hit": 0, "flush": 0, "build": 0, "swap": 0, "load_branch": 0, "load_eager": 0, "refused": 0}
_window = False  # set by run_eagle_verify around the target-verify forward
_pending = None  # the deferred verify graph (torch CUDAGraph)
_after = []  # events recorded while the verify was deferred: re-recorded after its launch
_side = None


def mode() -> str:
    m = os.environ.get("SGLANG_GRAPH1_COMPOSE", "0") if g5_compose.KEEP else "0"
    return m if m in MODES else "0"


def open_window(on: bool) -> None:
    global _window
    _window = on


def defer(graph) -> bool:
    """FullCudaGraphBackend.replay: keep this target-verify replay for the parent launch (this round's arm composes)."""
    global _pending
    if not _window or mode() == "0":
        return False
    assert _pending is None, "GRAPH1: a deferred verify was never launched"
    _pending = graph
    return True


def pending():
    return _pending


def note_event(ev) -> bool:
    """A read-done event recorded while the verify is deferred: record it again once the verify is launched."""
    if _pending is None:
        return False
    _after.append(ev)
    return True


def _launched() -> None:
    global _pending
    _pending = None
    for ev in _after:
        ev.record()
    _after.clear()


def flush() -> None:
    """Replay a deferred verify now (the round does not compose, or something is about to read its outputs)."""
    if _pending is None:
        return
    from sglang.srt.model_executor.runner_utils.pool import graph_pool_replay_scope

    with graph_pool_replay_scope():
        _pending.replay()
    STATS["flush"] += 1
    _launched()


def _ok(ret):
    return g5_compose._ok(ret)


def capture_load(load) -> object:
    """The post-verify input load as a one-kernel graph (no device sync: raw capture on a side stream)."""
    global _side
    if _side is None:
        _side = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(_side):
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            ok = load()
        finally:
            graph.capture_end()
    return graph if ok and g5_compose.num_nodes(graph) == 1 else None


class Parent:
    """Child-graph nodes of one parent: [load?] verify -> post-verify [-> commit | meta -> merged]."""

    def __init__(self, verify, pv, load=None, commit=None, meta=None, merged=None) -> None:
        from cuda.bindings import runtime as rt

        self._rt = rt
        g = _ok(rt.cudaGraphCreate(0))

        def child(graph, deps):
            raw = rt.cudaGraph_t(init_value=graph.raw_cuda_graph())
            return _ok(rt.cudaGraphAddChildGraphNode(g, deps, len(deps), raw))

        self.load_node = None if load is None else child(load, [])
        v = child(verify, [])
        last = v
        if pv is not None:
            last = child(pv, [v] if self.load_node is None else [v, self.load_node])
        self.has_commit = commit is not None
        if commit is not None:
            child(commit, [last])
        if meta is not None:
            m = child(meta, [last])
            child(merged, [m])
        flags = (
            rt.cudaGraphInstantiateFlags.cudaGraphInstantiateFlagAutoFreeOnLaunch
            | rt.cudaGraphInstantiateFlags.cudaGraphInstantiateFlagUseNodePriority
        )
        self._graph = g
        self._exec = _ok(rt.cudaGraphInstantiateWithFlags(g, int(flags)))
        self.load_key = None
        STATS["build"] += 1

    def set_load(self, key, load) -> bool:
        """Swap this round's load graph into the exec (same single kernel, new by-value descriptor)."""
        if key == self.load_key:
            return True
        rt = self._rt
        raw = rt.cudaGraph_t(init_value=load.raw_cuda_graph())
        err = rt.cudaGraphExecChildGraphNodeSetParams(self._exec, self.load_node, raw)[0]
        if int(err) != 0:
            logger.warning("GRAPH1 load swap refused: %s", err)
            return False
        self.load_key = key
        STATS["swap"] += 1
        return True

    def launch(self) -> None:
        from sglang.srt.model_executor.runner_utils.pool import graph_pool_replay_scope

        rt = self._rt
        stream = rt.cudaStream_t(init_value=torch.cuda.current_stream().cuda_stream)
        with graph_pool_replay_scope():
            err = rt.cudaGraphLaunch(self._exec, stream)[0]
        if int(err) != 0:
            raise RuntimeError(f"GRAPH1 cudaGraphLaunch error {err}")
        _launched()


class Plan:
    def __init__(self, parent, load_in_parent, verify_only=False) -> None:
        self.parent, self.load_in_parent, self.verify_only = parent, load_in_parent, verify_only


_parents: dict = {}  # (verify, post-verify graph, mode, merged, with load) -> Parent, or None when it failed to build
_MAX_LOADS = 64


def _parent(key, make):
    p = _parents.get(key, False)
    if p is False:
        try:
            p = make()
            logger.info("GRAPH1_COMPOSE built mode=%s load=%s nodes=%s", key[2], key[4],
                        [g5_compose.num_nodes(x) for x in key[5]])
        except Exception as e:  # noqa: BLE001 - a key that cannot compose keeps the stock launches
            p = None
            STATS["refused"] += 1
            logger.warning("GRAPH1_COMPOSE refused mode=%s: %s", key[2], e)
        _parents[key] = p
    return p


def plan(m: str, slot, dsts, srcs, tail=None):
    """This round's plan with the deferred verify: W the verify alone; V / F with the post-verify graph (slot.graph),
    the load (dsts <- srcs through slot.load_plan) as a branch when it captures as one kernel, else loaded eagerly
    before the parent; F adds tail = (commit graph, QSA metadata graph, merged graph). None: replay stock."""
    verify = _pending
    if m == "W":
        p = _parent((id(verify), None, m, None, False, (verify,)), lambda: Parent(verify, None))
        return None if p is None else Plan(p, False, verify_only=True)
    commit, meta, merged = tail if tail is not None else (None, None, None)
    parts = (verify, slot.graph) + tuple(x for x in (commit, meta, merged) if x is not None)
    base = (id(verify), id(slot.graph), m, id(merged))
    load = None
    if slot.load_plan is not None and dsts is not None:
        loads = slot.__dict__.setdefault("g1_loads", {})
        lkey = tuple(t.data_ptr() for t in srcs)
        load = loads.get(lkey, False)
        if load is False and len(loads) < _MAX_LOADS:
            try:
                load = capture_load(lambda: slot.load_plan(dsts, srcs))
            except Exception as e:  # noqa: BLE001 - the load then runs eagerly before the parent
                load = None
                logger.warning("GRAPH1 load capture refused: %s", e)
            loads[lkey] = load
        elif load is False:
            load = None
        if load is not None:
            p = _parent(base + (True, parts), lambda: Parent(verify, slot.graph, load, commit, meta, merged))
            if p is not None and p.set_load(lkey, load):
                STATS["load_branch"] += 1
                return Plan(p, True)
    p = _parent(base + (False, parts), lambda: Parent(verify, slot.graph, None, commit, meta, merged))
    if p is None:
        return None
    STATS["load_eager"] += 1
    return Plan(p, False)


def engaged(m: str) -> None:
    STATS["hit"] += 1
    n = STATS[m] = STATS.get(m, 0) + 1
    if n in (1, 100) or n % 4000 == 0:
        try:
            from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_rank

            rank = get_tensor_model_parallel_rank()
        except Exception:  # noqa: BLE001 - log tag only
            rank = -1
        logger.info(
            "GRAPH1_COMPOSE_ENGAGED mode=%s rank=%d hit=%d all=%d flush=%d build=%d swap=%d load_branch=%d load_eager=%d "
            "refused=%d", m, rank, n, STATS["hit"], STATS["flush"], STATS["build"], STATS["swap"], STATS["load_branch"],
            STATS["load_eager"], STATS["refused"],
        )
