"""GLUE5: one CUDA graph launch from the post-verify graph through the next draft at bs 1.

SGLANG_GLUE5_KEEP=1 (boot) keeps the raw cudaGraph_t of the post-verify and decode-runner graphs, so this module can
chain already-captured graphs as child-graph nodes of one parent graph (same nodes, same buffers, same order).
SGLANG_GLUE5_COMPOSE=1 (q38_ab key, read per round) launches, for a round whose post-verify graph wrote the draft
extend's inputs (SGLANG_PERFLL_RS_D1) and whose draft extend takes the GLUE4 merged graph: post-verify graph ->
record of the mamba-commit event -> the draft extend's QSA metadata (captured once) -> GLUE4 extend + next draft.
Structure variants (the value of SGLANG_GLUE5_COMPOSE): 1 that chain; 2 the commit-event record as a leaf beside
the chain; 3 the mamba-commit graph itself as a branch beside the chain (no side stream); at the draft extend instead
of the post-verify launch: 4 QSA metadata -> merged graph, 6 the merged graph alone as a child (wrapping cost).
GLUE6 diagnostics (same key): 4h / 1h as 4 / 1 with the metadata captured on a greatest-priority stream; 4z a 1-kernel
child in place of the metadata; 7 the metadata graph replayed as its own launch, then the merged graph's own launch.
SGLANG_GLUE6_LATE_COMMIT=1 (q38_ab key, read per round) launches the post-verify mamba commit at the join (after the
draft extend) instead of beside it, for rounds without a post-verify composition.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

KEEP = os.environ.get("SGLANG_GLUE5_KEEP", "0") == "1"
STATS = {"hit": 0, "miss": 0}


def mode() -> str:
    return os.environ.get("SGLANG_GLUE5_COMPOSE", "0") if KEEP else "0"


def enabled() -> bool:
    """Compose at the post-verify launch this round."""
    return mode() in ("1", "2", "3", "1h")


def at_extend() -> str:
    """Compose (or, mode 7, launch the metadata graph) at the draft extend this round ("" when not)."""
    m = mode()
    return m if m in ("4", "6", "4h", "4z", "7") else ""


def late_commit() -> bool:
    return KEEP and os.environ.get("SGLANG_GLUE6_LATE_COMMIT", "0") == "1"


def node_prios(raw) -> dict:
    """{kernel-node priority attribute: count} of a cudaGraph_t (GLUE6 diagnostics; {"?": n} if unreadable)."""
    out, n = {}, 0
    try:
        from cuda.bindings import runtime as rt

        g = rt.cudaGraph_t(init_value=int(raw))
        n = int(rt.cudaGraphGetNodes(g, 0)[-1])
        for node in rt.cudaGraphGetNodes(g, n)[1]:
            t = int(_ok(rt.cudaGraphNodeGetType(node)))
            if t == int(rt.cudaGraphNodeType.cudaGraphNodeTypeKernel):
                ids = getattr(rt, "cudaLaunchAttributeID", None) or rt.cudaKernelNodeAttrID
                v = _ok(rt.cudaGraphKernelNodeGetAttribute(node, ids.cudaLaunchAttributePriority))
                k = int(v.priority)
            elif t == int(rt.cudaGraphNodeType.cudaGraphNodeTypeGraph):
                k = "child"
            else:
                k = f"t{t}"
            out[k] = out.get(k, 0) + 1
    except Exception as e:  # noqa: BLE001 - diagnostics only
        out["?" + type(e).__name__] = n
    return out


def dot(raw, path: str) -> None:
    """GLUE6: write a cudaGraph_t as a verbose DOT file (diagnostics)."""
    from cuda.bindings import runtime as rt

    try:
        _ok(rt.cudaGraphDebugDotPrint(rt.cudaGraph_t(init_value=int(raw)), path.encode(), 1)[:1] + (None,))
    except Exception as e:  # noqa: BLE001 - diagnostics only
        logger.warning("GLUE6 dot %s failed: %s", path, e)


def _ok(ret):
    err = ret[0]
    if int(err) != 0:
        raise RuntimeError(f"GLUE5 CUDA graph API error {err}")
    return ret[1] if len(ret) == 2 else ret[1:]


def num_nodes(graph: torch.cuda.CUDAGraph) -> int:
    from cuda.bindings import runtime as rt

    ret = rt.cudaGraphGetNodes(rt.cudaGraph_t(init_value=graph.raw_cuda_graph()), 0)
    _ok(ret[:2])
    return int(ret[-1])


def pdl_edges(raw) -> str:
    """Programmatic (PDL) edges / all edges of a cudaGraph_t, for the build log ("?" if the binding lacks edge data)."""
    from cuda.bindings import runtime as rt

    fn = getattr(rt, "cudaGraphGetEdges_v2", None) or rt.cudaGraphGetEdges
    g = rt.cudaGraph_t(init_value=int(raw))
    try:
        n = int(fn(g, 0)[-1])
        ret = fn(g, n)
        if int(ret[0]) != 0 or len(ret) < 5:
            return f"?/{n}"
        prog = sum(int(d.type) == int(rt.cudaGraphDependencyType.cudaGraphDependencyTypeProgrammatic) for d in ret[3])
        return f"{prog}/{n}"
    except Exception as e:  # noqa: BLE001 - diagnostics only
        return f"?({type(e).__name__})"


def child_pdl_edges(composed) -> list:
    """pdl_edges of each child-graph node's embedded clone in a Composed parent graph."""
    from cuda.bindings import runtime as rt

    out = []
    for node in composed.nodes:
        if int(_ok(rt.cudaGraphNodeGetType(node))) == int(rt.cudaGraphNodeType.cudaGraphNodeTypeGraph):
            out.append(pdl_edges(int(_ok(rt.cudaGraphChildGraphNodeGetGraph(node)))))
    return out


class Composed:
    """Parts: (kind, obj) or (kind, obj, deps). kind "graph" (torch CUDAGraph captured with keep_graph=True) or
    "event" (torch Event, a record node); deps are indices of earlier parts (default: the previous part)."""

    def __init__(self, parts, has_commit: bool = False) -> None:
        from cuda.bindings import runtime as rt

        self._rt = rt
        self.has_commit = has_commit
        g = _ok(rt.cudaGraphCreate(0))
        nodes = []
        for i, part in enumerate(parts):
            kind, obj = part[0], part[1]
            deps = part[2] if len(part) > 2 else ((i - 1,) if i else ())
            prev = [nodes[j] for j in deps]
            if kind == "graph":
                child = rt.cudaGraph_t(init_value=obj.raw_cuda_graph())
                node = _ok(rt.cudaGraphAddChildGraphNode(g, prev, len(prev), child))
            else:
                ev = rt.cudaEvent_t(init_value=obj.cuda_event)
                node = _ok(rt.cudaGraphAddEventRecordNode(g, prev, len(prev), ev))
            nodes.append(node)
        # torch's own instantiate flags (auto free on launch, node priority)
        flags = (
            rt.cudaGraphInstantiateFlags.cudaGraphInstantiateFlagAutoFreeOnLaunch
            | rt.cudaGraphInstantiateFlags.cudaGraphInstantiateFlagUseNodePriority
        )
        self._graph, self.nodes = g, nodes
        self._exec = _ok(rt.cudaGraphInstantiateWithFlags(g, int(flags)))

    def launch(self) -> None:
        rt = self._rt
        stream = rt.cudaStream_t(init_value=torch.cuda.current_stream().cuda_stream)
        err = rt.cudaGraphLaunch(self._exec, stream)[0]
        if int(err) != 0:
            raise RuntimeError(f"GLUE5 cudaGraphLaunch error {err}")


class Skip:
    """While active, QSA graph-metadata launches are counted and dropped (they run inside the composed graph)."""

    active = False
    dropped = 0

    def __enter__(self):
        Skip.active, Skip.dropped = True, 0
        return self

    def __exit__(self, *exc):
        Skip.active = False
        return False
