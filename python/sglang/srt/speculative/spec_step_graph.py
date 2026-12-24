"""One CUDA graph per TEP decode step (SGLANG_Q38_SPEC_STEP_GRAPH, STAIL stage 2).

Today a decode call is drafts 2-3 -> verify prep -> verify -> post-verify -> extend prep -> draft
extend (draft 1 of the next round): six graph launches with ~23 eager launches between them. Here
the whole call is one stream capture of today's code: every sub-graph it replays (draft, target
verify, metadata glue, post-verify and commit, draft extend) becomes a child graph node of the
step graph, and the eager glue between them becomes ordinary nodes. Nothing is re-captured and
no runner changes how it computes; the step graph is today's launch sequence, launched once.

Per step the host keeps: the eligibility and key check, the injected acceptance length draw (the
same generator stream, one draw per step), one load of the scheduler's per-step tensors into the
graph's own buffers, the launch, and after it the publish of the new lengths (it moves from
mid-call to the end of the call), the step2 note and the post-verify graphs' slot parity.

Today's path runs a step whose tensors differ from the capture's in shape, set, or host fields,
or whose staged draft inputs come from another post-verify slot. A capture that meets a
sub-graph without its template, a host sync, a host-to-device copy or host callback among the
step's own nodes, or a round that did not replay its post-verify graph refuses the key: today's
path runs that step and every later step of the key. The parity is the post-verify slot index,
which alternates every round; each parity has its own pool, so a step's outputs stay intact
while the host reads them during the next step."""

from __future__ import annotations

import copy
import logging
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Callable, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ENABLED = envs.SGLANG_Q38_SPEC_STEP_GRAPH.get()
# eager runs of a key before its capture: the post-verify graphs (2 * 2 warm-ups, then a
# capture per slot) and the metadata glue graphs must exist before a step graph embeds them
WARMUP_RUNS = 8
_LOG_EVERY = 4096


def new_cuda_graph(**kwargs) -> torch.cuda.CUDAGraph:
    """A CUDA graph a step graph can embed: with the switch on its template is kept."""
    if ENABLED:
        kwargs["keep_graph"] = True
    return torch.cuda.CUDAGraph(**kwargs)


class NotEmbeddable(RuntimeError):
    pass


def _rt():
    from cuda.bindings import runtime

    return runtime


def _ok(result):
    rt = _rt()
    err, *outs = result if isinstance(result, tuple) else (result,)
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA runtime: {err}")
    return outs


def embed(graph: torch.cuda.CUDAGraph) -> None:
    """Add ``graph`` as a child graph node at the current capture position of the current
    stream: what its replay would run, in stream order, inside the graph being captured."""
    rt = _rt()
    try:
        child = graph.raw_cuda_graph()
    except RuntimeError as e:
        raise NotEmbeddable(f"a sub-graph captured without its template ({e})") from e
    stream = rt.cudaStream_t(torch.cuda.current_stream().cuda_stream)
    info = _ok(rt.cudaStreamGetCaptureInfo(stream))
    # CUDA 12: (status, id, graph, deps, n); CUDA 13 adds the edge data before n
    status, parent, deps, num = info[0], info[2], info[3], info[-1]
    if status != rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive:
        raise NotEmbeddable(f"capture status {status}")
    node = _ok(
        rt.cudaGraphAddChildGraphNode(parent, list(deps)[:num], num, rt.cudaGraph_t(child))
    )[0]
    flag = rt.cudaStreamUpdateCaptureDependenciesFlags.cudaStreamSetCaptureDependencies
    try:
        _ok(rt.cudaStreamUpdateCaptureDependencies(stream, [node], 1, flag))
    except TypeError:
        _ok(rt.cudaStreamUpdateCaptureDependencies(stream, [node], None, 1, flag))


@contextmanager
def embedding_replays():
    """Inside a step capture, a sub-graph's replay() adds it as a child node instead."""
    original = torch.cuda.CUDAGraph.replay

    def replay(self):
        if torch.cuda.is_current_stream_capturing():
            embed(self)
        else:
            original(self)

    torch.cuda.CUDAGraph.replay = replay
    try:
        yield
    finally:
        torch.cuda.CUDAGraph.replay = original


def host_reads(graph: torch.cuda.CUDAGraph, allowed: frozenset) -> list:
    """The step graph's own nodes that read host memory at replay (host-to-device copies from
    sources other than ``allowed``, host callbacks); child graphs are today's replays."""
    rt = _rt()
    raw = rt.cudaGraph_t(graph.raw_cuda_graph())
    num = _ok(rt.cudaGraphGetNodes(raw, 0))[-1]
    nodes = _ok(rt.cudaGraphGetNodes(raw, num))[0] if num else []
    found = []
    for node in nodes:
        kind = _ok(rt.cudaGraphNodeGetType(node))[0]
        if kind == rt.cudaGraphNodeType.cudaGraphNodeTypeHost:
            found.append("host callback")
        elif kind == rt.cudaGraphNodeType.cudaGraphNodeTypeMemcpy:
            params = _ok(rt.cudaGraphMemcpyNodeGetParams(node))[0]
            src = int(params.srcPtr.ptr)
            if src in allowed:
                continue
            if params.kind == rt.cudaMemcpyKind.cudaMemcpyHostToDevice:
                found.append(f"host-to-device copy from {src:#x}")
            elif params.kind == rt.cudaMemcpyKind.cudaMemcpyDefault:
                attrs = _ok(rt.cudaPointerGetAttributes(src))[0]
                if attrs.type in (
                    rt.cudaMemoryType.cudaMemoryTypeHost,
                    rt.cudaMemoryType.cudaMemoryTypeUnregistered,
                ):
                    found.append(f"host copy from {src:#x}")
    return found


# ---- per-step inputs ----

_PRIMITIVES = (bool, int, float, str, type(None))
# larger tensors (tables that live across steps) are read where they are: same pointer or no replay
_STAGE_MAX_BYTES = 4 << 20


def batch_inputs(batch) -> tuple[dict, tuple]:
    """The step's per-step device tensors (every CUDA tensor field of the batch, its draft
    input and its sampling info) and the host fields that must equal the capture's."""
    owners = (
        ("batch", batch),
        ("spec_info", batch.spec_info),
        ("sampling_info", batch.sampling_info),
    )
    tensors, host = {}, []
    for name, owner in owners:
        for attr, value in vars(owner).items():
            if isinstance(value, torch.Tensor):
                if value.is_cuda:
                    tensors[(name, attr)] = value
            elif name != "batch" and isinstance(value, _PRIMITIVES):
                host.append((name, attr, value))
    host.append(("batch", "forward_mode", int(batch.forward_mode)))
    return tensors, tuple(host)


def _staged(t: torch.Tensor) -> bool:
    return t.numel() * t.element_size() <= _STAGE_MAX_BYTES


def _layout(tensors: dict) -> tuple:
    return tuple(
        (k, t.shape, t.stride(), t.dtype, t.device, None if _staged(t) else t.data_ptr())
        for k, t in sorted(tensors.items())
    )


def _owner(batch, name):
    return batch if name == "batch" else getattr(batch, name)


@contextmanager
def _rebound(batch, staged: dict):
    """The batch fields point at the graph's own buffers while today's code is captured.
    The owners are taken once: today's code rebinds batch.spec_info to the verify input."""
    owners = {k: _owner(batch, k[0]) for k in staged}
    originals = {k: getattr(owners[k], k[1]) for k in staged}
    for k, buf in staged.items():
        setattr(owners[k], k[1], buf)
    try:
        yield
    finally:
        for k, value in originals.items():
            setattr(owners[k], k[1], value)


def _load(slot, tensors: dict) -> None:
    groups: dict = {}
    for k, src in tensors.items():
        if k not in slot.staged:
            continue
        dsts, srcs = groups.setdefault(src.dtype, ([], []))
        dsts.append(slot.staged[k])
        srcs.append(src)
    for dsts, srcs in groups.values():
        torch._foreach_copy_(dsts, srcs, non_blocking=True)


class SpecStepGraphs:
    """The step graphs of one EAGLE worker: per key two parities (own pools; the parity is the
    post-verify slot index, which alternates every round), each a captured decode call."""

    def __init__(self, *, post_verify_graphs, sim_max_len: int):
        from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN

        self._pv = post_verify_graphs
        self._sim = SIMULATE_ACC_LEN > 0
        self._sim_max_len = sim_max_len
        self._keys: dict[tuple, SimpleNamespace] = {}
        self._pools = None
        self.replays = 0
        self.fallbacks: dict[str, int] = {}
        self._noted: set = set()

    # -- worker entry --
    def run(self, worker, batch, on_publish, grammar_barrier, pp_proxy_tensors):
        """The decode call's result, or None when the step graphs do not take this batch (today's
        path then runs it as before)."""
        why = self._ineligible(worker, batch)
        if why is not None:
            self._fallback(why)
            return None
        step2 = worker._step2
        staged_draft = None if step2 is None else step2.count_draft(batch)
        # the post-verify slot after the last round's: a round's outputs (and the lengths the
        # next round takes from them) are never the ones the next round overwrites
        parity = self._pv.next_turn()

        def today():
            with self._pv.forced_turn(parity):
                return worker._forward_decode(
                    batch,
                    on_publish,
                    grammar_barrier,
                    pp_proxy_tensors,
                    step2_staged=staged_draft,
                )

        key = self._key(worker, batch, staged_draft)
        state = self._keys.setdefault(
            key, SimpleNamespace(runs=0, slots=[None, None], refused=None)
        )
        if state.refused is not None:
            self._fallback("refused")
            return today()
        tensors, host = batch_inputs(batch)
        slot = state.slots[parity]
        # a commit an eager round left pending joins on the stream first: a capture cannot wait
        # on an event recorded before it, and the step's verify reads what the commit writes
        self._pv.join()
        if slot is None:
            if state.runs < WARMUP_RUNS:
                state.runs += 1
                self._fallback("warmup")
                return today()
            slot = self._capture(worker, batch, key, parity, tensors, host, staged_draft)
            if slot is None:
                state.refused = True
                return today()
            state.slots[parity] = slot
            # the capture recorded without executing: this step runs as the first replay
            slot.graph.replay()
            return self._finish(worker, batch, slot, on_publish, tensors)
        if _layout(tensors) != slot.layout or host != slot.host:
            self._fallback("inputs")
            return today()
        if staged_draft is not slot.staged_draft:
            # the draft graph reads the staging of the post-verify slot the capture saw
            self._fallback("staged_draft")
            return today()
        self._draw(slot)
        _load(slot, tensors)
        return self._replay(worker, batch, slot, tensors, on_publish)

    # -- eligibility and key --
    @staticmethod
    def _ineligible(worker, batch) -> Optional[str]:
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.speculative.eagle_info import EagleDraftInput

        info = batch.sampling_info
        if not batch.forward_mode.is_decode() or batch.is_extend_in_batch:
            return "mode"
        if not isinstance(batch.spec_info, EagleDraftInput):
            return "draft_input"
        if worker.speculative_num_steps == 0 or worker.topk != 1:
            return "steps"
        if get_parallel().pp_size > 1:
            return "pp"
        if (
            batch.has_grammar
            or batch.return_logprob
            or batch.hisparse_coordinator is not None
            or any(x is not None for x in batch.multimodal_inputs or ())
        ):
            return "request_features"
        if (
            info.acc_additive_penalties is not None
            or info.acc_scaling_penalties is not None
            or info.logit_bias is not None
            or info.sampling_seed is not None
            or info.need_min_p_sampling
            or info.has_custom_logit_processor
            or info.has_watermark_candidates
        ):
            return "sampling"
        if not info.is_all_greedy and not _race_samples(worker, batch):
            # a sub-graph's torch RNG (the dense verify sampler) advances only through its own
            # replay(); embedded, it would draw the same numbers every step
            return "rng_sampling"
        if worker._rs_d1_published is not None or (
            worker._step2 is not None and worker._step2.check is not None
        ):
            return "perfll_mode"
        return None

    def _key(self, worker, batch, staged_draft) -> tuple:
        from sglang.srt.speculative.eagle_utils import compact_verify_max_top_k

        info = batch.sampling_info
        return (
            len(batch.seq_lens),
            bool(info.is_all_greedy),
            bool(info.need_top_k_sampling),
            bool(info.need_top_p_sampling),
            compact_verify_max_top_k(batch),
            self._sim,
            batch.mamba_track_indices is not None,
            staged_draft is not None,
            worker.speculative_num_steps,
            worker.speculative_num_draft_tokens,
        )

    # -- capture --
    def _capture(self, worker, batch, key, parity, tensors, host, staged_draft):
        from sglang.srt.distributed.parallel_state import graph_capture

        if self._pools is None:
            self._pools = [torch.cuda.graph_pool_handle() for _ in range(2)]
        slot = SimpleNamespace(
            staged={k: t.clone() for k, t in tensors.items() if _staged(t)},
            layout=_layout(tensors),
            host=host,
            sim_host=None,
            sim_dev=None,
            sim_done=None,
            graph=None,
            result=None,
            published=[],
            written=(),
            pv=None,
            staged_draft=staged_draft,
            parity=parity,
            logged=False,
        )
        if self._sim:
            slot.sim_host = torch.zeros((1,), dtype=torch.int64, pin_memory=True)
            slot.sim_dev = torch.zeros((1,), dtype=torch.int64, device=batch.device)
        restore = self._host_state(worker)
        self._draw(slot)
        versions = {k: t._version for k, t in slot.staged.items()}
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        pv_capture = SimpleNamespace(turn=parity, sim=slot.sim_dev, used=[])
        try:
            with (
                _rebound(batch, slot.staged),
                graph_capture(stream=torch.cuda.current_stream()) as ctx,
                torch.cuda.graph(
                    graph,
                    pool=self._pools[parity],
                    stream=ctx.stream,
                    capture_error_mode="thread_local",
                ),
                embedding_replays(),
                self._pv.step_capture(pv_capture),
            ):
                if slot.sim_dev is not None:
                    slot.sim_dev.copy_(slot.sim_host, non_blocking=True)
                result = worker._forward_decode(
                    batch,
                    lambda *a, **kw: slot.published.append((a, kw)),
                    None,
                    None,
                    step2_staged=staged_draft,
                )
                # the mamba commit's side branch rejoins inside the step
                self._pv.join()
            if len(pv_capture.used) != 1:
                raise NotEmbeddable(
                    f"{len(pv_capture.used)} post-verify graph replays in the step"
                )
            allowed = frozenset(
                () if slot.sim_host is None else (slot.sim_host.data_ptr(),)
            )
            reads = host_reads(graph, allowed)
            if reads:
                raise NotEmbeddable("reads host memory: " + ", ".join(reads[:4]))
            graph.instantiate()
        except Exception as e:  # today's path runs this step and the key from now on
            restore()
            logger.warning(
                "SPEC_STEP_GRAPH_REFUSED key=%s parity=%d: %s", key, parity, e
            )
            return None
        slot.graph, slot.result, slot.pv = graph, result, pv_capture.used[0]
        # fields today's code writes in place: the scheduler reads its own tensors after the call
        slot.written = tuple(
            k for k, t in slot.staged.items() if t._version != versions[k]
        )
        logger.info(
            "SPEC_STEP_GRAPH_CAPTURED key=%s parity=%d inputs=%d written=%s",
            key,
            parity,
            len(slot.staged),
            [f"{a}.{b}" for a, b in slot.written],
        )
        return slot

    def _host_state(self, worker) -> Callable[[], None]:
        """Undo the host state a capture that fails part way may leave behind."""
        rng = self._pv.sim_rng
        rng_state = rng.get_state() if self._sim else None
        pv_state = self._pv.host_state()
        runners = _graph_runners(worker)

        def restore():
            if rng_state is not None:
                rng.set_state(rng_state)
            self._pv.restore_host_state(pv_state)
            _forget_staged_loads(runners)
            worker.draft_worker.step2_staged = None

        return restore

    # -- replay --
    def _draw(self, slot) -> None:
        if slot.sim_host is None:
            return
        done = slot.sim_done
        if done is not None and not done.query():
            done.synchronize()
        slot.sim_host.numpy()[0] = self._pv.draw_sim_value(self._sim_max_len)

    def _replay(self, worker, batch, slot, tensors, on_publish):
        slot.graph.replay()
        step2 = worker._step2
        if step2 is not None:
            step2.note_extend(
                batch,
                next_draft=slot.pv.slot.next_draft,
                new_seq_lens=slot.result.new_seq_lens,
            )
        self._pv.after_step_replay(slot.pv)
        return self._finish(worker, batch, slot, on_publish, tensors)

    def _finish(self, worker, batch, slot, on_publish, tensors):
        if slot.sim_host is not None:
            if slot.sim_done is None:
                slot.sim_done = torch.cuda.Event()
            slot.sim_done.record()
        for k in slot.written:
            tensors[k].copy_(slot.staged[k], non_blocking=True)
        _forget_staged_loads(_graph_runners(worker))
        if on_publish is not None:
            for args, kwargs in slot.published:
                on_publish(*args, **kwargs)
        self.replays += 1
        if not slot.logged:
            slot.logged = True
            logger.info(
                "SPEC_STEP_GRAPH_ENGAGED bs=%d sim=%d staged=%d parity=%d",
                len(batch.seq_lens),
                int(self._sim),
                int(slot.staged_draft is not None),
                slot.parity,
            )
        self._maybe_log()
        # the scheduler may annotate what it gets; the captured objects stay as captured
        result = copy.copy(slot.result)
        if result.extra_keep_alive_refs is not None:
            result.extra_keep_alive_refs = list(result.extra_keep_alive_refs)
        if result.next_draft_input is not None:
            result.next_draft_input = copy.copy(result.next_draft_input)
        if result.logits_output is not None:
            result.logits_output = copy.copy(result.logits_output)
        return result

    def _fallback(self, why: str) -> None:
        self.fallbacks[why] = self.fallbacks.get(why, 0) + 1
        if why not in self._noted and why not in ("warmup", "mode"):
            self._noted.add(why)
            logger.info("SPEC_STEP_GRAPH_FALLBACK reason=%s (first)", why)
        self._maybe_log()

    def _maybe_log(self) -> None:
        total = self.replays + sum(self.fallbacks.values())
        if total % _LOG_EVERY == 0:
            logger.info(
                "SPEC_STEP_GRAPH: %d replays; today's path: %s",
                self.replays,
                ", ".join(f"{k} {v}" for k, v in sorted(self.fallbacks.items())),
            )


def _race_samples(worker, batch) -> bool:
    """Whether the verify samples through the vocabulary-shard race (its seed is a device
    counter, no torch RNG): every request top_k <= 20 on the GB300 TEP verify."""
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative import eagle_utils
    from sglang.srt.speculative.sharded_topk_race import race_ready

    max_top_k = eagle_utils.compact_verify_max_top_k(batch)
    return (
        eagle_utils._SHARDED_VERIFY
        and max_top_k is not None
        and max_top_k <= 20
        and eagle_utils._race_sampling_on()
        and race_ready(
            len(batch.seq_lens) * worker.speculative_num_draft_tokens,
            get_parallel().tp_group.world_size,
        )
    )


def _graph_runners(worker) -> tuple:
    draft = worker.draft_worker
    return (
        worker.target_worker.model_runner.decode_cuda_graph_runner,
        draft.cuda_graph_runner,
        draft.cuda_graph_runner_for_draft_extend,
    )


def _forget_staged_loads(runners) -> None:
    """A runner's record of the inputs it last loaded describes a call the step graph did not
    run in python; its next eager call loads in full."""
    for runner in runners:
        if runner is None:
            continue
        for attr in ("_staged_inputs", "_prefilled_inputs"):
            if hasattr(runner, attr):
                setattr(runner, attr, None)
