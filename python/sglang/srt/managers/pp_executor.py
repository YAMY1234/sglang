"""PP disagg-prefill executor mode (SGLANG_PP_EXECUTOR_MODE=1, w11).

TRT-style loop for the PP prefill server: stage 0 is the only scheduler (it
ranks the queue); stages 1..pp-1 replay its decision, and every stage launches
its forward first and does its host work while the GPU runs.

Per loop iteration (slot s = iteration mod L, or see MSPARK_PP_LAUNCH_FIRST
below), on every stage:

  results (in launch order, at the same logical point on every stage):
    stage 0 processes every in-flight result whose output is already back
    (non-blocking) and blocks only if slot s still holds an unprocessed batch
    (at most L batches in flight); the count it has processed rides in its
    decision ("done"). Stage k>0 receives the decision first and processes
    exactly through "done". When no launch is allowed (pause), every stage
    drains all in-flight results.
  pre-launch (critical path):
    1. chunk bookkeeping / pending chunk aborts / hicache events
    2. schedule: stage 0 ranks (SPF order from matches refreshed at the end
       of the previous iteration, no radix mutation) + admits; stage k>0
       adopts stage 0's order, admits on its own pool and checks the result
       against stage 0's
    3. stage k>0: receive the proxy (activation) dict metadata over the shm
       ring and post the NCCL recv on its edge's own group and stream, gated on
       the sender's forward-done event (_ProxyEdges)
    4. launch the forward; send its proxy to the next stage at once; the last
       stage copies its output dict to host on its own stream and a sender
       thread writes it, when the copy is done, to a shm ring per other stage
       (pp_shm_handoff.PPOutputFanout): outputs never share the proxy stream,
       the NCCL group or a loop position
  post-launch (overlaps the forward):
    5. ingest this iteration's new requests (stage 0: tokenizer; k>0: relay
       from k-1) and relay them on; they are ranked from the next iteration
       on, so their unpickling is off the critical path
    6. bootstrapped queue (PP consensus), transfer queue, verdicts, flush
    7. ranking-match refresh on every stage, same point, same queue: new
       arrivals' first match + the mw2 throttled refresh. All radix mutations
       of the ranking happen here, identically on every stage, so the trees
       stay mirrored and stage 0's ranking at the next iteration is a pure
       read.

MSPARK_PP_LAUNCH_FIRST=1: slot s = launches mod L. An iteration that launches
nothing no longer uses up a slot, so s holds a batch only when all L are in
flight: stage 0 never blocks on a result while a slot is free, and a runnable
batch launches before older results are back. Every stage counts the same
launches, so every stage uses the same slot for a batch.

Every cross-stage message keeps its (group, tag) channel and its per-channel
program order on sender and receiver; only the interleaving between channels
changes. Proxies use one NCCL group per edge (_ProxyEdges); outputs use the
shm fan-out, so no NCCL message needs demultiplexing.

MSPARK_PP_CE_HANDOFF (pp_ce_handoff.py) replaces _ProxyEdges: step 3 takes the
proxy as views of a receive slot that stage k-1 fills by copy engine, and
step 4 copies this stage's proxy into stage k+1's slot on its own stream.

MSPARK_PP_RESULT_ON_ARRIVAL=1 (stages k>0): a result waits only for its own
micro-batch's forward, not for the batches launched after it. The last sends
it makes take the pages and state rows copied to host before its launch
(copy_last_sends_at_launch); _send_kv re-reads them when the range moved or an
insert rebound the row since. Stage 0 keeps the full wait: it paces how far
ahead of its GPU it schedules.

Flag off: maybe_run_pp_executor_loop returns False and the stock loop runs.
Unsupported configs (not shortest-prefill-first, load scaling, prefill
delayer, dllm, attention DP, pp_size 1, no SGLANG_PP_SHM_HANDOFF) log a
warning and run the stock loop.
Desync: the replay check (strict by default, SGLANG_PP_REPLAY_STRICT) raises
with both stages' iteration counters and the first differing rid.
SGLANG_PP_EX_STATS_S (30): [pp-ex] host ms per phase per stage.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)


def _env_on(name: str) -> bool:
    return (os.environ.get(name, "0") or "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class _PhaseStats:
    """Cheap always-on host phase accounting, logged every SGLANG_PP_EX_STATS_S."""

    def __init__(self, pp_rank: int):
        self.pp_rank = pp_rank
        self.period = float(os.environ.get("SGLANG_PP_EX_STATS_S", "30") or 30)
        self.acc = {}
        self.n = 0
        self.nb = 0
        self.last = time.monotonic()
        self.t = time.perf_counter()
        self.sends = None  # last sends: [copied, re-read collision, re-read other]

    def start(self):
        self.t = time.perf_counter()

    def lap(self, name: str):
        now = time.perf_counter()
        self.acc[name] = self.acc.get(name, 0.0) + (now - self.t)
        self.t = now

    def end_iter(self, had_batch: bool):
        self.n += 1
        self.nb += int(had_batch)
        now = time.monotonic()
        if self.period > 0 and now - self.last >= self.period:
            n = max(1, self.n)
            parts = " ".join(f"{k}={1e3 * v / n:.2f}" for k, v in self.acc.items())
            if self.sends is not None:
                copied, collision, other = self.sends
                parts += f" last_send copied={copied} rebound={collision} other={other}"
            logger.info(
                "[pp-ex] pp_rank=%d iters=%d batches=%d host_ms/iter %s",
                self.pp_rank,
                self.n,
                self.nb,
                parts,
            )
            self.acc = {}
            self.n = self.nb = 0
            self.last = now


def maybe_run_pp_executor_loop(sched: "Scheduler") -> bool:
    """Called at the top of event_loop_pp_disagg_prefill (after
    init_pp_loop_state, rp/ho/trace setup). Runs the executor loop forever and
    returns True, or returns False to fall through to the stock loop."""
    if not _env_on("SGLANG_PP_EXECUTOR_MODE"):
        return False
    from sglang.srt.managers.pp_schedule_replay import PPScheduleReplay
    from sglang.srt.runtime_context import get_parallel

    reason = PPScheduleReplay._unsupported(sched)
    if reason is None and get_parallel().pp_async_batch_depth < 1:
        reason = "--pp-async-batch-depth 0 (executor mode needs >= 1 slot of slack)"
    if reason is None and sched._pp_shm_handoff is None:
        reason = "no SGLANG_PP_SHM_HANDOFF (the output return rides its shm rings)"
    if reason is not None:
        logger.warning("SGLANG_PP_EXECUTOR_MODE ignored: %s; stock PP loop", reason)
        return False
    if sched._pp_replay is not None and sched._pp_replay.replay:
        logger.warning(
            "SGLANG_PP_EXECUTOR_MODE supersedes SGLANG_PP_REPLAY_SCHEDULE "
            "(decision replay is built in, refresh runs post-launch)"
        )
    sched._pp_replay = PPScheduleReplay(
        sched, replay=True, timing=_env_on("SGLANG_PP_SCHED_TIMING"), ex=True
    )
    from sglang.srt.managers.pp_ce_handoff import maybe_install_pp_ce_handoff
    from sglang.srt.managers.pp_shm_handoff import open_output_fanout

    sched._pp_out_fanout = open_output_fanout(sched, sched._pp_shm_handoff)
    # The CE decision is the same on every PP rank (it needs one node, tp 1).
    sched._pp_ce = maybe_install_pp_ce_handoff(sched)
    sched._pp_proxy_edges = _ProxyEdges(sched) if sched._pp_ce is None else None
    logger.info(
        "PP executor mode on: pp_rank=%d loop slots=%d (pp %d + depth %d); stage 0 "
        "schedules, stages 1..%d replay; launch first, host work after",
        get_parallel().pp_rank,
        sched.pp_loop_size,
        get_parallel().pp_size,
        get_parallel().pp_async_batch_depth,
        get_parallel().pp_size - 1,
    )
    _event_loop_pp_disagg_prefill_ex(sched)
    return True


class _ProxyEdges:
    """Proxy (activation) transfer, one 2-rank NCCL group per edge k-1 -> k.

    A stage's receive from k-1 and its send to k+1 share no communicator, NCCL
    stream or CUDA stream. The receive is posted ahead on its own stream, gated
    by the sender's forward-done event (CUDA IPC, one per slot), so its kernel
    starts when the data is ready instead of spinning on SMs through this
    stage's forward. A proxy's tensors go as one NCCL group (one kernel per side).
    """

    def __init__(self, sched: "Scheduler"):
        from sglang.srt.distributed.parallel_state import get_world_group

        pg = sched.pp_group
        k, n = pg.rank_in_group, pg.world_size
        self.k, self.R = k, 2 * sched.pp_loop_size
        self.src = pg.ranks[k - 1] if k > 0 else None
        self.dst = pg.ranks[k + 1] if k < n - 1 else None
        # new_group names a group by each rank's own creation count, so every rank creates
        # every edge of every PP group in one order; device_id connects NCCL here, not in a forward.
        wg = get_world_group()
        all_pp = [None] * wg.world_size
        torch.distributed.all_gather_object(all_pp, pg.ranks, group=wg.cpu_group)
        dev = torch.device("cuda", torch.cuda.current_device())
        edges = {}
        for e in range(1, n):
            for g in sorted(set(map(tuple, all_pp))):
                h = torch.distributed.new_group(
                    [g[e - 1], g[e]], backend="nccl", device_id=dev
                )
                if list(g) == list(pg.ranks):
                    edges[e] = h
        self.recv_pg = edges.get(k)  # edge k-1 -> k
        self.send_pg = edges.get(k + 1)
        self.ev = [
            torch.cuda.Event(interprocess=True)
            for _ in range(self.R if self.dst is not None else 0)
        ]
        handles = [None] * n
        torch.distributed.all_gather_object(
            handles, [e.ipc_handle() for e in self.ev], group=pg.cpu_group
        )
        self.peer_ev = (
            [
                torch.cuda.Event.from_ipc_handle(torch.cuda.current_device(), h)
                for h in handles[k - 1]
            ]
            if k > 0
            else []
        )
        self.recv_stream = sched.device_module.Stream() if k > 0 else None

    def send(self, sched: "Scheduler", result, seq: int) -> None:
        from sglang.srt.distributed.parallel_state import P2PWork, _split_tensor_dict

        d = result.pp_hidden_states_proxy_tensors.tensors
        d["__msg_type__"] = "proxy"
        self.ev[seq % self.R].record(sched.forward_stream)  # before the metadata leaves
        meta, tensors = _split_tensor_dict(d)
        work = sched.pp_group.send_object(
            meta, dst=sched.pp_group.rank_in_group + 1, async_send=True
        )
        tensors = [t for t in tensors if t.numel()]
        with sched.pp_comm_stream_ctx:
            sched.device_module.current_stream().wait_event(sched.launch_event)
            ops = [
                torch.distributed.P2POp(
                    torch.distributed.isend, t, self.dst, group=self.send_pg
                )
                for t in tensors
            ]
            reqs = torch.distributed.batch_isend_irecv(ops) if ops else []
        sched.send_proxy_work = list(work or []) + [P2PWork(r, tensors) for r in reqs]
        sched.send_proxy_requires_forward_fence = result.can_run_cuda_graph

    def recv(self, sched: "Scheduler", seq: int):
        from sglang.srt.distributed.parallel_state import TensorMetadata
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

        meta = sched.pp_group.recv_object(src=sched.pp_group.rank_in_group - 1)
        d, ops = {}, []
        with sched.device_module.stream(self.recv_stream):
            self.recv_stream.wait_event(self.peer_ev[seq % self.R])
            for key, v in meta:
                if isinstance(v, TensorMetadata):
                    d[key] = t = torch.empty(v.size, dtype=v.dtype, device=v.device)
                    if t.numel():
                        ops.append(
                            torch.distributed.P2POp(
                                torch.distributed.irecv, t, self.src, group=self.recv_pg
                            )
                        )
                else:
                    d[key] = v
            for w in torch.distributed.batch_isend_irecv(ops) if ops else []:
                w.wait()
            done = sched.device_module.Event()
            done.record(self.recv_stream)
        sched.pp_proxy_recv_event = done
        return PPProxyTensors(d)


class _InFlight:
    __slots__ = ("seq", "slot", "host", "copy_done", "kv_copies")

    def __init__(self, seq: int, slot: int, host, copy_done, kv_copies=()):
        self.seq = seq
        self.slot = slot
        self.host = host  # last stage: its own output dict on host (None: no dict)
        self.copy_done = copy_done
        self.kv_copies = kv_copies  # (req, launch copy of its last send)


def _ex_has_output(batch) -> bool:
    from sglang.srt.managers.scheduler_pp_mixin import _pp_can_skip_output_comm

    return not batch.forward_mode.is_prebuilt() and not _pp_can_skip_output_comm(batch)


def _ex_output_to_host(self: "Scheduler", stream, ready_event, tensors: dict):
    """Last stage: copy the output dict to host on the fan-out stream, behind the
    forward (and its row copies)."""
    host = {}
    with self.device_module.stream(stream):
        stream.wait_event(ready_event)
        for k, v in tensors.items():
            if torch.is_tensor(v) and not v.is_cpu:
                v.record_stream(stream)
                host[k] = v.to("cpu", non_blocking=True)
            else:
                host[k] = v
        copy_done = self.device_module.Event()
        copy_done.record(stream)
    host["__msg_type__"] = "output"
    return host, copy_done


def _ex_process_one(
    self: "Scheduler", e: _InFlight, fo, is_last: bool, on_arrival: bool = False
) -> None:
    """Prepare and process the result of the oldest in-flight micro-batch."""
    from sglang.srt.managers.utils import pp_output_rows_to_lists
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

    s = e.slot
    target = self.mbs[s]
    md = self.mb_metadata[s]
    if is_last:
        host = e.host
        if host is not None:
            pp_output_rows_to_lists(host, e.copy_done)
            e.copy_done.synchronize()
    else:
        host = fo.recv(e.seq)
    if host is None:
        _, batch_result, d2h_event = self._pp_make_skip_output_result(target, md)
        if on_arrival:
            # Reading the device placeholder would drain the schedule stream.
            batch_result.next_token_ids = torch.zeros(
                len(target.reqs), dtype=torch.int64
            )
    else:
        with self.copy_stream_ctx:
            if on_arrival:
                # This micro-batch's forward waited for its launch-time work on
                # the schedule stream; later launches' work is not needed here.
                self.copy_stream.wait_event(md.forward_done)
            else:
                self.copy_stream.wait_stream(self.schedule_stream)
            outputs = PPProxyTensors(
                {
                    k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v
                    for k, v in host.items()
                }
            )
            batch_result = self._pp_prep_batch_result(target, md, outputs)
            d2h_event = self._pp_result_done_event(md)
            if (
                batch_result.logits_output is not None
                and batch_result.logits_output.sampling_mask_output is not None
            ):
                batch_result.copy_done = d2h_event
                batch_result.copy_to_cpu(
                    return_logprob=target.return_logprob,
                    return_hidden_states=False,
                )
        if on_arrival:
            batch_result.next_token_ids = host["next_token_ids"]
    d2h_event.synchronize()
    # Only this result may use the copies made at its launch, sent or not.
    for req, copy in e.kv_copies:
        req.kv_launch_copy = copy
    self._pp_process_batch_result(target, batch_result)
    for req, _ in e.kv_copies:
        req.kv_launch_copy = None
    self.last_mbs[s] = target
    self.mbs[s] = None


_PRE_SUB_CALLS = (
    ("self", "process_pending_chunked_abort", "p_abort"),
    ("self", "process_prefill_chunk", "p_chunk"),
    ("self", "checkpoint_disagg_prefill", "p_ckpt"),
    ("self", "check_bootstrap", "p_boot"),
    ("self", "send_kv", "x_send_kv"),
    ("self", "_process_hicache_events", "p_hce"),
    ("tree_cache", "check_hicache_events", "p_hce_tree"),
    ("self", "_process_storage_prefetch_retries", "p_spr"),
    ("self", "_pp_process_batch_result", "c_prc"),
    ("self", "maybe_send_cached_prefix", "l_early"),
    ("self", "get_new_batch_prefill", "s_sched"),
    ("tree_cache", "_bound_async_work", "h_bound"),
    ("tree_cache", "flush_pending_backups", "h_flush"),
    ("tree_cache", "_sync_hicache_ready_counts", "h_counts"),
    ("tree_cache", "_pp_sync", "h_ppsync"),
    ("tree_cache", "writing_check", "h_wcheck"),
    ("tree_cache", "loading_check", "h_lcheck"),
    ("tree_cache", "_drain_storage_control_queues_impl", "h_drain"),
)


def _install_pre_subs(sched, tr) -> None:
    """Time each listed host call (instance-level wrapper) into the trace S line."""
    if tr is None or not _env_on("SGLANG_PP_TRACE_PRE_SUBS"):
        return
    import time as _time

    def wrap(obj, name, key):
        fn = getattr(obj, name, None)
        if fn is None:
            return

        def timed(*args, **kwargs):
            t = _time.monotonic_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                tr.sub(key, _time.monotonic_ns() - t)

        setattr(obj, name, timed)

    for owner, name, key in _PRE_SUB_CALLS:
        obj = sched if owner == "self" else getattr(sched, owner, None)
        if obj is not None:
            wrap(obj, name, key)
    logger.info("SGLANG_PP_TRACE_PRE_SUBS: timing %d host calls", len(_PRE_SUB_CALLS))


def _event_loop_pp_disagg_prefill_ex(self: "Scheduler") -> None:
    from collections import deque

    from sglang.srt.managers.scheduler_components.state_check import CheckPhase
    from sglang.srt.runtime_context import get_parallel

    pp = get_parallel()
    is_first = self.pp_group.is_first_rank
    is_last = self.pp_group.is_last_rank
    rp = self._pp_replay
    tr = self._pp_trace
    fo = self._pp_out_fanout
    pe = self._pp_proxy_edges
    ce = self._pp_ce
    from sglang.srt.managers.pp_ce_handoff import make_proxy_dump

    dump = make_proxy_dump(pp.pp_rank)
    out_stream = self.device_module.Stream() if is_last else None
    st = _PhaseStats(pp.pp_rank)
    L = self.pp_loop_size
    inflight = deque()  # _InFlight, launch order
    n_launched = n_done = 0
    launch_first = _env_on("MSPARK_PP_LAUNCH_FIRST")
    if launch_first:
        logger.info("MSPARK_PP_LAUNCH_FIRST: slot = launches mod %d", L)
    on_arrival = _env_on("MSPARK_PP_RESULT_ON_ARRIVAL") and not is_first
    if on_arrival:
        from sglang.srt.disaggregation.prefill import launch_copy_counts

        st.sends = launch_copy_counts
        logger.info("MSPARK_PP_RESULT_ON_ARRIVAL: results wait for their own forward")
    _install_pre_subs(self, tr)

    while True:
        server_is_idle = True
        for it in range(L):
            mb_id = n_launched % L if launch_first else it
            if tr is not None:
                tr.begin(mb_id)
            st.start()
            self.increment_scheduler_iterations()
            fo.check()

            # ---------------- results ----------------
            may_launch = self.pause_state.may_launch()
            upto = None  # process through this count (None: as on stage 0)
            if not may_launch:
                upto = n_done + len(inflight)
            elif not is_first:
                upto = rp.recv_early(self)["done"]
            if tr is not None:
                tr.mark("xch")
                tr.mark("snd")
            if upto is None:
                while inflight and fo.ready():
                    _ex_process_one(self, inflight.popleft(), fo, is_last)
                    n_done += 1
                while self.mbs[mb_id] is not None:
                    _ex_process_one(self, inflight.popleft(), fo, is_last)
                    n_done += 1
                rp.done = n_done
            else:
                while n_done < upto:
                    _ex_process_one(self, inflight.popleft(), fo, is_last, on_arrival)
                    n_done += 1
                if may_launch and self.mbs[mb_id] is not None:
                    raise RuntimeError(
                        f"PP executor: pp_rank {pp.pp_rank} slot {mb_id} still holds an "
                        f"unprocessed batch after processing through stage 0's done={upto}"
                    )
            if tr is not None:
                tr.mark("d2h")
                tr.mark("prc")
            st.lap("results")
            self.running_batch = self.running_mbs[mb_id]
            self.last_batch = self.last_mbs[mb_id]

            # ---------------- pre-launch ----------------
            self.process_pending_chunked_abort()
            self.process_prefill_chunk(
                last_batch=self.last_batch, running_batch=self.running_batch
            )
            self._process_hicache_events()
            if tr is not None:
                tr.mark("pre")
            st.lap("pre")

            batch = None
            if may_launch:
                plan = self.get_new_batch_prefill(self.running_batch)
                batch = plan.batch_to_run
                self.running_batch = plan.running_batch
                batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)
            self.mbs[mb_id] = batch
            self.running_mbs[mb_id] = self.running_batch
            cur_batch = batch
            self.cur_batch_for_debug = cur_batch
            if tr is not None:
                tr.mark("sch")
                tr.set_batch(batch)
            st.lap("sched")

            pp_proxy_tensors = None
            if cur_batch:
                server_is_idle = False
                if not is_first:
                    if ce is not None:
                        pp_proxy_tensors = ce.recv(self)
                    else:
                        pp_proxy_tensors = pe.recv(self, n_launched + 1)
                    if dump is not None:
                        dump(self, pp_proxy_tensors)
            if tr is not None:
                tr.mark("prx")
            st.lap("recv_proxy")
            self._pp_commit_proxy_send_work()
            if tr is not None:
                tr.mark("xo")
            if cur_batch:
                if self.enable_staging:
                    self.maybe_prefetch_staging_for_batch(cur_batch)
                kv_copies = (
                    self.copy_last_sends_at_launch(cur_batch) if on_arrival else ()
                )
                result, self.launch_event = self._pp_launch_batch(
                    mb_id,
                    cur_batch,
                    pp_proxy_tensors,
                    self.mb_metadata,
                    self.last_rank_comm_queue,
                )
                n_launched += 1
                if ce is not None and pp_proxy_tensors is not None:
                    ce.consumed(self)  # before this stage's own send may wait
                host = copy_done = None
                if is_last:
                    ready_event, outputs = self.last_rank_comm_queue.popleft()
                    copy_done = ready_event
                    if _ex_has_output(cur_batch):
                        host, copy_done = _ex_output_to_host(
                            self, out_stream, ready_event, outputs.tensors
                        )
                    fo.push(n_launched, copy_done, None if host is None else dict(host))
                elif ce is not None:
                    ce.send(self, result)
                else:
                    pe.send(self, result, n_launched)
                inflight.append(
                    _InFlight(n_launched, mb_id, host, copy_done, kv_copies)
                )
            if tr is not None:
                tr.mark("lau")
            st.lap("launch")

            # ---------------- post-launch (overlaps the forward) ----------------
            self._pp_mark_capacity_digest()
            recv_reqs = self._pp_ingest_requests()
            self._pp_check_capacity_digest()
            if not is_last:
                self._pp_commit_comm_work(self.send_req_work)
                self.send_req_work = self._pp_send_reqs_to_next_stage(recv_reqs)
                self._pp_send_capacity_digest()
            if tr is not None:
                tr.mark("ing")
            st.lap("ingest")

            self.process_bootstrapped_queue()
            st.lap("boot")
            self.process_disagg_prefill_transfer_queue()
            if tr is not None:
                tr.mark("tq")
            st.lap("transfer_q")

            self._pp_answer_verdict_requests()
            self._pp_finish_flush()
            # Ranking-match refresh (budgeted; + first match of new arrivals),
            # same point and queue on every stage.
            rp.end_of_iteration(self)
            st.lap("refresh")

            if cur_batch:
                self._pp_apply_war_barrier()
            self.running_batch.batch_is_full = False
            self.invariant_checker.run(CheckPhase.BUSY, cur_batch)
            if tr is not None:
                tr.end()
            st.lap("tail")
            st.end_iter(cur_batch is not None)

        if server_is_idle:
            self._sched_idled = True
            if len(self.disagg_prefill_transfer_queue) == 0:
                self.on_idle()
