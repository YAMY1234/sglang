"""PP disagg-prefill executor mode (SGLANG_PP_EXECUTOR_MODE=1, w11).

TRT-style loop for the PP prefill server: stage 0 is the only scheduler (it
ranks the queue); stages 1..pp-1 replay its decision, and every stage launches
its forward first and does its host work while the GPU runs.

Per micro-batch slot, on every stage:

  pre-launch (critical path):
    1. chunk bookkeeping / pending chunk aborts / hicache events (as before)
    2. schedule: stage 0 ranks (SPF order from matches refreshed at the end
       of the previous iteration, no radix mutation) + admits; stage k>0
       receives stage 0's decision (perm + admitted (rid, prefix_len,
       extend_end) + seq), forwards it at once, adopts the order without any
       ranking match, admits on its own pool (its own KV slots) and checks the
       result against stage 0's
    3. stage k>0: receive the proxy (activation) dict metadata, post the NCCL
       recv
    4. launch the forward
  post-launch (overlaps the forward):
    5. send the proxy to the next stage (the decision went at step 2)
    6. ingest this iteration's new requests (stage 0: tokenizer; k>0: relay
       from k-1) and relay them on; they are ranked from the next iteration
       on, so their unpickling is off the critical path
    7. bootstrapped queue (PP consensus), output exchange, result processing,
       transfer queue, verdicts, flush
    8. ranking-match refresh on every stage, same point, same queue: new
       arrivals' first match + the mw2 throttled refresh. All radix mutations
       of the ranking happen here, identically on every stage, so the trees
       stay mirrored and stage 0's ranking at the next iteration is a pure
       read.

Every cross-stage message keeps its (group, tag) channel and its per-channel
program order on sender and receiver; only the interleaving between channels
changes. Tensor dicts stay typed (proxy/output) and are demultiplexed by
_pp_recv_typed_dict, which posts NCCL recvs in the sender's order.

SGLANG_PP_CE_HANDOFF (pp_ce_handoff.py): step 3 takes the proxy as views of
a receive slot that stage k-1 fills by copy engine, and step 5 moves to right
after the launch (stage k copies into stage k+1's slot on its own stream).

Flag off: maybe_run_pp_executor_loop returns False and the stock loop runs.
Unsupported configs (not shortest-prefill-first, load scaling, prefill
delayer, dllm, attention DP, pp_size 1) log a warning and run the stock loop.
Desync: the replay check (strict by default, SGLANG_PP_REPLAY_STRICT) raises
with both stages' iteration counters and the first differing rid.
SGLANG_PP_EX_STATS_S (30): [pp-ex] host ms per phase per stage.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING, Optional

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

    sched._pp_ce = maybe_install_pp_ce_handoff(sched)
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


def _ex_exchange(self: "Scheduler", s: int, next_first_rank_mb_id: int, tr, st):
    """Output ring for slot s, at the start of the iteration that reuses it.

    Every rank receives the outputs of the micro-batch in slot s (launched L
    iterations ago) from the previous rank and, if it is not the last rank,
    relays the same dict at once (same iteration), so rank k+1's iteration i
    needs only rank k's iteration i. The last rank sends its own outputs for
    slot (i + pp) % L (= micro-batch i - depth) to rank 0, which receives them
    at its iteration i + pp, as in the stock loop. The result is then
    processed (_ex_process) before this iteration's schedule, at the same
    logical point on every stage. This only enqueues; the caller queues the
    previous proxy send behind the output recv before waiting on it.
    """
    from sglang.srt.managers.scheduler_pp_mixin import _pp_can_skip_output_comm
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

    target = self.mbs[s]
    is_last = self.pp_group.is_last_rank
    # Commit (lazily under lz) the previous iteration's output send works.
    self._pp_commit_comm_work(work=self.send_output_work)
    send_work = []
    next_pp_outputs = None
    batch_result = None
    d2h_event = None
    if target is not None and not target.forward_mode.is_prebuilt():
        if _pp_can_skip_output_comm(target):
            next_pp_outputs, batch_result, d2h_event = (
                self._pp_make_skip_output_result(target, self.mb_metadata[s])
            )
        else:
            tensor_dict, output_recv_event = self._pp_recv_dict_from_prev_stage()
            next_pp_outputs = PPProxyTensors(tensor_dict)
            if not is_last:
                send_work += self._pp_send_dict_to_next_stage(
                    next_pp_outputs.tensors, async_send=True, msg_type="output"
                )
            with self.copy_stream_ctx:
                self.copy_stream.wait_stream(self.schedule_stream)
                if output_recv_event is not None:
                    self.copy_stream.wait_event(output_recv_event)
                batch_result = self._pp_prep_batch_result(
                    target, self.mb_metadata[s], next_pp_outputs
                )
                d2h_event = self._pp_result_done_event(self.mb_metadata[s])
                if (
                    batch_result.logits_output is not None
                    and batch_result.logits_output.sampling_mask_output is not None
                ):
                    batch_result.copy_done = d2h_event
                    batch_result.copy_to_cpu(
                        return_logprob=target.return_logprob,
                        return_hidden_states=False,
                    )
    if is_last:
        send_work += self._pp_send_output_to_next_stage(
            next_first_rank_mb_id, self.mbs, self.last_rank_comm_queue, None
        )
    self.send_output_work = send_work
    if tr is not None:
        tr.mark("xch")
    st.lap("exchange")
    return target, batch_result, d2h_event


def _ex_process(self: "Scheduler", s: int, state, tr, st) -> None:
    target, batch_result, d2h_event = state
    if target is not None:
        d2h_event.synchronize()
        if tr is not None:
            tr.mark("d2h")
        st.lap("d2h_wait")
        self._pp_process_batch_result(target, batch_result)
        self.last_mbs[s] = target
        self.mbs[s] = None
        if tr is not None:
            tr.mark("prc")
        st.lap("process")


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
    from sglang.srt.managers.scheduler_components.state_check import CheckPhase
    from sglang.srt.runtime_context import get_parallel

    pp = get_parallel()
    is_last = self.pp_group.is_last_rank
    rp = self._pp_replay
    tr = self._pp_trace
    st = _PhaseStats(pp.pp_rank)
    L = self.pp_loop_size
    pending_proxy = None  # (result) of the previous launch, sent next iteration
    # SGLANG_PP_CE_HANDOFF: proxies go by copy engine right after the launch.
    ce = self._pp_ce
    from sglang.srt.managers.pp_ce_handoff import make_proxy_dump

    dump = make_proxy_dump(pp.pp_rank)
    _install_pre_subs(self, tr)

    while True:
        server_is_idle = True
        for mb_id in range(L):
            if tr is not None:
                tr.begin(mb_id)
            st.start()
            self.increment_scheduler_iterations()
            next_first_rank_mb_id = (mb_id + pp.pp_size) % L

            # ---------------- pre-launch ----------------
            # 1. outputs of the micro-batch that held this slot (enqueue)
            xstate = _ex_exchange(self, mb_id, next_first_rank_mb_id, tr, st)
            # 2. proxy of the previous launch: queued on the PP comm stream
            # after this iteration's output recv, so that recv is not stuck
            # behind a send that waits for the previous forward.
            if pending_proxy is not None:
                self._pp_send_proxy_to_next_stage(pending_proxy)
                pending_proxy = None
            if tr is not None:
                tr.mark("snd")
            st.lap("send_proxy")
            # 3. its result, before this slot is scheduled again
            _ex_process(self, mb_id, xstate, tr, st)
            self.running_batch = self.running_mbs[mb_id]
            self.last_batch = self.last_mbs[mb_id]

            self.process_pending_chunked_abort()
            self.process_prefill_chunk(
                last_batch=self.last_batch, running_batch=self.running_batch
            )
            self._process_hicache_events()
            if tr is not None:
                tr.mark("pre")
            st.lap("pre")

            batch = None
            if self.pause_state.may_launch():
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
                pp_proxy_tensors = self._pp_recv_proxy_tensors()
                if pp_proxy_tensors is not None:
                    if ce is not None:
                        ce.materialize(self, pp_proxy_tensors)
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
                result, self.launch_event = self._pp_launch_batch(
                    mb_id,
                    cur_batch,
                    pp_proxy_tensors,
                    self.mb_metadata,
                    self.last_rank_comm_queue,
                )
                if ce is not None:
                    if pp_proxy_tensors is not None:
                        ce.consumed(self)
                    if not is_last:
                        ce.send(self, result)
                elif not is_last:
                    pending_proxy = result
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
