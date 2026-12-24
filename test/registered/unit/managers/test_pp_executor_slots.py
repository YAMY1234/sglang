"""Slot choice of the PP executor loop (pp_executor, SGLANG_PP_EXECUTOR_MODE).

A replayed schedule drives the real loop on a virtual clock: every iteration
costs one tick, a launched batch's result is back `latency` ticks later, and
`fo.recv` on a result that is not back yet blocks (the clock jumps to it).
Stock: slot = iteration mod L, so after idle iterations the loop can block on
a recent batch while other slots are free. MSPARK_PP_LAUNCH_FIRST=1: slot =
launches mod L, so it blocks only when all L slots are in flight.
"""

import os
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

from sglang.srt.managers import pp_executor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Stop(Exception):
    pass


class _Batch:
    def __init__(self, rid):
        self.rid = rid
        self.forward_mode = SimpleNamespace(is_prebuilt=lambda: True)


class _Stage:
    """Stand-in scheduler for one PP stage. Stage 0 schedules from `arrivals`
    (rid -> tick it becomes runnable) and records its decisions; a stage k>0
    replays `decisions`. `paused` holds iterations where no launch is allowed."""

    def __init__(
        self, *, L, rank, size, latency, iters, arrivals=None, decisions=None, paused=()
    ):
        self.log, self.t, self.n_it, self.iters = [], 0, 0, iters
        self.latency, self.arrivals, self.paused = (
            latency,
            dict(arrivals or {}),
            set(paused),
        )
        self.decisions, self.recorded = decisions, []
        self.pp_loop_size = L
        self.pp_group = SimpleNamespace(
            is_first_rank=rank == 0, is_last_rank=rank == size - 1
        )
        self.par = SimpleNamespace(
            pp_rank=rank, pp_size=size, pp_async_batch_depth=L - size
        )
        self.mbs, self.last_mbs, self.mb_metadata = [None] * L, [None] * L, [None] * L
        self.running_mbs = [SimpleNamespace(batch_is_full=False) for _ in range(L)]
        self.back, self.next_result, self.n_launch = {}, 1, 0
        self.pause_state = SimpleNamespace(
            may_launch=lambda: self.n_it not in self.paused
        )
        self._pp_trace = None
        self._pp_replay = SimpleNamespace(
            done=0, recv_early=self._recv_early, end_of_iteration=self._end_of_iteration
        )
        self._pp_out_fanout = SimpleNamespace(
            check=lambda: None, ready=self._ready, recv=self._recv, push=self._push
        )
        self._pp_proxy_edges = SimpleNamespace(
            send=lambda s, r, seq: self.log.append(("proxy_send", seq)),
            recv=lambda s, seq: self.log.append(("proxy_recv", seq)),
        )
        self.device_module = SimpleNamespace(Stream=lambda: None)
        self.dp_attn_adapter = SimpleNamespace(maybe_prepare_mlp_sync_batch=lambda b: b)
        self.invariant_checker = SimpleNamespace(run=lambda phase, b: None)
        self.last_rank_comm_queue = deque()
        self.enable_staging = False
        self.send_req_work = None
        self.disagg_prefill_transfer_queue = []
        for name in (
            "process_pending_chunked_abort",
            "_process_hicache_events",
            "_pp_commit_proxy_send_work",
            "_pp_mark_capacity_digest",
            "_pp_check_capacity_digest",
            "_pp_commit_comm_work",
            "_pp_send_capacity_digest",
            "process_bootstrapped_queue",
            "process_disagg_prefill_transfer_queue",
            "_pp_answer_verdict_requests",
            "_pp_finish_flush",
            "_pp_apply_war_barrier",
            "on_idle",
        ):
            setattr(self, name, lambda *a, _n=name, **k: self.log.append((_n,)))

    # -- loop hooks --
    def increment_scheduler_iterations(self):
        self.n_it += 1
        if self.n_it > self.iters:
            raise _Stop
        self.t += 1
        self.rid = None
        self.log.append(("iter", self.n_it))

    def process_prefill_chunk(self, last_batch, running_batch):
        self.log.append(("chunk", getattr(last_batch, "rid", None)))

    def get_new_batch_prefill(self, running_batch):
        if self.decisions is not None:
            rid = self.decisions[self.n_it - 1]["batch"]
        else:
            ready = [
                r
                for r, a in sorted(self.arrivals.items(), key=lambda x: x[1])
                if a <= self.t
            ]
            rid = ready[0] if ready else None
            self.arrivals.pop(rid, None)
        self.rid = rid
        self.log.append(("sched", rid))
        return SimpleNamespace(
            batch_to_run=rid and _Batch(rid), running_batch=running_batch
        )

    def _pp_launch_batch(self, mb_id, batch, proxy, mb_metadata, queue):
        self.n_launch += 1
        self.back[self.n_launch] = self.t + self.latency
        mb_metadata[mb_id] = ("md", self.n_launch)
        if self.pp_group.is_last_rank:
            queue.append(("ready", SimpleNamespace(tensors={})))
        self.log.append(("launch", self.n_launch, batch.rid, mb_id, self.t))
        return SimpleNamespace(), "event"

    def _pp_ingest_requests(self):
        self.log.append(("ingest",))
        return []

    def _pp_send_reqs_to_next_stage(self, reqs):
        self.log.append(("relay",))

    def _pp_make_skip_output_result(self, target, md):
        return None, "result", SimpleNamespace(synchronize=lambda: None)

    def _pp_process_batch_result(self, target, result):
        self.log.append(("process", target.rid, self.t))

    # -- replay decision --
    def _recv_early(self, sched):
        self.log.append(("decision", self.n_it))
        return {"done": self.decisions[self.n_it - 1]["done"]}

    def _end_of_iteration(self, sched):
        self.recorded.append({"done": self._pp_replay.done, "batch": self.rid})

    # -- output fan-out (results come back `latency` ticks after launch) --
    def _ready(self):
        b = self.back.get(self.next_result)
        return b is not None and b <= self.t

    def _recv(self, seq):
        assert seq == self.next_result, (seq, self.next_result)
        if self.back[seq] > self.t:
            self.log.append(("block", seq, self.t))
            self.t = self.back[seq]
        self.next_result += 1
        return None

    def _push(self, seq, copy_done, host):
        self.log.append(("push", seq))


def run_stage(stage, launch_first, module=pp_executor):
    """Run the executor loop on `stage` until its iteration budget ends."""
    env = {"MSPARK_PP_LAUNCH_FIRST": "1"} if launch_first else {}
    with (
        mock.patch.dict(os.environ, env),
        mock.patch("sglang.srt.runtime_context.get_parallel", return_value=stage.par),
    ):
        if not launch_first:
            os.environ.pop("MSPARK_PP_LAUNCH_FIRST", None)
        try:
            module._event_loop_pp_disagg_prefill_ex(stage)
        except _Stop:
            pass
    return stage


def _events(stage, kind):
    return [e for e in stage.log if e[0] == kind]


def _index(stage, entry):
    return next(i for i, e in enumerate(stage.log) if e[: len(entry)] == entry)


# r1 launches at tick 1 into slot 0; ticks 2..6 find nothing runnable; r2 is
# runnable at tick 7, when the stock rotation is back on slot 0 (r1 in flight).
_BEHIND_BLOCK = dict(
    L=6, rank=0, size=4, latency=20, iters=40, arrivals={"r1": 1, "r2": 7}
)


class TestPPExecutorSlots(CustomTestCase):
    def test_off_runnable_batch_waits_behind_the_blocked_result_recv(self):
        s = run_stage(_Stage(**_BEHIND_BLOCK), launch_first=False)
        # The rotation blocks on r1 at tick 7 with five slots free, and on r2 at 27.
        self.assertEqual(_events(s, "block"), [("block", 1, 7), ("block", 2, 27)])
        self.assertLess(_index(s, ("block", 1)), _index(s, ("launch", 2)))
        self.assertEqual(
            _events(s, "launch"),
            [("launch", 1, "r1", 0, 1), ("launch", 2, "r2", 0, 21)],
        )

    def test_on_runnable_batch_launches_into_a_free_slot_first(self):
        s = run_stage(_Stage(**_BEHIND_BLOCK), launch_first=True)
        self.assertEqual(_events(s, "block"), [])
        self.assertEqual(
            _events(s, "launch"), [("launch", 1, "r1", 0, 1), ("launch", 2, "r2", 1, 7)]
        )
        self.assertLess(_index(s, ("launch", 2)), _index(s, ("process", "r1")))
        # Results are still processed in launch order, once each.
        self.assertEqual([e[1] for e in _events(s, "process")], ["r1", "r2"])

    def test_no_free_slot_blocks_on_the_oldest_result_in_both_modes(self):
        logs = []
        for on in (False, True):
            s = run_stage(
                _Stage(
                    L=2,
                    rank=0,
                    size=2,
                    latency=5,
                    iters=12,
                    arrivals={f"r{i}": 0 for i in range(1, 5)},
                ),
                launch_first=on,
            )
            self.assertLess(_index(s, ("block", 1)), _index(s, ("launch", 3)))
            self.assertEqual(
                [e[1] for e in _events(s, "process")], ["r1", "r2", "r3", "r4"]
            )
            logs.append(s.log[: _index(s, ("process", "r4")) + 1])
        # Every slot stays in flight until the last result: the same order of every call.
        self.assertEqual(logs[0], logs[1])

    def test_replaying_stage_uses_stage_0s_slots(self):
        s0 = run_stage(_Stage(**_BEHIND_BLOCK), launch_first=True)
        replay = dict(_BEHIND_BLOCK, rank=1, arrivals=None, decisions=s0.recorded)
        s1 = run_stage(_Stage(**replay), launch_first=True)
        self.assertEqual(
            [e[1:4] for e in _events(s1, "launch")],
            [e[1:4] for e in _events(s0, "launch")],
        )
        self.assertEqual([e[1] for e in _events(s1, "process")], ["r1", "r2"])
        # A stage left on the stock rotation finds stage 0's slot still in flight.
        with self.assertRaisesRegex(RuntimeError, "still holds an unprocessed batch"):
            run_stage(_Stage(**replay), launch_first=False)


if __name__ == "__main__":
    unittest.main()
