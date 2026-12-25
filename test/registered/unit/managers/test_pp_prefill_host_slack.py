"""SGLANG_PP_PREFILL_HOST_SLACK: the real PD prefill PP loop on 4 gloo ranks.

Each rank runs Scheduler.event_loop_pp_disagg_prefill with the batch choice, the
forward and the result replaced by stubs. The request relay, the transferred
ids, the release consensus, the bootstrap poll relay and the proxy messages go
over real gloo channels, so a send completes only once its receive is posted.
With slack N every message and every decision is that of slack 0, and every
stage applies the release consensus N iterations later.
"""

import os
import pickle
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed
import torch.multiprocessing

from sglang.srt.disaggregation.utils import pp_sync_polls
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import point_to_point_pyobj
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

PP = 4
LAST = 12  # iterations PP3 completes; PP_k stops after the release send of LAST + 3 - k
PP_MODULE = "sglang.srt.managers.scheduler_pp_mixin"


class _Channel:
    """One gloo object channel (its own group), with point_to_point_pyobj's semantics."""

    def __init__(self, rank):
        self.rank = rank
        self.group = torch.distributed.new_group(list(range(PP)), backend="gloo")

    def send(self, data, dst):
        return point_to_point_pyobj(
            data, self.rank, self.group, self.rank, dst, async_send=True
        )

    def recv(self, src):
        return point_to_point_pyobj([], self.rank, self.group, src, self.rank)


class _PPGroup:
    """The PP group's object and tensor-dict channels, on gloo."""

    def __init__(self, rank):
        self.rank_in_group = rank
        self.is_first_rank = rank == 0
        self.is_last_rank = rank == PP - 1
        self.boot = _Channel(rank)
        self.tensors = _Channel(rank)

    def send_object(self, obj, dst, async_send=True, tag=None):
        return self.boot.send([obj], dst)

    def recv_object(self, src, tag=None):
        return self.boot.recv(src)[0]

    def send_tensor_dict(self, tensor_dict, all_gather_group=None, async_send=True):
        return self.tensors.send([tensor_dict], self.rank_in_group + 1)

    def recv_tensor_dict(self, all_gather_group=None):
        return self.tensors.recv(self.rank_in_group - 1)[0]


def _scheduler(rank, log, host_delay_s):
    s = Scheduler.__new__(Scheduler)
    it = {"n": 0}
    stop_after = LAST + PP - 1 - rank
    s.spec_algorithm = SpeculativeAlgorithm.NONE
    s._pp_fence_controller = None
    s.pp_group = _PPGroup(rank)
    s.world_group = SimpleNamespace(cpu_group=torch.distributed.group.WORLD)
    s.attn_tp_group = None
    s.tree_cache = SimpleNamespace()
    s.transfer_backend = None
    s.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(sampling_observer=None))
    s.enable_staging = False
    s._engine_paused = False
    s._deferred_input_requests = []
    s.increment_scheduler_iterations = Mock()
    s.invariant_checker = Mock()
    s.on_idle = Mock()
    s.disagg_prefill_transfer_queue = []
    s.disagg_prefill_bootstrap_queue = SimpleNamespace(
        pp_poll_sync_work_list=[], pp_poll_sync_window=1
    )
    s.dp_attn_adapter = SimpleNamespace(maybe_prepare_mlp_sync_batch=lambda b: b)
    s.device_module = SimpleNamespace(
        current_stream=lambda: SimpleNamespace(wait_event=lambda event: None)
    )
    s.process_prefill_chunk = Mock()
    s._process_hicache_events = Mock()
    s._pp_process_batch_result = Mock()

    def ingest_requests(stop_at_pause, take_relay_extras):
        i = it["n"]
        if rank == 0:
            reqs = [f"req{i}"] if i % 3 else []
        else:
            reqs = point_to_point_pyobj(
                [], rank, s.world_group.cpu_group, rank - 1, rank
            )
        log.append(("req", i, list(reqs)))
        return reqs

    def bootstrap():
        q = s.disagg_prefill_bootstrap_queue
        assert len(q.pp_poll_sync_work_list) <= q.pp_poll_sync_window
        polls = pp_sync_polls(
            [f"boot{it['n']}"] if rank == 0 else None,
            s.pp_group,
            rank,
            PP,
            q.pp_poll_sync_work_list,
            q.pp_poll_sync_window,
        )
        log.append(("boot", it["n"], polls))

    def get_rids(queue, is_send, *groups):
        # Transfers conclude on every stage at the same iteration; one failed.
        i = it["n"]
        return [f"t{i}"], ([f"bad{i}"] if i % 5 == 0 else [])

    def new_batch(running_batch):
        # Every stage picks the same batches; the first pass and every fourth are idle.
        i = it["n"]
        batch = None if i % 4 == 0 else f"batch{i}"
        return SimpleNamespace(batch_to_run=batch, running_batch=running_batch)

    def launch(mb_id, batch, proxy, metadata, queue):
        log.append(("launch", it["n"], batch, None if proxy is None else proxy["h"]))
        log.append(("t_launch", it["n"], time.monotonic()))
        result = SimpleNamespace(
            pp_hidden_states_proxy_tensors=SimpleNamespace(
                tensors={"h": f"{batch}@pp{rank}"}
            ),
            can_run_cuda_graph=False,
        )
        return result, SimpleNamespace(synchronize=lambda: None)

    def release(release_rids):
        # (after this iteration's release send, which counted it)
        log.append(("release", it["n"] - 1, sorted(dict(release_rids).items())))

    real_send_release = s._pp_pd_send_consensus_release_ids

    def send_release(*args):
        out = real_send_release(*args)
        if host_delay_s and rank == PP - 1:
            time.sleep(host_delay_s)
        if it["n"] == stop_after:
            # Sends still un-waited in the loop stay alive until every stage got
            # what it receives before its own stop.
            torch.distributed.barrier()
            raise StopIteration
        it["n"] += 1
        return out

    s.ingest_requests = ingest_requests
    s.process_bootstrapped_queue = bootstrap
    s.get_rids = get_rids
    s.get_new_batch_prefill = new_batch
    s._pp_launch_batch = launch
    s._pp_commit_send_output_work_and_preprocess_output_tensors = lambda *args: (
        None,
        SimpleNamespace(),
        SimpleNamespace(synchronize=lambda: None),
    )
    s.process_disagg_prefill_transfer_queue = release
    s._pp_pd_send_consensus_release_ids = send_release
    return s


def _run_rank(rank, init_file, out_dir, slack, host_delay_s):
    torch.distributed.init_process_group(
        backend="gloo", init_method=Path(init_file).as_uri(), rank=rank, world_size=PP
    )
    log = []
    with (
        published_topology(role="scheduler"),
        get_parallel().override(pp_size=PP, pp_rank=rank),
        envs.SGLANG_PP_PREFILL_HOST_SLACK.override(slack),
        patch(f"{PP_MODULE}.attn_cp_tp_broadcast_pyobj", side_effect=lambda d: d),
        patch(f"{PP_MODULE}.set_time_batch"),
    ):
        s = _scheduler(rank, log, host_delay_s)
        s.forward_stream_ctx = nullcontext()
        try:
            Scheduler.event_loop_pp_disagg_prefill(s)
        except StopIteration:
            pass
    with open(Path(out_dir) / f"rank{rank}.pkl", "wb") as f:
        pickle.dump(log, f)
    # Some sends of the last iterations are never received: skip the teardown.
    os._exit(0)


def _run(slack, host_delay_s=0.0):
    with TemporaryDirectory() as directory:
        torch.multiprocessing.spawn(
            _run_rank,
            args=(str(Path(directory) / "gloo-init"), directory, slack, host_delay_s),
            nprocs=PP,
            join=True,
        )
        logs = []
        for rank in range(PP):
            with open(Path(directory) / f"rank{rank}.pkl", "rb") as f:
                logs.append(pickle.load(f))
    return logs


def _events(log, kind, upto=LAST):
    return [e[1:] for e in log if e[0] == kind and e[1] <= upto]


class TestPPPrefillHostSlack(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs = {slack: _run(slack) for slack in (0, 1, 2)}

    def test_messages_and_batches_do_not_change(self):
        base = self.logs[0]
        for slack in (1, 2):
            for rank in range(PP):
                for kind in ("req", "boot", "launch"):
                    with self.subTest(slack=slack, rank=rank, kind=kind):
                        self.assertEqual(
                            _events(self.logs[slack][rank], kind),
                            _events(base[rank], kind),
                        )

    def test_each_stage_gets_the_previous_stage_iteration(self):
        logs = self.logs[1]
        for rank in range(1, PP):
            launches = _events(logs[rank], "launch")
            self.assertEqual(
                [e[0] for e in launches], [i for i in range(LAST + 1) if i % 4]
            )
            for i, batch, proxy in launches:
                self.assertEqual(
                    (batch, proxy), (f"batch{i}", f"batch{i}@pp{rank - 1}")
                )
            reqs = _events(logs[rank], "req")
            self.assertEqual(reqs, _events(logs[0], "req"))

    def test_release_applies_on_every_stage_at_one_iteration(self):
        for slack, logs in self.logs.items():
            # PP3 stops right after the release send of LAST, before applying it.
            releases = [_events(log, "release", LAST - 1) for log in logs]
            with self.subTest(slack=slack):
                for rank in range(1, PP):
                    self.assertEqual(releases[rank], releases[0])
                # Concluded at iteration j, released at j + 3 + slack, failure kept.
                first = releases[0][0]
                self.assertEqual(first[0], PP - 1 + slack)
                self.assertEqual(first[1], [("bad0", True), ("t0", False)])
                shifted = [(i - slack, rids) for i, rids in releases[0]]
                base = _events(self.logs[0][0], "release", LAST - 1 - slack)
                self.assertEqual(shifted, base)

    def test_slack_lets_the_first_stage_run_one_more_batch_ahead(self):
        # PP3's host is slow after its release send. At each PP3 launch, how many
        # iterations ahead PP0 has launched.
        def lead(logs):
            t0 = [(t, i) for kind, i, t in (e for e in logs[0] if e[0] == "t_launch")]
            t3 = [(t, i) for kind, i, t in (e for e in logs[-1] if e[0] == "t_launch")]
            return max(max(j for u, j in t0 if u <= t) - i for t, i in t3 if i >= 4)

        self.assertGreater(
            lead(_run(1, host_delay_s=0.05)), lead(_run(0, host_delay_s=0.05))
        )


if __name__ == "__main__":
    unittest.main()
