"""DPBudget + DataParallelController dispatch tests.

The e2e counterpart, over the real scheduler load-report path, is
test/registered/disaggregation/test_disaggregation_dp_attention.py.

Fragility: scheduler tests bypass `DataParallelController.__init__` via `__new__` and
inject only the attrs the schedulers read (`workers`, `_active_workers`,
`round_robin_counter`, `dp_budget`). `status` / `dp_active` / `max_dp_size` are for
`update_active_ranks`. Update `_make_controller` if a scheduler starts reading another
attr. `maybe_external_dp_rank_routing` is exercised as the real method, no mock. The
refresh-throttle tests inject `load_snapshot_reader` and `_last_refresh_time` on top of
those.
"""

import threading
import time
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from concurrent.futures import Future
from unittest.mock import ANY, MagicMock, call, patch

import msgspec.structs
import zmq

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.bootstrap import WATCH
from sglang.srt.disaggregation.decode import DecodeLateBindStats
from sglang.srt.environ import envs
from sglang.srt.managers import data_parallel_controller as dpc_module
from sglang.srt.managers import io_struct
from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    DPBudget,
    HeadroomBudget,
    LoadBalanceMethod,
    WorkerPortHandshake,
    _PrefillRoute,
)
from sglang.srt.managers.io_struct import AbortReq, ActiveRanksOutput
from sglang.srt.managers.load_snapshot import (
    DisaggregationMetrics,
    LateBindMetrics,
    LoadSnapshot,
    OutputReserveMetrics,
)
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


# Dispatch is asserted through worker.send_pyobj on SimpleNamespace reqs, which
# only the pickle codec sends.
_pickle_ipc = patch.object(io_struct, "_USE_PICKLE_IPC", True)


def setUpModule():
    _pickle_ipc.start()


def tearDownModule():
    _pickle_ipc.stop()


_BASE_LOAD = msgspec.structs.replace(
    LoadSnapshot(dp_rank=0),
    max_total_num_tokens=4096,
    max_running_requests=128,
)


def _load(**overrides) -> LoadSnapshot:
    return msgspec.structs.replace(_BASE_LOAD, **overrides)


def _make_controller(
    num_dp_ranks: int, max_dp_size: int | None = None
) -> DataParallelController:
    """Bypass __init__; inject only the attrs dispatch methods read."""
    if max_dp_size is None:
        max_dp_size = num_dp_ranks
    ctl = DataParallelController.__new__(DataParallelController)
    ctl.workers = [MagicMock(name=f"worker_{i}") for i in range(max_dp_size)]
    ctl.max_dp_size = max_dp_size
    ctl.launch_dp_size = num_dp_ranks
    ctl.dp_active = [True] * num_dp_ranks + [False] * (max_dp_size - num_dp_ranks)
    ctl.status = list(ctl.dp_active)
    ctl._active_workers = list(range(num_dp_ranks))
    ctl._active_count_cache = num_dp_ranks
    ctl.load_balance_method = LoadBalanceMethod.ROUND_ROBIN
    ctl.round_robin_counter = 0
    ctl.health_round_robin_counter = 0
    ctl.dp_budget = DPBudget(num_dp_ranks=num_dp_ranks)
    return ctl


def _req(
    routed_dp_rank=None,
    bootstrap_room=None,
    input_ids=None,
    rid="USER",
    time_stats=None,
    input_embeds=None,
    bootstrap_host="prefill",
    bootstrap_port=8998,
):
    """Req stand-in; SimpleNamespace avoids pinning to the Req dataclass schema.

    As with a real input_embeds request, passing input_embeds leaves input_ids None.
    """
    return SimpleNamespace(
        time_stats=time_stats,
        rid=rid,
        routed_dp_rank=routed_dp_rank,
        bootstrap_room=bootstrap_room,
        input_ids=None if input_embeds is not None else (input_ids or []),
        input_embeds=input_embeds,
        bootstrap_host=bootstrap_host,
        bootstrap_port=bootstrap_port,
        disagg_prefill_dp_rank=None,
    )


class TestJoinerWorkerPortAdmission(CustomTestCase):
    def _launch_joiner(self, parallel, handshake, launch):
        controller = DataParallelController.__new__(DataParallelController)
        controller._receive_ports_as_client = MagicMock(return_value=handshake)
        controller.launch_tensor_parallel_group = launch
        execution = SimpleNamespace(moe=SimpleNamespace(is_ep_scale_joiner=True))

        with (
            patch(
                "sglang.srt.managers.data_parallel_controller.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.data_parallel_controller.get_exec",
                return_value=execution,
            ),
        ):
            controller.launch_dp_attention_schedulers(
                SimpleNamespace(), SimpleNamespace()
            )

    def test_topology_mismatch_is_rejected_before_scheduler_launch(self):
        mismatches = [
            # A wider joiner would map physical offset 4 onto active primary slot 2.
            ((1, 1), (2, 1), 1),
            # A narrower joiner would select beyond the primary's reserved slots.
            ((2, 1), (1, 1), 2),
        ]
        for primary, joining, num_dp_ranks in mismatches:
            with self.subTest(primary=primary, joining=joining):
                parallel = SimpleNamespace(
                    dist_init_addr="127.0.0.1:20000",
                    ep_join_rank_offset=4,
                    num_dp_ranks=num_dp_ranks,
                    attn_tp_size=joining[0],
                    attn_cp_size=joining[1],
                )
                handshake = WorkerPortHandshake(
                    worker_ports=[1000, 1001, 1002, 1003],
                    attn_tp_size=primary[0],
                    attn_cp_size=primary[1],
                )
                launch = MagicMock()

                with self.assertRaisesRegex(ValueError, "same attention topology"):
                    self._launch_joiner(parallel, handshake, launch)

                launch.assert_not_called()

    def test_matching_topology_selects_reserved_logical_dp_slot(self):
        parallel = SimpleNamespace(
            dist_init_addr="127.0.0.1:20000",
            ep_join_rank_offset=4,
            num_dp_ranks=1,
            attn_tp_size=2,
            attn_cp_size=1,
        )
        handshake = WorkerPortHandshake(
            worker_ports=[1000, 1001, 1002, 1003],
            attn_tp_size=2,
            attn_cp_size=1,
        )
        launch = MagicMock()

        self._launch_joiner(parallel, handshake, launch)

        self.assertEqual(launch.call_args.args[-1], [1002])


class TestLocalKvEventSources(CustomTestCase):
    @staticmethod
    def _source(rank, block_size=64):
        return {
            "dp_rank": rank,
            "endpoint": f"tcp://127.0.0.1:{5557 + rank}",
            "topic": "kv",
            "block_size": block_size,
        }

    def test_scheduler_reports_logical_block_size_or_no_source(self):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.kv_events_publisher import (
            SchedulerKvEventsPublisher,
        )

        component = SchedulerKvEventsPublisher.__new__(SchedulerKvEventsPublisher)
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.max_total_num_tokens = 64
        scheduler.max_req_input_len = 32
        scheduler.startup_time = {}
        scheduler.page_size = 64
        scheduler.enable_hierarchical_cache = False
        scheduler.kv_events_publisher = component
        publisher = MagicMock()
        publisher.describe_local_source.return_value = self._source(4, 256)
        for owned_publisher, expected in (
            (publisher, [self._source(4, 256)]),
            (None, []),
        ):
            with (
                self.subTest(has_publisher=owned_publisher is not None),
                get_context().override_server_args(grpc_port=50051, dcp_size=4),
            ):
                component.kv_event_publisher = owned_publisher
                self.assertEqual(
                    scheduler.get_init_info()["kv_event_sources"], expected
                )
        publisher.describe_local_source.assert_called_once_with(256)

    def test_controller_collects_all_scheduler_sources(self):
        from sglang.srt.managers import data_parallel_controller as module

        controller = DataParallelController.__new__(DataParallelController)
        controller.env_lock = threading.Lock()
        controller._scheduler_init_info_lock = threading.Lock()
        controller._scheduler_init_infos = []
        controller.scheduler_procs = []
        controller.local_kv_event_sources = []
        controller.run_scheduler_process_func = MagicMock()
        controller.attn_replica_size = 1
        controller.prelaunched_schedulers = None
        # TP8/DP4 over two nodes: this follower's four schedulers own ranks 2,3.
        readers = [
            MagicMock(
                recv=MagicMock(
                    return_value={
                        "max_total_num_tokens": 64,
                        "max_req_input_len": 32,
                        "kv_event_sources": sources,
                    }
                )
            )
            for sources in ([self._source(2)], [], [self._source(3)], [])
        ]
        with (
            get_context().override_server_args(
                tp_size=8,
                dp_size=4,
                enable_dp_attention=True,
                nnodes=2,
                node_rank=1,
                pp_size=1,
                attn_cp_size=1,
            ),
            patch.object(module.mp, "Process"),
            patch.object(
                module.mp,
                "Pipe",
                side_effect=[(reader, MagicMock()) for reader in readers],
            ),
            patch.object(module.PortArgs, "init_new", return_value=MagicMock()),
            patch.object(module.TorchMemorySaverAdapter, "create"),
            patch.object(module.numa_utils, "configure_subprocess"),
            patch.object(
                module, "maybe_reindex_device_id", return_value=nullcontext(0)
            ),
        ):
            controller.launch_tensor_parallel_group(
                MagicMock(), MagicMock(), 0, None, [7000, 7001, 7002, 7003]
            )
        self.assertEqual(
            controller.local_kv_event_sources, [self._source(2), self._source(3)]
        )


class TestDPBudgetUpdateBudget(CustomTestCase):
    def test_maps_running_plus_waiting_to_total_requests(self):
        budget = DPBudget(num_dp_ranks=2)
        budget.update_budget(
            [
                _load(dp_rank=0, timestamp=1.0, num_running_reqs=3, num_waiting_reqs=2),
                _load(dp_rank=1, timestamp=1.0, num_running_reqs=5, num_waiting_reqs=1),
            ]
        )
        self.assertEqual(budget.total_requests, [5, 6])

    def test_maps_num_total_tokens_not_num_used_tokens(self):
        budget = DPBudget(num_dp_ranks=2)
        budget.update_budget(
            [
                _load(
                    dp_rank=0, timestamp=1.0, num_used_tokens=100, num_total_tokens=150
                ),
                _load(
                    dp_rank=1, timestamp=1.0, num_used_tokens=80, num_total_tokens=80
                ),
            ]
        )
        self.assertEqual(budget.total_tokens, [150, 80])

    def test_partial_update_only_affects_reported_rank(self):
        budget = DPBudget(num_dp_ranks=3)
        budget.update_budget(
            [
                _load(
                    dp_rank=0, timestamp=1.0, num_running_reqs=10, num_total_tokens=100
                ),
                _load(
                    dp_rank=1, timestamp=1.0, num_running_reqs=20, num_total_tokens=200
                ),
                _load(
                    dp_rank=2, timestamp=1.0, num_running_reqs=30, num_total_tokens=300
                ),
            ]
        )
        budget.update_budget(
            [
                _load(
                    dp_rank=1,
                    timestamp=2.0,
                    num_running_reqs=1,
                    num_waiting_reqs=1,
                    num_total_tokens=50,
                )
            ]
        )
        self.assertEqual(budget.total_requests, [10, 2, 30])
        self.assertEqual(budget.total_tokens, [100, 50, 300])


class TestRoundRobinScheduler(CustomTestCase):
    def test_cycles_through_active_workers_in_order(self):
        ctl = _make_controller(num_dp_ranks=4)
        for _ in range(8):
            ctl.round_robin_scheduler(_req())
        # 8 reqs across 4 active workers — 2 each, in round-robin order
        for i, worker in enumerate(ctl.workers):
            self.assertEqual(worker.send_pyobj.call_count, 2, f"worker {i} call count")

    def test_first_dispatch_picks_worker_zero(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl.round_robin_scheduler(_req())
        ctl.workers[0].send_pyobj.assert_called_once()
        for i in (1, 2, 3):
            ctl.workers[i].send_pyobj.assert_not_called()

    def test_skips_inactive_workers(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl._active_workers = [0, 2]
        for _ in range(6):
            ctl.round_robin_scheduler(_req())
        # Only workers 0 and 2 are active — should split 6 reqs evenly
        self.assertEqual(ctl.workers[0].send_pyobj.call_count, 3)
        ctl.workers[1].send_pyobj.assert_not_called()
        self.assertEqual(ctl.workers[2].send_pyobj.call_count, 3)
        ctl.workers[3].send_pyobj.assert_not_called()

    def test_raises_when_no_active_workers(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl._active_workers = []
        with self.assertRaisesRegex(RuntimeError, "No active DP workers"):
            ctl.round_robin_scheduler(_req())

    def test_routed_dp_rank_bypasses_counter(self):
        """External dp-rank routing must not advance the counter."""
        ctl = _make_controller(num_dp_ranks=4)
        ctl.round_robin_scheduler(_req(routed_dp_rank=2))
        ctl.workers[2].send_pyobj.assert_called_once()
        self.assertEqual(
            ctl.round_robin_counter,
            0,
            "external routing must not advance the round-robin counter",
        )
        # Subsequent round-robin req still lands on worker 0
        ctl.round_robin_scheduler(_req())
        ctl.workers[0].send_pyobj.assert_called_once()


class TestDispatchingWithTrace(CustomTestCase):
    def _make_traced_controller(self) -> DataParallelController:
        ctl = _make_controller(num_dp_ranks=4)
        ctl.refresh_load_budget_on_dispatch = True
        ctl.refresh_load_budget = MagicMock()
        ctl.dispatching = MagicMock()
        ctl.dispatch_health_check = MagicMock()
        return ctl

    def test_health_and_user_dispatch_use_separate_state(self):
        for rid, is_health in [("HEALTH_CHECK_dispatch", True), ("user", False)]:
            with self.subTest(rid=rid):
                ctl = self._make_traced_controller()
                req = _req(rid=rid)
                ctl.dispatching_with_trace(req)
                self.assertEqual(ctl.refresh_load_budget.call_count, int(not is_health))
                self.assertEqual(
                    ctl.dispatching.call_args_list, [] if is_health else [call(req)]
                )
                self.assertEqual(
                    ctl.dispatch_health_check.call_args_list,
                    [call(req)] if is_health else [],
                )

    def test_batch_refreshes_budget_only_for_user_requests(self):
        for rids, refreshes in [
            (["HEALTH_CHECK_batch"], 0),
            (["HEALTH_CHECK_batch", "user"], 1),
        ]:
            with self.subTest(rids=rids):
                ctl = self._make_traced_controller()
                ctl.dispatching_with_trace = MagicMock()
                reqs = [_req(rid=rid) for rid in rids]
                ctl.dispatch_batch_generate(reqs)
                self.assertEqual(ctl.refresh_load_budget.call_count, refreshes)
                self.assertEqual(
                    ctl.dispatching_with_trace.call_args_list,
                    [call(req, refresh_load_budget=False) for req in reqs],
                )


class TestHealthCheckScheduler(CustomTestCase):
    def test_health_and_user_round_robin_state_are_independent(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl.round_robin_scheduler(_req())
        self.assertEqual(ctl.health_round_robin_counter, 0)
        ctl.dispatch_health_check(_req(rid="HEALTH_CHECK"))
        self.assertEqual(ctl.round_robin_counter, 1)
        self.assertEqual(ctl.health_round_robin_counter, 1)
        ctl.round_robin_scheduler(_req())
        self.assertEqual(ctl.round_robin_counter, 2)
        self.assertEqual(ctl.health_round_robin_counter, 1)

    def test_health_round_robin_uses_only_active_workers(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl._active_workers = [1, 3]
        for _ in range(4):
            ctl.dispatch_health_check(_req(rid="HEALTH_CHECK_active"))
        ctl.workers[0].send_pyobj.assert_not_called()
        self.assertEqual(ctl.workers[1].send_pyobj.call_count, 2)
        ctl.workers[2].send_pyobj.assert_not_called()
        self.assertEqual(ctl.workers[3].send_pyobj.call_count, 2)

    def test_external_routing_does_not_advance_health_counter(self):
        ctl = _make_controller(num_dp_ranks=4)
        req = _req(routed_dp_rank=2, rid="HEALTH_CHECK_routed")
        ctl.dispatch_health_check(req)
        ctl.workers[2].send_pyobj.assert_called_once()
        self.assertEqual(ctl.health_round_robin_counter, 0)

    def test_health_preserves_follow_bootstrap_room_routing(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl.load_balance_method = LoadBalanceMethod.FOLLOW_BOOTSTRAP_ROOM

        req = _req(rid="HEALTH_CHECK_pd", bootstrap_room=3)

        ctl.dispatch_health_check(req)

        ctl.workers[3].send_pyobj.assert_called_once()
        self.assertEqual(ctl.health_round_robin_counter, 0)


class TestFollowBootstrapRoomScheduler(CustomTestCase):
    def test_dispatches_by_bootstrap_room_modulo(self):
        ctl = _make_controller(num_dp_ranks=4)
        for room, expected_rank in [
            (0, 0),
            (1, 1),
            (4, 0),
            (5, 1),
            (100, 0),
            (101, 1),
        ]:
            ctl.follow_bootstrap_room_scheduler(_req(bootstrap_room=room))
            ctl.workers[expected_rank].send_pyobj.assert_called()

    def test_requires_bootstrap_room(self):
        ctl = _make_controller(num_dp_ranks=4)
        with self.assertRaises(AssertionError):
            ctl.follow_bootstrap_room_scheduler(_req(bootstrap_room=None))

    def test_routed_dp_rank_bypasses_bootstrap_room(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl.follow_bootstrap_room_scheduler(_req(routed_dp_rank=3, bootstrap_room=1))
        ctl.workers[3].send_pyobj.assert_called_once()
        ctl.workers[1].send_pyobj.assert_not_called()


class TestTotalRequestsScheduler(CustomTestCase):
    def test_dispatches_to_min_request_worker(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl.dp_budget.total_requests = [5, 3, 1, 4]
        ctl.total_requests_scheduler(_req())
        ctl.workers[2].send_pyobj.assert_called_once()
        for i in (0, 1, 3):
            ctl.workers[i].send_pyobj.assert_not_called()
        self.assertEqual(
            ctl.dp_budget.total_requests[2],
            2,
            "DPBudget must record the dispatch by incrementing the counter",
        )

    def test_routed_dp_rank_bypasses_budget(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl.dp_budget.total_requests = [5, 3, 1, 4]
        ctl.total_requests_scheduler(_req(routed_dp_rank=0))
        ctl.workers[0].send_pyobj.assert_called_once()
        # DPBudget must not be touched when bypassed
        self.assertEqual(
            ctl.dp_budget.total_requests,
            [5, 3, 1, 4],
            "external routing must not mutate DPBudget state",
        )


class TestTotalTokensScheduler(CustomTestCase):
    def test_input_embeds_request_is_counted_by_embedding_rows(self):
        # input_embeds requests carry input_ids=None.
        ctl = _make_controller(num_dp_ranks=2)
        ctl.dp_budget.total_tokens = [10, 0]
        ctl.total_tokens_scheduler(_req(input_embeds=[[0.0] * 4] * 3))
        ctl.workers[1].send_pyobj.assert_called_once()
        ctl.workers[0].send_pyobj.assert_not_called()
        self.assertEqual(ctl.dp_budget.total_tokens, [10, 3])


class TestStatusAwarenessInconsistency(CustomTestCase):
    """Document a divergence: ``round_robin_scheduler`` routes only through
    ``_active_workers``, but ``total_requests_scheduler`` / ``total_tokens_scheduler``
    route purely by DPBudget — they do NOT consult ``self.status`` or
    ``_active_workers``. If a future change unifies this behaviour, this test will fail
    and force a reviewer to confirm intent."""

    def test_total_requests_ignores_status(self):
        ctl = _make_controller(num_dp_ranks=4)
        # Worker 2 is the global minimum AND marked inactive.
        ctl.dp_budget.total_requests = [5, 3, 1, 4]
        ctl.status[2] = False
        ctl.total_requests_scheduler(_req())
        # Current behaviour: still dispatches to the inactive worker.
        ctl.workers[2].send_pyobj.assert_called_once()


class TestUpdateActiveRanks(CustomTestCase):
    def test_refreshes_active_workers_and_masks_unprovisioned_slots(self):
        """Verify that status updates refresh the worker cache and preserve masking of
        unprovisioned slots."""
        ctl = _make_controller(num_dp_ranks=2, max_dp_size=4)
        # Rank 1 dies; trailing True values would leak onto slots 2 and 3
        # if we copied ranks.status without intersecting dp_active.
        ctl.update_active_ranks(ActiveRanksOutput(status=[True, False, True, True]))
        self.assertEqual(ctl.status, [True, False, False, False])
        self.assertEqual(ctl._active_workers, [0])
        self.assertEqual(ctl._active_count_cache, 1)

        ctl.round_robin_scheduler(_req())
        ctl.round_robin_scheduler(_req())
        self.assertEqual(ctl.workers[0].send_pyobj.call_count, 2)
        for i in (1, 2, 3):
            ctl.workers[i].send_pyobj.assert_not_called()

        ctl.update_active_ranks(ActiveRanksOutput(status=[True, True, False, False]))
        self.assertEqual(ctl._active_workers, [0, 1])

    def test_length_mismatch_is_ignored(self):
        ctl = _make_controller(num_dp_ranks=2, max_dp_size=4)
        before_status = list(ctl.status)
        before_active = list(ctl._active_workers)
        ctl.update_active_ranks(ActiveRanksOutput(status=[True, False]))
        self.assertEqual(ctl.status, before_status)
        self.assertEqual(ctl._active_workers, before_active)


class TestRefreshLoadBudgetThrottle(CustomTestCase):
    @staticmethod
    def _controller_with_reader(num_dp_ranks, snapshots):
        ctl = _make_controller(num_dp_ranks)
        ctl.load_snapshot_reader = MagicMock()
        ctl.load_snapshot_reader.read_all.return_value = snapshots
        return ctl

    def test_throttled_refresh_spreads_a_burst_across_ranks(self):
        idle = [_load(dp_rank=i, timestamp=1.0, num_total_tokens=0) for i in range(4)]
        ctl = self._controller_with_reader(num_dp_ranks=4, snapshots=idle)
        # A refresh stamp in the future keeps every call inside the window, so
        # the burst runs entirely on speculative counters.
        ctl._last_refresh_time = time.perf_counter() + 3600.0

        for _ in range(8):
            ctl.refresh_load_budget()
            ctl.total_tokens_scheduler(_req(input_ids=[0] * 100))

        ctl.load_snapshot_reader.read_all.assert_not_called()
        self.assertEqual(
            ctl.dp_budget.total_tokens,
            [200, 200, 200, 200],
            "speculative increments should spread the burst evenly",
        )
        for i, worker in enumerate(ctl.workers):
            self.assertEqual(
                worker.send_pyobj.call_count, 2, f"worker {i} should get 2 of 8 reqs"
            )

    def test_refresh_outside_window_overwrites_speculative_increments(self):
        reported = [
            _load(dp_rank=0, timestamp=2.0, num_total_tokens=10),
            _load(dp_rank=1, timestamp=2.0, num_total_tokens=20),
        ]
        ctl = self._controller_with_reader(num_dp_ranks=2, snapshots=reported)
        ctl._last_refresh_time = 0.0  # window has long passed
        ctl.dp_budget.total_tokens = [999, 999]

        ctl.refresh_load_budget()

        ctl.load_snapshot_reader.read_all.assert_called_once()
        self.assertEqual(
            ctl.dp_budget.total_tokens,
            [10, 20],
            "a fresh snapshot must replace the speculative state",
        )
        self.assertGreater(ctl._last_refresh_time, 0.0)

    def test_unchanged_snapshot_does_not_reset_the_burst(self):
        frozen = [_load(dp_rank=i, timestamp=1.0, num_total_tokens=0) for i in range(2)]
        ctl = self._controller_with_reader(num_dp_ranks=2, snapshots=frozen)
        ctl._last_refresh_time = 0.0
        ctl.refresh_load_budget()  # adopts timestamp 1.0

        for _ in range(4):
            ctl.total_tokens_scheduler(_req(input_ids=[0] * 50))
        after_burst = list(ctl.dp_budget.total_tokens)

        ctl._last_refresh_time = 0.0  # let the next refresh through the throttle
        ctl.refresh_load_budget()  # same timestamp -> update_budget skips it

        self.assertEqual(
            after_burst, [100, 100], "burst should have spread over both ranks"
        )
        self.assertEqual(
            ctl.dp_budget.total_tokens,
            after_burst,
            "a stale-timestamp snapshot must not wipe the speculative state",
        )


def _late_bind_server_args():
    return get_context().override_server_args(
        tp_size=2,
        dp_size=2,
        enable_dp_attention=True,
        disaggregation_mode="decode",
        disaggregation_decode_allocation_policy="prefill_complete",
    )


class TestDecodeLateBind(CustomTestCase):
    """SGLANG_DISAGG_DECODE_LATE_BIND: the controller holds each request until
    prefill reports it ready, then binds it to the rank with the most free KV."""

    def setUp(self):
        super().setUp()
        ctl = self.ctl = _make_controller(num_dp_ranks=2)
        # DP attention: control messages go to rank 0, which broadcasts them.
        ctl.control_message_step = 2
        ctl.context = zmq.Context()
        self.addCleanup(ctl.context.destroy, 0)
        ctl.load_snapshot_reader = MagicMock()
        ctl.dispatching = ctl.total_requests_scheduler
        ctl.refresh_load_budget_on_dispatch = True
        ctl.init_dispatcher()
        self.timestamp = 0.0
        self.report({}, {})
        self.status = MagicMock(recv_multipart=MagicMock(side_effect=zmq.Again()))
        self.stage = MagicMock()
        with (
            envs.SGLANG_DISAGG_DECODE_LATE_BIND.override(True),
            _late_bind_server_args(),
            patch.object(dpc_module, "get_local_ip_auto", return_value="10.0.0.9"),
            patch.object(
                dpc_module, "get_zmq_socket_on_host", return_value=(5555, self.status)
            ),
        ):
            ctl.maybe_init_late_bind()
        self.binder = ctl.late_binder
        self.binder._routes["prefill:8998"] = _PrefillRoute(
            dp_size=1, follow_bootstrap_room=True, stages={0: [self.stage]}
        )

    def report(self, *ranks):
        """The ranks' next load snapshots; each a dict of total/used/held/
        ingested/retracted, and committed/mean/extra under the output reserve."""
        self.timestamp += 1.0
        self.ctl.load_snapshot_reader.read_all.return_value = [
            _load(
                dp_rank=rank,
                timestamp=self.timestamp,
                max_total_num_tokens=1000,
                num_total_tokens=fields.get("total", 0),
                num_used_tokens=fields.get("used", fields.get("total", 0)),
                disaggregation=DisaggregationMetrics(
                    mode="decode",
                    decode_retracted_queue_reqs=fields.get("retracted", 0),
                ),
                late_bind=LateBindMetrics(
                    ingested=fields.get("ingested", 0),
                    held_tokens=fields.get("held", 0),
                ),
                output_reserve=(
                    OutputReserveMetrics(
                        committed_tokens=fields["committed"],
                        mean_output_tokens=fields["mean"],
                        extra_tokens=fields["extra"],
                        max_req_len=fields.get("max_req_len", 1000),
                    )
                    if "committed" in fields
                    else None
                ),
            )
            for rank, fields in enumerate(ranks)
        ]
        self.ctl._last_refresh_time = 0.0

    def prefill_reports(self, room, status=KVPoll.WaitingForInput):
        self.status.recv_multipart.side_effect = [
            [str(room).encode(), str(int(status)).encode(), b"0"],
            zmq.Again(),
        ]
        self.binder.poll()

    def sent(self, rank):
        return [c.args[0] for c in self.ctl.workers[rank].send_pyobj.call_args_list]

    def test_flag_off_leaves_the_controller_unchanged(self):
        ctl = _make_controller(num_dp_ranks=2)
        ctl.dispatching = ctl.total_requests_scheduler
        ctl.init_dispatcher()
        with _late_bind_server_args():
            ctl.maybe_init_late_bind()
        self.assertIsNone(ctl.late_binder)
        self.assertEqual(ctl.dispatching, ctl.total_requests_scheduler)
        self.assertNotIn("event_loop", vars(ctl))
        self.assertIs(type(ctl.dp_budget), DPBudget)

    def test_holds_until_prefill_ready_then_binds_by_free_kv(self):
        # Rank 1 uses more KV, but most of it is cache kept at rest.
        self.report({"total": 600}, {"total": 900, "held": 500})
        req = _req(bootstrap_room=7, input_ids=[0] * 100)
        self.ctl.dispatching_with_trace(req)
        self.stage.send_multipart.assert_called_once_with(
            [WATCH, b"7", b"10.0.0.9", b"5555"], flags=zmq.NOBLOCK
        )
        self.binder.poll()
        self.assertEqual(self.sent(0) + self.sent(1), [])
        self.prefill_reports(7)
        self.assertEqual((self.sent(0), self.sent(1)), ([], [req]))
        # Another PP stage's notice of the same room binds nothing more.
        self.prefill_reports(7)
        self.assertEqual(self.sent(0) + self.sent(1), [req])

    def test_back_to_back_binds_count_until_the_rank_ingests_them(self):
        first, second = (_req(bootstrap_room=r, input_ids=[0] * 600) for r in (1, 2))
        for req in (first, second):
            self.binder.arrive(req)
        self.prefill_reports(1)
        self.prefill_reports(2)
        self.assertEqual((self.sent(0), self.sent(1)), ([first], [second]))
        # Rank 0's snapshot counts the first (awaiting KV) and says it ingested it.
        self.report({"total": 600, "used": 0, "ingested": 1}, {})
        self.ctl.refresh_load_budget()
        budget = self.binder.budget
        self.assertEqual([budget.headroom(0), budget.headroom(1)], [400, 400])

    def test_second_giant_goes_to_the_rank_not_draining_for_the_first(self):
        # Rank 0 waits to admit a 500-token giant; neither rank fits another.
        self.report({"total": 1300, "used": 800}, {"total": 700})
        giant = _req(bootstrap_room=3, input_ids=[0] * 400)
        self.binder.arrive(giant)
        self.prefill_reports(3)
        self.assertEqual(self.sent(1), [giant])

    def test_rank_with_retracted_requests_comes_after_ranks_that_can_admit(self):
        # Rank 0 has more room, but preallocates nothing while a request is retracted.
        self.report({"total": 100, "retracted": 1}, {"total": 900})
        req = _req(bootstrap_room=11, input_ids=[0] * 10)
        self.binder.arrive(req)
        self.prefill_reports(11)
        self.assertEqual((self.sent(0), self.sent(1)), ([], [req]))

    def test_prefill_failure_binds_for_the_rank_to_report_it(self):
        self.report({}, {"total": 100})
        req = _req(bootstrap_room=4, input_ids=[0] * 10)
        self.binder.arrive(req)
        self.prefill_reports(4, KVPoll.Failed)
        self.assertEqual(self.sent(0), [req])

    def test_hold_timeout_binds_for_the_rank_to_time_out(self):
        self.binder.hold_timeout_s = 0.0
        req = _req(bootstrap_room=5, input_ids=[0] * 10)
        self.binder.arrive(req)
        self.binder.poll()
        self.assertEqual(self.sent(0) + self.sent(1), [req])

    def test_abort_of_held_request_reaches_its_rank_after_ingest(self):
        self.report({"total": 100}, {})
        req = _req(bootstrap_room=6, input_ids=[0] * 10, rid="gone")
        self.binder.arrive(req)
        abort = AbortReq(rid="gone")
        self.ctl._request_dispatcher(abort)
        # Forwarded as today, and the held request bound so its rank can abort it.
        self.assertEqual((self.sent(0), self.sent(1)), ([abort], [req]))
        self.binder.poll()
        self.assertEqual(self.sent(0), [abort])
        self.report({"total": 100}, {"total": 10, "ingested": 1})
        self.binder.poll()
        copy = self.sent(0)[1]
        self.assertEqual((copy.rid, copy.abort_all), ("gone", False))
        self.binder.poll()
        self.assertEqual(len(self.sent(0)), 2)

    def test_abort_reaches_requests_waiting_for_the_prefill_route(self):
        self.report({"total": 100}, {})
        self.binder._fetcher = MagicMock(submit=MagicMock(return_value=Future()))
        wa, wb = (
            _req(bootstrap_room=r, input_ids=[0] * 10, rid=rid, bootstrap_port=9001)
            for r, rid in ((14, "wa"), (15, "wb"))
        )
        held = _req(bootstrap_room=16, input_ids=[0] * 10, rid="held")
        for req in (wa, wb, held):
            self.binder.arrive(req)
        self.assertEqual(self.sent(0) + self.sent(1), [])
        abort = AbortReq(rid="wa")
        self.ctl._request_dispatcher(abort)
        self.assertEqual((self.sent(0), self.sent(1)), ([abort], [wa]))
        self.assertEqual(self.binder._route_waiters["prefill:9001"], [(wb, ANY)])
        abort_all = AbortReq(abort_all=True)
        self.ctl._request_dispatcher(abort_all)
        self.assertEqual(self.sent(0), [abort, abort_all])
        self.assertCountEqual(self.sent(1), [wa, wb, held])
        self.assertEqual(self.binder._held, {})
        self.assertEqual(self.binder._route_waiters["prefill:9001"], [])
        # Each bound request gets its own abort once its rank has ingested it.
        copies = {(a.rid, a.abort_all) for _, _, a in self.binder._aborts}
        self.assertEqual(copies, {("wa", False), ("wb", False), ("held", False)})

    def test_hold_timeout_binds_every_expired_request_in_arrival_order(self):
        self.binder.hold_timeout_s = 5.0
        reqs = [
            _req(bootstrap_room=r, input_ids=[0] * 10, rid=f"h{r}")
            for r in (17, 18, 19)
        ]
        for req in reqs:
            self.binder.arrive(req)
        now = time.monotonic()
        for room, age in ((17, 9.0), (18, 6.0), (19, 1.0)):
            self.binder._held[room] = (self.binder._held[room][0], now - age)
        self.binder._expire_holds(now)
        self.assertCountEqual(self.sent(0) + self.sent(1), reqs[:2])
        self.assertEqual(list(self.binder._held), [19])

    def test_duplicate_room_binds_the_held_request_too(self):
        # Prefill tells the watcher about one request per room; neither may wait
        # for a notice that never comes.
        first, second = (
            _req(bootstrap_room=12, input_ids=[0] * 10, rid=rid)
            for rid in ("first", "second")
        )
        self.binder.arrive(first)
        self.binder.arrive(second)
        self.assertCountEqual(self.sent(0) + self.sent(1), [first, second])
        self.assertEqual(self.binder._held, {})

    def test_rank_without_the_flag_stops_the_controller_before_any_request(self):
        # Flag drift: one decode node runs without SGLANG_DISAGG_DECODE_LATE_BIND.
        self.report({}, {})
        loads = self.ctl.load_snapshot_reader.read_all.return_value
        loads[1] = msgspec.structs.replace(loads[1], late_bind=None)
        with self.assertRaisesRegex(RuntimeError, "SGLANG_DISAGG_DECODE_LATE_BIND"):
            self.binder.poll()

    def test_logs_held_requests_at_most_every_ten_seconds(self):
        self.binder.arrive(_req(bootstrap_room=13, input_ids=[0] * 10))
        with self.assertLogs(dpc_module.logger, "INFO") as logs:
            self.binder.poll()
            self.binder._next_sweep = 0.0
            self.binder.poll()
        held = [line for line in logs.output if "LATE_BIND held=" in line]
        self.assertEqual(len(held), 1)
        self.assertIn("LATE_BIND held=1 oldest_s=", held[0])

    def test_ranks_publishing_their_admission_test_bind_by_need(self):
        # SGLANG_DISAGG_DECODE_OUTPUT_RESERVE: rank 0 has more headroom, but it
        # expects 300 output tokens per request where rank 1 expects 50.
        self.report(
            {"committed": 500, "mean": 300, "extra": 2},
            {"committed": 550, "mean": 50, "extra": 2},
        )
        req = _req(bootstrap_room=20, input_ids=[0] * 100)
        req.sampling_params = SimpleNamespace(max_new_tokens=1000, ignore_eos=False)
        self.binder.arrive(req)
        self.prefill_reports(20)
        self.assertEqual((self.sent(0), self.sent(1)), ([], [req]))
        self.assertEqual(self.binder.budget.headroom(1), 450 - (100 + 50 + 2))
        # A forced request needs its whole limit on either rank.
        forced = _req(bootstrap_room=21, input_ids=[0] * 100)
        forced.sampling_params = SimpleNamespace(max_new_tokens=200, ignore_eos=True)
        self.binder.arrive(forced)
        self.prefill_reports(21)
        self.assertEqual(self.sent(0), [forced])
        self.assertEqual(self.binder.budget.headroom(0), 500 - (100 + 200 + 2))

    def test_decode_yield_ties_go_to_kv_free_of_cache_then_round_robin(self):
        # SGLANG_ENABLE_DISAGG_DECODE_YIELD counts KV at rest as headroom, so
        # idle ranks tie. Rank 0 first holds more KV at rest, then both hold the same.
        used = [(600, 300), (300, 300), (300, 300)]
        for decode_yield, expected in ((False, [0, 0, 0]), (True, [1, 0, 1])):
            with envs.SGLANG_ENABLE_DISAGG_DECODE_YIELD.override(decode_yield):
                budget = HeadroomBudget(2)
            self.ctl.dp_budget = self.binder.budget = budget
            ranks = []
            for i, pair in enumerate(used):
                self.report(
                    *(
                        dict(committed=0, mean=10, extra=0, used=u, ingested=sent)
                        for u, sent in zip(pair, budget.sent)
                    )
                )
                room = 40 + 10 * decode_yield + i
                req = _req(bootstrap_room=room, input_ids=[0] * 100)
                req.sampling_params = SimpleNamespace(
                    max_new_tokens=10, ignore_eos=False
                )
                self.binder.arrive(req)
                self.prefill_reports(room)
                ranks.append(0 if req in self.sent(0) else 1)
            self.assertEqual(ranks, expected, f"{decode_yield=}")

    def test_forced_request_need_is_clamped_like_the_rank(self):
        # The rank's scheduler clamps max_new_tokens to max_req_len - input - 1.
        self.report(
            {"committed": 0, "mean": 300, "extra": 79, "max_req_len": 600},
            {"committed": 0, "mean": 300, "extra": 79, "max_req_len": 999},
        )
        self.ctl.refresh_load_budget()
        budget = self.binder.budget
        for max_new_tokens in (None, 1 << 20):
            req = _req(bootstrap_room=22, input_ids=[0] * 100)
            req.sampling_params = SimpleNamespace(
                max_new_tokens=max_new_tokens, ignore_eos=True
            )
            self.assertEqual(budget.need(0, 100, req), 100 + 499 + 79)
            # Never more than the rank holds, so it can still bind there.
            self.assertEqual(budget.need(1, 100, req), 1000)

    def test_routed_request_is_counted_until_ingested(self):
        self.ctl.refresh_load_budget()
        self.ctl.dispatching_with_trace(_req(routed_dp_rank=1, input_ids=[0] * 300))
        self.assertEqual(len(self.sent(1)), 1)
        self.assertEqual(self.binder.budget.headroom(1), 700)

    def test_requests_prefill_cannot_report_bind_at_arrival(self):
        warmup = _req(bootstrap_room=0, input_ids=[0] * 10, bootstrap_host="2.2.2.2")
        self.ctl.dispatching_with_trace(warmup)
        self.binder._routes["prefill:8998"] = None  # prefill allocates early
        req = _req(bootstrap_room=8, input_ids=[0] * 10)
        self.ctl.dispatching_with_trace(req)
        self.assertEqual(self.sent(0) + self.sent(1), [warmup, req])
        self.stage.send_multipart.assert_not_called()

    def test_first_request_fetches_the_prefill_route_off_the_loop(self):
        stage = self.ctl.context.socket(zmq.PULL)
        port = stage.bind_to_random_port("tcp://127.0.0.1")
        route = "http://prefill:9000/route?prefill_dp_rank={}&prefill_cp_rank={}&target_tp_rank={}&target_pp_rank={}"
        responses = {
            route.format(-1, -1, -1, -1): {
                "dp_size": 1,
                "pp_size": 1,
                "follow_bootstrap_room": True,
                "decode_allocation_policy": "prefill_complete",
            },
            route.format(0, 0, 0, 0): {"rank_ip": "127.0.0.1", "rank_port": port},
        }

        def get(url, timeout):
            return MagicMock(json=MagicMock(return_value=responses[url]))

        req = _req(bootstrap_room=9, input_ids=[0] * 10, bootstrap_port=9000)
        with patch.object(dpc_module.requests, "get", side_effect=get):
            self.binder.arrive(req)
            for _ in range(500):
                self.binder.poll()
                if stage.poll(10):
                    break
        self.assertEqual(stage.recv_multipart(), [WATCH, b"9", b"10.0.0.9", b"5555"])
        self.assertEqual(self.sent(0) + self.sent(1), [])

    def test_rank_counts_what_the_controller_sent(self):
        handled = []
        stats = DecodeLateBindStats(
            get_prealloc_queue=lambda: SimpleNamespace(
                queue=SimpleNamespace(items=lambda: [])
            ),
            get_running_reqs=lambda: [],
            get_held_tokens=lambda: 4096,
        )
        handle = stats.counting(handled.append)
        user, health = _req(rid="user"), _req(rid="HEALTH_CHECK_dispatch")
        handle(user)
        handle(health)
        self.assertEqual(handled, [user, health])
        load = _load(dp_rank=0, disaggregation=DisaggregationMetrics(mode="decode"))
        with self.assertLogs("sglang.srt.disaggregation.decode", "INFO") as logs:
            stats.on_publish(load)
        self.assertEqual(load.late_bind, LateBindMetrics(ingested=1, held_tokens=4096))
        self.assertIn("LATE_BIND queue dp=0 bound=0/0tok", logs.output[0])

    def test_rank_logs_its_queues_while_a_warmup_request_waits(self):
        # A fake-transfer (warmup) receiver has no init_time; the snapshot that
        # carries the counters must still go out.
        warmup = SimpleNamespace(
            req=SimpleNamespace(seqlen=4, bootstrap_host="2.2.2.2"),
            kv_receiver=object(),
            waiting_for_input=True,
            num_prealloc_overtakes=0,
        )
        stats = DecodeLateBindStats(
            get_prealloc_queue=lambda: SimpleNamespace(
                queue=SimpleNamespace(items=lambda: [warmup])
            ),
            get_running_reqs=lambda: [],
            get_held_tokens=lambda: 0,
        )
        load = _load(dp_rank=0, disaggregation=DisaggregationMetrics(mode="decode"))
        with self.assertLogs("sglang.srt.disaggregation.decode", "INFO") as logs:
            stats.on_publish(load)
        self.assertIn("bound=1/4tok ready=1/4tok", logs.output[0])
        self.assertEqual(load.late_bind, LateBindMetrics(ingested=0, held_tokens=0))


if __name__ == "__main__":
    unittest.main()
