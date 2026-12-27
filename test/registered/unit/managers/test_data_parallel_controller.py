"""DPBudget + DataParallelController dispatch tests.

The e2e counterpart, over the real scheduler load-report path, is
test/registered/disaggregation/test_disaggregation_dp_attention.py.

Fragility: scheduler tests bypass `DataParallelController.__init__` via `__new__` and
inject only the attrs the schedulers read (`workers`, `_active_workers`, `_draining_slots`,
`round_robin_counter`, `dp_budget`, `decode_placement`). `status` / `dp_active` /
`max_dp_size` are for `update_active_ranks`. Update `_make_controller` if a scheduler starts reading another
attr. `maybe_external_dp_rank_routing` is exercised as the real method, no mock. The
refresh-throttle tests inject `load_snapshot_reader` and `_last_refresh_time` on top of
those. The abort-route test also sets `control_message_step` and builds the real
dispatch table with `init_dispatcher`. The bind-at-landing tests also set `landing`,
`context`, `_prefill_sockets` and `recv_from_prefill`; their dispatch-number test runs
`Scheduler.process_input_requests` on a stub scheduler with a no-op dispatcher.
"""

import importlib
import threading
import time
import unittest
from array import array
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import msgspec.structs
import zmq

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.managers import io_struct
from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    DPBudget,
    DPRoutingUnavailable,
    LoadBalanceMethod,
    WorkerPortHandshake,
)
from sglang.srt.managers.dp_decode_placement import (
    DecodePlacementBudget,
    DecodeRebind,
    LandingBinder,
    decode_landing_from_env,
    landing_placement_from_env,
    rebind_endpoint,
    step_pick,
)
from sglang.srt.managers.io_struct import (
    AbortReq,
    ActiveRanksOutput,
    DecodeBootstrapEndpointsReq,
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.load_snapshot import LoadSnapshot
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams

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
    ctl._draining_slots = set()
    ctl.load_balance_method = LoadBalanceMethod.ROUND_ROBIN
    ctl.round_robin_counter = 0
    ctl.health_round_robin_counter = 0
    ctl.dp_budget = DPBudget(num_dp_ranks=num_dp_ranks)
    ctl.decode_placement = None
    return ctl


def _req(
    routed_dp_rank=None,
    bootstrap_room=None,
    input_ids=None,
    rid="USER",
    time_stats=None,
    input_embeds=None,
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
    )


class TestJoinerWorkerPortAdmission(CustomTestCase):
    def _launch_joiner(self, parallel, handshake, launch):
        controller = DataParallelController.__new__(DataParallelController)
        controller._receive_ports_as_client = MagicMock(return_value=handshake)
        controller.launch_tensor_parallel_group = launch
        execution = SimpleNamespace(
            moe=SimpleNamespace(is_ep_scale_joiner=True, is_ep_offset_joiner=True)
        )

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


class TestLocalKvHintSources(CustomTestCase):
    @staticmethod
    def _source(rank, block_size=64):
        return {
            "dp_rank": rank,
            "endpoint": f"tcp://127.0.0.1:{5557 + rank}",
            "topic": "kv",
            "block_size": block_size,
        }

    def test_scheduler_reports_backend_hint_sources_only_when_present(self):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

        hint = {
            "dp_rank": 0,
            "capabilities": ["router_hint"],
            "source_control_endpoint": "tcp://worker-a:29017",
        }
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.max_total_num_tokens = 64
        scheduler.max_req_len = 38
        scheduler.max_req_input_len = 32
        scheduler.startup_time = {}
        scheduler.page_size = 64
        scheduler.enable_hierarchical_cache = True
        scheduler.enable_unified_cache_external_linker = False
        for reported in (None, hint):
            with self.subTest(hint=reported is not None):
                cache = SimpleNamespace(
                    cache_controller=SimpleNamespace(
                        storage_backend=SimpleNamespace(
                            get_kv_hint_source=lambda r=reported: r
                        )
                    ),
                )
                cache.storage_kv_hint_sources = lambda c=cache: (
                    BasePrefixCache.storage_kv_hint_sources(c)
                )
                scheduler.tree_cache = cache
                with patch.object(Scheduler, "_hicache_l3_layout", return_value={}):
                    info = scheduler.get_init_info()
                if reported is None:
                    self.assertNotIn("kv_hint_sources", info)
                else:
                    self.assertEqual(info["kv_hint_sources"], [hint])

    def test_controller_collects_all_scheduler_sources(self):
        from sglang.srt.managers import data_parallel_controller as module

        controller = DataParallelController.__new__(DataParallelController)
        controller.env_lock = threading.Lock()
        controller._scheduler_init_info_lock = threading.Lock()
        controller._scheduler_init_infos = []
        controller.scheduler_procs = []
        controller.local_kv_hint_sources = []
        controller.run_scheduler_process_func = MagicMock()
        controller.attn_replica_size = 1
        controller.prelaunched_schedulers = None
        # TP8/DP4 over two nodes: this follower's four schedulers own ranks 2,3.
        readers = [
            MagicMock(
                recv=MagicMock(
                    return_value={
                        "max_total_num_tokens": 64,
                        "max_req_len": 38,
                        "max_req_input_len": 32,
                        "kv_hint_sources": [
                            {
                                "dp_rank": source["dp_rank"],
                                "capabilities": ["router_hint"],
                                "source_control_endpoint": source["endpoint"],
                            }
                            for source in sources
                        ],
                    }
                )
            )
            for sources in ([self._source(2)], [], [self._source(3)], [])
        ]
        with (
            get_context().override_server_args(
                tp_size=8,
                attn_dp_size=4,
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
            [source["dp_rank"] for source in controller.local_kv_hint_sources], [2, 3]
        )

    def _run_controller_process(self, *, hint_sources):
        from sglang.srt.managers import data_parallel_controller as module

        controller = SimpleNamespace(
            scheduler_procs=[],
            get_init_info=lambda: {
                "max_total_num_tokens": 64,
                "max_req_input_len": 32,
                "startup_time": {},
            },
            local_kv_hint_sources=hint_sources,
            event_loop=MagicMock(),
        )
        pipe = MagicMock()
        with (
            patch.object(module, "DataParallelController", return_value=controller),
            patch.object(module.setproctitle, "setproctitle"),
            patch.object(module.faulthandler, "enable"),
            patch.object(module, "kill_itself_when_parent_died"),
            patch.object(module.psutil, "Process"),
            patch.object(module, "load_plugins"),
            patch.object(module, "publish"),
            patch.object(module, "configure_logger"),
            patch.object(
                module,
                "get_observability",
                return_value=SimpleNamespace(enable_trace=False),
            ),
            patch.object(
                module, "get_parallel", return_value=SimpleNamespace(node_rank=0)
            ),
            patch.object(
                module,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(is_ep_scale_joiner=False)
                ),
            ),
        ):
            module.run_data_parallel_controller_process(MagicMock(), MagicMock(), pipe)
        return pipe.send.call_args.args[0]

    def test_controller_forwards_hint_sources(self):
        """An in-process engine discovers a backend's router sources."""
        info = self._run_controller_process(
            hint_sources=[{"dp_rank": 1}, {"dp_rank": 0}]
        )
        self.assertEqual(info["kv_hint_sources"], [{"dp_rank": 0}, {"dp_rank": 1}])

    def test_controller_reply_is_unchanged_without_backend_sources(self):
        info = self._run_controller_process(hint_sources=[])
        self.assertNotIn("kv_hint_sources", info)


class TestRayAttentionDpPortArgs(CustomTestCase):
    def test_scheduler_actors_share_the_launcher_instance_id(self):
        """Under DP attention every scheduler actor derives its own PortArgs but must
        keep the launcher's instance_id, which names the load-snapshot SHM file and
        the drain notification; this holds for both placement-group branches."""
        ray = ModuleType("ray")
        ray.remote = lambda cls: cls
        ray.get = lambda refs: []
        placement = ModuleType("ray.util.placement_group")
        placement.PlacementGroup = object
        strategies = ModuleType("ray.util.scheduling_strategies")
        strategies.PlacementGroupSchedulingStrategy = object
        stubs = {
            "ray": ray,
            "ray.util": ModuleType("ray.util"),
            "ray.util.placement_group": placement,
            "ray.util.scheduling_strategies": strategies,
        }
        parallel = SimpleNamespace(
            nnodes=1,
            attn_dp_enabled=True,
            tp_size=2,
            pp_size=1,
            attn_dp_size=2,
            attn_cp_size=1,
        )
        launcher_port_args = SimpleNamespace(
            nccl_port=1234,
            instance_id="launcher",
            detokenizer_ipc_name="detokenizer",
            tokenizer_ipc_name="tokenizer",
        )
        srt_package = importlib.import_module("sglang.srt")
        with patch.dict("sys.modules", stubs), patch.dict(vars(srt_package)):
            ray_dp = importlib.import_module("sglang.srt.ray.data_parallel_controller")
            for is_custom_pg in (False, True):
                with self.subTest(is_custom_pg=is_custom_pg):
                    controller = ray_dp.RayDataParallelController.__new__(
                        ray_dp.RayDataParallelController
                    )
                    controller.scheduler_actors = []
                    controller.event_loop_refs = []
                    controller.is_custom_pg = is_custom_pg
                    controller.bundle_for_node = [0]
                    controller.rank0_node_ip = "127.0.0.1"
                    controller.pg = object()
                    # Like the real init_new, each call mints a new instance_id.
                    rank_port_args = [
                        SimpleNamespace(instance_id=f"rank-{i}") for i in range(2)
                    ]
                    actor_port_args = []

                    def create_actor(**kwargs):
                        actor_port_args.append(kwargs["port_args"])
                        remote = SimpleNamespace(remote=lambda: None)
                        return SimpleNamespace(get_info=remote, run_event_loop=remote)

                    with (
                        patch.object(ray_dp, "get_parallel", return_value=parallel),
                        patch.object(
                            ray_dp,
                            "_calculate_rank_ranges",
                            return_value=(range(1), range(2), 1, 2),
                        ),
                        patch.object(ray_dp, "_compute_world_size", return_value=2),
                        patch.object(
                            ray_dp, "_resolve_bundle_indices", return_value=[0, 1]
                        ),
                        patch.object(
                            ray_dp.PortArgs, "init_new", side_effect=rank_port_args
                        ),
                        patch.object(
                            ray_dp, "_create_scheduler_actor", side_effect=create_actor
                        ),
                    ):
                        controller._launch_ray_tp_group(
                            SimpleNamespace(),
                            launcher_port_args,
                            dp_rank=None,
                            worker_ports=[7000, 7001],
                        )
                    self.assertEqual(
                        [args.instance_id for args in actor_port_args],
                        ["launcher", "launcher"],
                    )


class TestDPBudgetUpdateBudget(CustomTestCase):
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

    def test_batch_aborts_only_the_unroutable_item(self):
        """The batch itself has no rid, so aborting it would leave every item hanging."""
        for dispatch in ("dispatch_batch_generate", "dispatch_batch_embedding"):
            with self.subTest(dispatch=dispatch):
                ctl = self._make_traced_controller()
                reqs = [_req(rid=rid) for rid in ("a", "b", "c")]
                ctl.dispatching_with_trace = MagicMock(
                    side_effect=[None, DPRoutingUnavailable("retired"), None]
                )
                ctl._abort_undispatchable = MagicMock()
                getattr(ctl, dispatch)(reqs)
                self.assertEqual(ctl.dispatching_with_trace.call_count, 3)
                self.assertEqual(
                    ctl._abort_undispatchable.call_args_list,
                    [call(reqs[1], "retired")],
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


class TestDecodeRebind(CustomTestCase):
    """Re-bind at landing: a decode rank hands a request back by its last
    MLP-sync gather; the controller places it with a short ledger."""

    @staticmethod
    def _placement(num_dp_ranks, now):
        budget = DecodePlacementBudget(
            num_dp_ranks, req_cost_tokens=100, clock=lambda: now[0]
        )
        budget.update_budget(
            [
                _load(dp_rank=i, timestamp=1.0, num_context_tokens=0)
                for i in range(num_dp_ranks)
            ]
        )
        return budget

    def test_rank_hands_off_only_while_the_lightest_rank_stays_lighter(self):
        rebind = DecodeRebind(dp_rank=0, req_cost_tokens=100)
        no_gather = SimpleNamespace(num_reqs=None, context_tokens=None)
        self.assertIsNone(rebind.bounds(no_gather))
        rows = SimpleNamespace(num_reqs=[4, 2, 3], context_tokens=[600, 100, 500])
        floor, own = rebind.bounds(rows)
        self.assertEqual((floor, own), (300, 1000))
        self.assertEqual(rebind.loads, [1000, 300, 800])
        cost = rebind.cost(SimpleNamespace(origin_input_ids=[0] * 500))
        self.assertLessEqual(floor + cost, own, "600 more on rank 1 is still 900")
        cost = rebind.cost(SimpleNamespace(origin_input_ids=[0] * 700))
        self.assertGreater(floor + cost, own, "rank 1 would carry 1100")

    def test_hand_off_carries_origin_loads_prefill_rank_and_endpoint(self):
        sent = []
        rebind = DecodeRebind(dp_rank=2, req_cost_tokens=100, send=sent.append)
        rebind.bounds(SimpleNamespace(num_reqs=[1, 1, 3], context_tokens=[0, 0, 0]))
        recv_req = MagicMock()
        rebind.hand_off(recv_req, prefill_dp_rank=5, endpoint="10.0.0.3:7002")
        self.assertEqual(sent, [recv_req])
        self.assertEqual(recv_req.disagg_rebound_from, 2)
        self.assertEqual(recv_req.disagg_rebound_loads, [100, 100, 300])
        self.assertEqual(recv_req.disagg_prefill_dp_rank, 5)
        # The new rank takes the room over from this endpoint at the prefill.
        self.assertEqual(recv_req.disagg_bootstrap_by, "10.0.0.3:7002")
        recv_req.wrap_pickle_fields.assert_called_once_with()
        # A rank that does not talk to the controller only drops its copy.
        DecodeRebind(dp_rank=1, send=None).hand_off(
            MagicMock(), prefill_dp_rank=0, endpoint="10.0.0.1:7000"
        )

    def test_rebound_fields_survive_the_wire_and_default_to_none(self):
        def gen(**fields):
            return TokenizedGenerateReqInput(
                rid="r",
                input_text="",
                input_ids=array("q", [1, 2]),
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(),
                return_logprob=False,
                logprob_start_len=0,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
                **fields,
            )

        with patch.object(io_struct, "_USE_PICKLE_IPC", False):
            sent = msgpack_decode(
                msgpack_encode(
                    gen(
                        disagg_rebound_from=3,
                        disagg_rebound_loads=[7, 9],
                        dp_dispatch_seq=5,
                    )
                )
            )
            plain = msgpack_decode(msgpack_encode(gen()))
        self.assertEqual(
            (sent.disagg_rebound_from, sent.disagg_rebound_loads, sent.dp_dispatch_seq),
            (3, [7, 9], 5),
        )
        self.assertIsNone(plain.disagg_rebound_from)
        self.assertIsNone(plain.disagg_rebound_loads)
        self.assertIsNone(plain.dp_dispatch_seq)

    def test_endpoint_is_port_base_plus_two_on_the_tokenizer_host(self):
        self.assertEqual(rebind_endpoint("tcp://10.0.0.1:5000"), "tcp://10.0.0.1:5002")
        self.assertEqual(rebind_endpoint("tcp://[::1]:5000"), "tcp://[::1]:5002")

    def test_controller_places_by_gathered_load_and_spreads_a_burst(self):
        now = [10.0]
        budget = self._placement(4, now)
        loads = [1000, 300, 400, 900]
        # Origin 0: the lightest other rank takes it, then the ledger makes
        # rank 2 lighter for the next one inside the horizon.
        self.assertEqual(budget.place_rebound([0, 1, 2, 3], loads, 0, 50), 1)
        self.assertEqual(budget.place_rebound([0, 1, 2, 3], loads, 0, 50), 2)
        # Past the horizon the ledger is empty again.
        now[0] += budget.rebind_horizon_s + 1
        self.assertEqual(budget.place_rebound([0, 1, 2, 3], loads, 0, 50), 1)
        # No rank would carry less than the origin after taking it.
        self.assertEqual(budget.place_rebound([0, 1], [400, 300], 0, 50), 0)
        # A rank the request does not fit in is skipped: its KV pool, then its running cap.
        budget.cap_tokens[1] = 10
        self.assertEqual(budget.place_rebound([0, 1, 2], [1000, 0, 300], 0, 50), 2)
        budget.cap_tokens[1], budget.cap_reqs[2] = 0, budget.reqs[2]
        self.assertEqual(budget.place_rebound([0, 2, 3], [1000, 0, 0, 300], 0, 50), 3)

    def test_dispatch_rebound_ignores_the_routed_pin(self):
        ctl = _make_controller(num_dp_ranks=3)
        ctl.decode_placement = self._placement(3, [10.0])
        ctl.refresh_load_budget = MagicMock()
        req = _req(routed_dp_rank=0, input_ids=[0] * 50)
        req.disagg_rebound_from = 0
        req.disagg_rebound_loads = [1000, 800, 200]

        ctl.dispatch_rebound(req)

        ctl.refresh_load_budget.assert_called_once_with()
        ctl.workers[2].send_pyobj.assert_called_once()
        self.assertIs(ctl.workers[2].send_pyobj.call_args.args[0], req)
        ctl.workers[0].send_pyobj.assert_not_called()
        self.assertEqual(ctl.decode_placement.reqs[2], 1)


class TestDecodeBindAtLanding(CustomTestCase):
    """Bind at landing: the controller sends a decode room's BOOTSTRAP, holds the
    request and places it by step_pick when the prefill reports it ready."""

    ENDPOINTS = [("10.0.0.1", 9001), ("10.0.0.2", 9002)]

    @classmethod
    def _endpoints(cls):
        """Prefill p0:8998, DP rank 1 of 2, rooms follow the bootstrap room."""
        return DecodeBootstrapEndpointsReq(
            bootstrap_addr="p0:8998",
            prefill_dp_rank=1,
            endpoints=list(cls.ENDPOINTS),
            fan_in=2,
            dp_size=2,
            follow_bootstrap_room=True,
        )

    @staticmethod
    def _binder(now, timeout_s=30.0):
        return LandingBinder(("10.0.0.9", 7000), timeout_s, clock=lambda: now[0])

    @staticmethod
    def _gen(room, rid="r", **fields):
        return TokenizedGenerateReqInput(
            rid=rid,
            input_text="",
            input_ids=[0] * 50,
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(),
            return_logprob=False,
            logprob_start_len=0,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            bootstrap_host="p0",
            bootstrap_port=8998,
            bootstrap_room=room,
            **fields,
        )

    def _controller(self, now):
        ctl = _make_controller(num_dp_ranks=2)
        ctl.decode_placement = TestDecodeRebind._placement(2, now)
        ctl.refresh_load_budget = MagicMock()
        ctl.landing = self._binder(now)
        ctl.landing.learn(self._endpoints())
        ctl.context = MagicMock(name="context")
        ctl._prefill_sockets = {}
        ctl.recv_from_prefill = MagicMock()
        return ctl

    def test_step_pick_weighs_the_busiest_count_against_the_busiest_context(self):
        # J(r) = w * max_k n'_k + max_k c'_k: rank 0 900, rank 1 300 + 550 = 850.
        self.assertEqual(
            step_pick([0, 1], [100, 500], [3, 1], [0, 0], [0, 0], 50, 100), 1
        )
        tokens, reqs, caps = [100, 1000], [5, 1], [0, 0]
        # w = 1000: a 6th request on rank 0 costs 7000; 1200 tokens on rank 1, 6200.
        self.assertEqual(step_pick([0, 1], tokens, reqs, caps, caps, 200, 1000), 1)
        # w = 1: rank 0 costs 6 + 1000 = 1006; rank 1, 5 + 1200 = 1205.
        self.assertEqual(step_pick([0, 1], tokens, reqs, caps, caps, 200, 1), 0)

    def test_step_pick_ties_go_to_the_least_own_load_then_the_lower_rank(self):
        caps = [0, 0, 0]
        # Ranks 1 and 2 both leave J = 50 + 1000; rank 2's own load 190 < 280.
        self.assertEqual(
            step_pick([0, 1, 2], [1000, 200, 100], [5, 2, 3], caps, caps, 50, 10), 2
        )
        self.assertEqual(
            step_pick([2, 1], [1000, 100, 100], [5, 2, 2], caps, caps, 50, 10), 1
        )

    def test_step_pick_weighs_only_the_ranks_that_take_requests(self):
        """The controller passes its routable ranks: an inactive rank's loads are
        stale and a draining rank's leave."""
        caps = [0, 0, 0]
        # Rank 0 out: rank 1 leaves J = 300 + 300, rank 2 200 + 350.
        self.assertEqual(
            step_pick([1, 2], [5000, 100, 300], [20, 2, 1], caps, caps, 50, 100), 2
        )

    def test_step_pick_uses_a_rank_that_does_not_fit_only_when_none_fits(self):
        args = ([0, 1], [100, 500], [3, 1])
        # Rank 1, the objective's pick, would hold 550 tokens and a 2nd request.
        self.assertEqual(step_pick(*args, [0, 550], [0, 0], 50, 100), 1)
        self.assertEqual(step_pick(*args, [0, 520], [0, 0], 50, 100), 0)
        self.assertEqual(step_pick(*args, [0, 0], [0, 1], 50, 100), 0)
        # Rank 0 is full too: back to the objective.
        self.assertEqual(step_pick(*args, [120, 520], [0, 0], 50, 100), 1)
        self.assertEqual(step_pick(*args, [0, 0], [3, 1], 50, 100), 1)

    def test_step_pick_among_equal_steps_keeps_the_fullest_pool_from_growing(self):
        caps = [0, 0, 0, 0]
        idle = ([0, 1, 2, 3], [0, 0, 0, 0], [0, 0, 0, 0], caps, caps, 50, 100)
        # Equal steps: rank 0's held pages make it the fullest pool; rank 2 holds the least.
        self.assertEqual(step_pick(*idle, [900, 300, 0, 100]), 2)
        # The step still decides first: rank 0, the fullest pool, is the only cheaper step.
        self.assertEqual(
            step_pick([0, 1], [0, 0], [0, 4], caps[:2], caps[:2], 50, 100, [900, 0]), 0
        )

    def test_idle_landings_fill_every_pool_before_any_reaches_its_limit(self):
        """Prefill-only requests (one output token) leave each rank idle at every
        landing and their KV held: placement by pool, not by rank index."""
        budget = TestDecodeRebind._placement(4, [10.0])
        held = [0] * 4
        for i in range(40):
            budget.update_budget(
                [
                    _load(
                        dp_rank=r,
                        timestamp=11.0 + i,
                        num_context_tokens=0,
                        num_total_tokens=held[r],
                        last_dispatch_seq=budget.dispatched[r],
                    )
                    for r in range(4)
                ]
            )
            held[budget.place_at_landing([0, 1, 2, 3], 90)] += 90
        self.assertEqual(held, [900] * 4)

    def test_place_at_landing_records_each_pick_in_the_ledger(self):
        budget = TestDecodeRebind._placement(2, [10.0])
        # Idle ranks tie to rank 0; the ledger then makes rank 1 the cheaper step.
        self.assertEqual(budget.place_at_landing([0, 1], 50), 0)
        self.assertEqual(budget.place_at_landing([0, 1], 50), 1)
        self.assertEqual((budget.reqs, budget.tokens), ([1, 1], [50, 50]))
        self.assertEqual(list(budget.inflight[1]), [(10.0, 50, 1)])

    def test_requests_held_without_their_kv_add_no_step_work(self):
        """Rank 0 runs 2 and holds 15 requests dispatched on their waiting timeout,
        whose KV has not landed; rank 1 runs 3. The step reads rank 0's 2."""
        budget = TestDecodeRebind._placement(2, [10.0])
        held = dict(num_running_reqs=2, num_waiting_reqs=15, num_context_tokens=200)
        busy = dict(num_running_reqs=3, num_context_tokens=300)
        budget.update_budget(
            [
                _load(dp_rank=0, timestamp=10.0, num_context_reqs=2, **held),
                _load(dp_rank=1, timestamp=10.0, **busy),
            ]
        )
        self.assertEqual((budget.reqs, budget.tokens), ([2, 3], [200, 300]))
        self.assertEqual(budget.place_at_landing([0, 1], 50), 0)
        # A scheduler that reports no count: running plus queued, as before.
        budget.update_budget([_load(dp_rank=0, timestamp=11.0, **held)])
        self.assertEqual(budget.reqs[0], 17)

    @staticmethod
    def _snapshot(budget, timestamp, held, last):
        """Rank 0 reports ``held`` context tokens per request and its last dispatch
        number; returns the numbers left in its ledger and its budgeted load."""
        budget.update_budget(
            [
                _load(
                    dp_rank=0,
                    timestamp=timestamp,
                    num_running_reqs=len(held),
                    num_context_tokens=sum(held),
                    last_dispatch_seq=last,
                )
            ]
        )
        seqs = [seq for _, _, seq in budget.inflight[0]]
        return seqs, budget.reqs[0], budget.tokens[0]

    def test_snapshot_drops_exactly_the_ledger_entries_its_rank_received(self):
        budget = TestDecodeRebind._placement(2, [10.0])
        for tokens in (10, 20, 30):
            budget.record(0, tokens)
        # 60 ms on, the rank holds the first two: counted once, not again in the ledger.
        self.assertEqual(self._snapshot(budget, 10.06, [10, 20], 2), ([3], 3, 60))
        # The number, not the clock, says what the loads hold.
        self.assertEqual(self._snapshot(budget, 99.0, [10, 20], 2), ([3], 3, 60))
        self.assertEqual(self._snapshot(budget, 99.5, [10, 20, 30], 3), ([], 3, 60))
        self.assertEqual((budget.reqs[1], budget.tokens[1]), (0, 0))

    def test_a_request_lost_on_the_way_drops_with_the_next_number_received(self):
        budget = TestDecodeRebind._placement(2, [10.0])
        for _ in range(6):
            budget.record(0, 10)
        self.assertEqual(self._snapshot(budget, 10.1, [10] * 4, 4), ([5, 6], 6, 60))
        # 5 never reached the rank; 6 did, and its loads hold no 5.
        self.assertEqual(self._snapshot(budget, 10.2, [10] * 5, 6), ([], 5, 50))

    def test_a_scheduler_that_starts_over_keeps_the_ledger_bounded(self):
        """A restarted or re-activated scheduler reports 0 until a numbered request
        reaches it, then that request's number."""
        budget = TestDecodeRebind._placement(2, [10.0])
        for _ in range(3):
            budget.record(0, 10)
        self.assertEqual(self._snapshot(budget, 11.0, [10] * 3, 3), ([], 3, 30))
        for _ in range(3):
            budget.record(0, 10)
        # 4 and 5 went to the old process; the new one holds nothing yet.
        self.assertEqual(self._snapshot(budget, 12.0, [], 0), ([4, 5, 6], 3, 30))
        # 6 reached it: what the old process lost leaves with it.
        self.assertEqual(self._snapshot(budget, 13.0, [10], 6), ([], 1, 10))
        self.assertEqual(budget.inflight_tokens[0], 0)

    def test_snapshot_without_a_dispatch_number_expires_the_ledger_after_the_margin(
        self,
    ):
        """A scheduler that reports no number (an older one): by time, as before."""
        budget = TestDecodeRebind._placement(2, [10.0])
        budget.record(0, 10)
        held = dict(dp_rank=0, num_running_reqs=1, num_context_tokens=10)
        budget.update_budget([_load(timestamp=10.0 + budget.margin_s - 0.01, **held)])
        self.assertEqual((budget.reqs[0], budget.tokens[0]), (2, 20))
        budget.update_budget([_load(timestamp=10.0 + budget.margin_s, **held)])
        self.assertEqual((budget.reqs[0], budget.tokens[0]), (1, 10))
        self.assertEqual(list(budget.inflight[0]), [])

    @staticmethod
    def _rank_last_seq(received):
        """The number a decode rank reports once its scheduler took ``received`` in."""
        scheduler = object.__new__(Scheduler)
        scheduler.scheduler_stage_metrics = None
        scheduler.session_controller = SimpleNamespace(maybe_reap=MagicMock())
        scheduler._request_dispatcher = MagicMock(return_value=None)
        scheduler.flush_wrapper = SimpleNamespace(check_pending=MagicMock())
        scheduler.external_corpus_manager = None
        # Busy: it skips health checks without running them.
        scheduler.is_fully_idle = MagicMock(return_value=False)
        scheduler.return_health_check_ipcs = []
        with get_context().override_server_args():
            scheduler.process_input_requests(received)
        return scheduler.last_dispatch_seq

    def test_every_placed_request_carries_its_number_and_ranks_report_the_last(self):
        """Every path that sends a rank a request numbers it for that rank and stamps
        the number on it; the rank reports the last number it received. Health
        checks and aborts carry none."""
        now = [100.0]
        ctl = self._controller(now)
        ctl.control_message_step = 1
        ctl.init_dispatcher()
        for room in (7, 9, 11, 13):
            ctl.landing.hold(self._gen(room, rid=f"held-{room}"))
        # Placed at arrival: no rank has told prefill DP rank 0's endpoints.
        ctl.total_tokens_scheduler(self._gen(8))
        # A held request goes to a rank ahead of its abort.
        ctl._request_dispatcher(AbortReq(rid="held-13"))
        now[0] = 130.0  # room 11 times out
        ctl.recv_from_prefill.recv_multipart.side_effect = [
            [b"7", b"2", b"0"],  # lands
            [b"9", b"0", b"0", b"boom"],  # bootstrapped
            [b"7", b"4", b"0"],  # dropped: room 7's rank takes it over
            zmq.Again(),
        ]
        ctl.poll_prefill_messages()
        # Without the binder: the frontend's pin, a placement and a re-bind.
        ctl.landing = None
        ctl.total_tokens_scheduler(self._gen(20, routed_dp_rank=1))
        ctl.total_tokens_scheduler(self._gen(21))
        rebound = self._gen(22, disagg_rebound_from=0, disagg_rebound_loads=[900, 100])
        ctl.dispatch_rebound(rebound)
        for i in range(2):
            health = self._gen(None, rid=f"{HEALTH_CHECK_RID_PREFIX}-{i}")
            ctl.dispatch_health_check(health)

        budget = ctl.decode_placement
        received = [
            [c.args[0] for c in w.send_pyobj.call_args_list] for w in ctl.workers
        ]
        kinds = [type(m).__name__ for msgs in received for m in msgs]
        # 8 placed requests, 2 health checks and the abort on each rank.
        self.assertEqual((len(kinds), kinds.count("AbortReq")), (12, 2))
        self.assertEqual(sum(budget.dispatched), 8)
        stamps = [
            [
                m.dp_dispatch_seq
                for m in msgs
                if isinstance(m, TokenizedGenerateReqInput)
            ]
            for msgs in received
        ]
        self.assertEqual(sum(s.count(None) for s in stamps), 2)
        for rank, msgs in enumerate(received):
            last = self._rank_last_seq(msgs)
            numbered = list(range(1, budget.dispatched[rank] + 1))
            with self.subTest(rank=rank):
                self.assertEqual([s for s in stamps[rank] if s is not None], numbered)
                self.assertEqual(last, budget.dispatched[rank])
                self.assertEqual([seq for _, _, seq in budget.inflight[rank]], numbered)
            budget.update_budget(
                [_load(dp_rank=rank, timestamp=now[0], last_dispatch_seq=last)]
            )
        self.assertEqual(budget.inflight_tokens, [0, 0])
        self.assertEqual([len(ledger) for ledger in budget.inflight], [0, 0])

    def test_a_pin_to_a_rank_that_takes_no_requests_is_refused_unnumbered(self):
        ctl = self._controller([10.0])
        ctl.landing = None
        ctl._draining_slots = {1}
        with self.assertRaises(DPRoutingUnavailable):
            ctl.total_tokens_scheduler(self._gen(5, routed_dp_rank=1))
        ctl.workers[1].send_pyobj.assert_not_called()
        self.assertEqual(ctl.decode_placement.dispatched, [0, 0])

    def test_hold_waits_until_a_rank_told_the_prefills_endpoints(self):
        binder = self._binder([100.0])
        req = self._gen(7)
        self.assertIsNone(binder.hold(req))
        self.assertIsNone(req.disagg_prefill_dp_rank)
        binder.learn(self._endpoints())
        self.assertEqual(binder.hold(req), (self.ENDPOINTS, 2))
        self.assertEqual(req.disagg_prefill_dp_rank, 1)  # room 7 % dp_size 2
        # Already held; prefill DP rank 0 (room 8) is unknown; no room at all.
        self.assertIsNone(binder.hold(self._gen(7)))
        self.assertIsNone(binder.hold(self._gen(8)))
        self.assertIsNone(binder.hold(self._gen(None)))
        # A prefill DP rank the frontend named wins over the room.
        self.assertIsNotNone(binder.hold(self._gen(8, disagg_prefill_dp_rank=1)))

    def test_plain_ready_lands_and_any_other_message_bootstraps(self):
        now = [100.0]
        binder = self._binder(now)
        binder.learn(self._endpoints())
        land, failed, keyed = self._gen(7), self._gen(9), self._gen(11)
        for req in (land, failed, keyed):
            binder.hold(req)
        now[0] = 104.0

        self.assertIs(binder.on_message([b"7", b"2", b"0", b""]), land)
        self.assertIs(binder.on_message([b"9", b"0", b"0", b"boom"]), failed)
        ready_with_key = [b"11", b"2", b"0", b"WINDOW_KEY", b"k"]
        self.assertIs(binder.on_message(ready_with_key), keyed)
        self.assertEqual((binder.counts["land"], binder.counts["bootstrapped"]), (1, 2))

        self.assertEqual(
            (land.disagg_bootstrap_by, land.disagg_bootstrap_age_s, land.disagg_landed),
            ("10.0.0.9:7000", 4.0, True),
        )
        for req in (failed, keyed):
            self.assertEqual(
                (req.disagg_bootstrap_by, req.disagg_landed), ("10.0.0.9:7000", False)
            )
        self.assertEqual((binder.held, binder.held_rid), ({}, {}))

    def test_dispatched_room_forwards_nothing(self):
        """Its rank takes the room over at the prefill (REBIND), which resends
        there what the room still needs; the controller forwards nothing."""
        binder = self._binder([100.0])
        binder.learn(self._endpoints())
        binder.hold(self._gen(7))
        binder.on_message([b"7", b"2", b"0"])

        for late in (
            [b"7", b"2", b"1"],
            [b"7", b"4", b"0"],
            [b"ABORT_ACK", b"7", b"8", b"REQUEST", b"EAGER_RECOMPUTE"],
            [b"8", b"0", b"0"],
            [b"BOOTSTRAP"],
        ):
            self.assertIsNone(binder.on_message(late))
        counts = binder.counts
        self.assertEqual((counts["land"], counts["dropped"]), (1, 4))
        self.assertNotIn("relay", counts)

    def test_expired_releases_rooms_held_past_the_waiting_timeout(self):
        now = [100.0]
        binder = self._binder(now, timeout_s=30.0)
        binder.learn(self._endpoints())
        late, landed = self._gen(7), self._gen(9)
        binder.hold(late)
        binder.hold(landed)
        binder.on_message([b"9", b"2", b"0"])
        now[0] = 120.0
        again = self._gen(9)  # the landed room, held again
        binder.hold(again)

        now[0] = 129.0
        self.assertEqual(binder.expired(), [])
        now[0] = 130.0
        self.assertEqual(binder.expired(), [late])
        self.assertEqual(
            (late.disagg_bootstrap_age_s, late.disagg_landed), (30.0, False)
        )
        now[0] = 150.0
        self.assertEqual(binder.expired(), [again])

    def test_take_releases_held_requests_an_abort_names(self):
        binder = self._binder([100.0])
        binder.learn(self._endpoints())
        a1, a2, b1 = (
            self._gen(7, rid="a-1"),
            self._gen(9, rid="a-2"),
            self._gen(11, rid="b-1"),
        )
        for req in (a1, a2, b1):
            binder.hold(req)

        self.assertEqual(binder.take(AbortReq(rid="a-")), [a1, a2])
        self.assertEqual(binder.take(AbortReq(rid="a-")), [])
        self.assertEqual(binder.take(AbortReq(abort_all=True)), [b1])
        self.assertEqual(
            [(r.disagg_bootstrap_by, r.disagg_landed) for r in (a1, b1)],
            [("10.0.0.9:7000", False)] * 2,
        )
        self.assertEqual((binder.held, binder.held_rid), ({}, {}))

    def _pp4(self, now, after_all=True):
        """A binder that knows prefill p0's DP rank 1 as 4 PP stages (prefill ranks 0-3)."""
        env = {"MSPARK_DP_LAND_AFTER_ALL_STAGES": "1" if after_all else "0"}
        with patch.dict("os.environ", env):
            binder = self._binder(now)
        binder.learn(
            DecodeBootstrapEndpointsReq(
                bootstrap_addr="p0:8998",
                prefill_dp_rank=1,
                endpoints=[(f"10.0.0.{i}", 9000 + i) for i in range(4)],
                fan_in=1,
                dp_size=2,
                follow_bootstrap_room=True,
            )
        )
        return binder

    @staticmethod
    def _ready(room, rank):
        return [str(room).encode(), b"2", str(rank).encode(), b""]

    def assert_no_room_state(self, binder):
        self.assertEqual((binder.held, binder.held_rid, binder.reported), ({}, {}, {}))

    def test_after_all_stages_lands_on_the_last_distinct_stage(self):
        now = [100.0]
        binder = self._pp4(now)
        req = self._gen(7)
        self.assertEqual(len(binder.hold(req)[0]), 4)
        now[0] = 101.0
        for rank in (0, 1, 1, 2):  # stage 1 reports twice
            self.assertIsNone(binder.on_message(self._ready(7, rank)))
            now[0] += 0.25
        self.assertIs(binder.on_message(self._ready(7, 3)), req)

        self.assertEqual((req.disagg_landed, req.disagg_bootstrap_age_s), (True, 2.0))
        counts = binder.counts
        self.assertEqual(
            (counts["land"], counts["waiting"], counts["wait_ms"]), (1, 4, 1000)
        )
        self.assert_no_room_state(binder)
        # A later stage's report for the dispatched room is dropped.
        self.assertIsNone(binder.on_message(self._ready(7, 3)))
        self.assertEqual(counts["dropped"], 1)

    def test_after_all_stages_any_other_message_bootstraps_at_once(self):
        """A failure or an eager-recompute control from any stage, one that
        reported ready or not, releases the room as bootstrapped."""
        now = [100.0]
        binder = self._pp4(now)
        failed, failed_ready, recompute = self._gen(7), self._gen(9), self._gen(11)
        for req in (failed, failed_ready, recompute):
            binder.hold(req)
            for rank in (0, 1):
                binder.on_message(self._ready(req.bootstrap_room, rank))
        now[0] = 100.5

        self.assertIs(binder.on_message([b"7", b"0", b"3", b"boom"]), failed)
        self.assertIs(binder.on_message([b"9", b"0", b"1", b"boom"]), failed_ready)
        control = [b"ABORT_ACK", b"11", b"8", b"REQUEST", b"EAGER_RECOMPUTE"]
        self.assertIs(binder.on_message(control), recompute)
        self.assertEqual(
            [r.disagg_landed for r in (failed, failed_ready, recompute)], [False] * 3
        )
        counts = binder.counts
        self.assertEqual(
            (counts["bootstrapped"], counts["waiting"], counts["wait_ms"]), (3, 6, 1500)
        )
        self.assert_no_room_state(binder)

    def test_after_all_stages_timeout_and_abort_release_partial_reports(self):
        now = [100.0]
        binder = self._pp4(now)
        late, aborted = self._gen(7, rid="late"), self._gen(9, rid="aborted")
        for req in (late, aborted):
            binder.hold(req)
            for rank in (0, 2, 3):
                binder.on_message(self._ready(req.bootstrap_room, rank))
        now[0] = 110.0
        self.assertEqual(binder.take(AbortReq(rid="aborted")), [aborted])
        now[0] = 130.0
        self.assertEqual(binder.expired(), [late])

        self.assertEqual([r.disagg_landed for r in (late, aborted)], [False, False])
        self.assertEqual(binder.counts["wait_ms"], 10_000 + 30_000)
        self.assert_no_room_state(binder)

    def test_without_after_all_stages_the_first_report_lands(self):
        binder = self._pp4([100.0], after_all=False)
        req = self._gen(7)
        binder.hold(req)
        self.assertIs(binder.on_message(self._ready(7, 2)), req)
        self.assertTrue(req.disagg_landed)
        self.assertEqual((binder.counts["waiting"], binder.counts["wait_ms"]), (0, 0))
        self.assert_no_room_state(binder)

    def test_after_all_stages_needs_bind_at_landing(self):
        env = {
            "MSPARK_DP_LAND_AFTER_ALL_STAGES": "1",
            "SGLANG_DP_DECODE_BIND_AT_LANDING": "0",
        }
        with patch.dict("os.environ", env), self.assertRaises(ValueError):
            decode_landing_from_env()
        env["SGLANG_DP_DECODE_BIND_AT_LANDING"] = "1"
        with patch.dict("os.environ", env):
            self.assertIsNotNone(decode_landing_from_env())

    def _when_room(self, now, timeout_s=30.0):
        with patch.dict("os.environ", {"MSPARK_DP_BIND_WHEN_ROOM": "1"}):
            binder = self._binder(now, timeout_s)
        binder.learn(self._endpoints())
        return binder

    def _land(self, binder, room, tokens=50, rid=None):
        """Hold a request of ``tokens`` for odd ``room`` (prefill DP rank 1) and report it ready."""
        req = self._gen(room, rid=rid or f"r{room}")
        req.input_ids = [0] * tokens
        binder.hold(req)
        return req, binder.on_message([str(room).encode(), b"2", b"0"])

    @staticmethod
    def _fill(budget, timestamp, *context):
        """Rank r reports ``context[r]`` tokens, no running request and every dispatch received."""
        budget.update_budget(
            [
                _load(
                    dp_rank=r,
                    timestamp=timestamp,
                    num_context_tokens=c,
                    num_context_reqs=0,
                    last_dispatch_seq=budget.dispatched[r],
                )
                for r, c in enumerate(context)
            ]
        )

    def test_bind_when_room_off_releases_at_landing_as_before(self):
        """Off: same picks and counters as today; on, with room on every rank, the same picks."""
        sent = []
        for env in ({}, {"MSPARK_DP_BIND_WHEN_ROOM": "1"}):
            now = [100.0]
            ctl = self._controller(now)
            with patch.dict("os.environ", env):
                ctl.landing = self._binder(now)
            ctl.landing.learn(self._endpoints())
            reqs = [self._gen(room, rid=f"r{room}") for room in (7, 9, 11, 13, 15)]
            for req in reqs:
                ctl.landing.hold(req)
            ctl.recv_from_prefill.recv_multipart.side_effect = [
                [str(r.bootstrap_room).encode(), b"2", b"0"] for r in reqs
            ] + [zmq.Again()]
            ctl.poll_prefill_messages()
            sent.append(
                [
                    [c.args[0].rid for c in w.send_pyobj.call_args_list]
                    for w in ctl.workers
                ]
            )
            self.assertEqual(len(ctl.landing.landed), 0)
        self.assertEqual(sent[0], [["r7", "r11", "r15"], ["r9", "r13"]])
        self.assertEqual(sent[1], sent[0])
        binder = self._binder([100.0])
        binder.learn(self._endpoints())
        req, released = self._land(binder, 7)
        self.assertIs(released, req)
        self.assertNotIn("bound", binder.counts)

    def test_bind_when_room_waits_until_a_finish_frees_a_rank(self):
        now = [100.0]
        binder = self._when_room(now)
        budget = TestDecodeRebind._placement(2, now)
        # 4000 + 50 + 512 > 4096 on rank 0; rank 1 has room.
        self._fill(budget, 2.0, 4000, 0)
        req, released = self._land(binder, 7)
        self.assertIsNone(released)
        self.assertEqual(binder.drain(budget, [0, 1]), [(req, 1)])
        self.assertTrue(req.disagg_landed)
        # Both full: it waits, and a pass with no change keeps it.
        self._fill(budget, 3.0, 4000, 4000)
        waiting, _ = self._land(binder, 9)
        self.assertEqual(binder.drain(budget, [0, 1]), [])
        now[0] = 101.5
        self.assertEqual(binder.drain(budget, [0, 1]), [])
        # A finish on rank 0 frees it.
        self._fill(budget, 4.0, 1000, 4000)
        self.assertEqual(binder.drain(budget, [0, 1]), [(waiting, 0)])
        self.assertEqual(len(binder.landed), 0)
        counts = binder.counts
        self.assertEqual(
            [counts[k] for k in ("bound", "bind_waited", "bind_wait_ms", "bind_peak")],
            [2, 1, 1500, 1],
        )

    def test_bind_when_room_counts_the_reserve_of_each_request_there(self):
        now = [100.0]
        binder = self._when_room(now)
        budget = TestDecodeRebind._placement(1, now)
        # 2 running: 2500 + 50 + 512 * 3 = 4086 fits; a 3rd recorded makes it 4648.
        budget.update_budget(
            [
                _load(
                    dp_rank=0,
                    timestamp=2.0,
                    num_context_tokens=2500,
                    num_context_reqs=2,
                )
            ]
        )
        first, _ = self._land(binder, 7)
        second, _ = self._land(binder, 9)
        self.assertEqual(binder.drain(budget, [0]), [(first, 0)])
        self.assertEqual([e[2] for e in binder.landed], [second])

    def test_bind_when_room_a_small_request_passes_a_big_one_until_the_age_limit(self):
        now = [100.0]
        binder = self._when_room(now)
        budget = TestDecodeRebind._placement(2, now)
        # 2500 + n + 512 <= 4096: room for 50 tokens, not for 2000.
        self._fill(budget, 2.0, 2500, 2500)
        big, _ = self._land(binder, 7, tokens=2000)
        small, _ = self._land(binder, 9)
        self.assertEqual(binder.drain(budget, [0, 1]), [(small, 0)])
        now[0] = 104.9
        late, _ = self._land(binder, 11)
        self.assertEqual(binder.drain(budget, [0, 1]), [(late, 1)])
        # The big one has waited 5 s: nobody behind it is bound.
        now[0] = 105.0
        blocked, _ = self._land(binder, 13)
        self.assertEqual(binder.drain(budget, [0, 1]), [])
        self.assertEqual([e[2] for e in binder.landed], [big, blocked])
        # Room for the big one: both go, in landing order.
        self._fill(budget, 3.0, 0, 0)
        self.assertEqual(binder.drain(budget, [0, 1]), [(big, 0), (blocked, 1)])

    def test_bind_when_room_never_holds_a_timed_out_or_oversized_request(self):
        now = [100.0]
        binder = self._when_room(now, timeout_s=30.0)
        budget = TestDecodeRebind._placement(2, now)
        self._fill(budget, 2.0, 4000, 4000)
        # 4000 + 512 > 4096: no empty rank takes it; placed as without the queue.
        oversized, _ = self._land(binder, 7, tokens=4000)
        self.assertEqual(binder.drain(budget, [0, 1]), [(oversized, 0)])
        # Held at 100, it waits from 110 and reaches the waiting timeout at 130.
        req = self._gen(9, rid="late")
        binder.hold(req)
        now[0] = 110.0
        self.assertIsNone(binder.on_message([b"9", b"2", b"0"]))
        now[0] = 129.9
        self.assertEqual(binder.drain(budget, [0, 1]), [])
        now[0] = 130.0
        self.assertEqual(binder.drain(budget, [0, 1]), [(req, 1)])
        # Landed past it: out at the first drain.
        stale = self._gen(11, rid="stale")
        binder.hold(stale)
        now[0] = 161.0
        binder.on_message([b"11", b"2", b"0"])
        self.assertEqual(binder.drain(budget, [0, 1]), [(stale, 1)])
        # A failure is released at once, as bootstrapped.
        failed = self._gen(13, rid="failed")
        binder.hold(failed)
        self.assertIs(binder.on_message([b"13", b"0", b"0", b"boom"]), failed)
        self.assertFalse(failed.disagg_landed)
        self.assertEqual((len(binder.landed), binder.counts["bound"]), (0, 0))

    def test_bind_when_room_abort_takes_queued_requests(self):
        now = [100.0]
        binder = self._when_room(now)
        a1, _ = self._land(binder, 7, rid="a-1")
        b1, _ = self._land(binder, 9, rid="b-1")
        a2, _ = self._land(binder, 11, rid="a-2")
        held = self._gen(13, rid="a-3")
        binder.hold(held)
        self.assertEqual(binder.take(AbortReq(rid="a-")), [held, a1, a2])
        self.assertEqual([e[2] for e in binder.landed], [b1])
        self.assertEqual(binder.take(AbortReq(abort_all=True)), [b1])
        self.assertEqual(len(binder.landed), 0)
        self.assertEqual([r.disagg_landed for r in (a1, a2, held)], [True, True, False])

    def test_bind_when_room_controller_dispatches_before_the_abort_and_on_later_passes(
        self,
    ):
        now = [100.0]
        ctl = self._controller(now)
        ctl.landing = self._when_room(now)
        ctl.control_message_step = 1
        ctl.init_dispatcher()
        self._fill(ctl.decode_placement, 2.0, 4000, 4000)
        victim, waiting = self._gen(7, rid="victim"), self._gen(9, rid="waiting")
        for req in (victim, waiting):
            ctl.landing.hold(req)
        ctl.recv_from_prefill.recv_multipart.side_effect = [
            [b"7", b"2", b"0"],
            [b"9", b"2", b"0"],
            zmq.Again(),
        ]
        ctl.poll_prefill_messages()
        for worker in ctl.workers:
            worker.send_pyobj.assert_not_called()

        abort = AbortReq(rid="victim")
        ctl._request_dispatcher(abort)
        sent = [[c.args[0] for c in w.send_pyobj.call_args_list] for w in ctl.workers]
        self.assertEqual(sent, [[victim, abort], [abort]])
        self.assertEqual(victim.dp_dispatch_seq, 1)

        # A later pass with no message: rank 1 has room now.
        self._fill(ctl.decode_placement, 3.0, 4000, 0)
        ctl.recv_from_prefill.recv_multipart.side_effect = [zmq.Again()]
        ctl.poll_prefill_messages()
        self.assertEqual(ctl.workers[1].send_pyobj.call_args.args[0], waiting)
        self.assertEqual((waiting.dp_dispatch_seq, len(ctl.landing.landed)), (1, 0))

    def test_bind_when_room_no_routable_rank_aborts_queued_requests(self):
        now = [100.0]
        ctl = self._controller(now)
        ctl.landing = self._when_room(now)
        ctl._active_workers = []
        ctl._abort_undispatchable = MagicMock()
        req = self._gen(7)
        ctl.landing.hold(req)
        ctl.recv_from_prefill.recv_multipart.side_effect = [
            [b"7", b"2", b"0"],
            zmq.Again(),
        ]
        ctl.poll_prefill_messages()
        ctl._abort_undispatchable.assert_called_once_with(
            req, "No active DP workers are available for routing."
        )
        self.assertEqual(len(ctl.landing.landed), 0)

    def test_bind_when_room_totals_in_the_minute_line(self):
        now = [100.0]
        binder = self._when_room(now)
        budget = TestDecodeRebind._placement(1, now)
        self._fill(budget, 2.0, 4000)
        self._land(binder, 7)
        self._land(binder, 9)
        binder.drain(budget, [0])
        binder.drain(budget, [0])
        now[0] = 100.25
        self._fill(budget, 3.0, 0)
        binder.drain(budget, [0])
        now[0] = 160.0
        with self.assertLogs("sglang.srt.managers.dp_decode_placement", "INFO") as logs:
            binder.expired()
        self.assertIn(
            "bound=2 bind_waited=2 bind_wait_ms=500 bind_peak=2", logs.output[0]
        )

    def test_bind_when_room_needs_bind_at_landing(self):
        env = {
            "MSPARK_DP_BIND_WHEN_ROOM": "1",
            "SGLANG_DP_DECODE_BIND_AT_LANDING": "0",
        }
        with patch.dict("os.environ", env), self.assertRaises(ValueError):
            decode_landing_from_env()

    def test_scheduler_bootstraps_at_the_controller_whatever_the_pin(self):
        ctl = self._controller([100.0])
        socks = {}
        with patch(
            "sglang.srt.managers.data_parallel_controller.get_zmq_socket",
            side_effect=lambda ctx, kind, ep, bind: socks.setdefault(ep, MagicMock()),
        ) as connect:
            ctl.total_tokens_scheduler(self._gen(7, routed_dp_rank=0))
            ctl.total_tokens_scheduler(self._gen(9, routed_dp_rank=0))

        # One PUSH socket per prefill endpoint, kept across rooms.
        self.assertEqual(connect.call_count, 2)
        connect.assert_any_call(ctl.context, zmq.PUSH, "tcp://10.0.0.1:9001", False)
        for endpoint in ("tcp://10.0.0.1:9001", "tcp://10.0.0.2:9002"):
            self.assertEqual(
                [c.args[0] for c in socks[endpoint].send_multipart.call_args_list],
                [
                    [b"BOOTSTRAP", room, b"10.0.0.9", b"7000", b"2"]
                    for room in (b"7", b"9")
                ],
            )
        for worker in ctl.workers:
            worker.send_pyobj.assert_not_called()
        self.assertEqual(list(ctl.landing.held), [7, 9])

    def test_scheduler_places_at_arrival_until_a_rank_tells_the_endpoints(self):
        ctl = self._controller([100.0])
        # Prefill DP rank 0 (room 8) has no endpoints yet; the pin is ignored.
        req = self._gen(8, routed_dp_rank=1)
        ctl.total_tokens_scheduler(req)

        ctl.refresh_load_budget.assert_called_once_with()
        ctl.workers[0].send_pyobj.assert_called_once()
        self.assertIs(ctl.workers[0].send_pyobj.call_args.args[0], req)
        ctl.workers[1].send_pyobj.assert_not_called()
        self.assertEqual((ctl.decode_placement.reqs, ctl.landing.held), ([1, 0], {}))

    def test_poll_lands_bootstraps_drops_and_expires(self):
        now = [100.0]
        ctl = self._controller(now)
        land, failed, late = self._gen(7), self._gen(9), self._gen(11)
        for req in (land, failed, late):
            ctl.landing.hold(req)
        now[0] = 130.0  # past the waiting timeout of every held room
        failure, success = [b"9", b"0", b"0", b"boom"], [b"7", b"4", b"0"]
        ctl.recv_from_prefill.recv_multipart.side_effect = [
            [b"7", b"2", b"0"],
            failure,
            success,
            zmq.Again(),
        ]

        ctl.poll_prefill_messages()

        sent = [[c.args[0] for c in w.send_pyobj.call_args_list] for w in ctl.workers]
        # Rank 0, then rank 1 (the cheaper step), then the tie again; the later
        # Success for the dispatched room 7 is dropped, not forwarded.
        self.assertEqual(sent, [[land, late], [failed]])
        self.assertEqual(
            [r.disagg_landed for r in (land, failed, late)], [True, False, False]
        )
        self.assertEqual(ctl.landing.counts["dropped"], 1)

    def test_poll_aborts_a_held_request_no_rank_can_take(self):
        ctl = self._controller([100.0])
        req = self._gen(7)
        ctl.landing.hold(req)
        ctl._active_workers = []
        ctl._abort_undispatchable = MagicMock()
        ctl.recv_from_prefill.recv_multipart.side_effect = [
            [b"7", b"0", b"0", b"boom"],
            zmq.Again(),
        ]

        ctl.poll_prefill_messages()

        ctl._abort_undispatchable.assert_called_once_with(
            req, "No active DP workers are available for routing."
        )
        for worker in ctl.workers:
            worker.send_pyobj.assert_not_called()
        self.assertEqual(ctl.landing.held, {})

    def test_abort_dispatches_held_requests_before_forwarding(self):
        ctl = self._controller([100.0])
        ctl.control_message_step = 1
        ctl.init_dispatcher()
        victim, other = self._gen(7, rid="victim"), self._gen(9, rid="other")
        ctl.landing.hold(victim)
        ctl.landing.hold(other)
        abort = AbortReq(rid="victim")

        ctl._request_dispatcher(abort)

        sent = [[c.args[0] for c in w.send_pyobj.call_args_list] for w in ctl.workers]
        self.assertEqual(sent, [[victim, abort], [abort]])
        self.assertFalse(victim.disagg_landed)
        self.assertEqual(list(ctl.landing.held), [9])

    def test_event_loop_hands_prefill_endpoints_to_the_binder(self):
        now = [100.0]
        ctl = self._controller(now)
        ctl.landing = self._binder(now)  # nothing learned yet
        ctl.soft_watchdog = MagicMock()
        ctl.recv_from_tokenizer = MagicMock()
        ctl.recv_from_tokenizer.recv_pyobj.side_effect = zmq.Again()
        ctl.recv_rebound = MagicMock()
        ctl.recv_rebound.recv_pyobj.side_effect = [self._endpoints(), zmq.Again()]
        ctl.dispatch_rebound = MagicMock()
        ctl.poll_prefill_messages = MagicMock(side_effect=RuntimeError("end of loop"))

        with self.assertRaisesRegex(RuntimeError, "end of loop"):
            ctl.event_loop()

        ctl.dispatch_rebound.assert_not_called()
        self.assertEqual(ctl.landing.targets, {("p0:8998", 1): (self.ENDPOINTS, 2)})
        self.assertEqual(ctl.landing.prefills, {"p0:8998": (2, True)})

    def test_landing_placement_from_env_rejects_what_it_cannot_serve(self):
        ok = ("prefill_complete", 1, 1, "mooncake")
        on = {
            "SGLANG_DP_DECODE_BIND_AT_LANDING": "1",
            "SGLANG_DP_DECODE_PLACEMENT": "1",
            "SGLANG_DP_DECODE_REBIND": "0",
        }
        with patch.dict("os.environ", {"SGLANG_DP_DECODE_BIND_AT_LANDING": "0"}):
            self.assertFalse(landing_placement_from_env("early", 2, 2, "nixl"))
        with patch.dict("os.environ", on):
            self.assertTrue(landing_placement_from_env(*ok))
            for config in (
                ("early", 1, 1, "mooncake"),
                ("prefill_complete", 2, 1, "mooncake"),
                ("prefill_complete", 1, 2, "mooncake"),
                ("prefill_complete", 1, 1, "nixl"),
            ):
                with self.subTest(config=config), self.assertRaises(ValueError):
                    landing_placement_from_env(*config)
            for env in (
                {"SGLANG_DP_DECODE_REBIND": "1"},
                {"SGLANG_DP_DECODE_PLACEMENT": "0"},
            ):
                with self.subTest(env=env), patch.dict("os.environ", env):
                    with self.assertRaises(ValueError):
                        landing_placement_from_env(*ok)


_RECEIVER = "sglang.srt.managers.scheduler_components.request_receiver."


def _dp_attention_leader(*, rank: int, local_control: bool) -> SimpleNamespace:
    """Leader of DP group `rank` under --tp 2 --attn-dp-size 2."""
    return SimpleNamespace(
        attn_dp_enabled=True,
        enable_dp_attention_local_control_broadcast=local_control,
        attn_tp_rank=0,
        attn_cp_rank=0,
        attn_tp_size=1,
        attn_cp_size=1,
        tp_size=2,
        tp_group=SimpleNamespace(rank=rank, ranks=[0, 1], cpu_group=object()),
    )


def _receive_round(*, pulled_by_rank: list, local_control: bool) -> list:
    """One lock-step iteration of both leaders; returns what each one applies.

    Global rank 0 is the source of the tp_group control broadcast.
    """
    receiver = SchedulerRequestReceiver(
        recv_from_tokenizer=None,
        recv_skipper=None,
        input_blocker=None,
        mm_receiver=None,
        model_config=SimpleNamespace(is_multimodal=False),
        max_recv_per_poll=-1,
        request_retirer=None,
        get_last_batch=lambda: None,
        rust_server_mode=False,
    )
    sent_by_src = []

    def broadcast_pyobj(data, rank, dist_group, src):
        if rank == src:
            sent_by_src.append(data)
        return sent_by_src[-1]

    applied = []
    for rank, pulled in enumerate(pulled_by_rank):
        with (
            patch(
                _RECEIVER + "get_parallel",
                return_value=_dp_attention_leader(
                    rank=rank, local_control=local_control
                ),
            ),
            patch(
                _RECEIVER + "is_control_broadcast_local",
                return_value=local_control,
            ),
            patch(
                _RECEIVER + "attn_cp_tp_broadcast_pyobj",
                side_effect=lambda reqs: reqs,
            ),
            patch(_RECEIVER + "broadcast_pyobj", side_effect=broadcast_pyobj),
        ):
            applied.append(receiver._broadcast_reqs_across_ranks(list(pulled)))
    return applied


class TestDPAttentionAbortRoute(CustomTestCase):
    def test_abort_is_applied_after_its_request_on_the_owner_rank(self):
        """An accepted abort for a request on DP rank 1 must reach rank 1 after the
        request, even when rank 1 drained its socket just before the request arrived."""
        for local_control in (False, True):
            with self.subTest(local_control=local_control):
                ctl = _make_controller(num_dp_ranks=2)
                ctl.control_message_step = 1 if local_control else 2  # tp_size
                ctl.init_dispatcher()
                gen = TokenizedGenerateReqInput(
                    rid="victim",
                    routed_dp_rank=1,
                    input_text="",
                    input_ids=[1],
                    input_embeds=None,
                    mm_inputs=None,
                    token_type_ids=None,
                    sampling_params=SamplingParams(),
                    return_logprob=False,
                    logprob_start_len=0,
                    top_logprobs_num=0,
                    token_ids_logprob=None,
                    stream=False,
                )
                abort = AbortReq(rid="victim")

                ctl.round_robin_scheduler(gen)
                ctl._request_dispatcher(abort)
                sockets = [
                    [c.args[0] for c in worker.send_pyobj.call_args_list]
                    for worker in ctl.workers
                ]
                # Rank 1 polls before the controller forwards; rank 0 polls after.
                first = _receive_round(
                    pulled_by_rank=[sockets[0], []], local_control=local_control
                )
                second = _receive_round(
                    pulled_by_rank=[[], sockets[1]], local_control=local_control
                )

                self.assertEqual(first[1] + second[1], [gen, abort])
                self.assertEqual((first[0] + second[0]).count(abort), 1)


if __name__ == "__main__":
    unittest.main()
