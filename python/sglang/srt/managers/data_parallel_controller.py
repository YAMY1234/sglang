# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""A controller that dispatches requests to multiple data parallel workers."""

import faulthandler
import logging
import multiprocessing as mp
import signal
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum, auto
from multiprocessing.connection import Connection, wait
from typing import NamedTuple, Optional

import msgspec
import psutil
import requests
import setproctitle
import zmq

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.bootstrap import WATCH
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.elastic_ep.topology import (
    attn_replica_size,
    physical_ep_rank_to_dp_rank,
    physical_ep_size_to_dp_size,
    validate_matching_attention_topology,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import compute_dp_attention_world_info
from sglang.srt.managers.io_struct import (
    AbortReq,
    ActiveRanksOutput,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    BlockReqInput,
    ElasticScaleUpdateReq,
    ProfileReq,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    sock_recv,
    sock_send,
    unwrap_from_pickle,
    wrap_as_pickle,
)
from sglang.srt.managers.load_snapshot import create_load_snapshot_reader
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import run_scheduler_process
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.mem_cache.hicache_storage import merge_l3_layouts
from sglang.srt.observability.cpu_monitor import start_cpu_monitor_thread
from sglang.srt.observability.req_time_stats import DPControllerReqTimeStats
from sglang.srt.observability.startup_time import aggregate_scheduler_startup_times
from sglang.srt.observability.trace import process_tracing_init, trace_set_thread_info
from sglang.srt.plugins import load_plugins
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_observability,
    get_parallel,
    get_serving,
    publish,
)
from sglang.srt.server_args import (
    DP_ATTENTION_HANDSHAKE_PORT_DELTA,
    PortArgs,
    ServerArgs,
)
from sglang.srt.utils import numa_utils
from sglang.srt.utils.common import TypeBasedDispatcher
from sglang.srt.utils.device import maybe_reindex_device_id
from sglang.srt.utils.log_utils import configure_logger
from sglang.srt.utils.network import (
    NetworkAddress,
    bind_port,
    get_local_ip_auto,
    get_zmq_socket,
    get_zmq_socket_on_host,
)
from sglang.srt.utils.process import kill_itself_when_parent_died
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.srt.utils.watchdog import Watchdog

logger = logging.getLogger(__name__)

SCHEDULER_PIDS_ARG = "scheduler_pids"


@dataclass(frozen=True)
class WorkerPortHandshake:
    worker_ports: list[int]
    attn_tp_size: int
    attn_cp_size: int


class LoadBalanceMethod(Enum):
    """Load balance method."""

    ROUND_ROBIN = auto()
    FOLLOW_BOOTSTRAP_ROOM = auto()
    TOTAL_REQUESTS = auto()
    TOTAL_TOKENS = auto()

    @classmethod
    def from_str(cls, method: str):
        method = method.upper()
        try:
            return cls[method]
        except KeyError as exc:
            raise ValueError(f"Invalid load balance method: {method}") from exc


class DPBudget:
    def __init__(self, num_dp_ranks: int):
        self.num_dp_ranks = num_dp_ranks
        self.total_requests = [0] * num_dp_ranks
        self.total_tokens = [0] * num_dp_ranks
        self.last_timestamp = [0.0] * num_dp_ranks

    def update_budget(self, loads):
        """Update budget from shm snapshots, skipping stale reads."""
        for load in loads:
            if load.timestamp == self.last_timestamp[load.dp_rank]:
                continue
            self.last_timestamp[load.dp_rank] = load.timestamp
            self.total_requests[load.dp_rank] = (
                load.num_running_reqs + load.num_waiting_reqs
            )
            self.total_tokens[load.dp_rank] = load.num_total_tokens

    def dispatch(self, method: LoadBalanceMethod, estimated_tokens: int = 0):
        if method == LoadBalanceMethod.TOTAL_REQUESTS:
            target_rank = self.total_requests.index(min(self.total_requests))
        elif method == LoadBalanceMethod.TOTAL_TOKENS:
            # Use total_requests as a tie-breaker when total_tokens are equal
            target_rank = min(
                range(self.num_dp_ranks),
                key=lambda i: (self.total_tokens[i], self.total_requests[i]),
            )
        else:
            return None

        # Increment the load of that worker by one as a heuristic
        self.total_requests[target_rank] += 1
        self.total_tokens[target_rank] += estimated_tokens
        return target_rank


class HeadroomBudget(DPBudget):
    """Decode late binding's view of each rank's free KV: its last load snapshot
    plus the requests sent to it that the snapshot does not count yet, matched
    by the rank's count of ingested requests."""

    def __init__(self, num_dp_ranks: int):
        super().__init__(num_dp_ranks)
        self.max_tokens = [0] * num_dp_ranks
        # KV the rank's requests hold or still need; KV kept at rest is free.
        self.committed = [0] * num_dp_ranks
        self.free = [0] * num_dp_ranks
        self.ingested = [0] * num_dp_ranks
        self.retracted = [0] * num_dp_ranks
        # Output reserve: the rank's expected output without ignore_eos (None:
        # sized by input only) and the tokens its admission adds per request.
        self.mean_output: list[Optional[int]] = [None] * num_dp_ranks
        self.extra = [0] * num_dp_ranks
        self.max_req_len = [0] * num_dp_ranks
        self.sent = [0] * num_dp_ranks
        # Per rank: (send seq, tokens, rid) not yet in the rank's snapshot.
        self.inflight: list[deque] = [deque() for _ in range(num_dp_ranks)]
        self.inflight_tokens = [0] * num_dp_ranks
        # Under SGLANG_ENABLE_DISAGG_DECODE_YIELD KV at rest counts as headroom,
        # so idle ranks tie: break ties by KV free of it, then round-robin.
        self.decode_yield = envs.SGLANG_ENABLE_DISAGG_DECODE_YIELD.get()
        self.next_tie_rank = 0

    def update_budget(self, loads):
        for load in loads:
            rank = load.dp_rank
            if load.timestamp == self.last_timestamp[rank]:
                continue
            if load.late_bind is None:
                raise RuntimeError(
                    f"Decode DP rank {rank} publishes no late-binding counters: set "
                    "SGLANG_DISAGG_DECODE_LATE_BIND=1 on every decode node, not only "
                    "on the node running the DP controller."
                )
            self.last_timestamp[rank] = load.timestamp
            self.total_requests[rank] = load.num_running_reqs + load.num_waiting_reqs
            self.total_tokens[rank] = load.num_total_tokens
            self.max_tokens[rank] = load.max_total_num_tokens
            self.free[rank] = load.max_total_num_tokens - load.num_used_tokens
            reserve = load.output_reserve
            if reserve is None:
                self.committed[rank] = (
                    load.num_total_tokens - load.late_bind.held_tokens
                )
                self.mean_output[rank] = None
            else:
                self.committed[rank] = reserve.committed_tokens
                self.mean_output[rank] = reserve.mean_output_tokens
                self.extra[rank] = reserve.extra_tokens
                self.max_req_len[rank] = reserve.max_req_len
            self.ingested[rank] = load.late_bind.ingested
            self.retracted[rank] = load.disaggregation.decode_retracted_queue_reqs
            ledger = self.inflight[rank]
            while ledger and ledger[0][0] <= self.ingested[rank]:
                self.inflight_tokens[rank] -= ledger.popleft()[1]

    def headroom(self, rank: int) -> int:
        return self.max_tokens[rank] - self.committed[rank] - self.inflight_tokens[rank]

    def num_reqs(self, rank: int) -> int:
        return self.total_requests[rank] + len(self.inflight[rank])

    def need(self, rank: int, tokens: int, req) -> int:
        """The KV rank's own admission asks of a request of ``tokens`` input."""
        mean = self.mean_output[rank]
        if mean is None:
            return tokens
        sampling_params = req.sampling_params
        cap = sampling_params.max_new_tokens
        # As the rank's scheduler clamps it (Scheduler.init_req_max_new_tokens).
        cap = max(
            0,
            min(
                1 << 30 if cap is None else cap,
                self.max_req_len[rank] - tokens - 1,
            ),
        )
        expected = cap if sampling_params.ignore_eos else min(mean, cap)
        return min(tokens + expected + self.extra[rank], self.max_tokens[rank])

    def bind(self, ranks: list[int], tokens: int, rid: str, req) -> int:
        needs = {r: self.need(r, tokens, req) for r in ranks}

        # A rank with retracted requests preallocates nothing until they resume,
        # so it comes after every rank that can admit, whatever its headroom.
        def key(r):
            return (
                self.retracted[r] == 0,
                self.headroom(r) - needs[r],
                -self.num_reqs(r),
            )

        if not self.decode_yield:
            rank = max(ranks, key=key)
        else:
            n = self.num_dp_ranks
            rank = max(
                ranks,
                key=lambda r: (
                    *key(r),
                    self.free[r],
                    -((r - self.next_tie_rank) % n),
                ),
            )
            self.next_tie_rank = (rank + 1) % n
        self.record(rank, needs[rank], rid)
        return rank

    def record(self, rank: int, tokens: int, rid: str) -> None:
        self.sent[rank] += 1
        self.inflight[rank].append((self.sent[rank], tokens, rid))
        self.inflight_tokens[rank] += tokens


class _PrefillRoute(NamedTuple):
    dp_size: int
    follow_bootstrap_room: bool
    # Per prefill DP rank: a PUSH socket to each PP stage's bootstrap socket.
    stages: dict[int, list[zmq.Socket]]


def _fetch_prefill_route(bootstrap_addr: str) -> tuple[dict, Optional[dict]]:
    """Prefill's server info, and the (ip, port) of each PP stage's bootstrap
    socket per prefill DP rank; None when prefill does not defer decode KV."""

    def get(dp: int, cp: int, tp: int, pp: int) -> dict:
        response = requests.get(
            f"http://{bootstrap_addr}/route?prefill_dp_rank={dp}&prefill_cp_rank={cp}"
            f"&target_tp_rank={tp}&target_pp_rank={pp}",
            timeout=5,
        )
        response.raise_for_status()
        return response.json()

    info = get(-1, -1, -1, -1)
    if info.get("decode_allocation_policy") != "prefill_complete":
        return info, None
    # prefill_complete runs prefill attention at TP1/CP1.
    stages = {
        dp: [get(dp, 0, 0, pp) for pp in range(int(info["pp_size"]))]
        for dp in range(int(info["dp_size"]))
    }
    return info, {
        dp: [(rank["rank_ip"], int(rank["rank_port"])) for rank in ranks]
        for dp, ranks in stages.items()
    }


class DecodeLateBinder:
    """Decode late binding (SGLANG_DISAGG_DECODE_LATE_BIND): hold each request
    until prefill reports it ready or failed (WATCH on prefill's bootstrap
    sockets), then bind it to the decode rank with the most free KV."""

    SWEEP_INTERVAL_S = 1.0
    HELD_LOG_INTERVAL_S = 10.0

    def __init__(
        self,
        *,
        context: zmq.Context,
        budget: HeadroomBudget,
        get_active_ranks: Callable[[], list[int]],
        send_to_rank: Callable[[int, object], None],
        send_control: Callable[[object], None],
        refresh_budget: Callable[[], None],
    ):
        self.budget = budget
        self._context = context
        self._get_active_ranks = get_active_ranks
        self._send_to_rank = send_to_rank
        self._send_control = send_control
        self._refresh_budget = refresh_budget
        ip = get_local_ip_auto()
        port, self.status_socket = get_zmq_socket_on_host(context, zmq.PULL, host=ip)
        self._watcher = [ip.encode("ascii"), str(port).encode("ascii")]
        self.hold_timeout_s = envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.get()
        # bootstrap_addr -> its prefill's route; None binds at arrival.
        self._routes: dict[str, Optional[_PrefillRoute]] = {}
        self._route_fetches: dict[str, Future] = {}
        self._route_waiters: dict[str, list] = {}
        self._fetcher = ThreadPoolExecutor(max_workers=1)
        # bootstrap_room -> (req, arrival time), in arrival order.
        self._held: dict[int, tuple] = {}
        # (rank, send seq, AbortReq): sent once the rank has ingested that seq.
        self._aborts: list[tuple[int, int, AbortReq]] = []
        self._next_sweep = 0.0
        self._next_held_log = 0.0

    def arrive(self, req: TokenizedGenerateReqInput) -> None:
        now = time.monotonic()
        if req.bootstrap_host in (None, FAKE_BOOTSTRAP_HOST):
            # Warmup and requests without a prefill: nothing to wait for.
            self._bind(req, now, why="arrival", deferred=False)
            return
        addr = NetworkAddress(req.bootstrap_host, req.bootstrap_port).to_host_port_str()
        if addr in self._routes:
            self._watch(addr, req, now, deferred=False)
            return
        self._route_waiters.setdefault(addr, []).append((req, now))
        if addr not in self._route_fetches:
            self._route_fetches[addr] = self._fetcher.submit(_fetch_prefill_route, addr)

    def poll(self) -> None:
        while True:
            try:
                frames = self.status_socket.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                break
            self._on_status(frames)
        if self._route_fetches:
            self._finish_route_fetches()
        if self._aborts:
            self._send_due_aborts()
        now = time.monotonic()
        if now >= self._next_sweep:
            self._next_sweep = now + self.SWEEP_INTERVAL_S
            # Also reads every rank's first snapshot before any request arrives.
            self._refresh_budget()
            self._expire_holds(now)
            if now >= self._next_held_log:
                self._next_held_log = now + self.HELD_LOG_INTERVAL_S
                self._log_held(now)

    def on_abort(self, abort: AbortReq) -> None:
        self._send_control(abort)
        # A held request is bound so its rank aborts it the usual way, after
        # the rank has ingested it (the abort goes through another socket).
        for room, (req, t0) in list(self._held.items()):
            if abort.matches(req.rid):
                del self._held[room]
                self._bind(req, t0, why="abort", deferred=True)
        for addr, waiters in self._route_waiters.items():
            for req, t0 in waiters:
                if abort.matches(req.rid):
                    self._bind(req, t0, why="abort", deferred=True)
            waiters[:] = [w for w in waiters if not abort.matches(w[0].rid)]
        for rank, ledger in enumerate(self.budget.inflight):
            for seq, _, rid in ledger:
                if abort.matches(rid):
                    self._aborts.append(
                        (
                            rank,
                            seq,
                            msgspec.structs.replace(abort, rid=rid, abort_all=False),
                        )
                    )

    def _watch(self, addr: str, req, t0: float, *, deferred: bool) -> None:
        route = self._routes[addr]
        prefill_dp_rank = None if route is None else self._prefill_dp_rank(route, req)
        room = req.bootstrap_room
        if prefill_dp_rank is None:
            self._bind(req, t0, why="arrival", deferred=deferred)
            return
        if room in self._held:
            # Prefill tells the watcher about one request per room: bind both now,
            # and the ranks handle the duplicate as without late binding.
            self._bind(*self._held.pop(room), why="duplicate", deferred=True)
            self._bind(req, t0, why="duplicate", deferred=deferred)
            return
        self._held[room] = (req, t0)
        frames = [WATCH, str(room).encode("ascii"), *self._watcher]
        try:
            for socket in route.stages[prefill_dp_rank]:
                socket.send_multipart(frames, flags=zmq.NOBLOCK)
        except zmq.ZMQError:
            del self._held[room]
            self._bind(req, t0, why="watch_send", deferred=deferred)

    @staticmethod
    def _prefill_dp_rank(route: _PrefillRoute, req) -> Optional[int]:
        # Decode ranks resolve it the same way (DecodePreallocQueue).
        if req.disagg_prefill_dp_rank is not None:
            return req.disagg_prefill_dp_rank
        if route.dp_size == 1:
            return 0
        if (
            route.follow_bootstrap_room
            and not envs.SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK.get()
        ):
            return req.bootstrap_room % route.dp_size
        return None

    def _on_status(self, frames: list[bytes]) -> None:
        # [tag?, room, status, prefill_rank, reason?]; the room is the first number.
        i = 0 if frames[0].isdigit() else 1
        held = self._held.pop(int(frames[i]), None)
        if held is None:
            return  # (another PP stage's notice of a room already bound)
        failed = int(frames[i + 1]) == KVPoll.Failed
        self._bind(*held, why="failed" if failed else "ready", deferred=True)

    def _finish_route_fetches(self) -> None:
        for addr, future in list(self._route_fetches.items()):
            if not future.done():
                continue
            del self._route_fetches[addr]
            waiters = self._route_waiters.pop(addr)
            try:
                info, stages = future.result()
            except Exception as e:
                # Not cached: the next request for this prefill asks again.
                logger.warning(f"LATE_BIND no route from {addr}, binding now: {e}")
                for req, t0 in waiters:
                    self._bind(req, t0, why="no_route", deferred=True)
                continue
            self._routes[addr] = (
                None
                if stages is None
                else _PrefillRoute(
                    dp_size=int(info["dp_size"]),
                    follow_bootstrap_room=bool(info["follow_bootstrap_room"]),
                    stages={
                        dp: [self._connect(ip, port) for ip, port in endpoints]
                        for dp, endpoints in stages.items()
                    },
                )
            )
            for req, t0 in waiters:
                self._watch(addr, req, t0, deferred=True)

    def _connect(self, ip: str, port: int) -> zmq.Socket:
        address = NetworkAddress(ip, port)
        socket = self._context.socket(zmq.PUSH)
        socket.setsockopt(zmq.LINGER, 0)
        if address.is_ipv6:
            socket.setsockopt(zmq.IPV6, 1)
        socket.connect(address.to_tcp())
        return socket

    def _send_due_aborts(self) -> None:
        self._refresh_budget()
        ingested = self.budget.ingested
        due = [abort for rank, seq, abort in self._aborts if ingested[rank] >= seq]
        if due:
            self._aborts = [a for a in self._aborts if ingested[a[0]] < a[1]]
            for abort in due:
                self._send_control(abort)

    def _expire_holds(self, now: float) -> None:
        # Bound, the request meets its decode rank's own prefill timeout.
        while self._held:
            room, (req, t0) = next(iter(self._held.items()))
            if now - t0 < self.hold_timeout_s:
                return
            del self._held[room]
            self._bind(req, t0, why="timeout", deferred=True)

    def _log_held(self, now: float) -> None:
        oldest = min((t0 for _, t0 in self._held.values()), default=now)
        route_waiters = sum(len(waiters) for waiters in self._route_waiters.values())
        logger.info(
            f"LATE_BIND held={len(self._held)} oldest_s={now - oldest:.1f} "
            f"route_waiters={route_waiters} aborts_due={len(self._aborts)}"
        )

    def _bind(self, req, t0: float, *, why: str, deferred: bool) -> None:
        self._refresh_budget()
        budget = self.budget
        all_ranks = range(budget.num_dp_ranks)
        headroom = [budget.headroom(r) for r in all_ranks]
        num_reqs = [budget.num_reqs(r) for r in all_ranks]
        tokens = len(req.input_ids)
        rank = budget.bind(self._get_active_ranks(), tokens, req.rid, req)
        if deferred:
            # Sent after dispatching_with_trace returned, which unwrapped it.
            req.time_stats = wrap_as_pickle(req.time_stats)
        self._send_to_rank(rank, req)
        logger.info(
            f"LATE_BIND bind rid={req.rid} room={req.bootstrap_room} "
            f"input_len={tokens} hold_ms={(time.monotonic() - t0) * 1000:.0f} "
            f"why={why} rank={rank} head={headroom} free={budget.free} "
            f"reqs={num_reqs} retracted={budget.retracted}"
            + (
                f" need={budget.inflight[rank][-1][1]}"
                if budget.mean_output[rank] is not None
                else ""
            )
        )


class DataParallelController:
    """A controller that dispatches requests to multiple data parallel workers."""

    late_binder: Optional[DecodeLateBinder] = None

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        run_scheduler_process_func: Callable,
        prelaunched_schedulers: (
            dict[tuple[int, int], tuple[int, Connection]] | None
        ) = None,
    ) -> None:
        # Parse args
        self.server_args = server_args
        self.port_args = port_args
        self.load_balance_method = LoadBalanceMethod.from_str(
            get_parallel().load_balance_method
        )
        self.run_scheduler_process_func = run_scheduler_process_func
        self.prelaunched_schedulers = prelaunched_schedulers

        # Init inter-process communication
        self.context = zmq.Context(1 + get_parallel().num_dp_ranks)
        if get_parallel().node_rank == 0:
            self.recv_from_tokenizer = get_zmq_socket(
                self.context, zmq.PULL, port_args.scheduler_input_ipc_name, False
            )

        # Dispatch method
        self.round_robin_counter = 0
        self.health_round_robin_counter = 0
        dispatch_lookup = {
            LoadBalanceMethod.ROUND_ROBIN: self.round_robin_scheduler,
            LoadBalanceMethod.FOLLOW_BOOTSTRAP_ROOM: self.follow_bootstrap_room_scheduler,
            LoadBalanceMethod.TOTAL_REQUESTS: self.total_requests_scheduler,
            LoadBalanceMethod.TOTAL_TOKENS: self.total_tokens_scheduler,
        }
        self.dispatching = dispatch_lookup[self.load_balance_method]
        self.refresh_load_budget_on_dispatch = self.load_balance_method in (
            LoadBalanceMethod.TOTAL_REQUESTS,
            LoadBalanceMethod.TOTAL_TOKENS,
        )

        parallel = get_parallel()
        self.launch_dp_size: int = parallel.num_dp_ranks
        self.attn_replica_size = attn_replica_size()
        if (
            get_exec().moe.elastic_ep_backend is not None
            and parallel.max_ep_size is not None
            and parallel.max_ep_size > parallel.tp_size
        ):
            self.max_dp_size = physical_ep_size_to_dp_size(
                parallel.max_ep_size,
                self.attn_replica_size,
            )
        else:
            self.max_dp_size = parallel.num_dp_ranks
        assert self.max_dp_size >= self.launch_dp_size, (
            f"maximum DP size ({self.max_dp_size}) must be >= "
            f"--dp ({self.launch_dp_size})."
        )

        self.dp_active: list[bool] = [True] * self.launch_dp_size + [False] * (
            self.max_dp_size - self.launch_dp_size
        )

        self.dp_budget = DPBudget(get_parallel().num_dp_ranks)
        self.load_snapshot_reader = create_load_snapshot_reader(
            port_args,
            caller="DataParallelController",
        )
        self._last_refresh_time = 0.0

        # To protect changing env vars to set CUDA_VISIBLE_DEVICES.
        self.env_lock = threading.Lock()
        self._scheduler_init_info_lock = threading.Lock()
        self._scheduler_init_infos: list[dict] = []

        # Launch data parallel workers
        self.scheduler_procs = []
        self.local_kv_event_sources = []
        self.workers: list[zmq.Socket | None] = [None] * self.max_dp_size
        self.status: list[bool] = list(self.dp_active)
        self._active_workers: list[int] = list(range(self.launch_dp_size))
        self._active_count_cache: int = self.launch_dp_size

        if get_parallel().attn_dp_enabled:
            self.launch_dp_attention_schedulers(server_args, port_args)
            # When local control broadcast is enabled, send control messages to
            # every DP group leader (attn_tp_rank=0) so each leader broadcasts
            # within its own attn_tp_group instead of the full tp_group.
            # Otherwise fall back to the original behaviour: send to only the
            # first leader, which then broadcasts over the full tp_group.
            local_ctrl = get_parallel().enable_dp_attention_local_control_broadcast
            self.control_message_step = 1 if local_ctrl else get_parallel().tp_size
        else:
            self.launch_dp_schedulers(server_args, port_args)
            self.control_message_step = 1

        self.init_dispatcher()
        self.maybe_init_late_bind()

        self.soft_watchdog = Watchdog.create(
            debug_name="DataParallelController",
            watchdog_timeout=get_device().soft_watchdog_timeout,
            soft=True,
            test_stuck_time=envs.SGLANG_TEST_STUCK_DP_CONTROLLER.get(),
        )

        if get_observability().enable_metrics:
            start_cpu_monitor_thread("data_parallel_controller")

    def send_to_all_workers(self, obj):
        for i, worker in enumerate(self.workers):
            if worker is not None and self.status[i]:
                sock_send(worker, obj)

    def send_control_message(self, obj):
        for i in self._active_workers[:: self.control_message_step]:
            worker = self.workers[i]
            if worker is not None:
                sock_send(worker, obj)

    def update_active_ranks(self, ranks: ActiveRanksOutput):
        if len(ranks.status) != self.max_dp_size:
            logger.warning(
                "[DPC] update_active_ranks: status len=%d != max_dp_size=%d; "
                "ignoring update",
                len(ranks.status),
                self.max_dp_size,
            )
            return

        self.status = [
            self.dp_active[i] and bool(ranks.status[i]) for i in range(self.max_dp_size)
        ]
        self._refresh_active_workers()

    def add_elastic_workers(self, slot_offset: int, slot_count: int):
        """Activate a range of pre-bound worker slots."""
        end = slot_offset + slot_count
        if end > self.max_dp_size:
            raise ValueError(
                f"[Elastic EP] add_elastic_workers: slot_offset={slot_offset} + "
                f"slot_count={slot_count} exceeds max_dp_size={self.max_dp_size}. "
                f"Restart with a larger --max-ep-size."
            )

        for slot in range(slot_offset, end):
            if self.dp_active[slot]:
                logger.debug(
                    "[Elastic EP] add_elastic_workers: slot %d already active; "
                    "skipping",
                    slot,
                )
                continue
            assert self.workers[slot] is not None, (
                f"[Elastic EP] add_elastic_workers: slot {slot} was not "
                f"pre-bound at launch; expected a primary-bound PUSH socket."
            )
            self.dp_active[slot] = True
            self.status[slot] = True

        self._refresh_active_workers()
        logger.debug(
            "[Elastic EP] DataParallelController activated slots %s "
            "(active=%d / max=%d)",
            list(range(slot_offset, end)),
            self._active_count_cache,
            self.max_dp_size,
        )

    def _refresh_active_workers(self) -> None:
        self._active_workers = [
            i for i, active in enumerate(self.dp_active) if active and self.status[i]
        ]
        self._active_count_cache = len(self._active_workers)

    def refresh_load_budget(self):
        # Throttle to at most once per 20ms.  When a burst of requests
        # arrives, dispatching_with_trace() calls this before every
        # dispatch.  Each call reads the latest scheduler snapshot and
        # overwrites the speculative +1 increments that DPBudget.dispatch()
        # added for previously dispatched requests in this burst.  Without
        # throttling, the budget resets to the (stale) scheduler-reported
        # value on every request, causing the entire burst to land on a
        # single DP rank.  The 20ms interval lets the burst complete
        # using speculative counters, then refreshes from the real
        # scheduler load for the next batch.
        now = time.perf_counter()
        if now - self._last_refresh_time < 0.02:
            return
        self._last_refresh_time = now
        self.dp_budget.update_budget(self.load_snapshot_reader.read_all())

    def dispatching_with_trace(self, req: Req, refresh_load_budget: bool = True):
        is_health_check = is_health_check_generate_req(req)
        if (
            not is_health_check
            and refresh_load_budget
            and self.refresh_load_budget_on_dispatch
        ):
            self.refresh_load_budget()

        time_stats = DPControllerReqTimeStats.new_from_obj(
            unwrap_from_pickle(req.time_stats)
        )

        time_stats.set_dp_dispatch_time()
        req.time_stats = wrap_as_pickle(time_stats)
        if is_health_check:
            self.dispatch_health_check(req)
        else:
            self.dispatching(req)
        req.time_stats = time_stats
        req.time_stats.set_dp_dispatch_finish_time()

    def dispatch_batch_generate(self, batch_req: BatchTokenizedGenerateReqInput):
        has_user_request = any(
            not is_health_check_generate_req(req) for req in batch_req
        )
        if has_user_request and self.refresh_load_budget_on_dispatch:
            self.refresh_load_budget()
        for req in batch_req:
            self.dispatching_with_trace(req, refresh_load_budget=False)

    def dispatch_batch_embedding(self, batch_req: BatchTokenizedEmbeddingReqInput):
        if self.refresh_load_budget_on_dispatch:
            self.refresh_load_budget()
        for req in batch_req:
            self.dispatching_with_trace(req, refresh_load_budget=False)

    def init_dispatcher(self):
        self._request_dispatcher = TypeBasedDispatcher(
            [
                (TokenizedGenerateReqInput, self.dispatching_with_trace),
                (TokenizedEmbeddingReqInput, self.dispatching_with_trace),
                (BatchTokenizedGenerateReqInput, self.dispatch_batch_generate),
                (BatchTokenizedEmbeddingReqInput, self.dispatch_batch_embedding),
                (BlockReqInput, self.send_to_all_workers),
                (ProfileReq, self.send_to_all_workers),
                (ActiveRanksOutput, self.update_active_ranks),
                (
                    ElasticScaleUpdateReq,
                    lambda msg: self.add_elastic_workers(
                        msg.slot_offset, msg.slot_count
                    ),
                ),
            ]
        )
        self._request_dispatcher.add_fallback_fn(self.send_control_message)

    def maybe_init_late_bind(self) -> None:
        """Decode late binding: bind each request once prefill is ready."""
        if not (
            envs.SGLANG_DISAGG_DECODE_LATE_BIND.get()
            and get_disagg().disaggregation_mode == "decode"
            and get_parallel().node_rank == 0
        ):
            return
        if get_disagg().disaggregation_decode_allocation_policy != "prefill_complete":
            raise ValueError(
                "SGLANG_DISAGG_DECODE_LATE_BIND requires "
                "--disaggregation-decode-allocation-policy prefill_complete"
            )
        self.dp_budget = HeadroomBudget(get_parallel().num_dp_ranks)
        self.late_binder = DecodeLateBinder(
            context=self.context,
            budget=self.dp_budget,
            get_active_ranks=lambda: self._active_workers,
            send_to_rank=lambda rank, req: sock_send(self.workers[rank], req),
            send_control=self.send_control_message,
            refresh_budget=self.refresh_load_budget,
        )
        self.dispatching = self.late_bind_scheduler
        # The binder refreshes the budget when it binds, not when a request arrives.
        self.refresh_load_budget_on_dispatch = False
        self._request_dispatcher += TypeBasedDispatcher(
            [(AbortReq, self.late_binder.on_abort)]
        )
        self.event_loop = self.event_loop_late_bind

    def launch_dp_schedulers(self, server_args, port_args):
        base_gpu_id = 0

        threads = []
        sockets = []
        ready_events = []
        for dp_rank in range(get_parallel().num_dp_ranks):
            tmp_port_args = PortArgs.init_new(server_args)
            tmp_port_args.tokenizer_ipc_name = port_args.tokenizer_ipc_name
            tmp_port_args.detokenizer_ipc_name = port_args.detokenizer_ipc_name
            tmp_port_args.instance_id = port_args.instance_id

            # This port is checked free in PortArgs.init_new.
            # We hold it first so that the next dp worker gets a different port
            sockets.append(bind_port(tmp_port_args.nccl_port))

            ready_event = threading.Event()
            ready_events.append(ready_event)

            # Create a thread for each worker
            thread = threading.Thread(
                target=self.launch_tensor_parallel_group_thread,
                args=(server_args, tmp_port_args, base_gpu_id, dp_rank, ready_event),
            )
            threads.append(thread)
            base_gpu_id += (
                get_parallel().tp_size
                * get_parallel().pp_size
                * get_device().gpu_id_step
            )

            if get_parallel().node_rank == 0:
                self.workers[dp_rank] = get_zmq_socket(
                    self.context,
                    zmq.PUSH,
                    tmp_port_args.scheduler_input_ipc_name,
                    True,
                )

        # Free all sockets before starting the threads to launch TP workers
        for sock in sockets:
            sock.close()

        # Start all threads
        for thread in threads:
            thread.start()
        for event in ready_events:
            event.wait()

    def launch_tensor_parallel_group_thread(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        base_gpu_id: int,
        dp_rank: int,
        ready_event: threading.Event,
    ):
        self.launch_tensor_parallel_group(server_args, port_args, base_gpu_id, dp_rank)
        ready_event.set()

        # This thread cannot be closed because otherwise the `kill_itself_when_parent_died`
        # function in scheduler.py will kill the scheduler.
        while True:
            time.sleep(30 * 24 * 3600)

    def _broadcast_worker_ports(
        self, server_args: ServerArgs, worker_ports: list[int] | None = None
    ) -> list[int]:
        """Broadcast worker ports from node 0 to all other nodes.

        Node 0 acts as the server, waiting for all other nodes to connect and
        sending them the pre-allocated worker ports. Other nodes act as clients,
        connecting to node 0 to receive their copy of the worker ports.

        Args:
            server_args: Server arguments containing node configuration.
            worker_ports: Pre-allocated worker ports to broadcast.

        Returns:
            List of worker ports (same on all nodes after broadcast).
        """
        is_joiner = get_exec().moe.is_ep_scale_joiner
        if get_parallel().dist_init_addr is None or is_joiner:
            na = NetworkAddress(
                get_serving().host or "127.0.0.1",
                get_serving().port + DP_ATTENTION_HANDSHAKE_PORT_DELTA,
            )
        else:
            na = NetworkAddress.parse(get_parallel().dist_init_addr)
            na = NetworkAddress(na.host, na.port + DP_ATTENTION_HANDSHAKE_PORT_DELTA)
        endpoint = na.to_tcp()

        if get_parallel().node_rank == 0:
            # Node 0: Broadcast worker ports to all other nodes
            return self._broadcast_ports_as_server(
                endpoint, get_parallel().nnodes - 1, worker_ports
            )
        else:
            # Other nodes: Receive worker ports from node 0
            return self._receive_ports_as_client(endpoint).worker_ports

    @staticmethod
    def _make_worker_port_handshake(worker_ports: list[int]) -> WorkerPortHandshake:
        parallel = get_parallel()
        return WorkerPortHandshake(
            worker_ports=worker_ports,
            attn_tp_size=parallel.attn_tp_size,
            attn_cp_size=parallel.attn_cp_size,
        )

    def _broadcast_ports_as_server(
        self, endpoint: str, expected_clients: int, worker_ports: list[int]
    ) -> list[int]:
        """Broadcast worker ports to all client nodes."""
        logger.debug(f"Broadcasting worker ports to {expected_clients} client nodes")
        logger.debug(f"Worker ports: {worker_ports}")
        handshake = self._make_worker_port_handshake(worker_ports)

        rep_socket = get_zmq_socket(self.context, zmq.REP, endpoint, True)

        try:
            connected_clients = 0
            while connected_clients < expected_clients:
                # Wait for client handshake
                client_rank = sock_recv(rep_socket)
                logger.debug(f"Received handshake from node {client_rank}")

                # Send worker ports to client
                sock_send(rep_socket, wrap_as_pickle(handshake))
                connected_clients += 1
                logger.debug(
                    f"Sent worker ports to {connected_clients}/{expected_clients} nodes"
                )

            logger.debug("Worker port broadcast completed")
            return worker_ports
        finally:
            if get_exec().moe.elastic_ep_backend is None:
                rep_socket.close()
            else:
                threading.Thread(
                    target=self._reply_ports_as_server,
                    args=(rep_socket, handshake),
                    daemon=True,
                ).start()

    def _reply_ports_as_server(
        self, rep_socket: zmq.Socket, handshake: WorkerPortHandshake
    ):
        """Serve pre-bound worker ports and topology to elastic joiners."""
        while True:
            try:
                client_rank = sock_recv(rep_socket)
            except Exception:
                logger.exception(
                    "Failed to recv/decode handshake in reply thread; continue"
                )
                continue
            logger.debug(f"Received handshake from node {client_rank}")

            # Send worker ports to client
            sock_send(rep_socket, wrap_as_pickle(handshake))
            logger.debug(f"Sent worker ports to node {client_rank}")

    def _receive_ports_as_client(self, endpoint: str) -> WorkerPortHandshake:
        """Receive worker ports from the server node."""
        logger.debug("Connecting to node 0 to receive worker ports")
        node_rank = get_parallel().node_rank

        req_socket = get_zmq_socket(self.context, zmq.REQ, endpoint, False)
        req_socket.setsockopt(zmq.RCVTIMEO, 600 * 1000)  # 10 minute timeout
        req_socket.setsockopt(zmq.SNDTIMEO, 600 * 1000)

        try:
            # Send handshake with our node rank
            sock_send(req_socket, wrap_as_pickle(str(node_rank)))

            # Receive worker ports
            handshake = sock_recv(req_socket)
            if not isinstance(handshake, WorkerPortHandshake):
                raise RuntimeError("Invalid worker-port handshake from node 0")
            logger.debug(
                f"Received {len(handshake.worker_ports)} worker ports from node 0"
            )
            return handshake
        except zmq.Again:
            logger.error("Timeout waiting for worker ports from node 0")
            raise RuntimeError(
                "Failed to receive worker ports from node 0 within timeout"
            )
        finally:
            req_socket.close()

    def launch_dp_attention_schedulers(
        self, server_args: ServerArgs, port_args: PortArgs
    ):
        if get_parallel().dist_init_addr is None:
            bind_host = "127.0.0.1"
        else:
            bind_host = NetworkAddress.parse(get_parallel().dist_init_addr).host

        worker_ports = []
        if get_exec().moe.is_ep_scale_joiner:
            # Scale joiners connect to their pre-bound primary worker sockets.
            primary = NetworkAddress.parse(get_parallel().dist_init_addr)
            primary_endpoint = NetworkAddress(
                primary.host, primary.port + DP_ATTENTION_HANDSHAKE_PORT_DELTA
            ).to_tcp()
            handshake = self._receive_ports_as_client(primary_endpoint)
            parallel = get_parallel()
            validate_matching_attention_topology(
                primary_attn_tp_size=handshake.attn_tp_size,
                primary_attn_cp_size=handshake.attn_cp_size,
                joining_attn_tp_size=parallel.attn_tp_size,
                joining_attn_cp_size=parallel.attn_cp_size,
            )
            primary_replica_size = handshake.attn_tp_size * handshake.attn_cp_size
            offset = physical_ep_rank_to_dp_rank(
                parallel.ep_join_rank_offset,
                primary_replica_size,
            )
            broadcasted_ports = handshake.worker_ports[
                offset : offset + parallel.num_dp_ranks
            ]
            if len(broadcasted_ports) != parallel.num_dp_ranks:
                raise ValueError(
                    "Primary has insufficient reserved attention-DP worker ports "
                    f"for join offset {parallel.ep_join_rank_offset} "
                    f"(requested {parallel.num_dp_ranks}, got "
                    f"{len(broadcasted_ports)})."
                )
        elif get_parallel().node_rank == 0:
            # Elastic primaries reserve sockets for the maximum DP size.
            bind_count = (
                self.max_dp_size
                if get_exec().moe.elastic_ep_backend is not None
                else get_parallel().num_dp_ranks
            )
            for slot in range(bind_count):
                worker_port, worker_socket = get_zmq_socket_on_host(
                    self.context, zmq.PUSH, host=bind_host, restrict_peers=True
                )
                worker_ports.append(worker_port)
                self.workers[slot] = worker_socket
                logger.debug(
                    "Assigned port %s to worker slot %s on host %s",
                    worker_port,
                    slot,
                    bind_host,
                )
            broadcasted_ports = self._broadcast_worker_ports(server_args, worker_ports)
        else:
            broadcasted_ports = self._broadcast_worker_ports(server_args, None)

        self.launch_tensor_parallel_group(
            server_args, port_args, 0, None, broadcasted_ports
        )

    def launch_tensor_parallel_group(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        base_gpu_id: int,
        dp_rank: int | None,
        worker_ports: list[int] | None = None,
    ):
        if not get_parallel().attn_dp_enabled:
            logger.info(f"Launch DP{dp_rank} starting at GPU #{base_gpu_id}.")

        memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=get_exec().features.enable_memory_saver
        )

        scheduler_pipe_readers = []

        pp_size_per_node = max(get_parallel().pp_size // get_parallel().nnodes, 1)
        nnodes_per_pp_rank = max(get_parallel().nnodes // get_parallel().pp_size, 1)
        pp_rank_range = range(
            pp_size_per_node * (get_parallel().node_rank // nnodes_per_pp_rank),
            pp_size_per_node * (get_parallel().node_rank // nnodes_per_pp_rank + 1),
        )

        nnodes_per_tp_group = nnodes_per_pp_rank
        tp_size_per_node = get_parallel().tp_size // nnodes_per_tp_group
        if get_exec().moe.is_ep_scale_joiner:
            # Scale joiners enumerate their full local TP span.
            tp_rank_range = range(get_parallel().tp_size)
            tp_size_per_node = get_parallel().tp_size
        else:
            tp_rank_range = range(
                tp_size_per_node * (get_parallel().node_rank % nnodes_per_tp_group),
                tp_size_per_node * (get_parallel().node_rank % nnodes_per_tp_group + 1),
            )

        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                rank_port_args = port_args

                if get_parallel().attn_dp_enabled:
                    # dp attention has different sharding logic
                    _, _, dp_rank, _ = compute_dp_attention_world_info(
                        tp_rank,
                        get_parallel().tp_size,
                        get_parallel().attn_dp_size,
                        get_parallel().attn_cp_size,
                    )
                    # compute zmq ports for this dp rank
                    rank_port_args = PortArgs.init_new(
                        server_args, dp_rank, worker_ports
                    )
                    if get_exec().moe.is_ep_scale_joiner:
                        # Scale-joiner outputs return through the primary tokenizer.
                        primary_addr = NetworkAddress.parse(
                            get_parallel().dist_init_addr
                        )
                        primary_port_base = primary_addr.port + 1
                        rank_port_args.tokenizer_ipc_name = NetworkAddress(
                            primary_addr.host, primary_port_base
                        ).to_tcp()
                        rank_port_args.detokenizer_ipc_name = NetworkAddress(
                            primary_addr.host, primary_port_base + 1
                        ).to_tcp()
                    # Data parallelism reuses the tensor parallelism group,
                    # so all dp ranks should use the same nccl port.
                    rank_port_args.nccl_port = port_args.nccl_port
                    rank_port_args.instance_id = port_args.instance_id

                gpu_id = (
                    get_device().base_gpu_id
                    + base_gpu_id
                    + ((pp_rank % pp_size_per_node) * tp_size_per_node)
                    + (tp_rank % tp_size_per_node) * get_device().gpu_id_step
                )
                # Derive the child's EP rank for its display label.
                moe_ep_rank = (
                    tp_rank
                    % (get_parallel().tp_size // get_parallel().moe_dp_size)
                    // (
                        get_parallel().tp_size
                        // get_parallel().moe_dp_size
                        // get_parallel().ep_size
                    )
                )

                # Scheduler internals use local ranks; logs use global ranks.
                offset = get_parallel().ep_join_rank_offset
                dp_offset = physical_ep_rank_to_dp_rank(offset, self.attn_replica_size)
                display_tp_rank = tp_rank + offset
                display_moe_ep_rank = moe_ep_rank + offset
                display_dp_rank = dp_rank + dp_offset if dp_rank is not None else None

                with self.env_lock, maybe_reindex_device_id(gpu_id) as gpu_id:
                    scheduler_args = (
                        server_args,
                        rank_port_args,
                        gpu_id,
                        tp_rank,
                        pp_rank,
                        dp_rank,
                    )
                    display_ranks = (
                        display_tp_rank,
                        display_dp_rank,
                        display_moe_ep_rank,
                    )
                    if self.prelaunched_schedulers is not None:
                        _, reader = self.prelaunched_schedulers[pp_rank, tp_rank]
                        reader.send((scheduler_args, display_ranks))
                    else:
                        reader, writer = mp.Pipe(duplex=False)
                        proc = mp.Process(
                            target=self.run_scheduler_process_func,
                            args=(*scheduler_args, writer, *display_ranks),
                        )
                        with (
                            memory_saver_adapter.configure_subprocess(),
                            numa_utils.configure_subprocess(server_args, gpu_id),
                        ):
                            proc.start()
                        self.scheduler_procs.append(proc)
                scheduler_pipe_readers.append(reader)

        # Wait for model to finish loading
        scheduler_info = []
        for i in range(len(scheduler_pipe_readers)):
            scheduler_info.append(scheduler_pipe_readers[i].recv())

        # Pure-DP TP groups launch concurrently. Their ready replies contain
        # only publishers owned by schedulers on this node.
        with self.env_lock:
            self.local_kv_event_sources.extend(
                source
                for info in scheduler_info
                for source in info.get("kv_event_sources", [])
            )

        self._record_scheduler_init_infos(scheduler_info)

    def _record_scheduler_init_infos(self, infos: list[dict]) -> None:
        with self._scheduler_init_info_lock:
            self._scheduler_init_infos.extend(infos)
            self.max_total_num_tokens = infos[0]["max_total_num_tokens"]
            self.max_req_input_len = infos[0]["max_req_input_len"]
            self.startup_time = aggregate_scheduler_startup_times(
                info.get("startup_time") for info in self._scheduler_init_infos
            )

    def get_init_info(self) -> dict:
        """Build the parent handshake without dropping or choosing a replica layout."""
        with self._scheduler_init_info_lock:
            init_info = {
                "max_total_num_tokens": self.max_total_num_tokens,
                "max_req_input_len": self.max_req_input_len,
                "startup_time": self.startup_time,
            }
            layout = merge_l3_layouts(
                [
                    info.get("hicache_object_layout")
                    for info in self._scheduler_init_infos
                ]
            )
        if layout is not None:
            init_info["hicache_object_layout"] = layout
        return init_info

    def dispatch_health_check(self, req: Req) -> None:
        # This policy routes by request metadata, not shared load-balancing state.
        if self.load_balance_method == LoadBalanceMethod.FOLLOW_BOOTSTRAP_ROOM:
            self.follow_bootstrap_room_scheduler(req)
            return

        if self.maybe_external_dp_rank_routing(req):
            return

        active = self._active_workers
        if not active:
            raise RuntimeError("No active DP workers are available for health checks.")

        slot = active[self.health_round_robin_counter % len(active)]
        self.health_round_robin_counter = (self.health_round_robin_counter + 1) % len(
            active
        )
        logger.debug(f"Choose worker {slot} for health check")
        sock_send(self.workers[slot], req)

    def maybe_external_dp_rank_routing(self, req: Req):
        if req.routed_dp_rank is not None:
            rank = req.routed_dp_rank
            if (
                rank < 0
                or rank >= len(self.workers)
                or rank not in self._active_workers
                or self.workers[rank] is None
            ):
                raise ValueError(f"DP rank {rank} is not active.")
            logger.debug(f"Direct routing to DP rank {rank}")
            sock_send(self.workers[rank], req)
            return True
        return False

    def round_robin_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return

        active = self._active_workers
        if not active:
            raise RuntimeError("No active DP workers are available for routing.")

        slot = active[self.round_robin_counter % len(active)]
        self.round_robin_counter = (self.round_robin_counter + 1) % len(active)
        logger.debug(f"Choose worker {slot}")
        sock_send(self.workers[slot], req)

    def follow_bootstrap_room_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return

        assert req.bootstrap_room is not None, (
            "req.bootstrap_room should not be None. Do not send requests directly to "
            "prefill or decode instances; send to the router instead."
        )
        target_rank = req.bootstrap_room % len(self.workers)
        sock_send(self.workers[target_rank], req)

    def total_requests_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return
        target_worker = self.dp_budget.dispatch(LoadBalanceMethod.TOTAL_REQUESTS)
        sock_send(self.workers[target_worker], req)

    def total_tokens_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return
        # input_embeds requests carry input_ids=None.
        estimated_tokens = (
            len(req.input_ids) if req.input_ids is not None else len(req.input_embeds)
        )
        target_worker = self.dp_budget.dispatch(
            LoadBalanceMethod.TOTAL_TOKENS, estimated_tokens=estimated_tokens
        )
        sock_send(self.workers[target_worker], req)

    def late_bind_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            rank = req.routed_dp_rank
            budget = self.dp_budget
            budget.record(rank, budget.need(rank, len(req.input_ids), req), req.rid)
            return
        self.late_binder.arrive(req)

    def event_loop(self):
        while True:
            while True:
                self.soft_watchdog.feed()
                try:
                    recv_req = sock_recv(self.recv_from_tokenizer, flags=zmq.NOBLOCK)
                except zmq.ZMQError:
                    break
                self._request_dispatcher(recv_req)

    def event_loop_late_bind(self):
        """event_loop that also binds the requests prefill reported ready."""
        while True:
            while True:
                self.soft_watchdog.feed()
                try:
                    recv_req = sock_recv(self.recv_from_tokenizer, flags=zmq.NOBLOCK)
                except zmq.ZMQError:
                    break
                self._request_dispatcher(recv_req)
            self.late_binder.poll()


def run_scheduler_process_with_init_pipe(run_scheduler_process_func: Callable, pipe):
    # Unpickling the callable imports the scheduler before waiting for DP setup.
    kill_itself_when_parent_died()
    try:
        scheduler_args, display_ranks = pipe.recv()
        run_scheduler_process_func(*scheduler_args, pipe, *display_ranks)
    finally:
        pipe.close()


def run_data_parallel_controller_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    pipe_writer,
    run_scheduler_process_func: Callable = run_scheduler_process,
    prelaunched_schedulers: dict[tuple[int, int], tuple[int, Connection]] | None = None,
):
    setproctitle.setproctitle("sglang::data_parallel_controller")
    faulthandler.enable()
    kill_itself_when_parent_died()
    parent_process = psutil.Process().parent()

    load_plugins()
    # This process reads the config namespaces before spawning schedulers.
    publish(server_args, role="dp_controller")
    configure_logger(server_args)
    if get_observability().enable_trace:
        process_tracing_init(
            get_observability().otlp_traces_endpoint,
            get_observability().otlp_service_name,
            trace_modules=get_observability().trace_modules,
        )
        thread_label = "DP Controller"
        if get_disagg().disaggregation_mode == "prefill":
            thread_label = "Prefill DP Controller"
        elif get_disagg().disaggregation_mode == "decode":
            thread_label = "Decode DP Controller"
        trace_set_thread_info(thread_label)

    try:
        controller = DataParallelController(
            server_args, port_args, run_scheduler_process_func, prelaunched_schedulers
        )
        scheduler_pids = (
            [pid for pid, _ in prelaunched_schedulers.values()]
            if prelaunched_schedulers is not None
            else [proc.pid for proc in controller.scheduler_procs if proc is not None]
        )
        init_info = {
            "status": "ready",
            **controller.get_init_info(),
            SCHEDULER_PIDS_ARG: scheduler_pids,
        }
        if get_serving().grpc_port is not None and not (
            get_serving().smg_grpc_mode or get_serving().grpc_mode
        ):
            init_info["kv_event_sources"] = sorted(
                controller.local_kv_event_sources, key=lambda source: source["dp_rank"]
            )
        pipe_writer.send(init_info)
        # The primary owns routing for the expanded scheduler set.
        if get_parallel().node_rank == 0 and not get_exec().moe.is_ep_scale_joiner:
            controller.event_loop()
        if prelaunched_schedulers is not None:
            # The launcher owns these processes. Their pipes close when they exit.
            wait([pipe for _, pipe in prelaunched_schedulers.values()])
        for proc in controller.scheduler_procs:
            proc.join()
            logger.error(
                f"Scheduler or DataParallelController {proc.pid} terminated with {proc.exitcode}"
            )
    except Exception:
        logger.error(
            f"DataParallelController hit an exception: {traceback.format_exc()}"
        )
        parent_process.send_signal(signal.SIGQUIT)
