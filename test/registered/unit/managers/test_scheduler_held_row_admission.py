"""A request that already holds a req_to_token row is not counted twice at admission (#38118, #35537),
a parked chunked request lets no one be admitted ahead of it, the shortest-prefill-first
load scaling reaches admission, a request requeued after a failed KV load is not
starved by shorter arrivals (SGLANG_DISAGG_PREFILL_RETRY_KEEPS_PLACE), and aged
shortest-prefill-first bounds a long request's wait and lets short requests pass a long
head that must wait for the in-flight chunk."""

import inspect
import itertools
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.pp_schedule_replay import PPScheduleReplay
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    SchedulePolicy,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.shortest_prefill_load import ShortestPrefillLoadScaling
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats
from sglang.srt.runtime_context import get_context
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

NUM_ROWS = 4


class _Req:
    owner_list = None

    def __init__(self, holds_row, rid=None, input_len=0, prefix_len=0):
        self.rid = rid
        self.origin_input_ids = [0] * input_len
        self.output_ids = []
        self.full_untruncated_fill_ids = self.origin_input_ids
        self.num_matched_prefix_tokens = prefix_len
        self.prefix_len = prefix_len
        self.arrival_processed_tokens = 0
        self.cache_request_handle = None
        self.time_stats = SimpleNamespace(wait_queue_entry_time=0.0)
        self.kv = SimpleNamespace(holds_kv=holds_row, holds_mamba=False)
        self.beam_group = None
        self.token_indices_to_pool = None

    @property
    def seqlen(self):
        return len(self.origin_input_ids) + len(self.output_ids)

    def init_next_round_input(self, tree_cache=None, **_):
        pass


class _Adder(PrefillAdder):
    """Admits whatever the gate lets through; the final chunk joins first."""

    def __init__(self, *args, **kwargs):
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.rem_chunk_tokens = 0

    def add_chunked_req(self, req):
        self.can_run_list.append(req)
        return None

    def budget_state(self):
        return AddReqResult.CONTINUE

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE


class _ParkingAdder(_Adder):
    """The chunked request finds no budget and stays out of the batch."""

    def add_chunked_req(self, req):
        return req


class _LimitsAdder(_Adder):
    """Records the pass limits it gets; the chunked request may continue."""

    def __init__(self, chunk_continues, *args, **kwargs):
        super().__init__()
        limits = inspect.signature(PrefillAdder).bind(*args, **kwargs).arguments
        self.chunk_continues = chunk_continues
        self.rem_input_tokens = limits["rem_input_tokens"]
        self.rem_chunk_tokens = limits["rem_chunk_tokens"]
        self.chunked_req_limit = None

    def add_chunked_req(self, req):
        self.can_run_list.append(req)
        return req if self.chunk_continues else None


class _SizedReq(_Req):
    def __init__(self, rid, tokens):
        super().__init__(holds_row=False, rid=rid)
        self.tokens = tokens


class _OneChunkAdder(_Adder):
    """Admits whole requests into the chunk budget. Like PrefillAdder under
    shortest-prefill-first, it refuses a request that needs a second chunk."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.rem_chunk_tokens = 8

    def add_chunked_req(self, req):
        self.can_run_list.append(req)
        self.rem_chunk_tokens -= 4
        return req

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        if req.tokens > self.rem_chunk_tokens:
            return AddReqResult.CHUNK_IN_FLIGHT
        self.can_run_list.append(req)
        self.rem_chunk_tokens -= req.tokens
        return AddReqResult.CONTINUE


class _ChunkLimitAdder(_LimitsAdder):
    """As PrefillAdder under shortest-prefill-first: the chunked request runs up
    to chunked_req_limit, a waiter runs whole, and a waiter that needs a second
    chunk is refused."""

    def add_chunked_req(self, req):
        self.can_run_list.append(req)
        self.rem_chunk_tokens -= min(
            self.rem_chunk_tokens, self.chunked_req_limit or self.rem_chunk_tokens
        )
        return req

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        work = len(req.full_untruncated_fill_ids) - req.prefix_len
        if work > self.rem_chunk_tokens:
            return AddReqResult.CHUNK_IN_FLIGHT
        self.can_run_list.append(req)
        self.rem_chunk_tokens -= work
        return AddReqResult.CONTINUE


class _BatchBuilt(Exception):
    pass


class TestHeldRowAdmission(CustomTestCase):
    def _scheduler(
        self, disaggregation_mode, running, final_chunk, waiting, adder_class=_Adder
    ):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(waiting, s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        move([final_chunk], s.chunked_reqs)
        s.min_free_slots_delayer = None
        s.invariant_checker = Mock()
        s.policy = Mock(
            _bounded_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
            admission_candidates=lambda waiting: iter(waiting),
        )
        s.policy.shortest_prefill_chunk_limit.return_value = None
        s.policy.prefill_token_budget.return_value = None
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = 8192
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: adder_class
        s.request_retirer = None
        s.page_size = 1
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, storage_prefetch_retries=None
        )
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = 1 << 20
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = NUM_ROWS
        s.dllm_config = None
        s.enable_lora = False
        s.disaggregation_mode = disaggregation_mode
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = []
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.model_config = None
        s.spec_algorithm = None
        # The final chunk and the running requests hold rows; one row is free.
        s.req_to_token_pool = SimpleNamespace(
            available_size=lambda: NUM_ROWS - len(running) - 1
        )
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        return s

    def _admitted(self, disaggregation_mode):
        running = [_Req(holds_row=True), _Req(holds_row=True)]
        final_chunk = _Req(holds_row=True)
        waiting = _Req(holds_row=False)
        running_batch = ScheduleBatch(reqs=running)
        s = self._scheduler(disaggregation_mode, running, final_chunk, [waiting])

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None, running_batch=running_batch
                )
        return (
            built.exception.args[0],
            running_batch.batch_is_full,
            final_chunk,
            waiting,
        )

    def test_final_chunk_leaves_the_free_row_to_a_waiting_request(self):
        for mode in (DisaggregationMode.NULL, DisaggregationMode.PREFILL):
            with self.subTest(mode=mode):
                can_run_list, batch_is_full, final_chunk, waiting = self._admitted(mode)
                self.assertEqual(can_run_list, [final_chunk, waiting])
                self.assertFalse(batch_is_full)

    def test_parked_chunk_admits_no_waiting_request(self):
        running = [_Req(holds_row=True)]
        parked = _Req(holds_row=True)
        waiting = _Req(holds_row=False)
        running_batch = ScheduleBatch(reqs=running)
        s = self._scheduler(
            DisaggregationMode.NULL, running, parked, [waiting], _ParkingAdder
        )
        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=_BatchBuilt),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            new_batch, _ = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
        self.assertIsNone(new_batch)
        self.assertIs(s.chunked_req, parked)
        self.assertEqual(list(s.waiting_queue), [waiting])

    def test_aged_head_waiting_for_the_chunk_lets_shorts_pass(self):
        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt([req.rid for req in can_run_list])

        for factor, expect_shorts in ((0.5, True), (0.0, False)):
            with self.subTest(aging_factor=factor):
                chunk = _Req(holds_row=True, rid="chunk")
                giant = _SizedReq("giant", 600)
                short, shorter = _SizedReq("short", 3), _SizedReq("shorter", 1)
                s = self._scheduler(
                    DisaggregationMode.PREFILL,
                    [],
                    chunk,
                    [giant, short, shorter],
                    _OneChunkAdder,
                )
                s.policy.shortest_prefill_aging_factor = factor
                with (
                    get_context().override_server_args(
                        pp_max_micro_batch_size=NUM_ROWS
                    ),
                    patch.object(ScheduleBatch, "init_new", side_effect=capture),
                    patch("sglang.srt.managers.scheduler.set_time_batch"),
                ):
                    with self.assertRaises(_BatchBuilt) as built:
                        s._get_new_batch_prefill_raw(
                            prefill_delayer_single_pass=None,
                            running_batch=ScheduleBatch(reqs=[]),
                        )
                # Without aging the giant is never the head; the refusal still stops.
                self.assertEqual(
                    built.exception.args[0],
                    ["chunk", "short", "shorter"] if expect_shorts else ["chunk"],
                )
                self.assertEqual(
                    list(s.waiting_queue),
                    [giant] if expect_shorts else [giant, short, shorter],
                )

    def _build_batch(self, s, running_batch, chunk_continues, adder_class=_LimitsAdder):
        adders = []

        def make_adder(*args, **kwargs):
            adders.append(adder_class(chunk_continues, *args, **kwargs))
            return adders[-1]

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        s.get_prefill_adder_class = lambda: make_adder
        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None, running_batch=running_batch
                )
        return built.exception.args[0], adders[0]

    def _admit_beside_chunk(self, chunk_continues):
        # 4096 tokens left in the chunk and 4096 waiting: the class boundary
        # halves twice to 2048, and the budget doubles once to 2048.
        policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_load_scaling=ShortestPrefillLoadScaling.resolve(
                chunked_prefill_size=8192,
                halving_chunks=0.5,
                decay_start_chunks=0,
                budget_min_ratio=0.125,
                budget_doubling_chunks=1,
            ),
        )
        chunk = _Req(holds_row=True, rid="chunk", input_len=6096, prefix_len=2000)
        small = _Req(holds_row=False, rid="small", input_len=500)
        mid = _Req(holds_row=False, rid="mid", input_len=3596)
        s = self._scheduler(DisaggregationMode.NULL, [], chunk, [mid, small])
        s.policy = policy
        with patch.object(policy, "_compute_prefix_matches", return_value=set()):
            can_run_list, adder = self._build_batch(
                s, ScheduleBatch(reqs=[]), chunk_continues
            )
        return [req.rid for req in can_run_list], adder

    def test_arrival_ordered_request_waits_only_beside_a_continuing_chunk(self):
        for chunk_continues, admitted in (
            (True, ["chunk", "small"]),
            (False, ["chunk", "small", "mid"]),
        ):
            with self.subTest(chunk_continues=chunk_continues):
                self.assertEqual(self._admit_beside_chunk(chunk_continues)[0], admitted)

    def test_aged_head_and_chunk_leave_room_for_shorts(self):
        """The real policy with aging: a giant aged to the queue head waits for the
        chunk in flight, the chunk leaves the shorts behind the giant up to half
        the pass, and the shorts run beside it. Without aging the giant is last."""
        processed = 2_000_000
        for factor in (0.5, 0.0):
            with self.subTest(aging_factor=factor):
                policy = SchedulePolicy(
                    policy="shortest-prefill-first",
                    tree_cache=RadixCache.create_simulated(),
                    enable_hierarchical_cache=True,
                    enable_priority_scheduling=False,
                    schedule_low_priority_values_first=False,
                    shortest_prefill_aging_factor=factor,
                )
                chunk = _Req(True, rid="chunk", input_len=40_000, prefix_len=8192)
                giant = _Req(False, rid="giant", input_len=600_000)
                a = _Req(False, rid="a", input_len=1000)
                b = _Req(False, rid="b", input_len=2000)
                a.arrival_processed_tokens = b.arrival_processed_tokens = processed
                s = self._scheduler(
                    DisaggregationMode.PREFILL, [], chunk, [a, b, giant]
                )
                s.policy = policy
                s.processed_tokens_counter = processed
                with patch.object(
                    policy, "_compute_prefix_matches", return_value=set()
                ):
                    can_run_list, adder = self._build_batch(
                        s, ScheduleBatch(reqs=[]), True, _ChunkLimitAdder
                    )
                self.assertEqual([r.rid for r in can_run_list], ["chunk", "a", "b"])
                self.assertEqual(adder.chunked_req_limit, 8192 - 3000)
                self.assertEqual(list(s.waiting_queue), [giant])

    def test_mixed_decode_rows_do_not_come_out_of_the_budget(self):
        """With mixed chunk the adder takes the decode rows out of its limits, so a
        token budget must reach it with those rows added back."""
        running = [_Req(holds_row=True), _Req(holds_row=True)]
        s = self._scheduler(
            DisaggregationMode.NULL, running, _Req(holds_row=True), [_Req(False)]
        )
        s.is_mixed_chunk = True
        s.policy.prefill_token_budget.return_value = 1024
        _, adder = self._build_batch(s, ScheduleBatch(reqs=running), False)
        self.assertEqual(adder.rem_input_tokens, 1024 + len(running))
        self.assertEqual(adder.rem_chunk_tokens, 1024 + len(running))


CHUNK = 4096
PROMPT = 600_000  # the retry's first attempt matched all but 365 tokens of it
SHORT = 6000  # each newer arrival needs two chunks
PASSES = 60
AGING = 8.0  # a plain miss of PROMPT outranks a fresh SHORT after ~74K tokens


class _ChunkAdder(_Adder):
    """A pass budget of CHUNK tokens and one unfinished chunked request at a time,
    as PrefillAdder under shortest-prefill-first."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.rem_chunk_tokens = CHUNK

    def budget_state(self):
        if self.rem_chunk_tokens <= 0:
            return AddReqResult.OTHER
        return AddReqResult.CONTINUE

    def _take(self, req):
        """Runs this pass's part of req; whether req needs another chunk."""
        total = len(req.full_untruncated_fill_ids)
        take = min(total - req.prefix_len, self.rem_chunk_tokens)
        req.prefix_len += take
        req.extend_input_len = take
        self.rem_chunk_tokens -= take
        self.can_run_list.append(req)
        return total > req.prefix_len

    def add_chunked_req(self, req):
        return req if self._take(req) else None

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        work = len(req.full_untruncated_fill_ids) - req.prefix_len
        if work > self.rem_chunk_tokens and has_chunked_req:
            return AddReqResult.CHUNK_IN_FLIGHT  # Only one unfinished chunked request.
        if self._take(req):
            self.new_chunked_req = req
        return self.budget_state()


def _prompt_req(rid, prompt, matched, arrived):
    req = FakeReq(
        rid=rid,
        origin_input_ids=range(prompt),
        output_ids=[],
        full_untruncated_fill_ids=range(prompt),
        num_matched_prefix_tokens=matched,
        prefix_len=matched,
        arrival_processed_tokens=0,
        cache_request_handle=None,
        time_stats=SchedulerReqTimeStats(disagg_mode=DisaggregationMode.PREFILL),
        kv=SimpleNamespace(holds_kv=False),
        beam_group=None,
        token_indices_to_pool=None,
        init_next_round_input=lambda tree_cache=None, **_: None,
    )
    req.time_stats.set_wait_queue_entry_time(arrived)
    return req


class TestFailedLoadRetryKeepsPlace(CustomTestCase):
    """Under shortest-prefill-first a pass admits one unfinished chunked request
    and stops at the first request it cannot add. The retry of a failed KV load
    is a forced miss ranked by its whole prompt, so while shorter requests keep
    arriving it never reaches the head unless it keeps its place."""

    def _stage(self, keeps_place, replay, failed_load=True, aging=0.0):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.min_free_slots_delayer = None
        s.invariant_checker = Mock()
        s.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_aging_factor=aging,
        )
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = CHUNK
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: _ChunkAdder
        s.request_retirer = None
        s.page_size = 1
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, storage_prefetch_retries=None, finish=Mock()
        )
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = CHUNK
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = 1 << 20
        s.dllm_config = None
        s.enable_lora = False
        s.disaggregation_mode = DisaggregationMode.PREFILL
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.model_config = None
        s.spec_algorithm = None
        s.req_to_token_pool = SimpleNamespace(available_size=lambda: 1 << 20)
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        if replay is not None:
            # SGLANG_PP_EXECUTOR_MODE / SGLANG_PP_REPLAY_SCHEDULE: stage 0 ranks,
            # later stages adopt its order.
            s._pp_replay = PPScheduleReplay.__new__(PPScheduleReplay)
            s._pp_replay.replay, s._pp_replay.ex = True, True
            s._pp_replay.is_first = replay == 0
            s._pp_replay.strict = True
            s._pp_replay.n_mismatch = s._pp_replay.n_pass = 0
        clock = itertools.count(1)
        in_flight = _prompt_req("in-flight", SHORT, 0, next(clock))
        in_flight.prefix_len = CHUNK
        move([in_flight], s.chunked_reqs)
        retry = _prompt_req("retry", PROMPT, PROMPT - 365, next(clock))
        if not failed_load:  # (the same prompt, never loaded: a plain miss)
            retry.num_matched_prefix_tokens = retry.prefix_len = 0
            move([retry], s.waiting_queue)
            return s, retry, clock
        move([retry], s.disagg_prefill_transfer_queue)
        retry.reset_for_retract = Mock()
        retry.clear_requested_finish = Mock()
        retry.advance_cache_request_handle = Mock()
        retry.disagg_kv_sender = SimpleNamespace(curr_idx=3)
        retry.disagg_decode_prefix_len = 0
        # The load failed; every stage requeues it at the same input boundary.
        with (
            patch.dict(
                os.environ,
                {"SGLANG_DISAGG_PREFILL_RETRY_KEEPS_PLACE": str(int(keeps_place))},
            ),
            patch("sglang.srt.disaggregation.prefill.release_kv_cache"),
        ):
            s.requeue_failed_load(retry)
        # Atrium forgets the failed load: the retry's next lookup is a miss.
        retry.num_matched_prefix_tokens = retry.prefix_len = 0
        return s, retry, clock

    @staticmethod
    def _pass(s, n, arrived):
        """One pass with one more short arrival; the rids of the batch it builds.
        Its launch adds the batch's tokens to the aging counter, as
        Scheduler._on_step_launch does."""
        short = _prompt_req(f"short-{n}", SHORT, 0, arrived)
        short.arrival_processed_tokens = s.processed_tokens_counter
        move([short], s.waiting_queue)

        def capture(can_run_list, *args, **kwargs):
            s.processed_tokens_counter += sum(r.extend_input_len for r in can_run_list)
            raise _BatchBuilt([req.rid for req in can_run_list])

        with (
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
            patch.object(s.policy, "_compute_prefix_matches", return_value=set()),
        ):
            try:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=[]),
                )
            except _BatchBuilt as built:
                return built.args[0]
        raise AssertionError("no batch")

    def _run(self, keeps_place, replay=False, failed_load=True, aging=0.0):
        """Two PP stages, each with its own queue, take the same passes. Returns
        each pass's batch (the same on both stages) and each stage's retry."""
        stages = [
            self._stage(keeps_place, rank if replay else None, failed_load, aging)
            for rank in range(2)
        ]
        batches = []
        with get_context().override_server_args(
            pp_max_micro_batch_size=1 << 20,
            optimistic_prefill_attempts=1,
            disaggregation_decode_allocation_policy="prefill_complete",
        ):
            for s, retry, _ in stages:
                self.assertEqual(list(s.waiting_queue), [retry])
                self.assertEqual(s.policy._shortest_prefill_work(retry), PROMPT)
            for n in range(PASSES):
                arrived = [next(clock) for _, _, clock in stages]
                first = self._pass(stages[0][0], n, arrived[0])
                if replay:
                    perm = stages[0][0]._pp_replay._perm
                    decision = {"perm": perm, "qlen": len(perm)}
                    stages[1][0]._pp_replay._decision = decision
                self.assertEqual(self._pass(stages[1][0], n, arrived[1]), first)
                batches.append(first)
        return batches, stages

    def test_without_the_switch_the_retry_waits_behind_every_shorter_arrival(self):
        for replay in (False, True):
            with self.subTest(replay=replay):
                batches, stages = self._run(keeps_place=False, replay=replay)
                self.assertEqual(batches[0], ["in-flight", "short-0"])
                self.assertFalse(any("retry" in batch for batch in batches))
                for s, retry, _ in stages:
                    self.assertIn(retry, list(s.waiting_queue))
                    self.assertEqual(s.disagg_void_retries, ())

    def test_with_the_switch_the_retry_goes_right_after_the_chunk_in_flight(self):
        for replay in (False, True):
            with self.subTest(replay=replay):
                batches, stages = self._run(keeps_place=True, replay=replay)
                self.assertEqual(batches[0], ["in-flight", "retry"])
                self.assertEqual(batches[1:], [["retry"]] * (PASSES - 1))
                for s, retry, _ in stages:
                    self.assertEqual(s.disagg_void_retries, [])  # (left at admission)
                    self.assertNotIn(retry, list(s.waiting_queue))
                    self.assertIs(s.chunked_req, retry)

    def test_with_the_switch_and_no_failed_load_every_pass_is_native(self):
        """No retry waiting: ranking and admission run exactly as with the switch
        off; the retry step never runs and the retry list is never written."""
        switch = "SGLANG_DISAGG_PREFILL_RETRY_KEEPS_PLACE"
        with patch.dict(os.environ, {switch: "0"}):
            native, _ = self._run(keeps_place=False, failed_load=False)
        for replay in (False, True):
            with (
                self.subTest(replay=replay),
                patch.dict(os.environ, {switch: "1"}),
                patch.object(
                    SchedulePolicy,
                    "_put_void_retries_first",
                    side_effect=AssertionError("not the native path"),
                ),
            ):
                batches, stages = self._run(
                    keeps_place=True, replay=replay, failed_load=False
                )
                self.assertEqual(batches, native)
                for s, _, _ in stages:
                    self.assertIs(s.disagg_void_retries, Scheduler.disagg_void_retries)

    def test_aging_bounds_the_wait_of_a_plain_miss(self):
        """A plain miss ranked by its whole prompt: with aging it goes ahead of
        every request that arrives once (PROMPT - SHORT) / AGING tokens have been
        processed since it arrived, the same on both stages; without aging it
        never runs."""
        boundary = (PROMPT - SHORT) / AGING
        for aging, replay in itertools.product((0.0, AGING), (False, True)):
            with self.subTest(aging=aging, replay=replay):
                batches, stages = self._run(
                    keeps_place=False, replay=replay, failed_load=False, aging=aging
                )
                giant_passes = [
                    i for i, batch in enumerate(batches) if "retry" in batch
                ]
                if not aging:
                    self.assertEqual(giant_passes, [])
                    continue
                first = giant_passes[0]
                # Once admitted it chunks through every later pass.
                self.assertEqual(giant_passes, list(range(first, PASSES)))
                ran_before = {rid for batch in batches[:first] for rid in batch}
                for s, _, _ in stages:
                    shorts = [
                        r
                        for r in itertools.chain(
                            s.prefill_launched_reqs, s.chunked_reqs, s.waiting_queue
                        )
                        if r.rid.startswith("short-")
                    ]
                    self.assertEqual(len(shorts), PASSES)
                    arrivals = {r.rid: r.arrival_processed_tokens for r in shorts}
                    self.assertLess(
                        max(arrivals[rid] for rid in ran_before if rid in arrivals),
                        boundary,
                    )
                    self.assertGreaterEqual(
                        min(a for rid, a in arrivals.items() if rid not in ran_before),
                        boundary,
                    )

    def test_an_aborted_retry_leaves_no_place_behind(self):
        s, retry, clock = self._stage(keeps_place=True, replay=None)
        s.waiting_queue._leave([retry])  # (as the retirer does for an abort)
        with get_context().override_server_args(
            pp_max_micro_batch_size=1 << 20,
            optimistic_prefill_attempts=1,
            disaggregation_decode_allocation_policy="prefill_complete",
        ):
            self.assertEqual(s.disagg_void_retries, [retry])
            self.assertEqual(self._pass(s, 0, next(clock)), ["in-flight", "short-0"])
        self.assertEqual(s.disagg_void_retries, [])


if __name__ == "__main__":
    unittest.main()
