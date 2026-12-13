"""A request that already holds a req_to_token row is not counted twice at admission (#38118, #35537)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from collections import Counter, defaultdict, deque

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.bootstrap import ReserveGate
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.allocation import paged_extend_num_tokens
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

NUM_ROWS = 4


class _Req:
    def __init__(self, holds_row):
        self.kv = SimpleNamespace(holds_kv=holds_row)
        self.extend_end = None
        self.beam_group = None
        self.token_indices_to_pool = None
        self.inflight_middle_chunks = 0

    def init_next_round_input(self, tree_cache=None):
        pass


class _Adder:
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


class _BatchBuilt(Exception):
    pass


class TestHeldRowAdmission(CustomTestCase):
    def _scheduler(self, disaggregation_mode, running, final_chunk, waiting):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = waiting
        s.chunked_req = final_chunk
        s.min_free_slots_delayer = None
        s.policy = Mock()
        s.policy.shortest_prefill_chunk_limit.return_value = None
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = 8192
        s.dynamic_chunk_sizer = None
        s.pp_min_chunked_prefill_size = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: _Adder
        s.page_size = 1
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, storage_prefetch_retries=None
        )
        s.token_to_kv_pool_allocator = None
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
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.model_config = None
        s.enable_overlap = False
        s.spec_algorithm = None
        # The final chunk and the running requests hold rows; one row is free.
        s.req_to_token_pool = SimpleNamespace(
            available_size=lambda: NUM_ROWS - len(running) - 1
        )
        s.beam_coordinator = SimpleNamespace(pending_member_rows=lambda batch: 0)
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

    def test_prefill_start_admits_only_requests_decode_has_reserved(self):
        """Under prefill_start a request decode has not reserved is never computed;
        under the other policies a pending (optimistic) request is admitted as before."""
        for prefill_start in (True, False):
            with self.subTest(prefill_start=prefill_start):
                pending, reserved = _Req(holds_row=False), _Req(holds_row=False)
                pending.pending_bootstrap, reserved.pending_bootstrap = True, False
                s = self._scheduler(
                    DisaggregationMode.PREFILL, [], None, [pending, reserved]
                )
                s.disagg_prefill_bootstrap_queue = SimpleNamespace(
                    prefill_start=prefill_start, queue=[]
                )

                def capture(can_run_list, *args, **kwargs):
                    raise _BatchBuilt(list(can_run_list))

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
                self.assertEqual(
                    built.exception.args[0],
                    [reserved] if prefill_start else [pending, reserved],
                )
                self.assertEqual(s.waiting_queue, [pending] if prefill_start else [])


class _RelayGroup:
    """In-process PP group: what a stage sends lands in the next stage's inbox."""

    def __init__(self, rank, inboxes):
        self.rank_in_group = rank
        self._inboxes = inboxes

    def send_object(self, obj, dst, async_send=False, tag=0):
        self._inboxes[dst].append(obj)
        return []

    def recv_object(self, src, tag=0):
        return self._inboxes[self.rank_in_group].popleft()


class _FakeDecode:
    """Decode as prefill's PP0 sees it: a room it was asked to reserve becomes
    WaitingForInput one pass later; a room it fails becomes Failed."""

    def __init__(self):
        self.status = {}
        self.asked = {}
        self.reserved_at = {}
        self.full_until = {}  # rid -> first pass its decode group has room for it

    def tick(self, pass_no):
        for rid, asked_at in self.asked.items():
            if (
                max(asked_at + 1, self.full_until.get(rid, 0)) <= pass_no
                and self.status[rid] == KVPoll.Bootstrapping
            ):
                self.status[rid] = KVPoll.WaitingForInput
                self.reserved_at[rid] = pass_no


def _room(rid):
    return int.from_bytes(rid.encode(), "big")


class _StageSender:
    def __init__(self, decode, rid, stage, gate=None):
        self.decode, self.rid, self.stage, self.gate = decode, rid, stage, gate

    def poll_pp_consensus(self):
        assert self.stage == 0, "only PP0 polls; later stages take its relay"
        return self.decode.status[self.rid]

    def can_request_reservation(self):
        assert self.stage == 0
        return self.gate is None or self.gate.has_endpoint(_room(self.rid))

    def request_reservation(self):
        assert self.stage == 0
        self.decode.asked.setdefault(self.rid, self.decode.pass_no)

    def pop_decode_prefix_len(self):
        return 0

    def init(self, num_pages, metadata_buffer_index):
        pass


class TestPrefillStartPasses(CustomTestCase):
    """prefill_start through the PP prefill pass order (intake, then admission) on
    two stages: an idle first pass, then requests that wait for decode's
    reservation, a decode-side failure, and a bounded lookahead."""

    LOOKAHEAD = 2

    def _stage(self, stage, inboxes):
        s = TestHeldRowAdmission._scheduler(self, DisaggregationMode.PREFILL, [], None, [])
        s.max_running_requests = 8
        s.running_batch = ScheduleBatch(reqs=[])
        s.enable_priority_scheduling = False
        s.req_to_token_pool = SimpleNamespace(available_size=lambda: 8)
        s.prefill_delayer = None
        s.hisparse_coordinator = None
        s.enable_hierarchical_cache = False
        s.tp_worker.model_runner.prefill_aware_swa = False
        s.load_inquirer = SimpleNamespace(_get_num_pending_tokens=lambda **kw: 0)
        s.attn_cp_cpu_group = s.attn_tp_cpu_group = None
        s.pp_group = _RelayGroup(stage, inboxes)
        s.handle_bootstrap_failure = Mock()
        s.token_to_kv_pool_allocator = SimpleNamespace(page_size=1)
        q = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        q.scheduler_stage_metrics = None
        q.prefill_start = True
        q.pp_size, q.pp_rank = 2, stage
        q.asks_reservations = stage == 0
        q.reserve_lookahead = self.LOOKAHEAD
        q.reserve_ask_fifo = False
        q._reserve_asks, q._reserve_log_at = 0, 0.0
        q.pp_poll_sync_work_list = []
        q.queue = []
        free = list(range(8))
        q.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            available_size=lambda: len(free), alloc=free.pop
        )
        q.scheduler = s
        s.disagg_prefill_bootstrap_queue = q
        return s

    def _req(self, decode, rid, stage, gate=None):
        req = _Req(holds_row=False)
        req.rid = rid
        req.bootstrap_room = _room(rid)
        req.disagg_reserve_group = None
        req.disagg_kv_sender = _StageSender(decode, rid, stage, gate)
        req.pending_bootstrap = True
        req.disagg_reserve_asked = False
        req.metadata_buffer_index = -1
        req.origin_input_ids = [0] * 4
        req.is_retracted = False
        req.arrival_processed_tokens = None
        req.time_stats = Mock(wait_queue_entry_time=0.0)
        return req

    def test_requests_run_only_after_decode_reserved_them_on_every_stage(self):
        decode = _FakeDecode()
        inboxes = defaultdict(deque)
        stages = [self._stage(stage, inboxes) for stage in range(2)]
        arrivals = {1: ["a", "b", "c"], 2: ["d"]}
        decode_fails = {3: "d"}
        admitted = [defaultdict(list) for _ in stages]

        def capture(can_run_list, *args, **kwargs):
            return Mock(reqs=list(can_run_list))

        with (
            get_context().override_server_args(pp_max_micro_batch_size=8),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
            patch("sglang.srt.managers.scheduler.PrefillStats"),
            patch(
                "sglang.srt.disaggregation.utils._all_reduce_polls",
                side_effect=lambda polls, group: polls,
            ),
        ):
            for pass_no in range(7):
                decode.pass_no = pass_no
                decode.tick(pass_no)
                for rid in arrivals.get(pass_no, []):
                    decode.status[rid] = KVPoll.Bootstrapping
                if pass_no in decode_fails:
                    decode.status[decode_fails[pass_no]] = KVPoll.Failed
                for stage, s in enumerate(stages):
                    for rid in arrivals.get(pass_no, []):
                        s.disagg_prefill_bootstrap_queue.queue.append(
                            self._req(decode, rid, stage)
                        )
                    SchedulerPPMixin.process_bootstrapped_queue(s)
                    plan = Scheduler.get_new_batch_prefill(s, s.running_batch)
                    if plan.batch_to_run is not None:
                        admitted[stage][pass_no] = [
                            r.rid for r in plan.batch_to_run.reqs
                        ]
                    held = [
                        r
                        for r in s.waiting_queue
                        if not r.pending_bootstrap or r.disagg_reserve_asked
                    ]
                    self.assertLessEqual(len(held), self.LOOKAHEAD)

        self.assertEqual(admitted[0], admitted[1])
        self.assertNotIn(0, admitted[0])
        for pass_no, rids in admitted[0].items():
            for rid in rids:
                self.assertLess(decode.reserved_at[rid], pass_no + 1)
        ran = sorted(rid for rids in admitted[0].values() for rid in rids)
        self.assertEqual(ran, ["a", "b", "c"])
        for s in stages:
            self.assertEqual(s.waiting_queue, [])
            self.assertEqual(
                [c.args[0].rid for c in s.handle_bootstrap_failure.call_args_list],
                ["d"],
            )

    def test_per_dgroup_lookahead_runs_a_group_with_room_on_every_stage(self):
        """Decode group A (two ranks, the second registering a pass late) is full
        until pass 4. One shared window holds both asks for A, so B's requests wait
        for A; per decode group they are asked and run meanwhile. Either way every
        stage admits the same requests in the same pass."""
        expected = {
            False: {4: ["a1", "a2"], 5: ["a3", "b1"], 6: ["b2"]},
            True: {3: ["b1", "b2"], 4: ["a1", "a2"], 5: ["a3"]},
        }
        for per_dgroup, admitted_expected in expected.items():
            with self.subTest(per_dgroup=per_dgroup):
                admitted = self._run_two_groups(per_dgroup)
                self.assertEqual(admitted[0], admitted_expected)
                self.assertEqual(admitted[1], admitted_expected)

    def _run_two_groups(self, per_dgroup):
        decode = _FakeDecode()
        decode.full_until = {"a1": 4, "a2": 4}
        gate = ReserveGate(timeout=10, track_groups=per_dgroup)
        inboxes = defaultdict(deque)
        stages = [self._stage(stage, inboxes) for stage in range(2)]
        pp0 = stages[0].disagg_prefill_bootstrap_queue
        pp0.kv_manager = SimpleNamespace(reserve_gate=gate)
        pp0.reserve_per_dgroup = per_dgroup
        arrivals = {1: ["a1", "a2", "a3"], 2: ["b1", "b2"]}
        admitted = [{} for _ in stages]

        def capture(can_run_list, *args, **kwargs):
            return Mock(reqs=list(can_run_list))

        with (
            get_context().override_server_args(pp_max_micro_batch_size=8),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
            patch("sglang.srt.managers.scheduler.PrefillStats"),
            patch(
                "sglang.srt.disaggregation.utils._all_reduce_polls",
                side_effect=lambda polls, group: polls,
            ),
        ):
            for pass_no in range(8):
                decode.pass_no = pass_no
                decode.tick(pass_no)
                for rid in arrivals.get(pass_no, []):
                    decode.status[rid] = KVPoll.Bootstrapping
                    gate.register(_room(rid), (f"decode-{rid[0]}", 1))
                # Each group's second rank registers its rooms one pass later.
                for rid in arrivals.get(pass_no - 1, []):
                    gate.register(_room(rid), (f"decode-{rid[0]}", 2))
                for stage, s in enumerate(stages):
                    for rid in arrivals.get(pass_no, []):
                        s.disagg_prefill_bootstrap_queue.queue.append(
                            self._req(decode, rid, stage, gate if stage == 0 else None)
                        )
                    SchedulerPPMixin.process_bootstrapped_queue(s)
                    plan = Scheduler.get_new_batch_prefill(s, s.running_batch)
                    if plan.batch_to_run is not None:
                        admitted[stage][pass_no] = [
                            r.rid for r in plan.batch_to_run.reqs
                        ]
                    held = Counter(
                        r.rid[0]
                        for r in s.waiting_queue
                        if not r.pending_bootstrap or r.disagg_reserve_asked
                    )
                    if per_dgroup:
                        self.assertLessEqual(
                            max(held.values(), default=0), self.LOOKAHEAD
                        )
                    else:
                        self.assertLessEqual(sum(held.values()), self.LOOKAHEAD)
        return admitted


PAGE = 512  # DCP8-widened allocator page (64 x 8)


class _PdReq(_Req):
    def __init__(self, prefix_len, fill_len, holds_row):
        super().__init__(holds_row)
        self.rid = f"pd-{prefix_len}"
        self.origin_input_ids = range(fill_len)
        self.prefix_len = prefix_len
        self.extend_end = prefix_len if holds_row else None
        self.fill_len = fill_len
        self.lock = None
        self.host_loaded_length = 0


class _PdAdder(_Adder):
    """Admits the chunk (or parks it) and one new request with a host load."""

    park = False
    memory_budget = SimpleNamespace(remaining_total=0)

    def add_chunked_req(self, req):
        if self.park:
            return req
        req.extend_end = req.prefix_len + 36224
        self.can_run_list.append(req)
        return req

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        req.prefix_len = 8192
        req.host_loaded_length = 8192
        req.extend_end = req.fill_len
        req.lock = "lock-" + str(id(req))
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE


class TestPdPrefillKvShortfall(CustomTestCase):
    """A PD prefill batch whose paged KV cannot be allocated is undone and
    retried, not raised as "Prefill out of memory" (K3.1 c640 jobs)."""

    CHUNK_DEMAND = 35840  # 36224 tokens; the first 384 fill the page at 39040
    NEW_DEMAND = 1024  # 1000 tokens after an aligned 8192-token loaded prefix

    def _pd_scheduler(self, *, available, park=False):
        chunked = _PdReq(39040, 39040 + 65536, holds_row=True)
        new = _PdReq(0, 8192 + 1000, holds_row=False)
        s = TestHeldRowAdmission._scheduler(
            self, DisaggregationMode.PREFILL, [], chunked, [new]
        )
        s.get_prefill_adder_class = lambda: type("Adder", (_PdAdder,), {"park": park})
        s.token_to_kv_pool_allocator = MagicMock(spec=PagedTokenToKVPoolAllocator)
        s.token_to_kv_pool_allocator.page_size = PAGE
        s.token_to_kv_pool_allocator.available_size.return_value = available
        s.tree_cache = MagicMock()
        s.tree_cache.buffer_pipeline = None
        s.tree_cache.storage_prefetch_retries = None
        s.tree_cache.supports_mamba.return_value = False
        s.tree_cache.evictable_size.return_value = 0
        s.tree_cache.ready_to_load_host_cache.return_value = 1
        s.enable_hierarchical_cache = True
        s.enable_unified_cache_external_linker = False
        s.prefill_kv_deferrals = 0
        s._revert_unadmitted_mamba = Mock()
        return s, chunked, new

    def _build(self, s):
        """The admitted list if a batch is built, else the method's result."""

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            try:
                return s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=[]),
                )[0]
            except _BatchBuilt as built:
                return built.args[0]

    def test_demand_is_alloc_extend_page_count(self):
        self.assertEqual(
            paged_extend_num_tokens([39040], [39040 + 36224], PAGE), self.CHUNK_DEMAND
        )
        self.assertEqual(paged_extend_num_tokens([8192], [9192], PAGE), self.NEW_DEMAND)
        self.assertEqual(paged_extend_num_tokens([100], [300], PAGE), 0)

    def test_fitting_batch_is_built(self):
        s, chunked, new = self._pd_scheduler(
            available=self.CHUNK_DEMAND + self.NEW_DEMAND
        )
        self.assertEqual(self._build(s), [chunked, new])
        self.assertEqual(chunked.inflight_middle_chunks, 1)
        self.assertEqual(s.prefill_kv_deferrals, 0)

    def test_shortfall_defers_and_keeps_requests_queued(self):
        s, chunked, new = self._pd_scheduler(
            available=self.CHUNK_DEMAND + self.NEW_DEMAND - PAGE
        )
        self.assertIsNone(self._build(s))
        # The chunk resumes from the same boundary; the new request stays queued.
        self.assertIs(s.chunked_req, chunked)
        self.assertEqual(chunked.extend_end, 39040)
        self.assertEqual(chunked.inflight_middle_chunks, 0)
        self.assertEqual(s.waiting_queue, [new])
        self.assertIsNone(new.lock)
        self.assertIsNone(new.extend_end)
        self.assertEqual(new.host_loaded_length, 0)
        s.tree_cache.unlock.assert_called_once_with("lock-" + str(id(new)))
        s._revert_unadmitted_mamba.assert_called_once_with(new)
        # The queued load-back is run to completion before its rows are reused.
        s.tree_cache.ready_to_load_host_cache.assert_called_once()
        s.tree_cache.cache_controller.layer_done_counter.events[
            1
        ].finish_event.synchronize.assert_called_once()
        self.assertEqual(s.prefill_kv_deferrals, 1)

    def test_shortfall_raises_through_when_disabled(self):
        s, chunked, new = self._pd_scheduler(available=0)
        with envs.SGLANG_PREFILL_DEFER_ON_KV_SHORTFALL.override(False):
            self.assertEqual(self._build(s), [chunked, new])

    def test_evictable_tokens_count_as_free(self):
        s, chunked, new = self._pd_scheduler(available=0)
        s.tree_cache.evictable_size.return_value = self.CHUNK_DEMAND + self.NEW_DEMAND
        self.assertEqual(self._build(s), [chunked, new])

    def test_parked_chunk_admits_no_one(self):
        # #44823: no batch may carry a chunked request it does not run.
        s, chunked, new = self._pd_scheduler(available=1 << 20, park=True)
        with self.assertLogs("sglang.srt.managers.scheduler", "INFO") as logs:
            self.assertIsNone(self._build(s))
        self.assertIn("K31 park-chunked-prefill: parked", logs.output[0])
        self.assertIs(s.chunked_req, chunked)
        self.assertEqual(chunked.inflight_middle_chunks, 0)
        self.assertIsNone(new.extend_end)
        self.assertEqual(s.waiting_queue, [new])


if __name__ == "__main__":
    unittest.main()
