"""A request requeued after a failed external KV load computes its whole prompt again;
under shortest-prefill-first it must not wait behind every shorter arrival
(SGLANG_DISAGG_PREFILL_RETRY_KEEPS_PLACE)."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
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
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats
from sglang.srt.runtime_context import get_context
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CHUNK = 16384
PROMPT = 600_000  # the retry's first attempt matched all but 365 tokens of it
SHORT = 20_000  # each newer arrival needs two chunks
PASSES = 60


class _Adder(PrefillAdder):
    """A pass budget of CHUNK tokens and one unfinished chunked request at a time,
    as PrefillAdder under shortest-prefill-first."""

    def __init__(self, *args, **kwargs):
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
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
        self.rem_chunk_tokens -= take
        self.can_run_list.append(req)
        return total > req.prefix_len

    def add_chunked_req(self, req):
        return req if self._take(req) else None

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        work = len(req.full_untruncated_fill_ids) - req.prefix_len
        if work > self.rem_chunk_tokens and has_chunked_req:
            return AddReqResult.OTHER  # Only one unfinished chunked request.
        if self._take(req):
            self.new_chunked_req = req
        return self.budget_state()


class _BatchBuilt(Exception):
    pass


def _req(rid, prompt, matched, arrived):
    req = FakeReq(
        rid=rid,
        origin_input_ids=range(prompt),
        output_ids=[],
        full_untruncated_fill_ids=range(prompt),
        num_matched_prefix_tokens=matched,
        prefix_len=matched,
        time_stats=SchedulerReqTimeStats(disagg_mode=DisaggregationMode.PREFILL),
        arrival_processed_tokens=0,
        void_retry_order=None,
        kv=SimpleNamespace(holds_kv=False, holds_mamba=False, cache_protected_len=0),
        beam_group=None,
        token_indices_to_pool=None,
        init_next_round_input=lambda tree_cache=None: None,
    )
    req.time_stats.set_wait_queue_entry_time(arrived)
    return req


def _forget_failed_load(req):
    """The linker forgets the failed load: the retry's next lookup matches nothing."""
    req.num_matched_prefix_tokens = req.prefix_len = 0
    return False


class TestVoidRetryKeepsPlace(CustomTestCase):
    def _scheduler(self):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.chunked_req = None
        s.min_free_slots_delayer = None
        s.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = CHUNK
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: _Adder
        s.request_retirer = None
        s.page_size = 1
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None,
            storage_prefetch_retries=None,
            finish=Mock(),
            forget_failed_external_load=_forget_failed_load,
        )
        s.token_to_kv_pool_allocator = SimpleNamespace(state_slots=None)
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = CHUNK
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = 1 << 20
        s.dllm_config = None
        s.enable_lora = False
        s.disaggregation_mode = DisaggregationMode.PREFILL
        s.disagg_prefill_bootstrap_queue = SimpleNamespace(
            queue=IndexedReqList(ListKind.PD_BOOTSTRAP)
        )
        s.disagg_prefill_transfer_queue = []
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        s.disagg_prefill_pending_chunk_rids = set()
        s.disagg_void_rids = set()
        s.metrics_reporter = SimpleNamespace(enable_metrics=False)
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.model_config = None
        s.enable_overlap = False
        s.spec_algorithm = None
        s.req_to_token_pool = SimpleNamespace(available_size=lambda: 1 << 20)
        s.beam_coordinator = SimpleNamespace(pending_member_rows=lambda batch: 0)
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        return s

    def _requeue_after_failed_load(self, s, req):
        """The retry was launched; its load failed and the void requeues it."""
        req.cache_request_handle = None
        req.prefill_attempt_count = 1
        req.skip_radix_cache_insert = True
        req._compute_max_prefix_len = Mock(return_value=0)
        req.reset_for_retract = Mock()
        req.advance_cache_request_handle = Mock()
        s.prefill_launched_reqs.join([req])
        s.disagg_void_rids.add(req.rid)
        with (
            patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
            patch("sglang.srt.disaggregation.prefill.release_kv_cache"),
        ):
            s._requeue_voided(req, s.prefill_launched_reqs)

    def _run(self):
        """Passes with one new short arrival each, while the retry waits. Returns
        each pass's batch and the retry."""
        s = self._scheduler()
        clock = itertools.count(1)
        in_flight = _req("in-flight", SHORT, 0, next(clock))
        in_flight.prefix_len = CHUNK
        s.chunked_req = in_flight
        retry = _req("retry", PROMPT, PROMPT - 365, next(clock))

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt([req.rid for req in can_run_list])

        batches = []
        with (
            get_context().override_server_args(
                pp_max_micro_batch_size=1 << 20,
                optimistic_prefill_attempts=1,
                disaggregation_decode_allocation_policy="prefill_complete",
            ),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
            patch.object(s.policy, "_compute_prefix_matches", return_value=set()),
        ):
            self._requeue_after_failed_load(s, retry)
            self.assertEqual(list(s.waiting_queue), [retry])
            self.assertEqual(SchedulePolicy._shortest_prefill_work(retry), PROMPT)
            for n in range(PASSES):
                s.waiting_queue.join([_req(f"short-{n}", SHORT, 0, next(clock))])
                with self.assertRaises(_BatchBuilt) as built:
                    s._get_new_batch_prefill_raw(
                        prefill_delayer_single_pass=None,
                        running_batch=ScheduleBatch(reqs=[]),
                    )
                batches.append(built.exception.args[0])
        return batches, retry, s

    def test_without_the_switch_the_retry_waits_behind_every_shorter_arrival(self):
        batches, retry, s = self._run()
        self.assertEqual(batches[0], ["in-flight", "short-0"])
        self.assertFalse(any("retry" in batch for batch in batches))
        self.assertIn(retry, list(s.waiting_queue))

    def test_with_the_switch_the_retry_goes_right_after_the_chunk_in_flight(self):
        with envs.SGLANG_DISAGG_PREFILL_RETRY_KEEPS_PLACE.override(True):
            batches, retry, s = self._run()
        self.assertEqual(batches[0], ["in-flight", "retry"])
        self.assertIsNone(retry.void_retry_order)  # (cleared once scheduled)
        self.assertNotIn(retry, list(s.waiting_queue))
        self.assertEqual(retry.prefix_len, PROMPT)


if __name__ == "__main__":
    unittest.main()
