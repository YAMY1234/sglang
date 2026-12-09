"""A request that already holds a req_to_token row is not counted twice at admission (#38118, #35537)."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    SchedulePolicy,
)
from sglang.srt.managers.scheduler import Scheduler, _ChunkReserveDiag
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.runtime_context import get_context, get_parallel

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

NUM_ROWS = 4


class _Req:
    def __init__(self, holds_row, rid=None, input_len=0, prefix_len=0):
        self.kv = SimpleNamespace(holds_kv=holds_row)
        self.beam_group = None
        self.token_indices_to_pool = None
        self.rid = rid
        self.origin_input_ids = [0] * input_len
        self.full_untruncated_fill_ids = self.origin_input_ids
        self.output_ids = []
        self.prefix_len = self.num_matched_prefix_tokens = prefix_len
        self.extend_end = prefix_len
        self.time_stats = SimpleNamespace(
            wait_queue_entry_time=0, observe_storage_prefetch_ready=lambda done: None
        )
        self.cache_request_handle = SimpleNamespace(rid=rid)

    def init_next_round_input(self, tree_cache=None):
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


class _BatchBuilt(Exception):
    pass


class TestHeldRowAdmission(CustomTestCase):
    def _scheduler(self, disaggregation_mode, running, final_chunk, waiting):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        s.waiting_queue.join(waiting)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.chunked_req = final_chunk
        s.min_free_slots_delayer = None
        s.policy = Mock(calc_priority=lambda waiting, *args, **kwargs: list(waiting))
        s.policy.shortest_prefill_chunk_limit.return_value = None
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = 8192
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: _Adder
        s.request_retirer = None
        s.page_size = 1
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, storage_prefetch_retries=None
        )
        s.token_to_kv_pool_allocator = SimpleNamespace(state_slots=None)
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
        s.enable_overlap = False
        s.spec_algorithm = None
        # The final chunk and the running requests hold rows; one row is free.
        s.req_to_token_pool = SimpleNamespace(
            available_size=lambda: NUM_ROWS - len(running) - 1
        )
        s.beam_coordinator = SimpleNamespace(pending_member_rows=lambda batch: 0)
        s.running_reqs = KeyedReqList(ListKind.DECODING)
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

    def _spf_pass(self, admissible_only, held_landed):
        """One production prefill pass beside a resumed chunk under shortest-prefill-
        first: 8192 tokens left in the pass, 18000 in the chunk; "held" (1000) and
        "short" (2000) rank ahead of it, and "held"'s read lands only if held_landed.
        Returns the admitted rids, the chunk limit, the prefetch checks made, and the
        chunk-reserve diagnostic's summary line."""
        chunk = _Req(holds_row=True, rid="chunk", input_len=20000, prefix_len=2000)
        held = _Req(holds_row=False, rid="held", input_len=1000)
        short = _Req(holds_row=False, rid="short", input_len=2000)
        running_batch = ScheduleBatch(reqs=[])
        s = self._scheduler(DisaggregationMode.PREFILL, [], chunk, [held, short])
        s.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        s.enable_unified_cache_external_linker = True
        checks = []
        s.tree_cache.check_prefetch_progress = lambda handle: (
            checks.append(handle.rid) or held_landed or handle.rid != "held"
        )
        s.tree_cache.pop_prefetch_loaded_span = lambda handle: (0, None)
        adders = []

        class Adder(_Adder):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.rem_chunk_tokens = 8192
                adders.append(self)

            def should_defer(self, req):
                return False

        s.get_prefill_adder_class = lambda: Adder
        diag = _ChunkReserveDiag()
        diag.window_start -= diag.SUMMARY_S  # (this pass's finish logs the summary)
        env = dict(os.environ)
        env.pop("SGLANG_SPF_RESERVE_ADMISSIBLE_ONLY", None)
        if admissible_only:
            env["SGLANG_SPF_RESERVE_ADMISSIBLE_ONLY"] = "1"

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        with (
            patch.dict(os.environ, env, clear=True),
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
            patch("sglang.srt.managers.scheduler._CHUNK_RESERVE_DIAG", diag),
            get_parallel().override(pp_rank=0, attn_tp_rank=0, attn_cp_rank=0),
            patch.object(s.policy, "_compute_prefix_matches", return_value=set()),
            self.assertLogs("sglang.srt.managers.scheduler", "INFO") as logs,
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None, running_batch=running_batch
                )
        (summary,) = [l for l in logs.output if "[diag-chunk-reserve] summary" in l]
        return (
            [req.rid for req in built.exception.args[0]],
            adders[0].chunked_req_limit,
            checks,
            summary.split("summary ", 1)[1],
        )

    def test_spf_chunk_reserves_no_room_while_a_read_is_in_flight(self):
        # Off is today's pass (the same limit, admissions and diagnostic summary);
        # on, the chunk keeps the room the in-flight read cannot use this pass.
        for admissible_only, limit, summary in (
            (
                False,
                8192 - 3000,
                "limited_batches=1 chunk_only_batches=0 reserved=3000/2 "
                "admitted=2000/1 lost(tok/reqs): prefetch_running=1000/1 "
                "walk_mismatch=0",
            ),
            (
                True,
                8192 - 2000,
                "limited_batches=1 chunk_only_batches=0 reserved=2000/1 "
                "admitted=2000/1 lost(tok/reqs): none walk_mismatch=0",
            ),
        ):
            with self.subTest(admissible_only=admissible_only):
                got = self._spf_pass(admissible_only, held_landed=False)
                self.assertEqual(got[0], ["chunk", "short"])
                self.assertEqual(got[1], limit)
                # One prefetch verdict per request in the pass, either way.
                self.assertEqual(sorted(got[2]), ["held", "short"])
                self.assertTrue(got[3].endswith(summary), got[3])

    def test_spf_chunk_makes_room_once_the_read_has_landed(self):
        for admissible_only in (False, True):
            with self.subTest(admissible_only=admissible_only):
                got = self._spf_pass(admissible_only, held_landed=True)
                self.assertEqual(got[0], ["chunk", "held", "short"])
                self.assertEqual(got[1], 8192 - 3000)
                self.assertEqual(sorted(got[2]), ["held", "short"])
                self.assertTrue(
                    got[3].endswith(
                        "limited_batches=1 chunk_only_batches=0 reserved=3000/2 "
                        "admitted=3000/2 lost(tok/reqs): none walk_mismatch=0"
                    ),
                    got[3],
                )

    def test_final_chunk_leaves_the_free_row_to_a_waiting_request(self):
        for mode in (DisaggregationMode.NULL, DisaggregationMode.PREFILL):
            with self.subTest(mode=mode):
                can_run_list, batch_is_full, final_chunk, waiting = self._admitted(mode)
                self.assertEqual(can_run_list, [final_chunk, waiting])
                self.assertFalse(batch_is_full)


if __name__ == "__main__":
    unittest.main()
