"""PrefillAdder on a static Mamba pool (--max-mamba-cache-size): admission counts
state slots, so a batch never asks HybridReqToTokenPool.alloc for more than is free."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    _PrefillAdmission,
)
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.test_utils import CustomTestCase


def make_req(n, fork_at=None, holds_mamba=False, prefix_len=0):
    return SimpleNamespace(
        rid="r",
        kv=SimpleNamespace(
            holds_mamba=holds_mamba,
            mamba_ping_pong_track_buffer=object() if holds_mamba else None,
        ),
        kv_fork_at=fork_at,
        kv_fork=None,
        prefix_len=prefix_len,
        extend_end=None,
        full_untruncated_fill_ids=list(range(n)),
        output_ids=[],
        sampling_params=SimpleNamespace(max_new_tokens=16, ignore_eos=False),
        last_node=None,
        retracted_stain=False,
    )


def bare_adder(free, track=1):
    adder = object.__new__(PrefillAdder)
    adder.rem_state_slots, adder._state_track_slots = free, track
    adder.rem_mamba_slots, adder._mamba_slot_cost = None, 0
    adder.prefill_max_requests, adder.can_run_list = None, []
    adder.per_req_token_overhead = 0
    return adder


class TestStaticStateSlots(CustomTestCase):
    def test_a_request_takes_its_working_and_tracking_slots_and_a_fork_slot_in_the_extend_that_reaches_it(self):
        adder = bare_adder(10)
        self.assertEqual(adder._static_state_slots(make_req(100), 100), 2)
        self.assertEqual(adder._static_state_slots(make_req(100, fork_at=64), 100), 3)
        self.assertEqual(adder._static_state_slots(make_req(100, fork_at=64), 32), 2)
        cont = make_req(100, fork_at=64, holds_mamba=True, prefix_len=32)
        self.assertEqual(adder._static_state_slots(cont, 96), 1)  # a later chunk: its fork slot only
        self.assertEqual(bare_adder(10, track=0)._static_state_slots(make_req(100), 100), 1)

    def test_admission_stops_before_the_pool_runs_out(self):
        adder = bare_adder(2)
        self.assertEqual(
            adder.add_one_req(make_req(100, fork_at=64), has_chunked_req=False, truncation_align_size=None),
            AddReqResult.NO_TOKEN,
        )
        self.assertEqual(adder.can_run_list, [])

    def test_an_admitted_request_and_a_continuing_chunk_debit_what_they_take(self):
        adder = bare_adder(5)
        adder.tree_cache = MagicMock(branch_head_fate=None)
        adder._update_prefill_budget = MagicMock()
        adder._request_slot_reserve_for_req = MagicMock(return_value=0)
        adder._account_prefill_cache_admission = MagicMock()
        adder._reserve_chunked_tail = MagicMock()
        req = make_req(100, fork_at=64)
        adder._commit_prefill_admission(req, _PrefillAdmission(0, 100, 16, False, 0), 0)
        self.assertEqual(adder.rem_state_slots, 2)
        req = make_req(100, fork_at=96)
        adder._commit_prefill_admission(req, _PrefillAdmission(0, 64, 0, True, 0), 0)
        self.assertEqual(adder.rem_state_slots, 0)  # (the fork point is past this chunk)
        adder.memory_budget = MagicMock()
        adder.memory_budget.has_capacity.return_value = True
        self.assertEqual(adder.budget_state(), AddReqResult.NO_TOKEN)

    def test_the_adder_counts_a_static_pool_and_leaves_other_pools_alone(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        for static in (True, False):
            tree_cache = MagicMock()
            tree_cache.supports_mamba.return_value = False
            tree_cache.full_evictable_size.return_value = 0
            tree_cache.swa_evictable_size.return_value = 0
            tree_cache.evictable_size.return_value = 0
            tree_cache.disable = False
            tree_cache.buffer_pipeline = None
            if static:
                pool = MagicMock(spec=HybridReqToTokenPool)
                pool.mamba_allocator = MagicMock()
                pool.mamba_allocator.available_size.return_value = 7
                pool.mamba_initial_tracking_slots, pool.enable_mamba_extra_buffer = 1, True
                tree_cache.req_to_token_pool = pool
            else:
                tree_cache.req_to_token_pool = MagicMock()
            allocator = MagicMock()
            allocator.full_available_size.return_value = 0
            allocator.swa_available_size.return_value = 0
            allocator.available_size.return_value = 0
            allocator.size_swa = 1_000_000
            allocator.swa_req_ring = False
            allocator.request_slot_reserve.return_value = 0
            allocator.page_size = 1
            allocator.create_prefill_budget.side_effect = lambda tc, **kw: PrefillBudget(allocator, tc, **kw)
            batch = MagicMock()
            batch.reqs = []
            adder = PrefillAdder(
                page_size=1,
                tree_cache=tree_cache,
                token_to_kv_pool_allocator=allocator,
                running_batch=batch,
                new_token_ratio=1.0,
                rem_input_tokens=10000,
                rem_chunk_tokens=None,
            )
            self.assertEqual(adder.rem_state_slots, 7 if static else None)


if __name__ == "__main__":
    unittest.main()
