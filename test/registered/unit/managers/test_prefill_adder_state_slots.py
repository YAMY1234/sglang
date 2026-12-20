"""PrefillAdder on a static Mamba pool (--max-mamba-cache-size): admission counts
state slots, so a batch never asks HybridReqToTokenPool.alloc for more than is free."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    _PrefillAdmission,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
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
    adder.loads_tried = set()
    adder.per_req_token_overhead = 0
    return adder


def loading_req(rid, n=100, hit=64):
    req = make_req(n)
    req.rid, req.host_hit_length, req.host_loaded_length = rid, hit, 0
    req.swa_host_hit_length, req.best_match_node = 0, None
    req.needs_host_load_back = lambda: req.host_hit_length > 0
    req.init_next_round_input = lambda tree_cache=None: None
    return req


def loading_adder(pool, track=1):
    """bare_adder over a real slot pool whose loads take the state slot at pick,
    as an external linker's Mamba PREPARE does."""
    adder = bare_adder(pool.available_size(), track)
    adder.rem_input_tokens, adder.rem_chunk_tokens, adder.dllm_config = 10**6, None, None
    adder.page_size = 1
    adder.prefill_delayer_single_pass = adder.kv_shard_scratch_spec = None
    adder.memory_budget = MagicMock()
    adder.memory_budget.has_capacity.return_value = True
    adder.memory_budget.prepare_load_back.return_value = True
    adder._lock_node = MagicMock(return_value=nullcontext())
    adder._request_slot_reserve_for_req = MagicMock(return_value=0)
    adder._update_prefill_budget = MagicMock()
    adder._account_prefill_cache_admission = MagicMock()
    adder._select_prefill_admission = MagicMock(
        side_effect=lambda req, host_hit_length, **kw: _PrefillAdmission(
            host_hit_length, len(req.full_untruncated_fill_ids) - host_hit_length, 16, False, 0
        )
    )
    adder.loads = []

    def init_load_back(params):
        adder.loads.append(params.req.rid)
        params.req.kv.holds_mamba = True
        params.req.kv.mamba_pool_idx = pool.alloc(1)[0]
        return params.host_hit_length, None

    adder.tree_cache = MagicMock(branch_head_fate=None)
    adder.tree_cache.init_load_back.side_effect = init_load_back
    return adder


def admission_pass(adder, reqs):
    for req in reqs:
        if adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None) != AddReqResult.CONTINUE:
            break
    # HybridReqToTokenPool.alloc: the batch's remaining state slots, all or nothing
    return sum(int(not r.kv.holds_mamba) + adder._state_track_slots for r in adder.can_run_list)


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

    def test_a_pool_full_of_held_slots_picks_only_the_loads_it_can_place(self):
        pool = MambaSlotAllocator(12, "cpu")
        pool.alloc(7)  # (disagg_held_mamba, detached store holds: outside request rows)
        adder = loading_adder(pool)
        a, b, c = loading_req("a"), loading_req("b"), loading_req("c")
        need = admission_pass(adder, [a, b, c])
        self.assertEqual(adder.can_run_list, [a, b])
        self.assertEqual(adder.loads, ["a", "b"])  # c's read is never posted
        self.assertFalse(c.kv.holds_mamba)
        self.assertEqual((c.host_loaded_length, c.prefix_len, c.extend_end), (0, 0, None))
        self.assertEqual(adder.rem_state_slots, pool.available_size() - need)
        self.assertIsNotNone(pool.alloc(need))

    def test_with_room_every_load_is_picked_as_before(self):
        pool = MambaSlotAllocator(12, "cpu")
        adder = loading_adder(pool)
        reqs = [loading_req(r) for r in "abc"]
        need = admission_pass(adder, reqs)
        self.assertEqual(adder.can_run_list, reqs)
        self.assertEqual(adder.loads, ["a", "b", "c"])
        self.assertIsNotNone(pool.alloc(need))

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


def pp_stage(pool, reqs, counted_less=0):
    """One PP prefill stage: its own requests, pool and adder; ``counted_less``: state
    slots its admission count lacks against PP0's (a tier state still pinned there)."""
    adder = loading_adder(pool)
    adder.rem_state_slots -= counted_less
    adder._replay_len = MagicMock(return_value=0)
    sched = SimpleNamespace(
        waiting_queue=list(reqs),
        chunked_req=None,
        chunked_prefill_size=None,
        policy=SimpleNamespace(match_log=[], replay_prefix_matches=MagicMock()),
        req_to_token_pool=SimpleNamespace(),
        tree_cache=adder.tree_cache,
        _pp_admit_seq=0,
        _pp_admit_word=None,
        _pp_admit_cur=None,
        _new_prefill_adder=lambda *args: adder,
        _revert_unadmitted_mamba=lambda req: None,
        _commit_new_batch_prefill=lambda adder, running: (list(adder.can_run_list), running),
    )
    return sched, adder


class TestPPAdmitReplay(CustomTestCase):
    """PP prefill: PP0 admits; stages 1..n-1 build PP0's batch from the word it relays."""

    def test_a_stage_counting_one_state_slot_less_builds_pp0s_batch_and_places_it(self):
        pools = [MambaSlotAllocator(12, "cpu") for _ in range(2)]
        for pool in pools:
            pool.alloc(6)  # (held outside request rows, alike on both stages)
        reqs = [[loading_req(r) for r in "abc"] for _ in range(2)]
        pp0, adder0 = pp_stage(pools[0], reqs[0])
        need0 = admission_pass(adder0, reqs[0])  # (the queue at the limit: c just fits)
        self.assertEqual([r.rid for r in adder0.can_run_list], ["a", "b", "c"])
        SchedulerPPMixin._pp_admit_note(pp0, adder0, reqs[0], None)
        out = []
        SchedulerPPMixin._pp_admit_emit(pp0, out)
        self.assertEqual(len(out), 1)

        pp1, adder1 = pp_stage(pools[1], reqs[1], counted_less=1)
        SchedulerPPMixin.handle_pp_admit_plan(pp1, out[0])
        batch, _ = SchedulerPPMixin._pp_admit_replay(pp1, None)
        self.assertEqual(
            [(r.rid, r.prefix_len, r.extend_end) for r in batch],
            [(r.rid, r.prefix_len, r.extend_end) for r in adder0.can_run_list],
        )
        self.assertEqual(adder1.loads, adder0.loads)
        need1 = sum(int(not r.kv.holds_mamba) + adder1._state_track_slots for r in batch)
        self.assertEqual(need1, need0)
        self.assertIsNotNone(pools[1].alloc(need1))

    def test_a_word_naming_a_request_not_waiting_here_stops_the_stage(self):
        pp0, adder0 = pp_stage(MambaSlotAllocator(12, "cpu"), [loading_req("a")])
        admission_pass(adder0, pp0.waiting_queue)
        SchedulerPPMixin._pp_admit_note(pp0, adder0, pp0.waiting_queue, None)
        out = []
        SchedulerPPMixin._pp_admit_emit(pp0, out)
        pp1, _ = pp_stage(MambaSlotAllocator(12, "cpu"), [loading_req("b")])
        SchedulerPPMixin.handle_pp_admit_plan(pp1, out[0])
        with self.assertRaisesRegex(RuntimeError, "not waiting here"):
            SchedulerPPMixin._pp_admit_replay(pp1, None)


if __name__ == "__main__":
    unittest.main()
