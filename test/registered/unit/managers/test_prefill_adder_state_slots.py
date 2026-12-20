"""PrefillAdder on a static Mamba pool (--max-mamba-cache-size): admission counts
state slots, so a batch never asks HybridReqToTokenPool.alloc for more than is free."""

import os
import pickle
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    _PrefillAdmission,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.io_struct import PPAdmitPlanReq
from sglang.srt.managers.scheduler_pp_mixin import (
    PPAdmitDiag,
    PPDiverged,
    SchedulerPPMixin,
    pp_admit_diag,
)
from sglang.srt.mem_cache.allocation import alloc_req_slots
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool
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
    adder.loads_tried, adder.fork_skipped = set(), []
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
                pool.mamba_allocator.takeable_size.return_value = 7
                pool.mamba_track_slots = 1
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


def state_pool(free, held=0, rows=30, track=1):
    """A static-pool HybridReqToTokenPool (``track`` ping-pong slots at admission) with
    ``free`` Mamba slots free and ``held`` taken outside request rows."""
    pool = object.__new__(HybridReqToTokenPool)
    pool.mamba_allocator = MambaSlotAllocator(free + held, "cpu")
    if held:
        pool.mamba_allocator.alloc(held)
    pool.enable_mamba_extra_buffer, pool.enable_mamba_extra_buffer_lazy = True, False
    pool.mamba_initial_tracking_slots, pool.mamba_ping_pong_track_buffer_size = track, 2
    pool.mamba_pool = SimpleNamespace(
        replayssm_spec_write_pos=None, replayssm_write_pos=None, kda_fold_pending=None
    )
    pool.device = "cpu"
    pool.req_index_to_mamba_index_mapping = torch.zeros(64, dtype=torch.int32)
    pool.req_index_to_mamba_ping_pong_track_buffer_mapping = torch.zeros(
        (64, 2), dtype=torch.int64
    )
    pool.available_size = lambda: rows  # (request rows; HybridReqToTokenPool's own)
    return pool


def extend_req(rid, n, fork_at=None):
    req = make_req(n, fork_at=fork_at)
    req.rid, req.extend_end = rid, n
    req.kv.holds_kv, req.kv.req_pool_idx = False, None
    return req


def pool_alloc(pool, reqs):
    """HybridReqToTokenPool.alloc with the request rows stubbed (rows are not under test)."""
    with patch.object(ReqToTokenPool, "alloc", lambda self, reqs: list(range(len(reqs)))):
        return pool.alloc(reqs)


def pp_stage(pool, reqs, counted_less=0, state=None):
    """One PP prefill stage: its own requests, pool and adder; ``counted_less``: state
    slots its admission count lacks against PP0's (a tier state still pinned there).
    ``state``: the stage's HybridReqToTokenPool, whose Mamba allocator is ``pool``."""
    adder = loading_adder(pool)
    adder.rem_state_slots -= counted_less
    adder._replay_len = MagicMock(return_value=0)
    adder.tree_cache.supports_mamba.return_value = True
    adder.tree_cache.mamba_evictable_size.return_value = 0
    adder.tree_cache.evictable_size.return_value = 0
    sched = SimpleNamespace(
        waiting_queue=list(reqs),
        chunked_req=None,
        chunked_prefill_size=None,
        policy=SimpleNamespace(match_log=[], replay_prefix_matches=MagicMock()),
        req_to_token_pool=state if state is not None else SimpleNamespace(available_size=lambda: 30),
        token_to_kv_pool_allocator=SimpleNamespace(available_size=lambda: 4096),
        tree_cache=adder.tree_cache,
        _pp_admit_seq=0,
        _pp_admit_word=None,
        _pp_admit_cur=None,
        _pp_admit_cap0=None,
        _pp_diag=pp_admit_diag(),
        _new_prefill_adder=lambda *args: adder,
        _revert_unadmitted_mamba=lambda req: None,
        _commit_new_batch_prefill=lambda adder, running: (list(adder.can_run_list), running),
    )
    sched._pp_admit_caps = lambda: SchedulerPPMixin._pp_admit_caps(sched)
    sched._pp_admit_check = lambda cap, at, seq, parts=None: SchedulerPPMixin._pp_admit_check(
        sched, cap, at, seq, parts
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

    def test_a_stage_one_mamba_slot_short_of_pp0s_count_raises_before_it_allocates(self):
        """PPCAP (T7): PP0's word carries its (rows, Mamba, KV) at the admission's entry
        and before its commit; a stage one Mamba slot short names the pool and the delta
        before it allocates anything, instead of failing in alloc_req_slots."""
        pools = [MambaSlotAllocator(12, "cpu") for _ in range(2)]
        pools[0].alloc(6)
        pools[1].alloc(7)  # (a state slot this stage holds and PP0 does not)
        states = [state_pool(0) for _ in range(2)]
        for state, pool in zip(states, pools):
            state.mamba_allocator = pool
        reqs = [[loading_req(r) for r in "abc"] for _ in range(2)]
        pp0, adder0 = pp_stage(pools[0], reqs[0], state=states[0])
        pp0._pp_admit_cap0 = SchedulerPPMixin._pp_admit_caps(pp0)
        need0 = admission_pass(adder0, reqs[0])  # (the queue at the limit: c just fits)
        self.assertEqual(need0, pools[0].available_size())
        word = SchedulerPPMixin._pp_admit_note(pp0, adder0, reqs[0], None)
        word.cap1 = SchedulerPPMixin._pp_admit_caps(pp0)
        out = []
        SchedulerPPMixin._pp_admit_emit(pp0, out)
        self.assertEqual((out[0].cap0, out[0].cap1), ((30, 6, 4096), (30, 3, 4096)))

        pp1, adder1 = pp_stage(pools[1], reqs[1], state=states[1])

        def commit(adder, running):  # (alloc_req_slots: fail loud when the pool cannot place it)
            need = sum(int(not r.kv.holds_mamba) + adder._state_track_slots for r in adder.can_run_list)
            if pools[1].alloc(need) is None:
                raise RuntimeError("alloc_req_slots runs out of memory")
            return list(adder.can_run_list), running

        pp1._commit_new_batch_prefill = commit
        free1 = pools[1].available_size()
        SchedulerPPMixin.handle_pp_admit_plan(pp1, out[0])
        with self.assertRaisesRegex(PPDiverged, r"mamba -1 \(5 here, 6 on PP0\)"):
            SchedulerPPMixin._pp_admit_replay(pp1, None)
        self.assertEqual((pools[1].available_size(), adder1.loads), (free1, []))

    def test_the_admission_relay_refuses_a_loop_whose_frees_cannot_follow_pp0(self):
        """PPLOCAL (T14): a free that waits on the stages' sends reaches every stage only
        through PP0's release word, and a failed external load only through the PP-wide
        void; without them PP0's word cannot keep the stages' capacity equal."""
        store = PPConsensusStore.__new__(PPConsensusStore)

        def stage(store=store, linker=False, wd=False, rec=True):
            return SimpleNamespace(
                _pp_admit_rec=rec,
                _pp_admit_replaying=False,
                disagg_prefill_bootstrap_queue=SimpleNamespace(
                    kv_manager=SimpleNamespace(request_status=store)
                ),
                enable_unified_cache_external_linker=linker,
                _wd_on=wd,
            )

        require = SchedulerPPMixin._pp_admit_require
        require(stage(), True)
        require(stage(linker=True, wd=True), True)
        require(stage(store={}, rec=False), False)  # (every stage admits on its own)
        for sched, relay, why in (
            (stage(), False, "RELEASE_RELAY off"),
            (stage(store={}), True, "no PP consensus store"),
            (stage(linker=True), True, "external linker without void recompute"),
        ):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                require(sched, relay)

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


class TestForkSlotInTheBatchAllocation(CustomTestCase):
    """PPCAP: the fork-state slot is part of the batch's all-or-nothing Mamba take, so
    PP0's shortfall check covers it and every stage forks exactly where PP0 does."""

    def test_rows_that_fit_exactly_plus_one_fork_defer_one_request(self):
        """T1: three requests take 2 slots each (state + ping-pong), 6 are takeable, and
        the newest one's extend reaches its fork point: one slot short, it is deferred."""
        pool = state_pool(6, held=6)
        reqs = [extend_req(r, 100) for r in "ab"] + [extend_req("c", 100, fork_at=64)]
        for req in reqs:
            req.host_loaded_length, req.lock = 0, None
        sched = SimpleNamespace(
            req_to_token_pool=pool,
            tree_cache=MagicMock(),
            prefill_mamba_deferrals=0,
            fork_skipped_no_slot=0,
            _revert_unadmitted_mamba=MagicMock(),
            _add_request_to_queue=MagicMock(),
        )
        sched.tree_cache.supports_mamba.return_value = False
        adder = SimpleNamespace(
            can_run_list=list(reqs), new_chunked_req=None, preempt_list=[], fork_skipped=[]
        )
        self.assertEqual(pool.mamba_slots_needed(reqs), 7)
        self.assertFalse(Scheduler._defer_mamba_short_prefill(sched, adder))
        self.assertEqual([r.rid for r in adder.can_run_list], ["a", "b"])
        self.assertEqual(sched.prefill_mamba_deferrals, 1)
        self.assertEqual(reqs[2].extend_end, None)

    def test_every_stage_forks_from_the_batch_allocation_and_keeps_its_difference(self):
        """T2: PP0 at the limit (its batch and the fork take every free slot) and a stage
        one slot ahead replay the same batch: both fork the same request out of the
        same take, and the stage stays exactly one slot ahead. A batch one slot short of
        its fork takes nothing (all or nothing), never a batch without its fork."""
        pools = [state_pool(5), state_pool(6)]
        for pool in pools:
            reqs = [extend_req("a", 100), extend_req("b", 100, fork_at=64)]
            self.assertIsNotNone(pool_alloc(pool, reqs))
            self.assertIsNone(reqs[0].kv_fork)
            self.assertEqual(reqs[1].kv_fork[0], 64)
            self.assertEqual(reqs[1].kv_fork[1].numel(), 1)
        self.assertEqual(
            (pools[0].mamba_allocator.available_size(), pools[1].mamba_allocator.available_size()),
            (0, 1),
        )
        short = state_pool(4)
        reqs = [extend_req("a", 100), extend_req("b", 100, fork_at=64)]
        self.assertIsNone(pool_alloc(short, reqs))
        self.assertEqual(short.mamba_allocator.available_size(), 4)
        self.assertIsNone(reqs[1].kv_fork)


def mamba_tree(pool, evictable):
    """A tree holding ``evictable`` Mamba states, slots out of ``pool``'s allocator;
    ``pin()`` makes them unreclaimable (a later match's pin)."""
    states = [pool.mamba_allocator.alloc(1) for _ in range(evictable)]
    tree = SimpleNamespace(evicted=[], request_mamba_only=False, supports_mamba=lambda: True)
    tree.mamba_evictable_size = lambda: len(states)
    tree.pin = states.clear

    def evict_for_alloc(params):
        tree.evicted.append(params.mamba_num)
        for _ in range(min(params.mamba_num, len(states))):
            pool.mamba_allocator.free(states.pop())

    tree.evict_for_alloc = evict_for_alloc
    return tree


def chunk_req(rid, fork_at, prefix_len=64, extend_end=128):
    """A continuing chunk: its row, state slot and ping-pong slots are held."""
    req = extend_req(rid, 200, fork_at)
    req.prefix_len, req.extend_end, req.host_loaded_length = prefix_len, extend_end, 0
    req.kv.holds_kv, req.kv.req_pool_idx = True, 3
    req.kv.holds_mamba, req.kv.mamba_pool_idx = True, torch.tensor(1)
    req.kv.mamba_ping_pong_track_buffer = torch.tensor([2, -1])
    return req


def forking_load(rid, fork_at=96):
    """A new request whose load (64 of 100 tokens) runs at its admission."""
    req = loading_req(rid)
    req.kv_fork_at, req.kv.holds_kv, req.kv.req_pool_idx = fork_at, False, None
    return req


def mamba_sched(state, tree):
    return SimpleNamespace(
        req_to_token_pool=state,
        tree_cache=tree,
        prefill_mamba_deferrals=0,
        fork_skipped_no_slot=0,
        _revert_unadmitted_mamba=MagicMock(),
        _add_request_to_queue=MagicMock(),
    )


def commit(state, reqs, tree):
    """alloc_req_slots with the request rows stubbed (rows are not under test)."""
    with patch.object(ReqToTokenPool, "alloc", lambda self, reqs: list(range(len(reqs)))):
        return alloc_req_slots(state, reqs, tree)


class TestOneMambaCount(CustomTestCase):
    """PPCAP2-B: admission, reclaim and alloc count a batch's Mamba slots one way
    (HybridReqToTokenPool.mamba_slots_needed), and a batch PP0 commits always fits."""

    def test_the_commit_reclaims_a_continuing_chunks_fork_slot(self):
        """B1: a continuing chunk whose extend reaches its fork point needs only that
        slot; none is takeable and the tree holds one: the commit reclaims and forks."""
        state = state_pool(1, held=4)
        tree = mamba_tree(state, 1)
        req = chunk_req("a", fork_at=96)
        self.assertEqual(state.mamba_allocator.takeable_size(), 0)
        self.assertEqual(len(commit(state, [req], tree)), 1)
        self.assertEqual(tree.evicted, [1])
        self.assertEqual(req.kv_fork[0], 96)

    def test_the_commit_reclaims_a_loaded_requests_ping_pong_and_fork_slots(self):
        """B2: a loaded request holds its state slot and needs two ping-pong slots and its
        fork slot: two takeable, one in the tree; the commit reclaims one and places it."""
        state = state_pool(3, held=4, track=2)
        tree = mamba_tree(state, 1)
        req = extend_req("a", 100, fork_at=96)
        req.prefix_len, req.host_loaded_length = 64, 64
        req.kv.holds_mamba, req.kv.mamba_pool_idx = True, torch.tensor(1)
        self.assertEqual(state.mamba_allocator.takeable_size(), 2)
        self.assertEqual(len(commit(state, [req], tree)), 1)
        self.assertEqual(tree.evicted, [1])
        self.assertEqual(state.mamba_allocator.takeable_size(), 0)

    def test_a_must_run_request_short_only_of_its_fork_skips_it_on_every_stage(self):
        """B3: PP0's load runs at its admission (so it must run), but the admission's count
        was one slot high (a state the snapshot counted was pinned later): at the commit
        nothing is takeable or in the tree. PP0 skips the fork, counts it and commits; a
        stage replaying PP0's word skips the same fork with the same capacity. A stage
        whose evictable differs by one stops at the admission's entry."""
        states = [state_pool(2) for _ in range(3)]
        reqs = [[forking_load("a")] for _ in range(3)]
        pp0, adder0 = pp_stage(states[0].mamba_allocator, reqs[0], state=states[0])
        adder0.tree_cache.req_to_token_pool = states[0]
        adder0.rem_state_slots += 1
        pp0._pp_admit_cap0 = SchedulerPPMixin._pp_admit_caps(pp0)
        admission_pass(adder0, reqs[0])
        self.assertEqual((adder0.loads, states[0].mamba_allocator.takeable_size()), (["a"], 0))
        word = SchedulerPPMixin._pp_admit_note(pp0, adder0, reqs[0], None)
        sched0 = mamba_sched(states[0], adder0.tree_cache)
        self.assertFalse(Scheduler._defer_mamba_short_prefill(sched0, adder0))
        word.fork_skip, word.cap1 = adder0.fork_skipped, SchedulerPPMixin._pp_admit_caps(pp0)
        commit(states[0], adder0.can_run_list, adder0.tree_cache)
        self.assertEqual((adder0.fork_skipped, sched0.fork_skipped_no_slot), (["a"], 1))
        self.assertEqual([r.rid for r in adder0.can_run_list], ["a"])
        self.assertEqual((reqs[0][0].kv_fork_at, reqs[0][0].kv_fork), (None, None))
        out = []
        SchedulerPPMixin._pp_admit_emit(pp0, out)

        pp1, adder1 = pp_stage(states[1].mamba_allocator, reqs[1], state=states[1])
        adder1.tree_cache.req_to_token_pool = states[1]
        pp1.fork_skipped_no_slot = 0
        pp1._commit_new_batch_prefill = lambda adder, running: (
            commit(states[1], adder.can_run_list, adder.tree_cache),
            running,
        )
        SchedulerPPMixin.handle_pp_admit_plan(pp1, out[0])
        SchedulerPPMixin._pp_admit_replay(pp1, None)
        self.assertEqual((reqs[1][0].kv_fork_at, reqs[1][0].kv_fork), (None, None))
        self.assertEqual(pp1.fork_skipped_no_slot, 1)
        self.assertEqual(
            states[1].mamba_allocator.available_size(), states[0].mamba_allocator.available_size()
        )

        pp2, adder2 = pp_stage(states[2].mamba_allocator, reqs[2], state=states[2])
        adder2.tree_cache.mamba_evictable_size.return_value = 1
        SchedulerPPMixin.handle_pp_admit_plan(pp2, out[0])
        with self.assertRaisesRegex(PPDiverged, r"mamba \+1"):
            SchedulerPPMixin._pp_admit_replay(pp2, None)
        self.assertEqual((adder2.loads, states[2].mamba_allocator.available_size()), ([], 2))

    def test_a_load_takes_its_ping_pong_slots_at_its_admission(self):
        """B4: the load makes the request must-run, so its ping-pong slots are taken with
        it. A tree state the admission counted and a later match pins cannot leave its
        commit short; a load that would leave no room posts nothing; an undone admission
        gives the slots back."""
        state = state_pool(2)
        adder = loading_adder(state.mamba_allocator)
        tree = mamba_tree(state, 1)
        adder.tree_cache.req_to_token_pool = state
        adder.tree_cache.supports_mamba.return_value = True
        adder.tree_cache.request_mamba_only = False
        adder.tree_cache.evict_for_alloc.side_effect = tree.evict_for_alloc
        adder.rem_state_slots = 2  # (1 takeable + 1 in the tree)
        a = forking_load("a", fork_at=None)
        admission_pass(adder, [a])
        self.assertEqual(adder.loads, ["a"])
        tree.pin()
        sched = mamba_sched(state, tree)
        self.assertFalse(Scheduler._defer_mamba_short_prefill(sched, adder))
        self.assertEqual(len(commit(state, [a], tree)), 1)

        full = state_pool(1)
        adder = loading_adder(full.mamba_allocator)
        adder.tree_cache.req_to_token_pool = full
        adder.tree_cache.supports_mamba.return_value = False
        adder.rem_state_slots = 2
        b = forking_load("b", fork_at=None)
        self.assertEqual(
            adder.add_one_req(b, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.NO_TOKEN,
        )
        self.assertEqual((adder.loads, full.mamba_allocator.available_size()), ([], 1))

        state = state_pool(3)
        adder = loading_adder(state.mamba_allocator)
        adder.tree_cache.req_to_token_pool = state
        c = forking_load("c", fork_at=None)
        admission_pass(adder, [c])
        self.assertEqual(state.mamba_allocator.available_size(), 1)
        Scheduler._revert_unadmitted_mamba(SimpleNamespace(tree_cache=adder.tree_cache), c)
        self.assertEqual(state.mamba_allocator.available_size(), 3)
        self.assertIsNone(c.kv.mamba_ping_pong_track_buffer)


def cow_at_match(state):
    """A Mamba slot taken on one stage only (a CoW at its match, say)."""
    return state.mamba_allocator.alloc(1)


def diag_stages(free):
    """PP0 and one stage, each with ``free`` Mamba slots and SGLANG_PP_ADMIT_DIAG's books."""
    stages = []
    for _ in range(2):
        state = state_pool(free)
        sched, adder = pp_stage(state.mamba_allocator, [], state=state)
        adder.tree_cache.mamba_protected_size.return_value = 0
        adder.tree_cache.detached_mamba_slots = 0
        sched._pp_diag = PPAdmitDiag()
        sched._pp_diag.bind(sched)
        stages.append((sched, adder, state))
    return stages


def diag_pass(stages, p):
    """One pass: PP0 matches a request it does not admit; the stage replays its word."""
    (pp0, adder0, _), (pp1, _, _) = stages
    reqs = [[loading_req(f"r{p}")] for _ in stages]
    pp0.waiting_queue[:], pp1.waiting_queue[:] = reqs
    pp0._pp_admit_cap0 = SchedulerPPMixin._pp_admit_caps(pp0)
    if pp0._pp_diag is not None:
        pp0._pp_diag.mark(pp0)
    SchedulerPPMixin._pp_admit_note(pp0, adder0, reqs[0], None)
    out = []
    SchedulerPPMixin._pp_admit_emit(pp0, out)
    SchedulerPPMixin.handle_pp_admit_plan(pp1, out[0])
    SchedulerPPMixin._pp_admit_replay(pp1, None)
    return out[0]


class TestPPAdmitDiag(CustomTestCase):
    """PPDIAG: SGLANG_PP_ADMIT_DIAG=1 makes a PPDiverged name the Mamba part that moved
    and the call site whose count differs from PP0's; off, nothing changes."""

    def test_a_stage_only_alloc_names_its_site_and_part_at_the_next_pass(self):
        """D1: the stage takes one slot PP0 does not in pass 1; the raise at pass 2
        prints the free list's -1 and that site's count, +1 against PP0's 0."""
        stages = diag_stages(6)
        word = diag_pass(stages, 0)
        self.assertEqual(word.diag0[0][:4], (6, 0, 0, 0))  # (free, hold, tree_ev, tier_ev)
        cow_at_match(stages[1][2])
        with self.assertLogs("sglang.srt.managers.scheduler_pp_mixin", "ERROR") as logs, \
                self.assertRaisesRegex(PPDiverged, r"mamba -1 \(5 here, 6 on PP0\)"):
            diag_pass(stages, 1)
        text = "\n".join(logs.output)
        self.assertIn("free 5/6 (-1)", text)
        self.assertIn("totals here/PP0 + 1/0", text)
        self.assertRegex(text, r"\+ test_prefill_adder_state_slots\.py:\d+ cow_at_match<\w+ here 1 PP0 0 \(\+1\)")
        first = next(l for l in logs.output if "pass 1:" in l)
        self.assertLess(logs.output.index(first), next(i for i, l in enumerate(logs.output) if "pass 0:" in l))

    def test_off_the_word_and_the_allocator_are_p5s(self):
        """D2: without SGLANG_PP_ADMIT_DIAG the word is a plain PPAdmitPlanReq (the same
        fields and bytes) and no allocator method is wrapped."""
        with patch.dict(os.environ, {"SGLANG_PP_ADMIT_DIAG": "0"}):
            self.assertIsNone(pp_admit_diag())
            stages = []
            for _ in range(2):
                state = state_pool(6)
                sched, adder = pp_stage(state.mamba_allocator, [], state=state)
                stages.append((sched, adder, state))
            word = diag_pass(stages, 0)
        self.assertIs(type(word), PPAdmitPlanReq)
        self.assertEqual(
            [f for f in PPAdmitPlanReq.__struct_fields__ if f not in ("rid", "http_worker_ipc")],
            ["seq", "prio", "chunk_end", "reqs", "kv_deferred", "deferred", "cap0", "cap1", "fork_skip"],
        )
        self.assertEqual(pickle.loads(pickle.dumps(word)), word)
        for _, _, state in stages:
            self.assertFalse({"alloc", "free", "_free_now"} & set(vars(state.mamba_allocator)))


if __name__ == "__main__":
    unittest.main()
