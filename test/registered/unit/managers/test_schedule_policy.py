import os
import unittest
from array import array
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers import schedule_policy
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import CacheAwarePolicy, PrefillAdder, SchedulePolicy
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_req(rid, origin_input_text, origin_input_ids, sampling_params=None, **kwargs):
    if sampling_params is None:
        sampling_params = SamplingParams()
    return Req(
        rid,
        origin_input_text,
        array("q", origin_input_ids),
        sampling_params,
        **kwargs,
    )


class TestSchedulePolicyHRRN(CustomTestCase):
    def test_calc_priority_hrrn(self):
        """HRRN sorts by response ratio (waited_tokens / uncached_tokens).

        With three fresh reqs (waited_tokens = 0 for all), the ratio is 0 / uncached for each,
        and stable sort keeps original order among equal keys -- effectively pure SUF via the
        rid tie-breaker is avoided, so we set a non-zero arrival snapshot on some reqs to exercise
        the aging half of the formula.
        """
        tree_cache = RadixCache.create_simulated()

        # r_short: small uncached, just arrived (waited=0)
        # r_long:  large uncached, just arrived (waited=0)
        # r_aged:  medium uncached, arrived long ago (waited>>0)
        r_short = _make_req("short", "a", [1])
        r_long = _make_req("long", "a" * 10, list(range(10)))
        r_aged = _make_req("aged", "a" * 3, [1, 2, 3])

        # Fresh reqs arrived with the counter still at 0.
        r_short.arrival_processed_tokens = 0
        r_long.arrival_processed_tokens = 0
        r_aged.arrival_processed_tokens = 0

        waiting_queue = [r_long, r_aged, r_short]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=1000 -> waited_tokens is 1000 for every req here.
        # Ratios: short = 1000/1 = 1000; aged = 1000/3 ~= 333; long = 1000/10 = 100.
        # Highest ratio first -> short, aged, long.
        policy.calc_priority(waiting_queue, processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "short")
        self.assertEqual(waiting_queue[1].rid, "aged")
        self.assertEqual(waiting_queue[2].rid, "long")

    def test_calc_priority_hrrn_aging_overtakes_short(self):
        """A long request that has waited enough should overtake a
        just-arrived short request."""
        tree_cache = RadixCache.create_simulated()

        r_long_old = _make_req("long_old", "a" * 100, list(range(100)))
        r_short_new = _make_req("short_new", "a", [1])

        # long_old arrived at counter=0 and has been waiting; short_new
        # just arrived (its snapshot equals the current counter).
        r_long_old.arrival_processed_tokens = 0
        r_short_new.arrival_processed_tokens = 100000

        waiting_queue = [r_short_new, r_long_old]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=100000 -> long_old.waited = 100000, ratio = 100000/100 = 1000.
        #                            short_new.waited = 0, ratio = 0.
        # long_old should now be first.
        policy.calc_priority(waiting_queue, processed_tokens=100000)

        self.assertEqual(waiting_queue[0].rid, "long_old")
        self.assertEqual(waiting_queue[1].rid, "short_new")

    def test_calc_priority_hrrn_cached_length_affects_order(self):
        """Cached prefix length shortens uncached, so reqs with the same input
        length can sort differently by HRRN. Also verifies rid tie-break for
        equal-ratio reqs.

        Uses _sort_by_hrrn directly to bypass the prefix-match pass inside
        calc_priority, which would overwrite num_matched_prefix_tokens.
        """
        r_more_cached = _make_req("a", "x" * 100, list(range(100)))
        r_less_cached = _make_req("b", "x" * 100, list(range(100)))
        r_tie = _make_req("c", "x" * 100, list(range(100)))

        # r_more_cached: 90 cached -> uncached = 10 -> ratio = 1000 / 10 = 100.
        # r_less_cached:  0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10.
        # r_tie:          0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10 (ties with r_less_cached; rid "b" < "c").
        r_more_cached.num_matched_prefix_tokens = 90
        r_less_cached.num_matched_prefix_tokens = 0
        r_tie.num_matched_prefix_tokens = 0
        r_more_cached.arrival_processed_tokens = 0
        r_less_cached.arrival_processed_tokens = 0
        r_tie.arrival_processed_tokens = 0

        waiting_queue = [r_tie, r_less_cached, r_more_cached]
        SchedulePolicy._sort_by_hrrn(waiting_queue, set(), processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "a")
        self.assertEqual(waiting_queue[1].rid, "b")
        self.assertEqual(waiting_queue[2].rid, "c")


class TestShortestPrefillFirst(CustomTestCase):
    def setUp(self):
        self.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def make_req(self, rid, uncached, *, cached=0, arrived=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        req.time_stats.wait_queue_entry_time = arrived
        return req

    def test_calc_priority_uses_uncached_work(self):
        cached = self.make_req("cached", 16, cached=4096)
        short = self.make_req("short", 32)
        long = self.make_req("long", 1024)
        queue = [long, short, cached]
        with patch.object(self.policy, "_compute_prefix_matches", return_value=set()):
            self.policy.calc_priority(queue)
        self.assertEqual([req.rid for req in queue], ["cached", "short", "long"])

    def test_equal_work_uses_arrival_time(self):
        older = self.make_req("z", 32, arrived=1)
        newer = self.make_req("a", 32, arrived=2)
        queue = [newer, older]
        self.policy._sort_by_shortest_prefill(queue, set())
        self.assertEqual(queue, [older, newer])

    def test_duplicate_prefix_is_deprioritized(self):
        duplicate = self.make_req("duplicate", 1)
        other = self.make_req("other", 1024)
        queue = [duplicate, other]
        with patch.object(
            self.policy, "_compute_prefix_matches", return_value={duplicate.rid}
        ):
            self.policy.calc_priority(queue)
        self.assertEqual(queue, [other, duplicate])

    def test_retracted_output_is_part_of_uncached_work(self):
        replay = self.make_req("replay", 16, cached=1024)
        replay.output_ids.extend([0] * 64)
        short = self.make_req("short", 32)
        queue = [replay, short]
        self.policy._sort_by_shortest_prefill(queue, set())
        self.assertEqual(queue, [short, replay])

    def test_chunk_limit_reserves_complete_short_prefills(self):
        continuation = self.make_req("continuation", 16384)
        waiting = [self.make_req("a", 512), self.make_req("b", 1024)]
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(continuation, waiting, 4096, 256),
            2560,
        )

    def test_reservation_rounds_to_pages_and_keeps_continuation_progress(self):
        continuation = self.make_req("continuation", 16384)
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, [self.make_req("short", 257)], 4096, 256
            ),
            3584,
        )
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, [self.make_req("short", 3840)], 4096, 256
            ),
            256,
        )

    def test_no_reservation_when_request_cannot_fit_or_is_not_shorter(self):
        continuation = self.make_req("continuation", 8192)
        for waiting, budget in [
            ([], 4096),
            ([self.make_req("same", 8192)], 4096),
            ([self.make_req("too-large", 4096)], 4096),
            ([self.make_req("short", 1)], 256),
        ]:
            with self.subTest(budget=budget, waiting=[req.rid for req in waiting]):
                self.assertIsNone(
                    self.policy.shortest_prefill_chunk_limit(
                        continuation, waiting, budget, 256
                    )
                )

    def _aged_queue(self, processed):
        # 'long' (400k uncached) arrived first; short ones keep the queue non-empty.
        long = self.make_req("long", 400_000, arrived=0)
        long.arrival_processed_tokens = 0
        shorts = [self.make_req(f"s{i}", 2048, arrived=i + 1) for i in range(3)]
        for r in shorts:
            r.arrival_processed_tokens = processed
        return long, [shorts[0], long, shorts[1], shorts[2]]

    def test_aged_request_goes_to_head_without_chunk_in_flight(self):
        long, queue = self._aged_queue(processed=5_000_000)
        with patch.dict(os.environ, {"SGLANG_SPF_AGE_TOKENS": "4000000"}), patch.object(
            self.policy, "_compute_prefix_matches", return_value=set()
        ):
            self.policy.calc_priority(queue, processed_tokens=5_000_000)
        self.assertEqual(queue[0].rid, "long")
        self.assertEqual([r.rid for r in queue[1:]], ["s0", "s1", "s2"])

    def test_aged_request_waits_while_a_chunk_is_in_flight(self):
        long, queue = self._aged_queue(processed=5_000_000)
        with patch.dict(os.environ, {"SGLANG_SPF_AGE_TOKENS": "4000000"}), patch.object(
            self.policy, "_compute_prefix_matches", return_value=set()
        ):
            self.policy.calc_priority(
                queue,
                processed_tokens=5_000_000,
                chunked_req=self.make_req("chunk", 8192),
            )
        self.assertEqual(queue[-1].rid, "long")

    def test_young_or_disabled_aging_keeps_shortest_first(self):
        for env, processed in [({"SGLANG_SPF_AGE_TOKENS": "4000000"}, 3_000_000), ({}, 50_000_000)]:
            with self.subTest(env=env, processed=processed):
                long, queue = self._aged_queue(processed=processed)
                with patch.dict(os.environ, env), patch.object(
                    self.policy, "_compute_prefix_matches", return_value=set()
                ):
                    self.policy.calc_priority(queue, processed_tokens=processed)
                self.assertEqual(queue[-1].rid, "long")

    def test_aged_chunk_keeps_its_share_of_the_batch(self):
        continuation = self.make_req("continuation", 400_000)
        continuation.arrival_processed_tokens = 0
        waiting = [self.make_req(f"s{i}", 2048) for i in range(8)]
        with patch.dict(os.environ, {"SGLANG_SPF_AGE_TOKENS": "4000000"}):
            self.policy._spf_processed_tokens = 1_000_000
            self.assertEqual(
                self.policy.shortest_prefill_chunk_limit(continuation, waiting, 16384, 64),
                2048,
            )
            self.policy._spf_processed_tokens = 5_000_000
            self.assertEqual(
                self.policy.shortest_prefill_chunk_limit(continuation, waiting, 16384, 64),
                8192,
            )

    def test_other_policy_keeps_normal_chunk_limit(self):
        self.policy.policy = CacheAwarePolicy.HRRN
        self.assertIsNone(
            self.policy.shortest_prefill_chunk_limit(
                self.make_req("continuation", 8192),
                [self.make_req("short", 512)],
                4096,
                256,
            )
        )


class TestShortestPrefillMatchRefresh(CustomTestCase):
    """SGLANG_SPF_MATCH_REFRESH_PASSES bounds the prefix matches per pass
    without changing the shortest-prefill-first order."""

    # (cached, total) tokens; uncached work 64, 1984, 76, 300, 552, 3488.
    SHAPES = [(4096, 4160), (64, 2048), (1024, 1100), (0, 300), (2048, 2600), (512, 4000)]
    SPF_ORDER = ["r0", "r2", "r3", "r4", "r1", "r5"]

    def setUp(self):
        self.tree = RadixCache.create_simulated()
        self.reqs = [self._req(i, cached, total) for i, (cached, total) in enumerate(self.SHAPES)]

    def _req(self, i, cached, total):
        ids = [i * 100000 + t for t in range(total)]
        self._cache(ids[:cached])
        req = _make_req(f"r{i}", "", ids)
        req.time_stats.wait_queue_entry_time = i
        return req

    def _cache(self, ids):
        if ids:
            self.tree.insert(
                InsertParams(key=RadixKey(array("q", ids)), value=torch.arange(len(ids)))
            )

    def _policy(self):
        return SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=self.tree,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def _run(self, policy, queue, refresh):
        env = {} if refresh is None else {"SGLANG_SPF_MATCH_REFRESH_PASSES": refresh}
        with patch.dict(os.environ, env), patch.object(
            schedule_policy, "match_kv_cache", wraps=schedule_policy.match_kv_cache
        ) as match:
            policy.calc_priority(queue)
        return [r.rid for r in queue], {c.args[0].rid for c in match.call_args_list}

    def test_refresh_keeps_spf_order_on_a_static_tree(self):
        base, fixed = self._policy(), self._policy()
        base_queue, fixed_queue = list(self.reqs), list(self.reqs)
        for _ in range(6):
            base_order, _ = self._run(base, base_queue, None)
            fixed_order, _ = self._run(fixed, fixed_queue, "3")
            self.assertEqual(base_order, self.SPF_ORDER)
            self.assertEqual(fixed_order, base_order)

    def test_refresh_matches_new_plus_oldest_share_each_pass(self):
        policy, queue = self._policy(), list(self.reqs)
        _, first = self._run(policy, queue, "3")
        self.assertEqual(first, {r.rid for r in self.reqs})
        seen = set()
        for _ in range(3):
            _, matched = self._run(policy, queue, "3")
            self.assertEqual(len(matched), 2)  # ceil(6 / 3)
            seen |= matched
        self.assertEqual(seen, {r.rid for r in self.reqs})

    def test_new_request_is_matched_and_ordered_on_arrival(self):
        policy, queue = self._policy(), list(self.reqs)
        self._run(policy, queue, "3")
        arrival = self._req(6, 4000, 4010)
        queue.append(arrival)
        order, matched = self._run(policy, queue, "3")
        self.assertIn("r6", matched)
        self.assertEqual(len(matched), 1 + 3)  # the arrival + ceil(7 / 3)
        self.assertEqual(order[0], "r6")

    def test_tree_change_reaches_the_order_within_refresh_passes(self):
        policy, queue = self._policy(), list(self.reqs)
        self._run(policy, queue, "3")
        # r5's prefix becomes cached: 8 uncached tokens, the shortest work.
        self._cache([5 * 100000 + t for t in range(3992)])
        for _ in range(3):
            order, _ = self._run(policy, queue, "3")
        self.assertEqual(order[0], "r5")

    def test_fixed_cap_matches_arrivals_plus_oldest_and_bounds_order_lag(self):
        policy, queue = self._policy(), list(self.reqs)
        env = {"SGLANG_SPF_MATCH_MAX_PER_PASS": "2", "SGLANG_SPF_MATCH_REFRESH_PASSES": "0"}
        with patch.dict(os.environ, env):
            _, matched = self._run(policy, queue, None)
            self.assertEqual(matched, {r.rid for r in queue})
            self._cache([5 * 100000 + t for t in range(3992)])
            seen = set()
            for _ in range(3):
                order, matched = self._run(policy, queue, None)
                self.assertEqual(len(matched), 2)
                seen |= matched
            self.assertEqual(seen, {r.rid for r in queue})
            self.assertEqual(order[0], "r5")
            arrival = self._req(6, 4000, 4010)
            queue.append(arrival)
            _, matched = self._run(policy, queue, None)
            self.assertIn("r6", matched)
            self.assertEqual(len(matched), 3)

    def test_short_queue_uses_fresh_matches_on_every_pass(self):
        policy, queue = self._policy(), list(self.reqs)
        with patch.dict(os.environ, {"SGLANG_SPF_MATCH_MAX_PER_PASS": "16"}):
            for _ in range(3):
                _, matched = self._run(policy, queue, None)
                self.assertEqual(matched, {r.rid for r in queue})
                self.assertIsNone(policy._prefix_rematch_this_pass)

    def test_refresh_call_order_is_independent_of_tp_width(self):
        policies = [self._policy() for _ in range(4)]
        queues = [list(self.reqs) for _ in policies]
        with patch.dict(os.environ, {"SGLANG_SPF_MATCH_MAX_PER_PASS": "2"}):
            for _ in range(4):
                calls = []
                for rank, (policy, queue) in enumerate(zip(policies, queues)):
                    # TP width must not change the ordered match calls.
                    policy.tree_cache.tp_world_size = 1 if rank < 2 else 8
                    with patch.object(
                        schedule_policy, "match_kv_cache", wraps=match_kv_cache
                    ) as match:
                        policy.calc_priority(queue)
                    calls.append([c.args[0].rid for c in match.call_args_list])
                self.assertTrue(all(order == calls[0] for order in calls))

    def test_dirty_waiter_is_refreshed_next_pass_in_addition_to_oldest_cap(self):
        env = {"SGLANG_SPF_MATCH_MAX_PER_PASS": "2", "SGLANG_SPF_MATCH_REFRESH_PASSES": "0"}
        with patch.dict(os.environ, env):
            policy, queue = self._policy(), list(self.reqs)
            self._run(policy, queue, None)
            # This is the last waiter, outside the next pass's oldest two.
            self._cache([5 * 100000 + t for t in range(3992)])
            policy.mark_prefix_dirty(("r5",))
            arrival = self._req(6, 4000, 4010)
            queue.append(arrival)
            order, matched = self._run(policy, queue, None)
            self.assertEqual(matched, {"r0", "r2", "r5", "r6"})
            self.assertEqual(order[:2], ["r5", "r6"])
            _, next_matched = self._run(policy, queue, None)
            self.assertEqual(next_matched, {"r3", "r4"})

    def test_dirty_union_is_deduplicated_one_pass_and_keeps_flag_budgets(self):
        for cap, passes, budget in ((0, 3, 2), (2, 0, 2), (2, 6, 1)):
            with self.subTest(cap=cap, passes=passes), patch.dict(
                os.environ,
                {"SGLANG_SPF_MATCH_MAX_PER_PASS": str(cap),
                 "SGLANG_SPF_MATCH_REFRESH_PASSES": str(passes)},
            ):
                policy, queue = self._policy(), list(self.reqs)
                self._run(policy, queue, None)
                policy.mark_prefix_dirty(("r5", "retired", "r5"))
                policy.mark_prefix_dirty(("r4", "r0"))
                _, matched = self._run(policy, queue, None)
                expected = {"r0", "r4", "r5"}
                if budget == 2:
                    expected.add("r2")
                self.assertEqual(matched, expected)
                self.assertNotIn("retired", policy._prefix_matched_at)
                _, matched = self._run(policy, queue, None)
                self.assertEqual(len(matched), budget)
                self.assertNotIn("r5", matched)

    def test_empty_dirty_updates_preserve_cap_only_matches_and_order(self):
        with patch.dict(os.environ, {
            "SGLANG_SPF_MATCH_MAX_PER_PASS": "2", "SGLANG_SPF_MATCH_REFRESH_PASSES": "0"
        }):
            control, notified = self._policy(), self._policy()
            queues = [list(self.reqs), list(self.reqs)]
            for _ in range(7):
                notified.mark_prefix_dirty(())
                expected = self._run(control, queues[0], None)
                actual = self._run(notified, queues[1], None)
                self.assertEqual(actual, expected)

    def test_disabled_policy_ignores_dirty_and_short_queue_consumes_it(self):
        with patch.dict(os.environ, {
            "SGLANG_SPF_MATCH_MAX_PER_PASS": "0", "SGLANG_SPF_MATCH_REFRESH_PASSES": "0"
        }):
            policy = self._policy()
            policy.mark_prefix_dirty(("r5",))
            self.assertFalse(policy.prefix_rematch_enabled)
            self.assertEqual(policy._prefix_match_dirty, set())
            self.assertIsNone(policy._prefix_rematch_rids(
                self.reqs, CacheAwarePolicy.SHORTEST_PREFILL_FIRST
            ))
        with patch.dict(os.environ, {
            "SGLANG_SPF_MATCH_MAX_PER_PASS": "2", "SGLANG_SPF_MATCH_REFRESH_PASSES": "0"
        }):
            other = SchedulePolicy("hrrn", self.tree, True, False, False)
            other.mark_prefix_dirty(("r5",))
            self.assertFalse(other.prefix_rematch_enabled)
            self.assertEqual(other._prefix_match_dirty, set())
            policy = self._policy()
            short_queue = self.reqs[-2:]
            policy.mark_prefix_dirty(("r5",))
            self.assertIsNone(policy._prefix_rematch_rids(
                short_queue, CacheAwarePolicy.SHORTEST_PREFILL_FIRST
            ))
            self.assertEqual(policy._prefix_match_dirty, set())
            # Queue growth keeps the boot configuration unchanged. A prior
            # short-queue full match cannot leave stale dirty membership.
            policy._prefix_matched_at = {r.rid: 0 for r in self.reqs}
            self.assertEqual(policy._prefix_rematch_rids(
                self.reqs, CacheAwarePolicy.SHORTEST_PREFILL_FIRST
            ), {"r0", "r1"})

    def test_chunk_limit_stops_before_evicted_skipped_node(self):
        # Real unified tree NodeIds, eviction and production headroom/lock path;
        # the dummy allocator owns no KV storage, only CPU index tensors.
        self.tree = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
                page_size=1,
                tree_components=(ComponentType.FULL,),
                tree_core_backend="python",
            )
        )
        self.tree.token_to_kv_pool_allocator = SimpleNamespace(
            free_segment=lambda *args, **kwargs: None
        )
        queue = [self._req(i, 16, total) for i, total in enumerate((24, 20, 40, 48))]
        policy = self._policy()
        with patch.dict(os.environ, {"SGLANG_SPF_MATCH_REFRESH_PASSES": "4"}):
            policy.calc_priority(queue)
            self.assertEqual([r.rid for r in queue], ["r1", "r0", "r2", "r3"])
            victim = next(r for r in queue if r.rid == "r0")
            old_node = victim.last_node
            self.tree.evict(EvictParams(num_tokens=16))
            with self.assertRaises(KeyError):
                self.tree.tree_core.is_full_device_evicted(old_node)
            policy.calc_priority(queue)
            self.assertEqual(victim.last_node, old_node)
            self.assertEqual(policy._prefix_rematch_this_pass, {"r1"})
            chunk = _make_req("chunk", "", range(4096))
            chunk.full_untruncated_fill_ids = chunk.origin_input_ids
            chunk.prefix_len = 0
            adder = SimpleNamespace(
                reserve_chunked_tail=True,
                tree_cache=self.tree,
                rem_total_tokens=1 << 20,
                per_req_token_overhead=0,
                _chunked_tail_tokens=lambda req, start: 0,
            )
            adder._lock_node = MethodType(PrefillAdder._lock_node, adder)
            adder.chunked_tail_headroom = MethodType(
                PrefillAdder.chunked_tail_headroom, adder
            )
            with (
                patch.object(
                    schedule_policy, "match_kv_cache", wraps=match_kv_cache
                ) as match,
                patch.object(self.tree, "lock", wraps=self.tree.lock) as lock,
            ):
                limit = policy.shortest_prefill_chunk_limit(
                    chunk, queue, 1024, 1, adder
                )
            match.assert_not_called()
            lock.assert_called_once_with(queue[0].last_node)
            self.assertEqual(limit, 1024 - 4)
            self.assertEqual(victim.last_node, old_node)
            self.assertEqual(self.tree.protected_size(), 0)
            # Admission still refreshes the skipped request before any lock.
            match_kv_cache(victim, self.tree)
            self.assertNotEqual(victim.last_node, old_node)
            with adder._lock_node(victim.last_node):
                pass
            self.assertEqual(self.tree.protected_size(), 0)

    def test_chunk_limit_preserves_match_order_with_stage_local_headroom(self):
        # A skipped R has newly available advice. Refreshing it inside the
        # scan lets only the roomier stage reach S and shifts S's later match.
        for cap, passes in ((0, 3), (1, 0), (1, 3)):
            with (
                self.subTest(cap=cap, passes=passes),
                patch.dict(
                    os.environ,
                    {
                        "SGLANG_SPF_MATCH_MAX_PER_PASS": str(cap),
                        "SGLANG_SPF_MATCH_REFRESH_PASSES": str(passes),
                        "SGLANG_SPF_AGE_TOKENS": "0",
                    },
                ),
            ):
                traces, limits, hits = [], [], []
                for headroom in (8319, 8191):
                    queue = [
                        _make_req(
                            rid,
                            "",
                            range(i * 10000, i * 10000 + 8192),
                            SamplingParams(max_new_tokens=1),
                        )
                        for i, rid in enumerate(("R", "S", "T"))
                    ]
                    for i, req in enumerate(queue):
                        req.time_stats.wait_queue_entry_time = i
                    policy = self._policy()
                    policy._prefix_match_passes = 3
                    policy._prefix_matched_at = {"R": 1, "S": 2, "T": 0}
                    calls = []
                    admission = False

                    def external_match(req, *args):
                        calls.append(req.rid)
                        exact = (
                            7936
                            if req.rid == "R" or (req.rid == "S" and admission)
                            else 0
                        )
                        req.host_hit_length = req.num_matched_prefix_tokens = exact

                    chunk = SimpleNamespace(
                        full_untruncated_fill_ids=range(1536),
                        prefix_len=1024,
                    )
                    with patch.object(
                        schedule_policy, "match_kv_cache", side_effect=external_match
                    ):
                        policy.calc_priority(queue)
                        self.assertEqual(policy._prefix_rematch_this_pass, {"T"})
                        self.assertEqual([req.rid for req in queue], ["R", "S", "T"])
                        limit = policy.shortest_prefill_chunk_limit(
                            chunk,
                            queue,
                            1024,
                            64,
                            SimpleNamespace(chunked_tail_headroom=lambda *_: headroom),
                        )
                        admission = True
                        # R's picked reservation can defer; S then gets its
                        # normal fresh admission match in the same pass.
                        external_match(queue[0])
                        external_match(queue[1])
                    traces.append(calls)
                    limits.append(limit)
                    hits.append(queue[1].host_hit_length)
                self.assertEqual(traces[0], traces[1])
                self.assertEqual(traces, [["T", "R", "S"], ["T", "R", "S"]])
                self.assertEqual(limits, [None, None])
                self.assertEqual(hits, [7936, 7936])

    def test_chunk_limit_stops_at_first_skipped_request_without_headroom(self):
        policy = self._policy()
        queue = [_make_req(rid, "", range(64)) for rid in ("fresh", "stale", "later")]
        policy._prefix_rematch_this_pass = {"fresh", "later"}
        chunk = SimpleNamespace(full_untruncated_fill_ids=range(4096), prefix_len=0)
        with patch.object(schedule_policy, "match_kv_cache") as match:
            limit = policy.shortest_prefill_chunk_limit(chunk, queue, 1024, 64)
        match.assert_not_called()
        self.assertEqual(limit, 960)

    def _event_policy(self):
        policy = self._policy()
        self.assertTrue(policy.use_event_prefix_values())
        return policy

    def test_event_values_match_arrivals_once_then_only_marked_waiters(self):
        # The bounded-refresh settings do not apply to event-maintained values.
        for cap, passes in ((0, 0), (2, 0), (0, 3)):
            with self.subTest(cap=cap, passes=passes), patch.dict(os.environ, {
                "SGLANG_SPF_MATCH_MAX_PER_PASS": str(cap),
                "SGLANG_SPF_MATCH_REFRESH_PASSES": str(passes),
            }):
                self.setUp()
                policy, queue = self._event_policy(), list(self.reqs)
                order, matched = self._run(policy, queue, None)
                self.assertEqual((order, matched), (self.SPF_ORDER, {r.rid for r in self.reqs}))
                for _ in range(3):
                    order, matched = self._run(policy, queue, None)
                    self.assertEqual((order, matched), (self.SPF_ORDER, set()))
                # The cache publishes r5's new hit; one pass later it leads.
                self._cache([5 * 100000 + t for t in range(3992)])
                policy.mark_prefix_dirty(("r5", "retired", "r5"))
                queue.append(self._req(6, 4000, 4010))
                order, matched = self._run(policy, queue, None)
                self.assertEqual(matched, {"r5", "r6"})
                self.assertEqual(order[:2], ["r5", "r6"])
                self.assertEqual(policy._prefix_match_dirty, set())
                self.assertEqual(self._run(policy, queue, None)[1], set())

    def test_event_values_rematch_a_reset_request_with_the_same_rid(self):
        policy, queue = self._event_policy(), list(self.reqs)
        self._run(policy, queue, None)
        self.assertEqual(queue[0].rid, "r0")
        queue[0].reset_for_retract()  # retraction and optimistic requeue
        reused = next(i for i, r in enumerate(queue) if r.rid == "r4")
        queue[reused] = self._req(4, 2048, 2600)  # a new request object, same RID
        order, matched = self._run(policy, queue, None)
        self.assertEqual((order, matched), (self.SPF_ORDER, {"r0", "r4"}))

    def test_event_values_stay_off_for_native_and_other_policies(self):
        other = SchedulePolicy("hrrn", self.tree, True, False, False)
        self.assertFalse(other.use_event_prefix_values())
        self.assertFalse(other.prefix_values_from_events)
        policy, queue = self._policy(), list(self.reqs)
        self.assertFalse(policy.prefix_values_from_events)
        for _ in range(3):
            self.assertEqual(self._run(policy, queue, None), (self.SPF_ORDER, {r.rid for r in self.reqs}))
            self.assertIsNone(policy._prefix_rematch_this_pass)

    def test_event_values_skip_a_pass_that_cannot_change_the_order(self):
        policy, queue = self._event_policy(), list(self.reqs)

        def run():
            calls = policy._shortest_prefill_calls
            order, matched = self._run(policy, queue, None)
            return policy._shortest_prefill_calls - calls, order, matched

        self.assertEqual(run(), (1, self.SPF_ORDER, {r.rid for r in self.reqs}))
        self.assertEqual(run(), (0, self.SPF_ORDER, set()))
        queue[0], queue[1] = queue[1], queue[0]
        self.assertEqual(run(), (1, self.SPF_ORDER, set()))
        queue.pop(0)  # admitted
        self.assertEqual(run(), (1, self.SPF_ORDER[1:], set()))
        self.assertEqual(run()[0], 0)
        # An admission-time match, a published hit change, an arrival and a reset.
        changes = (
            lambda: queue[0].output_ids.append(7),
            lambda: policy.mark_prefix_dirty(("r5",)),
            lambda: queue.append(self._req(6, 4000, 4010)),
            lambda: queue[0].reset_for_retract(),
        )
        for change, rematch in zip(changes, (set(), {"r5"}, {"r6"}, None)):
            change()
            head = queue[0].rid
            passes, _, matched = run()
            self.assertEqual((passes, matched), (1, rematch if rematch is not None else {head}))
            self.assertEqual(run()[0], 0)

    def test_event_values_with_aging_run_every_pass(self):
        with patch.dict(os.environ, {"SGLANG_SPF_AGE_TOKENS": "1"}):
            policy = self._event_policy()
        queue = list(self.reqs)
        for matched in ({r.rid for r in self.reqs}, set(), set()):
            calls = policy._shortest_prefill_calls
            self.assertEqual(self._run(policy, queue, None), (self.SPF_ORDER, matched))
            self.assertEqual(policy._shortest_prefill_calls - calls, 1)

    def test_event_values_chunk_limit_reads_every_current_waiter(self):
        native, event = self._policy(), self._event_policy()
        queues = [list(self.reqs), list(self.reqs)]
        chunk = SimpleNamespace(full_untruncated_fill_ids=range(8192), prefix_len=0)
        for _ in range(2):
            self._run(native, queues[0], None)
            self._run(event, queues[1], None)
            event.mark_prefix_dirty(("r1",))
        self.assertEqual(event._prefix_rematch_this_pass, {"r1"})
        with patch.object(schedule_policy, "match_kv_cache") as match:
            limits = [p.shortest_prefill_chunk_limit(chunk, q, 4096, 64)
                      for p, q in ((native, queues[0]), (event, queues[1]))]
        match.assert_not_called()
        self.assertEqual(limits[1], limits[0])
        self.assertLess(limits[0], 4096 - 64)


class TestWaitingPrefixWork(CustomTestCase):
    def test_immutable_prompt_is_borrowed_and_output_tokens_still_participate(self):
        tree = RadixCache.create_simulated()
        req = _make_req("r", "", range(100))
        with patch.object(tree, "match_prefix", wraps=tree.match_prefix) as match:
            match_kv_cache(req, tree)
            self.assertIs(match.call_args.args[0].key.token_ids, req.origin_input_ids)
            req.output_ids.extend([100, 101])
            match_kv_cache(req, tree)
            self.assertEqual(match.call_args.args[0].key.token_ids, array("q", range(102)))
        self.assertEqual(req.origin_input_ids, array("q", range(100)))

    def test_threshold_tree_has_identical_deprioritization_to_full_keys(self):
        # Long shared prefixes, divergence below/at the threshold, short keys,
        # and separate namespaces; compare with the original full-key algorithm.
        prompts = [list(range(256)), list(range(255)) + [999],
                   list(range(31)) + [998], list(range(32)) + [997],
                   list(range(10)), list(range(10)), list(range(256))]
        for threshold in (-1, 0, 1, 32, 33, 300):
            for force_miss in (False, True):
                with self.subTest(threshold=threshold, force_miss=force_miss):
                    queue = [_make_req(str(i), "", ids) for i, ids in enumerate(prompts)]
                    queue[-1].cache_salt = "separate"
                    reference = RadixCache.create_simulated()
                    expected = set()
                    for req in queue:
                        key = RadixKey(req.origin_input_ids, cache_salt=req.cache_salt)
                        result = reference.match_prefix(MatchPrefixParams(key=key))
                        length = 0 if force_miss else result.device_prefix_len
                        if length >= threshold:
                            expected.add(req.rid)
                        else:
                            reference.insert(InsertParams(key=key, value=torch.empty(len(key), dtype=torch.bool)))
                    policy = SchedulePolicy("shortest-prefill-first", RadixCache.create_simulated(), False, False, False)
                    with patch.object(schedule_policy, "IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD", threshold), patch.dict(
                        os.environ, {"SGLANG_RADIX_FORCE_MISS": str(int(force_miss))}
                    ):
                        actual = policy._compute_prefix_matches(queue, CacheAwarePolicy.SHORTEST_PREFILL_FIRST)
                    self.assertEqual(actual, expected)
                    stack = [policy.waiting_queue_radix_tree.root_node]
                    while stack:
                        node = stack.pop()
                        self.assertLessEqual(len(node.key), max(0, threshold))
                        stack.extend(node.children.values())


if __name__ == "__main__":
    unittest.main()
