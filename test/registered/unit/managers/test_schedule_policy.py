import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import CacheAwarePolicy, SchedulePolicy
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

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
        waiting_queue = policy.calc_priority(waiting_queue, processed_tokens=1000)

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
        waiting_queue = policy.calc_priority(waiting_queue, processed_tokens=100000)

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
            queue = self.policy.calc_priority(queue)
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
            queue = self.policy.calc_priority(queue)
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

    def test_chunk_limit_reserves_only_for_admissible_requests(self):
        continuation = self.make_req("continuation", 16384)
        held, short = self.make_req("held", 512), self.make_req("short", 1024)
        too_large = self.make_req("too-large", 4096)
        asked = []

        def may_admit(req):
            asked.append(req.rid)
            return req is not held

        def limit(waiting):
            return self.policy.shortest_prefill_chunk_limit(
                continuation, waiting, 4096, 256, may_admit=may_admit
            )

        self.assertEqual(limit([held, short, too_large]), 3072)
        # Asked only for requests the reservation would otherwise take.
        self.assertEqual(asked, ["held", "short"])
        self.assertIsNone(limit([held]))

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

    def make_diag(self):
        maybe_stub_sgl_kernel()
        from sglang.srt.managers.scheduler import _ChunkReserveDiag

        return _ChunkReserveDiag()

    def test_chunk_reserve_diag_walk_and_fates(self):
        continuation = self.make_req("continuation", 16384)
        a, b, c, d = (
            self.make_req(r, n) for r, n in zip("abcd", (512, 1024, 256, 256))
        )
        # The walk stops at the first request not shorter than the chunk, as the limit does.
        queue = [a, b, c, d, self.make_req("long", 16384), self.make_req("e", 256)]
        limit = self.policy.shortest_prefill_chunk_limit(continuation, queue, 4096, 256)
        self.assertEqual(limit, 2048)
        diag = self.make_diag()
        diag.begin(continuation, queue, 4096, 256, limit)
        self.assertEqual([row[0] for row in diag.cur[5].values()], list("abcd"))
        diag.skip(b, "prefetch_running")
        adder = SimpleNamespace(
            ceil_paged_tokens=lambda n: -(-n // 256) * 256, rem_chunk_tokens=0
        )
        diag.skip(c, "short_reserve_whole", adder)
        diag.skip(queue[-1], "prefetch_running")  # not reserved: ignored
        continuation.extend_end = 2048
        diag.window_start -= diag.SUMMARY_S
        with self.assertLogs("sglang.srt.managers.scheduler", "INFO") as logs:
            diag.finish([continuation, a], None)
        detail, summary = logs.output
        self.assertIn("remaining=16384 budget=4096 limit=2048 chunk_len=2048", detail)
        self.assertIn(
            "reqs=a:512:admitted b:1024:prefetch_running "
            "c:256:short_reserve_whole(need=256>rem=0) d:256:loop_break_before",
            detail,
        )
        self.assertIn("limited_batches=1 chunk_only_batches=0", summary)
        self.assertIn("reserved=2048/4 admitted=512/1", summary)
        self.assertIn(
            "prefetch_running=1024/1 short_reserve_whole=256/1 loop_break_before=256/1",
            summary,
        )
        self.assertIn("walk_mismatch=0", summary)

    def test_chunk_reserve_diag_walk_follows_may_admit(self):
        continuation = self.make_req("continuation", 16384)
        continuation.extend_end = 2048
        held, short = self.make_req("held", 512), self.make_req("short", 1024)
        queue = [held, short, self.make_req("long", 16384)]
        for may_admit, rows in (
            (None, ["held", "short"]),
            (lambda r: r is not held, ["short"]),
        ):
            with self.subTest(rows=rows):
                limit = self.policy.shortest_prefill_chunk_limit(
                    continuation, queue, 4096, 256, may_admit=may_admit
                )
                diag = self.make_diag()
                diag.begin(continuation, queue, 4096, 256, limit, may_admit=may_admit)
                self.assertEqual([row[0] for row in diag.cur[5].values()], rows)
                diag.finish([continuation], None)
                self.assertEqual(diag.walk_mismatch, 0)

    def test_chunk_reserve_diag_caps_detail_lines(self):
        continuation = self.make_req("continuation", 16384)
        continuation.extend_end = 3584
        queue = [self.make_req("short", 512)]
        diag = self.make_diag()
        with self.assertLogs("sglang.srt.managers.scheduler", "INFO") as logs:
            for _ in range(diag.DETAILS_PER_MIN + 5):
                diag.begin(continuation, queue, 4096, 256, 3584)
                diag.finish([continuation], None)
            diag.window_start -= diag.SUMMARY_S
            diag.begin(continuation, queue, 4096, 256, 3584)
            diag.finish([continuation], None)
        details = [line for line in logs.output if "] detail " in line]
        self.assertEqual(len(details), diag.DETAILS_PER_MIN)
        self.assertIn("short:512:loop_break_before", details[0])
        (summary,) = [line for line in logs.output if "] summary " in line]
        self.assertIn("limited_batches=26 chunk_only_batches=26", summary)
        self.assertIn("reserved=13312/26 admitted=0/0", summary)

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


if __name__ == "__main__":
    unittest.main()
