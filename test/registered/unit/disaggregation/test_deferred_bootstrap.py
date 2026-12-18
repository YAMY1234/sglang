"""Lifecycle tests for the shared pre-allocation bootstrap rendezvous."""

import itertools
import unittest

from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDeferredBootstrap(unittest.TestCase):
    def setUp(self):
        self.table = DeferredBootstrap(timeout=10)
        self.owner = object()
        self.endpoint = ("decode", 1234)

    def test_cancel_at_every_point_prevents_later_ready(self):
        for order in itertools.permutations(("open", "register", "cancel")):
            with self.subTest(order=order):
                table = DeferredBootstrap(10)
                notifications = []
                for action in order:
                    if action == "open":
                        table.open(1, self.owner)
                    elif action == "register":
                        notifications.append(table.register(1, self.endpoint))
                    else:
                        notifications.append(table.fail(1))
                self.assertTrue(table.rooms[1].failed)
                self.assertEqual(table.complete(1, self.owner), [])
                self.assertIn([(self.endpoint, True)], notifications)

    def test_duplicate_source_cannot_replace_owner(self):
        self.table.open(1, self.owner)
        other = object()
        self.assertIsNone(self.table.open(1, other))
        self.assertEqual(self.table.complete(1, other), [])
        self.assertEqual(self.table.close(1, other), [])
        self.assertIs(self.table.rooms[1].owner, self.owner)

    def test_endpoint_registration_is_idempotent_not_replaceable(self):
        self.table.open(1, self.owner)
        self.table.complete(1, self.owner)
        self.assertEqual(
            self.table.register(1, self.endpoint), [(self.endpoint, False)]
        )
        self.assertEqual(self.table.register(1, self.endpoint), [])
        self.assertEqual(self.table.complete(1, self.owner), [])
        other = ("other", 9999)
        self.assertEqual(self.table.register(1, other), [(other, True)])
        self.assertEqual(self.table.rooms[1].endpoint, self.endpoint)

    def test_success_resets_room_for_either_arrival_order(self):
        for receiver_first in (True, False):
            with self.subTest(receiver_first=receiver_first):
                self.table.open(1, self.owner)
                self.table.register(1, self.endpoint)
                self.table.complete(1, self.owner)
                self.assertEqual(
                    self.table.close(1, self.owner, success=True),
                    [(self.endpoint, False)],
                )
                self.assertNotIn(1, self.table.rooms)
                new_owner = object()
                if receiver_first:
                    self.assertEqual(self.table.register(1, self.endpoint), [])
                state = self.table.open(1, new_owner)
                self.assertFalse(state.ready)
                self.assertFalse(state.failed)
                if not receiver_first:
                    self.assertEqual(self.table.register(1, self.endpoint), [])
                # A repeated cleanup from the retired sender cannot close this one.
                self.assertEqual(self.table.close(1, self.owner, success=True), [])
                self.assertEqual(
                    self.table.complete(1, new_owner), [(self.endpoint, False)]
                )
                self.table.close(1, new_owner, success=True)

    def test_success_cannot_reset_cancelled_room(self):
        self.table.open(1, self.owner)
        self.table.fail(1)
        self.table.close(1, self.owner, success=True)
        self.assertEqual(
            self.table.register(1, self.endpoint), [(self.endpoint, True)]
        )

    def test_decode_attention_ranks_each_hear_readiness_once(self):
        # Decode attention TP4 / DCP4: four ranks register with one prefill rank.
        endpoints = [("decode", 1000 + rank) for rank in range(4)]
        self.table.open(1, self.owner)
        for endpoint in endpoints[:3]:
            self.assertEqual(self.table.register(1, endpoint, expected=4), [])
        self.assertEqual(
            self.table.complete(1, self.owner), [(e, False) for e in endpoints[:3]]
        )
        # A rank that registers after completion hears readiness itself.
        self.assertEqual(
            self.table.register(1, endpoints[3], expected=4), [(endpoints[3], False)]
        )
        self.assertEqual(self.table.register(1, endpoints[0], expected=4), [])
        self.assertEqual(self.table.complete(1, self.owner), [])
        self.assertEqual(
            self.table.close(1, self.owner, success=True),
            [(e, False) for e in endpoints],
        )

    def test_extra_or_mismatched_decode_rank_is_rejected(self):
        endpoints = [("decode", 1000 + rank) for rank in range(4)]
        self.table.open(1, self.owner)
        for endpoint in endpoints:
            self.table.register(1, endpoint, expected=4)
        fifth = ("decode", 2000)
        self.assertEqual(self.table.register(1, fifth, expected=4), [(fifth, True)])
        table = DeferredBootstrap(10)
        table.register(1, endpoints[0], expected=4)
        self.assertEqual(
            table.register(1, endpoints[1], expected=2), [(endpoints[1], True)]
        )
        self.assertEqual(table.rooms[1].endpoints, [endpoints[0]])

    def test_every_decode_rank_hears_failure(self):
        endpoints = [("decode", 1000 + rank) for rank in range(4)]
        for fail_after_complete in (False, True):
            with self.subTest(fail_after_complete=fail_after_complete):
                table = DeferredBootstrap(10)
                table.open(1, self.owner)
                for endpoint in endpoints[:2]:
                    table.register(1, endpoint, expected=4)
                if fail_after_complete:
                    table.complete(1, self.owner)
                self.assertEqual(table.fail(1), [(e, True) for e in endpoints[:2]])
                self.assertEqual(
                    table.register(1, endpoints[2], expected=4),
                    [(endpoints[2], True)],
                )
                self.assertEqual(table.fail(1), [])
                # Closing a failed room tells no one twice.
                self.assertEqual(table.close(1, self.owner, success=True), [])

    def test_unsuccessful_close_fails_every_decode_rank(self):
        endpoints = [("decode", 1000 + rank) for rank in range(2)]
        self.table.open(1, self.owner)
        for endpoint in endpoints:
            self.table.register(1, endpoint, expected=2)
        self.assertEqual(
            self.table.close(1, self.owner), [(e, True) for e in endpoints]
        )
        self.assertIsNone(self.table.rooms[1].owner)

    def test_no_lock_escapes_any_operation(self):
        for operation in (
            lambda: self.table.open(1, self.owner),
            lambda: self.table.register(1, self.endpoint),
            lambda: self.table.complete(1, self.owner),
            lambda: self.table.fail(1),
            lambda: self.table.close(1, self.owner),
        ):
            operation()
            self.assertTrue(self.table.lock.acquire(blocking=False))
            self.table.lock.release()


if __name__ == "__main__":
    unittest.main()
