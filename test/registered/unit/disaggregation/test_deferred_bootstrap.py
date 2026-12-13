"""Lifecycle tests for the shared pre-allocation bootstrap rendezvous."""

import itertools
import unittest

from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap, ReserveGate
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
                self.assertIsNone(table.complete(1, self.owner))
                self.assertIn((self.endpoint, True), notifications)

    def test_duplicate_source_cannot_replace_owner(self):
        self.table.open(1, self.owner)
        other = object()
        self.assertIsNone(self.table.open(1, other))
        self.assertIsNone(self.table.complete(1, other))
        self.assertIsNone(self.table.close(1, other))
        self.assertIs(self.table.rooms[1].owner, self.owner)

    def test_endpoint_registration_is_idempotent_not_replaceable(self):
        self.table.open(1, self.owner)
        self.table.complete(1, self.owner)
        self.assertEqual(self.table.register(1, self.endpoint), (self.endpoint, False))
        self.assertIsNone(self.table.register(1, self.endpoint))
        self.assertIsNone(self.table.complete(1, self.owner))
        other = ("other", 9999)
        self.assertEqual(self.table.register(1, other), (other, True))
        self.assertEqual(self.table.rooms[1].endpoint, self.endpoint)

    def test_success_resets_room_for_either_arrival_order(self):
        for receiver_first in (True, False):
            with self.subTest(receiver_first=receiver_first):
                self.table.open(1, self.owner)
                self.table.register(1, self.endpoint)
                self.table.complete(1, self.owner)
                self.assertEqual(
                    self.table.close(1, self.owner, success=True),
                    (self.endpoint, False),
                )
                self.assertNotIn(1, self.table.rooms)
                new_owner = object()
                if receiver_first:
                    self.assertIsNone(self.table.register(1, self.endpoint))
                state = self.table.open(1, new_owner)
                self.assertFalse(state.ready)
                self.assertFalse(state.failed)
                if not receiver_first:
                    self.assertIsNone(self.table.register(1, self.endpoint))
                # A repeated cleanup from the retired sender cannot close this one.
                self.assertIsNone(self.table.close(1, self.owner, success=True))
                self.assertEqual(
                    self.table.complete(1, new_owner), (self.endpoint, False)
                )
                self.table.close(1, new_owner, success=True)

    def test_success_cannot_reset_cancelled_room(self):
        self.table.open(1, self.owner)
        self.table.fail(1)
        self.table.close(1, self.owner, success=True)
        self.assertEqual(self.table.register(1, self.endpoint), (self.endpoint, True))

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


class TestReserveGate(unittest.TestCase):
    """prefill_start: decode attention TP > 1 registers one endpoint per rank."""

    def setUp(self):
        self.gate = ReserveGate(timeout=10)
        self.owner = object()
        self.ranks = [("decode", port) for port in (1, 2, 3, 4)]

    def test_every_rank_hears_readiness_once_including_late_registers(self):
        self.gate.open(1, self.owner)
        for rank in self.ranks[:2]:
            self.assertEqual(self.gate.register(1, rank), [])
        self.assertEqual(
            self.gate.complete(1, self.owner), [(r, False) for r in self.ranks[:2]]
        )
        self.assertEqual(self.gate.complete(1, self.owner), [])
        self.assertEqual(self.gate.register(1, self.ranks[2]), [(self.ranks[2], False)])
        self.assertEqual(self.gate.register(1, self.ranks[2]), [])
        self.assertEqual(self.gate.complete(1, object()), [])
        self.assertEqual(self.gate.fail(1), [(r, True) for r in self.ranks[:3]])
        self.assertEqual(self.gate.fail(1), [])
        self.assertEqual(self.gate.register(1, self.ranks[3]), [(self.ranks[3], True)])

    def test_discard_keeps_only_a_failed_room_as_a_tombstone(self):
        for failed in (False, True):
            with self.subTest(failed=failed):
                self.gate.open(1, self.owner)
                if failed:
                    self.gate.fail(1)
                self.gate.discard(1, object())
                self.assertIs(self.gate.rooms[1].owner, self.owner)
                self.gate.discard(1, self.owner)
                if failed:
                    self.assertIsNone(self.gate.rooms[1].owner)
                    self.assertEqual(
                        self.gate.register(1, self.ranks[0]), [(self.ranks[0], True)]
                    )
                    del self.gate.rooms[1]
                else:
                    self.assertNotIn(1, self.gate.rooms)

    def _groups(self, gate):
        return len(set(gate.groups.values()))

    def test_decode_groups_are_the_ranks_that_register_one_room(self):
        """Per-decode-group asks: a room's ranks are one group; ranks first seen in
        different rooms merge once they meet, and earlier ids map to the merged one."""
        a, b = self.ranks[:2], self.ranks[2:]
        gate = ReserveGate(timeout=10, track_groups=True)
        self.assertIsNone(gate.group(1))
        gate.open(1, self.owner)
        self.assertIsNone(gate.group(1))
        gate.register(1, a[0])
        gate.register(2, a[1])
        gate.register(3, b[0])
        gate.register(3, b[1])
        ids = [gate.group(room) for room in (1, 2, 3)]
        self.assertEqual(self._groups(gate), 3)
        self.assertNotEqual(ids[0], ids[1])
        gate.register(4, a[1])
        gate.register(4, a[0])
        self.assertEqual(self._groups(gate), 2)
        self.assertEqual(gate.group_id(ids[0]), gate.group_id(ids[1]))
        self.assertEqual(gate.group(1), gate.group(2))
        self.assertNotEqual(gate.group(1), gate.group(3))
        self.assertEqual(gate.group_id(ids[2]), gate.group(3))
        # A failed room's late ranks join nothing: a reused room id cannot merge groups.
        gate.fail(3)
        self.assertIsNone(gate.group(3))
        gate.register(3, a[0])
        self.assertEqual(self._groups(gate), 2)
        self.assertNotEqual(gate.group(1), gate.group_id(ids[2]))

    def test_a_restarted_decode_rank_is_learned_again(self):
        """A decode restart can rebind old ports in another group split; a rank's KV
        registration forgets its group, so the new split never merges two groups."""
        a, b = self.ranks[:2], self.ranks[2:]
        gate = ReserveGate(timeout=10, track_groups=True)
        gate.register(1, a[0])
        gate.register(1, a[1])
        gate.register(2, b[0])
        gate.register(2, b[1])
        # Restart: a[0] (the id of group A) and b[1] (a member of B) now serve one
        # group together.
        gate.forget(a[0])
        gate.forget(b[1])
        self.assertEqual(self._groups(gate), 4)
        self.assertEqual(gate.group(1), a[0])  # its held rooms stay askable
        self.assertEqual(gate.group_id(a[1]), a[1])
        gate.register(3, a[0])
        gate.register(3, b[1])
        self.assertEqual(self._groups(gate), 3)
        self.assertEqual(gate.group(3), gate.groups[a[0]])
        self.assertNotIn(gate.group(3), (gate.group_id(a[1]), gate.group_id(b[0])))
        self.assertNotEqual(gate.group_id(a[1]), gate.group_id(b[0]))
        ReserveGate(timeout=10).forget(a[0])  # untracked: a no-op

    def test_untracked_gate_learns_no_groups(self):
        self.gate.register(1, self.ranks[0])
        self.gate.register(1, self.ranks[1])
        self.assertIsNone(self.gate.groups)

    def test_group_lookup_takes_no_lock(self):
        """The scheduler thread reads a room's group without the gate lock."""
        gate = ReserveGate(timeout=10, track_groups=True)
        gate.register(1, self.ranks[0])
        gate.lock = None  # any acquisition raises instead of waiting
        self.assertEqual(gate.group(1), self.ranks[0])
        self.assertEqual(gate.group_id(self.ranks[0]), self.ranks[0])

    def test_no_lock_escapes_any_operation(self):
        self.gate = ReserveGate(timeout=10, track_groups=True)
        for operation in (
            lambda: self.gate.open(1, self.owner),
            lambda: self.gate.register(1, self.ranks[0]),
            lambda: self.gate.has_endpoint(1),
            lambda: self.gate.forget(self.ranks[0]),
            lambda: self.gate.complete(1, self.owner),
            lambda: self.gate.fail(1),
            lambda: self.gate.discard(1, self.owner),
        ):
            operation()
            self.assertTrue(self.gate.lock.acquire(blocking=False))
            self.gate.lock.release()


if __name__ == "__main__":
    unittest.main()
