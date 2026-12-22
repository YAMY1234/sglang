"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoints. It performs no I/O, including while holding its lock.

A room has one decode endpoint per decode attention rank that receives from
this prefill rank (``expected``, sent by decode with its registration). Each
endpoint hears readiness once, at completion or at its own later registration,
and every endpoint hears a failure or, at close, that the room is closed. The
transfer's Success is not the table's: the transfer reports it when the KV
lands, as under early allocation.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

Endpoint = tuple[str, int]
# (endpoint, failed) per decode endpoint to notify; empty when nothing is due.
BootstrapNotification = list[tuple[Endpoint, bool]]


@dataclass
class BootstrapRoom:
    owner: object | None = None
    endpoints: list[Endpoint] = field(default_factory=list)
    expected: int = 1
    ready: bool = False
    failed: bool = False
    expires_at: float = 0.0

    @property
    def endpoint(self) -> Endpoint | None:
        return self.endpoints[0] if self.endpoints else None


class DeferredBootstrap:
    def __init__(self, timeout: float):
        self.timeout = timeout
        self.rooms: dict[int, BootstrapRoom] = {}
        self.lock = threading.Lock()
        self._next_cleanup = 0.0

    def _room(self, room: int) -> BootstrapRoom:
        now = time.monotonic()
        if now >= self._next_cleanup:
            # Active senders own their lifetime. Unmatched endpoints and closed
            # rooms expire, including cancellation before the sender exists.
            self.rooms = {
                key: state
                for key, state in self.rooms.items()
                if state.owner is not None or state.expires_at > now
            }
            self._next_cleanup = now + min(1.0, self.timeout)
        return self.rooms.setdefault(room, BootstrapRoom(expires_at=now + self.timeout))

    def open(self, room: int, owner: object) -> BootstrapRoom | None:
        with self.lock:
            state = self._room(room)
            if state.owner is not None:
                return None
            state.owner = owner
            return state

    def register(
        self, room: int, endpoint: Endpoint, expected: int = 1
    ) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if endpoint in state.endpoints:
                return [(endpoint, True)] if state.failed else []
            if state.endpoints and expected != state.expected:
                # Ranks of one decode group agree on their count; a different
                # count is another request reusing this room.
                return [(endpoint, True)]
            if len(state.endpoints) >= expected:
                # A room identifies one request, not a reusable allocation slot.
                # Reject another receiver without replacing the registered ones.
                return [(endpoint, True)]
            state.expected = expected
            state.endpoints.append(endpoint)
            if state.failed or state.ready:
                # One readiness message per endpoint and transfer. Decode must
                # consume it before publishing destinations, so none can trail
                # Success and accidentally admit the next transfer of this room.
                return [(endpoint, state.failed)]
            return []

    def complete(self, room: int, owner: object) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if (
                state is None
                or state.owner is not owner
                or state.failed
                or state.ready
            ):
                return []
            state.ready = True
            return [(endpoint, False) for endpoint in state.endpoints]

    def fail(self, room: int) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if state.failed:
                return []
            state.failed = True
            return [(endpoint, True) for endpoint in state.endpoints]

    def close(
        self, room: int, owner: object, *, success: bool = False
    ) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner:
                return []
            if success and not state.failed:
                # The caller clears transport state before telling decode the
                # room is closed. Only then can decode reuse it (recomputation).
                del self.rooms[room]
                return [(endpoint, False) for endpoint in state.endpoints]
            state.owner = None
            already_failed = state.failed
            state.failed = True
            state.expires_at = time.monotonic() + self.timeout
            # Retain a bounded tombstone: a late endpoint must not wait forever
            # or attach to a second request using the same bootstrap room.
            if already_failed:
                return []
            return [(endpoint, True) for endpoint in state.endpoints]


class ClosingRooms:
    """Decode side: rooms some prefill rank has not closed yet.

    Each prefill rank reports a transfer's Success when its KV lands, and closes
    the room later, at its release consensus. Decode reuses a room (true
    retraction recompute) only once every rank it registered with closed it, so
    no rank still holds the old transfer's room state when the new one arrives.
    """

    def __init__(self, timeout: float):
        self.timeout = timeout
        # room -> [ranks still to close, deadline once the KV landed]
        self.rooms: dict[int, list] = {}
        self.lock = threading.Lock()

    def open(self, room: int, ranks: int) -> None:
        with self.lock:
            self.rooms[room] = [ranks, None]

    def landed(self, room: int) -> None:
        # A rank that never closes (it died) must not hold the room forever.
        with self.lock:
            state = self.rooms.get(room)
            if state is not None:
                state[1] = time.monotonic() + self.timeout

    def closed(self, room: int) -> None:
        with self.lock:
            state = self.rooms.get(room)
            if state is None:
                return
            state[0] -= 1
            if state[0] <= 0:
                del self.rooms[room]

    def drop(self, room: int) -> None:
        # A failed transfer is never reused, and its ranks may not all close.
        with self.lock:
            self.rooms.pop(room, None)

    def closing(self, room: int) -> bool:
        with self.lock:
            state = self.rooms.get(room)
            if state is None:
                return False
            if state[1] is not None and time.monotonic() >= state[1]:
                del self.rooms[room]
                return False
            return True
