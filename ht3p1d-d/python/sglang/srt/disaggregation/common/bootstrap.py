"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoints. It performs no I/O, including while holding its lock.

A room has one decode endpoint per decode attention rank that receives from
this prefill rank (``expected``, sent by decode with its registration). Each
endpoint hears readiness once, at completion or at its own later registration,
and every endpoint hears a failure and the final Success.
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
                # The caller clears transport state before sending Success.
                # Only then can decode reuse this room for recomputation.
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
