"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoint. It performs no I/O, including while holding its lock.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

BootstrapNotification = tuple[tuple[str, int], bool] | None


@dataclass
class BootstrapRoom:
    owner: object | None = None
    endpoint: tuple[str, int] | None = None
    ready: bool = False
    ready_notified: bool = False
    failed: bool = False
    expires_at: float = 0.0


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

    @staticmethod
    def _notification(state: BootstrapRoom) -> BootstrapNotification:
        if state.endpoint is not None:
            if state.failed:
                return state.endpoint, True
            if state.ready and not state.ready_notified:
                # One readiness message per transfer. Decode must consume it
                # before publishing destinations, so none can trail Success
                # and accidentally admit the next transfer using this room.
                state.ready_notified = True
                return state.endpoint, False
        return None

    def open(self, room: int, owner: object) -> BootstrapRoom | None:
        with self.lock:
            state = self._room(room)
            if state.owner is not None:
                return None
            state.owner = owner
            return state

    def register(self, room: int, endpoint: tuple[str, int]) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if state.endpoint is not None and state.endpoint != endpoint:
                # A room identifies one request, not a reusable allocation slot.
                # Reject another receiver without replacing the first endpoint.
                return endpoint, True
            state.endpoint = endpoint
            return self._notification(state)

    def complete(self, room: int, owner: object) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner or state.failed:
                return None
            state.ready = True
            return self._notification(state)

    def fail(self, room: int) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if state.failed:
                return None
            state.failed = True
            return self._notification(state)

    def close(
        self, room: int, owner: object, *, success: bool = False
    ) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner:
                return None
            if success and not state.failed:
                # The caller clears transport state before sending Success.
                # Only then can decode reuse this room for recomputation.
                del self.rooms[room]
                return (state.endpoint, False) if state.endpoint is not None else None
            state.owner = None
            already_failed = state.failed
            state.failed = True
            state.expires_at = time.monotonic() + self.timeout
            # Retain a bounded tombstone: a late endpoint must not wait forever
            # or attach to a second request using the same bootstrap room.
            return None if already_failed else self._notification(state)


@dataclass
class ReserveRoom:
    owner: object | None = None
    endpoints: list[tuple[str, int]] = field(default_factory=list)
    ready: bool = False
    failed: bool = False
    expires_at: float = 0.0


class ReserveGate:
    """prefill_start: a room's decode endpoints, one per decode attention rank.
    Each endpoint hears readiness once (at the ask, or at its own later register)
    and every endpoint hears a failure. Like DeferredBootstrap, no I/O."""

    def __init__(self, timeout: float, track_groups: bool = False):
        self.timeout = timeout
        self.rooms: dict[int, ReserveRoom] = {}
        self.lock = threading.Lock()
        self._next_cleanup = 0.0
        # Endpoint -> its decode group's id (an endpoint of that group), learned from
        # the ranks that register one room; written under the lock, read without it.
        self.groups: dict[tuple[str, int], tuple[str, int]] | None = (
            {} if track_groups else None
        )

    def group(self, room: int) -> tuple[str, int] | None:
        """The room's decode group, once one of its ranks has registered. Lock-free:
        a held room's endpoint list is append-only (None until its first rank joins)."""
        state = self.rooms.get(room)
        if state is None or state.failed or not state.endpoints:
            return None
        return self.groups.get(state.endpoints[0])

    def group_id(self, group: tuple[str, int] | None) -> tuple[str, int] | None:
        """A group id taken earlier, as the id of the group it has merged into since."""
        return self.groups.get(group, group)

    def forget(self, endpoint: tuple[str, int]) -> None:
        """A decode rank (re)registered its KV args: a restarted rank may serve another
        group, so it is its own group (its held rooms stay askable) until a room joins
        it to one again."""
        if self.groups is None:
            return
        with self.lock:
            if self.groups.get(endpoint, endpoint) == endpoint:
                rest = [e for e, g in self.groups.items() if g == endpoint != e]
                for e in rest:
                    self.groups[e] = rest[0]
            self.groups[endpoint] = endpoint

    def _join(self, first: tuple[str, int], endpoint: tuple[str, int]) -> None:
        groups = self.groups
        keep = groups.setdefault(first, first)
        old = groups.setdefault(endpoint, endpoint)
        if old != keep:
            # Ranks of one group first seen in different rooms; this ends once
            # each group's ranks have met in one room.
            for e, g in groups.items():
                if g == old:
                    groups[e] = keep

    def _room(self, room: int) -> ReserveRoom:
        now = time.monotonic()
        if now >= self._next_cleanup:
            self.rooms = {
                key: state
                for key, state in self.rooms.items()
                if state.owner is not None or state.expires_at > now
            }
            self._next_cleanup = now + min(1.0, self.timeout)
        return self.rooms.setdefault(room, ReserveRoom(expires_at=now + self.timeout))

    def open(self, room: int, owner: object) -> ReserveRoom | None:
        with self.lock:
            state = self._room(room)
            if state.owner is not None:
                return None
            state.owner = owner
            return state

    def register(
        self, room: int, endpoint: tuple[str, int]
    ) -> list[tuple[tuple[str, int], bool]]:
        with self.lock:
            state = self._room(room)
            if endpoint in state.endpoints:
                return []
            state.endpoints.append(endpoint)
            if self.groups is not None and not state.failed:
                self._join(state.endpoints[0], endpoint)
            if state.failed or state.ready:
                return [(endpoint, state.failed)]
            return []

    def has_endpoint(self, room: int) -> bool:
        with self.lock:
            state = self.rooms.get(room)
            return state is not None and bool(state.endpoints)

    def failed(self, room: int) -> bool:
        """Whether decode aborted the room or it failed."""
        with self.lock:
            state = self.rooms.get(room)
            return state is not None and state.failed

    def complete(self, room: int, owner: object) -> list[tuple[tuple[str, int], bool]]:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner or state.failed or state.ready:
                return []
            state.ready = True
            return [(endpoint, False) for endpoint in state.endpoints]

    def fail(self, room: int) -> list[tuple[tuple[str, int], bool]]:
        with self.lock:
            state = self._room(room)
            if state.failed:
                return []
            state.failed = True
            return [(endpoint, True) for endpoint in state.endpoints]

    def discard(self, room: int, owner: object) -> None:
        """Retire the owner without notifying; a failed room stays a tombstone
        so a late endpoint still learns of the failure."""
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner:
                return
            if not state.failed:
                del self.rooms[room]
                return
            state.owner = None
            state.expires_at = time.monotonic() + self.timeout
