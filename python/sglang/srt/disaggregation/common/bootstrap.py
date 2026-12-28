"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoint. It performs no I/O, including while holding its lock.
"""

from __future__ import annotations

import threading
import time

import msgspec

Endpoint = tuple[str, int]
# (endpoints, failed, the readiness payload); None: nothing to send.
BootstrapNotification = (
    tuple[list[Endpoint], bool, bytes | None]
    | tuple[list[Endpoint], bool, bytes | None, dict[Endpoint, bytes]]
    | None
)


class BootstrapRoom(msgspec.Struct):
    owner: object | None = None
    endpoints: list[Endpoint] = []
    fan_in: int = 1
    ready: bool = False
    # Sent with each readiness message (SGLANG_DSPARK_DRAFT_TAIL_EXTERNAL).
    draft_tail_payload: bytes | None = None
    ready_notified: list[Endpoint] = []
    failed: bool = False
    expires_at: float = 0.0
    # The transfer succeeded and decode has been told; the owner has not
    # released the room yet.
    concluded: bool = False
    # Decode's registrations of the room's next request, which arrived while
    # this one was concluded but not released.
    next_endpoints: list[Endpoint] = []
    next_fan_in: int = 1
    attempts: dict[Endpoint, bytes] | None = None
    next_attempts: dict[Endpoint, bytes] | None = None
    local_votes: set[Endpoint] | None = None
    next_local_votes: set[Endpoint] | None = None
    local: bool = False


class DeferredBootstrap:
    def __init__(self, timeout: float):
        self.timeout = timeout
        self.rooms: dict[int, BootstrapRoom] = {}
        self.lock = threading.Lock()
        self._next_cleanup = 0.0
        self.retired: dict[bytes, float] = {}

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
            if self.retired:
                self.retired = {a: t for a, t in self.retired.items() if t > now}
            self._next_cleanup = now + min(1.0, self.timeout)
        return self.rooms.setdefault(room, BootstrapRoom(expires_at=now + self.timeout))

    @staticmethod
    def _notification(
        state: BootstrapRoom, endpoints: list[Endpoint]
    ) -> BootstrapNotification:
        if not endpoints:
            return None
        if state.failed:
            return endpoints, True, None
        if state.ready:
            # One readiness message per transfer and PP stage, sent before
            # that stage's Success; so none can trail the room's Success
            # and accidentally admit the next transfer using this room.
            pending = [e for e in endpoints if e not in state.ready_notified]
            if pending:
                state.ready_notified = state.ready_notified + pending
                if state.attempts:
                    return pending, False, state.draft_tail_payload, state.attempts
                return pending, False, state.draft_tail_payload
        return None

    def open(self, room: int, owner: object) -> BootstrapRoom | None:
        with self.lock:
            state = self._room(room)
            if state.owner is not None:
                return None
            state.owner = owner
            return state

    def register(
        self, room: int, endpoint: Endpoint, *, fan_in: int = 1, attempt: bytes = b""
    ) -> BootstrapNotification:
        with self.lock:
            if attempt and attempt in self.retired:
                return None
            state = self._room(room)
            if state.concluded:
                # Decode heard Success, so this registers the room's next
                # request; it applies once this one is released.
                if (
                    attempt
                    and state.attempts
                    and state.attempts.get(endpoint) == attempt
                ):
                    return None
                if not state.next_endpoints:
                    state.next_fan_in = fan_in
                if (
                    endpoint not in state.next_endpoints
                    and len(state.next_endpoints) < state.next_fan_in
                ):
                    state.next_endpoints = state.next_endpoints + [endpoint]
                    if attempt:
                        if state.next_attempts is None:
                            state.next_attempts = {}
                        state.next_attempts[endpoint] = attempt
                return None
            if endpoint in state.endpoints:
                return self._notification(state, [endpoint])
            if not state.endpoints:
                state.fan_in = fan_in
            if fan_in != state.fan_in or len(state.endpoints) >= state.fan_in:
                # A room identifies one request, not a reusable allocation slot.
                # Reject another receiver without replacing the registered ones.
                return [endpoint], True, None
            state.endpoints = state.endpoints + [endpoint]
            if attempt:
                if state.attempts is None:
                    state.attempts = {}
                state.attempts[endpoint] = attempt
            return self._notification(state, [endpoint])

    def local(self, room: int, endpoint: Endpoint, attempt: bytes) -> None:
        """LOCAL follows BOOTSTRAP on the same socket, possibly before open."""
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.failed:
                return
            if state.concluded:
                # A new registration and its LOCAL can both beat release.
                if state.next_attempts and state.next_attempts.get(endpoint) == attempt:
                    if state.next_local_votes is None:
                        state.next_local_votes = set()
                    state.next_local_votes.add(endpoint)
                return
            if not state.attempts or state.attempts.get(endpoint) != attempt:
                return
            if state.local_votes is None:
                state.local_votes = set()
            state.local_votes.add(endpoint)
            if len(state.local_votes) == state.fan_in:
                state.concluded = state.local = True

    def complete(
        self, room: int, owner: object, draft_tail_payload: bytes | None = None
    ) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner or state.failed or state.local:
                return None
            state.ready = True
            state.draft_tail_payload = draft_tail_payload
            return self._notification(state, state.endpoints)

    def conclude(self, room: int) -> bool:
        """Commit the room's transfer success before decode is told. False when
        a failure or cancellation won, which then owns decode's notification."""
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is None or state.failed:
                return False
            state.concluded = True
            return True

    def awaits_release(self, room: int) -> bool:
        """Whether the room's previous request succeeded but is not released;
        its next request must not open the room until then."""
        with self.lock:
            state = self.rooms.get(room)
            return state is not None and state.owner is not None and state.concluded

    def fail(self, room: int) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if state.failed or state.concluded:
                # Decode already holds a concluded transfer's Success.
                return None
            state.failed = True
            return self._notification(state, state.endpoints)

    def cancel(
        self, room: int, endpoint: Endpoint | None = None, attempt: bytes = b""
    ) -> bool | None:
        """Record decode's ABORT; on a concluded room it cancels the room's
        next request, the only one decode can still abort."""
        with self.lock:
            if attempt:
                state = self.rooms.get(room)
                if state is None:
                    return False
                attempts = state.next_attempts if state.concluded else state.attempts
                if not attempts or attempts.get(endpoint) != attempt:
                    return False
                state.failed = True
                return not state.concluded
            self._room(room).failed = True
            return None

    def close(
        self, room: int, owner: object, *, success: bool = False
    ) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner:
                return None
            if not state.failed and (success or state.concluded):
                if state.attempts:
                    expires = time.monotonic() + self.timeout
                    for stamp in state.attempts.values():
                        self.retired[stamp] = expires
                # The transfer worker already told decode. A registration of the
                # room's next request that arrived since starts that room.
                if not state.next_endpoints:
                    del self.rooms[room]
                else:
                    self.rooms[room] = new = BootstrapRoom(
                        endpoints=state.next_endpoints,
                        fan_in=state.next_fan_in,
                        attempts=state.next_attempts,
                        local_votes=state.next_local_votes,
                        expires_at=time.monotonic() + self.timeout,
                    )
                    if new.local_votes and len(new.local_votes) == new.fan_in:
                        new.concluded = new.local = True
                return None
            state.owner = None
            state.concluded = False
            already_failed = state.failed
            state.failed = True
            state.expires_at = time.monotonic() + self.timeout
            # Retain a bounded tombstone: a late endpoint must not wait forever
            # or attach to a second request using the same bootstrap room.
            return (
                None if already_failed else self._notification(state, state.endpoints)
            )
