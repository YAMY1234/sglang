"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoint. It performs no I/O, including while holding its lock.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

# (endpoint, failed), or (endpoint, False, gen) for the readiness of a room taken
# back gen times (rebind): decode admits only readiness of its latest gen.
# (endpoint, False, gen, released_prefix_len): a readiness whose request freed
# its loaded hit prefix [0, released_prefix_len) on prefill.
BootstrapNotification = (
    tuple[tuple[str, int], bool]
    | tuple[tuple[str, int], bool, int]
    | tuple[tuple[str, int], bool, int, int]
    | None
)

# [WATCH, room, ip, port]: decode's DP controller asks to hear once, as a status
# frame, when a room nobody registered yet is ready or failed (late binding).
WATCH = b"WATCH"


@dataclass
class BootstrapRoom:
    owner: object | None = None
    endpoint: tuple[str, int] | None = None
    ready: bool = False
    ready_notified: bool = False
    failed: bool = False
    expires_at: float = 0.0
    # The transfer succeeded and decode has been told; the owner has not
    # released the room yet.
    concluded: bool = False
    # Decode's registration of the room's next request, which arrived while
    # this one was concluded but not released.
    next_endpoint: tuple[str, int] | None = None
    # How many times prefill took this request's readiness back (rebind).
    gen: int = 0
    # Tokens of hit prefix this round's request freed on prefill.
    released_prefix_len: int = 0
    # Decode's DP controller, told once while no decode rank is registered.
    watcher: tuple[str, int] | None = None
    watcher_notified: bool = False
    next_watcher: tuple[str, int] | None = None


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
                # One readiness message per transfer and PP stage, sent before
                # that stage's Success; so none can trail the room's Success
                # and accidentally admit the next transfer using this room.
                state.ready_notified = True
                if state.released_prefix_len:
                    return state.endpoint, False, state.gen, state.released_prefix_len
                if state.gen:
                    return state.endpoint, False, state.gen
                return state.endpoint, False
        elif (
            state.watcher is not None
            and (state.ready or state.failed)
            and not state.watcher_notified
        ):
            state.watcher_notified = True
            return state.watcher, state.failed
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
            if state.concluded:
                # Decode heard Success, so this registers the room's next
                # request; it applies once this one is released.
                if state.next_endpoint is None:
                    state.next_endpoint = endpoint
                return None
            if state.endpoint is not None and state.endpoint != endpoint:
                # A room identifies one request, not a reusable allocation slot.
                # Reject another receiver without replacing the first endpoint.
                return endpoint, True
            state.endpoint = endpoint
            return self._notification(state)

    def watch(self, room: int, watcher: tuple[str, int]) -> BootstrapNotification:
        """Have the room tell decode's DP controller once it is ready or failed,
        unless a decode rank registered first; that rank then hears instead."""
        with self.lock:
            state = self._room(room)
            if state.concluded:
                if state.next_watcher is None:
                    state.next_watcher = watcher
                return None
            if state.endpoint is not None:
                # Bind now; the rank's own registration gets the room's answer.
                return watcher, state.failed
            state.watcher = watcher
            return self._notification(state)

    def complete(
        self, room: int, owner: object, released_prefix_len: int = 0
    ) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner or state.failed:
                return None
            state.ready = True
            state.released_prefix_len = released_prefix_len
            return self._notification(state)

    def conclude(self, room: int) -> bool:
        """Commit the room's transfer success before decode is told. False when
        a failure or cancellation won, which then owns decode's notification."""
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is None or state.failed:
                return False
            state.concluded = True
            return True

    def rebind(
        self, room: int, owner: object, gen: int
    ) -> tuple[bool, tuple[str, int] | None]:
        """Take the room's readiness back for a recompute of the same request
        (gen: the how-many-th time): the next ``complete`` notifies decode
        again, with gen. Returns whether the room took it, and decode's
        endpoint if it registered (to tell it the room is not ready). A failed
        room refuses. A concluded one (this stage sent KV that another stage's
        void made useless; decode holds no Success for the room) is reopened."""
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner or state.failed:
                return False, None
            state.concluded = False
            state.ready = False
            state.ready_notified = False
            state.gen = gen
            return True, state.endpoint

    def cancelled(self, room: int) -> bool:
        """Whether decode aborted the room or it failed."""
        with self.lock:
            state = self.rooms.get(room)
            return state is not None and state.failed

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
            return self._notification(state)

    def cancel(self, room: int) -> BootstrapNotification:
        """Record decode's ABORT; on a concluded room it cancels the room's
        next request, the only one decode can still abort."""
        with self.lock:
            state = self._room(room)
            state.failed = True
            if state.concluded or state.endpoint is not None:
                return None
            # No rank registered: a watching DP controller is the one to tell.
            return self._notification(state)

    def close(
        self, room: int, owner: object, *, success: bool = False
    ) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner:
                return None
            if not state.failed and (success or state.concluded):
                # The transfer worker already told decode. A registration of the
                # room's next request that arrived since starts that room.
                if state.next_endpoint is None and state.next_watcher is None:
                    del self.rooms[room]
                else:
                    self.rooms[room] = BootstrapRoom(
                        endpoint=state.next_endpoint,
                        expires_at=time.monotonic() + self.timeout,
                        watcher=state.next_watcher,
                    )
                return None
            state.owner = None
            state.concluded = False
            already_failed = state.failed
            state.failed = True
            state.expires_at = time.monotonic() + self.timeout
            # Retain a bounded tombstone: a late endpoint must not wait forever
            # or attach to a second request using the same bootstrap room.
            return None if already_failed else self._notification(state)
