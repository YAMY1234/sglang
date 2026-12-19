"""Mooncake sends that never wait for their decode.

A transfer worker submits a chunk's scatter writes and goes back for the next
chunk. One waiter thread per decode session drains that session's tickets in
submission order and concludes a chunk once all its writes are done, or at its
first failure. A dead decode therefore holds no worker, and only its own
waiter waits on it.
"""

from __future__ import annotations

import enum
import logging
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple

from sglang.srt.disaggregation.common.utils import PeerSliceBudget
from sglang.srt.disaggregation.mooncake.transport import (
    MooncakeHandle,
    MooncakeScatter,
    MooncakeTransport,
)
from sglang.srt.disaggregation.transport.base import Result, Status

logger = logging.getLogger(__name__)

# How often a waiter checks whether its decode failed or teardown began.
_DRAIN_SLICE_S = 0.01
# Arbitrary: a waiter with nothing in flight exits after this long.
_WAITER_IDLE_S = 5.0
# Tickets still undrained at teardown: dropping one waits for its DMA with the
# GIL held, so they stay referenced for the process lifetime.
UNDRAINED_AT_TEARDOWN: List[MooncakeHandle] = []


class SendContext(threading.local):
    # The group the writes of this worker's current chunk join; None when the
    # sends are synchronous.
    group: Optional[SendGroup] = None
    # Conclusions and waiters message decodes other than the one they wait
    # for, so those messages never block.
    nonblocking: bool = False


send_context = SendContext()


class LeasePool:
    """Send buffers lent to one chunk's writes at a time: a worker no longer
    waits for its writes, so a buffer follows the write, not the worker."""

    def __init__(self, items):
        self._idle = deque(items)

    def lease(self):
        """An idle buffer, or None: one may be lent to a dead decode until it
        is found dead, so nobody waits for one."""
        try:
            return self._idle.popleft()
        except IndexError:
            return None

    def give_back(self, item) -> None:
        self._idle.append(item)


class _WriteState(enum.Enum):
    PENDING = "pending"  # queued for its session's slice cap; holds nothing
    SUBMITTING = "submitting"  # holds its slices; the engine submit is under way
    POSTED = "posted"  # submitted, ticket not drained
    SETTLED = "settled"  # drained, or dropped before submission


class SendGroup:
    """The writes of one chunk. Concluded once, after it is sealed: when every
    write is done, or at its first failure."""

    __slots__ = (
        "room",
        "writes",
        "unsettled",
        "after_writes",
        "give_backs",
        "failure",
        "sealed",
        "concluded",
        "conclude",
    )

    def __init__(self, room: int):
        self.room = room
        self.writes: List[_Write] = []
        self.unsettled = 0
        # Run in order by the conclusion when every write is done.
        self.after_writes: List[Callable[[], object]] = []
        # Leases the conclusion returns, done or failed.
        self.give_backs: List[Callable[[], None]] = []
        self.failure: Optional[str] = None
        self.sealed = False
        self.concluded = False
        self.conclude: Optional[Callable[[SendGroup], None]] = None


class _Write:
    __slots__ = (
        "group",
        "session_id",
        "scatter",
        "slices",
        "give_back",
        "state",
        "handle",
        "queued_at",
    )

    def __init__(self, group, session_id, scatter, slices, give_back):
        self.group: SendGroup = group
        self.session_id: str = session_id
        self.scatter: MooncakeScatter = scatter
        self.slices: int = slices
        # Returned once the ticket drained: the engine may read it until then.
        self.give_back: Optional[Callable[[], None]] = give_back
        self.state = _WriteState.PENDING
        self.handle: Optional[MooncakeHandle] = None
        self.queued_at = 0.0


class _Session:
    __slots__ = (
        "session_id",
        "inflight",
        "submitting",
        "pending",
        "failed",
        "waiter",
        "wake",
    )

    def __init__(self, session_id: str, lock: threading.Lock):
        self.session_id = session_id
        # Posted writes in submission order; the waiter drains the oldest.
        self.inflight: Deque[_Write] = deque()
        self.submitting: Set[_Write] = set()
        # Writes over the slice cap, admitted in order as slices free up. Never
        # left without a write submitting or posted ahead of them.
        self.pending: Deque[_Write] = deque()
        # Why the session failed. Set under the sender lock in the step that
        # fails it, which also drops its pending writes.
        self.failed: Optional[str] = None
        self.waiter: Optional[threading.Thread] = None
        self.wake = threading.Condition(lock)


class _Effects:
    """What a step under the sender lock leaves to run after the lock is
    released, in field order."""

    __slots__ = ("give_backs", "failed_writes", "starts", "groups", "drained_rooms")

    def __init__(self):
        self.give_backs: List[Callable[[], None]] = []
        self.failed_writes: List[Tuple[str, str]] = []
        self.starts: List[Tuple[_Session, _Write]] = []
        self.groups: List[SendGroup] = []
        self.drained_rooms: List[int] = []


class TicketSender:
    """Submits writes without waiting; one waiter thread per decode session
    drains them and concludes their groups.

    Each write moves pending -> submitting -> posted -> settled under one lock.
    A failed group concludes at once; its writes past pending stay parked until
    they drain, and on_room_drained(room) runs when a room's last one does.
    Conclusions and callbacks run outside the lock.
    """

    def __init__(
        self,
        *,
        transport: MooncakeTransport,
        slice_budget: Optional[PeerSliceBudget],
        session_failed: Callable[[str], bool],
        on_write_failed: Callable[[str, str], None],
        on_room_drained: Callable[[int], None],
        init_waiter: Callable[[], None],
    ):
        self._transport = transport
        self._budget = slice_budget
        # Failures found outside the sender; a write that fails here also fails
        # its session here, before on_write_failed reports it.
        self._session_failed = session_failed
        self._on_write_failed = on_write_failed
        self._on_room_drained = on_room_drained
        self._init_waiter = init_waiter
        self._lock = threading.Lock()
        self._sessions: Dict[str, _Session] = {}
        # Per room, the writes of its concluded groups submitting or posted.
        self._parked: Dict[int, int] = {}
        self._closing = False

    def submit(
        self,
        group: SendGroup,
        session_id: str,
        scatter: MooncakeScatter,
        *,
        slices: int,
        give_back: Optional[Callable[[], None]] = None,
    ) -> None:
        write = _Write(group, session_id, scatter, slices, give_back)
        fx = _Effects()
        with self._lock:
            failure = self._failure(session_id, fx)
            if failure is not None and group.failure is None:
                group.failure = failure
            if self._closing or group.failure is not None:
                if give_back is not None:
                    fx.give_backs.append(give_back)
            else:
                session = self._sessions.get(session_id)
                if session is None:
                    session = self._sessions[session_id] = _Session(
                        session_id, self._lock
                    )
                group.writes.append(write)
                group.unsettled += 1
                if not session.pending and self._admit(session, write):
                    fx.starts.append((session, write))
                else:
                    write.queued_at = time.monotonic()
                    session.pending.append(write)
        self._apply(fx)

    def seal(self, group: SendGroup, conclude: Callable[[SendGroup], None]) -> None:
        """No more writes join `group`; conclude(group) runs once it concludes."""
        fx = _Effects()
        with self._lock:
            group.sealed = True
            group.conclude = conclude
            self._try_conclude(group, fx)
        self._apply(fx)

    def fail(self, group: SendGroup, reason: str) -> None:
        """Fail `group` before it is sealed: it concludes as failed at seal."""
        with self._lock:
            if group.failure is None:
                group.failure = reason

    def abandon(self, group: SendGroup, reason: str) -> None:
        """Fail `group` without a conclusion; its submitted writes stay parked."""
        fx = _Effects()
        with self._lock:
            if group.failure is None:
                group.failure = reason
            group.sealed = True
            self._try_conclude(group, fx)
        self._apply(fx)

    def revive(self, session_id: str) -> None:
        """The session answers again: later writes to it are sent."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                session.failed = None

    def has_parked(self, room: int) -> bool:
        with self._lock:
            return room in self._parked

    def has_undrained(self) -> bool:
        with self._lock:
            return any(s.inflight or s.submitting for s in self._sessions.values())

    def close(self, timeout_s: float) -> int:
        """Fail every group still sending and wait up to timeout_s for the
        waiters to drain their tickets and exit; keep the undrained tickets
        referenced and return their number. Later conclusions only return leases."""
        deadline = time.monotonic() + timeout_s
        fx = _Effects()
        with self._lock:
            self._closing = True
            for session in self._sessions.values():
                self._fail_groups(session, "Mooncake sender torn down", fx)
                session.wake.notify()
            waiters = [s.waiter for s in self._sessions.values() if s.waiter]
        self._apply(fx)
        # A waiter may still be concluding a room, which writes to a decode socket.
        for waiter in waiters:
            waiter.join(max(0.0, deadline - time.monotonic()))
        with self._lock:
            undrained = [w.handle for s in self._sessions.values() for w in s.inflight]
        UNDRAINED_AT_TEARDOWN.extend(undrained)
        return len(undrained)

    # ------------------------------------------------------------------
    # Caller holds self._lock.

    def _failure(self, session_id: str, fx: _Effects) -> Optional[str]:
        """Why the session failed, or None. A failure found outside the sender
        fails the session here too."""
        session = self._sessions.get(session_id)
        if session is not None and session.failed is not None:
            return session.failed
        if not self._session_failed(session_id):
            return None
        reason = f"decode session {session_id} failed"
        if session is not None:
            self._fail_session(session, reason, fx)
        return reason

    def _admit(self, session: _Session, write: _Write) -> bool:
        if self._budget is not None and not self._budget.try_acquire(
            write.session_id, write.slices
        ):
            return False
        write.state = _WriteState.SUBMITTING
        session.submitting.add(write)
        return True

    def _admit_pending(self, session: _Session, fx: _Effects) -> None:
        if self._closing or session.failed is not None:
            return
        while session.pending:
            write = session.pending[0]
            if write.group.failure is not None:
                session.pending.popleft()
                self._drop(write, fx)
                continue
            if not self._admit(session, write):
                break
            session.pending.popleft()
            if self._budget is not None:
                self._budget.note_wait(time.monotonic() - write.queued_at)
            fx.starts.append((session, write))

    def _drop(self, write: _Write, fx: _Effects) -> None:
        """Settle a write never submitted; the caller took it off pending."""
        write.state = _WriteState.SETTLED
        write.group.unsettled -= 1
        if write.give_back is not None:
            fx.give_backs.append(write.give_back)

    def _try_conclude(self, group: SendGroup, fx: _Effects) -> None:
        """Conclude `group` if it is due: drop its pending writes and park the
        ones submitting or posted, which may still land on the decode."""
        if group.concluded or not group.sealed:
            return
        if group.failure is None and group.unsettled:
            return
        group.concluded = True
        fx.groups.append(group)
        dropped_from = {}
        for write in group.writes:
            if write.state is _WriteState.PENDING:
                session = self._sessions[write.session_id]
                session.pending.remove(write)
                self._drop(write, fx)
                dropped_from[write.session_id] = session
            elif write.state is not _WriteState.SETTLED:
                self._parked[group.room] = self._parked.get(group.room, 0) + 1
        # A dropped head may have kept smaller writes behind it waiting.
        for session in dropped_from.values():
            self._admit_pending(session, fx)

    def _unpark(self, room: int) -> bool:
        """True when this was the room's last parked write."""
        count = self._parked.pop(room) - 1
        if count:
            self._parked[room] = count
        return not count

    def _fail_groups(self, session: _Session, reason: str, fx: _Effects) -> None:
        """Fail every group with a write to this session."""
        groups = {}
        for writes in (session.inflight, session.submitting, session.pending):
            for write in writes:
                groups[id(write.group)] = write.group
        # All failed first, so that no conclusion admits a write of another.
        for group in groups.values():
            if group.failure is None:
                group.failure = reason
        for group in groups.values():
            self._try_conclude(group, fx)

    def _fail_session(self, session: _Session, reason: str, fx: _Effects) -> None:
        """Fail the session, every group with a write to it, and drop its
        pending writes, in one step."""
        if session.failed is None:
            session.failed = reason
        self._fail_groups(session, reason, fx)
        # Left by groups not sealed yet, which conclude as failed at seal.
        while session.pending:
            self._drop(session.pending.popleft(), fx)

    def _spawn_waiter(self, session: _Session) -> None:
        session.waiter = threading.Thread(
            target=self._drain_loop,
            args=(session,),
            name=f"MooncakeTicketWaiter-{session.session_id}",
            daemon=True,
        )
        session.waiter.start()

    # ------------------------------------------------------------------

    def _apply(self, fx: _Effects) -> None:
        for give_back in fx.give_backs:
            _call_logged(give_back)
        for session_id, reason in fx.failed_writes:
            _call_logged(self._on_write_failed, session_id, reason)
        for session, write in fx.starts:
            self._start(session, write)
        for group in fx.groups:
            self._run_conclusion(group)
        for room in fx.drained_rooms:
            _call_logged(self._on_room_drained, room)

    def _start(self, session: _Session, write: _Write) -> None:
        try:
            handle = self._transport.submit(write.scatter)
        except Exception as exc:
            # A waiter submits queued writes too, and must not die on one.
            logger.exception("Submitting a Mooncake write raised")
            handle = MooncakeHandle(
                Result(Status.FAILED, reason=f"submit raised: {exc}")
            )
        with self._lock:
            write.handle = handle
            write.state = _WriteState.POSTED
            session.submitting.discard(write)
            session.inflight.append(write)
            if session.waiter is None:
                self._spawn_waiter(session)
            else:
                session.wake.notify()

    def _drain_loop(self, session: _Session) -> None:
        try:
            self._init_waiter()
            self._drain(session)
        except Exception:
            logger.exception(
                "Waiter of decode session %s raised; failing its sends",
                session.session_id,
            )
            fx = _Effects()
            with self._lock:
                self._fail_groups(
                    session, f"waiter of decode session {session.session_id} raised", fx
                )
            self._apply(fx)
            # Bounds the restarts if the error persists.
            time.sleep(_DRAIN_SLICE_S)
        finally:
            with self._lock:
                session.waiter = None
                if session.inflight:
                    self._spawn_waiter(session)
                elif (
                    not session.submitting
                    and not session.pending
                    and self._sessions.get(session.session_id) is session
                ):
                    del self._sessions[session.session_id]

    def _drain(self, session: _Session) -> None:
        while True:
            with self._lock:
                if not session.inflight:
                    session.wake.wait_for(
                        lambda: session.inflight or self._closing,
                        timeout=_WAITER_IDLE_S,
                    )
                if not session.inflight:
                    return
                write = session.inflight[0]
            # Outside the lock: drain() releases the GIL while it waits, and
            # this thread is the only one draining this session's tickets.
            result = self._transport.wait(write.handle, timeout_s=_DRAIN_SLICE_S)
            if result.status is Status.PENDING:
                fx = _Effects()
                with self._lock:
                    self._failure(session.session_id, fx)
                self._apply(fx)
            else:
                self._settle(session, write, result)

    def _settle(self, session: _Session, write: _Write, result: Result) -> None:
        failed = result.status is Status.FAILED
        reason = f"write to decode session {session.session_id} failed: {result.reason}"
        fx = _Effects()
        with self._lock:
            session.inflight.popleft()
            write.state = _WriteState.SETTLED
            if self._budget is not None:
                self._budget.release(write.session_id, write.slices)
            group = write.group
            if not group.concluded:
                group.unsettled -= 1
                if failed and group.failure is None:
                    group.failure = reason
                self._try_conclude(group, fx)
            elif self._unpark(group.room) and not self._closing:
                fx.drained_rooms.append(group.room)
            if failed:
                # A failed write fails its session, as a synchronous one does.
                self._fail_session(session, reason, fx)
                fx.failed_writes.append((session.session_id, reason))
            else:
                self._admit_pending(session, fx)
            if write.give_back is not None:
                fx.give_backs.append(write.give_back)
        self._apply(fx)

    def _run_conclusion(self, group: SendGroup) -> None:
        for give_back in group.give_backs:
            _call_logged(give_back)
        if group.conclude is None or self._closing:
            return
        nonblocking, send_context.nonblocking = send_context.nonblocking, True
        try:
            # A worker or waiter must outlive one room's conclusion.
            _call_logged(group.conclude, group)
        finally:
            send_context.nonblocking = nonblocking


def _call_logged(fn: Callable[..., object], *args) -> None:
    try:
        fn(*args)
    except Exception:
        logger.exception("%s raised in the Mooncake ticket sender", fn)
