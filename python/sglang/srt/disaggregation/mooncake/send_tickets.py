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
from typing import Callable, Deque, Dict, List, Optional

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
    QUEUED = "queued"  # waiting for its session's slice cap
    SUBMITTING = "submitting"  # admitted; the engine submit is under way
    INFLIGHT = "inflight"  # submitted, ticket not drained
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
        self.state = _WriteState.QUEUED
        self.handle: Optional[MooncakeHandle] = None
        self.queued_at = 0.0


class _Session:
    __slots__ = ("session_id", "inflight", "pending", "submitting", "waiter", "wake")

    def __init__(self, session_id: str, lock: threading.Lock):
        self.session_id = session_id
        # Submitted writes in submission order; the waiter drains the oldest.
        self.inflight: Deque[_Write] = deque()
        # Writes over the slice cap, submitted in order as slices free up.
        self.pending: Deque[_Write] = deque()
        self.submitting = 0
        self.waiter: Optional[threading.Thread] = None
        self.wake = threading.Condition(lock)


class TicketSender:
    """Submits writes without waiting; one waiter thread per decode session
    drains them and concludes their groups.

    A failed group concludes at once; its writes still undrained are parked
    until their tickets drain, and on_room_drained(room) runs when a room's
    last one does. Conclusions run outside the lock, on the worker that seals a
    group or on the waiter that settles its last write.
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
        self._session_failed = session_failed
        self._on_write_failed = on_write_failed
        self._on_room_drained = on_room_drained
        self._init_waiter = init_waiter
        self._lock = threading.Lock()
        self._sessions: Dict[str, _Session] = {}
        # Per room, the writes of its concluded groups not yet drained.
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
        with self._lock:
            session = self._session(session_id)
            if self._closing or group.failure is not None:
                admitted = None
            elif self._session_failed(session_id):
                group.failure = f"decode session {session_id} failed"
                admitted = None
            else:
                group.writes.append(write)
                group.unsettled += 1
                admitted = not session.pending and self._admit(session, write)
                if not admitted:
                    write.queued_at = time.monotonic()
                    session.pending.append(write)
        if admitted is None:
            if give_back is not None:
                give_back()
        elif admitted:
            self._start(session, write)

    def seal(self, group: SendGroup, conclude: Callable[[SendGroup], None]) -> None:
        """No more writes join `group`; conclude(group) runs once it concludes."""
        with self._lock:
            group.sealed = True
            group.conclude = conclude
            ready = self._try_conclude(group)
        if ready:
            self._run_conclusion(group)

    def fail(self, group: SendGroup, reason: str) -> None:
        """Fail `group` before it is sealed: it concludes as failed at seal."""
        with self._lock:
            if group.failure is None:
                group.failure = reason

    def abandon(self, group: SendGroup, reason: str) -> None:
        """Fail `group` without a conclusion; its submitted writes stay parked."""
        with self._lock:
            if group.failure is None:
                group.failure = reason
            group.sealed = True
            ready = self._try_conclude(group)
        if ready:
            self._run_conclusion(group)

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
        due: List[SendGroup] = []
        with self._lock:
            self._closing = True
            for session in self._sessions.values():
                due += self._fail_session(session, "Mooncake sender torn down")
                session.wake.notify()
            waiters = [s.waiter for s in self._sessions.values() if s.waiter]
        for group in due:
            self._run_conclusion(group)
        # A waiter may still be concluding a room, which writes to a decode socket.
        for waiter in waiters:
            waiter.join(max(0.0, deadline - time.monotonic()))
        with self._lock:
            undrained = [w.handle for s in self._sessions.values() for w in s.inflight]
        UNDRAINED_AT_TEARDOWN.extend(undrained)
        return len(undrained)

    # ------------------------------------------------------------------
    # Caller holds self._lock.

    def _session(self, session_id: str) -> _Session:
        session = self._sessions.get(session_id)
        if session is None:
            session = self._sessions[session_id] = _Session(session_id, self._lock)
        return session

    def _admit(self, session: _Session, write: _Write) -> bool:
        if self._budget is not None and not self._budget.try_acquire(
            write.session_id, write.slices
        ):
            return False
        write.state = _WriteState.SUBMITTING
        session.submitting += 1
        return True

    def _admit_pending(self, session: _Session) -> List[_Write]:
        started = []
        while session.pending:
            write = session.pending[0]
            if write.group.failure is not None:
                session.pending.popleft()
                self._drop(write)
                continue
            if not self._admit(session, write):
                break
            session.pending.popleft()
            if self._budget is not None:
                self._budget.note_wait(time.monotonic() - write.queued_at)
            started.append(write)
        return started

    def _drop(self, write: _Write) -> None:
        write.state = _WriteState.SETTLED
        write.group.unsettled -= 1
        if write.give_back is not None:
            write.group.give_backs.append(write.give_back)

    def _try_conclude(self, group: SendGroup) -> bool:
        """Mark `group` concluded if it is due, parking its undrained writes."""
        if group.concluded or not group.sealed:
            return False
        if group.failure is None and group.unsettled:
            return False
        group.concluded = True
        for write in group.writes:
            if write.state is _WriteState.QUEUED:
                self._sessions[write.session_id].pending.remove(write)
                self._drop(write)
            elif write.state is _WriteState.INFLIGHT:
                self._park(group.room)
        return True

    def _park(self, room: int) -> None:
        self._parked[room] = self._parked.get(room, 0) + 1

    def _unpark(self, room: int) -> bool:
        """True when this was the room's last parked write."""
        count = self._parked.pop(room) - 1
        if count:
            self._parked[room] = count
        return not count

    def _fail_session(self, session: _Session, reason: str) -> List[SendGroup]:
        """Fail every group with a write to this session; return those now due."""
        groups = {id(w.group): w.group for w in session.inflight}
        for write in session.pending:
            groups[id(write.group)] = write.group
        for group in groups.values():
            if group.failure is None:
                group.failure = reason
        return [g for g in groups.values() if self._try_conclude(g)]

    # ------------------------------------------------------------------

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
            write.state = _WriteState.INFLIGHT
            session.submitting -= 1
            session.inflight.append(write)
            if write.group.concluded:
                self._park(write.group.room)
            if session.waiter is None:
                session.waiter = threading.Thread(
                    target=self._drain_loop,
                    args=(session,),
                    name=f"MooncakeTicketWaiter-{session.session_id}",
                    daemon=True,
                )
                session.waiter.start()
            else:
                session.wake.notify()

    def _drain_loop(self, session: _Session) -> None:
        self._init_waiter()
        while True:
            with self._lock:
                if not session.inflight:
                    session.wake.wait_for(
                        lambda: session.inflight or self._closing,
                        timeout=_WAITER_IDLE_S,
                    )
                if not session.inflight:
                    session.waiter = None
                    return
                write = session.inflight[0]
            # Outside the lock: drain() releases the GIL while it waits, and
            # this thread is the only one draining this session's tickets.
            result = self._transport.wait(write.handle, timeout_s=_DRAIN_SLICE_S)
            if result.status is Status.PENDING:
                if self._closing or self._session_failed(session.session_id):
                    self._on_session_dead(session)
                continue
            self._settle(session, write, result)

    def _on_session_dead(self, session: _Session) -> None:
        reason = (
            "Mooncake sender torn down"
            if self._closing
            else f"decode session {session.session_id} failed"
        )
        with self._lock:
            due = self._fail_session(session, reason)
        for group in due:
            self._run_conclusion(group)

    def _settle(self, session: _Session, write: _Write, result: Result) -> None:
        failed = result.status is Status.FAILED
        reason = f"write to decode session {session.session_id} failed: {result.reason}"
        started: List[_Write] = []
        due: List[SendGroup] = []
        with self._lock:
            session.inflight.popleft()
            write.state = _WriteState.SETTLED
            if self._budget is not None:
                self._budget.release(write.session_id, write.slices)
            group = write.group
            room_drained = group.concluded and self._unpark(group.room)
            if not group.concluded:
                group.unsettled -= 1
                if failed and group.failure is None:
                    group.failure = reason
                if self._try_conclude(group):
                    due.append(group)
            if failed:
                # A failed write fails its session, as a synchronous one does.
                due += self._fail_session(session, reason)
            elif not self._closing:
                started = self._admit_pending(session)
        if write.give_back is not None:
            write.give_back()
        if failed:
            self._on_write_failed(session.session_id, reason)
        for queued in started:
            self._start(session, queued)
        for g in due:
            self._run_conclusion(g)
        if room_drained and not self._closing:
            self._on_room_drained(group.room)

    def _run_conclusion(self, group: SendGroup) -> None:
        for give_back in group.give_backs:
            give_back()
        if group.conclude is None or self._closing:
            return
        nonblocking, send_context.nonblocking = send_context.nonblocking, True
        try:
            group.conclude(group)
        except Exception:
            # A worker or waiter must outlive one room's conclusion.
            logger.exception("Concluding the sends of room %s raised", group.room)
        finally:
            send_context.nonblocking = nonblocking
