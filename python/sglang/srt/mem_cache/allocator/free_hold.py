"""Freed ids held until the forwards that may still touch them end (SGLANG_PP_F2_CTL_FILE).

An external linker that posts reads into freshly allocated slots without waiting
for the forwards already launched (ATRIUM_SGL_LOAD_FENCE off) is safe only if no
slot freed while a launched forward may still read or write it is handed out
before that forward ends. The allocators route their frees here while armed.
"""

from __future__ import annotations

from collections import deque


class FreeHold:
    """Ids freed while armed, tagged with the latest launched forward (``fwd``) and
    its done event; a free made while a forward is being launched gets that one.
    Callers count held ids as free, so admission and eviction see what they see
    unarmed; a shortage takes groups back oldest first. Scheduler thread only."""

    # Launches after which a group goes back at any shortage, not only to cover one.
    MIN_AGE = 2

    def __init__(self):
        self.armed = False
        # SGLANG_PP_F2_UAF_CHECK: called with every free, armed or not.
        self.watch = None
        self.on = False  # armed or watched: the allocators call put()
        # The stream later allocations and the linker's page-id copies run on: a
        # group taken back before its event fired is waited for there.
        self.stream = None
        self.groups = deque()  # [fwd, event, ids tuple, count]
        self.n = 0
        self.launch = 0  # latest launched forward
        self.event = None
        self.building = 0  # forward being launched, 0 outside a launch
        self.passed = 0  # latest forward known to have ended
        self.waited = 0  # latest forward whose event self.stream already waits on
        self.returned = self.urgent = self.urgent_wait = 0

    def set(self, armed=None, watch=False) -> None:
        if armed is not None:
            self.armed = armed
        if watch is not False:
            self.watch = watch
        self.on = self.armed or self.watch is not None

    def tag(self) -> int:
        return self.building or self.launch

    def put(self, ids: tuple, clone: bool = False) -> bool:
        """Hold ``ids``; False when the caller must free them now."""
        if self.watch is not None:
            self.watch(self, ids)
        if not self.armed or not self.tag():
            return False
        if clone:
            ids = tuple(t.clone() for t in ids)
        n = sum(t.numel() for t in ids)
        self.groups.append(
            [self.tag(), None if self.building else self.event, ids, n]
        )
        self.n += n
        return True

    def begin_launch(self, fwd: int) -> None:
        self.building = fwd

    def end_launch(self, event, fwd: int) -> None:
        self.launch, self.event, self.building = fwd, event, 0
        for g in reversed(self.groups):
            if g[1] is not None:
                break
            g[1] = event

    def take(self, short: int) -> list:
        """Groups old enough, then younger ones until ``short`` ids are covered."""
        out = []
        while self.groups:
            g = self.groups[0]
            if g[1] is None:
                break  # freed inside the launch being built: no event covers it yet
            if self.launch - g[0] < self.MIN_AGE:
                if short <= 0:
                    break
                self.urgent += 1
            if g[0] > self.passed and g[0] > self.waited:
                if g[1].query():
                    self.passed = g[0]
                else:
                    self.stream.wait_event(g[1])
                    self.waited = g[0]
                    self.urgent_wait += 1
            self.groups.popleft()
            out.extend(g[2])
            self.n -= g[3]
            short -= g[3]
            self.returned += 1
        return out

    def drain(self) -> list:
        """Every held id, with no wait: for the fenced state only."""
        out = [t for g in self.groups for t in g[2]]
        self.returned += len(self.groups)
        self.clear()
        return out

    def clear(self) -> None:
        self.groups.clear()
        self.n = 0
