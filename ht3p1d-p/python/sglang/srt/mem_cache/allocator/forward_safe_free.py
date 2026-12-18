"""Forward-safe frees: the allocation rule an external linker that writes freshly allocated slots off the GPU
stream needs, in place of a fence on every launched forward.

Atrium's P-side loads are NIC writes into the slots SGLang allocates at pick. They are not ordered with the forward
stream, so a slot may be handed to one only once no launched forward still reads or writes it. The allocators keep
that rule (armed only when the linker asks, ``arm_forward_safe_frees``):

* A free is held, tagged with the done event of the last forward that may touch the ids, and goes back once that
  event has fired (``Event.query``; nothing waits on the host). Inside ``ForwardClock.request`` (a request's
  release or checkpoint) the tag is that request's latest forward: a released request's forward ended long ago, so
  its frees go straight back. Elsewhere the tag is the latest launched forward.
* Tree evictions free unlocked nodes only. A request unlocks at its release, after its KV send ended and so after
  its last forward, so evictions are not held, unless a request was released with its forward still running: that
  taints the tree until that forward ends, and everything freed meanwhile is held.
* Held ids count as free: eviction and admission decide exactly as unarmed (every PP stage alike). An allocation
  short of ready ids takes held groups back, ready ones first; a group whose forward may still run is ordered on
  the scheduler stream behind its event. The page-id copy a load waits for runs on that stream after the
  allocation, so its reads are posted after that forward: a stream wait, never a host wait.
"""

from __future__ import annotations

import collections
import contextlib
import logging
import os
import time

logger = logging.getLogger(__name__)

_LOG_EVERY_S = 60.0


class ForwardClock:
    """The launched forwards' done events and the free context. Scheduler thread only."""

    def __init__(self, stream):
        self.stream = stream  # allocations and the linker's page-id copies run on it
        self.seq = 0  # latest launched forward (1, 2, ...)
        self.event = None  # its done event, on the forward stream
        self.building = False  # a forward is being launched: frees now get its event at ``launched``
        self.passed = 0  # latest forward known to have ended
        self.waited = 0  # latest forward whose event ``stream`` already waits on
        self.req = None  # inside ``request``: (seq, event) of that request's latest forward
        self.evicting = 0
        self.taint = None  # (seq, event): a request released while this forward may still run
        self.holds = []
        self.stats = collections.Counter()
        self.log_at = time.monotonic()

    # ---- the PP loop ----
    def begin_launch(self) -> None:
        self.building = True

    def launched(self, reqs, event) -> None:
        """After forward ``seq + 1`` was enqueued; ``event`` is recorded on the forward stream behind it."""
        self.seq += 1
        self.event, self.building = event, False
        fwd = (self.seq, event)
        for req in reqs:
            req.fsf_forward = fwd
        for hold in self.holds:
            hold.launched(self.seq, event)
            hold.poll()
        now = time.monotonic()
        if now - self.log_at >= _LOG_EVERY_S:
            self.log_at = now
            held = {h.name: h.n for h in self.holds}
            logger.info("forward-safe frees (cumulative): %s held=%s", dict(self.stats), held)

    # ---- free context ----
    def done(self, seq: int, event) -> bool:
        if seq <= self.passed:
            return True
        if event.query():
            self.passed = seq
            return True
        return False

    def tainted(self) -> bool:
        if self.taint is not None and self.done(*self.taint):
            self.taint = None
        return self.taint is not None

    @contextlib.contextmanager
    def request(self, fwd, release: bool = False):
        """Frees of the request whose latest forward is ``fwd``; ``release``: it unlocks its tree nodes too."""
        if release and not self.done(*fwd):
            self.stats["taints"] += 1
            if self.taint is None or fwd[0] > self.taint[0]:
                self.taint = fwd
        prev, self.req = self.req, fwd
        try:
            yield
        finally:
            self.req = prev

    @contextlib.contextmanager
    def evicting_tree(self):
        self.evicting += 1
        try:
            yield
        finally:
            self.evicting -= 1

    def tag(self):
        """What a free made now waits for: False = nothing (free it now), None = the forward being launched,
        else (seq, event)."""
        if self.tainted():
            self.stats["tainted_frees"] += 1
        elif self.evicting:
            return False
        elif self.req is not None:
            if self.done(*self.req):
                return False
            return self.req
        if self.building:
            return None
        if self.event is None:
            return False  # no forward launched yet
        return (self.seq, self.event)


class FreeHold:
    """One allocator's held frees: groups [seq, event, ids, n]; ``give_back(*ids)`` frees ids at once."""

    def __init__(self, clock: ForwardClock, give_back, name: str):
        self.clock, self.give_back, self.name = clock, give_back, name
        self.groups = collections.deque()
        self.n = 0
        clock.holds.append(self)

    def put(self, ids: tuple, clone: bool = False) -> bool:
        """Hold ``ids``; False when the caller frees them now."""
        tag = self.clock.tag()
        if tag is False:
            return False
        if clone:  # (callers may pass views of rows they rewrite)
            ids = tuple(t.clone() for t in ids)
        n = sum(t.numel() for t in ids)
        seq, event = (0, None) if tag is None else tag
        self.groups.append([seq, event, ids, n])
        self.n += n
        self.clock.stats[self.name + "_held"] += n
        return True

    def launched(self, seq: int, event) -> None:
        for g in self.groups:
            if g[1] is None:
                g[0], g[1] = seq, event

    def poll(self) -> None:
        """Give back the groups whose forward ended (a query each, no wait)."""
        if self.groups:
            out = self._ready()
            if out:
                self.give_back(*out)

    def take(self, short: int, ready_only: bool = False) -> list:
        """At least ``short`` ids (as many as are held), ready groups first, then (unless ``ready_only``) the
        oldest; a group whose forward may still run is waited for on the scheduler stream."""
        clock = self.clock
        if short <= 0 or not self.groups:
            return []
        out = self._ready()
        if ready_only:
            return out
        got = sum(t.numel() for t in out)
        groups = sorted(self.groups, key=lambda g: g[0])
        keep = collections.deque()
        for g in groups:
            if got >= short or g[1] is None:  # (None: freed inside the launch being built; no event covers it yet)
                keep.append(g)
                continue
            if g[0] > clock.waited:
                clock.stream.wait_event(g[1])
                clock.waited = g[0]
                clock.stats["stream_waits"] += 1
            out.extend(g[2])
            self.n -= g[3]
            got += g[3]
            clock.stats[self.name + "_early"] += g[3]
        self.groups = keep
        return out

    def _ready(self) -> list:
        out, keep = [], collections.deque()
        for g in self.groups:
            if g[1] is not None and self.clock.done(g[0], g[1]):
                out.extend(g[2])
                self.n -= g[3]
                self.clock.stats[self.name + "_ready"] += g[3]
            else:
                keep.append(g)
        self.groups = keep
        return out

    def clear(self) -> None:
        self.groups.clear()
        self.n = 0


def arm_forward_safe_frees(sched):
    """Arm when the scheduler's external linker asks (``wants_forward_safe_frees``); the clock, or None."""
    if not sched.enable_unified_cache_external_linker:
        return None
    cache_linker = sched.tree_cache.linker.cache_linker
    if not getattr(cache_linker, "wants_forward_safe_frees", False):
        return None
    if os.environ.get("SGLANG_FORWARD_SAFE_FREES", "1") != "1":
        logger.info("forward-safe frees: off (SGLANG_FORWARD_SAFE_FREES); the linker keeps its fence")
        return None
    from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

    alloc = sched.tree_cache.token_to_kv_pool_allocator
    mamba = getattr(sched.req_to_token_pool, "mamba_allocator", None)
    if type(alloc) is not PagedTokenToKVPoolAllocator or (
        mamba is not None and type(mamba) is not MambaSlotAllocator
    ):
        logger.warning(
            "forward-safe frees: not armed (allocators %s / %s); the linker keeps its fence",
            type(alloc).__name__,
            type(mamba).__name__,
        )
        return None
    clock = ForwardClock(sched.schedule_stream)
    alloc.hold = FreeHold(clock, alloc._release_now, "kv_pages")
    if mamba is not None:
        mamba.hold = FreeHold(clock, mamba._free_now, "mamba_slots")
    sched.tree_cache.forward_clock = clock
    cache_linker.engine_frees_forward_safe()
    logger.info(
        "forward-safe frees: armed (kv pages%s); the linker's loads need no fence",
        " + mamba slots" if mamba is not None else "",
    )
    return clock
