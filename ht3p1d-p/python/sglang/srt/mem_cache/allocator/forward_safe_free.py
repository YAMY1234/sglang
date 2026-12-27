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
* SGLANG_PP_PD_RELEASE_OWN_SEND: a PP stage frees a request at the pass PP0 names it, which may come before this
  stage's own KV send of it ended (``taint_send``). Until that send ends every free is held behind it (it may
  read the request's ids, or tree nodes the release unlocked), counted as free like any held id; an allocation
  that takes such a group first waits on the host until that send ended. Never a stream wait: the transfer
  worker that ends the send waits for GPU work of its own (index copies, the DCP pack), which a stream wait on
  the worker could put behind itself. The host wait ends: every job of a named request was posted before its
  result, and the work those jobs need is already on the GPU, behind no host.
  State slots are exempt under SGLANG_PP_PD_RELEASE_STATE_AT_SEND (``FreeHold.sends``): the one slot a send reads is
  parked at the release and freed ``holding`` its own state send; no send reads another state slot.
* SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT: a stage frees a loaded request's KV pages at PP0's naming, before the
  PP-wide load verdict. If its own load failed, a late read may still write them (and the state slot freed later):
  those frees are held behind a ``LoadQuietWait`` (``ForwardClock.holding``) until the linker's quarantine says that
  load is quiet. Counted as free; an allocation that takes them first waits on the host (the mover ends a failed
  load's reads by itself).
* SGLANG_PP_PD_RELEASE_KV_AT_FORWARD: the KV pages go before the result, possibly before this stage posted the send
  that reads them (its forward not seen ended, its load not judged): held behind a ``PostWait``. An allocation that
  takes them first has the scheduler do what the result would (wait that forward, judge, flush), then waits the send.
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
        self.send_taints = []  # transfer waits of requests released while their send may still read
        self.scoped = ()  # inside ``holding``: waits every free made now is held behind too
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
        if type(event) is SendHold:
            return event.done(self)
        if seq <= self.passed:
            return True
        if event.query():
            self.passed = seq
            return True
        return False

    def taint_send(self, wait) -> None:
        """A request released while this stage's send of it may still read its ids (``wait``: ``ended()``
        and ``wait_host()``): every free until it ended is held behind it."""
        self.stats["send_taints"] += 1
        self.send_taints.append(wait)

    def _live_sends(self) -> tuple:
        if self.send_taints:
            self.send_taints = [w for w in self.send_taints if not w.ended()]
        return tuple(self.send_taints)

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
    def holding(self, *waits):
        """Frees made inside are held behind ``waits`` too (``ended()``, ``wait_host()``); None: no-op."""
        waits = tuple(w for w in waits if w is not None and not w.ended())
        if not waits:
            yield
            return
        prev, self.scoped = self.scoped, self.scoped + waits
        try:
            yield
        finally:
            self.scoped = prev

    @contextlib.contextmanager
    def evicting_tree(self):
        self.evicting += 1
        try:
            yield
        finally:
            self.evicting -= 1

    def tag(self, sends: bool = True):
        """What a free made now waits for: False = nothing (free it now), None = the forward being launched,
        else (seq, event); under a send taint (``sends``: these ids can be ones a send reads) (seq, SendHold)."""
        tag = self._tag()
        sends = (self._live_sends() if sends else ()) + self.scoped
        if not sends:
            return tag
        self.stats["send_held_frees"] += 1
        return (self.seq, SendHold(sends, tag))

    def _tag(self):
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


class SendHold:
    """The condition of a free held under send taints: those transfers ended, and the forward tag ``fwd`` the free
    would have had otherwise (False: none; None: the launch being built, set at ``launched``)."""

    __slots__ = ("sends", "fwd")

    def __init__(self, sends: tuple, fwd):
        self.sends, self.fwd = sends, fwd

    def done(self, clock: ForwardClock) -> bool:
        if self.fwd is None or (self.fwd and not clock.done(*self.fwd)):
            return False
        self.sends = tuple(w for w in self.sends if not w.ended())
        return not self.sends

    def wait(self, clock: ForwardClock) -> None:
        """Wait on the host until the transfers ended, then order the scheduler stream behind the forward."""
        for w in self.sends:
            if not w.ended():
                t0 = time.perf_counter()
                w.wait_host()
                kind = "load" if type(w) is LoadQuietWait else "kvf" if type(w) is PostWait else "send"
                clock.stats[kind + "_host_waits"] += 1
                clock.stats[kind + "_host_wait_us"] += int((time.perf_counter() - t0) * 1e6)
        self.sends = ()
        if self.fwd and self.fwd[0] > clock.waited:
            clock.stream.wait_event(self.fwd[1])
            clock.waited = self.fwd[0]
            clock.stats["stream_waits"] += 1


class LoadQuietWait:
    """A stage-local quarantine entry of a failed load (unified_radix_cache ``quarantine_local``): ended once
    the linker's quarantine reported it quiet (``reap`` pops the linker's ready head)."""

    __slots__ = ("quiet", "reap")

    def __init__(self, reap):
        self.quiet, self.reap = False, reap

    def ended(self) -> bool:
        if not self.quiet:
            self.reap()
        return self.quiet

    def wait_host(self) -> None:
        while not self.ended():
            time.sleep(0.0002)


class PostWait:
    """A send not posted yet when the pages it reads were freed: ``ended`` = posted (or dropped) and ended;
    ``wait_host`` posts it on the scheduler thread and waits for it (prefill.py ``_pp_kvf_drive``)."""

    __slots__ = ("ended", "wait_host")

    def __init__(self, ended, wait_host):
        self.ended, self.wait_host = ended, wait_host


def held_in_build(event) -> bool:
    """A held group whose forward is the launch being built: no event covers it yet."""
    return event is None or (type(event) is SendHold and event.fwd is None)


def send_unfinished(event) -> bool:
    """Taking a group held behind ``event`` now would wait on the host."""
    return type(event) is SendHold and not all(w.ended() for w in event.sends)


class FreeHold:
    """One allocator's held frees: groups [seq, event, ids, n]; ``give_back(*ids)`` frees ids at once."""

    def __init__(self, clock: ForwardClock, give_back, name: str):
        self.clock, self.give_back, self.name = clock, give_back, name
        self.groups = collections.deque()
        self.n = 0
        self.sends = True  # False: no released request's send reads these ids (``ForwardClock.tag``)
        clock.holds.append(self)

    def put(self, ids: tuple, clone: bool = False) -> bool:
        """Hold ``ids``; False when the caller frees them now."""
        tag = self.clock.tag(self.sends)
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
            elif type(g[1]) is SendHold and g[1].fwd is None:
                g[1].fwd = (seq, event)

    def poll(self) -> None:
        """Give back the groups whose forward ended (a query each, no wait)."""
        if self.groups:
            out = self._ready()
            if out:
                self.give_back(*out)

    def take(self, short: int, ready_only: bool = False) -> list:
        """At least ``short`` ids (as many as are held), ready groups first, then (unless ``ready_only``) the
        oldest (``sends`` False: those behind an unfinished send last); a group whose forward may still run is
        waited for on the scheduler stream, one behind a send on the host first (``SendHold.wait``)."""
        clock = self.clock
        if short <= 0 or not self.groups:
            return []
        out = self._ready()
        if ready_only:
            return out
        got = sum(t.numel() for t in out)
        groups = sorted(self.groups, key=lambda g: (not self.sends and send_unfinished(g[1]), g[0]))
        keep = collections.deque()
        for g in groups:
            if got >= short or held_in_build(g[1]):  # (freed inside the launch being built; no event covers it yet)
                keep.append(g)
                continue
            if type(g[1]) is SendHold:
                g[1].wait(clock)
            elif g[0] > clock.waited:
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
