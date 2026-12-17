"""D-B v0.6-H move protocol core (pdep PDEP180.7; v0.2 PDEP180.8: source-side refusal at add_move, poll(); v0.3: the destination free is table-decided; 11-30 PST, Claude Code; VR200 internal; design lanes/pdep/DESIGN_DB_V06H_1130.md).

Pure state machine, no torch: one Engine per rank (DP group g, attention-TP index i). Rank (s, i) sends to rank (d, i), as in v0.5.

Rule H1: no GPU work queue holds an op that waits for another GPU. The transport launches gathers (source, into its own staging
half) and scatters (destination, remote reads of the source's half) that complete on their own; cross-GPU order comes only from
host-observed completion (Transport.done) published in this rank's table columns and read back from the next gathered table.

Columns of a rank (width 4 + 4 D): OUT_MID, OUT_N, OUT_READY, OUT_ABORT (its current outgoing move), then for every source group
s: IN_MID, IN_CONS, IN_DONE, IN_ABORT (its current incoming move from s). Move ids are >= 1 and unique; 0 = none.

Per step, every rank, in this order: decide(table) -> apply() -> add_move() for the step's plan -> advance(table) -> columns().
decide() reads only the gathered table and the plan, so every rank of the worker reaches the same commits and aborts on the same
step: the destination group admits together, the source group releases (commit) or keeps (abort) together, and after an abort the
destination group frees together, at the first table where every destination rank shows IN_ABORT (each publishes it only after its
own scatters for the move completed). Every allocator change a move makes is thus decided from the table, so the attention-TP ranks
of a DP group never see different free memory on a step (their schedulers must stay identical).
"""
from __future__ import annotations

import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

OUT_MID, OUT_N, OUT_READY, OUT_ABORT = 0, 1, 2, 3
IN_MID, IN_CONS, IN_DONE, IN_ABORT = 0, 1, 2, 3
HALVES = 2


def width(num_groups: int) -> int:
    return 4 + 4 * num_groups


def in_col(s: int, k: int) -> int:
    return 4 + 4 * s + k


@dataclass(frozen=True)
class MoveSpec:
    mid: int
    src: int  # DP group
    dst: int


@dataclass
class _Out:
    spec: MoveSpec
    n: int
    launched: int = 0
    handles: List[Any] = field(default_factory=list)
    ready: int = 0  # prefix of chunks whose gather the host saw complete
    aborting: bool = False
    ended: bool = False  # commit or abort decided from the table
    last_progress: float = 0.0


@dataclass
class _In:
    spec: MoveSpec
    n: int
    refused: bool = False
    launched: int = 0
    handles: List[Any] = field(default_factory=list)
    consumed: int = 0  # prefix of chunks whose scatter the host saw complete
    aborting: bool = False
    abort_published: bool = False
    committed: bool = False
    freed: bool = False
    last_progress: float = 0.0


class Engine:
    """transport: gather(mid, c, half) -> handle; scatter(mid, c, src_group, half) -> handle; done(handle) -> bool.
    The transport runs all gathers of a rank on one side stream and all its scatters on one side stream, so each kind completes in
    launch order (ready / consumed are prefixes)."""

    WINDOW = HALVES  # chunks of the current move that may be gathered but not yet consumed (one a half)

    def __init__(self, num_groups: int, tp: int, g: int, i: int, transport, timeout_s: float = 60.0,
                 clock: Callable[[], float] = time.monotonic, timeout_out_s: Optional[float] = None):
        self.D, self.T, self.g, self.i = num_groups, tp, g, i
        self.tr, self.timeout_s, self.clock = transport, timeout_s, clock
        self.timeout_out_s = timeout_s if timeout_out_s is None else timeout_out_s  # source side; tests split the two
        self.active: "OrderedDict[int, MoveSpec]" = OrderedDict()  # every planned, undecided move of the worker
        self.fifo: deque = deque()  # this rank's outgoing moves after the current one
        self.out: Optional[_Out] = None
        self.inq: Dict[int, deque] = {}  # source group -> its incoming moves in plan order; the head is the published one
        self.events: List[Tuple[str, int]] = []  # local actions for the glue: admit / release / keep / free
        self.out_stuck: Any = None  # a gather of ours outstanding past the timeout: our gather stream is stuck
        self.draining: "OrderedDict[int, MoveSpec]" = OrderedDict()  # aborted moves whose destination group has not all drained
        self._frees: List[MoveSpec] = []  # decided by decide(), applied by apply()

    # ---- plan -------------------------------------------------------------------------------------------------------------
    def add_move(self, spec: MoveSpec, n: Optional[int] = None, accepted: bool = True) -> None:
        """Every rank calls this for every planned move, in plan order. n: chunk count of this rank's pair (source or destination
        rank only). accepted: this end's verdict from the plan-time exchange (destination: it could not take the request; source:
        the request was gone or its destination refused). False = this end never launches for the move and publishes ABORT."""
        assert spec.mid > 0 and spec.mid not in self.active and spec.src != spec.dst
        self.active[spec.mid] = spec
        now = self.clock()
        if spec.src == self.g:
            assert n is not None and n >= 1
            self.fifo.append(_Out(spec, n, aborting=not accepted, last_progress=now))
            if self.out is None:
                self._next_out()
        elif spec.dst == self.g:
            assert n is not None and n >= 1
            m = _In(spec, n, refused=not accepted, last_progress=now)
            if m.refused:
                m.aborting = True
            self.inq.setdefault(spec.src, deque()).append(m)

    def _next_out(self) -> None:
        self.out = self.fifo.popleft() if self.fifo else None
        if self.out is not None:
            self.out.last_progress = self.clock()

    # ---- decisions (identical on every rank) ------------------------------------------------------------------------------
    def decide(self, table) -> Tuple[List[MoveSpec], List[MoveSpec]]:
        commits, aborts = [], []
        for mid, sp in list(self.active.items()):
            s, d = sp.src, sp.dst
            aborted = any(table[s][j][OUT_MID] == mid and table[s][j][OUT_ABORT] for j in range(self.T)) or any(
                table[d][j][in_col(s, IN_MID)] == mid and table[d][j][in_col(s, IN_ABORT)] for j in range(self.T))
            if aborted:
                aborts.append(sp)
            elif all(table[d][j][in_col(s, IN_MID)] == mid and table[d][j][in_col(s, IN_DONE)] for j in range(self.T)):
                commits.append(sp)
        for sp in commits + aborts:
            del self.active[sp.mid]
        for sp in aborts:
            self.draining[sp.mid] = sp
        self._frees = []
        for mid, sp in list(self.draining.items()):
            s, d = sp.src, sp.dst
            if all(table[d][j][in_col(s, IN_MID)] == mid and table[d][j][in_col(s, IN_ABORT)] for j in range(self.T)):
                self._frees.append(sp)
                del self.draining[mid]
        return commits, aborts

    def apply(self, commits: Sequence[MoveSpec], aborts: Sequence[MoveSpec]) -> None:
        for sp in commits:
            if sp.dst == self.g:
                m = self.inq[sp.src][0]
                assert m.spec.mid == sp.mid and m.consumed == m.n, "commit before this rank consumed every chunk"
                m.committed = True
                self.events.append(("admit", sp.mid))
            elif sp.src == self.g:
                assert self.out is not None and self.out.spec.mid == sp.mid
                self.out.ended = True
                self.events.append(("release", sp.mid))
                self._next_out()
        for sp in aborts:
            if sp.dst == self.g:
                m = next(x for x in self.inq[sp.src] if x.spec.mid == sp.mid)
                assert not m.committed
                m.aborting = True  # advance() publishes IN_ABORT and frees once every launched scatter is done
            elif sp.src == self.g:
                self.events.append(("keep", sp.mid))  # the request stays on the source
                if self.out is not None and self.out.spec.mid == sp.mid:
                    # Move on at once. The destination may still be reading our halves for this move, and our next gathers may
                    # overwrite them: that can only spoil the aborted move's own pages, which the destination frees after its
                    # reads complete and never admits.
                    self.out.ended = True
                    self._next_out()
                else:  # still queued here (a destination refused it early): nothing was gathered for it
                    queued = [o for o in self.fifo if o.spec.mid == sp.mid]
                    assert len(queued) == 1, "abort of a move this source neither runs nor queues"
                    self.fifo.remove(queued[0])
        for sp in self._frees:  # every destination rank has drained: the group frees on this step
            if sp.dst == self.g:
                m = next(x for x in self.inq[sp.src] if x.spec.mid == sp.mid)
                assert m.abort_published and m.consumed == m.launched and not m.committed
                m.freed = True
                self.events.append(("free", sp.mid))
        self._frees = []

    # ---- transport progress -----------------------------------------------------------------------------------------------
    def advance(self, table) -> None:
        now = self.clock()
        self._advance_out(table, now)
        for s, q in self.inq.items():
            if (q[0].committed or q[0].freed) and q[0].spec.mid not in self.active and len(q) > 1:
                q.popleft()
                q[0].last_progress = now
            self._advance_in(table, s, q[0], now)

    def _advance_out(self, table, now: float) -> None:
        o = self.out
        if o is None:
            return
        while o.ready < o.launched and self.tr.done(o.handles[o.ready]):
            o.ready += 1
            o.last_progress = now
        if self.out_stuck is not None and self.tr.done(self.out_stuck):
            self.out_stuck = None
        if self.out_stuck is not None:
            o.aborting = True  # fail closed: a new gather would queue behind the stuck one
            return
        d, mid = o.spec.dst, o.spec.mid
        row = table[d][self.i]
        cons = row[in_col(self.g, IN_CONS)] if row[in_col(self.g, IN_MID)] == mid else 0
        while not o.aborting and o.launched < o.n and o.launched < cons + self.WINDOW:
            c = o.launched
            o.handles.append(self.tr.gather(mid, c, c % HALVES))
            o.launched += 1
            o.last_progress = now
        if not o.aborting and now - o.last_progress > self.timeout_out_s:
            o.aborting = True  # fail closed: OUT_ABORT; the request stays here
        if o.ready < o.launched and now - o.last_progress > self.timeout_s:
            self.out_stuck = o.handles[o.ready]
            o.aborting = True

    def _advance_in(self, table, s: int, m: _In, now: float) -> None:
        if m.committed or m.abort_published:
            return
        mid = m.spec.mid
        row = table[s][self.i]
        while m.consumed < m.launched and self.tr.done(m.handles[m.consumed]):
            m.consumed += 1
            m.last_progress = now
        if row[OUT_MID] != mid:
            m.last_progress = now  # the source has not reached this move yet: not a stall of ours
        if not m.aborting and row[OUT_MID] == mid:
            if row[OUT_N] != m.n:
                m.aborting = True  # the two ends disagree on the chunk count: never admit
            else:
                while m.launched < min(row[OUT_READY], m.n):
                    c = m.launched
                    m.handles.append(self.tr.scatter(mid, c, s, c % HALVES))
                    m.launched += 1
                    m.last_progress = now
        if not m.aborting and m.consumed < m.n and now - m.last_progress > self.timeout_s:
            m.aborting = True
        if m.aborting and m.consumed == m.launched:
            m.abort_published = True  # IN_ABORT: no scatter of ours writes these pages any more; the table decides the free

    def poll(self) -> None:
        """Refresh the ready / consumed prefixes from completed work only (no launch, no timeout, no event). The glue calls it right
        before it publishes columns, so a chunk that completed since advance() is published one step earlier."""
        o = self.out
        if o is not None:
            while o.ready < o.launched and self.tr.done(o.handles[o.ready]):
                o.ready += 1
        for q in self.inq.values():
            m = q[0]
            if not m.committed and not m.abort_published:
                while m.consumed < m.launched and self.tr.done(m.handles[m.consumed]):
                    m.consumed += 1

    # ---- publish ----------------------------------------------------------------------------------------------------------
    def columns(self) -> List[int]:
        row = [0] * width(self.D)
        o = self.out
        if o is not None:
            row[OUT_MID], row[OUT_N], row[OUT_READY], row[OUT_ABORT] = o.spec.mid, o.n, o.ready, int(o.aborting)
        for s, q in self.inq.items():
            m = q[0]
            row[in_col(s, IN_MID)] = m.spec.mid
            row[in_col(s, IN_CONS)] = m.consumed
            row[in_col(s, IN_DONE)] = int(m.consumed == m.n and not m.aborting)
            row[in_col(s, IN_ABORT)] = int(m.abort_published)
        return row

    def take_events(self) -> List[Tuple[str, int]]:
        ev, self.events = self.events, []
        return ev
