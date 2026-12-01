"""Opt-in residency policies for UnifiedRadixCache under HiCache write_back.

They change only which cached states stay on host and in which order host
entries are evicted; no KV or state value changes. Both need the Rust TreeCore
built with ``cache_residency_features`` (see rust_tree_core/__init__.py).
"""

from __future__ import annotations

import heapq
import logging
import os
import time
from collections import Counter, OrderedDict
from typing import TYPE_CHECKING, Callable, Optional, Sequence

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)

# Bounds on the sub-agent tracker's memory; arbitrary, well above the session
# counts of an hour-long agentic replay (~20k sessions per worker).
_MAX_SESSIONS = 1 << 17
_MAX_NODES_PER_SESSION = 256
# SOLIS S6 (F2): a child session whose FIRST prompt is shorter than this many tokens is taken for a
# sub-agent, and the node each of its requests ends on is ranked host evict-first as soon as that
# request is released, not only once the parent sends its next request (median ~270 s later on
# AgentX, by when LRU has usually evicted it already). Long first prompts are mostly flat-async
# chains, which live as long as a main session and keep the old rule. A later match clears the
# mark. Input length only, known at the child's first request. 0 = off.
_S6_SUBAGENT_FIRST_PROMPT_MAX = int(
    os.environ.get("SGLANG_S6_SUBAGENT_FIRST_PROMPT_MAX", "0")
)
# SOLIS S12 (F2idle): with > 0, such a sub-agent is marked only once it has had no request
# in flight and no release for this many seconds, so its short-gap next turn keeps its
# path. Due marks are applied in on_admit: the scheduler matches (and so unmarks) every
# waiting request before any admission evicts, so a turn that already arrived keeps its
# path. Time-based: meant for single-rank workers. 0 = mark at every release (S6 F2).
_S12_SUBAGENT_IDLE_MARK_S = float(
    os.environ.get("SGLANG_S12_SUBAGENT_IDLE_MARK_S", "0")
)
# SOLIS S13 (session liveness): with 1, every child session (any first-prompt length) is marked
# host evict-first once it has idled past its own threshold, and S6/S12 rules are off. After its
# first request: FIRST_SMALL_S if the first prompt < SMALL tokens (one-shot side chains), else
# FIRST_S. Later: clamp(KMAX * its longest idle gap so far, TMIN_S, TCAP_S). Gaps are arrival
# (wait-queue entry) minus the previous release with nothing in flight. Session tree, arrival /
# release times and prompt lengths only. Single-rank workers (time-based).
_S13_LIVENESS = os.environ.get("SGLANG_S13_LIVENESS", "0") == "1"
_S13_KMAX = float(os.environ.get("SGLANG_S13_LIV_KMAX", "2"))
_S13_TMIN_S = float(os.environ.get("SGLANG_S13_LIV_TMIN_S", "30"))
_S13_TCAP_S = float(os.environ.get("SGLANG_S13_LIV_TCAP_S", "120"))
_S13_FIRST_S = float(os.environ.get("SGLANG_S13_LIV_FIRST_S", "30"))
_S13_FIRST_SMALL_S = float(os.environ.get("SGLANG_S13_LIV_FIRST_SMALL_S", "5"))
_S13_SMALL = int(os.environ.get("SGLANG_S13_LIV_SMALL", "16384"))
# Children whose first prompt is >= LONG tokens (mostly flat forks) cap at TCAP_LONG_S (0 = TCAP_S);
# with FIRST_MAX > 0 only children whose first prompt < FIRST_MAX get the rule (others: parent rule).
_S13_LONG = int(os.environ.get("SGLANG_S13_LIV_LONG", "32768"))
_S13_TCAP_LONG_S = float(os.environ.get("SGLANG_S13_LIV_TCAP_LONG_S", "0"))
_S13_FIRST_MAX = int(os.environ.get("SGLANG_S13_LIV_FIRST_MAX", "0"))


class CacheResidency:
    """The cache's residency switches, their counters and engagement logs."""

    def __init__(self, *, tree_core, is_write_back: bool) -> None:
        self.keep_backed_mamba_states = (
            envs.SGLANG_HICACHE_KEEP_BACKED_MAMBA_STATES.get()
        )
        self.subagent_host_evict_first = (
            envs.SGLANG_HICACHE_SUBAGENT_HOST_EVICT_FIRST.get()
        )
        self.batched_write_back_eviction = (
            envs.SGLANG_HICACHE_WRITE_BACK_BATCHED_EVICTION.get()
        )
        self._tree_core = tree_core
        self._log_interval = envs.SGLANG_HICACHE_RESIDENCY_LOG_INTERVAL.get()
        self._next_log = time.monotonic() + self._log_interval
        self.counts: Counter[str] = Counter()
        self._logged: set[str] = set()
        self.subagents: Optional[SubagentEvictFirstTracker] = None
        if not self.any_enabled:
            return
        if not is_write_back:
            raise ValueError(
                "SGLANG_HICACHE_KEEP_BACKED_MAMBA_STATES, "
                "SGLANG_HICACHE_SUBAGENT_HOST_EVICT_FIRST and "
                "SGLANG_HICACHE_WRITE_BACK_BATCHED_EVICTION need "
                "--hicache-write-policy write_back"
            )
        from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

        if isinstance(tree_core, RustUnifiedTreeCore):
            # Raises AttributeError on an extension built without these switches.
            tree_core.configure_cache_residency(
                keep_backed_mamba_states=self.keep_backed_mamba_states,
                host_evict_first=self.subagent_host_evict_first,
            )
        elif self.keep_backed_mamba_states or self.subagent_host_evict_first:
            raise RuntimeError(
                "SGLANG_HICACHE_KEEP_BACKED_MAMBA_STATES and "
                "SGLANG_HICACHE_SUBAGENT_HOST_EVICT_FIRST need the Rust TreeCore, "
                f"not {type(tree_core).__name__}"
            )
        if self.subagent_host_evict_first:
            self.subagents = SubagentEvictFirstTracker(
                mark_host_evict_first=tree_core.mark_host_evict_first,
                counts=self.counts,
                note_once=self.note_once,
            )
        logger.info(
            "Cache residency switches: keep_backed_mamba_states=%s "
            "subagent_host_evict_first=%s write_back_batched_eviction=%s "
            "(tree core %s)",
            self.keep_backed_mamba_states,
            self.subagent_host_evict_first,
            self.batched_write_back_eviction,
            type(tree_core).__name__,
        )

    @property
    def any_enabled(self) -> bool:
        return (
            self.keep_backed_mamba_states
            or self.subagent_host_evict_first
            or self.batched_write_back_eviction
        )

    def note_once(self, key: str, message: str, *args) -> None:
        if key not in self._logged:
            self._logged.add(key)
            logger.info(message, *args)

    def maybe_log(self) -> None:
        """Cumulative counters, at most once per log interval."""
        if not self.any_enabled or self._log_interval <= 0:
            return
        now = time.monotonic()
        if now < self._next_log:
            return
        self._next_log = now + self._log_interval
        rust = self._tree_core.cache_residency_stats()
        logger.info(
            "Cache residency counters: rust %s | controller %s",
            " ".join(f"{k}={rust[k]}" for k in sorted(rust)),
            " ".join(f"{k}={self.counts[k]}" for k in sorted(self.counts)) or "-",
        )


class SubagentEvictFirstTracker:
    """Ranks a finished sub-agent session's nodes first for host eviction.

    A request whose ``parent_session_id`` names another session is a sub-agent
    child. When the parent session sends its next request, each child with no
    request in flight is finished: the deepest nodes its requests ended on are
    marked host evict-first. A marked node is still written back and demoted
    as usual; a child that returns clears the mark by matching its nodes.
    """

    def __init__(
        self,
        *,
        mark_host_evict_first: Callable[[Sequence[int]], int],
        counts: Counter,
        note_once: Callable[..., None],
    ) -> None:
        self._mark = mark_host_evict_first
        self._counts = counts
        self._note_once = note_once
        self._admitted: OrderedDict[str, str] = OrderedDict()  # rid -> session
        self._inflight: Counter[str] = Counter()
        self._children: OrderedDict[str, set[str]] = OrderedDict()
        self._nodes: OrderedDict[str, list[int]] = OrderedDict()
        self._s6_first_len: OrderedDict[str, int] = OrderedDict()
        self._idle_due: OrderedDict[str, float] = OrderedDict()  # session -> due
        # S13: session -> [requests, first prompt len, last release, longest idle gap, generation]
        self._liv: OrderedDict[str, list] = OrderedDict()
        self._liv_due: list = []  # heap of (due, session, generation)
        # perf_counter: the same clock as req.time_stats.wait_queue_entry_time
        self._clock = time.perf_counter

    def on_admit(self, req: Req) -> None:
        if self._idle_due:
            self._mark_idle_children()
        if self._liv_due:
            self._mark_liveness_due()
        session = req.session_id
        if session is None or req.rid in self._admitted:
            return
        _put_bounded(self._admitted, req.rid, session)
        parent = req.parent_session_id
        if _S13_LIVENESS and parent is not None and parent != session:
            self._liv_on_arrival(req, session)
        self._inflight[session] += 1
        if parent is not None and parent != session:
            self._note_once(
                "parent_session_id",
                "SGLANG_HICACHE_SUBAGENT_HOST_EVICT_FIRST: first sub-agent "
                "request (session %s, parent %s)",
                session,
                parent,
            )
            self._counts["subagent_requests"] += 1
            children = self._children.get(parent)
            if children is None:
                children = set()
                _put_bounded(self._children, parent, children)
            children.add(session)
            if _S6_SUBAGENT_FIRST_PROMPT_MAX > 0 and session not in self._s6_first_len:
                _put_bounded(self._s6_first_len, session, len(req.origin_input_ids))
        self._demote_finished_children(session)

    def on_release(self, req: Req) -> None:
        session = self._admitted.pop(req.rid, None)
        if session is None:
            return
        self._inflight[session] -= 1
        if self._inflight[session] <= 0:
            del self._inflight[session]
        if req.parent_session_id is None or req.last_node is None:
            return
        nodes = self._nodes.get(session)
        if nodes is None:
            nodes = []
            _put_bounded(self._nodes, session, nodes)
        nodes.append(req.last_node)
        del nodes[:-_MAX_NODES_PER_SESSION]
        if _S13_LIVENESS:
            self._liv_on_release(session)
            return
        first_len = self._s6_first_len.get(session)
        if first_len is not None and first_len < _S6_SUBAGENT_FIRST_PROMPT_MAX:
            if _S12_SUBAGENT_IDLE_MARK_S > 0:
                self._idle_due.pop(session, None)
                self._idle_due[session] = self._clock() + _S12_SUBAGENT_IDLE_MARK_S
                return
            marked = self._mark([req.last_node])
            self._counts["s6_release_marks"] += 1
            self._counts["s6_release_nodes_marked"] += marked

    def _mark_idle_children(self) -> None:
        # Due times are release time + a constant, so the table is in due order.
        now = self._clock()
        node_ids: list[int] = []
        while self._idle_due:
            session, due = next(iter(self._idle_due.items()))
            if due > now:
                break
            del self._idle_due[session]
            if self._inflight[session] > 0:
                self._counts["s12_idle_busy"] += 1
                continue
            nodes = self._nodes.pop(session, ())
            node_ids.extend(nodes)
            self._counts["s12_idle_children"] += 1
        if not node_ids:
            return
        marked = self._mark(node_ids)
        self._counts["s12_idle_nodes_marked"] += marked
        self._note_once(
            "s12_idle_mark",
            "SGLANG_S12_SUBAGENT_IDLE_MARK_S: first idle sub-agents ranked host "
            "evict-first (%d nodes marked, idle >= %.0f s)",
            marked,
            _S12_SUBAGENT_IDLE_MARK_S,
        )

    def _liv_on_arrival(self, req: Req, session: str) -> None:
        info = self._liv.get(session)
        if info is None:
            _put_bounded(self._liv, session, [1, len(req.origin_input_ids), None, 0.0, 0])
            return
        info[0] += 1
        info[4] += 1  # a new request cancels the pending mark
        if info[2] is not None and session not in self._inflight:
            arrival = req.time_stats.wait_queue_entry_time or self._clock()
            info[3] = max(info[3], arrival - info[2])

    def _liv_on_release(self, session: str) -> None:
        info = self._liv.get(session)
        if info is None or session in self._inflight:
            return
        if 0 < _S13_FIRST_MAX <= info[1]:
            return
        now = self._clock()
        info[2] = now
        info[4] += 1
        if info[0] == 1 and info[1] < _S13_SMALL:
            wait, kind = _S13_FIRST_SMALL_S, "s13_liv_first_small"
        elif info[0] == 1 or info[3] <= 0.0:
            wait, kind = _S13_FIRST_S, "s13_liv_first"
        else:
            cap = _S13_TCAP_S
            if _S13_TCAP_LONG_S > 0 and info[1] >= _S13_LONG:
                cap = _S13_TCAP_LONG_S
            wait = min(cap, max(_S13_TMIN_S, _S13_KMAX * info[3]))
            kind = "s13_liv_adaptive"
        heapq.heappush(self._liv_due, (now + wait, session, info[4], kind))

    def _mark_liveness_due(self) -> None:
        # Applied in on_admit only, like the S12 marks: a turn that already arrived is matched
        # (and so unmarked) in the same scheduling round, before any admission evicts.
        now = self._clock()
        node_ids: list[int] = []
        while self._liv_due and self._liv_due[0][0] <= now:
            _, session, gen, kind = heapq.heappop(self._liv_due)
            info = self._liv.get(session)
            if info is None or info[4] != gen or session in self._inflight:
                continue
            node_ids.extend(self._nodes.pop(session, ()))
            self._counts["s13_liv_children"] += 1
            self._counts[kind] += 1
        if not node_ids:
            return
        marked = self._mark(node_ids)
        self._counts["s13_liv_nodes_marked"] += marked
        self._note_once(
            "s13_liv_mark",
            "SGLANG_S13_LIVENESS: first idle child sessions ranked host evict-first "
            "(%d nodes marked)",
            marked,
        )

    def _demote_finished_children(self, parent: str) -> None:
        children = self._children.get(parent)
        if not children:
            return
        finished = sorted(c for c in children if self._inflight[c] <= 0)
        node_ids: list[int] = []
        for child in finished:
            children.discard(child)
            node_ids.extend(self._nodes.pop(child, ()))
        if not node_ids:
            return
        marked = self._mark(node_ids)
        self._counts["subagent_children_demoted"] += len(finished)
        self._counts["subagent_nodes_marked"] += marked
        self._note_once(
            "subagent_mark",
            "SGLANG_HICACHE_SUBAGENT_HOST_EVICT_FIRST: first finished sub-agents "
            "ranked host evict-first (parent %s: %d children, %d nodes marked)",
            parent,
            len(finished),
            marked,
        )


def _put_bounded(table: OrderedDict, key, value) -> None:
    table[key] = value
    if len(table) > _MAX_SESSIONS:
        table.popitem(last=False)
