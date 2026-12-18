"""U2 cache residency: SGLANG_OPT_HICACHE_SUBAGENT_HOST_EVICT_FIRST (off by default).

Host-eviction order only, under HiCache write_back; no value changes. Needs the Rust
TreeCore's cache-residency bindings (configure_cache_residency, mark_host_evict_first,
cache_residency_stats).

Port of sgl-project/sglang 2ec6b26b80 (#50156, cache_residency.py; reverted by #50703)
with two additions: a grace window counted in admits
(SGLANG_OPT_HICACHE_SUBAGENT_EVICT_GRACE_ADMITS) and arming by role (the PD prefill and a
server without PD arm it; the PD decode stays off with a warning, so one env set for a
whole recipe does not stop a decode server that has no write_back host tier).

Off, nothing here touches the tree core: CacheResidency.subagents stays None, the radix
cache's hooks skip on it (the PD prefill's tokenizer forwards parent_session_id for Atrium).
"""

from __future__ import annotations

import heapq
import logging
import time
from collections import Counter, OrderedDict
from typing import TYPE_CHECKING, Callable, Optional, Sequence

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)

# Bounds on the sub-agent tracker's memory, well above an hour-long agentic replay.
_MAX_SESSIONS = 1 << 17
_MAX_NODES_PER_SESSION = 256
_BINDINGS = (
    "configure_cache_residency",
    "mark_host_evict_first",
    "cache_residency_stats",
)


def _role_name(role) -> str:
    return str(getattr(role, "value", role) or "null").lower()


class CacheResidency:
    """The cache's residency switch, its counters and engagement logs."""

    def __init__(
        self,
        *,
        tree_core,
        is_write_back: bool,
        role="null",
        log_rank: bool = True,
    ) -> None:
        self.subagents: Optional[SubagentEvictFirstTracker] = None
        self.subagent_host_evict_first = False
        self.counts: Counter[str] = Counter()
        self._tree_core = tree_core
        self._log_rank = log_rank
        self._logged: set[str] = set()
        self._log_interval = 0
        self._next_log = 0.0
        if not envs.SGLANG_OPT_HICACHE_SUBAGENT_HOST_EVICT_FIRST.get():
            return
        role = _role_name(role)
        if role == "decode":
            logger.warning(
                "SGLANG_OPT_HICACHE_SUBAGENT_HOST_EVICT_FIRST requested but inactive: "
                "it arms on the PD prefill or a server without PD (this role: decode)"
            )
            return
        if not is_write_back:
            raise ValueError(
                "SGLANG_OPT_HICACHE_SUBAGENT_HOST_EVICT_FIRST needs "
                "--hicache-write-policy write_back"
            )
        binding = getattr(tree_core, "_binding", None)
        missing = [name for name in _BINDINGS if not hasattr(binding, name)]
        if missing:
            raise RuntimeError(
                "SGLANG_OPT_HICACHE_SUBAGENT_HOST_EVICT_FIRST needs a Rust TreeCore "
                "extension with the cache-residency bindings "
                f"(missing {', '.join(missing)} on {type(tree_core).__name__})"
            )
        grace = envs.SGLANG_OPT_HICACHE_SUBAGENT_EVICT_GRACE_ADMITS.get()
        if grace < 0:
            raise ValueError(
                f"SGLANG_OPT_HICACHE_SUBAGENT_EVICT_GRACE_ADMITS must be >= 0, got {grace}"
            )
        tree_core.configure_cache_residency(host_evict_first=True)
        self.subagent_host_evict_first = True
        self._log_interval = envs.SGLANG_HICACHE_RESIDENCY_LOG_INTERVAL.get()
        self._next_log = time.monotonic() + self._log_interval
        self.subagents = SubagentEvictFirstTracker(
            mark_host_evict_first=tree_core.mark_host_evict_first,
            grace_admits=grace,
            counts=self.counts,
            note_once=self.note_once,
        )
        if self._log_rank:
            logger.info(
                "Cache residency: sub-agent host evict-first on (tree core %s, role %s, "
                "grace %d admits)",
                type(tree_core).__name__,
                role,
                grace,
            )

    def note_once(self, key: str, message: str, *args) -> None:
        if key not in self._logged:
            self._logged.add(key)
            if self._log_rank:
                logger.info(message, *args)

    def maybe_log(self) -> None:
        """Cumulative counters, at most once per log interval (log only)."""
        if (
            not self.subagent_host_evict_first
            or not self._log_rank
            or self._log_interval <= 0
        ):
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
    """A request whose ``parent_session_id`` names another session is a sub-agent
    child. When the parent session's next request is admitted (the first match_prefix
    of its rid), each child with nothing in flight is finished, and the last nodes its
    requests ended on (``req.last_node`` at release; the finished checkpoint moves it to
    the insert's tip) are marked host evict-first in the TreeCore. A child that returns
    clears the mark by matching its nodes.

    Grace (``grace_admits`` = N > 0): a finished child is marked only once this cache
    has admitted N session requests since the child's last release; a child that
    returns first is never marked. Every input (rid, session ids, last_node, call
    order) is the same on all TP ranks, so every rank marks the same nodes.
    """

    def __init__(
        self,
        *,
        mark_host_evict_first: Callable[[Sequence[int]], int],
        counts: Counter,
        note_once: Callable[..., None],
        grace_admits: int = 0,
    ) -> None:
        self._mark = mark_host_evict_first
        self._counts = counts
        self._note_once = note_once
        self._grace = max(0, int(grace_admits))
        self._admits = 0
        self._admitted: OrderedDict[str, str] = OrderedDict()  # rid -> session
        self._inflight: Counter[str] = Counter()
        self._children: OrderedDict[str, set[str]] = OrderedDict()
        self._nodes: OrderedDict[str, list[int]] = OrderedDict()
        self._last_release: OrderedDict[str, int] = OrderedDict()  # session -> admits
        self._pending: dict[str, int] = {}  # deferred child -> eligible admit count
        self._pheap: list[tuple[int, str]] = []

    def on_admit(self, req: Req) -> None:
        session = req.session_id
        if session is None or req.rid in self._admitted:
            return
        _put_bounded(self._admitted, req.rid, session)
        self._admits += 1
        if self._pending.pop(session, None) is not None:
            self._counts["grace_saved"] += 1
        self._inflight[session] += 1
        parent = getattr(req, "parent_session_id", None)
        if parent is not None and parent != session:
            self._note_once(
                "parent_session_id",
                "SGLANG_OPT_HICACHE_SUBAGENT_HOST_EVICT_FIRST: first sub-agent "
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
        self._finish_children(session)
        self._drain_pending()

    def on_release(self, req: Req) -> None:
        session = self._admitted.pop(req.rid, None)
        if session is None:
            return
        self._inflight[session] -= 1
        if self._inflight[session] <= 0:
            del self._inflight[session]
        _put_bounded(self._last_release, session, self._admits)
        node = getattr(req, "last_node", None)
        if getattr(req, "parent_session_id", None) is None or not _is_tree_node(node):
            return
        nodes = self._nodes.get(session)
        if nodes is None:
            nodes = []
            _put_bounded(self._nodes, session, nodes)
        nodes.append(node)
        del nodes[:-_MAX_NODES_PER_SESSION]

    def _finish_children(self, parent: str) -> None:
        children = self._children.get(parent)
        if not children:
            return
        finished = sorted(c for c in children if self._inflight[c] <= 0)
        ready = []
        for child in finished:
            children.discard(child)
            eligible = self._last_release.get(child, self._admits) + self._grace
            if self._grace and eligible > self._admits:
                self._pending[child] = eligible
                heapq.heappush(self._pheap, (eligible, child))
                self._counts["grace_deferred"] += 1
            else:
                ready.append(child)
        self._demote(ready, parent)

    def _drain_pending(self) -> None:
        ready = []
        while self._pheap and self._pheap[0][0] <= self._admits:
            eligible, child = heapq.heappop(self._pheap)
            if self._pending.get(child) == eligible and self._inflight[child] <= 0:
                del self._pending[child]
                ready.append(child)
        if len(self._pending) > _MAX_SESSIONS:  # bounded: the oldest deferrals go first
            for child in sorted(self._pending, key=self._pending.get)[
                : len(self._pending) - _MAX_SESSIONS
            ]:
                del self._pending[child]
        self._demote(ready, None)

    def _demote(self, children: list[str], parent: Optional[str]) -> None:
        node_ids: list[int] = []
        for child in children:
            node_ids.extend(self._nodes.pop(child, ()))
        if not node_ids:
            return
        marked = self._mark(node_ids)
        self._counts["subagent_children_demoted"] += len(children)
        self._counts["subagent_nodes_marked"] += marked
        self._note_once(
            "subagent_mark",
            "SGLANG_OPT_HICACHE_SUBAGENT_HOST_EVICT_FIRST: first finished sub-agents "
            "ranked host evict-first (parent %s: %d children, %d nodes marked)",
            parent if parent is not None else "(after grace)",
            len(children),
            marked,
        )


def _is_tree_node(node) -> bool:
    # A tree node id is an int; a streaming session's virtual node is not.
    return isinstance(node, int) and not isinstance(node, bool)


def _put_bounded(table: OrderedDict, key, value) -> None:
    table[key] = value
    table.move_to_end(key)
    if len(table) > _MAX_SESSIONS:
        table.popitem(last=False)
