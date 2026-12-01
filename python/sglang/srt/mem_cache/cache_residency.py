"""Opt-in residency policies for UnifiedRadixCache under HiCache write_back.

They change only which cached states stay on host and in which order host
entries are evicted; no KV or state value changes. Both need the Rust TreeCore
built with ``cache_residency_features`` (see rust_tree_core/__init__.py).
``SGLANG_HICACHE_EVICT_COUNTERS`` only counts (``EvictCounters``).
"""

from __future__ import annotations

import logging
import time
from collections import Counter, OrderedDict
from typing import TYPE_CHECKING, Callable, Optional, Sequence

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.base_prefix_cache import MatchResult
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

logger = logging.getLogger(__name__)

# Bounds on the sub-agent tracker's memory; arbitrary, well above the session
# counts of an hour-long agentic replay (~20k sessions per worker).
_MAX_SESSIONS = 1 << 17
_MAX_NODES_PER_SESSION = 256


class CacheResidency:
    """The cache's residency switches, their counters and engagement logs."""

    def __init__(
        self,
        *,
        tree_core,
        is_write_back: bool,
        state_component: Optional[ComponentType] = None,
        page_size: int = 1,
    ) -> None:
        self.keep_backed_mamba_states = (
            envs.SGLANG_HICACHE_KEEP_BACKED_MAMBA_STATES.get()
        )
        self.subagent_host_evict_first = (
            envs.SGLANG_HICACHE_SUBAGENT_HOST_EVICT_FIRST.get()
        )
        self.batched_write_back_eviction = (
            envs.SGLANG_HICACHE_WRITE_BACK_BATCHED_EVICTION.get()
        )
        self.evict_counters = envs.SGLANG_HICACHE_EVICT_COUNTERS.get()
        self._tree_core = tree_core
        self._log_interval = envs.SGLANG_HICACHE_RESIDENCY_LOG_INTERVAL.get()
        self._next_log = time.monotonic() + self._log_interval
        self.counts: Counter[str] = Counter()
        self._logged: set[str] = set()
        self.subagents: Optional[SubagentEvictFirstTracker] = None
        self.counters: Optional[EvictCounters] = None
        if not self.any_enabled:
            return
        if not is_write_back:
            raise ValueError(
                "SGLANG_HICACHE_KEEP_BACKED_MAMBA_STATES, "
                "SGLANG_HICACHE_SUBAGENT_HOST_EVICT_FIRST, "
                "SGLANG_HICACHE_WRITE_BACK_BATCHED_EVICTION and "
                "SGLANG_HICACHE_EVICT_COUNTERS need "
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
        if self.evict_counters:
            self.counters = EvictCounters(
                tree_core=tree_core,
                state_component=state_component,
                page_size=page_size,
                counts=self.counts,
            )
        if self.subagent_host_evict_first:
            self.subagents = SubagentEvictFirstTracker(
                mark_host_evict_first=tree_core.mark_host_evict_first,
                counts=self.counts,
                note_once=self.note_once,
                on_marked=self.counters.on_marked if self.counters else None,
            )
        logger.info(
            "Cache residency switches: keep_backed_mamba_states=%s "
            "subagent_host_evict_first=%s write_back_batched_eviction=%s "
            "evict_counters=%s (tree core %s)",
            self.keep_backed_mamba_states,
            self.subagent_host_evict_first,
            self.batched_write_back_eviction,
            self.evict_counters,
            type(tree_core).__name__,
        )

    @property
    def any_enabled(self) -> bool:
        return (
            self.keep_backed_mamba_states
            or self.subagent_host_evict_first
            or self.batched_write_back_eviction
            or self.evict_counters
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
        if self.counters is not None:
            self.counters.poll()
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
        on_marked: Optional[Callable[[Sequence[str]], None]] = None,
    ) -> None:
        self._mark = mark_host_evict_first
        self._counts = counts
        self._note_once = note_once
        self._on_marked = on_marked
        self._admitted: OrderedDict[str, str] = OrderedDict()  # rid -> session
        self._inflight: Counter[str] = Counter()
        self._children: OrderedDict[str, set[str]] = OrderedDict()
        self._nodes: OrderedDict[str, list[int]] = OrderedDict()

    def on_admit(self, req: Req) -> None:
        session = req.session_id
        if session is None or req.rid in self._admitted:
            return
        _put_bounded(self._admitted, req.rid, session)
        self._inflight[session] += 1
        parent = req.parent_session_id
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
        if self._on_marked is not None:
            self._on_marked(finished)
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


_IDLE_S = 300
_AGE_BUCKETS_S = (60, 300, 1800)


class EvictCounters:
    """Logging only: what requests could reuse, and what the host state pool lost.

    Per request (counted at release, from its last match before admission):
    the usable prefix, the K/V matched past it with no state at or below the
    match (``kv_no_state``), the session's previous checkpoint length lost from
    K/V while that checkpoint's state is still present
    (``kv_missing_state_present``), and the rest (``plain_miss``); per
    root / sub-agent session and again for sessions idle over 300 s.
    Each session's latest checkpoint node is polled once per log interval:
    a lost state is counted with its age since the session's last release,
    whether the session was marked, and the K/V left on its exclusive chain.
    Sub-agent sessions: release-to-mark delay, and how many stay unmarked.
    Tree calls are read-only; host-only Mamba checkpoints are assumed.
    """

    def __init__(
        self,
        *,
        tree_core,
        state_component: Optional[ComponentType],
        page_size: int,
        counts: Counter,
    ) -> None:
        self._tree_core = tree_core
        self._state = state_component
        # Fewer lost tokens are the next prompt diverging inside the checkpoint's last pages.
        self._divergence = 2 * page_size
        self._counts = counts
        # rid -> [group, idle, lost, state_present, usable, kv]
        self._matches: OrderedDict[str, list] = OrderedDict()
        # session -> (last release, checkpoint node, checkpoint length)
        self._sessions: OrderedDict[str, tuple[float, int, int]] = OrderedDict()
        # checkpoint node holding a host state -> (session, is sub-agent)
        self._states: OrderedDict[int, tuple[str, bool]] = OrderedDict()
        self._unmarked: OrderedDict[str, float] = OrderedDict()  # sub-agent -> release
        self._marked: OrderedDict[str, None] = OrderedDict()

    def on_match(self, req: Req, result: MatchResult) -> None:
        usable = result.device_prefix_len + result.host_hit_length
        kv = max(result.full_kv_hit_length, usable)
        entry = self._matches.get(req.rid)
        if entry is not None:
            entry[4], entry[5] = usable, kv
            return
        session = req.session_id
        prev = self._sessions.get(session) if session is not None else None
        idle = prev is not None and time.monotonic() - prev[0] > _IDLE_S
        lost, state_present = 0, False
        if prev is not None and prev[2] - kv > self._divergence:
            lost = prev[2] - kv
            state_present = self._has_state(prev[1])
        _put_bounded(
            self._matches,
            req.rid,
            [_group(req), idle, lost, state_present, usable, kv],
        )

    def on_release(self, req: Req) -> None:
        now = time.monotonic()
        entry = self._matches.pop(req.rid, None)
        if entry is not None:
            self._count_request(req, *entry)
        session = req.session_id
        if session is None or req.last_node is None:
            return
        sub = _group(req) == "sub"
        prev = self._sessions.get(session)
        if prev is not None and prev[1] != req.last_node:
            self._states.pop(prev[1], None)
        _put_bounded(
            self._sessions,
            session,
            (now, req.last_node, req.kv.cache_protected_len),
        )
        if self._has_state(req.last_node):
            _put_bounded(self._states, req.last_node, (session, sub))
        if sub and session not in self._marked:
            self._unmarked.pop(session, None)
            _put_bounded(self._unmarked, session, now)

    def on_marked(self, sessions: Sequence[str]) -> None:
        now = time.monotonic()
        for session in sessions:
            _put_bounded(self._marked, session, None)
            released = self._unmarked.pop(session, None)
            if released is None:
                continue
            delay = now - released
            self._counts["sub_marked"] += 1
            self._counts["sub_mark_delay_s"] += int(delay)
            self._counts[f"sub_mark_delay_{_age_bucket(delay)}"] += 1

    def poll(self) -> None:
        """Count the host states lost since the last poll."""
        now = time.monotonic()
        lost: list[tuple[int, str, bool, bool]] = []
        for node, (session, sub) in self._states.items():
            try:
                present = self._tree_core.component_has_host_value_only(
                    node, self._state
                )
            except KeyError:  # the node was freed with its K/V
                lost.append((node, session, sub, False))
                continue
            if not present:
                lost.append((node, session, sub, True))
        kept = [node for node, _, _, kv_left in lost if kv_left]
        paths = iter(self._tree_core.collect_path_info(kept))
        for node, session, sub, kv_left in lost:
            del self._states[node]
            released = self._sessions.get(session, (now,))[0]
            prefix = "state_lost_sub_" if sub else "state_lost_root_"
            self._counts[prefix + "n"] += 1
            self._counts[prefix + "marked"] += session in self._marked
            self._counts[prefix + "age_s"] += int(now - released)
            self._counts[prefix + _age_bucket(now - released)] += 1
            if not kv_left:
                self._counts[prefix + "with_kv"] += 1
                continue
            tokens, device = _exclusive_chain_kv(next(paths))
            self._counts[prefix + "kv_left"] += 1
            self._counts[prefix + "dead_kv_tokens"] += tokens
            self._counts[prefix + "dead_kv_device_tokens"] += device
        self._counts["sub_unmarked_over_600s"] = sum(
            now - released > 600 for released in self._unmarked.values()
        )

    def on_host_eviction(self, component_type: ComponentType, tracker: dict) -> None:
        """States freed by a host-eviction drive, by the pool that drove it."""
        key = "state_pool" if component_type == self._state else "kv_pool"
        self._counts[f"host_states_freed_by_{key}"] += tracker.get(self._state, 0)

    def _count_request(
        self,
        req: Req,
        group: str,
        idle: bool,
        lost: int,
        state_present: bool,
        usable: int,
        kv: int,
    ) -> None:
        n = len(req.origin_input_ids)
        usable = min(usable, n)
        kv = min(kv, n)
        lost = min(lost, n - kv)
        missing = lost if state_present else 0
        for g in (group, "idle300") if idle else (group,):
            p = f"adm_{g}_"
            self._counts[p + "reqs"] += 1
            self._counts[p + "input"] += n
            self._counts[p + "usable"] += usable
            self._counts[p + "kv_no_state"] += kv - usable
            self._counts[p + "kv_no_state_reqs"] += kv > usable
            self._counts[p + "kv_missing_state_present"] += missing
            self._counts[p + "kv_missing_state_present_reqs"] += missing > 0
            self._counts[p + "plain_miss"] += n - kv - missing
            self._counts[p + "plain_miss_prev_cached"] += lost - missing

    def _has_state(self, node: int) -> bool:
        try:
            return self._tree_core.component_has_host_value_only(node, self._state)
        except KeyError:
            return False


def _group(req: Req) -> str:
    parent = req.parent_session_id
    return "sub" if parent is not None and parent != req.session_id else "root"


def _age_bucket(seconds: float) -> str:
    for bound in _AGE_BUCKETS_S:
        if seconds < bound:
            return f"lt{bound}s"
    return f"ge{_AGE_BUCKETS_S[-1]}s"


def _exclusive_chain_kv(path) -> tuple[int, int]:
    """K/V tokens on a leaf's chain up to the first fork, and the device part."""
    tokens = device = 0
    for i, info in enumerate(reversed(path)):
        if info.num_children != (0 if i == 0 else 1):
            break
        tokens += info.path_end - info.path_start
        device += info.full_value_len or 0
    return tokens, device


def _put_bounded(table: OrderedDict, key, value) -> None:
    table[key] = value
    if len(table) > _MAX_SESSIONS:
        table.popitem(last=False)
