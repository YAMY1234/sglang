"""Session-sticky DP rank choice for requests that arrive without ``routed_dp_rank``.

With ``--dp-size N`` each DP rank keeps its own radix tree and HiCache, so an agentic
session tree (a root session and the sub-agents it spawns, which carry
``parent_session_id``) must keep hitting the rank that holds its cache. A router that
names the rank (``routed_dp_rank``) wins; otherwise SGLANG_DP_SESSION_AFFINITY=1 pins
each tree to the rank it first went to and places a new tree on the active rank holding
the fewest remembered trees.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Optional, Sequence


class DPSessionAffinity:
    def __init__(self, num_ranks: int, capacity: int = 65536) -> None:
        self._capacity = capacity
        self._root_of: OrderedDict[str, str] = OrderedDict()
        self._rank_of_root: OrderedDict[str, int] = OrderedDict()
        self._trees = [0] * num_ranks

    def choose(
        self,
        session_id: Optional[str],
        parent_session_id: Optional[str],
        active: Sequence[int],
    ) -> Optional[int]:
        """The rank for this request, or None when it names no session."""
        if not active or not (session_id or parent_session_id):
            return None
        if parent_session_id:
            root = self._root_of.get(parent_session_id, parent_session_id)
        else:
            root = self._root_of.get(session_id, session_id)
        for key in (parent_session_id, session_id):
            if key:
                self._root_of[key] = root
                self._root_of.move_to_end(key)
        rank = self._rank_of_root.get(root)
        if rank is not None and rank in active:
            self._rank_of_root.move_to_end(root)
        else:
            if rank is not None:
                self._trees[rank] -= 1
            rank = min(active, key=lambda r: (self._trees[r], r))
            self._rank_of_root[root] = rank
            self._trees[rank] += 1
        self._trim()
        return rank

    def _trim(self) -> None:
        while len(self._rank_of_root) > self._capacity:
            _, rank = self._rank_of_root.popitem(last=False)
            self._trees[rank] -= 1
        while len(self._root_of) > 4 * self._capacity:
            self._root_of.popitem(last=False)

    def tree_counts(self) -> list[int]:
        return list(self._trees)


def session_affinity_enabled() -> bool:
    return os.environ.get("SGLANG_DP_SESSION_AFFINITY", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
