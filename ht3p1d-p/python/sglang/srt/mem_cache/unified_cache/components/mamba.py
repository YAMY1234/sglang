from __future__ import annotations

import logging
import os
import time
from array import array
from collections import OrderedDict
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    EvictParams,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeComponentDeviceSlot,
    FreeComponentHostSlot,
    MambaEvictExcessPathStates,
)
from sglang.srt.mem_cache.unified_cache.components.base import (
    BASE_COMPONENT_TYPE,
    BufferLoadBackContext,
    CacheTransferPhase,
    ComponentType,
    EvictLayer,
    ExternalLinkerLoadPhase,
    InternalStateBackup,
    LinkerTransferPhase,
    LRURefreshPhase,
    PrepareLoadBackResult,
    PreparePrefetchResult,
    TreeComponent,
    get_and_increase_time_counter,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    BaseEvictionResult,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_schedule,
    mamba_cache_chunk_size,
    mamba_checkpoint_grid,
)

logger = logging.getLogger(__name__)

# sgl-project/sglang#47680 backport: donations skipped because every mamba slot is
# locked (logged on the first skip, then every 100th).
_k31_skipped_donations = 0


def _k31_note_skipped_donation(req) -> None:
    global _k31_skipped_donations
    _k31_skipped_donations += 1
    if _k31_skipped_donations == 1 or _k31_skipped_donations % 100 == 0:
        logger.warning(
            "K31 mamba-donation-skip: no free mamba slot for a chunk checkpoint "
            "(sgl-project/sglang#47680 backport); rid=%s skipped=%d",
            getattr(req, "rid", None),
            _k31_skipped_donations,
        )


# Branch-head snapshot (SGLANG_MAMBA_BRANCH_HEAD_TOKEN_IDS, default off): the
# scheduler ends a prefill chunk at the first message boundary so the state there
# is a chunk-end checkpoint, and the cap walk below keeps it next to the path tip.
# Arbitrary bound on remembered branch-head node ids; ids of evicted nodes age out.
_MAMBA_BRANCH_HEAD_MAX_PINS = 1 << 16
_mamba_branch_head_stats = {
    "pins": 0,
    "holds": 0,
    "splits": 0,
    "tracks": 0,
    "reages": 0,
    "reage_noop": 0,
}


@lru_cache(maxsize=1)
def mamba_branch_head_token_ids() -> tuple[int, ...]:
    ids = tuple(int(tok) for tok in envs.SGLANG_MAMBA_BRANCH_HEAD_TOKEN_IDS.get())
    if ids:
        logger.info(
            "Mamba branch-head snapshot: enabled, message-boundary token ids %s",
            ",".join(map(str, ids)),
        )
    return ids


def mamba_branch_head_len(req: Req, grid: int) -> Optional[int]:
    """Depth of the request's first message boundary at or past one grid,
    floored to the grid; None when disabled or when the prompt has none.

    The prompt never changes, so the scan runs once per request.
    """
    ids = mamba_branch_head_token_ids()
    if not ids or grid <= 0:
        return None
    cached = req.mamba_branch_head
    if cached is not None and cached[0] == grid:
        return cached[1]
    tokens = req.origin_input_ids
    first = len(tokens)
    for tok in ids:
        try:
            first = tokens.index(tok, grid, first)
        except ValueError:
            pass
    head = first // grid * grid if first < len(tokens) else None
    req.mamba_branch_head = (grid, head)
    return head


def _k31_bounded_add(table: OrderedDict, key, cap: int = 1 << 16) -> None:
    table[key] = None
    table.move_to_end(key)
    while len(table) > cap:
        table.popitem(last=False)


def mamba_branch_head_tracked(req: Req) -> bool:
    """Whether req's branching point is its branch head set at match time
    (SGLANG_MAMBA_BRANCH_HEAD_TRACK with SGLANG_MAMBA_BRANCH_HEAD_AT_MATCH=0)."""
    if (
        req.mamba_branching_seqlen is None
        or req.mamba_branch_head is None
        or not envs.SGLANG_MAMBA_BRANCH_HEAD_TRACK.get()
        or envs.SGLANG_MAMBA_BRANCH_HEAD_AT_MATCH.get()
    ):
        return False
    return req.mamba_branching_seqlen == req.mamba_branch_head[1]


def note_mamba_branch_head_event(kind: str, depth: int) -> None:
    """Count a branch-head event; log the first of each kind, then every 1000th pin."""
    stats = _mamba_branch_head_stats
    stats[kind] += 1
    if stats[kind] == 1 or (kind == "pins" and stats[kind] % 1000 == 0):
        logger.info(
            "Mamba branch-head snapshot: %s at depth %d (pins=%d splits=%d holds=%d)",
            kind,
            depth,
            stats["pins"],
            stats["splits"],
            stats["holds"],
        )


# SGLANG_MAMBA_BRANCH_HEAD_HOST_REAGE (default off): each cap walk through a pinned
# branch head whose state is host-only re-ages it to host MRU, as a match ending there
# would, so the head lives as long as its path stays active. Heads on device are left
# alone: device eviction backs them up to host MRU anyway.
BRANCH_HEAD_HOST_REAGE_ENV = "SGLANG_MAMBA_BRANCH_HEAD_HOST_REAGE"
# SGLANG_MAMBA_BRANCH_HEAD_FATE_STATS (default off; logging only): MambaBranchHeadFate.
BRANCH_HEAD_FATE_STATS_ENV = "SGLANG_MAMBA_BRANCH_HEAD_FATE_STATS"


class MambaBranchHeadFate:
    """Where a request's branch-head state was when it was admitted, and how long
    host Mamba states lived (SGLANG_MAMBA_BRANCH_HEAD_FATE_STATS=1; logging only).

    Each match notes its result on the request; at admission the request is classified
    and counted once, with the served length read after the host load-back
    (req.prefix_len), so a declined load is not counted as served:
      served      the served prefix ends at the head (its state was used);
      past        the matched state lies past the head (a continuation turn);
      declined    the head's state matched on host but the load was declined;
      dev, host   a node ends at the head and holds a state the match did not use;
      lost_dev, lost_host, lost_unseen
                  the head node is a pinned head with no state left; the suffix is the
                  tier the cap walk last saw it in (unseen: no cap walk since its pin);
      nopin       the head node has no state and was never pinned here;
      nonode      the Full KV reaches the head but no node ends there;
      nokv, nokv_sub
                  the Full KV in the tree stops short of the head (another worker, KV
                  evicted, or a first turn); _sub: the request names a parent session;
      gone        the matched KV end left the tree between the match and admission.
    Host state age: seconds from a state's host backup to its host free, for frees
    outside the per-path cap walk (watermark and leaf eviction); cap-walk frees are
    counted apart. One window line per LOG_EVERY_S on attention TP rank 0.
    Counters are cumulative; ages are per window. Never raises into the scheduler.
    """

    LOG_EVERY_S = 60.0
    FATES = (
        "served",
        "past",
        "declined",
        "dev",
        "host",
        "lost_dev",
        "lost_host",
        "lost_unseen",
        "nopin",
        "nonode",
        "nokv",
        "nokv_sub",
        "gone",
    )
    MAX_LOST = 1 << 16
    MAX_AGES = 1 << 16

    def __init__(self, mamba: "MambaComponent", log_rank: bool):
        self.mamba = mamba
        self.log_rank = log_rank
        self.counts = dict.fromkeys(self.FATES, 0)
        # Pinned head node ids whose state the cap walk found gone -> last tier seen.
        self.lost: OrderedDict = OrderedDict()
        self.born: dict = {}  # host Mamba slot -> monotonic time of its backup
        self.ages: list = []
        self.cap_frees = 0
        self.unstamped = 0
        self.errors = 0
        self.windows = 0
        self.t0 = time.monotonic()

    def _err(self, where: str) -> None:
        self.errors += 1
        if self.errors <= 3:
            logger.exception("Mamba branch-head fate: error in %s (counted)", where)

    # ---- head fate ----

    def note_lost(self, node_id, tier: Optional[str]) -> None:
        self.lost[node_id] = tier
        self.lost.move_to_end(node_id)
        while len(self.lost) > self.MAX_LOST:
            self.lost.popitem(last=False)

    def on_match(self, req, match_result) -> None:
        """Note what the match found; on_admit classifies it once (a waiting request
        is matched again every scheduling round)."""
        req.branch_head_fate = None
        try:
            head = mamba_branch_head_len(req, self.mamba.mamba_checkpoint_grid)
            if head is None:
                return
            req.branch_head_fate = (
                head,
                match_result.device_prefix_len + match_result.host_hit_length,
                match_result.full_kv_hit_length,
                match_result.last_visited_node_id,
            )
        except Exception:  # noqa: BLE001
            self._err("match")

    def on_admit(self, req) -> None:
        """Count the request once, at its admission, after the host load-back."""
        try:
            noted = getattr(req, "branch_head_fate", None)
            if noted is None or getattr(req, "branch_head_fate_done", False):
                return
            req.branch_head_fate_done = True
            self.counts[self._classify(req, *noted)] += 1
            self.tick()
        except Exception:  # noqa: BLE001
            self._err("admit")

    def _classify(self, req, head: int, state: int, kv: int, end) -> str:
        if state > head:
            return "past"
        if state == head:
            # Served is read after the load-back folded the host hit into prefix_len.
            return "served" if int(req.prefix_len) >= head else "declined"
        if kv < head or end is None:
            return "nokv_sub" if getattr(req, "parent_session_id", None) else "nokv"
        return self._head_node_fate(end, head)

    def _head_node_fate(self, end_node_id, head: int) -> str:
        mamba = self.mamba
        tc = mamba.tree_core
        ct = mamba.component_type
        try:
            (path,) = tc.collect_path_info([end_node_id])
        except Exception:  # noqa: BLE001  (the matched node left the tree before admission)
            return "gone"
        for info in path:
            if info.path_end < head:
                continue
            if info.path_end > head:
                return "nonode"
            node_id = info.node_id
            if tc.get_component_device_value(node_id, ct) is not None:
                return "dev"
            if tc.component_has_host_value_only(node_id, ct):
                return "host"
            pins = mamba.branch_head_pins
            if node_id in pins:
                return "lost_" + (pins[node_id] or "unseen")
            if node_id in self.lost:
                return "lost_" + (self.lost[node_id] or "unseen")
            return "nopin"
        return "nonode"

    # ---- host state age ----

    @staticmethod
    def _slots(t) -> list:
        if t is None or t.device.type != "cpu":
            return []  # never read a device tensor
        return t.reshape(-1).tolist()

    def on_backup(self, comp_xfers) -> None:
        try:
            now = time.monotonic()
            for transfer in comp_xfers.get(ComponentType.MAMBA, ()):
                for slot in self._slots(transfer.host_indices):
                    self.born[slot] = now
        except Exception:  # noqa: BLE001
            self._err("backup")

    def on_host_free(self, tensors, cap: bool) -> None:
        try:
            now = time.monotonic()
            for t in tensors:
                for slot in self._slots(t):
                    born = self.born.pop(slot, None)
                    if cap:
                        self.cap_frees += 1
                    elif born is None:
                        self.unstamped += 1
                    elif len(self.ages) < self.MAX_AGES:
                        self.ages.append(now - born)
            self.tick()
        except Exception:  # noqa: BLE001
            self._err("free")

    # ---- window line ----

    def tick(self) -> None:
        now = time.monotonic()
        if now - self.t0 < self.LOG_EVERY_S:
            return
        secs, self.t0 = now - self.t0, now
        ages, self.ages = sorted(self.ages), []
        cap, self.cap_frees = self.cap_frees, 0
        unstamped, self.unstamped = self.unstamped, 0
        self.windows += 1
        if not self.log_rank:
            return

        def q(p: float) -> float:
            return round(ages[min(len(ages) - 1, int(p * len(ages)))], 1) if ages else -1.0

        stats = _mamba_branch_head_stats
        logger.info(
            "Mamba branch-head fate window: secs=%.1f fate=%s pins=%d reages=%d "
            "reage_noop=%d host_age_s={'n': %d, 'p10': %s, 'p50': %s, 'p90': %s, "
            "'max': %s} host_cap_frees=%d host_unstamped=%d errors=%d",
            secs,
            self.counts,
            len(self.mamba.branch_head_pins or ()),
            stats["reages"],
            stats["reage_noop"],
            len(ages),
            q(0.1),
            q(0.5),
            q(0.9),
            q(1.0),
            cap,
            unstamped,
            self.errors,
        )


if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.unified_cache.cache_action import (
        CacheAction,
        ComponentAction,
    )
    from sglang.srt.mem_cache.unified_radix_cache import (
        NodeId,
        UnifiedRadixCache,
        UnifiedTreeNode,
    )


class MambaComponent(TreeComponent):
    component_type = ComponentType.MAMBA
    k31_prev_state_hold = False  # SGLANG_K31_MAMBA_PREV_STATE_HOLD (set in __init__)
    k31_prev_prompt_end = False  # SGLANG_K31_MAMBA_PREV_STATE_HOLD_PROMPT_END (set in __init__)

    def __init__(self, cache: UnifiedRadixCache, params: CacheInitParams):
        from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

        assert isinstance(params.req_to_token_pool, HybridReqToTokenPool), (
            f"MambaComponent requires HybridReqToTokenPool, got {type(params.req_to_token_pool)}"
        )
        # Without the extra buffer only the sequence-end state exists, so a cached
        # state needs page 1; a disabled tree caches none.
        if not params.enable_mamba_extra_buffer and not params.disable:
            assert params.page_size == 1, (
                f"MambaComponent requires page_size=1 when mamba_extra_buffer is disabled, got {params.page_size}"
            )
        super().__init__(cache, params)
        self.mamba_cache_chunk_size = mamba_cache_chunk_size()
        # params.page_size is the tree page the allocator actually uses, already
        # widened by dcp_size, so it is the one grid a checkpoint depth can land on.
        self.mamba_checkpoint_grid = mamba_checkpoint_grid(params.page_size)
        self.mamba_max_states_per_path = get_exec().mamba.mamba_max_states_per_path
        # HiCache state
        self._mamba_pool_host = None  # set to host mamba pool when HiCache enabled
        # Node ids holding a branch-head state, kept by the per-path cap walk;
        # None when SGLANG_MAMBA_BRANCH_HEAD_TOKEN_IDS is unset.
        self.branch_head_pins: Optional[OrderedDict[NodeId, None]] = (
            OrderedDict()
            if mamba_branch_head_token_ids()
            and params.enable_mamba_extra_buffer
            and not params.disable
            else None
        )
        self._in_path_cap = False  # set while the per-path cap walk frees states
        self.branch_head_fate: Optional[MambaBranchHeadFate] = None
        self._branch_head_host_reage: Optional[bool] = None  # resolved at first use
        self._init_branch_head_words(getattr(params, "tp_cache_group", None))
        # SGLANG_K31_MAMBA_PREV_STATE_HOLD: the cap walk keeps the tip's nearest state ancestor.
        self.k31_prev_state_hold = (
            envs.SGLANG_K31_MAMBA_PREV_STATE_HOLD.get() and not params.disable
        )
        self.k31_prev_stats = dict.fromkeys(("holds", "kept", "hits_tree", "hits_key", "hit_tokens"), 0)
        self.k31_prev_held: OrderedDict = OrderedDict()  # kept node ids, bounded
        self.k31_prev_held_keys: OrderedDict = OrderedDict()  # their last page keys, bounded
        self.k31_prev_hit_rids: OrderedDict = OrderedDict()
        if self.k31_prev_state_hold:
            logger.info(
                "K31 prev-state hold: on (SGLANG_K31_MAMBA_PREV_STATE_HOLD=1): the per-path "
                "cap keeps the tip's nearest ancestor state beside the tip"
            )
        # SGLANG_K31_MAMBA_PREV_STATE_HOLD_PROMPT_END: the hold skips the inserting
        # request's own Mamba-locked node (the walk keeps it anyway) and chunk checkpoints,
        # and holds the nearest prompt-end state (node ids of earlier final inserts, bounded).
        self.k31_prev_prompt_end = (
            self.k31_prev_state_hold
            and envs.SGLANG_K31_MAMBA_PREV_STATE_HOLD_PROMPT_END.get()
        )
        self.k31_prompt_end_tips: OrderedDict = OrderedDict()
        self.k31_insert_lock_node: Optional[NodeId] = None  # set around a request's insert
        if self.k31_prev_prompt_end:
            self.k31_prev_stats.update(
                dict.fromkeys(("pe_holds", "pe_skip_locked", "pe_skip_chunk"), 0)
            )
            logger.info(
                "K31 prev-state hold: prompt-end mode on "
                "(SGLANG_K31_MAMBA_PREV_STATE_HOLD_PROMPT_END=1): the cap walk holds the "
                "nearest prompt-end state the inserting request has not locked, past chunk "
                "checkpoints"
            )

    def _init_branch_head_words(self, tp_group=None) -> None:
        """SGLANG_MAMBA_BRANCH_HEAD_HOST_REAGE and SGLANG_MAMBA_BRANCH_HEAD_FATE_STATS;
        both act only where branch heads are pinned."""
        reage = os.environ.get(BRANCH_HEAD_HOST_REAGE_ENV, "0") == "1"
        fate = os.environ.get(BRANCH_HEAD_FATE_STATS_ENV, "0") == "1"
        self._branch_head_host_reage = False if not reage else None
        self.branch_head_fate = None
        if self.branch_head_pins is None:
            for word, on in ((BRANCH_HEAD_HOST_REAGE_ENV, reage), (BRANCH_HEAD_FATE_STATS_ENV, fate)):
                if on:
                    logger.warning(
                        "Mamba branch-head snapshot: %s=1 requested but inactive: no "
                        "branch-head pins (SGLANG_MAMBA_BRANCH_HEAD_TOKEN_IDS unset, no "
                        "Mamba extra buffer, or the cache is disabled)",
                        word,
                    )
            self._branch_head_host_reage = False
            return
        if fate:
            try:
                log_rank = tp_group is None or torch.distributed.get_rank(group=tp_group) == 0
            except Exception:  # noqa: BLE001  (no process group: a single rank)
                log_rank = True
            self.branch_head_fate = MambaBranchHeadFate(self, log_rank)
            self.cache.branch_head_fate = self.branch_head_fate
            logger.info(
                "Mamba branch-head fate stats: on (%s=1), window line every %.0f s",
                BRANCH_HEAD_FATE_STATS_ENV,
                MambaBranchHeadFate.LOG_EVERY_S,
            )

    def _host_reage_enabled(self) -> bool:
        """Resolve SGLANG_MAMBA_BRANCH_HEAD_HOST_REAGE against the tree core once."""
        if self._branch_head_host_reage is None:
            tc = self.tree_core
            refresh = getattr(tc, "k31_refresh_session_path", None)
            supported = getattr(tc, "k31_session_refresh_supported", None)
            ok = refresh is not None and (supported is None or bool(supported()))
            self._branch_head_host_reage = ok
            if ok:
                logger.info(
                    "Mamba branch-head snapshot: host re-age on (%s=1), tree core %s",
                    BRANCH_HEAD_HOST_REAGE_ENV,
                    type(tc).__name__,
                )
            else:
                logger.warning(
                    "Mamba branch-head snapshot: %s=1 requested but inactive: %s has no "
                    "session-path refresh",
                    BRANCH_HEAD_HOST_REAGE_ENV,
                    type(tc).__name__,
                )
        return self._branch_head_host_reage

    def _reage_branch_head(self, node_id: NodeId, depth: int) -> None:
        """Move a host-only branch-head state to host MRU (H113 S3b's refresh)."""
        out = self.tree_core.k31_refresh_session_path(node_id)
        stats = _mamba_branch_head_stats
        if out is not None and out[1]:
            stats["reages"] += 1
            if stats["reages"] == 1 or stats["reages"] % 10000 == 0:
                logger.info(
                    "Mamba branch-head snapshot: host re-age at depth %d (reages=%d noop=%d)",
                    depth,
                    stats["reages"],
                    stats["reage_noop"],
                )
        else:
            stats["reage_noop"] += 1

    def note_branch_head_insert(
        self, *, req: Req, inserted_len: int, tail_node_id: NodeId
    ) -> None:
        """Remember the insert's tail when it ends at the request's branch head."""
        head = mamba_branch_head_len(req, self.mamba_checkpoint_grid)
        if head is None or head != inserted_len:
            return
        (path,) = self.tree_core.collect_path_info([tail_node_id])
        if not path or path[-1].path_end != head:
            return
        pins = self.branch_head_pins
        pins[tail_node_id] = None
        pins.move_to_end(tail_node_id)
        while len(pins) > _MAMBA_BRANCH_HEAD_MAX_PINS:
            pins.popitem(last=False)
        note_mamba_branch_head_event("pins", head)

    def _hold_branch_heads(self, tail_node_id: NodeId, held: list) -> None:
        """Mamba-lock the branch heads on the tail's path for one cap walk,
        appending each receipt to ``held`` as it is taken.

        The walk skips locked nodes in both tree cores; forks are kept anyway.
        """
        pins = self.branch_head_pins
        if not pins:
            return
        ct = self.component_type
        skip = tuple(c for c in self.cache.tree_components if c != ct)
        (path,) = self.tree_core.collect_path_info([tail_node_id])
        fate = self.branch_head_fate
        reage = self._branch_head_host_reage is not False and self._host_reage_enabled()
        for info in path:
            node_id = info.node_id
            if node_id == tail_node_id or node_id not in pins:
                continue
            on_device = self.tree_core.get_component_device_value(node_id, ct) is not None
            host_only = not on_device and self.tree_core.component_has_host_value_only(
                node_id, ct
            )
            if not (on_device or host_only):
                if fate is not None:
                    fate.note_lost(node_id, pins[node_id])
                del pins[node_id]
                continue
            if fate is not None:
                pins[node_id] = "dev" if on_device else "host"  # last tier seen
            if host_only and reage:
                self._reage_branch_head(node_id, info.path_end)
            if info.num_children != 1:
                continue
            receipt = self.tree_core.inc_lock_ref(node_id, skip_lock_components=skip)
            held.append((node_id, receipt.to_dec_params()))
            note_mamba_branch_head_event("holds", info.path_end)

    def _hold_prev_state(self, tail_node_id: NodeId, held: list) -> None:
        """Mamba-lock the tail's nearest ancestor that holds a state (device or host) for
        one cap walk, so the walk frees older states and keeps this one beside the tip.

        A fork or an already held node needs no lock: the walk skips both. "kept" counts
        holds on walks with more holders than the cap (the walk would have freed it).
        """
        ct = self.component_type
        (path,) = self.tree_core.collect_path_info([tail_node_id])
        holders, nearest = 0, None
        for info in reversed(path):
            if self.tree_core.get_component_device_value(
                info.node_id, ct
            ) is None and not self.tree_core.component_has_host_value_only(info.node_id, ct):
                continue
            holders += 1
            if nearest is None and info.node_id != tail_node_id:
                if not self.k31_prev_prompt_end or self._k31_prompt_end_holdable(info):
                    nearest = info
        if nearest is None:
            return
        node_id = nearest.node_id
        if nearest.num_children != 1 or any(node_id == h for h, _ in held):
            return
        skip = tuple(c for c in self.cache.tree_components if c != ct)
        receipt = self.tree_core.inc_lock_ref(node_id, skip_lock_components=skip)
        held.append((node_id, receipt.to_dec_params()))
        stats = self.k31_prev_stats
        stats["holds"] += 1
        if self.k31_prev_prompt_end:
            stats["pe_holds"] += 1
        if 0 <= self.mamba_max_states_per_path < holders:
            stats["kept"] += 1
            _k31_bounded_add(self.k31_prev_held, node_id)
            key = self.tree_core.get_last_hash_value(node_id)
            if key is not None:
                _k31_bounded_add(self.k31_prev_held_keys, key)
        if stats["holds"] == 1:
            logger.info("K31 prev-state hold: first hold at depth %d", nearest.path_end)
        elif stats["holds"] % 10000 == 0:
            logger.info("K31 prev-state hold: %s", dict(stats))

    def _k31_prompt_end_holdable(self, info) -> bool:
        """Prompt-end mode: a state ancestor the hold may take. The inserting request's
        Mamba-locked node is skipped (the walk keeps it), and so is every node not recorded
        as an earlier turn's prompt end (chunk checkpoints, branch heads). Only the insert's
        own lock is read: the Rust core exposes no per-node lock_ref, and both cores must
        choose the same node."""
        stats = self.k31_prev_stats
        node_id = info.node_id
        if node_id == self.k31_insert_lock_node:
            stats["pe_skip_locked"] += 1
            return False
        if node_id not in self.k31_prompt_end_tips:
            stats["pe_skip_chunk"] += 1
            return False
        return True

    def k31_note_prompt_end(self, node_id: NodeId) -> None:
        """Record a request's final insert tail (its prompt-end state) for prompt-end mode."""
        _k31_bounded_add(self.k31_prompt_end_tips, node_id)

    def k31_note_prev_state_key(self, key) -> None:
        """The last page key of a kept state that leaves host for L3 (its reload matches by key)."""
        _k31_bounded_add(self.k31_prev_held_keys, key)

    def k31_note_prev_state_match(self, *, rid: str, node_id: NodeId, tokens: int) -> None:
        """A request's state match landed on a kept turn-before state: by node id (still in the
        tree) or, after an L3 or host reload, by its last page key. Counted once per request."""
        if rid in self.k31_prev_hit_rids:
            return
        if node_id in self.k31_prev_held:
            kind = "hits_tree"
        else:
            key = self.tree_core.get_last_hash_value(node_id)
            if key is None or key not in self.k31_prev_held_keys:
                return
            kind = "hits_key"
        _k31_bounded_add(self.k31_prev_hit_rids, rid)
        self.k31_prev_stats[kind] += 1
        self.k31_prev_stats["hit_tokens"] += int(tokens)

    def _release_branch_heads(self, held: list) -> None:
        for node_id, params in held:
            self.tree_core.dec_lock_ref(node_id, params)

    def needs_incremental_backup(self, node: UnifiedTreeNode) -> bool:
        data = node.component_data[self.component_type]
        return data.value is not None and data.host_value is None

    def _inc_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        cd = leaf.component_data[self.component_type]
        cd.session_ref += 1
        if cd.session_ref == 1:
            self._refresh_session_partition(leaf)

    def _dec_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        cd = leaf.component_data[self.component_type]
        assert cd.session_ref > 0
        cd.session_ref -= 1
        if cd.session_ref == 0:
            self._refresh_session_partition(leaf)

    def _advance_session_coverage(
        self,
        session_id: str,
        leaf: UnifiedTreeNode,
        old_ancestor: Optional[UnifiedTreeNode],
    ) -> None:
        self._inc_session_coverage(session_id, leaf)
        if old_ancestor is not None:
            self._dec_session_coverage(session_id, old_ancestor)

    def _recede_session_coverage(
        self,
        session_id: str,
        leaf: UnifiedTreeNode,
        fallback: Optional[UnifiedTreeNode],
    ) -> None:
        self._dec_session_coverage(session_id, leaf)
        if fallback is not None:
            self._inc_session_coverage(session_id, fallback)

    def refresh_lru(
        self,
        phase: LRURefreshPhase,
        node: UnifiedTreeNode,
        root_node: UnifiedTreeNode,
    ) -> None:
        # A match consumes only best_match_node's mamba state (cf. inc_lock_ref,
        # which locks just this node's mamba value), unlike Full whose whole matched
        # path is reused as prefix. Refreshing ancestors would keep a whole session's
        # states adjacent in the mamba LRU and evict cold sessions wholesale, so touch
        # only the used state. New leaf states enter the LRU via
        # commit_insert_component_data, so the insert walk (WALKDOWN) is a no-op here.
        ct = self.component_type
        match phase:
            case LRURefreshPhase.WALKDOWN:
                return
            case LRURefreshPhase.MATCH_END:
                if node.component_data[ct].value is not None:
                    self.tree_core.lru_lists[ct].reset_node_mru(node)
            case LRURefreshPhase.INSERT_END:
                return
            case _:
                raise ValueError(f"Unknown LRURefreshPhase: {phase}")

    def create_match_validator(
        self, match_device_only: bool = False
    ) -> Callable[[UnifiedTreeNode], bool]:
        ct = self.component_type
        if match_device_only:
            return lambda node: node.component_data[ct].value is not None

        # HiCache: evicted + backuped (host_value present) is also a valid match
        return lambda node: (
            node.component_data[ct].value is not None
            or node.component_data[ct].host_value is not None
        )

    def finalize_match_result_in_tree_core(
        self,
        result: MatchResult,
        params: MatchPrefixParams,
        value_chunks: list[torch.Tensor],
        best_value_len: int,
    ) -> MatchResult:
        last_node = result.best_match_node

        mamba_boundary_len = result.device_prefix_len + result.host_hit_length

        # Full KV may extend beyond the latest reusable Mamba state. The branching
        # point is the last Mamba-cache-chunk-aligned position within the Full-KV hit
        # that lies beyond the current Mamba boundary. With HiCache, incremental
        # persistence of a new branching state is currently write-through only;
        # write-back eviction may discard the device-only state.
        aligned_seqlen = (
            result.full_kv_hit_length // self.mamba_checkpoint_grid
        ) * self.mamba_checkpoint_grid
        branching_seqlen = (
            aligned_seqlen if aligned_seqlen > mamba_boundary_len else None
        )

        # HiCache: if mamba was evicted from device but has host backup,
        # ensure mamba_host_hit_length >= 1 so load_back is triggered.
        if self.has_host_value_only(last_node):
            result = result._replace(
                mamba_host_hit_length=max(result.mamba_host_hit_length, 1)
            )

        return result._replace(mamba_branching_seqlen=branching_seqlen)

    def finalize_match_result_in_cache(
        self, params: MatchPrefixParams, result: MatchResult
    ) -> MatchResult:
        # Copy-on-write the matched device mamba state into a per-request slot.
        if not params.cow_mamba:
            return result
        src_index = self.tree_core.get_component_device_value(
            result.best_match_node, self.component_type
        )
        if src_index is None:
            # A source from an earlier match of an unadmitted request may have
            # been evicted and its slot reused since; never carry it over.
            if params.req is not None:
                params.req.kv.mamba_cow_src_index = None
            return result
        req = params.req
        assert req is not None
        if not req.kv.holds_mamba:
            dst_index = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
            if dst_index is None:
                # Pin the window via inc/dec_lock_ref so evict's SWA release
                # stops at this request's window boundary instead of walking to
                # root and over-decrementing locks held by other requests.
                lock_result = self.cache.inc_lock_ref(result.best_match_node)
                self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
                dst_index = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
                self.cache.dec_lock_ref(
                    result.best_match_node, lock_result.to_dec_params()
                )
                assert dst_index is not None, "Can not alloc mamba cache"
            req.kv.mamba_pool_idx = dst_index[0]
        req.kv.mamba_cow_src_index = src_index
        req.kv.mamba_needs_clear = False
        return result

    def commit_insert_component_data(
        self,
        node: UnifiedTreeNode,
        is_new_leaf: bool,
        params: InsertParams,
        result: InsertResult,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        assert params.mamba_value is not None
        if is_new_leaf:
            node.component_data[self.component_type].value = params.mamba_value
            self.tree_core.lru_lists[self.component_type].insert_mru(node)
            self.tree_core.component_evictable_size_[self.component_type] += (
                self.reclaimable_value_len(node)
            )
            self._emit_excess_path_states_eviction(node, cache_actions)
            return
        if node.component_data[self.component_type].value is None:
            self.tree_core.set_component_device_value(
                node.id, self.component_type, params.mamba_value
            )
            node.last_access_time = get_and_increase_time_counter()
            self._emit_excess_path_states_eviction(node, cache_actions)
            return
        self.tree_core.lru_lists[self.component_type].reset_node_mru(node)
        node.last_access_time = get_and_increase_time_counter()
        result.mamba_exist = True

    def _emit_excess_path_states_eviction(
        self,
        tail: UnifiedTreeNode,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Defer the path-cap eviction so it runs after the insert's BackupKV."""
        if self.mamba_max_states_per_path < 0:
            return
        cache_actions.append(MambaEvictExcessPathStates(tail.id))

    def _evict_excess_path_states(
        self,
        tail: UnifiedTreeNode,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Evict shallow eligible device checkpoints beyond the path cap.

        Full KV and any existing host backup are retained. The tail, forks,
        locked nodes (including a pending backup chain's write-through locks),
        and device leaves are preserved, so the cap is a best-effort soft
        limit. Freed slots are collected into the caller's dicts. Under K31
        capH (the Rust core's twin), host copies count against the cap and are
        freed too, except those a lock or an in-flight copy pins.
        With ``mamba_path_cap_counts_host`` (capH off) the same holds.
        """
        cap = self.mamba_max_states_per_path
        if cap < 0:
            return

        ct = self.component_type
        cap_host = getattr(self.tree_core, "_k31_caph", False)
        count_host = self.tree_core.mamba_path_cap_counts_host
        holders = []
        node = tail
        while node is not None and node is not self.tree_core.root_node:
            cd = node.component_data[ct]
            if cd.value is not None or (
                (cap_host or count_host) and cd.host_value is not None
            ):
                holders.append(node)
            node = node.parent

        excess = len(holders) - cap
        if excess <= 0:
            return
        if cap_host:
            self.tree_core._k31_caph_stats[0] += 1

        tracker = {component: 0 for component in self.cache.tree_components}
        for node in reversed(holders):
            if excess <= 0 or node is tail:
                break
            if node.component_data[ct].lock_ref > 0 or len(node.children) != 1:
                continue
            if node in self.tree_core.evictable_device_leaves:
                continue
            if not cap_host:
                cd = node.component_data[ct]
                free_host = (
                    count_host
                    and cd.host_value is not None
                    and cd.host_lock_ref == 0
                    and node.write_through_pending_id is None
                    and node.load_back_pending_id is None
                )
                has_device = cd.value is not None
                if not has_device and not free_host:
                    continue
                if has_device:
                    self.tree_core._evict_component_and_detach_lru(
                        node,
                        self,
                        device_frees,
                        host_frees,
                        target=EvictLayer.DEVICE,
                        tracker=tracker,
                        cache_actions=cache_actions,
                    )
                    self.tree_core._cascade_evict(
                        node,
                        self,
                        tracker,
                        device_frees,
                        host_frees,
                        cache_actions=cache_actions,
                    )
                if free_host:
                    self.tree_core._evict_component_and_detach_lru(
                        node,
                        self,
                        device_frees,
                        host_frees,
                        target=EvictLayer.HOST,
                        tracker=tracker,
                        cache_actions=cache_actions,
                    )
                    self.tree_core._cascade_evict(
                        node,
                        self,
                        tracker,
                        device_frees,
                        host_frees,
                        cache_actions=cache_actions,
                        target=EvictLayer.HOST,
                    )
                excess -= 1
                continue
            had_device = node.component_data[ct].value is not None
            if had_device:
                self.tree_core._evict_component_and_detach_lru(
                    node,
                    self,
                    device_frees,
                    host_frees,
                    target=EvictLayer.DEVICE,
                    tracker=tracker,
                    cache_actions=cache_actions,
                )
                self.tree_core._cascade_evict(
                    node,
                    self,
                    tracker,
                    device_frees,
                    host_frees,
                    cache_actions=cache_actions,
                )
            host_freed = cap_host and self._k31_free_superseded_host_state(
                node, not had_device, tracker, device_frees, host_frees, cache_actions
            )
            if had_device or host_freed:
                excess -= 1

    def _k31_free_superseded_host_state(
        self,
        node: UnifiedTreeNode,
        host_only: bool,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> bool:
        """K31 capH: free the host copy as the host walk frees an internal one.

        A host lock, a session pin, a load-back, or a pending or queued D->H
        copy keeps it (the copy may still be read or written).
        """
        cd = node.component_data[self.component_type]
        if cd.host_value is None:
            return False
        stats = self.tree_core._k31_caph_stats
        if (
            cd.host_lock_ref > 0
            or cd.session_ref > 0
            or node.load_back_pending_id is not None
            or node.write_through_pending_id is not None
            or node.write_back_queued
        ):
            stats[3] += 1
            return False
        self.tree_core._evict_component_and_detach_lru(
            node,
            self,
            target=EvictLayer.HOST,
            tracker=tracker,
            device_frees=device_frees,
            host_frees=host_frees,
            cache_actions=cache_actions,
        )
        self.tree_core._cascade_evict(
            node,
            self,
            tracker,
            device_frees=device_frees,
            host_frees=host_frees,
            target=EvictLayer.HOST,
            cache_actions=cache_actions,
        )
        stats[1] += 1
        if host_only:
            stats[2] += 1
        return True

    def redistribute_on_node_split(
        self, new_parent: UnifiedTreeNode, child: UnifiedTreeNode
    ):
        ct = self.component_type
        new_parent.component_data[ct].value = None
        new_parent.component_data[ct].lock_ref = 0
        new_parent.component_data[ct].session_ref = 0
        new_parent.component_data[ct].session_ids = None
        # HiCache: mamba host_value stays on child (mamba = leaf-only data)
        new_parent.component_data[ct].host_value = None
        new_parent.component_data[ct].host_lock_ref = 0

    def evict_component(
        self,
        node: UnifiedTreeNode,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
        target: EvictLayer = EvictLayer.DEVICE,
    ) -> tuple[int, int]:
        cd = node.component_data[self.component_type]
        freed = 0
        host_freed = 0

        # Device layer
        if EvictLayer.DEVICE in target and cd.value is not None:
            device_frees[self.component_type].append(cd.value)
            freed = self.reclaimable_value_len(node)
            self.tree_core.component_evictable_size_[self.component_type] -= freed
            cd.value = None

        # Host layer
        host_lru = self.tree_core.host_lru_lists[self.component_type]
        if EvictLayer.HOST in target and cd.host_value is not None:
            host_freed = len(cd.host_value)
            host_frees[self.component_type].append(cd.host_value)
            cd.host_value = None
            if host_lru.in_list(node):
                host_lru.remove_node(node)

        # After device tombstone: if only host_value remains, insert into host LRU
        if (
            target is EvictLayer.DEVICE
            and cd.value is None
            and cd.host_value is not None
        ):
            if not host_lru.in_list(node):
                host_lru.insert_mru(node)

        return freed, host_freed

    def _evict_device_start(self, request_cnt: int) -> None:
        """Begin the device-eviction walk from this component's LRU cursor."""
        self._evict_device_request_cnt = request_cnt
        if self.tree_core.enable_session_radix_cache:
            lru = self.tree_core.lru_lists[self.component_type]
            lru.cursor_begin()
            self._evict_device_cursor = lru.cursor_next()
        else:
            self._evict_device_cursor = self.tree_core.lru_lists[
                self.component_type
            ].get_lru_no_lock()

    def _evict_device_next_node(
        self,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> NodeId | InternalStateBackup | None:
        """Advance one device-eviction step and return a leaf, if selected.

        An internal tombstone is one complete step so the caller can apply its
        pending frees and recheck allocator capacity before the next mutation.
        If the previous node's eviction removed the cursor, the walk resumes
        from the partition sentinel with session refs on, else it restarts at
        the LRU tail.
        """
        ct = self.component_type
        lru = self.tree_core.lru_lists[ct]
        enabled = self.tree_core.enable_session_radix_cache
        if self._evict_device_cursor is not None and not lru.in_list(
            self._evict_device_cursor
        ):
            self._evict_device_cursor = (
                lru.cursor_next() if enabled else lru.get_lru_no_lock()
            )
        if (
            tracker[ct] >= self._evict_device_request_cnt
            or self._evict_device_cursor is None
            or not lru.in_list(self._evict_device_cursor)
        ):
            return None

        x = self._evict_device_cursor
        assert x.component_data[ct].value is not None
        if x in self.tree_core.evictable_device_leaves and (
            not enabled or self._can_evict_leaf_atomically(x)
        ):
            self._evict_device_cursor = (
                lru.cursor_next() if enabled else lru.get_prev_no_lock(x)
            )
            return x.id
        if not enabled:
            self._evict_device_cursor = lru.get_prev_no_lock(x)
        cd = x.component_data[ct]
        if (
            self.tree_core.enable_hicache
            and self.tree_core.is_write_back
            and cd.host_value is None
            and (
                getattr(self.tree_core, "_k31_wb_keep_state", False)
                or not x.backuped
            )
            and x.component_data[BASE_COMPONENT_TYPE].value is not None
        ):
            # Keep the state live until the controller has attempted its host
            # backup. Session cursors advance after the resumed tombstone.
            # With _k31_wb_keep_state (sgl-project/sglang#50841) a backed-up
            # node's state is backed up too: backuped covers Full KV only.
            return InternalStateBackup(node_id=x.id, num_tokens=1)
        self.tree_core._evict_component_and_detach_lru(
            x,
            self,
            target=EvictLayer.DEVICE,
            tracker=tracker,
            device_frees=device_frees,
            host_frees=host_frees,
            cache_actions=cache_actions,
        )
        self.tree_core._cascade_evict(
            x,
            self,
            tracker,
            device_frees=device_frees,
            host_frees=host_frees,
            cache_actions=cache_actions,
        )
        if enabled:
            self._evict_device_cursor = lru.cursor_next()
        return None

    def _evict_device_end(self) -> None:
        """Clear the device-eviction walk cursor state."""
        if self.tree_core.enable_session_radix_cache:
            self.tree_core.lru_lists[self.component_type].cursor_end()
        self._evict_device_cursor = None

    def acquire_component_lock(
        self,
        node: UnifiedTreeNode,
        result: IncLockRefResult,
        lock_host: bool = False,
    ) -> IncLockRefResult:
        ct = self.component_type
        if node is self.tree_core.root_node:
            return result
        cd = node.component_data[ct]
        value = cd.host_value if lock_host else cd.value
        # Tombstones are counted too; ledger/LRU track only data-bearing
        # nodes (a value materialized under lock is credited to protected
        # at the materialization site).
        if lock_host:
            if cd.host_lock_ref == 0 and value is not None:
                host_lru = self.tree_core.host_lru_lists[ct]
                if host_lru.in_list(node):
                    host_lru.remove_node(node)
            cd.host_lock_ref += 1
        else:
            if cd.lock_ref == 0 and value is not None:
                vlen = self.reclaimable_value_len(node)
                self.tree_core.component_evictable_size_[ct] -= vlen
                self.tree_core.component_protected_size_[ct] += vlen
            cd.lock_ref += 1
        return result

    def release_component_lock(
        self,
        node: UnifiedTreeNode,
        params: DecLockRefParams,
        lock_host: bool = False,
    ) -> None:
        ct = self.component_type
        if node is self.tree_core.root_node:
            return
        cd = node.component_data[ct]

        value = cd.host_value if lock_host else cd.value
        if lock_host:
            assert cd.host_lock_ref > 0, (
                f"Mamba release hit host_lock_ref=0 on node {node.id}"
            )
            cd.host_lock_ref -= 1
            if cd.host_lock_ref == 0:
                if cd.value is None and cd.host_value is not None:
                    host_lru = self.tree_core.host_lru_lists[ct]
                    if not host_lru.in_list(node):
                        host_lru.insert_mru(node)
                self.tree_core._update_evictable_leaf_sets(node)
            return

        assert cd.lock_ref > 0, f"Mamba release hit lock_ref=0 on node {node.id}"
        if cd.lock_ref == 1 and value is not None:
            vlen = self.reclaimable_value_len(node)
            self.tree_core.component_evictable_size_[ct] += vlen
            self.tree_core.component_protected_size_[ct] -= vlen
        cd.lock_ref -= 1
        if cd.lock_ref == 0:
            self.tree_core._update_evictable_leaf_sets(node)

    def _try_alloc_mamba_slot(
        self, req: Optional[Req] = None
    ) -> Optional[torch.Tensor]:
        """Allocate a slot after eviction, or return None if all states are locked."""
        slot = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
        if slot is None:
            if req is not None and get_exec().mamba.enable_mamba_extra_buffer_lazy:
                lock = req.lock
                ct = self.component_type
                if (
                    lock is not None
                    and not lock.swa_released
                    and ct not in lock.receipt.skipped_lock_components
                ):
                    # Prefill has consumed the COW source; retain only its KV locks.
                    self.cache.dec_lock_ref(
                        lock.node,
                        replace(
                            lock.receipt,
                            skipped_lock_components=tuple(
                                c for c in self.cache.tree_components if c != ct
                            ),
                        ),
                    )
                    lock.receipt.skipped_lock_components += (ct,)
            self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
            slot = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
        return slot

    def _alloc_mamba_slot(self, req: Optional[Req] = None) -> torch.Tensor:
        """Allocate a slot required for request state or load-back."""
        slot = self._try_alloc_mamba_slot(req)
        assert slot is not None, "Can not alloc mamba cache"
        return slot

    @property
    def int8_ckpt_pool(self):
        return getattr(self.cache.req_to_token_pool, "mamba_ckpt_pool", None)

    def _alloc_int8_ckpt_slot(self) -> torch.Tensor:
        slot = self.int8_ckpt_pool.alloc(1)
        if slot is None:
            self.cache.evict(EvictParams(num_tokens=0, mamba_num=1))
            slot = self.int8_ckpt_pool.alloc(1)
            assert slot is not None, "Can not alloc int8 mamba checkpoint slot"
        return slot

    def _commit_int8_checkpoint(self, active_slots: torch.Tensor) -> torch.Tensor:
        ckpt_slot = self._alloc_int8_ckpt_slot()
        self.int8_ckpt_pool.store_from_active(
            self.cache.req_to_token_pool.mamba_pool,
            active_slots.view(-1),
            ckpt_slot,
        )
        return ckpt_slot

    def _free_mamba_value(self, mamba_value: torch.Tensor) -> None:
        if self.int8_ckpt_pool is not None:
            self.int8_ckpt_pool.free(mamba_value)
        else:
            self.cache.req_to_token_pool.mamba_allocator.free(mamba_value)

    def _select_finished_checkpoint(
        self, req: Req, token_ids_len: int
    ) -> Optional[tuple[int, int]]:
        # None means donate nothing, not "no slot found".
        pool = self.cache.req_to_token_pool
        keep_idx = pool.get_mamba_ping_pong_keep_idx(req)
        cache_len = req.kv.mamba_last_track_seqlen or 0

        if cache_len <= token_ids_len:
            return cache_len, keep_idx

        # Overshoot: the latest state ran past the key. The other slot always
        # holds a tensor; only this seqlen says whether a key can name it.
        previous_cache_len = req.kv.mamba_prev_track_seqlen
        if (
            pool.mamba_ping_pong_track_buffer_size != 2
            or previous_cache_len is None
            or previous_cache_len > token_ids_len
        ):
            return None
        return previous_cache_len, pool.get_mamba_ping_pong_other_idx(keep_idx)

    @staticmethod
    def _skip_chunk_checkpoint(req: Req, cache_len: int) -> bool:
        """SGLANG_MAMBA_CHUNK_CKPT: none skips every mid-prefill chunk state, last
        keeps only the one whose remaining input fits in one more chunk. A state the
        forward tracked at the branching point is a fork checkpoint, not a chunk
        state, and is always kept."""
        mode = envs.SGLANG_MAMBA_CHUNK_CKPT.get()
        remaining = len(req.origin_input_ids) - req.extend_end
        if mode == "all" or remaining <= 0:  # the input end or a decode checkpoint
            return False
        if cache_len == req.mamba_branching_seqlen:
            return False
        if mode == "none":
            return True
        assert mode == "last", f"SGLANG_MAMBA_CHUNK_CKPT={mode!r}: all, none or last"
        return remaining > get_schedule().chunked_prefill_size

    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> Optional[int]:
        if self.cache.enable_mamba_extra_buffer:
            cache_len = req.kv.mamba_last_track_seqlen
        else:
            cache_len = token_ids_len
            # ReplaySSM (no_buffer): `temporal[slot]` lags the live state by the
            # slot's unflushed ring depth (`write_pos`), so on request finish cap
            # the donate to the last flush boundary (where temporal is current)
            # and reset the cursor, keeping the donated checkpoint consistent with
            # its key length. page_size is asserted == 1, so no realign.
            if is_finished:
                write_pos_buf = (
                    self.cache.req_to_token_pool.mamba_pool.replayssm_write_pos
                )
                if write_pos_buf is not None:
                    cache_len -= int(write_pos_buf[req.kv.mamba_pool_idx].item())
                    write_pos_buf[req.kv.mamba_pool_idx] = 0

        if is_finished:
            if cache_len is None:
                cache_len = 0
            if self.cache.enable_mamba_extra_buffer:
                checkpoint = self._select_finished_checkpoint(req, token_ids_len)
                if checkpoint is None:
                    return 0
                cache_len, keep_idx = checkpoint
                insert_params.mamba_keep_idx = keep_idx
                active_value = (
                    req.kv.mamba_ping_pong_track_buffer[keep_idx].unsqueeze(-1).clone()
                )
            else:
                active_value = req.kv.mamba_pool_idx.unsqueeze(-1).clone()
            if self.int8_ckpt_pool is not None:
                insert_params.mamba_value = self._commit_int8_checkpoint(active_value)
            else:
                insert_params.mamba_value = active_value
            return cache_len
        else:
            if cache_len is None or self._skip_chunk_checkpoint(req, cache_len):
                return 0
            # Donate the mamba index to the radix cache instead of copying.
            if self.int8_ckpt_pool is not None:
                if self.cache.enable_mamba_extra_buffer:
                    new_slot = self._try_alloc_mamba_slot(req)
                    if new_slot is None:
                        _k31_note_skipped_donation(req)
                        return 0
                    src_active = (
                        self.cache.req_to_token_pool.donate_mamba_ping_pong_slot(
                            req, new_slot
                        )
                    )
                    mamba_value_donated = self._commit_int8_checkpoint(src_active)
                    self.cache.req_to_token_pool.mamba_allocator.free(src_active)
                else:
                    mamba_value_donated = self._commit_int8_checkpoint(
                        req.kv.mamba_pool_idx.view(-1)
                    )
            elif self.cache.enable_mamba_extra_buffer:
                new_slot = self._try_alloc_mamba_slot(req)
                if new_slot is None:
                    _k31_note_skipped_donation(req)
                    return 0
                mamba_value_donated = (
                    self.cache.req_to_token_pool.donate_mamba_ping_pong_slot(
                        req, new_slot
                    )
                )
            else:
                mamba_value_donated = self._try_alloc_mamba_slot(req)
                if mamba_value_donated is None:
                    _k31_note_skipped_donation(req)
                    return 0
                # mamba_pool is a pure PHYSICAL store; translate both slot ids
                # virtual->physical (identity for the non-unified memory pool) first.
                translate = self.cache.req_to_token_pool.translate_mamba_indices
                self.cache.req_to_token_pool.mamba_pool.copy_from(
                    translate(req.kv.mamba_pool_idx.unsqueeze(0)),
                    translate(mamba_value_donated),
                )
            insert_params.mamba_value = mamba_value_donated
            return cache_len

    def cleanup_after_caching_req(
        self,
        req: Req,
        is_finished: bool,
        insert_result: Optional[InsertResult] = None,
        insert_params: Optional[InsertParams] = None,
    ) -> None:
        if is_finished:
            mamba_value_inserted = (
                insert_result is not None and not insert_result.mamba_exist
            )
            pool = self.cache.req_to_token_pool

            if self.int8_ckpt_pool is not None:
                insert_value_unused = (
                    not mamba_value_inserted
                    and insert_params is not None
                    and insert_params.mamba_value is not None
                )
                if insert_value_unused:
                    self._free_mamba_value(insert_params.mamba_value)
                pool.free_mamba_cache(req)
                return

            if self.cache.enable_mamba_extra_buffer:
                # Keep the slot prepare picked, so cleanup cannot pick another.
                prepared_keep_idx = (
                    insert_params.mamba_keep_idx if insert_params is not None else None
                )
                keep_idx = prepared_keep_idx if mamba_value_inserted else None
                pool.free_mamba_cache(
                    req, mamba_ping_pong_track_buffer_to_keep=keep_idx
                )
                return

            if not mamba_value_inserted:
                pool.free_mamba_cache(req)
        else:
            if insert_params.mamba_value is not None and (
                insert_result is None or insert_result.mamba_exist
            ):
                self._free_mamba_value(insert_params.mamba_value)
            req.kv.mamba_last_track_seqlen = None
            req.kv.mamba_prev_track_seqlen = None

    def build_external_linker_transfer(
        self,
        phase: LinkerTransferPhase,
        node: Optional[UnifiedTreeNode],
        keys: Optional[Sequence[str]],
    ) -> Optional[PoolTransfer]:
        if phase == LinkerTransferPhase.OFFLOAD:
            if node is None or not node.hash_value:
                return None
            value = node.component_data[self.component_type].value
            if value is None:
                return None
            # One state per node, valid only at the node's end boundary.
            return PoolTransfer(
                name=PoolName.MAMBA,
                device_indices=value,
                keys=[node.hash_value[-1]],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )

        if not keys:
            return None

        transfer = PoolTransfer(
            name=PoolName.MAMBA,
            keys=[keys[-1]],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        if phase == LinkerTransferPhase.LOAD:
            transfer.device_indices = self._alloc_mamba_slot()
        return transfer

    def update_external_linker_load(
        self,
        phase: ExternalLinkerLoadPhase,
        req: Req,
        full_transfer: PoolTransfer,
        transfer: PoolTransfer,
        prefix_len: int,
    ) -> Optional[PoolTransfer]:
        pool = self.cache.req_to_token_pool
        if phase == ExternalLinkerLoadPhase.ABORT:
            pool.mamba_allocator.free(transfer.device_indices)
            return None

        assert phase == ExternalLinkerLoadPhase.PREPARE
        if req.kv.holds_mamba:
            pool.mamba_allocator.free(req.kv.mamba_pool_idx.unsqueeze(0))
        # The layer-gated load writes the request's private state directly.
        req.kv.mamba_pool_idx = transfer.device_indices[0]
        self._adopt_loaded_state(req)
        return transfer

    def _adopt_loaded_state(self, req: Req) -> None:
        # A loaded state supersedes the replay cursor and the deferred CoW/clear.
        pool = self.cache.req_to_token_pool
        write_pos = pool.mamba_pool.replayssm_write_pos
        if write_pos is not None:
            slot = req.kv.mamba_pool_idx.unsqueeze(0)
            write_pos[pool.translate_mamba_indices(slot)] = 0
        req.kv.mamba_cow_src_index = None
        req.kv.mamba_needs_clear = False

    # ---- HiCache Hooks ----

    def prepare_load_back(
        self,
        node_id: NodeId,
        *,
        req: Optional[Req] = None,
    ) -> PrepareLoadBackResult:
        if (
            req is None
            or req.kv.holds_mamba
            or not self.tree_core.component_has_host_value_only(
                node_id, self.component_type
            )
        ):
            return PrepareLoadBackResult()
        dst = self._alloc_request_state_slot(req)
        assert dst is not None, "Cannot alloc mamba for load_back"
        return PrepareLoadBackResult(allocated_mamba_slot=dst)

    def _alloc_request_state_slot(self, req: Req) -> Optional[torch.Tensor]:
        dst = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
        if dst is None:
            self.cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
            dst = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
        if dst is not None:
            req.kv.mamba_pool_idx = dst[0]
        return dst

    def finalize_load_back(
        self, req: Optional[Req], prep: PrepareLoadBackResult, success: bool
    ) -> None:
        if success or req is None:
            return
        # A refused load-back leaves req at its device anchor (req.last_node), which
        # holds a device state unless it is the root: extend from that state.
        anchor_state = (
            None
            if req.last_node is None
            else self.tree_core.get_component_device_value(
                req.last_node, self.component_type
            )
        )
        if anchor_state is not None:
            if self.cache._mamba_demote_watch and req.mamba_host_hit_length > 0:
                self.cache.mamba_retention_counts["lb_refused_nonzero_prefix"] += 1
            # The deferred CoW fills prepare's slot, or the one allocated at admission.
            req.kv.mamba_cow_src_index = anchor_state
            req.kv.mamba_needs_clear = False
            return
        req.kv.mamba_cow_src_index = None
        # The H->D copy never ran: return the slot prepare allocated; a slot the
        # request already held starts cleared, as a prefix at the root does.
        if prep.allocated_mamba_slot is not None:
            self.cache.req_to_token_pool.mamba_allocator.free(prep.allocated_mamba_slot)
            req.kv.mamba_pool_idx = None
        elif req.kv.holds_mamba:
            req.kv.mamba_needs_clear = True

    def prepare_buffer_load_back(
        self, req: Req, staged: list[PoolTransfer]
    ) -> Optional[BufferLoadBackContext]:
        node_copy = next((t for t in staged if t.name == PoolName.MAMBA), None)
        assert (
            node_copy is not None
            and node_copy.host_indices is not None
            and node_copy.host_indices.numel() == 1
        ), "Mamba buffer load-back requires one staged checkpoint"
        prep = PrepareLoadBackResult()
        if not req.kv.holds_mamba:
            dst = self._alloc_request_state_slot(req)
            if dst is None:
                return None
            prep = PrepareLoadBackResult(allocated_mamba_slot=dst)
        return _MambaBufferLoadBackContext(self, req, node_copy, prep)

    def prepare_prefetch(
        self,
        node_id: NodeId,
        *,
        prefetch_tokens: int = 0,
    ) -> PreparePrefetchResult:
        # One state slot per fetch, allocated once the hit is known.
        return PreparePrefetchResult(staging_tokens=1)

    def alloc_prefetch_staging(self, num_tokens: int) -> Optional[torch.Tensor]:
        host_indices = self._mamba_pool_host.alloc(num_tokens)
        if host_indices is None:
            self.cache.evict_host(num_tokens, ComponentType.MAMBA)
            host_indices = self._mamba_pool_host.alloc(num_tokens)
        return host_indices

    def build_hicache_transfers(
        self,
        node: UnifiedTreeNode,
        phase: CacheTransferPhase,
        *,
        mamba_pool_idx: Optional[torch.Tensor] = None,
        host_indices: Optional[torch.Tensor] = None,
        token_ids: Optional[Sequence[int]] = None,
        prefetch_tokens: int = 0,
        staging_tokens: int = 0,
        last_hash: Optional[str] = None,
    ) -> Optional[list[PoolTransfer]]:
        ct = self.component_type

        if phase == CacheTransferPhase.BACKUP_HOST:
            cd = node.component_data[ct]
            if cd.value is None:
                return None
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    device_indices=cd.value,
                )
            ]

        if phase == CacheTransferPhase.LOAD_BACK:
            transfers: list[PoolTransfer] = []

            cd = node.component_data[ct]
            if cd.value is not None:
                return None

            # restore single node if host_value exists
            if cd.host_value is not None and cd.value is None:
                transfers.append(
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=cd.host_value,
                        nodes_to_load=[node.id],
                    )
                )

            # Per-request mamba CoW: H→D copy into the request's device slot pre-allocated on the caller side.
            cd = node.component_data[ct]
            if mamba_pool_idx is not None and cd.host_value is not None:
                transfers.append(
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=cd.host_value,
                        device_indices=mamba_pool_idx.unsqueeze(0),
                    )
                )

            return transfers if transfers else None

        if phase == CacheTransferPhase.BACKUP_STORAGE:
            cd = node.component_data[ct]
            if cd.host_value is None or not node.hash_value:
                return None
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=cd.host_value,
                    keys=[node.hash_value[-1]],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]

        if phase == CacheTransferPhase.PREFETCH:
            if staging_tokens == 0:
                return None
            # Staging is allocated once the hit is known; the placeholder key
            # carries the single trailing page this pool loads.
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    keys=["__placeholder__"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]

        return None

    def commit_hicache_transfer(
        self,
        node: UnifiedTreeNode,
        phase: CacheTransferPhase,
        transfers: list[PoolTransfer] = (),
        *,
        cache_actions: list[CacheAction | ComponentAction],
        insert_result: Optional[InsertResult] = None,
        pool_storage_result: Optional[PoolTransferResult] = None,
    ) -> None:
        ct = self.component_type

        if phase == CacheTransferPhase.BACKUP_HOST:
            if transfers and transfers[0].host_indices is not None:
                cd = node.component_data[ct]
                if cd.host_value is None:
                    cd.host_value = transfers[0].host_indices.clone()

        elif phase == CacheTransferPhase.LOAD_BACK:
            if not transfers:
                return
            transfer = transfers[0]
            if transfer.device_indices is not None:
                # The materialization primitive owns the ledger/LRU moves,
                # including crediting protected when restored under lock.
                self.tree_core.set_component_device_value(
                    node.id, ct, transfer.device_indices.clone()
                )

        elif phase == CacheTransferPhase.PREFETCH:
            if not transfers:
                return
            transfer = transfers[0]
            host_indices = transfer.host_indices
            loaded = (
                pool_storage_result is not None
                and pool_storage_result.extra_pool_hit_pages.get(PoolName.MAMBA, 0) >= 1
            )
            target_node = (
                self.tree_core.node_by_id(insert_result.inserted_host_node)
                if insert_result is not None
                and insert_result.inserted_host_node is not None
                else None
            )
            if (
                host_indices is None
                or target_node is None
                or not loaded
                or target_node.component_data[ct].host_value is not None
            ):
                cache_actions.append(
                    FreeComponentHostSlot(
                        [host_indices], component_type=ComponentType.MAMBA
                    )
                )
                if insert_result is not None:
                    insert_result.mamba_exist = True
                return

            target_node.component_data[ct].host_value = host_indices.clone()
            if target_node.component_data[ct].value is None:
                host_lru = self.tree_core.host_lru_lists[ct]
                if not host_lru.in_list(target_node):
                    host_lru.insert_mru(target_node)
            if insert_result is not None:
                insert_result.mamba_exist = False

    def drive_host_eviction(
        self,
        num_tokens: int,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Evict mamba host resources.
        Internal nodes: private tombstone (free host mamba only).
        Host leaves: atomic eviction via _evict_host_leaf."""
        ct = self.component_type
        host_lru = self.tree_core.host_lru_lists[ct]
        enabled = self.tree_core.enable_session_radix_cache
        if enabled:
            host_lru.cursor_begin()
            x = host_lru.cursor_next(host_lock=True)
        else:
            x = host_lru.get_lru_no_host_lock()
        while tracker[ct] < num_tokens and x is not None and host_lru.in_list(x):
            if not enabled:
                x_next = host_lru.get_prev_no_host_lock(x)
            cd = x.component_data[ct]
            if x in self.tree_core.evictable_host_leaves and (
                not enabled or self._can_evict_leaf_atomically(x)
            ):
                # Host leaf: atomic eviction (all components host + delete)
                self.tree_core._k31_note_host_eviction(x, leaf=True)
                self.tree_core._evict_host_leaf(
                    x, tracker, device_frees, host_frees, cache_actions=cache_actions
                )
            else:
                # Internal (or a leaf a session still pins): tombstone Mamba + cascade
                assert cd.host_value is not None
                self.tree_core._k31_note_host_eviction(x, leaf=False)
                self.tree_core._evict_component_and_detach_lru(
                    x,
                    self,
                    target=EvictLayer.HOST,
                    tracker=tracker,
                    device_frees=device_frees,
                    host_frees=host_frees,
                    cache_actions=cache_actions,
                )
                self.tree_core._cascade_evict(
                    x,
                    self,
                    tracker,
                    device_frees=device_frees,
                    host_frees=host_frees,
                    target=EvictLayer.HOST,
                    cache_actions=cache_actions,
                )
                self.tree_core._update_evictable_leaf_sets(x)
            if enabled:
                x = host_lru.cursor_next(host_lock=True)
            else:
                x = x_next
        if enabled:
            host_lru.cursor_end()

    def free_host_values(self, host_values: list[torch.Tensor]) -> None:
        if self._mamba_pool_host is None:
            return
        if self.branch_head_fate is not None:
            self.branch_head_fate.on_host_free(host_values, self._in_path_cap)
        if self.cache._k31_state_fate is not None:
            self.cache._k31_state_fate.on_free("host", host_values)
        for host_value in host_values:
            self.cache.host_pool_group.free(host_value, pool=PoolName.MAMBA)

    def apply_component_action(self, action: ComponentAction) -> None:
        if isinstance(action, MambaEvictExcessPathStates):
            if self.cache._prompt_tail_leaf_insert:
                # A prompt-end tail sits on a padded leaf beside its page-floor state,
                # which the per-path cap must not drop on its account.
                return
            result = BaseEvictionResult()
            held: list = []
            # Drain even if the walk raises so tombstoned slots are not leaked;
            # the walk runs behind the tree-core interface (Rust runs it natively).
            fate = self.cache._k31_state_fate
            fate_ctx = None if fate is None else fate.ctx
            if fate is not None:
                fate.ctx = "caph"  # the frees below are the per-path cap's
            in_path_cap, self._in_path_cap = self._in_path_cap, True
            try:
                try:
                    self._hold_branch_heads(action.tail_node_id, held)
                    if self.k31_prev_state_hold:
                        self._hold_prev_state(action.tail_node_id, held)
                    self.tree_core.evict_excess_path_states(
                        action.tail_node_id,
                        result.device_frees,
                        result.host_frees,
                        result.cache_actions,
                    )
                    if self.cache._mamba_path_cap_counts_host:
                        self.cache.mamba_retention_counts["path_cap_host_frees"] += len(
                            result.host_frees.get(self.component_type, ())
                        )
                finally:
                    try:
                        self.cache._apply_eviction_result(result)
                    finally:
                        self._release_branch_heads(held)
                        if fate is not None:
                            fate.ctx = fate_ctx
            finally:
                self._in_path_cap = in_path_cap
            if getattr(self.cache, "_k31_caph_on", False):
                self.cache._k31_caph_tick()
            return
        if isinstance(action, FreeComponentDeviceSlot):
            if self.cache._k31_state_fate is not None:
                self.cache._k31_state_fate.on_free("dev", action.indices)
            for indices in action.indices:
                self._free_mamba_value(indices)
            return
        if isinstance(action, FreeComponentHostSlot):
            if self.cache._k31_state_fate is not None:
                self.cache._k31_state_fate.on_free("host", action.host_indices)
            if self.branch_head_fate is not None:
                self.branch_head_fate.on_host_free(action.host_indices, self._in_path_cap)
            for host_indices in action.host_indices:
                if host_indices is not None and host_indices.numel() > 0:
                    self.cache.cache_controller.append_host_mem_release(
                        extra_pools=[
                            PoolTransfer(name=PoolName.MAMBA, host_indices=host_indices)
                        ]
                    )
            return
        raise AssertionError(
            f"MambaComponent: unhandled ComponentAction {type(action).__name__}"
        )


class _MambaBufferLoadBackContext(BufferLoadBackContext):
    """Loads the staged state into the published node's slot and, layer-gated,
    into the request's own: a device CoW would run before the layer gate."""

    def __init__(
        self,
        component: MambaComponent,
        req: Req,
        node_copy: PoolTransfer,
        prep: PrepareLoadBackResult,
    ):
        self.component = component
        self.req = req
        self.node_copy = node_copy
        self.prep = prep
        self.load_xfers = (
            PoolTransfer(
                name=PoolName.MAMBA,
                host_indices=node_copy.host_indices,
                device_indices=req.kv.mamba_pool_idx.unsqueeze(0),
            ),
        )

    def finalize_allocation(self, success: bool) -> None:
        req = self.req
        if not success:
            self.component.finalize_load_back(req, self.prep, success=False)
            return
        self.component._adopt_loaded_state(req)

    def get_insert_fields(self) -> dict[str, torch.Tensor]:
        return {"mamba_value": self.node_copy.device_indices}

    def get_redundant_device_slots(
        self, insert_result: InsertResult
    ) -> list[tuple[PoolName, torch.Tensor]]:
        # A SWA-only repair can keep the tail's existing checkpoint.
        if not insert_result.mamba_exist:
            return []
        return [(PoolName.MAMBA, self.node_copy.device_indices)]


# ===== Prompt-end checkpoint below the radix page (SGLANG_MAMBA_PROMPT_END_CHECKPOINT) =====
# When the radix page is wider than the Mamba state chunk (DCP: 64 x dcp_size), a
# prefill can only donate states on page boundaries, so the next turn recomputes up to
# a page of tokens. With this mode the prompt-final extend keeps its page-floor state
# and checkpoints a second state at the prompt end floored to the state chunk
# (``tail_end``, its own destination slot). The insert keeps the page-floor state as
# today and the tail state on a padded leaf below it: the prompt's partial last page
# keyed by its real tokens, then ``PAD_TOKEN`` up to the page end. The leaf is an
# ordinary node (HiCache backs it up and loads it back), but no request key can reach
# it, so only ``PromptTailIndex`` lookups use it: a request that repeats the tail
# tokens resumes at ``tail_end`` with a private copy of the partial page; any other
# request resumes at the page floor, as without this mode.

# Above every vocabulary and inside int32, so KV events and u32 token ids stay valid.
PAD_TOKEN = 2**31 - 2


class PromptTail(msgspec.Struct, kw_only=True):
    """A request's resume past its matched page floor, held on ``req.kv``."""

    base_len: int  # page floor the tree path ends on
    tail_len: int  # tokens past base_len covered by the leaf's state and page
    leaf_id: int
    from_host: bool  # the leaf loads back with the request's load-back
    # Request-owned page whose first tail_len slots hold [base_len, base_len + tail_len).
    page: Optional[torch.Tensor] = None
    # Stolen leaf state slot not yet adopted by the request.
    state: Optional[torch.Tensor] = None
    in_row: bool = False  # the page was handed to the request's kv row


class PromptEndTrack(msgspec.Struct, frozen=True, kw_only=True):
    """The prompt-final extend's second tracked state, held on ``req.kv``."""

    tail_end: int  # prompt end floored to the state chunk
    slot: torch.Tensor  # [1] virtual Mamba slot the kernel writes the state into


class _Hint(msgspec.Struct, frozen=True, kw_only=True):
    page_digest: int
    real_tail: array  # the inserting prompt's tokens [base_len, prompt_len)
    tail_len: int
    leaf_id: int


def prompt_end_checkpoint_len(
    *,
    prompt_len: int,
    prefix_len: int,
    seq_end: int,
    chunk: int,
    page: int,
    branching_seqlen: Optional[int],
    branch_head: Optional[int],
    row_width: int,
) -> Optional[int]:
    """Depth of the second state the prompt-final extend tracks besides its page floor, or None."""
    if seq_end != prompt_len:
        return None
    tail_end = seq_end // chunk * chunk
    base_len = seq_end // page * page
    # The extend must also track its page floor, the state a non-tail request falls back to.
    if tail_end <= base_len or base_len <= prefix_len:
        return None
    if (tail_end - prefix_len) % chunk != 0 or base_len + page > row_width:
        return None
    # A branching point replaces the page-floor track; a branch head pinned there is left alone.
    if branching_seqlen is not None and prefix_len < branching_seqlen < seq_end:
        return None
    if branch_head is not None and branch_head == base_len:
        return None
    return tail_end


def padded_tail_tokens(real_tail: array, page: int) -> array:
    return real_tail + array("q", [PAD_TOKEN]) * (page - len(real_tail))


class PromptTailIndex:
    """(namespace, base_len) -> padded leaves inserted there, newest first.

    A hint only names a candidate: the caller re-matches the padded key, so a
    stale or colliding hint costs one walk, never a wrong state.
    """

    def __init__(self, *, page_size: int, chunk_size: int, capacity: int = 16384):
        self.page_size = page_size
        self.chunk_size = chunk_size
        self.capacity = capacity
        self._hints: OrderedDict[tuple, list[_Hint]] = OrderedDict()
        self._resumes_logged, self._resume_rids = 0, set()
        # Node ids of the padded leaves inserted, newest last (bounded like the hints).
        self._leaf_ids: OrderedDict = OrderedDict()
        # Requests already counted as divergers: a waiting request is re-matched
        # every scheduling round, so only its first match counts.
        self._diverged_rids: OrderedDict[str, None] = OrderedDict()
        self.stats = {
            "tail_tracks": 0,
            "no_slot": 0,
            "leaf_skipped": 0,
            "leaf_exists": 0,
            "tail_marked": 0,
            "l3_skipped": 0,
            "host_leaf_device_state": 0,
            "tail_unmarked": 0,
            "tails": 0,
            "hits_device": 0,
            "hits_host": 0,
            "tokens": 0,
            "stale": 0,
            "backuped_device_leaf": 0,
            "steal_failed": 0,
            "load_failed": 0,
            "locked": 0,
            "diverged": 0,
            "diverged_tokens_lost": 0,
            "diverged_matches": 0,
        }
        logger.info(
            "Mamba prompt-end checkpoint: enabled (page %d, state chunk %d, pad id %d)",
            page_size,
            chunk_size,
            PAD_TOKEN,
        )

    @staticmethod
    def _namespace(key: RadixKey) -> tuple:
        return (key.extra_key, key.cache_salt)

    def _digest(self, tokens: array, base_len: int) -> int:
        return hash(array("q", tokens[base_len - self.page_size : base_len]).tobytes())

    def note(
        self, *, key: RadixKey, tokens: array, base_len: int, tail_len: int, leaf_id: int
    ) -> None:
        slot = (self._namespace(key), base_len)
        hint = _Hint(
            page_digest=self._digest(tokens, base_len),
            real_tail=array("q", tokens[base_len:]),
            tail_len=tail_len,
            leaf_id=leaf_id,
        )
        hints = [h for h in self._hints.pop(slot, ()) if h.leaf_id != leaf_id]
        self._hints[slot] = [hint] + hints[:3]
        while len(self._hints) > self.capacity:
            self._hints.popitem(last=False)
        self._leaf_ids[leaf_id] = None
        while len(self._leaf_ids) > 4 * self.capacity:
            self._leaf_ids.popitem(last=False)
        self.note_event("tails", base_len + tail_len)

    def lookup(
        self, *, key: RadixKey, base_len: int
    ) -> tuple[Optional[tuple[int, array, int]], bool]:
        """(tail_len, padded page key, leaf id) of the longest tail the key repeats,
        and whether the key runs past a tail on its path but leaves its tokens."""
        if base_len < self.page_size or base_len % self.page_size != 0:
            return None, False
        hints = self._hints.get((self._namespace(key), base_len))
        if not hints:
            return None, False
        tokens = key.token_ids
        digest = self._digest(tokens, base_len)
        best, diverged = None, False
        for hint in hints:
            end = base_len + hint.tail_len
            if hint.page_digest != digest or end > len(key):
                continue
            if array("q", tokens[base_len:end]) != hint.real_tail[: hint.tail_len]:
                diverged = True
                continue
            if best is None or hint.tail_len > best.tail_len:
                best = hint
        if best is None:
            return None, diverged
        found = (
            best.tail_len,
            padded_tail_tokens(best.real_tail, self.page_size),
            best.leaf_id,
        )
        return found, False

    def is_tail_leaf(self, node_id) -> bool:
        return node_id in self._leaf_ids

    def forget(self, *, key: RadixKey, base_len: int, leaf_id: int) -> None:
        slot = (self._namespace(key), base_len)
        self._leaf_ids.pop(leaf_id, None)
        hints = [h for h in self._hints.get(slot, ()) if h.leaf_id != leaf_id]
        if hints:
            self._hints[slot] = hints
        else:
            self._hints.pop(slot, None)

    def note_resume(self, *, rid, base_len: int, resume: int, from_host: bool) -> None:
        # The first resumes by rid, so a decode-side failure can be matched to a prefill
        # that served a prefix off the radix page (64- but not page-aligned).
        if self._resumes_logged < 256 and rid not in self._resume_rids:
            self._resumes_logged += 1
            self._resume_rids.add(rid)
            logger.info(
                "Mamba prompt-end checkpoint: resume rid=%s page_floor=%d prefix=%d from=%s",
                rid, base_len, resume, "host" if from_host else "device",
            )

    def note_diverger(self, *, rid: Optional[str], base_len: int, fallback: int) -> None:
        # diverged and diverged_tokens_lost count a request once, at its first match;
        # diverged_matches counts every match, re-matches of a waiting request included.
        stats = self.stats
        stats["diverged_matches"] += 1
        if rid is not None:
            if rid in self._diverged_rids:
                return
            self._diverged_rids[rid] = None
            while len(self._diverged_rids) > self.capacity:
                self._diverged_rids.popitem(last=False)
        lost = base_len - fallback
        stats["diverged"] += 1
        stats["diverged_tokens_lost"] += lost
        logger.info(
            "Mamba prompt-end checkpoint: diverger rid=%s page_floor=%d fallback=%d lost=%d (diverged=%d diverged_tokens_lost=%d diverged_matches=%d)",
            rid,
            base_len,
            fallback,
            lost,
            stats["diverged"],
            stats["diverged_tokens_lost"],
            stats["diverged_matches"],
        )

    def note_event(self, kind: str, depth: int) -> None:
        """Count an event; log the first of each kind, then a summary every 1000th hit."""
        stats = self.stats
        stats[kind] += 1
        hits = stats["hits_device"] + stats["hits_host"]
        if stats[kind] == 1 or (kind.startswith("hits") and hits % 1000 == 0):
            logger.info(
                "Mamba prompt-end checkpoint: %s at depth %d (%s)",
                kind,
                depth,
                " ".join(f"{k}={v}" for k, v in stats.items()),
            )
