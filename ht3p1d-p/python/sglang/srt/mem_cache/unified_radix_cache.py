from __future__ import annotations

import atexit
import contextlib
import logging
import os
import re
import heapq
import threading
import time
from array import array
from collections import OrderedDict, deque
from dataclasses import replace
from http import HTTPStatus
from queue import Queue
from typing import (
    TYPE_CHECKING,
    Callable,
    Iterator,
    NamedTuple,
    Optional,
    Sequence,
    TypeVar,
)

import msgspec
import torch

from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.environ import envs
from sglang.srt.managers import pp_bubble_diag
from sglang.srt.managers.cache_controller import CacheOperation
from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
    ShmTagExchange,
    fold_u64,
    get_shm_exchange,
)
from sglang.srt.mem_cache import pmicro_hoststats
from sglang.srt.mem_cache.allocator.forward_safe_free import LoadQuietWait
from sglang.srt.mem_cache.allocator.page_interleave import (
    page_interleave_shard_size,
)
from sglang.srt.mem_cache.allocator.unified_hybrid_swa import UnifiedSWAAllocatorBase
from sglang.srt.mem_cache.allocator.unified_mamba import (
    UnifiedMambaTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    CacheRequestHandle,
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InitLoadBackParams,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
    TreeLock,
)
from sglang.srt.mem_cache.buffer_mode.pipeline import (
    BufferModePipeline,
    validate_buffer_only_stack,
)
from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
    PoolBeliefPolicy,
    StorageExistenceCache,
    default_belief_policy,
)
from sglang.srt.mem_cache.common import RetractionBackup
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    MambaStateRestoreOperation,
    PPPrefetchDecision,
    PrefetchOperation,
)
from sglang.srt.mem_cache.l3_lifetime_ledger import L3LifetimeLedger
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, QuarantinedMamba
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.cache_action import (
    BackupKV,
    CacheAction,
    ComponentAction,
    FreeComponentDeviceSlot,
    FreeDeviceKV,
    FreeDeviceKVFullOnly,
    UpdatePendingBackupOnNodeSplit,
)

# UnifiedTreeNode / UnifiedLRUList live on the tree core; re-exported here
# because other modules and tests import them from this module.
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    CacheTransferPhase,
    ComponentType,
    FullComponent,
    MambaComponent,
    PrepareLoadBackResult,
    SWAComponent,
    TreeComponent,
)
from sglang.srt.mem_cache.unified_cache.session_ref_tracker import (
    UnifiedSessionRefTracker,
)
from sglang.srt.mem_cache.unified_cache.storage_attachment import StorageAttachment
from sglang.srt.mem_cache.unified_cache.storage_write_back import (
    StorageWriteBack,
    WriteOnHostEvictFinalStats,
)
from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
    create_tree_core,
    k31_session_keepalive_refusal,
    k31_session_keepalive_requested,
    select_tree_core_backend,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinker,
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import (  # noqa: F401
    NodeId,
    UnifiedLRUList,
    UnifiedTreeCore,
    UnifiedTreeNode,
)
from sglang.srt.observability.metrics_collector import (
    StorageMetrics,
    StorageMetricsCollector,
)
from sglang.srt.layers.attention.mamba import prefill_track_metadata
from sglang.srt.mem_cache.unified_cache.components.mamba import (
    PromptEndTrack,
    PromptTail,
    PromptTailIndex,
    mamba_branch_head_len,
    padded_tail_tokens,
    prompt_end_checkpoint_len,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_memory,
    get_model,
    get_observability,
    get_parallel,
    mamba_cache_chunk_size,
)
from sglang.srt.session.streaming_session import StreamingSession, is_virtual_node
from sglang.srt.utils.common import ceil_align, get_device_module, is_cuda, is_hip
from sglang.srt.utils.poll_timer import PollTimer

if TYPE_CHECKING:
    from sglang.srt.managers.cache_controller import HiCacheAck
    from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.pool_host import PoolEntry
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
        BaseEvictionResult,
    )
    from sglang.srt.server_args import ServerArgs

from sglang.srt.utils.rank_consensus_checker import rank_consensus

T = TypeVar("T")


def _c128_transfer_num_pages(transfers: Sequence[PoolTransfer], page_size: int) -> int:
    num_pages = 0
    for transfer in transfers:
        if transfer.host_indices is None:
            continue
        num_slots = len(transfer.host_indices)
        assert num_slots % page_size == 0, (
            f"C128 load-back transfers must contain complete physical pages: "
            f"{num_slots=}, {page_size=}"
        )
        num_pages += num_slots // page_size
    return num_pages


COMPONENT_REGISTRY: dict[ComponentType, type[TreeComponent]] = {
    ComponentType.FULL: FullComponent,
    ComponentType.MAMBA: MambaComponent,
    ComponentType.SWA: SWAComponent,
}


logger = logging.getLogger(__name__)

# K31 H719 (PRIVATE): decode-node DRAM victim L3, SGLANG_K31_VICTIM_L3=1 (default off).
_K31_VICTIM_L3 = os.environ.get("SGLANG_K31_VICTIM_L3", "0") == "1"


def _k31_victim_l3_on() -> bool:
    return _K31_VICTIM_L3


def _k31_victim_l3_wb_async() -> bool:
    return _K31_VICTIM_L3 and os.environ.get("SGLANG_K31_VICTIM_L3_WB_ASYNC", "0") == "1"


def _k31_victim_l3_backend():
    from sglang.srt.mem_cache.storage.sim_storage import victim_l3_backend

    return victim_l3_backend()


# Victim-L3 rev13 write-behind walk (SGLANG_K31_VICTIM_L3_REV=13): every WALK_EVERY prefill
# passes, a read-only dry run of host eviction names the nodes it would evict next; their
# pages and KDA states go to the backend's writer thread as whole-chain ops.
# The same exact-string rule as the backend (sim_storage.py), so both halves engage together.
_K31_L3_REV13 = os.environ.get("SGLANG_K31_VICTIM_L3_REV", "") == "13"


def _k31_hc_still_queued(queue, agreed) -> int:
    """How many of the agreed acks (a queue prefix taken earlier) still lead the queue."""
    n = 0
    for ack in agreed:
        if n < len(queue) and queue[n] is ack:
            n += 1
    return n


def _k31_l3_walk_on() -> bool:
    return _K31_VICTIM_L3 and _K31_L3_REV13


# SGLANG_K31_VICTIM_L3_PREFETCH_NOCAP=1 (rev13 only, default off): the cache-mode storage-prefetch
# occupancy cap (0.5 x host) never declines a lookup; a hit with no host space fails as before.
_K31_L3_PREFETCH_NOCAP = (
    _K31_VICTIM_L3
    and _K31_L3_REV13
    and os.environ.get("SGLANG_K31_VICTIM_L3_PREFETCH_NOCAP", "0") == "1"
)


# SGLANG_K31_VICTIM_L3_LOOKUP_GATE=1 (rev13 only, default off): an arrival lookup is issued only
# when L3 can hold its first page. The deciding rank (PP0) asks its own backend
# (VictimL3Storage.k31_lookup_gate_peek: its index, or a write of that page still queued); no entry
# declines the lookup before any prefetch-queue entry or hit-query collective, and the request
# recomputes the span. A lookup any rank answers needs every rank's first page, so PP0's "absent"
# is the rank-agreed answer. The verdict travels with the request to the later stages
# (TokenizedGenerateReqInput.l3_first_page_absent), which decline the same lookups.
_K31_L3_LOOKUP_GATE = (
    _K31_VICTIM_L3
    and _K31_L3_REV13
    and os.environ.get("SGLANG_K31_VICTIM_L3_LOOKUP_GATE", "0") == "1"
)


class K31L3LookupGate:
    """One arrival lookup's gate. decide=True on the deciding rank, which sets `absent` when it
    reaches the lookup (None if it never does); elsewhere `absent` is that rank's relayed verdict."""

    __slots__ = ("decide", "absent")

    def __init__(self, decide: bool, absent: Optional[bool] = None):
        self.decide = decide
        self.absent = absent


_k31_storage_hash = None


def _k31_first_page_key(prefetch_key, last_hash: Optional[str], page_size: int) -> str:
    """The storage key of a lookup's first page: one page hash chained from the anchor's last
    hash (what the prefetch thread's hash of the whole span gives as its first key)."""
    global _k31_storage_hash
    if _k31_storage_hash is None:
        from sglang.srt.mem_cache.utils import get_storage_hash_str

        _k31_storage_hash = get_storage_hash_str
    keys = _k31_storage_hash(prefetch_key[:page_size], last_hash, page_size=page_size)
    return keys[0] if isinstance(keys, list) else keys


# SGLANG_K31_VICTIM_L3_STATE_RESTORE=1 (rev13 only, default off): a host KDA state evicted from
# an inner node (its KV stays in the tree) is written to L3 as a tip record (the node's last
# page and the state at its end), and a node-start lookup anchors one page before the node's
# end, so the stock read fetches that page and state and attaches the state over resident KV.
_K31_L3_STATE_RESTORE = (
    _K31_VICTIM_L3
    and _K31_L3_REV13
    and os.environ.get("SGLANG_K31_VICTIM_L3_STATE_RESTORE", "0") == "1"
)

# SGLANG_K31_VICTIM_L3_SPLIT_AT_STATES=1 (needs STATE_RESTORE, default off): an evicted chain's
# record is cut after every node whose host state leaves with it, one record per segment with
# its end state, so an inner state (a turn-before resume point) reaches L3 beside the tip's.
_K31_L3_SPLIT_AT_STATES_ENV = "SGLANG_K31_VICTIM_L3_SPLIT_AT_STATES"
_K31_L3_SPLIT_AT_STATES = (
    _K31_L3_STATE_RESTORE and os.environ.get(_K31_L3_SPLIT_AT_STATES_ENV, "0") == "1"
)
_K31_L3_SPLIT_KEYS_MAX = 1 << 16  # cut keys remembered for the restore count (stats only)

# SGLANG_K31_VICTIM_L3_STATE_REQUERY=1 (rev13, default off; scheduler.py has the issuing half):
# an arrival lookup past an A-165 candidate node (host KV, no KDA state) that the lookup gate
# declines as absent counts as the miss the armed node-start query waits for, so that query is
# issued.
_K31_L3_STATE_REQUERY = (
    _K31_VICTIM_L3
    and _K31_L3_REV13
    and os.environ.get("SGLANG_K31_VICTIM_L3_STATE_REQUERY", "0") == "1"
)
_K31_L3_REQUERY_KEYS = (
    "a165_requery_gate_absent",  # gate-declined lookups past an armed node: node-start now due
    "a165_requery_held",  # node-start lookups marked for the query hold
    "gate_absent_kv_over_state",  # gate-declined lookups whose anchor is past the state match
    "gate_absent_kv_over_state_tokens",  # resident KV between that match and the anchor
)


def _k31_pool_tokens(pool) -> int:
    """Host pool capacity in the units available_size() and the peek budget use: logical
    slots (under DCP, pool.size counts physical rows and logical_size = size x dcp_size)."""
    return int(getattr(pool, "logical_size", None) or pool.size)


def _k31_env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, "") or default)


# ---- victim-L3 rev13 evict-tick stamps (SGLANG_K31_VICTIM_L3_TICK_STAMPS=1, log-only) ----
# Parts of one evict-mode tick (_K31L3Walk._evict_tick, scheduler thread, after the launch):
# the occupancy check, the dry-run peek, the records (_evict_records, evict_seq, walk gen),
# the state fate (on_watermark), the stock host eviction, the writer enqueue and the
# window publish. "other" is the rest of the tick (the stamps' own laps included).
_K31_TS_PARTS = ("check", "peek", "records", "fate", "evict_host", "enqueue", "publish", "other")
(
    _K31_TS_CHECK,
    _K31_TS_PEEK,
    _K31_TS_RECORDS,
    _K31_TS_FATE,
    _K31_TS_EVICT_HOST,
    _K31_TS_ENQUEUE,
    _K31_TS_PUBLISH,
    _K31_TS_OTHER,
) = range(len(_K31_TS_PARTS))


class _K31TickStamps:
    """Untraced perf_counter split of every evict-mode tick, plus thread CPU per tick. One
    line per tick that walked at least min_tokens KV tokens or took slow_ms; one window
    line per window_s with ms per second held by part (scheduler thread only)."""

    def __init__(self, window_s: float, min_tokens: int, slow_ms: float):
        self.window_s = window_s
        self.min_tokens = min_tokens
        self.slow_s = slow_ms / 1e3
        n = len(_K31_TS_PARTS)
        self.cur = [0.0] * n
        self.t0 = self.t = 0.0
        self.c0 = 0.0
        self.walked = [0, 0]  # FULL tokens, MAMBA units, this tick
        self.nodes = 0
        self.records = 0
        self._win_reset()
        self.window_t0 = time.monotonic()

    def _win_reset(self) -> None:
        self.win = [0.0] * len(_K31_TS_PARTS)
        self.win_ticks = 0
        self.win_evicting = 0
        self.win_cpu = 0.0
        self.win_tot_ms: list = []
        self.win_walked = [0, 0]
        self.win_nodes = 0
        self.win_records = 0
        self.win_lines = 0
        self.win_idle_s = 0.0

    def begin(self) -> None:
        self.c0 = time.thread_time()
        self.t0 = self.t = time.perf_counter()
        cur = self.cur
        for i in range(len(cur)):
            cur[i] = 0.0
        self.walked[0] = self.walked[1] = 0
        self.nodes = self.records = 0

    def lap(self, i: int) -> None:
        now = time.perf_counter()
        self.cur[i] += now - self.t
        self.t = now

    def note(self, full: bool, walked: int, nodes: int, records: int) -> None:
        self.walked[0 if full else 1] += walked
        self.nodes += nodes
        self.records += records

    def end(self, evicted: bool) -> None:
        now = time.perf_counter()
        cur = self.cur
        cur[_K31_TS_OTHER] += now - self.t
        tot = now - self.t0
        self.win_ticks += 1
        if not evicted:
            # O(1) passes: one occupancy check per pool; only their total is kept.
            self.win_idle_s += tot
        else:
            cpu = time.thread_time() - self.c0
            self.win_evicting += 1
            self.win_cpu += cpu
            if len(self.win_tot_ms) < 8192:
                self.win_tot_ms.append(tot * 1e3)
            win = self.win
            for i in range(len(cur)):
                win[i] += cur[i]
            self.win_walked[0] += self.walked[0]
            self.win_walked[1] += self.walked[1]
            self.win_nodes += self.nodes
            self.win_records += self.records
            if self.walked[0] >= self.min_tokens or tot >= self.slow_s:
                self.win_lines += 1
                logger.info(
                    "K31 L3 evict tick: wall=%.3f ms=%.3f cpu_ms=%.3f kv_walked=%d "
                    "mamba_walked=%d nodes=%d records=%d | %s",
                    time.time(),
                    tot * 1e3,
                    cpu * 1e3,
                    self.walked[0],
                    self.walked[1],
                    self.nodes,
                    self.records,
                    " ".join(
                        f"{name}={cur[i] * 1e3:.3f}" for i, name in enumerate(_K31_TS_PARTS)
                    ),
                )
        mono = time.monotonic()
        if mono - self.window_t0 >= self.window_s:
            self._log(mono - self.window_t0)
            self.window_t0 = mono
            self._win_reset()

    def _log(self, window_s: float) -> None:
        win, n = self.win, max(1, self.win_evicting)
        tots = sorted(self.win_tot_ms)

        def pct(q: float) -> float:
            return tots[min(len(tots) - 1, int(q * len(tots)))] if tots else 0.0

        held = (sum(win) + self.win_idle_s) * 1e3 / window_s
        logger.info(
            "K31 L3 evict tick window_s=%.0f: ticks=%d evicting=%d held_ms/s=%.3f "
            "cpu_ms/s=%.3f idle_ms/s=%.4f | evicting tick ms p50=%.3f p99=%.3f max=%.3f | "
            "ms/s %s | ms/evicting tick %s | kv_walked=%d mamba_walked=%d nodes=%d "
            "records=%d tick_lines=%d",
            window_s,
            self.win_ticks,
            self.win_evicting,
            held,
            self.win_cpu * 1e3 / window_s,
            self.win_idle_s * 1e3 / window_s,
            pct(0.5),
            pct(0.99),
            tots[-1] if tots else 0.0,
            " ".join(
                f"{name}={win[i] * 1e3 / window_s:.3f}" for i, name in enumerate(_K31_TS_PARTS)
            ),
            " ".join(f"{name}={win[i] * 1e3 / n:.3f}" for i, name in enumerate(_K31_TS_PARTS)),
            self.win_walked[0],
            self.win_walked[1],
            self.win_nodes,
            self.win_records,
            self.win_lines,
        )


class _K31L3Walk:
    """Scheduler-thread half of victim-L3 rev13: the walk, op building and the handoff.

    Never waits on the tier: one MIN vote per walk (rank-identical drop and deficit
    decisions), a non-blocking queue put per op, and nothing flows back.

    The vote (SGLANG_K31_VICTIM_L3_WALK_VOTE): "ride" (default) adds no collective. The walk
    pass peeks and leaves its vote pending; the next per-step HiCache ready-count sync
    (_sync_hicache_ready_counts, which every rank already runs before each batch) carries it
    as extra fields; the next pass applies the reduced decision, re-peeking the tree there.
    "blocking" is the original MIN all-reduce at the walk pass, which waits for the slowest
    rank. Engage falls back to blocking, on every rank, where the sync cannot carry it.
    """

    # Carried vote fields on the gloo path: [gen, -gen, healthy, full_need, mamba_need]; MIN
    # gives the lowest and highest walk number and the AND of each flag.
    VOTE_FIELDS = 5

    _PEEK_LEAF = 2
    _PEEK_HAS_HOST_STATE = 1
    state_tips = False  # STATE_RESTORE's write half (set in __init__)
    split_states = False  # SPLIT_AT_STATES (set in __init__)
    prev_hold = None  # the Mamba component under SGLANG_K31_MAMBA_PREV_STATE_HOLD (set in __init__)
    min_tip_tokens = 0  # MIN_TIP_TOKENS (set in __init__)
    u2_cold = False  # U2_COLD (set in __init__)
    # Entries per U2_COLD table. Arbitrary; sized to outlast an op's L3 dwell at the record rate,
    # the drop counters (u2_cold_written_dropped, u2_cold_retro_lost) say when it does not.
    u2_cold_cap = 1 << 17

    def __init__(self, cache: "UnifiedRadixCache", backend, op_cls):
        e = "SGLANG_K31_VICTIM_L3_"
        self.cache = cache
        self.tree_core = cache.tree_core
        self.backend = backend
        self.op_cls = op_cls
        self.every = max(1, int(_k31_env_float(e + "WALK_EVERY", 16)))
        self.reserve = _k31_env_float(e + "RESERVE", 0.05)
        self.reserve_mamba = _k31_env_float(e + "RESERVE_MAMBA", 0.05)
        self.max_nodes = max(1, int(_k31_env_float(e + "WALK_MAX_NODES", 128)))
        self.max_ms = _k31_env_float(e + "WALK_MAX_MS", 3.0)
        self.gen_skip = max(1, int(_k31_env_float(e + "WALK_GEN_SKIP", 8)))
        self.deficit = _k31_env_float(e + "WALK_DEFICIT", 0.75)
        # SGLANG_K31_VICTIM_L3_WRITE=evict (default; no walk): once a host pool's occupancy
        # reaches EVICT_MARK, the stock host eviction frees its coldest nodes until it is back
        # under the mark, and each evicted chain is appended to the writer's bounded deque (one
        # record, one KDA state at its tip). The host slots are freed at once; allocation stamps
        # void a write whose pages were reused first. =walk keeps the write-behind walk below.
        self.write_mode = "walk" if os.environ.get(e + "WRITE", "evict") == "walk" else "evict"
        # TICK_STAMPS=1 (evict mode; default 0 = off): log-only split of each evict tick.
        self._tick_stamps: Optional[_K31TickStamps] = None
        if self.write_mode == "evict" and os.environ.get(e + "TICK_STAMPS", "0") == "1":
            self._tick_stamps = _K31TickStamps(
                window_s=float(getattr(backend, "window_s", 60.0) or 60.0),
                min_tokens=int(_k31_env_float(e + "TICK_STAMPS_MIN_TOKENS", 65536)),
                slow_ms=_k31_env_float(e + "TICK_STAMPS_SLOW_MS", 50.0),
            )
        self.mark = min(0.999, max(0.5, _k31_env_float(e + "EVICT_MARK", 0.95)))
        self.evict_pass_nodes = max(1, int(_k31_env_float(e + "EVICT_PASS_NODES", 256)))
        # MIN_TIP_TOKENS > 0 (evict mode; default 0 = off): a chain record whose tip sits under
        # this many tokens from the root is marked shallow, and the writer drops it unless its
        # pages parent an op already in L3 (l3_skip_shallow in the window line).
        self.min_tip_tokens = max(0, int(_k31_env_float(e + "MIN_TIP_TOKENS", 0)))
        # STATE_RESTORE (evict mode): a tip record for each inner node whose host state goes.
        self.state_tips = _K31_L3_STATE_RESTORE and self.write_mode == "evict"
        self.split_states = _K31_L3_SPLIT_AT_STATES and self.write_mode == "evict"
        self.prev_hold = cache._k31_prev_hold
        # Requested mode; _k31_l3_engage sets the final one (rank-identical, by a vote).
        self.vote_mode = (
            "blocking" if os.environ.get(e + "WALK_VOTE", "ride") == "blocking" else "ride"
        )
        self._vote: Optional[tuple] = None  # (gen, healthy, full_need, mamba_need), pending
        self._vote_t0 = 0.0  # perf_counter at the walk pass that cast it
        self._vote_pass_ms = 0.0  # the walk pass's own time (peeks), added to walk_ms
        # (gen, healthy, full_need, mamba_need, matched), set by the carrier, applied by tick.
        self._decided: Optional[tuple] = None
        self.passes = 0
        self.walk_no = 0
        self.d2h_stream = None
        self.kv_pool = None
        self.mamba_pool = None
        self.stats = dict.fromkeys(
            (
                "walks", "walks_run", "walks_deficit_skip", "walk_drop_health",
                "walk_capped", "ops", "op_nodes", "op_tokens", "op_states",
                "covered_tokens", "covered_states", "state_no_host_kv", "no_keys",
                "skip_repeat", "walk_over_ms", "walk_errs",
                "votes_carried", "vote_mismatch", "vote_uncarried",
            ),
            0,
        )
        if self.state_tips:
            for k in ("tip_records", "tip_no_host_kv", "tip_no_state"):
                self.stats[k] = 0
        if self.min_tip_tokens:
            for k in ("tip_lookups", "tip_path_nodes"):
                self.stats[k] = 0
        self._tip_ms: list[float] = []  # MIN_TIP_TOKENS: one depth lookup per evict pass
        # U2_COLD=1 (evict mode, with U2's SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST; default 0 =
        # off): a record whose tip a U2 mark named (a finished sub-agent's chain) is written
        # to L3's cold end; a mark that fires after the write demotes the op holding the
        # tip's last page key. A child that comes back drops its ids. Read by u2_attach.
        self.u2_cold = self.write_mode == "evict" and os.environ.get(e + "U2_COLD", "0") == "1"
        if self.u2_cold:
            for k in ("u2_cold_records", "u2_cold_marks", "u2_cold_retro_keys",
                      "u2_cold_unmarked", "u2_cold_written_dropped", "u2_cold_retro_lost"):
                self.stats[k] = 0
            self.u2_cold_cap = int(os.environ.get(e + "U2_COLD_CAP", str(1 << 17)))
        self._u2_cold_ids: OrderedDict = OrderedDict()  # marked node id -> child session
        self._u2_cold_sess: OrderedDict = OrderedDict()  # child session -> marked node ids
        self._u2_written: OrderedDict = OrderedDict()  # unmarked written tip id -> last page key
        self._u2_dropped: OrderedDict = OrderedDict()  # written tip ids rolled out of _u2_written
        self._u2_delay: list = []  # (admits, seconds) from a child's last release to its mark
        if self.split_states:
            self._init_split_stats()
        self._ms: list[float] = []
        self._peek_ms: list[float] = []
        self._ar_ms: list[float] = []
        # The vote's own scheduler-thread wait per walk: blocking = its MIN; ride = packing
        # and reading its fields in the carrier (no collective of its own).
        self._vote_ms: list[float] = []
        self._carrier_ms: list[float] = []  # ride: the stock sync that carried a pending vote
        self._lag_ms: list[float] = []  # ride: walk pass -> decision known
        # Nodes a walk could not queue (no host KV, no keys) -> the walk that last counted
        # them: unstamped, they come back each walk until evicted; count each one once.
        self._skipped: dict = {}
        self._window_t0 = time.monotonic()

    def attach(self) -> Optional[str]:
        """Bind pools and streams once; returns why the walk cannot run, or None."""
        cache = self.cache
        if not self.tree_core.k31_walk_supported():
            return "the TreeCore has no host-eviction dry run (mount the rev13 extension)"
        if cache.cache_controller is None or cache.host_pool_group is None:
            return "no host tier"
        if not self.backend.enabled:
            return "the victim-L3 backend is disabled"
        if self.write_mode == "evict" and not envs.SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM.get():
            # The dry run does not model duplicate reclaim, so the records could name nodes the
            # real eviction keeps: run evict mode only where the two agree.
            return "evict mode needs SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1"
        self.kv_pool = cache.host_pool_group.get_pool(PoolName.KV)
        if self.kv_pool is None:
            return "no KV host pool"
        if ComponentType.MAMBA in cache.tree_components:
            self.mamba_pool = cache.host_pool_group.get_pool(PoolName.MAMBA)
        engine = getattr(cache.cache_controller, "l2_transfer_engine", None)
        self.d2h_stream = None if engine is None else engine.device_to_host_stream
        self.backend.attach_tree(
            d2h_stream=self.d2h_stream,
            layout_lease=getattr(cache.cache_controller.mem_pool_host, "layout_lease", None),
        )
        return None

    def tick(self) -> None:
        self.passes += 1
        if self.write_mode == "evict":
            self._evict_tick()
            return
        if self._decided is not None:
            self._apply_decision()
        if self.passes % self.every == 0:
            self.walk()

    # ---- evict mode: enqueue at the watermark eviction (no walk, no vote) ----

    def _evict_tick(self) -> None:
        """O(1) per host pool unless its occupancy reached the mark. Every rank evicts the same
        nodes at the same pass (identical trees and pool occupancy, as for the stock on-demand
        host eviction); only the records, which never feed back, are rank-local."""
        st = self._tick_stamps
        if st is not None:
            st.begin()
        evicted = False
        for ct, pool in ((ComponentType.FULL, self.kv_pool), (ComponentType.MAMBA, self.mamba_pool)):
            if pool is None:
                continue
            size = _k31_pool_tokens(pool)
            need = int((1.0 - self.mark) * size) + 1 - int(pool.available_size())
            if need > 0:
                if st is not None:
                    st.lap(_K31_TS_CHECK)
                self._evict(ct, need)
                evicted = True
        if evicted:
            if st is not None:
                st.lap(_K31_TS_CHECK)
            try:
                self._publish()
            except Exception:  # noqa: BLE001
                self._error("publish")
            if st is not None:
                st.lap(_K31_TS_PUBLISH)
        if st is not None:
            st.end(evicted)

    def _evict(self, ct, need: int) -> None:
        # The dry run names, in order, the nodes the stock eviction of `walked` units frees
        # (min_gen past any stamp: every node is returned). It changes nothing.
        try:
            nodes, walked, _covered, _capped = self.tree_core.k31_peek_host_eviction(
                ct, need, self.evict_pass_nodes, 0xFFFFFFFF
            )
        except Exception:  # noqa: BLE001  (no eviction this pass; the stock path still guards)
            self._error("peek")
            return
        st = self._tick_stamps
        if st is not None:
            st.lap(_K31_TS_PEEK)
        if not walked:
            return
        records, seq = [], 0
        if nodes and self.backend.enabled:
            # Rank-local from here on (backend state, errors): it costs only these records and
            # must never skip or change the eviction below.
            try:
                records, node_ids = self._evict_records(ct, nodes)
                seq = self.backend.evict_seq() if records else 0
                if node_ids:
                    # Coverage counters only (host_evicted_tokens vs uncovered_evicted_tokens).
                    self.tree_core.k31_set_walk_gen(node_ids, 1)
            except Exception:  # noqa: BLE001
                records = []
                self._error("enqueue")
        if st is not None:
            st.lap(_K31_TS_RECORDS)
        fate = self.cache._k31_state_fate
        fate_ctx = None if fate is None else fate.ctx
        if fate is not None:
            fate.on_watermark(ct, nodes, records, self._PEEK_LEAF)
        if st is not None:
            st.lap(_K31_TS_FATE)
        try:
            self.cache.evict_host(walked, ct)
        finally:
            if fate is not None:
                fate.ctx = fate_ctx
        if st is not None:
            st.lap(_K31_TS_EVICT_HOST)
        if records:
            try:
                self.backend.evict_records(records, seq, time.monotonic())
            except Exception:  # noqa: BLE001
                self._error("enqueue")
        if st is not None:
            st.lap(_K31_TS_ENQUEUE)
            st.note(ct == ComponentType.FULL, int(walked), len(nodes), len(records))

    def _evict_records(self, ct, nodes) -> tuple:
        """One record per evicted chain (a run where each node is the parent of the one before):
        (parent key, page keys in path order, host KV index tensors in path order, the tip's host
        state indices or None). A MAMBA victim that is not a leaf keeps its node and only loses
        its state: no record. A node whose host KV does not match the dry run (split, or nothing
        writable) skips its whole chain."""
        records, node_ids, tips, cold, splits = [], [], [], [], []
        tails = self.cache._prompt_tail
        for chain in _k31_chains(nodes, set()):
            if tails is not None and tails.is_tail_leaf(chain[0][0]):
                # A prompt-end tail leaf is reachable only through its hint, never by an L3
                # key: writing it would spend L3 bandwidth on a page no lookup can use.
                tails.stats["l3_skipped"] += 1
                chain = chain[1:]
                if not chain:
                    continue
            tip_id, _tip_tokens, tip_flags, _ = chain[0]
            if ct == ComponentType.MAMBA and not tip_flags & self._PEEK_LEAF:
                continue
            keys, kv, state, ids = [], [], None, []
            cuts = [] if self.split_states else None
            for node_id, tokens, flags, _parent in reversed(chain):
                spec = self.tree_core.build_storage_backup_spec(node_id, False)
                hv = None if spec is None else spec.host_value
                hashes = None if spec is None else spec.hash_value
                if (hv is None or len(hv) == 0 or len(hv) != tokens or not hashes
                        or len(hv) % len(hashes)):
                    keys = None
                    break
                keys.extend(hashes)
                kv.append(hv)
                ids.append(node_id)
                if node_id == tip_id and flags & self._PEEK_HAS_HOST_STATE:
                    for transfer in spec.comp_xfers.get(ComponentType.MAMBA, ()):
                        if transfer.host_indices is not None and len(transfer.host_indices) > 0:
                            state = transfer.host_indices
                            break
                elif (cuts is not None and flags & self._PEEK_HAS_HOST_STATE
                      and flags & self._PEEK_LEAF):
                    # SPLIT_AT_STATES: an inner LEAF victim's host state leaves with the chain;
                    # the record is cut after it (in _split_records, after the chain's marks).
                    x_state = _k31_state_host_indices(spec.comp_xfers)
                    if x_state is not None:
                        cuts.append((len(keys), len(kv), x_state, node_id))
            if not keys:
                continue
            root_parent = chain[-1][3]
            under_root = self.tree_core.is_root(root_parent)
            parent_key = None if under_root else self.tree_core.get_last_hash_value(root_parent)
            prev = self.prev_hold
            if prev is not None:
                for node_id in ids:
                    if node_id in prev.k31_prev_held:
                        node_keys = self.tree_core.get_hash_values(node_id)
                        if node_keys:
                            prev.k31_note_prev_state_key(node_keys[-1])
            records.append((parent_key, keys, kv, state))
            node_ids.extend(ids)
            if cuts:
                splits.append((len(records) - 1, cuts, tip_id))
            if self.u2_cold:
                if self._u2_cold_ids.pop(tip_id, None) is not None:
                    cold.append(len(records) - 1)
                elif self._u2_remember(self._u2_written, tip_id, keys[-1]) is not None:
                    self.stats["u2_cold_written_dropped"] += 1
            # Tokens the chain's parent must supply for the tip to reach MIN_TIP_TOKENS.
            need = self.min_tip_tokens - sum(c[1] for c in chain)
            if need > 0:
                tips.append((len(records) - 1, None if under_root else root_parent, need))
        if tips:
            self._mark_shallow(records, tips)
        if cold:
            self._mark_cold(records, cold)
        if splits:
            records = self._split_records(records, splits)
        if self.state_tips and ct == ComponentType.MAMBA:
            self._tip_records(nodes, records, node_ids)
        if self.split_states:
            self._end_split_pass()
        return records, node_ids

    def _mark_shallow(self, records: list, tips: list) -> None:
        """MIN_TIP_TOKENS: wrap the keys of each record whose parent depth is under its need;
        one batched lookup per pass over the distinct non-root parents. A failed lookup marks
        only the root-parented records."""
        from sglang.srt.mem_cache.storage.sim_storage import L3ShallowKeys

        parents = list(dict.fromkeys(p for _, p, _ in tips if p is not None))
        depth = {None: 0}
        if parents:
            t0 = time.perf_counter()
            try:
                paths = self.tree_core.collect_path_info(parents)
            except Exception:  # noqa: BLE001
                paths = ()
                self._error("tip_depth")
            self._tip_ms.append((time.perf_counter() - t0) * 1e3)
            self.stats["tip_lookups"] += len(parents)
            for p, path in zip(parents, paths):
                self.stats["tip_path_nodes"] += len(path)
                if path:
                    depth[p] = path[-1].path_end
        for i, p, need in tips:
            if p in depth and depth[p] < need:
                records[i] = (records[i][0], L3ShallowKeys(records[i][1])) + records[i][2:]

    def _mark_cold(self, records: list, cold: list) -> None:
        """U2_COLD: wrap the keys of each record whose tip a U2 mark named (after the
        MIN_TIP_TOKENS wrap, which they keep)."""
        from sglang.srt.mem_cache.storage.sim_storage import L3ColdKeys, L3ShallowColdKeys, L3ShallowKeys

        for i in cold:
            keys = records[i][1]
            wrap = L3ShallowColdKeys if isinstance(keys, L3ShallowKeys) else L3ColdKeys
            records[i] = (records[i][0], wrap(keys)) + records[i][2:]
        self.stats["u2_cold_records"] += len(cold)

    def _u2_remember(self, table: OrderedDict, key, value):
        """Bounded insert; returns the key it rolled out, else None."""
        table[key] = value
        table.move_to_end(key)
        if len(table) <= self.u2_cold_cap:
            return None
        old = table.popitem(last=False)[0]
        if table is self._u2_written:
            self._u2_dropped[old] = None
            if len(self._u2_dropped) > self.u2_cold_cap:
                self._u2_dropped.popitem(last=False)
        return old

    def u2_attach(self, u2) -> None:
        """U2_COLD: observe U2's marks and returns (scheduler thread, rank-identical inputs)."""
        u2.on_marked = self._u2_on_marked
        u2.on_return = self._u2_on_return

    def _u2_on_marked(self, by_child: dict, delay: dict) -> None:
        try:
            keys = []
            for child, ids in by_child.items():
                for node_id in ids:
                    self._u2_remember(self._u2_cold_ids, node_id, child)
                    key = self._u2_written.pop(node_id, None)
                    if isinstance(key, _K31SplitKeys):
                        keys.extend(key)  # SPLIT_AT_STATES: inner cut keys, then the tip's
                    elif key is not None:
                        keys.append(key)
                    elif self._u2_dropped and self._u2_dropped.pop(node_id, 0) is None:
                        self.stats["u2_cold_retro_lost"] += 1  # written, rolled out before its mark
                self._u2_remember(self._u2_cold_sess, child,
                                  self._u2_cold_sess.pop(child, []) + list(ids))
                self._u2_delay.append(delay[child])
            self.stats["u2_cold_marks"] += len(by_child)
            if keys:
                # Ops already written: a deque append; the writer demotes them in queue order.
                self.backend.u2_cold_mark(keys, time.monotonic())
                self.stats["u2_cold_retro_keys"] += len(keys)
        except Exception:  # noqa: BLE001  (never fails U2's own mark)
            self._error("u2_cold_mark")

    def _u2_on_return(self, session) -> None:
        ids = self._u2_cold_sess.pop(session, None)
        if ids:
            for node_id in ids:
                self._u2_cold_ids.pop(node_id, None)
            self.stats["u2_cold_unmarked"] += len(ids)

    def _init_split_stats(self) -> None:
        # split_records: inner states written as their own record (one extra record each);
        # split_prev: of those, prev-state-hold turn-before states; split_restored*: L3 reads
        # that ended on a cut key and attached a state. Cumulative, read per window line.
        for k in ("split_passes", "split_records", "split_state_bytes", "split_pass_max",
                  "split_prev", "split_restored", "split_prev_restored",
                  "split_restored_tokens", "split_prev_restored_tokens", "split_shallow_whole"):
            self.stats[k] = 0
        self._split_keys: OrderedDict = OrderedDict()  # cut page key -> is a turn-before state
        self._split_pass_cuts = 0
        self._split_sb = 0  # one state's bytes: 0 unknown, -1 not available
        self._split_logged = set()

    def _split_records(self, records: list, splits: list) -> list:
        """SPLIT_AT_STATES, after the chain's MIN_TIP_TOKENS and U2_COLD marks: each chain record
        with an inner cut becomes one record per segment in path order, each carrying its end
        state (an inner LEAF victim's, then the tip's) and hanging off the previous segment's
        last key. Both marks are decided once per chain and hold for every segment:
        - shallow (MIN_TIP_TOKENS): the chain stays one record, so the writer keeps or drops it
          whole as before (segments judged one by one could keep a tip under a dropped X);
        - cold (U2_COLD): every segment is cold, so a cold op never parents a live one; the
          written-tip table entry gets the cut keys, so a later mark demotes the whole chain
          in one batch (the writer keeps X hot while its tip stays live)."""
        from sglang.srt.mem_cache.storage.sim_storage import L3ColdKeys, L3ShallowKeys

        out, at = [], 0
        for idx, cuts, tip_id in splits:
            out.extend(records[at:idx])
            at = idx + 1
            parent_key, keys, kv, state = records[idx]
            if isinstance(keys, L3ShallowKeys):
                out.append(records[idx])
                self.stats["split_shallow_whole"] += 1
                continue
            wrap = L3ColdKeys if isinstance(keys, L3ColdKeys) else list
            k0 = v0 = 0
            for kpos, vpos, x_state, _node_id in cuts:
                out.append((parent_key, wrap(keys[k0:kpos]), kv[v0:vpos], x_state))
                parent_key = keys[kpos - 1]
                k0, v0 = kpos, vpos
            out.append((parent_key, wrap(keys[k0:]), kv[v0:], state))
            cut_keys = [keys[c[0] - 1] for c in cuts]
            if self.u2_cold and tip_id in self._u2_written:
                # Same slot in the bounded table; a later mark demotes X and the tip together.
                self._u2_written[tip_id] = _K31SplitKeys(cut_keys + [self._u2_written[tip_id]])
            try:
                self._note_split_cuts(
                    [(c[3], key, c[2]) for c, key in zip(cuts, cut_keys)]
                )
            except Exception:  # noqa: BLE001  (counters only: never cost the records)
                self._error("split_stats")
        out.extend(records[at:])
        return out

    def _note_split_cuts(self, cuts) -> None:
        st = self.stats
        held = () if self.prev_hold is None else self.prev_hold.k31_prev_held
        st["split_records"] += len(cuts)
        st["split_state_bytes"] += len(cuts) * self._split_state_bytes(cuts[0][2])
        self._split_pass_cuts += len(cuts)
        table = self._split_keys
        for node_id, key, _state in cuts:
            is_prev = node_id in held
            st["split_prev"] += int(is_prev)
            table[key] = is_prev
            table.move_to_end(key)
        while len(table) > _K31_L3_SPLIT_KEYS_MAX:
            table.popitem(last=False)
        if "write" not in self._split_logged:
            self._split_logged.add("write")
            logger.info(
                "K31 L3 rev13 split at states: first inner state written as its own record "
                "(%d this chain, turn-before %d)", len(cuts), st["split_prev"],
            )

    def _split_state_bytes(self, state: torch.Tensor) -> int:
        """One state's host bytes, as the L3 writer sizes it (the host Mamba pool's buffer meta);
        0 where the pool has no buffers (slot-only host pools)."""
        if self._split_sb == 0:
            try:
                _, sizes = self.mamba_pool.get_page_buffer_meta(state.reshape(-1)[:1])
                self._split_sb = int(sum(int(z) for z in sizes)) or -1
            except Exception:  # noqa: BLE001  (a byte counter only)
                self._split_sb = -1
        return max(0, self._split_sb)

    def _end_split_pass(self) -> None:
        n, self._split_pass_cuts = self._split_pass_cuts, 0
        if n:
            self.stats["split_passes"] += 1
            self.stats["split_pass_max"] = max(self.stats["split_pass_max"], n)

    def note_split_read(self, keys, loaded_tokens: int, state_attached: bool) -> None:
        """An L3 read committed: count it when it ended on a cut key with its state attached."""
        if not keys or not state_attached:
            return
        is_prev = self._split_keys.get(keys[-1])
        if is_prev is None:
            return
        st = self.stats
        st["split_restored"] += 1
        st["split_restored_tokens"] += int(loaded_tokens)
        if is_prev:
            st["split_prev_restored"] += 1
            st["split_prev_restored_tokens"] += int(loaded_tokens)
        if "read" not in self._split_logged:
            self._split_logged.add("read")
            logger.info(
                "K31 L3 rev13 split at states: first L3 read restored a split state "
                "(%d tokens, turn-before %d)", int(loaded_tokens), int(is_prev),
            )

    def _tip_records(self, nodes, records: list, node_ids: list) -> None:
        """STATE_RESTORE: one record per inner MAMBA victim (it keeps its node and KV and loses
        only its host state): (key of its second-to-last page, or of its parent's last page;
        [its last page key]; [its last page's host KV]; its host state). The same record shape
        as a one-page chain, so the writer stamps, dedupes, fingerprints and commits it as one
        (the page is never freed by this eviction; a later reuse of it bumps its stamp)."""
        for node_id, tokens, flags, parent_id in nodes:
            if flags & self._PEEK_LEAF or not flags & self._PEEK_HAS_HOST_STATE:
                continue
            spec = self.tree_core.build_storage_backup_spec(node_id, False)
            hv = None if spec is None else spec.host_value
            hashes = None if spec is None else spec.hash_value
            if (hv is None or len(hv) == 0 or len(hv) != tokens or not hashes
                    or len(hv) % len(hashes)):
                self.stats["tip_no_host_kv"] += 1
                continue
            state = _k31_state_slot(spec.comp_xfers)
            if state is None:
                self.stats["tip_no_state"] += 1
                continue
            per_page = len(hv) // len(hashes)
            if len(hashes) > 1:
                parent_key = hashes[-2]
            elif self.tree_core.is_root(parent_id):
                parent_key = None
            else:
                parent_key = self.tree_core.get_last_hash_value(parent_id)
            records.append((parent_key, [hashes[-1]], [hv[len(hv) - per_page:]], state))
            node_ids.append(node_id)
            self.stats["tip_records"] += 1
            if self.prev_hold is not None and node_id in self.prev_hold.k31_prev_held:
                self.prev_hold.k31_note_prev_state_key(hashes[-1])

    def walk(self) -> None:
        t0 = time.perf_counter()
        self.walk_no += 1
        gen = self.walk_no
        min_gen = max(1, gen - self.gen_skip + 1)
        self.stats["walks"] += 1
        full_peek = mamba_peek = None
        healthy = full_need = mamba_need = 0
        try:
            full_peek, full_need = self._peek(
                ComponentType.FULL, self.kv_pool, self.reserve, min_gen
            )
            if self.mamba_pool is not None:
                mamba_peek, mamba_need = self._peek(
                    ComponentType.MAMBA, self.mamba_pool, self.reserve_mamba, min_gen
                )
            healthy = int(self.backend.writer_healthy())
        except Exception:  # noqa: BLE001  (fail-soft: this rank votes "skip")
            healthy = full_need = mamba_need = 0
            self._error("peek")
        if self.vote_mode == "ride":
            # No collective here: the next ready-count sync carries the vote on every rank.
            uncarried = self._vote is not None
            self._vote = (gen, healthy, full_need, mamba_need)
            self._vote_t0 = t0
            self._vote_pass_ms = (time.perf_counter() - t0) * 1e3
            if uncarried:  # no sync ran since the last walk pass: show it in the window line
                self.stats["vote_uncarried"] += 1
                try:
                    self._publish()
                except Exception:  # noqa: BLE001
                    self._error("publish")
            return
        # Every rank enters this all-reduce on every walk pass, whatever happened above, so
        # a rank whose deficit check or peek differs cannot strand the others.
        verdict = torch.tensor([healthy, full_need, mamba_need], dtype=torch.int64)
        t_ar = time.perf_counter()
        self.cache._all_reduce(verdict, torch.distributed.ReduceOp.MIN)
        ar_ms = (time.perf_counter() - t_ar) * 1e3
        self._ar_ms.append(ar_ms)
        self._vote_ms.append(ar_ms)
        healthy, full_need, mamba_need = (int(v) for v in verdict.tolist())
        self._conclude(gen, healthy, full_need, mamba_need, full_peek, mamba_peek, t0)

    def _apply_decision(self) -> None:
        """Ride mode: act on the reduced vote at the pass after the carrier. Every rank holds
        the same decision; the peek is re-run here, so no node id is older than this pass."""
        t0 = time.perf_counter()
        gen, healthy, full_need, mamba_need, matched = self._decided
        self._decided = None
        if not matched:
            self.stats["vote_mismatch"] += 1
            healthy = full_need = mamba_need = 0
        full_peek = mamba_peek = None
        if healthy and (full_need or mamba_need):
            min_gen = max(1, gen - self.gen_skip + 1)
            try:
                if full_need:
                    full_peek, _ = self._peek(
                        ComponentType.FULL, self.kv_pool, self.reserve, min_gen, count=False
                    )
                if mamba_need and self.mamba_pool is not None:
                    mamba_peek, _ = self._peek(
                        ComponentType.MAMBA, self.mamba_pool, self.reserve_mamba, min_gen,
                        count=False,
                    )
            except Exception:  # noqa: BLE001  (after the vote: costs this rank's ops only)
                full_peek = mamba_peek = None
                self._error("peek")
        self._conclude(gen, healthy, full_need, mamba_need, full_peek, mamba_peek,
                       t0 - self._vote_pass_ms / 1e3)

    def _conclude(self, gen, healthy, full_need, mamba_need, full_peek, mamba_peek,
                  t0: float) -> None:
        """Act on a rank-identical verdict. t0 starts this walk's scheduler time (in ride
        mode, shifted back by the walk pass's own time, so walk_ms covers both passes)."""
        # Nothing below is collective: an error here costs this walk's ops, never the server.
        if not (full_need or mamba_need):
            self.stats["walks_deficit_skip"] += 1
        elif not healthy:
            self.stats["walk_drop_health"] += 1
        else:
            self.stats["walks_run"] += 1
            try:
                self._enqueue(gen, full_peek if full_need else None,
                              mamba_peek if mamba_need else None, t0)
            except Exception:  # noqa: BLE001
                self._error("enqueue")
        self._ms.append((time.perf_counter() - t0) * 1e3)
        try:
            self._publish()
        except Exception:  # noqa: BLE001
            self._error("publish")

    # ---- Ride mode: the vote as extra fields of _sync_hicache_ready_counts ----
    # Every rank carries the fields on every sync while the walk is engaged (zeros when no
    # vote is pending), so the collective's shape never depends on rank-local state. The
    # decision is a function of the reduced values only, hence rank-identical.

    def vote_fields(self) -> list:
        """Gloo/MIN form: [gen, -gen, healthy, full_need, mamba_need]."""
        gen, h, f, m = self._vote if self._vote is not None else (0, 0, 0, 0)
        return [gen, -gen, h, f, m]

    def vote_packed(self) -> int:
        """Shared-memory allgather form, one non-negative value: gen << 3 | h << 2 | f << 1 | m."""
        gen, h, f, m = self._vote if self._vote is not None else (0, 0, 0, 0)
        return (gen << 3) | (int(bool(h)) << 2) | (int(bool(f)) << 1) | int(bool(m))

    def take_vote_min(self, reduced, t_carrier: float, carrier_ms: float) -> None:
        gmin, neg_gmax, h, f, m = (int(v) for v in reduced)
        self._take_vote(gmin, -neg_gmax, h, f, m, t_carrier, carrier_ms)

    def take_vote_rows(self, packed_rows, t_carrier: float, carrier_ms: float) -> None:
        gens = [int(v) >> 3 for v in packed_rows]
        flags = 7
        for v in packed_rows:
            flags &= int(v) & 7
        self._take_vote(min(gens), max(gens), flags >> 2 & 1, flags >> 1 & 1, flags & 1,
                        t_carrier, carrier_ms)

    def _take_vote(self, gmin, gmax, h, f, m, t_carrier: float, carrier_ms: float) -> None:
        if self._vote is not None:
            self._lag_ms.append((time.perf_counter() - self._vote_t0) * 1e3)
            self._carrier_ms.append(carrier_ms)
            self._vote_ms.append((time.perf_counter() - t_carrier) * 1e3 - carrier_ms)
            self._vote = None
        else:
            self._vote_pass_ms = 0.0
        if gmax <= 0:
            return  # no rank had a vote pending
        self.stats["votes_carried"] += 1
        # A rank that missed a walk (gen behind) resyncs, so later walks match again.
        self.walk_no = max(self.walk_no, gmax)
        self._decided = (gmax, h, f, m, gmin == gmax)

    def _error(self, where: str) -> None:
        self.stats["walk_errs"] += 1
        n = self.stats["walk_errs"]
        if n <= 3 or n % 1000 == 0:
            logger.exception("K31 L3 rev13 walk: error in %s (walk_errs=%d)", where, n)

    def _peek(self, ct, pool, reserve: float, min_gen: int, count: bool = True):
        """(dry run over the reserve's uncovered depth, 1 if it falls short of the deficit
        threshold); covered = walked within the last gen_skip walks. count=False (the ride
        mode's second peek of a walk) leaves the per-walk counters alone."""
        size = _k31_pool_tokens(pool)
        free = int(pool.available_size())
        reserve_units = int(reserve * size)
        depth = reserve_units - free
        if depth <= 0:
            return None, 0
        t = time.perf_counter()
        peek = self.tree_core.k31_peek_host_eviction(ct, depth, self.max_nodes, min_gen)
        self._peek_ms.append((time.perf_counter() - t) * 1e3)
        nodes, _walked, covered, capped = peek
        if count:
            self.stats["walk_capped"] += int(capped)
            key = "covered_tokens" if ct == ComponentType.FULL else "covered_states"
            self.stats[key] = covered
        need = int(bool(nodes) and free + covered < self.deficit * reserve_units)
        return nodes, need

    def _enqueue(self, gen: int, full_nodes, mamba_nodes, t0: float) -> None:
        # Op count and content depend only on rank-identical inputs (I4): WALK_MAX_NODES
        # caps the work, and WALK_MAX_MS is only reported (walk_over_ms), never enforced.
        seen: set[int] = set()
        event = self._d2h_event()
        stamped: list = []
        seq = 0
        try:
            for source, nodes in (("full", full_nodes), ("mamba", mamba_nodes)):
                for chain in _k31_chains(nodes or (), seen):
                    for op, node_ids in self._build_ops(gen, seq, source, chain, event,
                                                        with_nodes=True):
                        self.backend.submit_op(op)
                        stamped.extend(node_ids)
                        seq += 1
        finally:
            # Only nodes inside a submitted op count as covered: a skipped node stays
            # visible to the next peek, the deficit check and the eviction counters.
            if stamped:
                self.tree_core.k31_set_walk_gen(stamped, gen)
            self._prune_skipped(gen)
            if seq:
                # Closes this walk's batch in the writer's queue at the same op on every rank.
                self.backend.end_walk(gen)
        if (time.perf_counter() - t0) * 1e3 > self.max_ms:
            self.stats["walk_over_ms"] += 1

    def _skip(self, node_id, key: str, gen: int) -> None:
        """Count a node the walk could not queue once per stay in the window."""
        if node_id in self._skipped:
            self.stats["skip_repeat"] += 1
        else:
            self.stats[key] += 1
            if key == "state_no_host_kv":
                # Its lookup verdict: never written (no host KV to write the state with).
                try:
                    self.backend.note_unwritten(
                        self.tree_core.get_hash_values(node_id), key
                    )
                except Exception:  # noqa: BLE001  (a lookup verdict only)
                    pass
        self._skipped[node_id] = gen

    def _prune_skipped(self, gen: int) -> None:
        if len(self._skipped) > 4 * self.max_nodes:
            old = gen - self.gen_skip
            self._skipped = {k: g for k, g in self._skipped.items() if g > old}

    def _build_ops(self, gen: int, seq: int, source: str, chain, event,
                   with_nodes: bool = False) -> list:
        """Ops from one chain (eviction order, tip first), each in path order (root-most
        first). A node whose Full KV is not in host splits the chain. With with_nodes,
        returns (op, node ids it carries) pairs."""
        ops = []
        seg = _K31OpSegment()
        for node in reversed(chain):
            node_id, _tokens, flags, parent_id = node
            spec = self.tree_core.build_storage_backup_spec(node_id, False)
            if spec is None or spec.host_value is None or len(spec.host_value) == 0:
                if flags & self._PEEK_HAS_HOST_STATE:
                    self._skip(node_id, "state_no_host_kv", gen)
                ops.extend(self._close(gen, seq + len(ops), source, seg, event))
                seg = _K31OpSegment()
                continue
            hashes = spec.hash_value
            if not hashes or len(spec.host_value) % len(hashes):
                self._skip(node_id, "no_keys", gen)
                ops.extend(self._close(gen, seq + len(ops), source, seg, event))
                seg = _K31OpSegment()
                continue
            if not seg.keys:
                seg.root_parent = parent_id
            seg.node_ids.append(node_id)
            seg.nodes += 1
            seg.keys.extend(hashes)
            seg.kv.append(spec.host_value)
            seg.tokens += len(spec.host_value)
            if flags & self._PEEK_HAS_HOST_STATE:
                slot = _k31_state_slot(spec.comp_xfers)
                if slot is not None:
                    seg.state_keys.append(hashes[-1])
                    seg.state_slots.append(slot)
        ops.extend(self._close(gen, seq + len(ops), source, seg, event))
        return ops if with_nodes else [op for op, _ in ops]

    def _close(self, gen: int, seq: int, source: str, seg: "_K31OpSegment", event) -> list:
        if not seg.keys:
            return []
        parent_key = (
            None
            if self.tree_core.is_root(seg.root_parent)
            else self.tree_core.get_last_hash_value(seg.root_parent)
        )
        self.stats["ops"] += 1
        self.stats["op_nodes"] += seg.nodes
        self.stats["op_tokens"] += seg.tokens
        self.stats["op_states"] += len(seg.state_keys)
        return [(
            self.op_cls(
                walk_no=gen,
                op_seq=seq,
                source=source,
                parent_key=parent_key,
                page_keys=seg.keys,
                kv_host_indices=torch.cat(seg.kv) if len(seg.kv) > 1 else seg.kv[0],
                state_keys=seg.state_keys,
                state_host_indices=(
                    torch.cat(seg.state_slots) if seg.state_slots else None
                ),
                d2h_event=event,
            ),
            seg.node_ids,
        )]

    def _d2h_event(self):
        if self.d2h_stream is None or not torch.cuda.is_available():
            return None
        ev = torch.cuda.Event()
        ev.record(self.d2h_stream)
        return ev

    def _publish(self) -> None:
        """Write sched_stats for the backend's window line; percentiles over ~60 s."""
        out = self.backend.sched_stats
        out.update(self.stats)
        if self.cache._k31_l3_a165_stats is not None:
            out.update(self.cache._k31_l3_a165_stats)
        if self.cache._k31_l3_gate_stats is not None:
            out.update(self.cache._k31_l3_gate_stats)
        if self.cache._k31_l3_out is not None:
            out.update(self.cache._k31_l3_out.stats)
        prev = self.prev_hold
        if prev is not None:
            out.update({"prev_state_" + k: v for k, v in prev.k31_prev_stats.items()})
        generation, rust = self.tree_core.k31_walk_stats()
        out["walk_gen"] = generation
        for k, v in zip(
            ("host_evicted_tokens", "uncovered_evicted_tokens", "state_evictions",
             "uncovered_state_evictions"),
            rust,
        ):
            out[k] = int(v)
        now = time.monotonic()
        if now - self._window_t0 < 60.0:
            return
        ms = sorted(self._ms)
        pk = sorted(self._peek_ms)
        ar = sorted(self._ar_ms)
        out["vote_mode"] = self.vote_mode
        for name, xs in (("vote_wait_ms", self._vote_ms), ("vote_carrier_ms", self._carrier_ms),
                         ("vote_lag_ms", self._lag_ms)):
            if xs:
                # vote_wait_ms: the vote's own scheduler wait (blocking: its MIN; ride: its
                # fields in the stock sync). vote_carrier_ms: that stock sync, paid with or
                # without the walk. vote_lag_ms: walk pass to decision.
                xs = sorted(xs)
                out[name + "_p99"] = round(xs[min(len(xs) - 1, int(len(xs) * 0.99))], 3)
                out[name + "_max"] = round(xs[-1], 3)
        if ar:
            # Time this rank waited in the walk's MIN (the slowest rank's lag): the
            # scheduler-side wait the walk adds, next to walk_ms.
            out["allreduce_ms_p99"] = round(ar[min(len(ar) - 1, int(len(ar) * 0.99))], 3)
            out["allreduce_ms_max"] = round(ar[-1], 3)
        if ms:
            out["walk_ms_p50"] = round(ms[len(ms) // 2], 3)
            out["walk_ms_p99"] = round(ms[min(len(ms) - 1, int(len(ms) * 0.99))], 3)
            out["walk_ms_max"] = round(ms[-1], 3)
        if pk:
            out["peek_ms_p99"] = round(pk[min(len(pk) - 1, int(len(pk) * 0.99))], 3)
        if self._tip_ms:
            tm = sorted(self._tip_ms)
            out["tip_depth_ms_p99"] = round(tm[min(len(tm) - 1, int(len(tm) * 0.99))], 3)
            out["tip_depth_ms_max"] = round(tm[-1], 3)
            self._tip_ms.clear()
        if self._u2_delay:
            # U2_COLD: a mark's delay from the child's last release (admits, seconds).
            da, ds = sorted(d[0] for d in self._u2_delay), sorted(d[1] for d in self._u2_delay)
            for name, xs in (("u2_mark_delay_admits", da), ("u2_mark_delay_s", ds)):
                out[name + "_p50"] = round(xs[len(xs) // 2], 1)
                out[name + "_p90"] = round(xs[min(len(xs) - 1, int(len(xs) * 0.9))], 1)
            self._u2_delay.clear()
        self._ms.clear()
        self._peek_ms.clear()
        self._ar_ms.clear()
        self._vote_ms.clear()
        self._carrier_ms.clear()
        self._lag_ms.clear()
        self._window_t0 = now


class _K31OpSegment:
    __slots__ = ("keys", "kv", "state_keys", "state_slots", "tokens", "nodes", "root_parent",
                 "node_ids")

    def __init__(self):
        self.node_ids: list = []
        self.keys: list[str] = []
        self.kv: list[torch.Tensor] = []
        self.state_keys: list[str] = []
        self.state_slots: list[torch.Tensor] = []
        self.tokens = 0
        self.nodes = 0
        self.root_parent = None


def _k31_chains(nodes, seen: set[int]):
    """Maximal runs in eviction order where each node is the parent of the one before
    (tip first); a node already taken this walk ends the run and is skipped."""
    chain: list = []
    for node in nodes:
        node_id, _tokens, _flags, _parent = node
        if node_id in seen:
            if chain:
                yield chain
                chain = []
            continue
        seen.add(node_id)
        if chain and chain[-1][3] == node_id:
            chain.append(node)
            continue
        if chain:
            yield chain
        chain = [node]
    if chain:
        yield chain


class _K31SplitKeys(tuple):
    """SPLIT_AT_STATES with U2_COLD: a written split chain's last page keys (inner cuts, then
    the tip), so a retro mark demotes every segment of the chain."""


def _k31_state_host_indices(comp_xfers) -> Optional[torch.Tensor]:
    """A node's host state indices in the form the chain record's tip carries."""
    for transfer in comp_xfers.get(ComponentType.MAMBA, ()):
        if transfer.host_indices is not None and len(transfer.host_indices) > 0:
            return transfer.host_indices
    return None


def _k31_state_slot(comp_xfers) -> Optional[torch.Tensor]:
    for transfer in comp_xfers.get(ComponentType.MAMBA, ()):
        if transfer.host_indices is not None and len(transfer.host_indices) > 0:
            return transfer.host_indices.reshape(-1)[:1].to(torch.int64)
    return None


class _K31L3Outcomes:
    """Victim-L3 rev13 per-request outcome record, on one rank (attention TP/CP rank 0, PP 0).

    Each L3 lookup attempt of a request leaves its verdict here (scheduler thread, dict
    updates only): where the lookup started (q), the request's state-usable tree match (s),
    the deepest Full-KV node end (k), and the class of what happened. The last attempt's
    verdict is settled once, when the request is admitted, into one record:
      hit            the read committed (state_attached tells whether the stop's state did);
      miss           the lookup found no usable stop: why = evicted | absent | no_state |
                     peer_rank | a write fate (stale, no_room, orphan, epoch, write, ...);
      gate           a stop existed and a threshold declined it (gate = which; only with
                     LOAD_DEEPEST_RESUMABLE=0);
      short          no lookup was issued for the span (empty; or under the threshold, =0);
      host_capacity  no host room for the hit; rate_limited, in_flight, wait_expired;
      discarded      the fetch ended without a usable result (deadline or transfer);
      insert_dropped the host insert dropped the fetched span;
      terminated     the lookup was cancelled before its result (deadline: by the wait policy);
      no_lookup      no L3 lookup ran for the request;
      lookup, issued, exists_hit  unresolved at admission (anchored but never issued, e.g. an
                     unusable anchor; issued or hit with no settled result).
    Fields beside the class: admission_waits (polls the request was held for its in-flight
    read) and read_cut ("timeout" or "best_effort" when admission cut an unfinished read).
    Records are counted per class (window line, sched=) and, with
    SGLANG_K31_VICTIM_L3_OUTCOME_DIR set, written as JSON lines by a background thread;
    the scheduler only appends to a queue.
    """

    CAP = 16384

    def __init__(self, out_dir: Optional[str]):
        import collections

        self.cur: OrderedDict = OrderedDict()
        self.stats = collections.Counter()
        self.path: Optional[str] = None
        self._q = None
        self.fate: Optional[_K31StateFate] = None
        if out_dir:
            import queue
            import socket

            os.makedirs(out_dir, exist_ok=True)
            self.path = os.path.join(
                out_dir, f"l3-outcome-{socket.gethostname()}-{os.getpid()}.jsonl"
            )
            self._q = queue.SimpleQueue()
            threading.Thread(
                target=self._writer, name="k31-l3-outcome", daemon=True
            ).start()

    def note(self, rid: str, **fields) -> None:
        rec = self.cur.get(rid)
        if rec is None:
            rec = self.cur[rid] = {"attempts": 0}
            if len(self.cur) > self.CAP:
                self.cur.popitem(last=False)
                self.stats["out_unsettled_dropped"] += 1
        rec.update(fields)

    def lookup(self, rid: str, **fields) -> None:
        """A new lookup attempt: clears the previous attempt's verdict fields."""
        rec = self.cur.get(rid)
        attempts = 1 + (rec["attempts"] if rec is not None else 0)
        self.cur.pop(rid, None)
        self.note(rid, attempts=attempts, cls="lookup", **fields)

    def safe_admit(self, req) -> None:
        """admit() on the scheduler's path: a record is never worth the scheduler (a raise
        here would stop the recording rank while its peers wait in their next collective)."""
        try:
            self.admit(req)
        except Exception:  # noqa: BLE001
            self.stats["out_admit_errors"] += 1
            if self.stats["out_admit_errors"] <= 3:
                logger.exception("K31 L3 rev13 outcome: admit failed for req=%s", req.rid)

    def admit(self, req) -> None:
        if getattr(req, "k31_l3_outcome_done", False):
            return  # a later chunk or a re-admission: one record per request
        req.k31_l3_outcome_done = True
        rec = self.cur.pop(req.rid, None) or {"attempts": 0, "cls": "no_lookup"}
        served = int(req.prefix_len) + int(getattr(req, "host_hit_length", 0) or 0)
        rec.update(
            rid=req.rid,
            t=round(time.time(), 3),
            prompt=len(req.origin_input_ids),
            served=served,
            l3_loaded=int(getattr(req, "storage_hit_length", 0) or 0),
            l3_start=getattr(req, "storage_hit_start", None),
        )
        if self.fate is not None:
            self.fate.on_admit(req, rec)
        cls = rec.get("cls", "no_lookup")
        self.stats["out_" + cls] += 1
        self.stats["out_tok_" + cls] += max(0, rec["prompt"] - served)
        if self._q is not None:
            self._q.put(rec)

    def _writer(self) -> None:
        import json
        import queue

        with open(self.path, "a", buffering=1 << 16) as f:
            last = time.monotonic()
            while True:
                try:
                    rec = self._q.get(timeout=1.0)
                    f.write(json.dumps(rec, default=str, separators=(",", ":")))
                    f.write("\n")
                except queue.Empty:
                    pass
                except Exception:  # noqa: BLE001  (a record is never worth the scheduler)
                    self.stats["out_write_errors"] += 1
                if time.monotonic() - last >= 1.0:
                    f.flush()
                    last = time.monotonic()


_K31_STATE_FATE_ENV = "SGLANG_K31_VICTIM_L3_STATE_FATE"


def _k31_state_fate_on() -> bool:
    return os.environ.get(_K31_STATE_FATE_ENV, "0") == "1"


class _K31FateRec:
    """One watched KDA/Mamba state: the tip state a session's latest insert left."""

    __slots__ = ("node", "pos", "t", "refs", "dev", "host", "attached", "events", "l3_t")

    def __init__(self, node, pos: int, t: float):
        self.node, self.pos, self.t = node, pos, t
        self.refs = 0
        self.dev: Optional[int] = None  # the device value tensor's storage pointer
        self.host: Optional[int] = None  # the host slot number
        self.attached = False
        self.events: list = []  # (monotonic t, tier, what, path), the newest last
        self.l3_t: Optional[float] = None

    def note(self, t: float, tier: str, what: str, path: str = "") -> None:
        self.events.append((t, tier, what, path))
        if len(self.events) > _K31StateFate.MAX_EVENTS:
            del self.events[0]


class _K31StateFate:
    """Where a returning turn's resume state went (SGLANG_K31_VICTIM_L3_STATE_FATE=1,
    default off; the outcome-recording rank only; logging only).

    A returning turn resumes from the KDA/Mamba state its session's previous turn left at
    the tip of its last insert. Per session that one state is watched: its insert, host
    backup, load-back, victim-L3 write, U2 evict-first mark, and each free of its device or
    host slot with the path that freed it (capH, the watermark eviction, or the caller of
    any other free). At admission of the session's next turn, a turn whose KV reaches that
    state but whose served prefix stops short of it (a resume-state miss) gets the state's
    fate in its outcome record (field sf), and the window line counts misses by path, gap
    and sub-agent depth. Identities are host slot numbers of CPU index tensors and device
    tensors' storage pointers: no device read, no sync, no change to what is served.
    """

    MAX_EVENTS = 12
    MAX_SESSIONS = 65536
    MAX_LABELS = 48
    LOG_EVERY_S = 60.0
    SAMPLE_LINES = 5
    COUNTERS = (
        "births", "insert_no_session", "free_dev", "free_host", "errors", "no_session", "first",
        "resumed", "diverged", "kv_short", "kv_short_tokens", "short_no_lookup",
        "short_no_lookup_tokens", "state_miss", "state_miss_tokens",
    )
    GAPS = ((10.0, "lt10"), (60.0, "10-60"), (299.0, "60-299"), (float("inf"), "ge299"))
    # Frames between a free and the path that caused it; the path is the first frame past these.
    PLUMBING = frozenset((
        "_k31_fate_label", "on_free", "free_host_values", "_free_mamba_value",
        "apply_component_action", "_apply_cache_action", "_apply_cache_actions",
        "_drain_device_frees", "_drain_host_frees", "_free_values",
        "_apply_eviction_result", "evict_host", "drive_host_eviction",
    ))

    def __init__(self, cache):
        import collections

        self.cache = cache
        self.page = max(1, int(cache.page_size))
        self.ctx: Optional[str] = None  # the path the current frees belong to, where known
        self.sess: OrderedDict = OrderedDict()  # session id -> [rec, insert t, pos, fingerprint]
        self.nodes: dict = {}  # node id -> rec
        self.devs: dict = {}  # storage pointer -> rec
        self.hosts: dict = {}  # host slot -> rec
        self.turns: dict = {}  # session id -> turns admitted
        self.stats = collections.Counter(dict.fromkeys(self.COUNTERS, 0))  # printed even at 0
        self.by_path = collections.Counter()  # "cls|path|gap|depth" -> misses
        self.by_path_tok = collections.Counter()
        self._next_log = time.monotonic() + self.LOG_EVERY_S
        self._samples = 0
        self._labels: set = set()
        u2 = getattr(cache, "_k31_u2", None)  # absent on trees without U2
        if u2 is not None:
            mark = u2._mark

            def _mark(node_ids, _mark=mark):
                self._on_u2_mark(node_ids)
                return _mark(node_ids)

            u2._mark = _mark
        logger.info(
            "K31 L3 state fate: on (%s=1) on the recording rank: each session's resume "
            "state is followed from its insert to its free; misses in the outcome "
            "record (sf) and the window line (u2=%s)",
            _K31_STATE_FATE_ENV,
            int(u2 is not None),
        )

    # ---- identities ----

    @staticmethod
    def _host_slots(t) -> list:
        if t is None or t.device.type != "cpu":
            return []  # never read a device tensor (a sync)
        return [int(x) for x in t.reshape(-1)[:4].tolist()]

    def _drop(self, rec: _K31FateRec) -> None:
        rec.refs -= 1
        if rec.refs > 0:
            return
        if self.nodes.get(rec.node) is rec:
            del self.nodes[rec.node]
        if rec.dev is not None and self.devs.get(rec.dev) is rec:
            del self.devs[rec.dev]
        if rec.host is not None and self.hosts.get(rec.host) is rec:
            del self.hosts[rec.host]

    def _err(self, where: str) -> None:
        self.stats["errors"] += 1
        if self.stats["errors"] <= 3:
            logger.exception("K31 L3 state fate: error in %s (counted, never raised)", where)

    # ---- state events (scheduler thread) ----

    def on_insert(self, req, result, mamba_value, pos: int) -> None:
        try:
            sid = req.session_id
            if not sid:
                self.stats["insert_no_session"] += 1
                return
            node = result.last_device_node
            now = time.monotonic()
            rec = self.nodes.get(node)
            if rec is None:
                rec = self.nodes[node] = _K31FateRec(node, pos, now)
                tc = self.cache.tree_core
                value = tc.get_component_device_value(node, ComponentType.MAMBA)
                # The tree's truth after the insert: no_state means the tip kept no state.
                rec.attached = value is not None or tc.component_has_host_value_only(
                    node, ComponentType.MAMBA
                )
                if value is not None:
                    rec.dev = value.data_ptr()
                    self.devs[rec.dev] = rec
                what = "insert" if not result.mamba_exist else "existing"
                if value is None:
                    what += "_host_only" if rec.attached else "_no_state"
                rec.note(now, "dev", what)
                self.stats["births"] += 1
            prev = self.sess.get(sid)
            if prev is None or prev[0] is not rec:
                rec.refs += 1
                if prev is not None:
                    self._drop(prev[0])
            prompt = req.origin_input_ids
            self.sess[sid] = [rec, now, pos, self._fingerprint(prompt, pos)]
            self.sess.move_to_end(sid)
            if len(self.sess) > self.MAX_SESSIONS:
                _, old = self.sess.popitem(last=False)
                self._drop(old[0])
        except Exception:  # noqa: BLE001
            self._err("insert")

    def on_backup(self, node_id, comp_xfers) -> None:
        rec = self.nodes.get(node_id)
        if rec is None:
            return
        try:
            for transfer in comp_xfers.get(ComponentType.MAMBA, ()):
                for slot in self._host_slots(transfer.host_indices):
                    rec.host = slot
                    self.hosts[slot] = rec
                    rec.note(time.monotonic(), "host", "backup")
                    return
        except Exception:  # noqa: BLE001
            self._err("backup")

    def on_load_back(self, node_id, comp_xfers) -> None:
        rec = self.nodes.get(node_id)
        if rec is None:
            return
        try:
            for transfer in comp_xfers.get(ComponentType.MAMBA, ()):
                loads = transfer.nodes_to_load
                if transfer.device_indices is not None and loads and node_id in loads:
                    rec.dev = transfer.device_indices.data_ptr()
                    self.devs[rec.dev] = rec
                    break
            rec.note(time.monotonic(), "dev", "load_back")
        except Exception:  # noqa: BLE001
            self._err("load_back")

    def on_watermark(self, ct, nodes, records, leaf_flag: int) -> None:
        """Before the watermark host eviction frees NODES (and queues RECORDS to L3)."""
        self.ctx = "wm_mamba" if ct == ComponentType.MAMBA else "wm_full"
        try:
            now = time.monotonic()
            for node_id, _tokens, flags, _parent in nodes:
                rec = self.nodes.get(node_id)
                if rec is not None:
                    rec.note(now, "host", "wm_leaf" if flags & leaf_flag else "wm_nonleaf", self.ctx)
            for _parent_key, _keys, _kv, state in records:
                for slot in self._host_slots(state):
                    rec = self.hosts.get(slot)
                    if rec is not None:
                        rec.l3_t = now
                        rec.note(now, "l3", "write", self.ctx)
        except Exception:  # noqa: BLE001
            self._err("watermark")

    def _on_u2_mark(self, node_ids) -> None:
        try:
            now = time.monotonic()
            for node_id in node_ids:
                rec = self.nodes.get(node_id)
                if rec is not None:
                    rec.note(now, "host", "u2_mark")
        except Exception:  # noqa: BLE001
            self._err("u2")

    def on_free(self, tier: str, tensors) -> None:
        """TENSORS (device values or host slot indices of one tier) leave the tree."""
        table = self.devs if tier == "dev" else self.hosts
        if not table:
            return
        try:
            for t in tensors:
                if t is None:
                    continue
                keys = [t.data_ptr()] if tier == "dev" else self._host_slots(t)
                for key in keys:
                    rec = table.pop(key, None)
                    if rec is None:
                        continue
                    path = self._k31_fate_label()
                    if tier == "dev":
                        rec.dev = None
                    else:
                        rec.host = None
                    rec.note(time.monotonic(), tier, "free", path)
                    self.stats[f"free_{tier}"] += 1
        except Exception:  # noqa: BLE001
            self._err("free")

    def _k31_fate_label(self) -> str:
        if self.ctx is not None:
            return self.ctx
        import sys

        names, via_evict_host = [], False
        f = sys._getframe(1)
        for _ in range(32):
            if f is None or len(names) == 2:
                break
            name = f.f_code.co_name
            if name in self.PLUMBING:
                via_evict_host |= name == "evict_host"
            else:
                names.append(name)
            f = f.f_back
        label = ("evict_host:" if via_evict_host else "") + "<".join(names)
        return label

    # ---- the returning turn (outcome admission) ----

    @staticmethod
    def _fingerprint(prompt, pos: int) -> int:
        return hash(tuple(prompt[max(0, pos - 32):pos]))

    def on_admit(self, req, out: dict) -> None:
        try:
            self._classify(req, out)
        except Exception:  # noqa: BLE001
            self._err("admit")
        now = time.monotonic()
        if now >= self._next_log:
            self._next_log = now + self.LOG_EVERY_S
            try:
                self._log()
            except Exception:  # noqa: BLE001
                self._err("log")

    def _classify(self, req, out: dict) -> None:
        sid = req.session_id
        if not sid:
            self.stats["no_session"] += 1
            return
        turn = self.turns[sid] = self.turns.get(sid, 0) + 1
        if len(self.turns) > self.MAX_SESSIONS:
            self.turns.pop(next(iter(self.turns)))
        entry = self.sess.get(sid)
        if entry is None:
            self.stats["first"] += 1
            return
        rec, t_insert, pos, fp = entry
        now = time.monotonic()
        gap = now - t_insert
        prompt = req.origin_input_ids
        served = out["served"]
        kv_end = self._kv_end(out)
        if len(prompt) < pos or self._fingerprint(prompt, pos) != fp:
            cls = "diverged"
        elif served >= pos:
            cls = "resumed"
        elif kv_end is None:
            cls = "short_no_lookup"
        else:
            cls = "state_miss" if kv_end >= pos else "kv_short"
        self.stats[cls] += 1
        parent = getattr(req, "parent_session_id", None)  # absent on trees without sub-agent ids
        sub = "sub" if parent is not None and parent != sid else "main"
        sf = {"cls": cls, "gap": round(gap, 1), "pos": pos, "kv_end": kv_end, "turn": turn,
              "depth": sub}
        if cls in ("state_miss", "kv_short", "short_no_lookup"):
            sf.update(self._fate(rec, now))
            lost = pos - served
            self.stats[cls + "_tokens"] += lost
            g = next(name for top, name in self.GAPS if gap < top)
            path = sf["path"]
            if path not in self._labels:
                if len(self._labels) >= self.MAX_LABELS:
                    path = "other"
                self._labels.add(path)
            key = f"{cls}|{path}|{g}|{sub}"
            self.by_path[key] += 1
            self.by_path_tok[key] += lost
            if cls == "state_miss" and self._samples < self.SAMPLE_LINES:
                self._samples += 1
                logger.info("K31 L3 state fate: miss rid=%s %s", req.rid, sf)
        out["sf"] = sf

    def _kv_end(self, out: dict) -> Optional[int]:
        k = out.get("k")
        if k is None:
            return None
        q, pages = out.get("q"), out.get("kv_pages")
        if q is not None and pages:
            return max(int(k), int(q) + int(pages) * self.page)
        return int(k)

    def _fate(self, rec: _K31FateRec, now: float) -> dict:
        tc = self.cache.tree_core
        try:
            if tc.get_component_device_value(rec.node, ComponentType.MAMBA) is not None:
                where = "dev"
            elif tc.component_has_host_value_only(rec.node, ComponentType.MAMBA):
                where = "host"
            else:
                where = "none"
        except Exception:  # noqa: BLE001  (the node is gone from the tree)
            where = "gone"
        free = next((e for e in reversed(rec.events) if e[2] == "free"), None)
        if where in ("dev", "host"):
            path = "present"
        elif free is not None:
            path = free[3]
        else:
            path = "untracked" if rec.attached else "no_state"
        fate = {"path": path, "now": where,
                "ev": [[tier, what, p, round(now - t, 1)] for t, tier, what, p in rec.events]}
        if free is not None:
            fate["tier"], fate["age"] = free[1], round(now - free[0], 1)
        if rec.l3_t is not None:
            fate["l3_age"] = round(now - rec.l3_t, 1)
        return fate

    def _log(self) -> None:
        stats = " ".join(f"{k}={v}" for k, v in sorted(self.stats.items()))
        misses = ",".join(
            f"{k}:{n}/{self.by_path_tok[k]}" for k, n in self.by_path.most_common()
        )
        logger.info(
            "K31 L3 state fate window: %s sessions=%d watched=%d dev_ids=%d host_ids=%d "
            "misses={%s}",
            stats, len(self.sess), len(self.nodes), len(self.devs), len(self.hosts), misses,
        )

device_module = get_device_module()


class _K31SessionKeepalive:
    """K31 H113 S3b (run k31-vr200-sglang-1029; SGLANG_K31_SESSION_KEEPALIVE=1,
    PD prefill only). Ported from sgl-project/sglang#41865 (head be58fdfd:
    _record_session_tail / bump_session_keepalive) and extended to the host Mamba LRU.

    session id -> [NodeId of the path tip its last finished request inserted,
    sent_at of the first keepalive since]. Bounded: an LRU cap, and a TTL counted
    from that first keepalive, so a session whose owner never returns stops being
    refreshed. Holds ids only: nothing is locked or referenced, so eviction stays
    free to take the path. Every input is identical on all TP ranks (the record at
    the finished insert, the keepalive's tokenizer-stamped sent_at), so every rank
    makes the same decision and the trees stay in step.
    """

    def __init__(self, ttl_s: float, cap: int, log_every: int):
        self.ttl_s, self.cap, self.log_every = ttl_s, cap, max(1, log_every)
        self.tails: OrderedDict[str, list] = OrderedDict()
        self.counts = dict.fromkeys(
            ("recorded", "keepalives", "refreshed", "kda_device", "kda_host",
             "unknown", "expired", "gone", "capped"),
            0,
        )
        # K31 F5 window log: a _K31KeepaliveWindow on TP rank 0 only, else
        # None. Write-only from here: nothing below reads it back.
        self.diag: Optional[_K31KeepaliveWindow] = None

    def record(self, session_id: Optional[str], node_id, is_root: bool) -> None:
        if not session_id:
            return
        if is_root:
            # Nothing of this turn stayed in the tree; refreshing the root would
            # re-age the whole cache, so forget the session instead (#41865).
            self.tails.pop(session_id, None)
            if self.diag is not None:
                self.diag.note("drop", session_id, "root")
            return
        self.tails[session_id] = [node_id, None]
        self.tails.move_to_end(session_id)
        self.counts["recorded"] += 1
        if self.diag is not None:
            self.diag.note("record", session_id)
        while len(self.tails) > self.cap:
            capped_sid, _ = self.tails.popitem(last=False)
            self.counts["capped"] += 1
            if self.diag is not None:
                self.diag.note("drop", capped_sid, "capped")

    def bump(self, session_id: str, sent_at: float, refresh) -> Optional[tuple]:
        """refresh(node_id) -> (device, host) or None (gone). Returns its result."""
        c = self.counts
        c["keepalives"] += 1
        entry = self.tails.get(session_id) if session_id else None
        out = None
        if entry is None:
            c["unknown"] += 1
            if self.diag is not None:
                self.diag.note("unknown", session_id)
        elif entry[1] is not None and sent_at - entry[1] > self.ttl_s:
            c["expired"] += 1
            del self.tails[session_id]
            if self.diag is not None:
                self.diag.note("drop", session_id, "expired")
        else:
            if entry[1] is None:
                entry[1] = sent_at
            out = refresh(entry[0])
            if out is None:
                c["gone"] += 1
                del self.tails[session_id]
                if self.diag is not None:
                    self.diag.note("drop", session_id, "gone")
            else:
                c["refreshed"] += 1
                c["kda_device"] += int(out[0])
                c["kda_host"] += int(out[1])
                self.tails.move_to_end(session_id)
        return out

    def summary(self) -> str:
        return "K31 H113 S3b session keepalive: " + " ".join(
            f"{k}={v}" for k, v in self.counts.items()
        ) + f" tracked={len(self.tails)}"

    def should_log(self) -> bool:
        n = self.counts["keepalives"]
        return n == 1 or n % self.log_every == 0


class _K31SubagentEvictFirst:
    """K31 U2 (run k31-vr200-sglang-1029; SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST=1, PD
    prefill only, default off). Ported from sgl-project/sglang 2ec6b26b80 (#50156 commit 11,
    cache_residency.py at 775db052: CacheResidency + SubagentEvictFirstTracker; merged, then
    reverted by #50703 as too invasive, not for a bug), with the env word renamed and the
    tracker kept in this module (a blob overlay cannot add a file).

    A request whose parent_session_id names another session is a sub-agent child. When the
    parent session's next request is admitted (first match_prefix of its rid), each child
    with nothing in flight is finished, and the last nodes its requests ended on (recorded at
    note_tip at the finished checkpoint, else req.last_node at on_release) are marked host
    evict-first in the Rust TreeCore: they rank ahead of the LRU
    for host eviction only. A child that returns clears the mark by matching its nodes.

    Optional grace (SGLANG_K31_SUBAGENT_EVICT_GRACE_ADMITS=N, default 0 = upstream): a finished
    child is marked only once this worker has admitted N requests since the child's last
    release; a child that returns first is never marked. The clock is the admit count, not
    wall time, so every TP rank makes the same decision.

    Every input (rid, session_id, parent_session_id, last_node, call order) is identical on
    all TP ranks (the TokenizedGenerateReqInput is broadcast; match_prefix and on_release run
    under rank_consensus), so every rank marks the same nodes and the trees stay in step.
    Bounded: 2^17 sessions/rids, 256 nodes per session.
    """

    MAX_SESSIONS = 1 << 17
    MAX_NODES_PER_SESSION = 256

    def __init__(self, mark, grace_admits: int, note_once):
        self._mark = mark
        self._grace = max(0, int(grace_admits))
        self._note_once = note_once
        self.counts = dict.fromkeys(
            ("subagent_requests", "subagent_children_demoted", "subagent_nodes_marked",
             "grace_deferred", "grace_saved", "admits"),
            0,
        )
        self._admitted: OrderedDict[str, str] = OrderedDict()  # rid -> session
        self._inflight: dict[str, int] = {}
        self._children: OrderedDict[str, set] = OrderedDict()
        self._nodes: OrderedDict[str, list] = OrderedDict()
        self._last_release: OrderedDict[str, int] = OrderedDict()  # session -> admit count
        self._tips: OrderedDict[str, object] = OrderedDict()  # rid -> finished tip
        self._pending: dict[str, int] = {}  # deferred child -> eligible admit count
        self._pheap: list = []
        # Optional observers (None = off), set by victim-L3 SGLANG_K31_VICTIM_L3_U2_COLD:
        # on_marked({child: [node ids]}, {child: (admits, seconds) since its last release})
        # after each mark; on_return(session) at each admit (a marked child that comes back).
        self.on_marked = None
        self.on_return = None
        self._release_t: OrderedDict[str, float] = OrderedDict()  # only with on_marked

    def _put(self, table: OrderedDict, key, value) -> None:
        table[key] = value
        table.move_to_end(key)
        if len(table) > self.MAX_SESSIONS:
            table.popitem(last=False)

    def on_admit(self, req) -> None:
        session = getattr(req, "session_id", None)
        if session is None or req.rid in self._admitted:
            return
        self._put(self._admitted, req.rid, session)
        self.counts["admits"] += 1
        if self.on_return is not None:
            self.on_return(session)
        if self._pending.pop(session, None) is not None:
            self.counts["grace_saved"] += 1
        self._inflight[session] = self._inflight.get(session, 0) + 1
        parent = getattr(req, "parent_session_id", None)
        if parent is not None and parent != session:
            self._note_once(
                "parent_session_id",
                "SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST: first sub-agent request "
                "(session %s, parent %s)",
                session,
                parent,
            )
            self.counts["subagent_requests"] += 1
            children = self._children.get(parent)
            if children is None:
                children = set()
                self._put(self._children, parent, children)
            children.add(session)
        self._finish_children(session)
        self._drain_pending()

    def note_tip(self, req, node) -> None:
        """The node a finished sub-agent request's insert ended on (the finished
        checkpoint; at a PD prefill's final release, the last chunk's tip). on_release
        prefers it to req.last_node, which a finished insert does not move."""
        if getattr(req, "parent_session_id", None) is None or req.rid not in self._admitted:
            return
        if node is None or is_virtual_node(node):
            return
        self._put(self._tips, req.rid, node)

    def on_release(self, req) -> None:
        session = self._admitted.pop(req.rid, None)
        tip = self._tips.pop(req.rid, None)
        if session is None:
            return
        n = self._inflight.get(session, 0) - 1
        if n <= 0:
            self._inflight.pop(session, None)
        else:
            self._inflight[session] = n
        self._put(self._last_release, session, self.counts["admits"])
        if self.on_marked is not None:
            self._put(self._release_t, session, time.monotonic())
        node = tip if tip is not None else getattr(req, "last_node", None)
        if getattr(req, "parent_session_id", None) is None or node is None:
            return
        if is_virtual_node(node):
            return
        nodes = self._nodes.get(session)
        if nodes is None:
            nodes = []
            self._put(self._nodes, session, nodes)
        nodes.append(node)
        del nodes[: -self.MAX_NODES_PER_SESSION]

    def _finish_children(self, parent: str) -> None:
        children = self._children.get(parent)
        if not children:
            return
        finished = sorted(c for c in children if self._inflight.get(c, 0) <= 0)
        if not finished:
            return
        now = self.counts["admits"]
        ready = []
        for child in finished:
            children.discard(child)
            eligible = self._last_release.get(child, now) + self._grace
            if self._grace and eligible > now:
                self._pending[child] = eligible
                heapq.heappush(self._pheap, (eligible, child))
                self.counts["grace_deferred"] += 1
            else:
                ready.append(child)
        self._demote(ready, parent)

    def _drain_pending(self) -> None:
        now = self.counts["admits"]
        ready = []
        while self._pheap and self._pheap[0][0] <= now:
            eligible, child = heapq.heappop(self._pheap)
            if self._pending.get(child) == eligible and self._inflight.get(child, 0) <= 0:
                del self._pending[child]
                ready.append(child)
        if len(self._pending) > self.MAX_SESSIONS:  # bounded: oldest deferrals go first
            for child in sorted(self._pending, key=self._pending.get)[: len(self._pending) - self.MAX_SESSIONS]:
                del self._pending[child]
        self._demote(ready, None)

    def _demote(self, children: list, parent) -> None:
        node_ids: list = []
        by_child = {} if self.on_marked is not None else None
        for child in children:
            ids = self._nodes.pop(child, ())
            node_ids.extend(ids)
            if by_child is not None and ids:
                by_child[child] = list(ids)
        if not node_ids:
            return
        marked = self._mark(node_ids)
        if by_child:
            now, admits = time.monotonic(), self.counts["admits"]
            delay = {
                c: (admits - self._last_release.get(c, admits), now - self._release_t.get(c, now))
                for c in by_child
            }
            self.on_marked(by_child, delay)
        self.counts["subagent_children_demoted"] += len(children)
        self.counts["subagent_nodes_marked"] += marked
        self._note_once(
            "subagent_mark",
            "SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST: first finished sub-agents ranked "
            "host evict-first (parent %s: %d children, %d nodes marked)",
            parent if parent is not None else "(grace)",
            len(children),
            marked,
        )


_K31_ID_RUN = re.compile(r"[0-9A-Za-z]+")


def _k31_id_tokens(key) -> set:
    """The parts a reformatted session id would share with the original: each
    alphanumeric run of 6+ characters holding a digit, and the whole id with its
    separators dropped, all lower-cased."""
    runs = _K31_ID_RUN.findall(str(key))
    out = {r.lower() for r in runs if len(r) >= 6 and any(ch.isdigit() for ch in r)}
    if runs:
        out.add("".join(runs).lower())
    return out


def _k31_id_form(key) -> str:
    """repr (clipped), length and shape (letters a, digits 9) of one session id."""
    s = str(key)
    shape = re.sub(r"[0-9]", "9", re.sub(r"[A-Za-z]", "a", s[:64]))
    return f"{repr(key)[:100]} len={len(s)} shape={shape}"


class _K31KeepaliveWindow:
    """K31 F5 window log (run k31-vr200-sglang-1029). Log only: built on TP
    rank 0 alone, when SGLANG_K31_SESSION_KEEPALIVE=1 has armed the keepalive. It
    reads the keepalive's counters and is told of each record, drop and unknown;
    nothing in the cache or the scheduler reads anything back, and any error turns
    it off without touching the keepalive.

    Every SGLANG_K31_SESSION_KEEPALIVE_WINDOW_S seconds (default 60) or every
    SGLANG_K31_SESSION_KEEPALIVE_WINDOW_EVERY keepalives (default 0: off), checked
    at each record and keepalive, it prints the counts since its last line, with
    the shares and a split of the unknowns:
      never      the parent id was never recorded here and matches no recorded id;
      near       never recorded as is, but it shares an id part with a recorded
                 session id: a lead only (a reformatted key, or a hierarchical id
                 such as a parent beside its recorded child); check the sample;
      dropped_*  recorded, then forgotten: root (that turn left nothing in the
                 tree), capped, expired (TTL), gone (evicted), reset, other;
      late       counted when an id that was unknown is recorded afterwards (the
                 subagent came before its parent's turn finished here). This is
                 the deciding signal: it proves parent_session_id and session_id
                 use the same string, so those unknowns were ordering, not keys.
    Once, it prints up to SGLANG_K31_SESSION_KEEPALIVE_UNKNOWN_SAMPLE (default 20)
    distinct unknown parent ids beside the latest recorded session ids, to compare
    key forms: when the sample fills, or at the second window line after its first
    entry. Sampling starts only once SAMPLE_MIN_RECORDED ids are recorded, since a
    PD prefill sees keepalives before its first record.
    """

    KEEP = 65536  # entries per bounded map (the tails cap's default)
    SAMPLE_MIN_RECORDED = 5  # Arbitrary: enough recorded forms to compare against.
    CLASSES = (
        "never",
        "near",
        "dropped_root",
        "dropped_capped",
        "dropped_expired",
        "dropped_gone",
        "dropped_reset",
        "dropped_other",
    )
    WINDOW_KEYS = (
        "recorded",
        "keepalives",
        "refreshed",
        "unknown",
        "gone",
        "expired",
        "capped",
        "kda_device",
        "kda_host",
    )

    def __init__(self, ka, every_s: float, every_n: int, sample_n: int, clock=None):
        self.ka = ka
        self.every_s, self.every_n = every_s, every_n
        self.sample_n = max(0, min(sample_n, 200))
        self.clock = clock or time.monotonic
        self.dead = False
        self.lines = 0
        self.t_last = self.clock()
        self.c_last = dict(ka.counts)
        self.cls = dict.fromkeys(self.CLASSES + ("late",), 0)
        self.cls_last = dict(self.cls)
        self.seen: OrderedDict = OrderedDict()  # recorded id -> None, by recency
        self.dropped: OrderedDict = OrderedDict()  # id -> (reason, t)
        self.unknown_ids: OrderedDict = OrderedDict()  # id -> t of its first unknown
        self.tokens: OrderedDict = OrderedDict()  # id part -> recorded id
        self.sample: list = []  # (id, class, near id, seconds since its drop)
        self.sample_ready = False
        self.sample_done = self.sample_n == 0

    # -- told by the keepalive (rank 0) --

    def note(self, kind: str, key=None, reason: Optional[str] = None) -> None:
        if self.dead:
            return
        try:
            if kind == "record":
                self._on_record(key)
            elif kind == "drop":
                self._put(self.dropped, key, (reason, self.clock()))
            elif kind == "unknown":
                self._on_unknown(key)
            elif kind == "reset":
                now = self.clock()
                for sid in self.ka.tails:
                    self._put(self.dropped, sid, ("reset", now))
        except Exception:  # noqa: BLE001  (a log must never stop the scheduler)
            self._die()

    def maybe_emit(self) -> None:
        if self.dead:
            return
        try:
            now = self.clock()
            n = self.ka.counts["keepalives"] - self.c_last["keepalives"]
            if (self.every_s > 0 and now - self.t_last >= self.every_s) or (
                self.every_n > 0 and n >= self.every_n
            ):
                self._emit(now)
        except Exception:  # noqa: BLE001
            self._die()

    # -- internals --

    def _die(self) -> None:
        self.dead = True
        self.ka.diag = None
        logger.exception(
            "K31 F5 keepalive window log failed and is off from here; the "
            "keepalive itself is unaffected"
        )

    def _put(self, m: OrderedDict, key, value, keep: int = KEEP) -> None:
        m[key] = value
        m.move_to_end(key)
        if len(m) > keep:
            m.popitem(last=False)

    def _on_record(self, key) -> None:
        self.dropped.pop(key, None)
        if self.unknown_ids.pop(key, None) is not None:
            self.cls["late"] += 1
        self._put(self.seen, key, None)
        for t in _k31_id_tokens(key):
            self._put(self.tokens, t, key, 2 * self.KEEP)

    def _near(self, key):
        if not key:
            return None
        for t in _k31_id_tokens(key):
            hit = self.tokens.get(t)
            if hit is not None and hit != key:
                return hit
        return None

    def _on_unknown(self, key) -> None:
        near, age = None, None
        drop = self.dropped.get(key) if key else None
        if drop is not None:
            cls, age = "dropped_" + drop[0], self.clock() - drop[1]
        elif key and key in self.seen:
            cls = "dropped_other"
        else:
            near = self._near(key)
            cls = "never" if near is None else "near"
        self.cls[cls] += 1
        if key and key not in self.unknown_ids:
            self._put(self.unknown_ids, key, self.clock())
        if (
            not self.sample_done
            and len(self.seen) >= self.SAMPLE_MIN_RECORDED
            and all(s[0] != key for s in self.sample)
        ):
            self.sample.append((key, cls, near, age))
            if len(self.sample) >= self.sample_n:
                self._print_sample()

    def _emit(self, now: float) -> None:
        c = self.ka.counts
        d = {k: c[k] - self.c_last[k] for k in self.WINDOW_KEYS}
        u = {k: self.cls[k] - self.cls_last[k] for k in self.cls}

        def share(a: int, b: int) -> str:
            return f"{a / b:.3f}" if b else "-"

        kda = d["kda_device"] + d["kda_host"]
        dropped = ",".join(
            f"{k[len('dropped_') :]}:{u[k]}"
            for k in self.CLASSES
            if k.startswith("dropped_")
        )
        self.lines += 1
        logger.info(
            "K31 F5 keepalive window %d: secs=%.1f recorded=%d keepalives=%d "
            "refreshed=%d unknown=%d gone=%d expired=%d capped=%d kda_device=%d "
            "kda_host=%d unknown/keepalives=%s refreshed/keepalives=%s "
            "kda/refreshed=%s kda_device/refreshed=%s kda_host/refreshed=%s "
            "unknown_never=%d unknown_near=%d unknown_dropped=%s late_recorded=%d "
            "tracked=%d",
            self.lines,
            now - self.t_last,
            d["recorded"],
            d["keepalives"],
            d["refreshed"],
            d["unknown"],
            d["gone"],
            d["expired"],
            d["capped"],
            d["kda_device"],
            d["kda_host"],
            share(d["unknown"], d["keepalives"]),
            share(d["refreshed"], d["keepalives"]),
            share(kda, d["refreshed"]),
            share(d["kda_device"], d["refreshed"]),
            share(d["kda_host"], d["refreshed"]),
            u["never"],
            u["near"],
            dropped,
            u["late"],
            len(self.ka.tails),
        )
        self.t_last, self.c_last, self.cls_last = now, dict(c), dict(self.cls)
        if self.sample and not self.sample_done:
            if self.sample_ready:
                self._print_sample()
            else:
                self.sample_ready = True

    def _print_sample(self) -> None:
        self.sample_done = True
        recent = []
        for sid in reversed(self.seen):
            recent.append(sid)
            if len(recent) == 5:
                break
        logger.info(
            "K31 F5 unknown-key sample: %d unknown parent ids (the keepalive's "
            "key, from parent_session_id) against the %d latest recorded ids (the "
            "record's key, from session_id); recorded forms: %s",
            len(self.sample),
            len(recent),
            " | ".join(_k31_id_form(k) for k in recent) or "none recorded yet",
        )
        for i, (key, cls, near, age) in enumerate(self.sample, 1):
            logger.info(
                "K31 F5 unknown-key sample %d/%d: parent_id %s class=%s%s%s "
                "recorded_since=%s",
                i,
                len(self.sample),
                _k31_id_form(key),
                cls,
                "" if age is None else f" dropped_s_ago={age:.1f}",
                "" if near is None else f" near_recorded_id {_k31_id_form(near)}",
                "yes" if key in self.seen else "no",
            )
        self.sample.clear()


class _OngoingWriteThrough(NamedTuple):
    """Tracks an in-flight D→H write-through operation."""

    node_id: NodeId
    lock_params: Optional[DecLockRefParams]
    publish_node_ids: list[NodeId]


class _OngoingLoadBack(NamedTuple):
    """Tracks an in-flight H→D load-back operation."""

    node_id: NodeId
    lock_params: DecLockRefParams
    host_lock_params: DecLockRefParams


class _StoragePrefetchWait(msgspec.Struct):
    timer: PollTimer = msgspec.field(default_factory=PollTimer)
    timeout_s: float = 0.0
    expired: bool = False


class _OngoingPrefetch(NamedTuple):
    """Tracks an in-flight storage→host prefetch operation."""

    anchor_node_id: NodeId
    prefetch_key: RadixKey
    host_indices: torch.Tensor
    operation: PrefetchOperation
    anchor_lock_params: DecLockRefParams
    comp_xfers: dict[ComponentType, list[PoolTransfer]]


class UnifiedRadixCache(BasePrefixCache):
    # SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE with an external linker attached.
    external_load_quarantine = False
    # Failed loads from their keep decision until their slots are taken back.
    _held_failed_loads = 0
    # Quarantine entries put, and given back (taken or cleared), since start.
    _held_puts = 0
    _held_given_back = 0
    # Set by the PP PD prefill loop (prefill.py _wd_init): a failed load is voided on
    # every stage and computed again, not aborted here.
    load_void_recompute = False
    # SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT (use_local_quarantine): the linker's quarantine FIFO, one item per entry
    # (None: PP-wide, a LoadQuietWait: this stage's own), and the PP-wide entries popped quiet, for the relayed take.
    _q_mirror: Optional[deque] = None
    _q_pp_ready: Optional[deque] = None
    # SGLANG_HICACHE_WB_EVICT_BATCH in scope (init_hicache); the walk below
    # takes the per-victim path unless it is set.
    _wb_evict_batch = False
    # SGLANG_MAMBA_PATH_CAP_COUNTS_HOST, set by _init_mamba_path_cap_counts_host.
    _mamba_path_cap_counts_host = False
    # SGLANG_MAMBA_BRANCH_HEAD_FATE_STATS: the Mamba component's MambaBranchHeadFate.
    branch_head_fate = None
    # forward_safe_free.ForwardClock, set when an external linker arms forward-safe frees.
    forward_clock = None
    # SGLANG_HICACHE_MAMBA_BACKUP_BEFORE_DEMOTE / SGLANG_LOG_MAMBA_DEMOTE_DROPS,
    # set by _init_mamba_demote_watch.
    _mamba_demote_watch = False
    _mamba_backup_before_demote = False
    # Nodes whose device-only Mamba state was copied to host before their demote;
    # a later load-back of one counts in demote_copy_restores.
    _demote_copied_nodes: Optional[set[NodeId]] = None
    mamba_retention_counts: Optional[dict[str, int]] = None
    # L2->L3 write-back (SGLANG_OPT_HICACHE_STORAGE_WRITE_BACK); set in init_hicache.
    _storage_write_back: Optional[StorageWriteBack] = None
    # check_hicache_events reads this on stubs built with object.__new__ in unit tests;
    # init_hicache sets the real value.
    _l3_write_on_host_evict: bool = False
    _l3_write_state_on_tombstone: bool = False
    _l3_saved_token_threshold: bool = False
    _l3_lifetime_ledger: Optional[L3LifetimeLedger] = None
    _l3_tombstone_quarantined_ops: frozenset[int] = frozenset()
    # SGLANG_HICACHE_L3_TOMBSTONE_ASYNC: storage op id -> pinned victim, in issue order.
    _l3_tombstone_pending: Optional[dict[int, NodeId]] = None
    _l3_tombstone_reserve: int = 0
    # Final stats at SIGTERM / exit under SGLANG_HICACHE_L3_WRITE_ON_HOST_EVICT.
    _l3_tier_final: Optional[WriteOnHostEvictFinalStats] = None
    # SGLANG_HICACHE_L3_ACK_LAG_STEPS on a PP>1 cache-mode PP0 (else 0); see
    # _lag_backup_ack_count. Cumulative counts of this rank's ack_backup_queue.
    _l3_ack_lag_steps: int = 0
    _l3_ack_lag_hist: Optional[deque] = None
    # SGLANG_HICACHE_DEVICE_WRITE_AHEAD under write_back (init_hicache); see
    # _write_ahead_device_tail.
    _device_write_ahead: bool = False
    _l3_ack_removed: int = 0

    # U2 (SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST): the sub-agent tracker, armed by
    # init_hicache on a PD prefill with write_back and the U2 TreeCore; else None.
    _k31_u2: Optional[_K31SubagentEvictFirst] = None
    _prompt_tail: Optional[PromptTailIndex] = None
    # Set while the padded tail leaf is inserted; the per-path cap skips that insert.
    _prompt_tail_leaf_insert: bool = False
    def __init__(
        self,
        params: CacheInitParams,
    ):
        self.req_to_token_pool = params.req_to_token_pool
        self.token_to_kv_pool_allocator = params.token_to_kv_pool_allocator
        self.disable = params.disable

        if params.enable_metrics:
            self.init_metrics_collector()
        self._enable_metrics_flag = params.enable_metrics
        self.enable_storage_metrics = False
        self.storage_metrics_collector: Optional[StorageMetricsCollector] = None
        self.extra_metric_labels = None

        assert params.tree_components is not None
        self.tree_components = tuple(params.tree_components)
        self.enable_session_radix_cache = params.enable_session_radix_cache
        component_registry = COMPONENT_REGISTRY
        if params.component_registry_override:
            component_registry = {
                **COMPONENT_REGISTRY,
                **params.component_registry_override,
            }
        self.components: dict[ComponentType, TreeComponent] = {
            ct: component_registry[ct](self, params) for ct in self.tree_components
        }
        self._components_tuple: tuple[TreeComponent, ...] = tuple(
            self.components.values()
        )
        # Whether SWA is enabled.
        self.is_swa_enabled = ComponentType.SWA in params.tree_components
        # Whether Mamba is enabled.
        self.is_mamba_enabled = ComponentType.MAMBA in params.tree_components
        # The tree holds no Mamba state but requests do: the cache only frees
        # each request's own state slot when it leaves (state-free PD decode).
        self.request_mamba_only = params.request_mamba_only
        assert not (self.request_mamba_only and self.is_mamba_enabled)
        # Whether the mamba extra (ping-pong) buffer is enabled.
        self.enable_mamba_extra_buffer = (
            params.enable_mamba_extra_buffer if self.is_mamba_enabled else False
        )
        # Required cache history, shared by retention, budgeting and transfers.
        self._sliding_window_size = (
            params.swa_retain_window if self.is_swa_enabled else None
        )
        self.decoder_swa_bounded_replay = params.decoder_swa_bounded_replay
        self.draft_swa_window = params.draft_swa_window
        # The TreeCore owns the tree member-var state (structure, LRUs, sizes,
        # evictable leaves) and drives the components' tree-level hooks.
        self._tree_core_backend = select_tree_core_backend(params)
        # A disabled tree holds nothing, so it reports no KV events and never
        # evicts; its eviction policy config is not built or validated.
        tree_params = (
            replace(
                params,
                enable_kv_cache_events=False,
                eviction_policy="lru",
                eviction_policy_config=None,
            )
            if self.disable
            else params
        )
        self.tree_core = create_tree_core(
            name=self._tree_core_backend,
            params=tree_params,
            components=self.components,
        )
        logger.info("Radix cache tree core: %s", self._tree_core_backend)
        # Components execute boundary actions through the tree core.
        for component in self.components.values():
            component.tree_core = self.tree_core
        self._k31_init_evict_batch()
        self._k31_init_wb_keep_state()
        self._k31_init_wb_async()
        self._k31_init_evict_coalesce()
        self._k31_init_evict_split()

        if (
            page_interleave_shard_size(params.token_to_kv_pool_allocator) > 1
            and not self.tree_core.supports_rotation_base
        ):
            # A core that does not model rotation_base would never decline a
            # cross-base graft, and the resulting cached path's page owners are
            # not one cyclic run: later readers take a negative allgather pad or
            # silently read another rank's scratch rows. Fail at construction
            # rather than corrupt reads at serve time.
            raise ValueError(
                "logical-page KV sharding requires a tree core that tracks "
                "rotation bases; "
                f"SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND={self._tree_core_backend!r} "
                "does not."
            )

        # Session ref tracking (--enable-session-radix-cache).
        self.session_refs = UnifiedSessionRefTracker(
            components=self._components_tuple,
            tree_core=self.tree_core,
            enable_session_radix_cache=self.enable_session_radix_cache,
        )

        self.sidecar_pool_specs: list[SidecarPoolSpec] = []

        # Always on; the try_* entries short-circuit on non-streaming reqs.
        self.session = StreamingSession(self)

        self.tp_group = params.tp_cache_group
        self.attn_cp_group = params.attn_cp_cache_group
        self.attn_tp_group = params.attn_tp_cache_group
        self.pp_group = params.pp_cache_group
        self.tp_world_size = (
            1
            if self.tp_group is None
            else torch.distributed.get_world_size(group=self.tp_group)
        )
        self.pp_rank = params.pp_rank
        self.pp_size = params.pp_size
        self.work_list: list[torch.distributed.Work] = []
        self.pp_sync_window = 1
        if envs.SGLANG_PP_SYNC_WINDOW.get() and self.pp_size > 1:
            self.pp_sync_window = self.pp_size + get_parallel().pp_async_batch_depth
            logger.info(
                "HiCache PP-sync window: %d rounds (SGLANG_PP_SYNC_WINDOW).",
                self.pp_sync_window,
            )
        self.pp_sync_rounds: deque[list[torch.distributed.Work]] = deque()

        # K31 H113 S3b: subagent keepalive (default off; PD prefill only).
        self._k31_keepalive: Optional[_K31SessionKeepalive] = None
        if k31_session_keepalive_requested():
            self._k31_init_keepalive(params)

        # K31 capH: the Mamba path cap also frees host copies (default off).
        self._k31_caph_on = False
        if os.environ.get("SGLANG_K31_MAMBA_PATH_CAP_HOST", "0") == "1":
            self._k31_init_caph()

        # HiCache D↔H defaults (overridden by init_hicache)
        self.cache_controller: Optional[HybridCacheController] = None
        self.host_pool_group = None  # set by attach_hybrid_pool_to_unified_cache
        # Host backups of restores whose host-to-device copies may still be in
        # flight, each with its copy's finish event; their host slots are
        # returned once the copy has finished.
        self._pending_restore_backups: list[tuple[object, RetractionBackup]] = []
        # Owns the storage backend lifecycle; built by init_hicache.
        self._storage_attachment: Optional[StorageAttachment] = None
        self.linker: Optional[UnifiedCacheLinkerWrapper] = None
        self.prefetch_stop_policy = "best_effort"
        self.prefetch_threshold = 256
        self.prefetch_timeout_base = 1.0
        self.prefetch_timeout_per_page = 0.25
        self.hicache_storage_pass_prefix_keys = False
        # Buffer-only host memory mode (host RAM as transient GPU↔storage
        # staging, not an L2 tier); resolved in init_hicache, which also
        # constructs the pipeline collaborator (None = cache mode).
        self.host_memory_mode = "cache"
        self.buffer_pipeline: Optional[BufferModePipeline] = None
        # Session of the insert whose actions are being applied (see ``insert``).
        self.insert_session_id: Optional[str] = None
        # Write-back Full-leaf eviction fences (see _wb_evict_overlap_stream).
        self._wb_evict_pd_prefill = False  # Set by init_hicache.
        self._wb_evict_relaxed_fence_logged = False
        self._wb_overlap_in_scope = not self.is_swa_enabled and not isinstance(
            self.token_to_kv_pool_allocator,
            (UnifiedSWAAllocatorBase, UnifiedMambaTokenToKVPoolAllocator),
        )
        self._wb_overlap_stream: Optional[torch.Stream] = None
        self._wb_overlap_max_seen_id = -1
        self._wb_overlap_watermark = -1
        self._wb_overlap_barrier_seq = 0
        self._wb_overlap_counts = {"overlap": 0, "fresh": 0, "scope": 0}
        # Batched write_back eviction (_backup_full_leaf_batched): host locks of
        # victims whose queued D2H copies the walk has not waited for yet.
        self._wb_batch_locks: list[tuple[NodeId, DecLockRefParams]] = []
        self._wb_batch_stream: Optional[torch.Stream] = None
        self._wb_batch_stats = [0, 0, 0]  # waits, victims, victims waited unlocked
        # Write-side dedupe: beliefs about what storage already holds, so
        # re-inserts of hot prefixes skip the redundant backup.
        self.storage_existence_cache = StorageExistenceCache()
        # Cumulative prefetch-outcome counters, exported through the
        # log_storage_metrics flow.
        self._prefetch_outcome_stats: dict[str, float] = {
            "attempts": 0,
            "issued": 0,
            "issued_assumed_stored": 0,
            "declined_too_short": 0,
            "declined_rate_limited": 0,
            "declined_anchor_lost": 0,
            "declined_device_covered": 0,
            "declined_host_oversize": 0,
            "declined_unservable_prefix": 0,
            "revoked_insufficient": 0,
            "revoked_full_miss": 0,
            "l3_demand_requests": 0,
            "l3_miss_tokens": 0,
            "l1l2_miss_tokens": 0,
            "full_miss_kv_absent": 0,
            "full_miss_kv_present": 0,
            # Lookups anchored past the deepest state (SGLANG_HICACHE_L3_READ_PAST_TREE_KV),
            # their hits, and the tokens those hits make reusable (tree KV + L3).
            "issued_past_tree_kv": 0,
            "hits_past_tree_kv": 0,
            "hit_tokens_past_tree_kv": 0,
            "lookups_logged": 0,
        }
        # Exclusive L2->L3 tiering: storage is written from the coldest host pages ahead
        # of eviction, not at L2 admission. Resolved in init_hicache.
        self._l3_write_on_host_evict = False
        self._l3_evict_write_reserve_fraction = 0.0
        # op id -> tokens of write-behind backups not yet acked; they count as
        # covered reserve so a slow ack does not re-issue deeper into the tail.
        self._write_behind_inflight: dict[int, int] = {}
        # Hybrid trees: op id -> node of a Mamba host-leaf write-behind backup in flight.
        self._write_behind_mamba_inflight: dict[int, NodeId] = {}
        # Mamba host states kept free or behind written leaves; 0 disables the walk.
        self._l3_mamba_leaf_reserve = 0
        # Step counter (not wall clock: the walk must run on every rank in the
        # same steps to keep backup issue order identical).
        self._write_behind_step = 0
        # Tail tokens the last walk found already in storage; they count as
        # covered until host eviction consumes them, so a steady state with a
        # fully tiered tail does not re-walk the heap every step.
        self._write_behind_clean_tokens = 0
        self._l3_wb_ack_credit = False
        self._l3_wb_walk_every = 4
        self._l3_stats_logged_at = 0.0
        # Belief TTL (0: off): PP0's clock picks the rotation step for every rank.
        self._l3_belief_ttl_s = 0.0
        self._l3_beliefs_rotated_at = time.monotonic()
        self._l3_tier_stats: dict[str, int] = {
            "wb_walks": 0,
            "wb_walk_us": 0,
            "wb_issued_tokens": 0,
            "wb_clean_tokens": 0,
            "wb_unbacked_tokens": 0,
            # Host evictions past the tail the walk knows is in storage: pages that left L2 without an L3 copy.
            "wb_evict_uncovered_tokens": 0,
            "wb_mamba_walks": 0,
            "belief_rotations": 0,
            "wb_mamba_leaf_issued_tokens": 0,
            # Diagnostics: write-behind ops by whether they carry a KDA state.
            "wb_full_ops_state": 0,
            "wb_full_ops_nostate": 0,
            "wb_full_tokens_state": 0,
            "wb_full_tokens_nostate": 0,
            "wb_mamba_ops_state": 0,
            "wb_mamba_ops_nostate": 0,
            "trace_state_key_not_last_page": 0,
            # Advisory pre-peek classification, not actual eviction/write outcomes.
            # The lifetime ledger records actual tombstones and their storage ACKs.
            "trace_mamba_evict_leaf_written": 0,
            "trace_mamba_evict_leaf_inflight": 0,
            "trace_mamba_evict_leaf_unwritten": 0,
            "trace_mamba_evict_leaf_unwritten_tokens": 0,
            "trace_mamba_evict_tombstone": 0,
            # Diagnostics: pages and states PP0 issues again after an earlier write, by the
            # age of that earlier write (the store may still hold them, or have dropped them).
            "trace_rewrite_pages_lt10m": 0,
            "trace_rewrite_pages_ge10m": 0,
            "trace_rewrite_states_lt10m": 0,
            "trace_rewrite_states_ge10m": 0,
            "trace_written_pages": 0,
            "trace_written_states": 0,
            # Diagnostics: every lookup (>= 8192 tokens) after PP0's first L3 write, by when PP0
            # wrote the first queried page (KV absent) or a state inside the found span (KV present).
            "trace_absent_never": 0,
            "trace_absent_lt7m": 0,
            "trace_absent_7to15m": 0,
            "trace_absent_ge15m": 0,
            "trace_present_state_lt7m": 0,
            "trace_present_state_older": 0,
            "trace_present_no_state": 0,
            # KV-absent lookups whose first page PP0 never wrote but where it wrote a later page
            # and a state of the span less than 7 min ago: the ancestors stayed in the tree and
            # only the tail went to L3 (a read that starts at the tree's KV end would hit).
            "trace_absent_tail_in_l3": 0,
            "trace_absent_tail_in_l3_tokens": 0,
        }
        self._l3_last_write_has_state = False
        self._l3_trace: Optional[dict] = None

        self._prompt_tail = self._init_prompt_tail()
        self.reset()
        logger.info(
            f"Init Unified Radix Cache. Components: {self.tree_components}. "
            f"Tree Core: {type(self.tree_core).__name__}"
        )

    def _all_reduce_attn_groups(self, tensor: torch.Tensor, op):
        reduced = False
        for group in (self.attn_cp_group, self.attn_tp_group):
            if group is not None and torch.distributed.get_world_size(group=group) > 1:
                torch.distributed.all_reduce(tensor, op=op, group=group)
                reduced = True
        if not reduced and self.tp_world_size > 1:
            torch.distributed.all_reduce(tensor, op=op, group=self.tp_group)

    def _drain_async_work(self):
        """
        Block until all outstanding async sends are consumed, then clear.

        Called at the start of each event round, so work_list holds the sends
        accumulated since the last round. This bounds it and applies
        backpressure when a downstream PP rank lags. Scheduler thread only.
        With SGLANG_PP_SYNC_WINDOW, only rounds older than pp_sync_window are waited.
        """
        with pp_bubble_diag.wait("drain"):
            if self.pp_sync_window > 1:
                self.pp_sync_rounds.append(self.work_list)
                self.work_list = []
                while len(self.pp_sync_rounds) >= self.pp_sync_window:
                    for work in self.pp_sync_rounds.popleft():
                        work.wait()
                return
            for work in self.work_list:
                work.wait()
            self.work_list.clear()

    def _all_reduce(self, data: torch.Tensor, tp_reduce_op: torch.distributed.ReduceOp):
        """
        Synchronize data across all TP and PP ranks.

        In particular, "tp_reduce_op" is performed on all TP ranks of the first PP rank,
        and then the result is propagated to all following PP ranks.

        Must be called in the scheduler thread.
        """
        if self.pp_rank == 0:
            self._all_reduce_attn_groups(data, tp_reduce_op)
        self._pp_sync(data)

    def agree_on_all_ranks(self, flags: list[bool]) -> list[bool]:
        """AND of per-rank flags with the same reduction as the drained counts
        (TP on PP0, then propagated along PP), so every rank decides alike."""
        data = torch.tensor(flags, dtype=torch.int)
        self._all_reduce(data, torch.distributed.ReduceOp.MIN)
        return [bool(flag) for flag in data.tolist()]

    def _pp_sync(self, data: torch.Tensor) -> None:
        """
        Synchronize data across the PP pipeline, where PPn (n>0) will receive PP0's data.
        """
        if self.pp_size <= 1 or self.pp_group is None:
            return
        if self.pp_rank > 0:
            with pp_bubble_diag.relay_wait():
                torch.distributed.recv(
                    data,
                    group_src=self.pp_rank - 1,
                    group=self.pp_group,
                    tag=P2PTag.HICACHE_PP_SYNC,
                )
        if self.pp_rank + 1 < self.pp_size:
            copy_of_data = data.clone()
            send_work = torch.distributed.isend(
                copy_of_data,
                group_dst=self.pp_rank + 1,
                group=self.pp_group,
                tag=P2PTag.HICACHE_PP_SYNC,
            )
            self.work_list.append(send_work)

    def init_cache_linker(self, cache_linker: UnifiedCacheLinker) -> None:
        """Attach an external KV store directly to the device pools."""
        self.linker = UnifiedCacheLinkerWrapper(self, cache_linker)
        if envs.SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE.get():
            self._init_external_load_quarantine()

    def _init_external_load_quarantine(self) -> None:
        # A withheld range is cut at tree pages and freed later as plain allocator ids.
        if page_interleave_shard_size(self.token_to_kv_pool_allocator) > 1:
            raise ValueError(
                "SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE needs an allocator page that "
                "is the tree page (no page-interleave sharding)"
            )
        self.external_load_quarantine = True
        self.check_hicache_events = self._check_linker_events_with_quarantine
        logger.info(
            "External load quarantine on: a failed load's slots wait for the linker "
            "before the allocator gets them back (SGLANG_ENABLE_EXTERNAL_LOAD_QUARANTINE)"
        )

    def reset(self) -> None:
        if self.linker is not None:
            if self.external_load_quarantine:
                # The allocator clear after every reset returns the held slots.
                self.linker.cache_linker.quarantine_clear()
                if self._q_mirror is not None:
                    for wait in self._q_mirror:
                        if wait is not None:
                            wait.quiet = True
                    self._q_mirror.clear()
                    self._q_pp_ready.clear()
                self._held_failed_loads = 0
                self._held_given_back = self._held_puts
                self.quarantined_tokens = 0
            self.linker.reset()
        self._reset_full()

    def _reset_full(self) -> None:
        """Full reset: destroy entire tree and all state."""
        # In-flight restores still read their host slots; finish them first.
        self._discard_restore_backups()
        self.tree_core.reset()
        self.session_refs.reset()
        self.detached_tokens = self.detached_mamba_slots = 0  # (the allocators are cleared next)
        if getattr(self, "_k31_keepalive", None) is not None:
            if self._k31_keepalive.diag is not None:  # K31 F5 window log
                self._k31_keepalive.diag.note("reset")
            self._k31_keepalive.tails.clear()  # K31 H113 S3b: the tree is gone

        # Reset Controller.
        self.session.slots.clear()
        self.ongoing_write_through: dict[int, _OngoingWriteThrough] = {}
        # Device write-ahead batches: locked until their rank-agreed ack commits.
        self.ongoing_write_ahead: dict[int, _OngoingWriteThrough] = {}
        self._wa_issue_steps: deque[int] = deque()
        self._wa_step = 0
        self._wa_evicted_tokens = 0
        self._wa_peak_evicted = 0.0
        self._wa_ready_count = 0
        self.ongoing_load_back: dict[int, _OngoingLoadBack] = {}
        self.enable_storage = False
        self.prefetch_loaded_tokens_by_reqid: dict[CacheRequestHandle, int] = {}
        self.prefetch_loaded_storage_start_by_reqid: dict[CacheRequestHandle, int] = {}
        self.ongoing_prefetch: dict[CacheRequestHandle, _OngoingPrefetch] = {}
        self._mamba_state_restores: dict[
            CacheRequestHandle, MambaStateRestoreOperation
        ] = {}
        self._storage_prefetch_wait: dict[CacheRequestHandle, _StoragePrefetchWait] = {}
        # Rank-agreed L3-hit tokens not yet resolved as usable or unfulfilled.
        # Cache-mode entries survive L3->L2 until H2D succeeds or admission
        # fails; buffer-mode entries survive staging until the H2D ack.
        self._storage_prefetch_hit_remaining_by_reqid: dict[
            CacheRequestHandle, int
        ] = {}
        self.storage_prefetch_retries = StoragePrefetchRetries()
        self.ongoing_backup: dict[int, tuple[NodeId, DecLockRefParams]] = {}
        if self._storage_write_back is not None:
            self._storage_write_back.reset()
        self._write_behind_inflight.clear()
        self._write_behind_mamba_inflight.clear()
        self._write_behind_clean_tokens = 0
        self._reset_ack_lag()
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.reset()
            # The dropped writes' content no longer reaches a storage ack.
            self.storage_existence_cache.clear_inflight()

        if self.cache_controller is not None:
            self._k31_wb_async_quiesce()
            self.cache_controller.reset()
            self.cache_controller.mem_pool_host.clear()
            self.enable_storage = self.cache_controller.enable_storage

        self.tree_core.kv_events.record_all_cleared()

    def init_hicache(self, server_args: ServerArgs, params: CacheInitParams) -> None:
        """Initialize HiCache infrastructure."""
        self.host_memory_mode = get_memory().hicache_host_memory_mode
        if self.host_memory_mode == "buffer_only":
            supported = {
                ComponentType.FULL,
                ComponentType.SWA,
                ComponentType.AUXILIARY_SWA,
                ComponentType.MAMBA,
            }
            if not set(self.tree_components) <= supported:
                raise ValueError(
                    "--hicache-host-memory-mode buffer_only supports only "
                    "FULL/SWA/AUXILIARY_SWA/MAMBA unified trees; got components "
                    f"{sorted(ct.name for ct in self.tree_components)}."
                )
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
            attach_hybrid_pool_to_unified_cache,
        )

        self.load_cache_event = threading.Event()
        self.sidecar_pool_specs.clear()
        self.extra_metric_labels = get_observability().extra_metric_labels
        self._storage_attachment = StorageAttachment(self)

        # Parse storage config once, share with assembler and tree
        storage_backend = get_memory().hicache_storage_backend
        storage_extra_config = None
        storage_prefetch_threshold = 256
        prefetch_timeout_base = 1.0
        prefetch_timeout_per_ki_token = 0.25
        hicache_storage_pass_prefix_keys = False
        if storage_backend is not None:
            (
                storage_extra_config,
                storage_prefetch_threshold,
                prefetch_timeout_base,
                prefetch_timeout_per_ki_token,
                hicache_storage_pass_prefix_keys,
            ) = HybridCacheController.parse_storage_backend_extra_config(
                get_memory().hicache_storage_backend_extra_config
            )
            if server_args.file_storage_path:
                storage_extra_config = dict(storage_extra_config or {})
                storage_extra_config.setdefault(
                    "file_storage_path", server_args.file_storage_path
                )
        storage_prefetch_threshold = (
            self._storage_attachment.resolve_prefetch_threshold(
                storage_prefetch_threshold
            )
        )

        attach_hybrid_pool_to_unified_cache(
            self,
            params,
            server_args,
            load_cache_event=self.load_cache_event,
            storage_backend=storage_backend,
            storage_extra_config=storage_extra_config,
            storage_prefetch_threshold=storage_prefetch_threshold,
        )
        # Tag HiCache enablement on the TreeCore.
        if self.cache_controller is not None:
            self.tree_core.set_hicache_enabled()
            if self.supports_swa():
                swa = self.components[ComponentType.SWA]
                self.tree_core.has_swa_host_pool = swa._swa_kv_pool_host is not None

        self._l3_write_on_host_evict = bool(
            envs.SGLANG_HICACHE_L3_WRITE_ON_HOST_EVICT.get()
            and self.cache_controller is not None
            and self.cache_controller.enable_storage
        )
        self._l3_saved_token_threshold = (
            envs.SGLANG_HICACHE_L3_SAVED_TOKEN_THRESHOLD.get()
        )
        self._inflight_admission_waits = max(
            0, envs.SGLANG_HICACHE_L3_INFLIGHT_ADMISSION_WAITS.get()
        )
        self._l3_wb_ack_credit = envs.SGLANG_HICACHE_L3_WB_ACK_CREDIT.get()
        self._l3_wb_walk_every = max(1, envs.SGLANG_HICACHE_L3_WB_WALK_EVERY.get())
        self._init_ack_lag()
        self._l3_write_state_on_tombstone = (
            envs.SGLANG_HICACHE_L3_WRITE_STATE_ON_TOMBSTONE.get()
        )
        if self._l3_write_state_on_tombstone:
            if (
                self.host_memory_mode != "cache"
                or not self.is_mamba_enabled
                or self.cache_controller is None
                or not self.cache_controller.enable_storage
            ):
                raise ValueError(
                    "SGLANG_HICACHE_L3_WRITE_STATE_ON_TOMBSTONE requires "
                    "a Mamba host cache and storage backend"
                )
            # Fail at initialization with an extension missing the two-phase walk.
            self.tree_core.begin_mamba_host_eviction(0, min_depth=8192)
            if envs.SGLANG_HICACHE_L3_TOMBSTONE_ASYNC.get():
                self._l3_tombstone_pending = {}
                self._l3_tombstone_reserve = max(0, envs.SGLANG_HICACHE_L3_TOMBSTONE_RESERVE.get())
                logger.info(
                    "HiCache L3 state tombstones written asynchronously (reserve %d host states).",
                    self._l3_tombstone_reserve,
                )
        self._l3_lifetime_ledger = None
        if self.pp_rank == 0 and envs.SGLANG_HICACHE_L3_LIFETIME_LEDGER.get():
            self._l3_lifetime_ledger = L3LifetimeLedger.from_env(
                self.pp_rank, get_parallel().tp_rank
            )
            if self._l3_lifetime_ledger is not None:
                self.tree_core.set_l3_lifetime_ledger_enabled(True)
        if self._l3_write_on_host_evict:
            if self.host_memory_mode == "buffer_only":
                raise ValueError(
                    "SGLANG_HICACHE_L3_WRITE_ON_HOST_EVICT needs a host cache tier; "
                    "it does not apply to --hicache-host-memory-mode buffer_only"
                )
            # Fails here, not at the first walk, on a Rust extension without the peek.
            self.tree_core.peek_host_eviction_candidates(BASE_COMPONENT_TYPE, 0)
            self._l3_evict_write_reserve_fraction = (
                envs.SGLANG_HICACHE_L3_EVICT_WRITE_RESERVE_FRACTION.get()
            )
            self._l3_belief_ttl_s = envs.SGLANG_HICACHE_L3_BELIEF_TTL_S.get()
            logger.info(
                "HiCache L3 write-on-host-evict enabled: reserve fraction %.3f "
                "of host pool (%d tokens)",
                self._l3_evict_write_reserve_fraction,
                int(
                    self._l3_evict_write_reserve_fraction
                    * self.cache_controller.mem_pool_host.size
                ),
            )
            self._l3_tier_final = WriteOnHostEvictFinalStats.register(self)
            if envs.SGLANG_HICACHE_L3_TRACE.get() and self.pp_rank == 0:
                self._l3_trace = dict(kv={}, state={}, writes_logged=0, absent_logged=0,
                                      present_logged=0, queried_logged=0)
            if (
                envs.SGLANG_HICACHE_L3_WRITE_MAMBA_HOST_LEAVES.get()
                and self.is_mamba_enabled
            ):
                self.tree_core.peek_mamba_host_eviction_leaves(0)
                states = self.cache_controller.mem_pool_host.get_pool(
                    PoolName.MAMBA
                ).size
                self._l3_mamba_leaf_reserve = max(
                    1, int(self._l3_evict_write_reserve_fraction * states)
                )
                logger.info(
                    "HiCache L3 write-on-host-evict: also writing the host leaves "
                    "among the %d coldest of %d Mamba host states",
                    self._l3_mamba_leaf_reserve,
                    states,
                )

        if self.host_memory_mode == "buffer_only":
            self.tree_core.set_host_memory_buffer_only()
            swa = self.components.get(ComponentType.SWA)
            auxiliary_swa = self.components.get(ComponentType.AUXILIARY_SWA)
            validate_buffer_only_stack(
                sidecar_pool_specs=self.sidecar_pool_specs,
                host_pool_group=self.host_pool_group,
                swa_component=swa,
                auxiliary_swa_component=auxiliary_swa,
                storage_prefetch_threshold=storage_prefetch_threshold,
            )
            self.buffer_pipeline = self.components[
                ComponentType.FULL
            ].create_buffer_pipeline(
                max_context_len=get_model().context_length or 0,
                swa_component=swa,
                auxiliary_swa_component=auxiliary_swa,
                # Leak backstop only: the queue is charged once per unique node
                # span across pools; a cap binding on live content would
                # drop-newest and punch storage holes.
                write_backlog_cap=2 * self.token_to_kv_pool_allocator.size_full,
            )
        # State initialization
        if self.buffer_pipeline is not None:
            self.cache_controller.host_write_staged_tokens_fn = lambda: (
                self.buffer_pipeline.write_staged_tokens_
            )
            # Pools a component's backups stage through besides the stock
            # ones (an entry may alias the anchor's host pool).
            for component in self.components.values():
                for entry in component.buffer_mode_host_pool_entries(
                    self.host_pool_group
                ):
                    self.cache_controller.register_host_pool_entry(entry)
        self.write_through_threshold = (
            1 if get_memory().hicache_write_policy == "write_through" else 2
        )
        self.is_write_back = (
            self.cache_controller is not None
            and self.cache_controller.write_policy == "write_back"
        )
        self._wb_evict_pd_prefill = (
            get_disagg().disaggregation_mode == "prefill"
            and envs.SGLANG_HICACHE_WB_EVICT_RELAXED_FENCE.get()
        )
        self._wb_evict_batch = (
            self.is_write_back
            and self.buffer_pipeline is None
            and self._wb_overlap_in_scope
            and envs.SGLANG_HICACHE_WB_EVICT_BATCH.get()
        )
        if self._wb_evict_batch:
            logger.info(
                "HiCache write_back eviction: one D2H wait per eviction walk "
                "(SGLANG_HICACHE_WB_EVICT_BATCH)."
            )
        self._device_write_ahead = (
            self.is_write_back
            and self.buffer_pipeline is None
            and envs.SGLANG_HICACHE_DEVICE_WRITE_AHEAD.get()
        )
        self._write_ahead_stream_ = None
        if self._device_write_ahead:
            logger.info(
                "HiCache write_back: device LRU tail written ahead of eviction "
                "(SGLANG_HICACHE_DEVICE_WRITE_AHEAD, K=%.1f, tail %d..%d tokens).",
                envs.SGLANG_HICACHE_DEVICE_WRITE_AHEAD_K.get(),
                envs.SGLANG_HICACHE_DEVICE_WRITE_AHEAD_MIN_TOKENS.get(),
                envs.SGLANG_HICACHE_DEVICE_WRITE_AHEAD_MAX_TOKENS.get(),
            )
        self._init_mamba_path_cap_counts_host()
        self._init_mamba_demote_watch()
        self._storage_write_back = StorageWriteBack.create(self)
        # Pre-seed the logical dropped-tokens series.
        if self.metrics_collector is not None and self.cache_controller is not None:
            reasons = ["host_pressure"]
            if self._tracks_write_through_unbacked_evictions():
                reasons.append("write_through_unbacked_eviction")
            for reason in reasons:
                self.metrics_collector.increment_dropped_tokens(
                    num_tokens=0,
                    reason=reason,
                    pool=PoolName.KV.value,
                )
        self.load_back_threshold = 10
        self.prefetch_stop_policy = get_memory().hicache_storage_prefetch_policy
        if os.environ.get("SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST", "0") == "1":
            self._k31_init_u2()

        # Runtime attach/detach of the L3 backend (startup, admin API, atexit).
        atexit.register(self.shutdown)

        if storage_backend is not None:
            self._storage_attachment.apply_runtime_config(
                storage_backend=storage_backend,
                prefetch_threshold=storage_prefetch_threshold,
                prefetch_timeout_base=prefetch_timeout_base,
                prefetch_timeout_per_ki_token=prefetch_timeout_per_ki_token,
                hicache_storage_pass_prefix_keys=hicache_storage_pass_prefix_keys,
                enable_storage=self.cache_controller.enable_storage,
                enable_storage_metrics=self._enable_metrics_flag,
                extra_metric_labels=self.extra_metric_labels,
            )

    def _init_mamba_path_cap_counts_host(self) -> None:
        """SGLANG_MAMBA_PATH_CAP_COUNTS_HOST: --mamba-max-states-per-path also
        counts host copies, and a capped state loses its host copy. Off by default."""
        if not envs.SGLANG_MAMBA_PATH_CAP_COUNTS_HOST.get():
            return
        cap = (
            self.components[ComponentType.MAMBA].mamba_max_states_per_path
            if self.is_mamba_enabled
            else -1
        )
        if (
            cap < 0
            or self.cache_controller is None
            or self.host_memory_mode == "buffer_only"
        ):
            logger.info(
                "SGLANG_MAMBA_PATH_CAP_COUNTS_HOST ignored: it needs a Mamba tree with "
                "--mamba-max-states-per-path and a HiCache host tier in cache mode"
            )
            return
        self.tree_core.set_mamba_path_cap_counts_host(True)
        self._mamba_path_cap_counts_host = True
        self.mamba_retention_counts = {"path_cap_host_frees": 0}
        logger.info(
            "Mamba path cap counts host copies (cap %d, tree core %s)",
            cap,
            type(self.tree_core).__name__,
        )

    def _init_mamba_demote_watch(self) -> None:
        """A write_back demote of a leaf whose Full KV is already on host drops a
        device-only Mamba state: count those (SGLANG_LOG_MAMBA_DEMOTE_DROPS), or
        copy the state to host first (SGLANG_HICACHE_MAMBA_BACKUP_BEFORE_DEMOTE)."""
        backup = envs.SGLANG_HICACHE_MAMBA_BACKUP_BEFORE_DEMOTE.get()
        if not (backup or envs.SGLANG_LOG_MAMBA_DEMOTE_DROPS.get()):
            return
        if (
            not self.is_mamba_enabled
            or self.cache_controller is None
            or self.host_memory_mode == "buffer_only"
            or not self.is_write_back
        ):
            logger.info(
                "Mamba demote watch ignored: it needs a Mamba tree with a "
                "write_back HiCache host tier in cache mode"
            )
            return
        self._mamba_demote_watch = True
        self._mamba_backup_before_demote = backup
        self.mamba_retention_counts = {
            **(self.mamba_retention_counts or {}),
            "demote_state_drops": 0,
            "demote_state_copies": 0,
            "demote_copy_restores": 0,
            # Load-backs of a host-only Mamba state refused, by reason; and those
            # where the request then continues from a device anchor past the root.
            "lb_refused_held": 0,
            "lb_refused_quota": 0,
            "lb_refused_capacity": 0,
            "lb_refused_alloc": 0,
            "lb_refused_nonzero_prefix": 0,
        }
        self._demote_copied_nodes = set()
        logger.info("Mamba demote watch on, back up before demote %s", backup)

    def _count_mamba_load_back_refusal(self, req, reason: str) -> None:
        """A refused load-back of a request that matched a host-only Mamba state."""
        if (
            self._mamba_demote_watch
            and req is not None
            and req.mamba_host_hit_length > 0
        ):
            self.mamba_retention_counts[f"lb_refused_{reason}"] += 1

    def _watch_backed_leaf_state(self, node_id: NodeId) -> None:
        """Before a backed leaf's demote: copy its device-only Mamba state to host
        and land the copy, or count the state the demote drops."""
        if not self.tree_core.is_backuped(node_id):
            return
        _, comp_xfers = self.tree_core.build_backup_spec(node_id)
        if ComponentType.MAMBA not in comp_xfers:
            return
        counts = self.mamba_retention_counts
        if self._mamba_backup_before_demote:
            mamba_host_pool = self.host_pool_group.get_pool(PoolName.MAMBA)
            if mamba_host_pool is not None and mamba_host_pool.available_size() < 1:
                self.evict_host(1, ComponentType.MAMBA)
            if self.backup_node_for_write_back(node_id):
                counts["demote_state_copies"] += 1
                self._demote_copied_nodes.add(node_id)
                return
        counts["demote_state_drops"] += 1

    def register_sidecar_pool(
        self, spec: SidecarPoolSpec, entry: Optional[PoolEntry] = None
    ) -> None:
        if entry is not None:
            if self.cache_controller is None:
                raise RuntimeError("HiCache controller is not attached.")
            self.cache_controller.register_host_pool_entry(entry)
        self.sidecar_pool_specs.append(spec)

    def release_host_resources(self) -> None:
        if self.linker is not None:
            self.linker.close()
        if self.host_pool_group is not None:
            self.host_pool_group.destroy()

    @rank_consensus(
        same_params=["params"],
        same_results=["result.full_kv_hit_length", "result.swa_host_hit_length"],
    )
    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        if self._k31_u2 is not None and params.req is not None:
            self._k31_u2.on_admit(params.req)
            self._k31_u2_maybe_log()
        result = self.session.try_match_prefix(params)
        if result is not None:
            return result
        return self._match_tree(params)

    def _match_tree(self, params: MatchPrefixParams) -> MatchResult:
        if self.disable:
            return self.tree_core.empty_match_result
        if params.full_kv_only:
            assert self.supports_full_kv_only_match()
            return self._match_full_kv_only(params)
        result = self.tree_core.match_prefix(params)
        # Apply the walk's actions (e.g. a pending write-through relocation on
        # a split) before the finalizers, which can evict or raise.
        self._apply_cache_actions(result.cache_actions)
        tail = None
        if self._prompt_tail is not None and params.req is not None and params.cow_mamba:
            result, tail = self._match_prompt_tail(params, result)
        result = self._finalize_match_result(params, result)
        if tail is not None:
            self._adopt_prompt_tail_state(params.req, tail, result.best_match_node)
        if params.req is not None and self._k31_prev_hold is not None:
            node = result.best_match_node
            if node is not None and not self.tree_core.is_root(node):
                self._k31_prev_hold.k31_note_prev_state_match(
                    rid=params.req.rid,
                    node_id=node,
                    tokens=result.device_prefix_len + result.host_hit_length,
                )
        return result

    def _finalize_match_result(
        self, params: MatchPrefixParams, result: MatchResult
    ) -> MatchResult:
        for component in self._components_tuple:
            result = component.finalize_match_result_in_cache(params, result)
        # Finalizers must not emit actions; the walk's were applied above.
        assert not result.cache_actions
        # PD decode has no linker load-back path, so it only offloads.
        if (
            self.linker is not None
            and params.req is not None
            and get_disagg().disaggregation_mode != "decode"
            and not params.req.wd_no_load  # (a void round computed again)
        ):
            result = self.linker.match(params.key, params.req, result)
        return result

    def supports_full_kv_only_match(self) -> bool:
        # Host or external-store hits carry Mamba-gated load plans.
        return (
            (self.is_mamba_enabled or self.request_mamba_only)
            and not self.disable
            and self.cache_controller is None
            and self.linker is None
        )

    def _match_full_kv_only(self, params: MatchPrefixParams) -> MatchResult:
        """The deepest FULL-KV device hit, past the last cached Mamba state. The
        caller supplies the request's Mamba state, so nothing is copied from the
        tree. The regular walk still splits the matched node and refreshes LRU."""
        assert not params.cow_mamba, "a FULL-KV-only hit has no Mamba state to copy"
        result = self.tree_core.match_prefix(params)
        self._apply_cache_actions(result.cache_actions)
        matched_len, node, _ = self.tree_core.match_full_device_prefix(params.key)
        result = result._replace(cache_actions=())
        if matched_len <= result.device_prefix_len:
            return result
        return result._replace(
            device_prefix_len=matched_len,
            last_device_node=node,
            last_host_node=node,
            best_match_node=node,
            mamba_branching_seqlen=None,
        )

    def supports_fast_match_prefix(self) -> bool:
        return self.tree_core.supports_fast_match_prefix()

    def peek_prefix_len(self, key: RadixKey) -> Optional[int]:
        if self.disable:
            return 0
        return self.tree_core.peek_prefix_len(key)

    def touch_prefix(self, key: RadixKey) -> None:
        # Tree walk only; skips match_prefix's session shortcut, finalizers and linker.
        if self.disable:
            return
        result = self.tree_core.match_prefix(MatchPrefixParams(key=key))
        self._apply_cache_actions(result.cache_actions)

    def supports_prefix_sharing(self) -> bool:
        return not self.disable

    @rank_consensus(
        same_params=["len(params.key)"],
        same_results=["result.prefix_len"],
    )
    def insert(self, params: InsertParams) -> InsertResult:
        if self.disable:
            return InsertResult(prefix_len=0)
        # Fail fast on re-entrancy without touching the in-flight walk.
        assert not self.tree_core.has_ongoing_insert(), "re-entrant insert"
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.begin_insert_walk(
                is_request_end=params.is_request_end, key_len=len(params.key)
            )
        # External linker offloads (BackupKV) issued by this insert carry its session.
        self.insert_session_id = params.session_id
        # Pump the resumable insert, applying each step's actions at its barrier.
        try:
            step = self.tree_core.begin_insert(params)
            while True:
                self._apply_cache_actions(step.actions)
                if step.result is not None:
                    # Walk actions flow through the steps; the result is action-free.
                    assert not step.result.cache_actions
                    if self.buffer_pipeline is not None:
                        self.buffer_pipeline.on_insert_complete(step.result)
                    self._wb_overlap_observe(step.result.last_device_node)
                    return step.result
                step = self.tree_core.resume_insert()
        finally:
            # Drain still-pending actions so frees reach the allocator on abort.
            try:
                self._apply_cache_actions(self.tree_core.end_insert())
            finally:
                self.insert_session_id = None
            if self.buffer_pipeline is not None:
                self.buffer_pipeline.end_insert_walk()

    @rank_consensus(same_params=True, same_results=True)
    def evict(self, params: EvictParams) -> EvictResult:
        return self._evict(params)

    @rank_consensus(
        same_params=["params", "allocation_reclaim_satisfied is not None"],
        same_results=True,
    )
    def evict_for_alloc(
        self,
        params: EvictParams,
        *,
        allocation_reclaim_satisfied: Optional[Callable[[], bool]] = None,
    ) -> EvictResult:
        """Evict using component shortfalls or cumulative joint-reclaim quotas.

        Without ``allocation_reclaim_satisfied``, ``params`` contains component
        shortfalls. These become availability targets, allowing collateral frees
        to satisfy an allocation before its requested eviction count is reached.

        With ``allocation_reclaim_satisfied``, ``params`` instead contains
        cumulative reclaim quotas and component-local targets are bypassed.
        The pure predicate may stop the walk before those quotas are reached;
        the allocator must prepare and recheck actual capacity after the walk.
        """
        if self.disable:
            return EvictResult()
        if allocation_reclaim_satisfied is not None:
            return self._evict(
                params, allocation_reclaim_satisfied=allocation_reclaim_satisfied
            )

        request_by_type = self._evict_request_by_type(params)
        available_size_targets = {
            ct: (ct, self._component_available_size(ct) + request_cnt)
            for ct, request_cnt in request_by_type.items()
            if request_cnt > 0
        }
        allocator = self.token_to_kv_pool_allocator
        mamba_full_donor = allocator.mamba_full_cache_donor()
        mamba_target = available_size_targets.get(ComponentType.MAMBA)
        initial_params = params
        if mamba_target is not None and mamba_full_donor is not None:
            # Full KV can supply bytes but cannot recycle Mamba virtual IDs.
            mamba_id_shortfall = max(
                0,
                mamba_target[1]
                - self.req_to_token_pool.mamba_allocator.available_size(),
            )
            initial_params = EvictParams(
                num_tokens=params.num_tokens,
                swa_num_tokens=params.swa_num_tokens,
                mamba_num=mamba_id_shortfall,
            )
        result = self._evict(initial_params, available_size_targets)

        if mamba_target is not None and mamba_full_donor is not None:
            mamba_full_donor.prepare_mamba_allocation(mamba_target[1])
            mamba_free_ids = self.req_to_token_pool.mamba_allocator.available_size()
            mamba_capacity = self._component_available_size(ComponentType.MAMBA)

            if mamba_free_ids >= mamba_target[1] and mamba_capacity < mamba_target[1]:
                full_evictable = self.full_evictable_size()
                if full_evictable > 0:
                    donor_result = self._evict(
                        EvictParams(num_tokens=full_evictable),
                        {ComponentType.FULL: mamba_target},
                    )
                    result.num_tokens_evicted += donor_result.num_tokens_evicted
                    result.swa_num_tokens_evicted += donor_result.swa_num_tokens_evicted
                    result.mamba_num_evicted += donor_result.mamba_num_evicted

                # Preserve Mamba-victim recovery if Full cannot fund the target.
                if (
                    self._component_available_size(ComponentType.MAMBA)
                    < mamba_target[1]
                ):
                    mamba_evictable = self.mamba_evictable_size()
                    if mamba_evictable > 0:
                        fallback_result = self._evict(
                            EvictParams(mamba_num=mamba_evictable),
                            {ComponentType.MAMBA: mamba_target},
                        )
                        result.num_tokens_evicted += fallback_result.num_tokens_evicted
                        result.swa_num_tokens_evicted += (
                            fallback_result.swa_num_tokens_evicted
                        )
                        result.mamba_num_evicted += fallback_result.mamba_num_evicted

        return result

    @staticmethod
    def _evict_request_by_type(params: EvictParams) -> dict[ComponentType, int]:
        return {
            ComponentType.FULL: params.num_tokens,
            ComponentType.SWA: params.swa_num_tokens,
            ComponentType.MAMBA: params.mamba_num,
            ComponentType.C128: 0,
        }

    def _component_available_size(self, component_type: ComponentType) -> int:
        """Return capacity usable by the component's next allocation.

        Shared allocators expose schedulable capacity, which includes peer holes
        that an urgent allocator flush can reclaim without further eviction.
        """
        if component_type == ComponentType.FULL:
            if self.supports_swa():
                return self.token_to_kv_pool_allocator.full_available_size()
            return self.token_to_kv_pool_allocator.available_size()
        if component_type == ComponentType.SWA:
            return self.token_to_kv_pool_allocator.swa_available_size()
        if component_type == ComponentType.MAMBA:
            return self.req_to_token_pool.mamba_allocator.schedulable_available_size()
        raise ValueError(f"Unsupported cache component: {component_type}")

    def _evict(self, params: EvictParams, *args, **kwargs) -> EvictResult:
        if self.forward_clock is not None:
            # Unlocked nodes: no launched forward touches them (forward_safe_free).
            with self.forward_clock.evicting_tree():
                return self._evict_deferred(params, *args, **kwargs)
        return self._evict_deferred(params, *args, **kwargs)

    def _evict_deferred(self, params: EvictParams, *args, **kwargs) -> EvictResult:
        # Eviction frees unlocked nodes only, never an in-flight transfer's pages: apply them
        # now even under defer_device_frees, or an allocation that evicts to make room fails.
        sink = getattr(self, "_deferred_free_sink", None)
        if sink is None:
            return self._evict_impl(params, *args, **kwargs)
        self._deferred_free_sink = None
        try:
            return self._evict_impl(params, *args, **kwargs)
        finally:
            self._deferred_free_sink = sink

    def _evict_impl(
        self,
        params: EvictParams,
        available_size_targets: Optional[
            dict[ComponentType, tuple[ComponentType, int]]
        ] = None,
        *,
        allocation_reclaim_satisfied: Optional[Callable[[], bool]] = None,
    ) -> EvictResult:
        if self.disable:
            return EvictResult()
        start_time = time.perf_counter()
        tracker = {ct: 0 for ct in self.tree_components}

        if self._wb_evict_relaxed_fence():
            self._flush_queued_writes_fenced()
        request_by_type = self._evict_request_by_type(params)
        self._evict_components(
            request_by_type,
            tracker,
            available_size_targets=available_size_targets,
            allocation_reclaim_satisfied=allocation_reclaim_satisfied,
        )

        if (
            self.cache_controller is not None
            and self.cache_controller.write_policy == "write_back"
            and not (
                self._k31_evict_coalesce and self._k31_skip_idle_write_back_drain()
            )
        ):
            self.writing_check(write_back=True)
        if self._device_write_ahead:
            self._wa_evicted_tokens += tracker[BASE_COMPONENT_TYPE]

        # Report full-layer tokens only
        self.update_eviction_metrics(tracker[BASE_COMPONENT_TYPE], start_time)
        if self._k31_u2 is not None:
            self._k31_u2_maybe_log()
        return EvictResult(
            num_tokens_evicted=tracker[BASE_COMPONENT_TYPE],
            swa_num_tokens_evicted=tracker.get(ComponentType.SWA, 0),
            mamba_num_evicted=tracker.get(ComponentType.MAMBA, 0),
        )

    def _free_values(
        self,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
    ) -> None:
        """Free a tree-side step's returned device and host values right away."""
        # Both drains must run even if one raises.
        try:
            self._drain_device_frees(device_frees)
        finally:
            self._drain_host_frees(host_frees)

    def _apply_eviction_result(self, result: BaseEvictionResult) -> None:
        """Drain a tree step before the next allocator-dependent decision."""
        try:
            self._free_values(result.device_frees, result.host_frees)
        finally:
            self._apply_cache_actions(result.cache_actions)
            self._drain_l3_lifetime_events()

    def _drain_l3_lifetime_events(self) -> None:
        if self._l3_lifetime_ledger is not None:
            self._l3_lifetime_ledger.drain_tree(self.tree_core)

    def _accumulate_tracker(
        self,
        tracker: dict[ComponentType, int],
        delta: dict[ComponentType, int],
    ) -> None:
        """Fold a step result's evicted delta into the running totals."""
        for ct, n in delta.items():
            tracker[ct] += n

    def _evict_device_next_node(
        self, component_type: ComponentType, tracker: dict[ComponentType, int]
    ) -> tuple[Optional[NodeId], bool]:
        """Advance the eviction walk one node, consuming its step result."""
        result = self.tree_core.evict_device_next_node(component_type, tracker)
        if result.mamba_backup_node_id is not None:
            assert component_type == ComponentType.MAMBA and result.node_id is None
            assert (
                not result.device_frees
                and not result.host_frees
                and not result.tracker
                and not result.cache_actions
            )
            # Reserve a host state slot and wait for the backup acknowledgment
            # before freeing device state. If allocation fails, eviction still
            # proceeds to make room on the device.
            node_id = result.mamba_backup_node_id
            mamba_host_pool = self.host_pool_group.get_pool(PoolName.MAMBA)
            if mamba_host_pool is not None and mamba_host_pool.available_size() < 1:
                self.evict_host(1, ComponentType.MAMBA)
            if not self._k31_wb_keep_state:
                self.backup_node_for_write_back(node_id)
            else:
                # sgl-project/sglang#50841: the node may be backed up (Full KV
                # on host) with this state on device only.
                incremental = self.tree_core.is_backuped(node_id)
                backed = self.backup_node_for_write_back(node_id)
                self._k31_wb_keep_count(0 if backed else 2, incremental)
                if not backed:
                    logger.warning(
                        "write_back: Mamba checkpoint dropped without backup "
                        "due to host memory pressure, node %d",
                        node_id,
                    )
            result = self.tree_core.finish_mamba_state_eviction(node_id)
        elif result.swa_backup_node_id is not None:
            assert component_type == ComponentType.SWA and result.node_id is None
            assert (
                not result.device_frees
                and not result.host_frees
                and not result.tracker
                and not result.cache_actions
            )
            # The backup can cover several unbacked SWA segments. Reserve host
            # space for the whole window before copying it, then resume eviction
            # even if host allocation fails.
            node_id = result.swa_backup_node_id
            needed = result.swa_backup_num_tokens
            swa_host_pool = self.host_pool_group.get_pool(PoolName.SWA)
            if swa_host_pool is not None and swa_host_pool.available_size() < needed:
                self.evict_host(needed, ComponentType.SWA)
            self.backup_node_for_write_back(node_id)
            result = self.tree_core.finish_swa_state_eviction(node_id)
        self._apply_eviction_result(result)
        if self._tracks_write_through_unbacked_evictions():
            self._record_dropped_tokens(
                result.unbacked_tokens,
                reason="write_through_unbacked_eviction",
            )
        self._accumulate_tracker(tracker, result.tracker)
        return result.node_id, result.made_progress

    def _evict_device_leaf(
        self, node_id: NodeId, tracker: dict[ComponentType, int]
    ) -> Optional[BackupKV]:
        """Evict one device leaf, consuming its step result; returns the
        deferred write-back BackupKV when one must run before the demote."""
        result = self.tree_core.evict_device_leaf(node_id, self.is_write_back)
        self._apply_eviction_result(result)
        if self._tracks_write_through_unbacked_evictions():
            self._record_dropped_tokens(
                result.unbacked_tokens,
                reason="write_through_unbacked_eviction",
            )
        self._accumulate_tracker(tracker, result.tracker)
        return result.backup_kv

    def _demote(self, node_id: NodeId, tracker: dict[ComponentType, int]) -> None:
        """Demote a backed-up node, consuming its step result."""
        result = self.tree_core.demote(node_id)
        self._apply_eviction_result(result)
        self._accumulate_tracker(tracker, result.tracker)

    def _drop_subtree_no_host(
        self, node_id: NodeId, tracker: dict[ComponentType, int]
    ) -> bool:
        """Run the write-back drop fallback, consuming its step result."""
        result = self.tree_core.drop_subtree_no_host(node_id)
        self._apply_eviction_result(result)
        if result.is_dropped:
            self._record_dropped_tokens(
                result.tracker.get(BASE_COMPONENT_TYPE, 0), reason="host_pressure"
            )
        self._accumulate_tracker(tracker, result.tracker)
        return result.is_dropped

    def _evict_components(
        self,
        request_by_type: dict[ComponentType, int],
        tracker: dict[ComponentType, int],
        available_size_targets: Optional[
            dict[ComponentType, tuple[ComponentType, int]]
        ] = None,
        *,
        allocation_reclaim_satisfied: Optional[Callable[[], bool]] = None,
    ) -> None:
        # Buffer mode: eviction always wins over queued backup intents — a
        # destroyed victim's intent is stale-swept and the content rewrites
        # after its recompute.
        last_mamba_donor_check = 0
        mamba_donor_prepared = False

        def target_reached(component_type: ComponentType) -> bool:
            nonlocal last_mamba_donor_check, mamba_donor_prepared
            if allocation_reclaim_satisfied is not None:
                return allocation_reclaim_satisfied()
            if available_size_targets is None:
                return False
            target = available_size_targets.get(component_type)
            if target is None:
                return False
            target_component, target_size = target
            # A Full-leaf cascade can release Mamba or SWA state directly.
            if self._component_available_size(target_component) >= target_size:
                return True
            if (
                component_type == ComponentType.FULL
                and target_component == ComponentType.MAMBA
            ):
                donor = self.token_to_kv_pool_allocator.mamba_full_cache_donor()
                assert donor is not None, "Mamba target requires a Full donor"
                recheck_after = (
                    1
                    if mamba_donor_prepared
                    else donor.full_tokens_before_mamba_recheck(target_size)
                )
                if tracker[component_type] - last_mamba_donor_check < recheck_after:
                    return False
                donor.prepare_mamba_allocation(target_size)
                last_mamba_donor_check = tracker[component_type]
                mamba_donor_prepared = True
            # Schedulable capacity includes donor holes that allocation can compact.
            return self._component_available_size(target_component) >= target_size

        for ct in self.tree_components:
            request_cnt = request_by_type[ct]
            # An allocation-driven FULL request names the allocator's
            # shortfall, not what the walk must free: an allocator can hide
            # headroom behind a clamp (a reserve it refills before raw
            # allocation sees a page again) or page rounding, so freeing
            # exactly the shortfall can leave its target unmet. Such a walk
            # runs to the target; the check after every victim still stops it
            # at the first sufficient one.
            to_target = (
                ct == ComponentType.FULL
                and request_cnt > 0
                and available_size_targets is not None
                and ct in available_size_targets
            )
            # A preceding component may have cascade-evicted this component or,
            # on a shared pool, released enough bytes to satisfy its allocation.
            if target_reached(ct) or (not to_target and tracker[ct] >= request_cnt):
                continue
            walk_quota = request_cnt
            if to_target:
                walk_quota = max(
                    request_cnt, tracker[ct] + self.tree_core.full_evictable_size()
                )
            if self._k31_wb_batch:
                self._evict_device_walk(
                    ct,
                    walk_quota,
                    request_cnt,
                    tracker,
                    target_reached,
                    available_size_targets,
                    allocation_reclaim_satisfied,
                )
                continue
            self.tree_core.evict_device_start(ct, walk_quota)
            try:
                while True:
                    node_id, made_progress = self._evict_device_next_node(ct, tracker)
                    if node_id is None:
                        if not made_progress:
                            break
                    else:
                        if self._mamba_demote_watch:
                            self._watch_backed_leaf_state(node_id)
                        backup_kv = self._evict_device_leaf(node_id, tracker)
                    if node_id is not None and backup_kv is not None:
                        # Deferred demote: run the D->H backup, demote only on success.
                        incremental = (
                            self._k31_wb_keep_state
                            and self.tree_core.is_backuped(node_id)
                        )
                        if self._k31_wb_keep_state:
                            # A failed backup returns None here (0 is a state-only one).
                            written = self._execute_and_commit_kv_backup(
                                backup_kv, write_back=True
                            )
                            if self._k31_backup_written(written):
                                self.writing_check(write_back=True)
                        elif self._wb_evict_batch:
                            written = self._backup_full_leaf_batched(backup_kv)
                        else:
                            written = self._backup_full_leaf_for_write_back(backup_kv)
                        if incremental:
                            self._k31_wb_keep_count(
                                1 if self._k31_backup_written(written) else 3, True
                            )
                        if self._k31_backup_written(written):
                            self._demote(node_id, tracker)
                        elif incremental:
                            # Keep host KV even if the component state can't be saved.
                            self._demote(node_id, tracker)
                            logger.warning(
                                "write_back: component state dropped without host "
                                "backup, node %d",
                                node_id,
                            )
                        elif self._drop_subtree_no_host(node_id, tracker):
                            logger.warning(
                                "write_back: KV subtree dropped without backup "
                                "due to host memory pressure, root node %d",
                                node_id,
                            )
                        else:
                            logger.warning(
                                "write_back: backup failed under host memory "
                                "pressure but subtree drop declined (node "
                                "locked); root node %d stays device-resident "
                                "until host space frees",
                                node_id,
                            )
                    if target_reached(ct):
                        break
            finally:
                try:
                    if self._wb_evict_batch:
                        self._wb_batch_flush()
                finally:
                    self.tree_core.evict_device_end(ct)

    # ---- K31 H131: batched write-back eviction walk ----
    # Backport of sgl-project/sglang#46930 (merge d2a536fc, 2026-11-03; head
    # 9f16d97d): _write_back_batch_tokens, _evict_device_walk and
    # _demote_backed_up are upstream's, with K31 counters. Gated by
    # SGLANG_K31_EVICT_BATCH_BACKUP=1 (default off: the per-victim loop above).

    _K31_EVICT_BATCH_LOG_EVERY = 1000
    _k31_wb_batch = False

    def _k31_init_evict_batch(self) -> None:
        import os

        self._k31_wb_batch = (
            os.environ.get("SGLANG_K31_EVICT_BATCH_BACKUP", "0") == "1"
        )
        # walks, write-back victims queued, waits (writing_check calls), retries
        self._k31_evict_batch_stats = [0, 0, 0, 0]
        if os.environ.get("SGLANG_K31_EVICT_HOST_HEAP", "0") == "1":
            self.tree_core.set_k31_host_eviction_heap(True)
            logger.info(
                "K31 evict-host-heap: on (SGLANG_K31_EVICT_HOST_HEAP=1, "
                "sgl-project/sglang#47126 backport): one host eviction heap per "
                "device-eviction walk; tree core %s",
                type(self.tree_core).__name__,
            )
        if not self._k31_wb_batch:
            return
        self.tree_core.set_k31_write_back_batch(True)
        logger.info(
            "K31 evict-batch: on (SGLANG_K31_EVICT_BATCH_BACKUP=1, "
            "sgl-project/sglang#46930 backport): write_back eviction walks queue "
            "their D->H copies and wait once per batch; tree core %s",
            type(self.tree_core).__name__,
        )

    def _k31_evict_batch_count(self, slot: int, n: int = 1) -> None:
        stats = self._k31_evict_batch_stats
        stats[slot] += n
        if slot == 0 and stats[0] % self._K31_EVICT_BATCH_LOG_EVERY == 0:
            walks, victims, waits, retries = stats
            logger.info(
                "K31 evict-batch stats: walks=%d write_back_victims=%d waits=%d "
                "victims_per_wait=%.2f host_retry=%d",
                walks,
                victims,
                waits,
                victims / max(waits, 1),
                retries,
            )

    # ---- K31: keep device-only component states through write-back eviction ----
    # Backport of sgl-project/sglang#50841 (merge 9caefef2, 2026-11-20): under
    # write_back, a Mamba checkpoint on a node whose Full KV is already on host
    # (a split or a recompute below a backed-up path) was freed on device
    # eviction, since backuped covers Full KV only. Gated by
    # SGLANG_K31_WRITE_BACK_KEEP_STATE=1 (default off: every path as before).

    _K31_WB_KEEP_LOG_S = 60.0
    _k31_wb_keep_state = False

    def _k31_init_wb_keep_state(self) -> None:
        # internal backups, leaf backups, internal dropped, leaf dropped;
        # each of those on a backed-up node (the incremental case) is also
        # counted in the second list.
        self._k31_wb_keep_stats = [0, 0, 0, 0]
        self._k31_wb_keep_incr = [0, 0, 0, 0]
        self._k31_wb_keep_last_log = 0.0
        if os.environ.get("SGLANG_K31_WRITE_BACK_KEEP_STATE", "0") != "1":
            return
        why = None
        if self.disable:
            why = "the radix cache is disabled"
        elif not getattr(
            self.tree_core, "k31_write_back_keep_state_supported", lambda: True
        )():
            # A Rust TreeCore needs an extension built with this change.
            why = f"{type(self.tree_core).__name__} has no write-back state backup"
        if why is not None:
            logger.warning(
                "K31 wb-keep-state requested but inactive: %s", why
            )
            return
        self.tree_core.set_k31_write_back_keep_state(True)
        self._k31_wb_keep_state = True
        logger.info(
            "K31 wb-keep-state: on (SGLANG_K31_WRITE_BACK_KEEP_STATE=1, "
            "sgl-project/sglang#50841 backport): write_back eviction backs up a "
            "device-only component state on a node whose Full KV is on host; "
            "tree core %s",
            type(self.tree_core).__name__,
        )

    def _k31_backup_written(self, written: Optional[int]) -> bool:
        """Whether _execute_and_commit_kv_backup queued its host copy."""
        if self._k31_wb_keep_state:
            return written is not None
        return written > 0

    def _k31_wb_keep_count(self, slot: int, incremental: bool) -> None:
        """slot: 0 internal backup, 1 leaf backup, 2 internal dropped, 3 leaf
        dropped. One stats line per 60 s while the counters move."""
        self._k31_wb_keep_stats[slot] += 1
        if incremental:
            self._k31_wb_keep_incr[slot] += 1
        now = time.monotonic()
        if now - self._k31_wb_keep_last_log < self._K31_WB_KEEP_LOG_S:
            return
        self._k31_wb_keep_last_log = now
        ib, lb, idr, ldr = self._k31_wb_keep_stats
        iib, ilb, iidr, ildr = self._k31_wb_keep_incr
        logger.info(
            "K31 wb-keep-state stats: state_backups=%d (incremental %d: "
            "internal %d, leaf %d) dropped_without_backup=%d (incremental %d: "
            "internal %d, leaf %d)",
            ib + lb,
            iib + ilb,
            iib,
            ilb,
            idr + ldr,
            iidr + ildr,
            iidr,
            ildr,
        )

    def _write_back_batch_tokens(
        self,
        ct: ComponentType,
        request_cnt: int,
        tracker: dict[ComponentType, int],
        available_size_targets: Optional[
            dict[ComponentType, tuple[ComponentType, int]]
        ],
        allocation_reclaim_satisfied: Optional[Callable[[], bool]],
    ) -> int:
        """Full tokens the walk may leave queued before demoting; 0 (demote
        per victim) when its target is only observable after each demote."""
        if ct != BASE_COMPONENT_TYPE or allocation_reclaim_satisfied is not None:
            return 0
        need = request_cnt - tracker[ct]
        target = (available_size_targets or {}).get(ct)
        if target is not None:
            target_component, target_size = target
            if target_component != ct:
                return 0
            need = min(need, target_size - self._component_available_size(ct))
        return max(need, 0)

    def _evict_device_walk(
        self,
        ct: ComponentType,
        walk_quota: int,
        request_cnt: int,
        tracker: dict[ComponentType, int],
        target_reached: Callable[[ComponentType], bool],
        available_size_targets: Optional[
            dict[ComponentType, tuple[ComponentType, int]]
        ],
        allocation_reclaim_satisfied: Optional[Callable[[], bool]],
    ) -> None:
        """One device-eviction walk: write-back victims queue their copies and
        demotes, then one wait lands the batch. Queued victims count as
        evicted, so the walk takes the per-victim walk's victims in its order.
        One decision can differ: a queued victim's fresh host copy is not
        host-evictable until its demote, so a later victim's host eviction
        takes another entry."""
        pending: list[NodeId] = []
        pending_tokens = 0
        # sgl-project/sglang#50841 (SGLANG_K31_WRITE_BACK_KEEP_STATE): nodes
        # whose device slots the queued copies read.
        keep_state = self._k31_wb_keep_state
        copied: set[NodeId] = set()

        def batch_need() -> int:
            return self._write_back_batch_tokens(
                ct,
                request_cnt,
                tracker,
                available_size_targets,
                allocation_reclaim_satisfied,
            )

        def demote_queued() -> None:
            nonlocal pending_tokens
            self._demote_backed_up(pending, tracker)
            pending_tokens = 0
            copied.clear()

        self._k31_evict_batch_count(0)
        self.tree_core.evict_device_start(ct, walk_quota)
        try:
            while True:
                # Queued victims count as evicted toward the walk's quota.
                tracker[ct] += pending_tokens
                node_id, made_progress = self._evict_device_next_node(ct, tracker)
                tracker[ct] -= pending_tokens
                if node_id is None:
                    if not made_progress:
                        break
                elif (
                    pending
                    and self.tree_core.is_backuped(node_id)
                    and not (
                        keep_state
                        and self.tree_core.needs_incremental_component_backup(node_id)
                    )
                ):
                    pending.append(node_id)
                    pending_tokens += self.tree_core.mark_write_back_queued(node_id)
                else:
                    incremental = keep_state and self.tree_core.is_backuped(node_id)
                    if incremental and node_id in copied:
                        # Land the batch first: a demote frees slots its copies read.
                        demote_queued()
                    backup_kv = self._evict_device_leaf(node_id, tracker)
                    if backup_kv is not None:
                        written = self._execute_and_commit_kv_backup(
                            backup_kv, write_back=True
                        )
                        if not self._k31_backup_written(written) and pending:
                            # Make the queued victims host-evictable, as the
                            # per-victim walk would have by now, and retry once.
                            self._k31_evict_batch_count(3)
                            demote_queued()
                            written = self._execute_and_commit_kv_backup(
                                backup_kv, write_back=True
                            )
                        if incremental:
                            self._k31_wb_keep_count(
                                1 if self._k31_backup_written(written) else 3, True
                            )
                        if self._k31_backup_written(written):
                            self._k31_evict_batch_count(1)
                            pending.append(node_id)
                            receipt = self.ongoing_write_through.get(node_id)
                            publish = (
                                receipt.publish_node_ids if receipt is not None else ()
                            )
                            if keep_state:
                                copied.update(publish)
                            pending_tokens += self.tree_core.mark_write_back_queued(
                                node_id, publish
                            )
                        elif incremental:
                            # Keep host KV even if the component state can't be saved.
                            self._demote(node_id, tracker)
                            logger.warning(
                                "write_back: device-only component state dropped "
                                "without backup due to host memory pressure, node %d",
                                node_id,
                            )
                        elif self._drop_subtree_no_host(node_id, tracker):
                            logger.warning(
                                "write_back: KV subtree dropped without backup "
                                "due to host memory pressure, root node %d",
                                node_id,
                            )
                        else:
                            logger.warning(
                                "write_back: backup failed under host memory "
                                "pressure but subtree drop declined (node "
                                "locked); root node %d stays device-resident "
                                "until host space frees",
                                node_id,
                            )
                if pending and pending_tokens >= batch_need():
                    demote_queued()
                if not pending and target_reached(ct):
                    break
        finally:
            try:
                self._demote_backed_up(pending, tracker)
            finally:
                self.tree_core.evict_device_end(ct)

    def _demote_backed_up(
        self, node_ids: list[NodeId], tracker: dict[ComponentType, int]
    ) -> None:
        """Wait once for the queued copies, then demote the nodes in order."""
        if not node_ids:
            return
        self._k31_evict_batch_count(2)
        self.writing_check(write_back=True)
        if (
            self._k31_evict_coalesce
            and self.token_to_kv_pool_allocator.free_group is None
        ):
            self._k31_demote_coalesced(node_ids, tracker)
        else:
            for node_id in node_ids:
                self._demote(node_id, tracker)
        node_ids.clear()

    # ---- K31: untraced eviction split (SGLANG_K31_EVICT_SPLIT_STAMPS=1|2, log-only) ----

    _k31_evict_split: Optional[_K31EvictSplit] = None

    def _k31_init_evict_split(self) -> None:
        level = int(os.environ.get("SGLANG_K31_EVICT_SPLIT_STAMPS", "0") or 0)
        if level <= 0 or self.disable:
            return
        window_s = float(os.environ.get("SGLANG_K31_EVICT_SPLIT_WINDOW_S", "60"))
        deep_ms = float(os.environ.get("SGLANG_K31_EVICT_SPLIT_DEEP_MS", "300"))
        self._k31_evict_split = _K31EvictSplit(
            self, level=level, window_s=window_s, deep_ms=deep_ms
        )
        logger.info(
            "K31 evict-split: on (SGLANG_K31_EVICT_SPLIT_STAMPS=%d): eviction wall "
            "time per scheduler pass, deep passes >= %.0f ms, one line per %.0f s; "
            "wrapper cost %.2f us per timed call; tree core %s",
            level,
            deep_ms,
            window_s,
            self._k31_evict_split.wrap_us,
            type(self.tree_core).__name__,
        )

    def k31_evict_split_pass(self) -> None:
        """Close one scheduler pass of the eviction split (prefill event loops)."""
        split = self._k31_evict_split
        if split is None:
            return
        if not split.controller_wrapped and self.cache_controller is not None:
            split.wrap_controller(self.cache_controller)
        split.tick()

    # ---- PP prefill evict-ahead (SGLANG_PP_PREFILL_EVICT_AHEAD=1) and its untraced
    # eviction-site and load-back stamps (SGLANG_PP_PREFILL_EVICT_STAMPS=1) ----
    # Device eviction for the next admission runs at a fixed point of the PP prefill
    # loop, after this pass's launch, where the host otherwise waits on a forward the
    # GPU is still running. Admission then finds the room free and evicts less itself.
    # It is the stock eviction walk, run earlier: it sizes against the free space and
    # locks before this pass's result processing and releases, so it can evict more
    # than admission would have (at most cap_tokens, kept as free room) and pick
    # other LRU victims. Every input is rank-identical, so every rank picks the same.

    _evict_ahead: Optional["_EvictAhead"] = None

    def init_evict_ahead(self, *, ahead: bool, chunk_tokens: int) -> bool:
        """Engage the evict-ahead stamps, and with ``ahead`` the eviction itself
        (PP prefill event loop entry, after HiCache init). Returns whether it runs."""
        if self.disable or self._evict_ahead is not None:
            return self._evict_ahead is not None
        self._evict_ahead = _EvictAhead(self, ahead=ahead, chunk_tokens=chunk_tokens)
        ea = self._evict_ahead
        logger.info(
            "PP prefill evict-ahead: %s (SGLANG_PP_PREFILL_EVICT_AHEAD=%d, "
            "SGLANG_PP_PREFILL_EVICT_STAMPS=%s): head_reqs=%d chunk_tokens=%d "
            "cap_tokens=%d (max_fraction %.3f of %d) log_every=%d forwards; stamps: "
            "eviction by site (ahead, admit, admit/lb, other) and load-back spans; "
            "tree core %s%s",
            "on" if ahead else "stamps only",
            int(ahead),
            os.environ.get("SGLANG_PP_PREFILL_EVICT_STAMPS", "0"),
            ea.head_reqs,
            ea.chunk_tokens,
            ea.cap_tokens,
            ea.max_fraction,
            ea.pool_tokens,
            ea.log_every,
            type(self.tree_core).__name__,
            ea.mark_text(),
        )
        return True

    def evict_ahead_words(self, ahead: bool) -> list:
        """The env words that shape this rank's evict-ahead tree, as ints for the stage
        vote: [ahead, mark (exact, scaled by 2**53), mark_max_tokens (page-rounded),
        at the loop top (SGLANG_PP_PREFILL_EVICT_AHEAD_AT=ingest, mark mode only)]."""
        mark, cap = _EvictAhead.read_mark_words(ahead, self.page_size, warn=False)
        at_top = _EvictAhead.read_at_loop_top(ahead, mark, warn=False)
        return [int(ahead), int(mark * (1 << 53)), cap, int(at_top)]

    def evict_ahead_at_loop_top(self) -> bool:
        """Whether the engaged evict-ahead runs its pass at the PP loop top."""
        ea = self._evict_ahead
        return ea is not None and ea.at_loop_top

    def evict_ahead_loop_top(self) -> None:
        """Once per PP prefill pass at the loop top, on every stage, before it waits
        for its launch credit (first stage) or its relay input (the others); only with
        SGLANG_PP_PREFILL_EVICT_AHEAD_AT=ingest. evict_ahead_pass then keeps only the
        counters and the stats line."""
        ea = self._evict_ahead
        if ea is not None and ea.at_loop_top:
            ea.loop_top()

    def evict_site_enter(self, site: str) -> None:
        """Label the device evictions that follow (scheduler thread)."""
        ea = self._evict_ahead
        if ea is not None:
            ea.site = site

    def evict_site_exit(self, admit_seconds: float) -> None:
        ea = self._evict_ahead
        if ea is not None:
            ea.site = "other"
            ea.admit_s += admit_seconds

    def evict_ahead_pass(self, waiting_queue, chunked_req, launched: bool) -> None:
        """Once per PP prefill pass at its fixed post-launch point, on every stage."""
        # SGLANG_K31_EVICT_SPLIT_STAMPS: close one pass of the eviction split (log-only;
        # a no-op when off).
        self.k31_evict_split_pass()
        ea = self._evict_ahead
        if ea is not None:
            ea.pass_end(waiting_queue, chunked_req, launched)

    # ---- K31: coalesced frees for the batched walk (SGLANG_K31_EVICT_BATCH_COALESCE=1) ----
    # A batch's demotes run back to back: nothing between them reads the KV
    # allocator, and the walk reads it again only after the batch. So the
    # batch frees its Full KV pages in one call instead of one per victim, and
    # the drain after the walk is skipped when the walk left nothing queued or
    # in flight. Same victims, same order, same allocator state after the
    # batch. Default off; needs SGLANG_K31_EVICT_BATCH_BACKUP=1. The coalescing
    # follows sgl-project/sglang#52571 (RadixCache.evict) and the allocator's
    # free groups (sgl-project/sglang#36739).

    _K31_EVICT_COALESCE_LOG_EVERY = 1000
    _k31_evict_coalesce = False

    def _k31_init_evict_coalesce(self) -> None:
        if os.environ.get("SGLANG_K31_EVICT_BATCH_COALESCE", "0") != "1":
            return
        why = self._k31_evict_coalesce_off_reason()
        if why is not None:
            logger.warning("K31 evict-batch-coalesce requested but off: %s", why)
            return
        self._k31_evict_coalesce = True
        # batches, demotes, Full KV tensors freed, free calls, idle drains skipped
        self._k31_evict_coalesce_stats = [0, 0, 0, 0, 0]
        logger.info(
            "K31 evict-batch-coalesce: on (SGLANG_K31_EVICT_BATCH_COALESCE=1): a "
            "write_back batch frees its Full KV pages in one call; allocator %s "
            "page_size %d",
            type(self.token_to_kv_pool_allocator).__name__,
            self.token_to_kv_pool_allocator.page_size,
        )

    def _k31_evict_coalesce_off_reason(self) -> Optional[str]:
        """Engage only where one free of the batch's pages equals the per-victim
        frees: the stock paged allocator staging its frees for a sorted merge."""
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.unified_cache.components.full import FullComponent

        alloc = self.token_to_kv_pool_allocator
        if not self._k31_wb_batch:
            return "needs SGLANG_K31_EVICT_BATCH_BACKUP=1"
        if self.disable:
            return "the radix cache is disabled"
        if self.is_swa_enabled:
            return "SWA frees Full KV through its own allocator"
        if not isinstance(alloc, PagedTokenToKVPoolAllocator):
            return f"allocator {type(alloc).__name__} is not the paged allocator"
        if (
            type(alloc).free_segment is not PagedTokenToKVPoolAllocator.free_segment
            or type(alloc).free_page_ids
            is not PagedTokenToKVPoolAllocator.free_page_ids
            or type(alloc)._release_page_ids
            is not PagedTokenToKVPoolAllocator._release_page_ids
        ):
            return f"allocator {type(alloc).__name__} overrides its page frees"
        if not alloc.need_sort:
            return "the allocator frees in order (need_sort off)"
        if alloc.debug_mode:
            return "SGLANG_DEBUG_MEMORY_POOL checks every free"
        full = self.components.get(ComponentType.FULL)
        if (
            full is None
            or type(full).apply_component_action
            is not FullComponent.apply_component_action
        ):
            return "the Full component frees through its own path"
        return None

    def _k31_demote_coalesced(
        self, node_ids: list[NodeId], tracker: dict[ComponentType, int]
    ) -> None:
        """_demote for each node in order, with the Full KV frees held back and
        released together once the batch is demoted (or a demote raised)."""
        full_frees: list[torch.Tensor] = []
        try:
            for node_id in node_ids:
                result = self.tree_core.demote(node_id)
                full = result.device_frees.pop(ComponentType.FULL, None)
                if full:
                    full_frees.extend(full)
                self._apply_eviction_result(result)
                self._accumulate_tracker(tracker, result.tracker)
        finally:
            self._k31_free_full_pages(full_frees)
        stats = self._k31_evict_coalesce_stats
        stats[0] += 1
        stats[1] += len(node_ids)
        stats[2] += len(full_frees)
        if stats[0] % self._K31_EVICT_COALESCE_LOG_EVERY == 0:
            logger.info(
                "K31 evict-batch-coalesce stats: batches=%d demotes=%d "
                "full_kv_tensors=%d free_calls=%d idle_drains_skipped=%d",
                *stats,
            )

    def _k31_free_full_pages(self, frees: list[torch.Tensor]) -> None:
        """One free of the pages that FullComponent would free tensor by tensor
        (PagedTokenToKVPoolAllocator.free_segment with start_pos 0)."""
        alloc = self.token_to_kv_pool_allocator
        ps = alloc.page_size
        reps = [indices[::ps] for indices in frees if indices.numel() > 0]
        if not reps:
            return
        self._k31_evict_coalesce_stats[3] += 1
        if len(reps) > 1 and any(
            r.dtype != reps[0].dtype or r.device != reps[0].device for r in reps
        ):
            for r in reps:
                alloc.free_page_ids(r // ps)
            return
        alloc.free_page_ids((reps[0] if len(reps) == 1 else torch.cat(reps)) // ps)

    def _k31_skip_idle_write_back_drain(self) -> bool:
        """After a batched walk every queued copy has landed: skip the drain
        when nothing is queued or in flight (it would only poll empty queues)."""
        if self.ongoing_write_through:
            return False
        cc = self.cache_controller
        if cc.write_queue or cc.ack_write_queue:
            return False
        self._k31_evict_coalesce_stats[4] += 1
        return True

    # ---- K31: stream-ordered write_back acks (SGLANG_K31_WB_ASYNC_ACK=1) ----
    # start_writing fences each D->H copy behind the in-flight forward
    # (sgl-project/sglang#44800), so a host sync on its finish event lasts until
    # that forward ends and the rest of the eviction walk then runs on an idle
    # GPU. Under the gate the acks complete on the host at once, in the same
    # order, and every stream that can write a freed device page or read a new
    # host copy waits on the finish event first: the schedule stream (every
    # forward waits on it before launch), the H2D load stream and, from the
    # scheduler thread, the forward stream. Default off.

    _K31_WB_ASYNC_LOG_EVERY = 2000
    _K31_WB_TIMING_CAP = 4096
    # Class defaults keep caches built without __init__ (unit tests) on the base path.
    _k31_wb_async = False
    _k31_wb_stamp = False
    _k31_wb_async_stream_armed = None
    _k31_wb_async_drained = False

    def _k31_init_wb_async(self) -> None:
        import collections
        import os

        self._k31_wb_async = os.environ.get("SGLANG_K31_WB_ASYNC_ACK", "0") == "1"
        self._k31_wb_stamp = os.environ.get("SGLANG_K31_PASS_GAP_STAMPS", "0") == "1"
        # Set by the scheduler (k31_arm_wb_async) once its event loop's stream is final.
        self._k31_wb_async_stream_armed = None
        # async drains, acks, blocking fallbacks, backup-duration samples dropped
        self._k31_wb_async_stats = [0, 0, 0, 0]
        self._k31_wb_async_fallbacks: dict[str, int] = {}
        self._k31_wb_timing = collections.deque()
        self._k31_wb_async_noted = False
        self._k31_wb_async_drained = False
        # host-blocking stamps: drains, seconds, max seconds, async drains
        self._k31_wb_stamps = [0, 0.0, 0.0, 0]

    def k31_arm_wb_async(self, stream) -> None:
        """Order write_back acks on ``stream`` (the scheduler's schedule stream)."""
        if self._k31_wb_async:
            self._k31_wb_async_stream_armed = stream

    def _k31_wb_async_stream(self, cc):
        """The stream to order behind write_back copies, or None to host-sync."""
        if not self._k31_wb_async:
            return None
        stream = self._k31_wb_async_stream_armed
        reason = None
        if stream is None:
            reason = "not_armed"
        elif cc.write_policy != "write_back":
            reason = "policy"
        # Storage threads and the linker touch host or device pages off-stream.
        # K31 H719: the victim tier fences its host-page reads and writes on
        # the D2H stream itself (SGLANG_K31_VICTIM_L3_WB_ASYNC=1, opt-in).
        elif (
            self.enable_storage and not _k31_victim_l3_wb_async()
        ) or self.buffer_pipeline is not None:
            reason = "storage"
        elif self.linker is not None:
            reason = "linker"
        # Off the scheduler thread a forward may be mid-launch; host-sync there.
        elif threading.current_thread() is not threading.main_thread():
            reason = "thread"
        elif torch.cuda.current_stream() != stream:
            reason = "stream"
        if reason is None:
            return stream
        self._k31_wb_async_stats[2] += 1
        fallbacks = self._k31_wb_async_fallbacks
        fallbacks[reason] = fallbacks.get(reason, 0) + 1
        return None

    def _k31_ack_write_back_async(self, cc, stream) -> None:
        """writing_check(write_back=True)'s ack loop with stream waits for the
        host syncs: the same acks finish in the same order."""
        self._k31_drain_wb_timing()
        h2d = cc.l2_transfer_engine.host_to_device_stream
        fwd = cc.write_fence_stream
        if fwd is not None and fwd == stream:
            fwd = None
        acks = 0
        while self.ongoing_write_through:
            for ack in cc.ack_write_queue:
                event = ack.finish_event
                stream.wait_event(event)
                h2d.wait_event(event)
                if fwd is not None:
                    fwd.wait_event(event)
                for ack_id in ack.node_ids:
                    if ack_id in self.ongoing_write_through:
                        self._finish_write_through_ack(ack_id)
                self._k31_log_write_ack_metrics_async(ack)
                acks += 1
            cc.ack_write_queue.clear()
            assert len(self.ongoing_write_through) == 0
        self._k31_wb_async_count(acks=acks, forward_wait=fwd is not None)

    def _k31_log_write_ack_metrics_async(self, ack) -> None:
        if self.metrics_collector is None:
            return
        if not ack.timing_enabled:
            self._log_write_ack_metrics(ack)
            return
        # elapsed_time needs a completed event: count now, time it once done.
        self._log_write_ack_metrics(ack._replace(timing_enabled=False))
        timing = self._k31_wb_timing
        timing.append(ack)
        if len(timing) > self._K31_WB_TIMING_CAP:
            timing.popleft()
            self._k31_wb_async_stats[3] += 1

    def _k31_drain_wb_timing(self) -> None:
        # One D->H stream completes its acks in submission order.
        timing = self._k31_wb_timing
        while timing and timing[0].finish_event.query():
            ack = timing.popleft()
            duration_ms = ack.start_event.elapsed_time(ack.finish_event)
            self.metrics_collector.observe_backup_duration(duration_ms / 1000.0)

    def _k31_wb_async_count(self, acks: int, forward_wait: bool) -> None:
        self._k31_wb_async_drained = True
        stats = self._k31_wb_async_stats
        stats[0] += 1
        stats[1] += acks
        if not self._k31_wb_async_noted:
            self._k31_wb_async_noted = True
            logger.info(
                "K31 wb-async-ack: engaged (SGLANG_K31_WB_ASYNC_ACK=1): write_back "
                "acks finish without a host sync; schedule, H2D%s streams wait on "
                "the D->H finish event",
                " and forward" if forward_wait else "",
            )
        if stats[0] % self._K31_WB_ASYNC_LOG_EVERY == 0:
            logger.info(
                "K31 wb-async-ack stats: async_drains=%d acks=%d "
                "blocking_fallbacks=%d %s timing_dropped=%d",
                stats[0],
                stats[1],
                stats[2],
                dict(self._k31_wb_async_fallbacks),
                stats[3],
            )

    def _k31_wb_stamp_add(self, seconds: float, is_async: bool) -> None:
        stamps = self._k31_wb_stamps
        stamps[0] += 1
        stamps[1] += seconds
        stamps[2] = max(stamps[2], seconds)
        stamps[3] += int(is_async)
        if stamps[0] % self._K31_WB_ASYNC_LOG_EVERY == 0:
            logger.info(
                "K31 wb-drain stamps: drains=%d host_ms_total=%.1f mean_ms=%.3f "
                "max_ms=%.1f async=%d",
                stamps[0],
                stamps[1] * 1e3,
                stamps[1] * 1e3 / stamps[0],
                stamps[2] * 1e3,
                stamps[3],
            )
            stamps[2] = 0.0

    def _k31_wb_async_quiesce(self) -> None:
        """Land in-flight async write_back copies before a reset or a storage attach."""
        if not self._k31_wb_async_drained:
            return
        if self.cache_controller is not None:
            self.cache_controller.l2_transfer_engine.device_to_host_stream.synchronize()
        self._k31_wb_timing.clear()

    def _tracks_write_through_unbacked_evictions(self) -> bool:
        return (
            self.host_memory_mode == "cache"
            and self.cache_controller is not None
            and self.cache_controller.write_policy == "write_through"
        )

    def _record_dropped_tokens(self, dropped_tokens: int, reason: str) -> None:
        """Record logical KV tokens irreversibly dropped without a host backup."""
        if self.metrics_collector is None or dropped_tokens <= 0:
            return
        self.metrics_collector.increment_dropped_tokens(
            num_tokens=dropped_tokens,
            reason=reason,
            pool=PoolName.KV.value,
        )

    def inc_lock_ref(
        self, node_id: NodeId, skip_lock_components: Sequence[ComponentType] = ()
    ) -> IncLockRefResult:
        if self.disable:
            return IncLockRefResult()
        return self.tree_core.inc_lock_ref(node_id, skip_lock_components)

    def dec_lock_ref(
        self,
        node_id: NodeId,
        params: DecLockRefParams,
        skip_swa: bool = False,
    ) -> DecLockRefResult:
        if self.disable:
            return DecLockRefResult()
        return self.tree_core.dec_lock_ref(node_id, params, skip_swa)

    def lock(
        self, node_id: NodeId, skip_lock_components: Sequence[ComponentType] = ()
    ) -> Optional[TreeLock]:
        # A session's virtual node stands for a lock its slot already holds.
        if is_virtual_node(node_id):
            return None
        result = self.inc_lock_ref(node_id, skip_lock_components)
        return TreeLock(node_id, result.to_dec_params())

    def unlock(self, lock: Optional[TreeLock]) -> None:
        if lock is None:
            return
        self.dec_lock_ref(lock.node, lock.receipt, skip_swa=lock.swa_released)

    def release_swa(self, lock: Optional[TreeLock]) -> None:
        """Release the SWA part of ``lock`` early, once."""
        if self.disable or lock is None or lock.swa_released:
            return
        result = self.tree_core.dec_swa_lock_only(lock.node, lock.receipt)
        self._apply_eviction_result(result)
        lock.swa_released = True

    def release_swa_prefix_lock(self, req: Req) -> None:
        """The request's window has moved past its prefix: leave the prefix's
        SWA evictable. A session turn releases its slot's lock, once per session."""
        lock = (self.session.borrowed_slot(req) or req).lock
        if (
            lock is not None
            and lock.receipt.component_lock_uuids.get(ComponentType.SWA) is not None
        ):
            self.release_swa(lock)

    def inc_host_lock_ref(self, node_id: NodeId) -> IncLockRefResult:
        if self.disable:
            return IncLockRefResult()
        return self.tree_core.inc_host_lock_ref(node_id)

    def dec_host_lock_ref(
        self, node_id: NodeId, params: DecLockRefParams
    ) -> DecLockRefResult:
        if self.disable:
            return DecLockRefResult()
        return self.tree_core.dec_host_lock_ref(node_id, params)

    def maybe_hand_to_session(self, req: Req) -> None:
        self.session.take(req)

    def free_kv_row(self, kv: ReqKvInfo, ranges: list[tuple[int, int]]) -> None:
        # A restore's host-to-device copy may still be writing this row's
        # pages; they must not return to the allocator before it finishes.
        self._finish_restore(kv)
        super().free_kv_row(kv, ranges)

    def claim_kv_row(self, req: Req) -> bool:
        if self.linker is not None and req.finished():
            self.linker.release_request(req.rid)
        # Retraction also enters here: retain its ticket until actual finish.
        if (
            self.cache_controller is not None
            and self.cache_controller.pp_prefetch_command_group is not None
            and req.finished()
        ):
            self.cache_controller.release_pp_prefetch(req.rid)
        return self.session.try_cache_finished_req(req)

    @rank_consensus(same_params=["req.rid", "checkpointed"])
    def on_release(self, req: Req, *, checkpointed: bool) -> None:
        self.release_prompt_tail(req)
        self.free_prompt_end_track(req)
        self._mark_prompt_tail_leaf_evict_first(req)
        if self._k31_u2 is not None:
            self._k31_u2.on_release(req)
        if checkpointed:
            return
        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(req, is_finished=True)
        self._release_request_mamba(req)

    def _release_request_mamba(self, req: Req) -> None:
        """Free the request's own Mamba state slot when no tree component takes
        it over (``request_mamba_only``)."""
        if self.request_mamba_only and req.kv.holds_mamba:
            self.req_to_token_pool.free_mamba_cache(req)

    @rank_consensus(same_params=["req.rid", "up_to"])
    def checkpoint(self, req: Req, *, up_to: int, **kwargs) -> None:
        if self.session.try_checkpoint(req, up_to=up_to, **kwargs):
            return
        self.checkpoint_into_tree(req, up_to=up_to, **kwargs)

    def checkpoint_into_tree(self, req: Req, *, up_to: int, **kwargs) -> None:
        """Insert ``[cache_protected_len, up_to)`` of the request's record and
        move its tree lock onto the node the insert ended on."""
        is_finished = req.finished()
        self._checkpoint_into_tree(req, up_to=up_to, **kwargs)
        # A second track not kept by this insert (it returned early) is not kept later.
        self.free_prompt_end_track(req)
        if is_finished:
            self._release_request_mamba(req)

    def _checkpoint_into_tree(self, req: Req, *, up_to: int, **kwargs) -> None:
        # A finished request hands its component state (mamba) to the tree
        # instead of forking it, and the tree frees what the request still held.
        is_finished = req.finished()
        token_ids = req.full_untruncated_fill_ids[:up_to]

        if self.disable:
            if is_finished:
                for comp in self._components_tuple:
                    comp.cleanup_after_caching_req(req, is_finished=True)
            return

        kv_indices_orig = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, : len(token_ids)
        ]

        # components prepare insert data + return effective cache_len
        insert_params = InsertParams(
            prev_prefix_len=req.kv.cache_protected_len,
            inserted_len=req.kv.cache_inserted_len,
            priority=req.priority or 0,
            session_id=req.session_id,
            rotation_base=req.kv_rotation_base,
            is_request_end=(
                is_finished
                or (
                    get_disagg().disaggregation_mode == "prefill"
                    and up_to >= len(req.origin_input_ids)
                )
            ),
        )
        effective_cache_len = len(token_ids)
        for comp in self._components_tuple:
            cl = comp.prepare_for_caching_req(
                req=req,
                insert_params=insert_params,
                token_ids_len=len(token_ids),
                is_finished=is_finished,
            )
            if cl is not None:
                effective_cache_len = min(effective_cache_len, cl)

        for comp in self._components_tuple:
            effective_cache_len = comp.floor_cache_len(effective_cache_len)
        radix_key = RadixKey(
            token_ids[:effective_cache_len],
            req.extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=req.cache_salt,
        )

        if (
            not is_finished
            and envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get()
        ):
            # The frontier lands a page below page_floor(pre_len + 1), which has to
            # be where the insert stops, or the leaf it creates keeps less than a
            # sliding window of live SWA and the match after the insert rejects it.
            # The insert stops at page_floor(len(radix_key)), and a bigram key is
            # one shorter than the tokens it spans, so measure the key.
            for comp in self._components_tuple:
                comp.free_out_of_window_slots(req, len(radix_key) - 1, insert_params)

        if effective_cache_len <= 0:
            for comp in self._components_tuple:
                comp.cleanup_after_caching_req(
                    req, is_finished=is_finished, insert_params=insert_params
                )
            if is_finished and getattr(self, "_k31_keepalive", None) is not None:
                # K31 F5: a PD prefill's final release lands here. Its last
                # chunk's checkpoint already inserted the prompt and cleared the
                # Mamba track seqlen, so nothing is left to insert; the tip that
                # checkpoint left is req.last_node, still under the req's lock.
                self._k31_keepalive_record(req, req.last_node, at_release=True)
            if is_finished and self._k31_u2 is not None:
                # K31 U2: the same tip (the last chunk's checkpoint left it).
                self._k31_u2.note_tip(req, req.last_node)
            return

        kv_indices = kv_indices_orig[:effective_cache_len]

        radix_key = radix_key.page_aligned(self.page_size)
        page_aligned_len = len(radix_key)
        values = kv_indices[:page_aligned_len].to(dtype=torch.int64, copy=True)

        insert_params.key = radix_key
        insert_params.value = values
        result = self._k31_prompt_end_insert(insert_params, req.lock)

        if result.rotation_tail_declined:
            # Rotation-base discontinuity with the matched chain (pipelined
            # batches raced this request's insert against another chain over
            # the same prefix). Adopting the canonical locs would leave this
            # request's row mixing two rotation runs, which the cyclic-owner
            # gather contract forbids -- keep the request entirely on its own
            # pages: no dedup free, no rebind, no protection change. The insert
            # declined before its walk, so nothing was freed underneath us. The
            # release_kv_cache releases everything past the protected
            # prefix.
            for comp in self._components_tuple:
                comp.cleanup_after_caching_req(
                    req, is_finished=is_finished, insert_params=insert_params
                )
            return
        req.kv.cache_inserted_len = max(req.kv.cache_inserted_len, page_aligned_len)
        if self._k31_state_fate is not None and insert_params.mamba_value is not None:
            self._k31_state_fate.on_insert(
                req, result, insert_params.mamba_value, page_aligned_len
            )
        if insert_params.mamba_value is not None:
            mamba = self.components.get(ComponentType.MAMBA)
            if (
                isinstance(mamba, MambaComponent)
                and mamba.branch_head_pins is not None
            ):
                mamba.note_branch_head_insert(
                    req=req,
                    inserted_len=page_aligned_len,
                    tail_node_id=result.last_device_node,
                )

        # Split the leaf at the prompt boundary so eviction can drop the output
        # KV without the prompt. prev_prefix_len keeps the overlapping indices
        # from being freed as duplicates.
        prompt_key = RadixKey(
            req.origin_input_ids,
            req.extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=req.cache_salt,
        ).page_aligned(self.page_size)
        if (
            len(self._components_tuple) == 1
            and self._components_tuple[0].component_type == BASE_COMPONENT_TYPE
            and 0 < len(prompt_key) < len(radix_key)
        ):
            self.insert(
                replace(
                    insert_params,
                    key=prompt_key,
                    value=values[: len(prompt_key)],
                    prev_prefix_len=len(prompt_key),
                    inserted_len=len(prompt_key),
                    priority=min(
                        insert_params.priority + 1, torch.iinfo(torch.int64).max
                    ),
                )
            )

        # With PD decode radix caching, SWA matching can stop short of the inserted path.
        # Repoint from that path to protect all tree-owned KV.
        new_last_node = result.last_device_node
        new_indices = self.path_device_indices(new_last_node)
        new_prefix_len = result.prefix_len
        assert req.kv.cache_protected_len <= len(new_indices) + self.page_size - 1, (
            f"{req.kv.cache_protected_len=}, {len(new_indices)=}, {page_aligned_len=}"
        )
        assert (
            new_prefix_len <= len(new_indices) and len(new_indices) == page_aligned_len
        ), f"{new_prefix_len=}, {len(new_indices)=}, {page_aligned_len=}"
        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(req.kv.cache_protected_len, len(new_indices))),
            new_indices[req.kv.cache_protected_len :],
        )

        self.unlock(req.lock)
        # Opt-in: leave the matched-prefix mamba evictable during decode (it is
        # already COW'd to the request's own slot, never read from this node again).
        # Safe only because any future COW source is the COWing request's own
        # admission-locked last_node (recorded only if still present, locked before
        # the next alloc) -- not this evictable node. A scheduler that matched a
        # whole batch before locking would break that. Off = original full lock.
        req.lock = self.lock(
            new_last_node,
            skip_lock_components=(
                (ComponentType.MAMBA,)
                if envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.get()
                else ()
            ),
        )

        # Update req fields
        req.kv.cache_protected_len = len(new_indices)
        req.last_node = new_last_node
        if req.kv.prompt_end_track is not None:
            self._insert_prompt_tail_leaf(
                req,
                token_ids=token_ids,
                insert_params=insert_params,
                inserted_len=page_aligned_len,
                inserted_node=new_last_node,
            )

        # cleanup
        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(
                req,
                is_finished=is_finished,
                insert_result=result,
                insert_params=insert_params,
            )

        if self.enable_session_radix_cache and is_finished:
            from sglang.srt.managers.schedule_batch import FINISH_ABORT

            if not isinstance(req.finished_reason, FINISH_ABORT):
                self.session_refs.register_session_ref(
                    req, leaf=result.last_device_node
                )

        if is_finished and getattr(self, "_k31_keepalive", None) is not None:
            self._k31_keepalive_record(req, result.last_device_node)
        if is_finished and self._k31_u2 is not None:
            # K31 U2: the node this finished request's insert ended on.
            self._k31_u2.note_tip(req, result.last_device_node)

    @rank_consensus(same_params=["req.rid"])
    def advance_unpublished_req(self, req: Req) -> None:
        assert not self.supports_mamba()
        token_ids = req.get_fill_ids()
        insert_params = InsertParams(
            prev_prefix_len=req.kv.cache_protected_len,
            priority=req.priority or 0,
            rotation_base=req.kv_rotation_base,
        )
        effective_cache_len = len(token_ids)
        for comp in self._components_tuple:
            cache_len = comp.prepare_for_caching_req(
                req=req,
                insert_params=insert_params,
                token_ids_len=len(token_ids),
                is_finished=False,
            )
            if cache_len is not None:
                effective_cache_len = min(effective_cache_len, cache_len)

        radix_key = RadixKey(
            token_ids[:effective_cache_len],
            req.extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=req.cache_salt,
        )
        if envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get():
            for comp in self._components_tuple:
                comp.free_out_of_window_slots(req, len(radix_key) - 1, insert_params)

        for comp in self._components_tuple:
            comp.cleanup_after_caching_req(
                req, is_finished=False, insert_params=insert_params
            )

    # ---- Internal Helpers ----

    def _apply_cache_actions(
        self, actions: list[CacheAction | ComponentAction]
    ) -> None:
        # Apply and consume one at a time: a spent list cannot be double-applied.
        actions.reverse()
        try:
            while actions:
                self._apply_cache_action(actions.pop())
        finally:
            actions.reverse()

    @contextlib.contextmanager
    def defer_device_frees(self, sink: list):
        """Collect device KV / slot frees into ``sink`` instead of freeing; the
        caller applies them with ``apply_deferred_frees`` once nothing reads them."""
        prev = getattr(self, "_deferred_free_sink", None)
        self._deferred_free_sink = sink
        try:
            yield sink
        finally:
            self._deferred_free_sink = prev

    def apply_deferred_frees(self, sink: list) -> None:
        self._apply_cache_actions(sink)

    def _apply_cache_action(self, action: CacheAction | ComponentAction) -> None:
        sink = getattr(self, "_deferred_free_sink", None)
        if sink is not None and isinstance(
            action, (FreeDeviceKV, FreeDeviceKVFullOnly, FreeComponentDeviceSlot)
        ):
            sink.append(action)
            return
        # Component actions route to their component class; the rest are
        # cache-owned and handled here by type.
        if isinstance(action, ComponentAction):
            if (
                isinstance(action, UpdatePendingBackupOnNodeSplit)
                and action.ack_id is not None
            ):
                node_ids = [action.new_node_id, action.new_child_node_id]
                self._replace_pending_write_through_node(
                    action.ack_id, action.old_node_id, node_ids
                )
                if self.linker is not None:
                    self.linker.replace_pending_offload_node(
                        action.ack_id, action.old_node_id, node_ids
                    )
            self.components[action.component_type].apply_component_action(action)
        elif isinstance(action, FreeDeviceKV):
            # tree values are page-aligned copies of a kv row: page-exact segments
            for indices in action.indices:
                self.token_to_kv_pool_allocator.free_segment(indices, start_pos=0)
        elif isinstance(action, FreeDeviceKVFullOnly):
            for indices in action.indices:
                self.token_to_kv_pool_allocator.free_full_segment(indices, start_pos=0)
        elif isinstance(action, BackupKV):
            if self.linker is not None:
                self.linker.offload_nodes(action.node_ids)
            else:
                self._execute_and_commit_kv_backup(action)
        else:
            raise AssertionError(f"unhandled CacheAction: {type(action).__name__}")

    def _drain_device_frees(
        self, device_frees: dict[ComponentType, list[torch.Tensor]]
    ) -> None:
        # Free per component device slots, consuming each entry as it frees.
        for ct in list(device_frees):
            self._apply_cache_action(
                FreeComponentDeviceSlot(device_frees.pop(ct), component_type=ct)
            )

    def _drain_host_frees(
        self, host_frees: dict[ComponentType, list[torch.Tensor]]
    ) -> None:
        # Free per component host-pool slots, consuming each entry as it frees.
        for ct in list(host_frees):
            self.components[ct].free_host_values(host_frees.pop(ct))

    def evict_host(
        self, num_tokens: int, component_type: ComponentType = BASE_COMPONENT_TYPE
    ) -> int:
        """Evict host resources for a specific component to free host pool space."""
        with pp_bubble_diag.sub("evict_host"):
            return self._evict_host_timed(num_tokens, component_type)

    def _evict_host_timed(self, num_tokens: int, component_type: ComponentType) -> int:
        if not pmicro_hoststats.ON:
            return self._evict_host(num_tokens, component_type)
        pmicro_hoststats.note_host_evict_call()
        t0 = time.perf_counter()
        evicted = self._evict_host(num_tokens, component_type)
        pmicro_hoststats.OPS["host_evict"].add(time.perf_counter() - t0)
        return evicted

    def _evict_host(self, num_tokens: int, component_type: ComponentType) -> int:
        if self.host_memory_mode == "buffer_only":
            # The tree never holds host values in buffer mode, and staging
            # is operation-owned (freed at each ack): nothing is evictable.
            return 0
        if self._l3_trace is not None and component_type == ComponentType.MAMBA:
            self._l3_trace_mamba_host_eviction(num_tokens)
        evicted = self._drive_host_eviction(num_tokens, component_type)
        if (
            self._storage_write_back is not None
            and component_type == BASE_COMPONENT_TYPE
        ):
            t0 = time.perf_counter() if pmicro_hoststats.ON else 0.0
            evicted = self._storage_write_back.evict_host(num_tokens, evicted)
            if pmicro_hoststats.ON:
                pmicro_hoststats.OPS["host_evict_l3"].add(time.perf_counter() - t0)
        if self._l3_tier_final is not None and component_type == BASE_COMPONENT_TYPE:
            self._l3_tier_final.host_evicted_tokens += evicted
        return evicted

    def _drive_host_eviction(
        self, num_tokens: int, component_type: ComponentType
    ) -> int:
        if self._l3_write_state_on_tombstone and component_type == ComponentType.MAMBA:
            if not pmicro_hoststats.ON:
                return self._drive_mamba_host_eviction_with_storage(num_tokens)
            t0 = time.perf_counter()
            evicted = self._drive_mamba_host_eviction_with_storage(num_tokens)
            pmicro_hoststats.OPS["host_evict_l3"].add(time.perf_counter() - t0)
            return evicted
        result = self.tree_core.drive_host_eviction(component_type, num_tokens)
        self._apply_eviction_result(result)
        evicted = result.tracker.get(component_type, 0)
        if component_type == BASE_COMPONENT_TYPE and self._l3_write_on_host_evict:
            self._l3_tier_stats["wb_evict_uncovered_tokens"] += max(
                0, evicted - self._write_behind_clean_tokens
            )
        if component_type == BASE_COMPONENT_TYPE and self._write_behind_clean_tokens:
            self._write_behind_clean_tokens = max(
                0, self._write_behind_clean_tokens - evicted
            )
        return evicted

    def _drive_mamba_host_eviction_with_storage(self, num_states: int) -> int:
        """Write an actual state-only victim before releasing its host slot.

        The Rust walk pauses before eligible non-leaf tombstones. The scheduler
        pins both source pools while the independent backup worker copies them;
        it never waits on a scheduler-drained acknowledgment or enters a rank
        collective from this allocator-dependent path.
        """
        if self._l3_tombstone_pending is not None:
            return self._drive_mamba_host_eviction_async(num_states)
        evicted = 0
        while evicted < num_states:
            result = self.tree_core.begin_mamba_host_eviction(
                num_states - evicted, min_depth=8192
            )
            self._apply_eviction_result(result)
            evicted += result.tracker.get(ComponentType.MAMBA, 0)
            node_id = result.mamba_storage_backup_node_id
            if node_id is None:
                break
            operation_id = self._write_mamba_tombstone(node_id)
            t0 = time.perf_counter() if pmicro_hoststats.ON else 0.0
            self._wait_mamba_storage_backup(operation_id)
            if pmicro_hoststats.ON:
                pmicro_hoststats.note_host_wait(time.perf_counter() - t0, True)
            evicted += self._finish_mamba_tombstone(node_id)
        return evicted

    def _write_mamba_tombstone(self, node_id: NodeId) -> int:
        # Advisory beliefs are not a transfer acknowledgment: force the
        # backend to confirm the checkpoint, including after TTL eviction.
        operation_id = self._write_backup_storage(
            node_id, force=True, ledger_reason="state_tombstone"
        )
        if operation_id is None:
            raise RuntimeError("Mamba tombstone victim has no writable host state")
        return operation_id

    def _finish_mamba_tombstone(self, node_id: NodeId, *, revived_ok: bool = False) -> int:
        result = self.tree_core.finish_mamba_host_eviction(node_id)
        self._apply_eviction_result(result)
        freed = result.tracker.get(ComponentType.MAMBA, 0)
        if freed == 0 and not revived_ok:
            # No other scheduler mutation can run while we wait. A failed
            # resume must not spin forever on the same allocator victim.
            raise RuntimeError("Mamba tombstone victim changed while writing storage")
        return freed

    def _issue_mamba_tombstones(self, num_states: int) -> int:
        """SGLANG_HICACHE_L3_TOMBSTONE_ASYNC: free plain victims now and start the
        tombstone write of at most num_states pinned ones (the walk passes pinned
        nodes); those slots free in _drain_backup. Returns the states freed now."""
        evicted = issued = 0
        while evicted + issued < num_states:
            result = self.tree_core.begin_mamba_host_eviction(
                num_states - evicted - issued, min_depth=8192
            )
            self._apply_eviction_result(result)
            evicted += result.tracker.get(ComponentType.MAMBA, 0)
            node_id = result.mamba_storage_backup_node_id
            if node_id is None:
                break
            self._l3_tombstone_pending[self._write_mamba_tombstone(node_id)] = node_id
            issued += 1
        return evicted

    def _drive_mamba_host_eviction_async(self, num_states: int) -> int:
        evicted = self._issue_mamba_tombstones(num_states)
        # The caller needs the slots now: finish the oldest writes synchronously,
        # as the synchronous mode would have (the same step on every rank).
        mamba_host_pool = self.host_pool_group.get_pool(PoolName.MAMBA)
        while self._l3_tombstone_pending and mamba_host_pool.available_size() < num_states:
            operation_id, node_id = next(iter(self._l3_tombstone_pending.items()))
            del self._l3_tombstone_pending[operation_id]
            self._wait_mamba_storage_backup(operation_id)
            # Scheduling ran since the write: a hit may have revived the state.
            evicted += self._finish_mamba_tombstone(node_id, revived_ok=True)
        return evicted

    def _refill_mamba_tombstone_reserve(self) -> None:
        # After the synced drain, at the same point of every rank's step.
        mamba_host_pool = self.host_pool_group.get_pool(PoolName.MAMBA)
        deficit = (
            self._l3_tombstone_reserve
            - mamba_host_pool.available_size()
            - len(self._l3_tombstone_pending)
        )
        if deficit > 0:
            self._issue_mamba_tombstones(deficit)

    def _wait_mamba_storage_backup(self, operation_id: int) -> None:
        with pp_bubble_diag.wait("mamba_l3_backup"):
            return self._wait_mamba_storage_backup_impl(operation_id)

    def _wait_mamba_storage_backup_impl(self, operation_id: int) -> None:
        cc = self.cache_controller
        ack_queue = cc.ack_backup_queue
        start = time.monotonic()
        warn_at = start + 30.0
        while True:
            # Inspect only this operation; earlier ordinary ACKs belong to the
            # synchronized drain. Failed receipts stay quarantined in the queue.
            with ack_queue.mutex:
                operation = next(
                    (op for op in reversed(ack_queue.queue) if op.id == operation_id),
                    None,
                )
            if operation is not None:
                break
            if cc.storage_stop_event.is_set() or not cc.backup_thread.is_alive():
                # Do not unlock: without an ACK, source DMA completion is unknown.
                self._l3_tombstone_quarantined_ops |= {operation_id}
                raise RuntimeError("Storage worker stopped before Mamba tombstone ACK")
            if time.monotonic() >= warn_at:
                logger.warning(
                    "Mamba tombstone waiting %.0f s for storage operation %d",
                    time.monotonic() - start,
                    operation_id,
                )
                warn_at += 30.0
            time.sleep(0.0005)

        self._check_mamba_tombstone_ack(operation, operation_id)
        # This synchronous local write was issued after any enclosing drain's
        # count snapshot. Remove only its own ACK, leaving that ordinary FIFO
        # and count intact even if ranks wrote different numbers of tombstones.
        # Do not seed rank-replicated write-behind beliefs from this local ACK.
        with ack_queue.mutex:
            ack_queue.queue.remove(operation)
            ack_queue.not_full.notify()
        if self._l3_ack_lag_steps:
            self._l3_ack_removed += 1
        node_id, lock_params = self.ongoing_backup.pop(operation_id)
        self.dec_host_lock_ref(node_id, lock_params)

    def _check_mamba_tombstone_ack(self, operation, operation_id: int) -> None:
        """Keep a tombstone source pinned unless its KV and state reached storage."""
        cc = self.cache_controller
        state_written = False
        succeeded = operation.completed_tokens >= len(operation.hash_value) * self.page_size
        for transfer in operation.pool_transfers or ():
            if not cc.should_backup(transfer):
                continue
            expected = len(transfer.keys or ())
            written = operation.pool_storage_result.extra_pool_hit_pages.get(
                transfer.name, 0
            )
            succeeded = succeeded and expected > 0 and written >= expected
            state_written |= transfer.name == PoolName.MAMBA and expected > 0 and written >= expected
        node_id, _ = self.ongoing_backup[operation_id]
        if not succeeded or not state_written:
            operation.l3_tombstone_quarantined = True
            self._l3_tombstone_quarantined_ops |= {operation_id}
        if self._l3_lifetime_ledger is not None:
            self._l3_lifetime_ledger.emit(
                "state_tombstone_write_ack", op_id=operation_id, node_id=node_id,
                succeeded=bool(succeeded and state_written),
                completed_tokens=operation.completed_tokens,
                pool_hit_pages=dict(operation.pool_storage_result.extra_pool_hit_pages),
            )
        if not succeeded or not state_written:
            # NIXL can ACK a failure after a transfer timeout while DMA is still
            # reading these slots. Retain ownership and stop the scheduler; a
            # later drain must not treat this receipt as permission to unlock.
            raise RuntimeError("Storage backup failed before Mamba host-state eviction")

    # ---- Victim-L3 rev13 write-behind walk ----

    _k31_l3_walk: Optional[_K31L3Walk] = None
    _k31_l3_walk_refused: Optional[str] = None

    def _k31_all_stage_min(self, tensor: torch.Tensor) -> None:
        """MIN over every TP/CP rank of every PP stage, in place (CPU tensor). _all_reduce
        reduces on PP0 and hands its result to later stages, so a later stage's own value
        never counts there; a decision every stage must share uses this one."""
        if self.pp_size <= 1 or self.pp_group is None:
            self._all_reduce(tensor, torch.distributed.ReduceOp.MIN)
            return
        self._all_reduce_attn_groups(tensor, torch.distributed.ReduceOp.MIN)
        torch.distributed.all_reduce(
            tensor, op=torch.distributed.ReduceOp.MIN, group=self.pp_group
        )

    def k31_l3_walk_engage_now(self) -> None:
        """Engage (or refuse) before the first tick. Under PP the engage vote is a blocking
        collective over every stage, so it runs where no stage waits on a peer's send: at
        the top of the pipeline loop, before any microbatch."""
        if self._k31_l3_walk is None and self._k31_l3_walk_refused is None:
            self._k31_l3_engage()

    def k31_l3_walk_tick(self) -> None:
        """Count one launched prefill pass; every WALK_EVERY passes, queue the next
        host-eviction window to the victim-L3 writer (scheduler thread, no waits)."""
        walk = self._k31_l3_walk
        if walk is None:
            if self._k31_l3_walk_refused is not None:
                return
            walk = self._k31_l3_engage()
            if walk is None:
                return
        walk.tick()

    def _k31_l3_engage(self) -> Optional[_K31L3Walk]:
        reason = None
        walk = None
        try:
            if not _k31_l3_walk_on():
                reason = "SGLANG_K31_VICTIM_L3=1 and SGLANG_K31_VICTIM_L3_REV=13 are not both set"
            else:
                from sglang.srt.mem_cache.storage import sim_storage

                backend = sim_storage.victim_l3_backend()
                op_cls = getattr(sim_storage, "L3Op", None)
                if backend is None or op_cls is None:
                    reason = "no rev13 victim-L3 backend is attached"
                else:
                    walk = _K31L3Walk(self, backend, op_cls)
                    reason = walk.attach()
        except Exception as e:  # noqa: BLE001  (fail-soft: refuse, on every rank below)
            logger.exception("K31 L3 rev13 walk: engage failed")
            reason = f"engage failed: {e!r}"
        # The walk's MIN is a collective, so the decision to run it is one too: every rank
        # reaches its first tick at the same pass and votes here. A rank-local refusal (a
        # backend that came up disabled on one rank, an attach error) refuses on all ranks.
        # The second field votes the walk's vote mode: it rides the ready-count sync only
        # if every rank can carry it there.
        ride_block = None
        if walk is not None and walk.write_mode == "walk" and walk.vote_mode == "ride":
            ride_block = self._k31_l3_vote_ride_block()
        can_ride = int(walk is not None and walk.vote_mode == "ride" and ride_block is None)
        if reason is None and self.pp_size > 1 and walk.write_mode != "evict":
            # The walk's votes ride PP0's reduction, which later stages only receive.
            reason = "under PP only SGLANG_K31_VICTIM_L3_WRITE=evict runs (no walk votes)"
        vote = torch.tensor([int(reason is None), can_ride], dtype=torch.int64)
        self._k31_all_stage_min(vote)
        engage_ok, ride_ok = (int(v) for v in vote.tolist())
        if reason is None and engage_ok == 0:
            reason = "a peer rank refused (its log names why)"
        if reason is not None:
            self._k31_l3_walk_refused = reason
            logger.info("K31 L3 rev13 walk: REFUSED (%s)", reason)
            return None
        vote_desc = "ride"
        if not ride_ok:
            if walk.vote_mode == "ride":
                vote_desc = "blocking (%s)" % (ride_block or "a peer rank cannot ride")
            else:
                vote_desc = "blocking (SGLANG_K31_VICTIM_L3_WALK_VOTE=blocking)"
            walk.vote_mode = "blocking"
        self._k31_l3_walk = walk
        if walk.write_mode == "evict":
            # The walk's line prefix and pool fields (the harness's stage-1 word); no vote runs.
            logger.info(
                "K31 L3 rev13 walk: engaged tree_core=%s dupkeep=%d heap=%d kv_pool_tokens=%d "
                "kv_pool_rows=%d mamba_pool=%s write=evict mark=%g pass_nodes=%d "
                "queue_max_mib=%d vote=none",
                type(self.tree_core).__name__,
                int(envs.SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM.get()),
                int(os.environ.get("SGLANG_K31_EVICT_HOST_HEAP", "0") == "1"),
                _k31_pool_tokens(walk.kv_pool),
                int(walk.kv_pool.size),
                None if walk.mamba_pool is None else _k31_pool_tokens(walk.mamba_pool),
                walk.mark,
                walk.evict_pass_nodes,
                int(getattr(walk.backend, "evq_max", 0)) >> 20,
            )
            ts = walk._tick_stamps
            if ts is not None:
                logger.info(
                    "K31 L3 evict tick stamps: on (SGLANG_K31_VICTIM_L3_TICK_STAMPS=1): parts %s; "
                    "one line per tick walking >= %d KV tokens or >= %.0f ms, one window line "
                    "per %.0f s (ms/s held by part)",
                    ",".join(_K31_TS_PARTS),
                    ts.min_tokens,
                    ts.slow_s * 1e3,
                    ts.window_s,
                )
            if walk.state_tips:
                logger.info(
                    "K31 L3 rev13 state restore: on (SGLANG_K31_VICTIM_L3_STATE_RESTORE=1): "
                    "an inner node's host state eviction writes a tip record; node-start "
                    "lookups anchor one page before the node end (write_back=%d)",
                    int(self.is_write_back),
                )
            if walk.min_tip_tokens:
                logger.info(
                    "K31 L3 rev13 min tip tokens: on (SGLANG_K31_VICTIM_L3_MIN_TIP_TOKENS=%d): an "
                    "evict record whose tip is shallower is not written unless its pages parent an "
                    "L3 op (l3_skip_shallow)",
                    walk.min_tip_tokens,
                )
            if walk.u2_cold:
                if self._k31_u2 is None:
                    walk.u2_cold = False
                    logger.warning(
                        "K31 L3 rev13 u2 cold: requested but inactive (SGLANG_K31_VICTIM_L3_U2_COLD=1 "
                        "needs U2: SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST=1 on this PD prefill)"
                    )
                else:
                    walk.u2_attach(self._k31_u2)
                    logger.info(
                        "K31 L3 rev13 u2 cold: on (SGLANG_K31_VICTIM_L3_U2_COLD=1): an evict record "
                        "whose tip a U2 sub-agent mark named is written to the L3 cold end, and a "
                        "later mark demotes its op; the window's evict_age_s counts live (non-cold) "
                        "ops only, cold ones are in the u2 cold line"
                    )
            if walk.split_states:
                logger.info(
                    "K31 L3 rev13 split at states: on (%s=1): an evicted chain's record is cut "
                    "after every inner node whose host state leaves with it; sched= split_records "
                    "split_prev split_restored split_prev_restored",
                    _K31_L3_SPLIT_AT_STATES_ENV,
                )
            elif (os.environ.get(_K31_L3_SPLIT_AT_STATES_ENV, "0") == "1"
                  and not _K31_L3_STATE_RESTORE):
                logger.warning(
                    "K31 L3 rev13 split at states: %s=1 ignored (it needs "
                    "SGLANG_K31_VICTIM_L3_STATE_RESTORE=1)", _K31_L3_SPLIT_AT_STATES_ENV,
                )
            return walk
        logger.info(
            "K31 L3 rev13 walk: engaged tree_core=%s walk_every=%d reserve=%g "
            "reserve_mamba=%g max_nodes=%d max_ms=%g gen_skip=%d deficit=%g "
            "dupkeep=%d heap=%d kv_pool_tokens=%d kv_pool_rows=%d mamba_pool=%s hooks=off "
            "vote=%s",
            type(self.tree_core).__name__,
            walk.every,
            walk.reserve,
            walk.reserve_mamba,
            walk.max_nodes,
            walk.max_ms,
            walk.gen_skip,
            walk.deficit,
            int(envs.SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM.get()),
            int(os.environ.get("SGLANG_K31_EVICT_HOST_HEAP", "0") == "1"),
            _k31_pool_tokens(walk.kv_pool),
            int(walk.kv_pool.size),
            None if walk.mamba_pool is None else _k31_pool_tokens(walk.mamba_pool),
            vote_desc,
        )
        return walk

    def _k31_l3_vote_ride_block(self) -> Optional[str]:
        """Why the walk's vote cannot ride _sync_hicache_ready_counts here, or None."""
        if type(self).check_hicache_events is not UnifiedRadixCache.check_hicache_events:
            return "check_hicache_events is overridden"
        if self.linker is not None:
            return "the external linker has no ready-count sync"
        if self.host_memory_mode == "buffer_only" and self.pp_size > 1:
            return "the buffer-only PP sync stays within one stage"
        exchange = self._shm_count_exchange()
        if exchange is not None:
            cc = self.cache_controller
            extra = getattr(cc, "extra_host_mem_release_queues", {})
            width = 4 + (4 + len(extra) if self.enable_storage else 0)
            # A row that fits only without the vote would move every sync to gloo.
            if width <= exchange.width < width + 1:
                return "the shared-memory ready-count row is full"
        return None

    def _k31_l3_vote_carrier(self) -> Optional["_K31L3Walk"]:
        walk = self._k31_l3_walk
        if walk is None or walk.write_mode != "walk":
            return None
        return walk if walk.vote_mode == "ride" else None

    # ---- Victim-L3 rev13 A-165 second query ----
    # rid -> (phase, node, node_end). Phase 1: the lookup anchored past `node`, a node with host
    # KV but no KDA state (the state left host first), and a miss re-issues it from the node's
    # start; 2: that re-issue is queued; 3: the node-start query is out; 4: it hit, and the
    # state is not attached yet (the prefetch commit counts a165_attached or a165_lost).
    # A node-start miss is remembered per rid and node, so later paced polls skip it.
    # Scheduler thread only; every input is rank-identical.

    _k31_l3_a165: Optional[OrderedDict] = None
    _k31_l3_a165_missed: Optional[OrderedDict] = None
    _k31_l3_a165_stats: Optional[dict] = None
    _k31_l3_a165_min_load: Optional[int] = None
    _K31_L3_A165_CAP = 4096

    def _k31_l3_a165_state(self) -> OrderedDict:
        if self._k31_l3_a165 is None:
            self._k31_l3_a165 = OrderedDict()
            self._k31_l3_a165_missed = OrderedDict()
            self._k31_l3_a165_stats = dict.fromkeys(
                ("a165_armed", "a165_refetch", "a165_issued", "a165_direct", "a165_hit",
                 "a165_attached", "a165_lost", "a165_miss", "a165_no_start", "a165_short",
                 "a165_skip_missed")
                + (_K31_L3_REQUERY_KEYS if _K31_L3_STATE_REQUERY else ()),
                0,
            )
        return self._k31_l3_a165

    def k31_l3_requery_count(self, key: str, n: int = 1) -> None:
        """SGLANG_K31_VICTIM_L3_STATE_REQUERY counters (printed in the rev13 window's sched=)."""
        self._k31_l3_a165_state()
        self._k31_l3_a165_stats[key] = self._k31_l3_a165_stats.get(key, 0) + n

    def k31_l3_requery_summary(self) -> str:
        self._k31_l3_a165_state()
        st = self._k31_l3_a165_stats
        keys = ("a165_armed", "a165_refetch", "a165_issued", "a165_direct", "a165_hit",
                "a165_attached", "a165_lost", "a165_miss") + _K31_L3_REQUERY_KEYS
        gate = self._k31_l3_gate_stats or {}
        return " ".join(f"{k}={st.get(k, 0)}" for k in keys) + " " + " ".join(
            f"{k}={gate.get(k, 0)}"
            for k in ("l3_gate_query_held", "l3_gate_query_waits", "l3_gate_query_cut")
        )

    def k31_l3_a165_requery_on_absent(self, rid: str) -> bool:
        """STATE_REQUERY: the gate declined rid's lookup past its armed node (phase 1): that
        decline is the miss the node-start query waits for. Make it due (phase 2) and say so;
        the scheduler then issues it at once. False when nothing is armed for rid."""
        state = self._k31_l3_a165
        st = None if state is None else state.get(rid)
        if st is None or st[0] != 1:
            return False
        self._k31_l3_a165_put(rid, 2, st[1], st[2])
        self.k31_l3_requery_count("a165_requery_gate_absent")
        return True

    def k31_l3_a165_candidate(self, node_id: NodeId) -> bool:
        """The node holds host KV (the stock prefetch insert attaches a fetched state only to
        such a node) and no KDA state on device or host (else a match loads it back anyway)."""
        if ComponentType.MAMBA not in self.tree_components or not self.is_backuped(node_id):
            return False
        return not self._k31_l3_node_has_state(node_id)

    def _k31_l3_node_has_state(self, node_id: NodeId) -> bool:
        core = self.tree_core
        return core.get_component_device_value(
            node_id, ComponentType.MAMBA
        ) is not None or core.component_has_host_value_only(node_id, ComponentType.MAMBA)

    def k31_l3_state_restore_on(self) -> bool:
        """STATE_RESTORE's read half: node-start lookups anchor one page before the node end.
        Write-back only (there insert_host never rewrites a resident node's host KV, so the
        anchor's split touches no value); not for bigram (EAGLE) keys."""
        return (
            _K31_L3_STATE_RESTORE
            and self.is_write_back
            and not self.tree_core.is_eagle
            and ComponentType.MAMBA in self.tree_components
        )

    def k31_l3_tip_anchor(
        self,
        parent_id: NodeId,
        node_id: NodeId,
        token_ids,
        extra_key: Optional[str],
        cache_salt: Optional[str],
    ) -> Optional[NodeId]:
        """Split `node_id` (a child of `parent_id`) after `token_ids` (its leading tokens, one
        page short of its end) and return the upper half: a node boundary one page before the
        node end to anchor a lookup at. The split is the one a host insert of that key makes:
        the path is resident, so write-back insert_host walks it, splits the last node and adds
        no node and no value. None when the path is not exactly as given."""
        key = RadixKey(token_ids, extra_key=extra_key, cache_salt=cache_salt)
        n = len(key)
        if n <= 0 or n % self.page_size:
            return None
        spec = self.tree_core.build_storage_backup_spec(node_id, False)
        hv = None if spec is None else spec.host_value
        hashes = None if spec is None else spec.hash_value
        if hv is None or not hashes or len(hv) <= n or len(hv) % len(hashes):
            return None
        per_page = len(hv) // len(hashes)
        if n % per_page:
            return None
        result = self.tree_core.insert_host(parent_id, key, hv[:n], list(hashes[: n // per_page]))
        self._apply_cache_actions(result.cache_actions)
        upper = result.inserted_host_node
        if (
            result.host_insert_dropped
            or result.prefix_len != n
            or upper is None
            or self.tree_core.get_last_hash_value(upper) != hashes[n // per_page - 1]
        ):
            return None
        self._k31_l3_a165_state()
        stats = self._k31_l3_a165_stats
        stats["a165_tip_split"] = stats.get("a165_tip_split", 0) + 1
        return upper

    def k31_l3_a165_min_tokens(self) -> int:
        """The loaded-span control only (LOAD_DEEPEST_RESUMABLE=0): the shortest node a
        node-start query can restore; its hit must clear the prefetch threshold, and the victim
        tier serves no stop under MIN_LOAD_TOKENS past the query start (the same variable and
        default as the storage backend). Loading the deepest resumable point has no minimum."""
        if self.k31_l3_load_resumable():
            return 0
        if self._k31_l3_a165_min_load is None:
            self._k31_l3_a165_min_load = int(
                os.environ.get("SGLANG_K31_VICTIM_L3_MIN_LOAD_TOKENS", "4096")
            )
        return max(self.prefetch_threshold, self._k31_l3_a165_min_load)

    def k31_l3_a165_skip(
        self,
        rid: str,
        node_id: NodeId,
        node_end: int,
        node_len: int,
        saved: Optional[int] = None,
    ) -> bool:
        """True when no node-start query is worth issuing for (rid, node): it restores nothing
        (saved, the tokens past the request's state-usable match, is 0), the loaded-span
        control's node minimum applies, or a node-start query for it already missed for this
        rid."""
        self._k31_l3_a165_state()
        if saved is not None and saved <= 0:
            reason = "a165_short"
        elif node_len < self.k31_l3_a165_min_tokens():
            reason = "a165_short"
            if saved is not None:
                self._k31_l3_gate_count("l3_declined_a165")  # a resumable restore, declined
        elif self._k31_l3_a165_missed.get(rid) == (node_id, node_end):
            reason = "a165_skip_missed"
        else:
            return False
        self._k31_l3_a165.pop(rid, None)
        self._k31_l3_a165_stats[reason] += 1
        return True

    def _k31_l3_a165_put(self, rid: str, phase: int, node_id: NodeId, node_end: int) -> None:
        state = self._k31_l3_a165_state()
        state[rid] = (phase, node_id, node_end)
        state.move_to_end(rid)
        while len(state) > self._K31_L3_A165_CAP:
            state.popitem(last=False)

    def k31_l3_a165_arm(self, rid: str, node_id: NodeId, node_end: int) -> None:
        self._k31_l3_a165_put(rid, 1, node_id, node_end)
        self._k31_l3_a165_stats["a165_armed"] += 1

    def k31_l3_a165_due(self, rid: str, node_id: NodeId, node_end: int) -> bool:
        """True when the node-start query for this node was queued for rid after a miss."""
        state = self._k31_l3_a165
        return state is not None and state.get(rid) == (2, node_id, node_end)

    def k31_l3_a165_issued(self, rid: str, node_id: NodeId, node_end: int, direct: bool) -> None:
        self._k31_l3_a165_put(rid, 3, node_id, node_end)
        self._k31_l3_a165_stats["a165_direct" if direct else "a165_issued"] += 1

    def k31_l3_a165_drop(self, rid: str, no_start: bool = False) -> None:
        state = self._k31_l3_a165
        if state is not None:
            st = state.get(rid)
            if st is not None and st[0] != 4:  # a hit waits for its commit
                del state[rid]
            if no_start:
                self._k31_l3_a165_stats["a165_no_start"] += 1

    def k31_l3_a165_pending(self, rid: str, handle) -> bool:
        """True while rid's node-start hit is still in flight (its prefetch has not
        committed). A hit whose prefetch ended without a commit counts as a165_lost."""
        state = self._k31_l3_a165
        st = None if state is None else state.get(rid)
        if st is None or st[0] != 4:
            return False
        if handle is not None and handle in self.ongoing_prefetch:
            return True
        del state[rid]
        self._k31_l3_a165_stats["a165_lost"] += 1
        return False

    def _k31_l3_a165_miss(self, rid: str) -> None:
        st = self._k31_l3_a165.pop(rid, None)
        if st is not None and st[0] == 1:
            # The lookup past the node missed: re-issue at once from the node's start
            # (the stock immediate re-issue, in waiting-queue order on every rank).
            self._k31_l3_a165_put(rid, 2, st[1], st[2])
            self._k31_l3_a165_stats["a165_refetch"] += 1
            self.storage_prefetch_retries.refetch(rid)
            return
        if st is not None and st[0] == 3:
            self._k31_l3_a165_stats["a165_miss"] += 1
            missed = self._k31_l3_a165_missed
            missed[rid] = (st[1], st[2])
            missed.move_to_end(rid)
            while len(missed) > self._K31_L3_A165_CAP:
                missed.popitem(last=False)
        self.storage_prefetch_retries.poll_miss(rid)

    def _k31_l3_a165_hit(self, rid: str) -> None:
        """The exists query hit (rank-agreed); realisation waits for the commit."""
        st = self._k31_l3_a165.pop(rid, None)
        if st is not None and st[0] == 3:
            self._k31_l3_a165_stats["a165_hit"] += 1
            self._k31_l3_a165_put(rid, 4, st[1], st[2])

    def _k31_l3_a165_commit(self, rid: str, inserted_node: Optional[NodeId]) -> None:
        """After the prefetch commit (or its discard, inserted_node None): a165_attached when
        the node the fetch inserted under now holds a KDA state, else a165_lost."""
        st = self._k31_l3_a165.pop(rid, None)
        if st is None or st[0] != 4:
            return
        attached = False
        if inserted_node is not None:
            try:
                attached = self._k31_l3_node_has_state(inserted_node)
            except Exception:  # noqa: BLE001  (a counter only)
                attached = False
        self._k31_l3_a165_stats["a165_attached" if attached else "a165_lost"] += 1

    # ---- Victim-L3 rev13: load the deepest resumable point; per-request outcomes ----
    # A lookup anchored past the request's state-usable tree match S (at the deepest Full-KV
    # node K, or at an A-165 node start Ns) loads stop - Q tokens (Q its start) but lets the
    # request resume at the stop, skipping stop - S. With
    # SGLANG_K31_VICTIM_L3_LOAD_DEEPEST_RESUMABLE=1 (the default under rev13) there is no
    # length or cost threshold: every L3 lookup is issued, and the deepest stop holding both
    # the KV pages and a KDA state (the state grid: 512 tokens now, 64 with floor-64) is
    # loaded, from the issue gate through the backend, the drain's revoke and the A-165 skip.
    # =0 restores the loaded-span thresholds (a control arm) and counts what they decline, by
    # reason (l3_declined_issue, _drain, _a165; the backend's declined_resumable). A read that
    # carries a state is allocated whole or not at all. The one safety net is the read
    # timeout: a read still unfinished when admission stops waiting for it (best_effort: after
    # ADMISSION_WAIT_POLLS polls; timeout policy: its deadline) is cut and the request
    # recomputes (l3_read_timeout); the batch never waits on it.

    _k31_l3_resumable_on: Optional[bool] = None
    _k31_l3_gate_stats: Optional[dict] = None
    _k31_l3_out: Optional[_K31L3Outcomes] = None
    _k31_l3_out_ready = False
    _k31_state_fate: Optional[_K31StateFate] = None

    def _k31_prompt_end_insert(self, insert_params: InsertParams, lock) -> InsertResult:
        """self.insert(insert_params) for a request's checkpoint. Under the prev-state hold's
        prompt-end mode (SGLANG_K31_MAMBA_PREV_STATE_HOLD_PROMPT_END) the cap walk inside the
        insert skips the node the request's TreeLock holds its Mamba lock on, and a
        request-end insert records its tail as a prompt end for later walks."""
        prev_hold = self._k31_prev_hold
        if prev_hold is None or not prev_hold.k31_prev_prompt_end:
            return self.insert(insert_params)
        receipt = getattr(lock, "receipt", None)
        prev_hold.k31_insert_lock_node = (
            lock.node
            if lock is not None
            and ComponentType.MAMBA
            not in getattr(receipt, "skipped_lock_components", ())
            else None
        )
        try:
            result = self.insert(insert_params)
        finally:
            prev_hold.k31_insert_lock_node = None
        # A declined rotation tail leaves last_device_node at the matched chain's end,
        # not at this request's prompt end.
        if (
            insert_params.is_request_end
            and insert_params.mamba_value is not None
            and not result.rotation_tail_declined
        ):
            prev_hold.k31_note_prompt_end(result.last_device_node)
        return result

    @property
    def _k31_prev_hold(self) -> Optional[MambaComponent]:
        """The Mamba component when SGLANG_K31_MAMBA_PREV_STATE_HOLD is on, else None."""
        mamba = self.components.get(ComponentType.MAMBA)
        if isinstance(mamba, MambaComponent) and mamba.k31_prev_state_hold:
            return mamba
        return None

    def k31_l3_takes_saved_from(self) -> bool:
        """prefetch_from_storage is this class's own (a subclass override may not take it)."""
        return type(self).prefetch_from_storage is UnifiedRadixCache.prefetch_from_storage

    def k31_l3_load_resumable(self) -> bool:
        if self._k31_l3_resumable_on is None:
            self._k31_l3_resumable_on = (
                os.environ.get("SGLANG_K31_VICTIM_L3_LOAD_DEEPEST_RESUMABLE", "1") == "1"
            )
        return self._k31_l3_resumable_on

    def _k31_l3_gate_count(self, key: str, n: int = 1) -> None:
        if self._k31_l3_gate_stats is None:
            self._k31_l3_gate_stats = dict.fromkeys(
                ("l3_declined_issue", "l3_declined_drain", "l3_declined_a165",
                 "l3_short_issued", "l3_short_kept",
                 "l3_read_timeout", "l3_read_timeout_tokens", "l3_read_cut",
                 "l3_admission_held", "l3_admission_waits", "l3_admission_landed",
                 "l3_admission_kv_landed_waits", "l3_admission_lost",
                 "l3_gate_query_held", "l3_gate_query_waits", "l3_gate_query_cut"),
                0,
            )
        self._k31_l3_gate_stats[key] += n

    def k31_l3_saved_from(self, node_id: NodeId, matched_len: int) -> int:
        """S for a lookup anchored at node_id: the end of the deepest node on its path that
        holds a KDA state on device or in host (what the request reuses without L3), never
        below the stock match. Without a Mamba component every node is usable."""
        try:
            (path,) = self.tree_core.collect_path_info([node_id])
        except Exception:  # noqa: BLE001  (fail-soft: the stock match)
            return matched_len
        if not path:
            return matched_len
        if ComponentType.MAMBA not in self.tree_components:
            return max(matched_len, path[-1].path_end)
        for info in reversed(path):
            if info.path_end <= matched_len:
                break
            if self._k31_l3_node_has_state(info.node_id):
                return info.path_end
        return matched_len

    def _k31_l3_below_threshold(self, operation, hit_tokens: int) -> bool:
        """The drain's below-threshold revoke. A lookup that asked for the deepest resumable
        point keeps any hit (the backend served only stops with a state); others: stock."""
        meta = getattr(operation, "storage_read_metadata", None)
        if not meta:
            return not self._storage_prefetch_meets_threshold(operation)
        if meta.get("load_resumable"):
            if 0 < hit_tokens < self.prefetch_threshold:
                self._k31_l3_gate_count("l3_short_kept")
            return hit_tokens <= 0
        below = not self._storage_prefetch_meets_threshold(operation)
        if below and hit_tokens > 0:
            self._k31_l3_gate_count("l3_declined_drain")  # a resumable hit, declined
        return below

    def _k31_l3_alloc_rule(self, operation, info, hit_tokens: int) -> tuple:
        """(allow_partial, min_tokens) for the hit's host allocation. A resumable read that
        carries a KDA state is taken whole or not at all: its state belongs to the hit's exact
        end, and a shorter KV allocation would end where no state was read (the hybrid
        all-or-nothing check would then discard it). Other reads: stock."""
        meta = getattr(operation, "storage_read_metadata", None)
        if not meta or not meta.get("load_resumable"):
            # A confirmed Mamba checkpoint belongs to this exact endpoint.
            # A shorter KV allocation does not prove a state at its new end.
            return (
                not (
                    self._l3_saved_token_threshold
                    and ComponentType.MAMBA in info.comp_xfers
                ),
                self._storage_prefetch_min_hit_tokens(operation),
            )
        if ComponentType.MAMBA in info.comp_xfers:
            return False, hit_tokens
        return True, self.page_size

    _k31_l3_admission_polls: Optional[int] = None

    def k31_l3_admission_polls(self) -> int:
        if self._k31_l3_admission_polls is None:
            self._k31_l3_admission_polls = max(
                0, int(os.environ.get("SGLANG_K31_VICTIM_L3_ADMISSION_WAIT_POLLS", "8"))
            )
        return self._k31_l3_admission_polls

    def _k31_l3_hold_for_read(self, operation) -> bool:
        """Admission wait for an in-flight L3 read (rev13, best_effort). A resumable read that
        carries a KDA state is all-or-nothing, so cutting it at the first admission poll
        discards the whole read. Once its host staging is allocated (the transfer is in
        flight) the request is left in the queue for up to ADMISSION_WAIT_POLLS of its
        admission polls (0 disables); the batch is formed without it. After the last poll the
        read is cut with a policy deadline and the request recomputes (l3_read_timeout).
        Rank-identical, with no collective: the staging is allocated and the completion
        committed in the synced drains, and admission polls visit requests in the same order
        on every rank."""
        if (
            getattr(operation, "k31_gate_issued", False)
            and operation.host_indices is None
            and self.prefetch_stop_policy == "best_effort"
            and not operation.is_terminated()
        ):
            return self._k31_l3_hold_for_query(operation)
        meta = getattr(operation, "storage_read_metadata", None)
        if (
            not meta
            or not meta.get("load_resumable")
            or self.prefetch_stop_policy != "best_effort"
            or operation.host_indices is None
            or operation.is_terminated()
            or not any(
                t.indices_from_pool != PoolName.KV for t in operation.pool_transfers or ()
            )
        ):
            return False
        polls = self.k31_l3_admission_polls()
        if not polls:
            return False
        held = getattr(operation, "k31_admission_waits", 0)
        if held >= polls:
            if operation.completed_tokens >= len(operation.hash_value) * self.page_size:
                # KV landed and only the state is in flight: cutting would discard the whole
                # read (as stock's timeout policy, _prefetch_deadline_expired, refuses to). Its
                # completion ACK always arrives, so this costs one state read at most.
                operation.k31_admission_waits = held + 1
                self._k31_l3_gate_count("l3_admission_waits")
                self._k31_l3_gate_count("l3_admission_kv_landed_waits")
                return True
            self._mark_prefetch_deadline_expired(operation)
            return False
        operation.k31_admission_waits = held + 1
        self._k31_l3_gate_count("l3_admission_waits")
        if held == 0:
            self._k31_l3_gate_count("l3_admission_held")
        self._k31_l3_note(operation.handle.rid, admission_waits=held + 1)
        return True

    def _k31_l3_hold_for_query(self, operation) -> bool:
        """Lookup gate under best_effort: a lookup the gate issued (the deciding rank's L3 held
        its first page) is held for up to ADMISSION_WAIT_POLLS of its admission polls while its
        hit query is not yet drained, then cut with a policy deadline (the request recomputes).
        Without the gate, best_effort cuts every lookup whose query is still queued at the first
        poll. Rank-identical, with no collective: the gate verdict travels with the request, the
        query result is drained in the synced pass (a drained miss leaves ongoing_prefetch, a
        drained hit allocates its staging), and admission polls visit requests in the same
        order on every rank."""
        polls = self.k31_l3_admission_polls()
        held = getattr(operation, "k31_gate_query_waits", 0)
        if held >= polls:
            self._k31_l3_gate_count("l3_gate_query_cut")
            self._mark_prefetch_deadline_expired(operation)
            return False
        operation.k31_gate_query_waits = held + 1
        self._k31_l3_gate_count("l3_gate_query_waits")
        if held == 0:
            self._k31_l3_gate_count("l3_gate_query_held")
        return True

    def _k31_l3_settle_held(self, operation, key: str) -> None:
        """Close a held read once: landed (its result reached _handle_prefetch_result without a
        cut, whatever the insert then did) or lost (the request was aborted while held). A
        cut is settled as l3_read_timeout in _k31_l3_count_unfinished."""
        if getattr(operation, "k31_admission_waits", 0) and not getattr(
            operation, "k31_admission_settled", False
        ):
            operation.k31_admission_settled = True
            self._k31_l3_gate_count(key)

    def _k31_l3_count_unfinished(self, operation) -> None:
        """At admission's cut of an L3 read: count it when it had not finished (its KV, or the
        state of a state-bearing read). A deadline cut (D3's poll bound under best_effort, or
        the timeout policy's deadline) is l3_read_timeout; best_effort's immediate cut of a read
        D3 does not hold (no staging yet) is l3_read_cut. Lost tokens: the whole hit for an
        all-or-nothing state-bearing read, else what had not landed. The request recomputes;
        the batch never waits on it. Every input is rank-agreed (the deadline verdict, the
        drained hit, the ACK-drained completion and pool flags). Under best_effort,
        l3_admission_held = l3_admission_landed + l3_read_timeout (+ l3_admission_lost on
        abort)."""
        hit = operation.storage_hit_count if operation.host_indices is not None else 0
        state_read = any(
            t.indices_from_pool != PoolName.KV for t in operation.pool_transfers or ()
        )
        kv_done = operation.host_indices is not None and operation.completed_tokens >= len(
            operation.hash_value
        ) * self.page_size
        unfinished = not kv_done or (
            state_read and not getattr(operation, "pool_transfers_done", True)
        )
        if not unfinished:
            return
        lost = hit if state_read else max(0, hit - operation.completed_tokens)
        if getattr(operation, "k31_admission_waits", 0):
            operation.k31_admission_settled = True
        if operation.deadline_expired:
            self._k31_l3_gate_count("l3_read_timeout")
            self._k31_l3_gate_count("l3_read_timeout_tokens", lost)
        else:
            self._k31_l3_gate_count("l3_read_cut")
        self._k31_l3_note(
            operation.handle.rid,
            read_cut="timeout" if operation.deadline_expired else "best_effort",
        )

    def k31_l3_outcome(self) -> Optional[_K31L3Outcomes]:
        """The per-request outcome record, on the recording rank only (built once)."""
        if not self._k31_l3_out_ready:
            self._k31_l3_out_ready = True
            record = self.pp_rank == 0 if hasattr(self, "pp_rank") else True
            for group in (
                getattr(self, "attn_tp_group", None),
                getattr(self, "attn_cp_group", None),
            ):
                if record and group is not None:
                    try:
                        record = torch.distributed.get_rank(group=group) == 0
                    except Exception:  # noqa: BLE001
                        record = False
            if record:
                out_dir = os.environ.get("SGLANG_K31_VICTIM_L3_OUTCOME_DIR") or None
                self._k31_l3_out = _K31L3Outcomes(out_dir)
                logger.info(
                    "K31 L3 rev13 outcome: recording per-request L3 outcomes on this rank "
                    "(load_deepest_resumable=%d prefetch_threshold=%d) file=%s",
                    int(self.k31_l3_load_resumable()),
                    self.prefetch_threshold,
                    self._k31_l3_out.path,
                )
                if _k31_state_fate_on():
                    try:
                        self._k31_state_fate = _K31StateFate(self)
                        self._k31_l3_out.fate = self._k31_state_fate
                    except Exception:  # noqa: BLE001  (rank 0 alone runs this: never raise here)
                        self._k31_state_fate = None
                        logger.exception("K31 L3 state fate: off, the tracker could not be built")
        return self._k31_l3_out

    def _k31_l3_note(self, rid: str, **fields) -> None:
        out = self._k31_l3_out
        if out is not None:
            out.note(rid, **fields)

    def _k31_l3_note_query(
        self, operation, hit_tokens: int, cls: Optional[str] = None, gate: Optional[str] = None
    ) -> None:
        """The drain's rank-agreed query verdict, with this rank's backend detail. cls None:
        classed from the hit and the backend's verdict (exists_hit, miss or gate)."""
        out = self._k31_l3_out
        if out is None:
            return
        meta = getattr(operation, "storage_read_metadata", None) or {}
        verdict = meta.get("lookup_verdict") or {}
        why = verdict.get("miss")
        if cls is None:
            if hit_tokens > 0:
                cls = "exists_hit"
            elif verdict.get("stop"):
                cls, why = "miss", "peer_rank"  # this rank had a stop; a peer rank did not
            elif verdict.get("gate"):
                cls, gate = "gate", verdict.get("gate")
            else:
                cls = "miss"
        base = meta.get("saved_base_tokens")
        out.note(
            operation.handle.rid,
            cls=cls,
            why=why,
            gate=gate,
            kv_pages=verdict.get("kv_pages"),
            restorable_pages=verdict.get("restorable"),
            hit=hit_tokens,
            saved=None if base is None else base + hit_tokens,
        )

    # ---- Decode retraction ----

    def supports_retraction_backup(self) -> bool:
        if self.cache_controller is None or self.host_pool_group is None:
            return False
        if self.supports_mamba():
            return False

        kv_cache = self.token_to_kv_pool_allocator.get_kvcache()
        if isinstance(kv_cache, SWAKVPool):
            return (
                self.supports_swa()
                and {
                    PoolName.KV,
                    PoolName.SWA,
                }
                <= self.host_pool_group.entry_map.keys()
            )
        return isinstance(kv_cache, MHATokenToKVPool) and (
            PoolName.KV in self.host_pool_group.entry_map
        )

    def validate_retraction_host_capacity(self) -> None:
        if not self.supports_retraction_backup():
            raise ValueError(
                "--disaggregation-decode-retraction-backup=host_pool requires "
                "an MHA or hybrid-SWA HiCache host stack."
            )

        for spec in self.sidecar_pool_specs:
            source_size = self.host_pool_group.entry_map[
                spec.indices_from_pool
            ].host_pool.logical_size
            sidecar_size = self.host_pool_group.entry_map[
                spec.pool_name
            ].host_pool.logical_size
            if sidecar_size < source_size:
                raise ValueError(
                    "Retraction sidecar host pool is smaller than its index source: "
                    f"pool={spec.pool_name}, host_slots={sidecar_size}, "
                    f"source={spec.indices_from_pool}, source_slots={source_size}."
                )

    @staticmethod
    def _pad_retraction_indices(indices: torch.Tensor, page_size: int) -> torch.Tensor:
        aligned_len = ceil_align(len(indices), page_size)
        if aligned_len == len(indices):
            return indices
        tail = indices[-1] + torch.arange(
            1,
            aligned_len - len(indices) + 1,
            dtype=torch.int64,
            device=indices.device,
        )
        return torch.cat([indices, tail])

    def _retraction_device_transfers(
        self, req: Req
    ) -> tuple[torch.Tensor, list[PoolTransfer]]:
        num_tokens = req.seqlen - 1
        full_indices = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, :num_tokens
        ].to(torch.int64)
        full_indices = self._pad_retraction_indices(full_indices, self.page_size)

        component_transfers: dict[ComponentType, list[PoolTransfer]] = {}
        if self.supports_swa():
            assert self.sliding_window_size is not None
            window_start = max(0, num_tokens - self.sliding_window_size)
            window_start = window_start // self.page_size * self.page_size
            window_indices = self.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, window_start:num_tokens
            ].to(torch.int64)
            swa_indices = (
                self.token_to_kv_pool_allocator.translate_swa_indices_for_transfer(
                    window_indices
                )
            )
            # Checked on the device: a host-side check would wait for the GPU.
            torch._assert_async(
                (swa_indices > 0).all(),
                f"unmapped SWA window positions for request {req.rid}",
            )
            component_transfers[ComponentType.SWA] = [
                PoolTransfer(
                    name=PoolName.SWA,
                    device_indices=self._pad_retraction_indices(
                        swa_indices, self.page_size
                    ),
                )
            ]

        kv_transfer = PoolTransfer(name=PoolName.KV, device_indices=full_indices)
        extra_transfers = [
            transfer
            for transfers in component_transfers.values()
            for transfer in transfers
        ]
        sidecar_transfers = self._build_sidecar_transfers(
            CacheTransferPhase.BACKUP_HOST,
            kv_transfer,
            component_transfers,
        )
        extra_transfers.extend(sidecar_transfers)
        return full_indices, extra_transfers

    def _reclaim_retraction_host(self, num_tokens: int) -> int:
        if self.disable:
            return 0
        return self.evict_host(num_tokens)

    def _discard_restore_backups(self) -> None:
        """Wait for every pending restore copy and return its host slots."""
        for finish_event, backup in self._pending_restore_backups:
            finish_event.synchronize()
            self.discard_kv_cache_backup(backup)
        self._pending_restore_backups = []

    def _finish_restore(self, kv: ReqKvInfo) -> None:
        """Wait for the copy restoring ``kv``'s row, if any, and return its host
        slots. Host capacity changes only here and when the cache is reset, at
        points every rank reaches alike, never when one rank's copy happens to
        finish."""
        event = kv.restore_done_event
        if event is None:
            return
        event.synchronize()
        kv.restore_done_event = None
        for i, (finish_event, backup) in enumerate(self._pending_restore_backups):
            if finish_event is event:
                del self._pending_restore_backups[i]
                self.discard_kv_cache_backup(backup)
                return

    def backup_kv_cache(self, req: Req) -> Optional[RetractionBackup]:
        """Back up device KV to the host pool; None when it cannot fit after reclaim."""
        assert req.seqlen > 1

        device_indices, extra_transfers = self._retraction_device_transfers(req)
        allocation = self.cache_controller.allocate_host_transfers(
            device_indices,
            extra_transfers or None,
            reclaim=self._reclaim_retraction_host,
        )
        if allocation is None:
            return None
        host_indices, resolved = allocation

        backup = RetractionBackup(
            host_indices=host_indices,
            pool_transfers=[replace(x, device_indices=None) for x in resolved or []]
            or None,
        )
        operation = CacheOperation(
            host_indices,
            device_indices,
            node_id=-1,
            pool_transfers=resolved,
        )
        try:
            write_host, write_device, write_pools = (
                self.cache_controller._move_write_operation(operation)
            )
            completion = self.cache_controller.l2_transfer_engine.submit_device_to_host(
                self.cache_controller._l2_transfers(
                    write_host, write_device, write_pools
                )
            )
            completion.finish_event.synchronize()
        except Exception:
            self.discard_kv_cache_backup(backup)
            raise
        return backup

    def restore_kv_cache(self, req: Req, backup: RetractionBackup) -> None:
        self.start_restore_kv_cache(req, backup)
        # Order later work on this stream after the copy instead of blocking
        # the scheduler on it: the forward is ordered behind this stream.
        device_module.current_stream().wait_event(req.kv.restore_done_event)

    def start_restore_kv_cache(self, req: Req, backup: RetractionBackup) -> None:
        """Start copying ``backup`` into ``req``'s row without ordering later
        work after the copy; the row may be read once ``req.kv.restore_done_event``
        has completed. Page moves and frees wait for the copy as for a HiCache
        load; the host slots stay reserved until finish_restore_kv_cache, or
        freeing the row (free_kv_row), returns them after the copy."""
        device_indices, current_transfers = self._retraction_device_transfers(req)
        assert len(backup.host_indices) == len(device_indices), (
            f"Host backup has {len(backup.host_indices)} slots, but restore has "
            f"{len(device_indices)}"
        )

        current_by_name = {transfer.name: transfer for transfer in current_transfers}
        saved_by_name = {
            transfer.name: transfer for transfer in backup.pool_transfers or []
        }
        assert current_by_name.keys() == saved_by_name.keys(), (
            f"Host backup pools {set(saved_by_name)} do not match restore pools "
            f"{set(current_by_name)}"
        )
        restored_transfers = [
            replace(
                saved,
                device_indices=current_by_name[name].device_indices,
            )
            for name, saved in saved_by_name.items()
        ]
        resolved = self.cache_controller._resolve_device_transfers(
            restored_transfers or None,
            kv_device_indices=device_indices,
            kv_host_indices=backup.host_indices,
        )
        assert resolved is not None or not restored_transfers

        operation = CacheOperation(
            backup.host_indices,
            device_indices,
            node_id=-1,
            pool_transfers=resolved,
        )
        load_host, load_device, load_pools = self.cache_controller._move_op_indices(
            operation
        )
        completion = self.cache_controller.l2_transfer_engine.submit_host_to_device(
            self.cache_controller._l2_load_transfers(
                load_host, load_device, load_pools
            ),
            transfer_layer_id_max=self.cache_controller.transfer_layer_id_max,
        )
        self.token_to_kv_pool_allocator.set_hicache_transfer_done_event(
            (id(self), "restore"), completion.finish_event
        )
        req.kv.restore_done_event = completion.finish_event
        self._pending_restore_backups.append((completion.finish_event, backup))

    def finish_restore_kv_cache(self, req: Req) -> None:
        """Return the host slots of ``req``'s restore once its copy has finished."""
        self._finish_restore(req.kv)

    def discard_kv_cache_backup(self, backup: RetractionBackup) -> None:
        self.host_pool_group.free(backup.host_indices)
        self.host_pool_group.release_transfers(backup.pool_transfers)

    # ---- HiCache: Backup / LoadBack ----

    def backup_node_for_write_back(self, node_id: NodeId) -> bool:
        """Synchronously back up one node (Full KV plus any unbacked component
        state) and drain the ack -- the deferred-demote shape the eviction
        loop runs for leaves, reusable by component evictors ahead of an
        internal-state tombstone. Returns True once the backup is committed.
        """
        # An auxiliary backup may already cover this node under another ack.
        # Finish it before building a new transfer and claiming ack ownership.
        if self.ongoing_write_through:
            self.writing_check(write_back=True)
        written = self._execute_and_commit_kv_backup(
            BackupKV(node_ids=[node_id]), write_back=True
        )
        if self._k31_wb_keep_state:
            failed = not self._k31_backup_written(written)
        else:
            # A node whose Full KV is already on host copies component state only
            # (written == 0); that copy must land before the device source is freed.
            failed = written == 0 and node_id not in self.ongoing_write_through
        if failed:
            return False
        self.writing_check(write_back=True)
        return True

    def buffer_backup_pending(self, node_id: NodeId) -> bool:
        """Whether a buffer-mode write of ``node_id`` is queued, staged or
        awaiting its storage ack (see ``BufferModePipeline.backup_pending``)."""
        return self.buffer_pipeline is not None and self.buffer_pipeline.backup_pending(
            node_id
        )

    def request_buffer_backup(self, node_id: NodeId) -> None:
        """Queue a buffer-mode backup of ``node_id`` (and its unstored
        ancestors) outside the insert trigger; no-op without buffer storage."""
        if self.buffer_pipeline is None or not self.enable_storage:
            return
        self._execute_and_commit_kv_backup(
            self.tree_core.build_backup_kv_action(node_id)
        )

    def _execute_and_commit_kv_backup(
        self, action: BackupKV, write_back: bool = False
    ) -> Optional[int]:
        """Run a backup action top-down, stopping at the first failed backup.
        Returns the Full-KV tokens queued. A failure (or buffer mode) returns 0,
        or None under SGLANG_K31_WRITE_BACK_KEEP_STATE (sgl-project/sglang#50841),
        where 0 is a successful component-only backup; read it with
        _k31_backup_written."""
        failed = None if self._k31_wb_keep_state else 0
        if self.buffer_pipeline is not None:
            # Buffer mode bypasses the host-backup contiguity below: nothing
            # is ever host-backuped here. Contiguity comes from end-to-end
            # FIFO ordering instead (BackupKV chains are parent-before-child
            # and every pipeline stage drains in order).
            for node_id in action.node_ids:
                self.buffer_pipeline.enqueue_backup_intent(node_id)
            return failed
        written = 0
        for node_id in action.node_ids:
            device_value, comp_xfers = self.tree_core.build_backup_spec(node_id)
            # Overlapping chain actions may revisit nodes with Full KV already
            # backed up. Skip only when no transfer remains.
            if device_value.numel() == 0 and not comp_xfers:
                continue
            sidecar_xfers = self._build_backup_sidecar(device_value, comp_xfers)
            if pmicro_hoststats.ON and write_back:
                host_free = self.cache_controller.mem_pool_host.available_size()
                host_evicts = pmicro_hoststats.HOST_EVICT_CALLS[0]
            host_indices = self._execute_kv_backup(
                node_id, device_value, comp_xfers, sidecar_xfers
            )
            if pmicro_hoststats.ON and write_back:
                pmicro_hoststats.note_evict_backup(
                    host_free,
                    self._pmicro_l3_pending(),
                    pmicro_hoststats.HOST_EVICT_CALLS[0] != host_evicts,
                )
            if host_indices is None:
                return failed
            if pmicro_hoststats.ON:
                pmicro_hoststats.note_backup(node_id, len(host_indices))
            self.tree_core.commit_backup(node_id, host_indices, comp_xfers)
            if self._k31_state_fate is not None:
                self._k31_state_fate.on_backup(node_id, comp_xfers)
            if self.branch_head_fate is not None:
                self.branch_head_fate.on_backup(comp_xfers)
            lock_params = None
            if not write_back:
                lock_params = self.inc_lock_ref(node_id).to_dec_params()
            publish_node_ids = self._backup_publish_node_ids(node_id, comp_xfers)
            self._track_write_through_node(
                node_id, lock_params, publish_node_ids=publish_node_ids
            )
            written = len(host_indices)
        return written

    def _pmicro_l3_pending(self) -> int:
        """Host KV tokens host-locked by L3 writes not yet drained."""
        tokens = sum(self._write_behind_inflight.values())
        if self._storage_write_back is not None:
            tokens += self._storage_write_back._inflight_tokens
        return tokens

    @staticmethod
    def _backup_publish_node_ids(
        node_id: NodeId, comp_xfers: dict[ComponentType, list[PoolTransfer]]
    ) -> list[NodeId]:
        """The acked node plus every node a component backup transfer covers."""
        publish_node_ids: list[NodeId] = []
        for transfers in comp_xfers.values():
            for transfer in transfers:
                publish_node_ids.extend(transfer.nodes_to_load or ())
        if node_id not in publish_node_ids:
            publish_node_ids.append(node_id)
        return list(dict.fromkeys(publish_node_ids))

    def _build_backup_sidecar(self, device_value, comp_xfers):
        """Gather sidecar transfer spec."""
        kv_xfer = PoolTransfer(name=PoolName.KV, device_indices=device_value)
        return self._build_sidecar_transfers(
            CacheTransferPhase.BACKUP_HOST, kv_xfer, comp_xfers
        )

    def _execute_kv_backup(self, node_id, device_value, comp_xfers, sidecar_xfers):
        with pp_bubble_diag.sub("kv_backup"):
            return self._execute_kv_backup_impl(
                node_id, device_value, comp_xfers, sidecar_xfers
            )

    def _execute_kv_backup_impl(self, node_id, device_value, comp_xfers, sidecar_xfers):
        """Execute Backup action."""
        kv_tokens = len(device_value)
        anchor_entry = self.cache_controller.mem_pool_host.anchor_entry
        if (
            anchor_entry.host_pool.shared_allocation_domain is None
            or anchor_entry.host_evict_fn is None
        ):
            host_avail = self.cache_controller.mem_pool_host.available_size()
            if host_avail < kv_tokens:
                needed = kv_tokens - host_avail
                if self.evict_host(needed) < needed:
                    return None
        aux_xfers = [x for xfers in comp_xfers.values() for x in xfers]
        aux_xfers.extend(sidecar_xfers)
        # Preserve the ordinary controller API when no shard owner is present.
        start_owner = self.tree_core.rotation_phase_of(node_id)
        shard_kwargs = {} if start_owner is None else {"start_owner": start_owner}
        # Defer submission so the next flush can merge pending node backups.
        return self.cache_controller.write(
            device_value,
            node_id=node_id,
            extra_pools=aux_xfers or None,
            flush=False,
            **shard_kwargs,
        )

    def _track_write_through_node(
        self,
        node_id: NodeId,
        lock_params: Optional[DecLockRefParams],
        publish_node_ids: list[NodeId],
    ) -> None:
        publish_node_ids = self.tree_core.mark_write_through_pending(
            publish_node_ids, ack_id=node_id
        )
        self.ongoing_write_through[node_id] = _OngoingWriteThrough(
            node_id, lock_params, publish_node_ids
        )

    def _replace_pending_write_through_node(
        self, ack_id: int, old_node_id: NodeId, new_node_ids: list[NodeId]
    ) -> None:
        ongoing = self.ongoing_write_through
        pending = ongoing.get(ack_id)
        if pending is None:
            ongoing = self.ongoing_write_ahead
            pending = ongoing.get(ack_id)
        if pending is None:
            return

        lock_node_id, lock_params, publish_node_ids = pending
        updated_node_ids = []
        replaced = False
        for node_id in publish_node_ids:
            if node_id == old_node_id:
                updated_node_ids.extend(new_node_ids)
                replaced = True
            else:
                updated_node_ids.append(node_id)

        if not replaced:
            return

        ongoing[ack_id] = _OngoingWriteThrough(
            lock_node_id,
            lock_params,
            updated_node_ids,
        )

    def _finish_write_through_ack(
        self, ack_id: int, ongoing: Optional[dict[int, _OngoingWriteThrough]] = None
    ) -> None:
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.finish_backup_ack(ack_id)
            return

        if ongoing is None:
            ongoing = self.ongoing_write_through
        lock_node_id, lock_params, publish_node_ids = ongoing.pop(ack_id)
        self.tree_core.finish_write_through(publish_node_ids, ack_id)
        if lock_params is not None:
            self.dec_lock_ref(lock_node_id, lock_params)
        if self.enable_storage and self._storage_write_back is not None:
            # Storage is written when these host copies are evicted.
            self._storage_write_back.pin(publish_node_ids)
        elif self.enable_storage and not self._l3_write_on_host_evict:
            # Back up each fragment: after a split, lock_node only holds the
            # suffix; the prefix fragment must be persisted as well.
            for node_id in publish_node_ids:
                self.write_backup_storage(node_id)

    def load_back(
        self,
        node_id: NodeId,
        mem_quota: Optional[int] = None,
        req=None,
    ) -> bool:
        """Load evicted KV data from host back to device (H→D)."""
        if self.cache_controller is None:
            return False

        host_anchor_params = self.inc_host_lock_ref(node_id).to_dec_params()

        # Lock the path before building transfers (the aux build can evict).
        result = self.inc_lock_ref(node_id)
        ancestor_lock_params = result.to_dec_params()

        # Let each component pre-allocate per-request state for the load-back;
        # the finally below lets components recover it unless the load succeeds.
        preps: dict[ComponentType, PrepareLoadBackResult] = {
            comp.component_type: comp.prepare_load_back(node_id, req=req)
            for comp in self._components_tuple
        }
        success = False
        try:
            success = self._load_back_transfers(
                node_id=node_id,
                mem_quota=mem_quota,
                req=req,
                result=result,
                ancestor_lock_params=ancestor_lock_params,
                host_anchor_params=host_anchor_params,
            )
            return success
        finally:
            for comp in self._components_tuple:
                comp.finalize_load_back(req, preps[comp.component_type], success)

    def _load_back_transfers(
        self,
        *,
        node_id: NodeId,
        mem_quota: Optional[int],
        req,
        result: IncLockRefResult,
        ancestor_lock_params: DecLockRefParams,
        host_anchor_params: DecLockRefParams,
    ) -> bool:
        # Build the KV + per-component aux transfers.
        kv_xfer, comp_xfers = self.tree_core.build_load_back_spec(node_id, req=req)
        tail = self._prompt_tail_to_load(req, node_id)
        host_indices = kv_xfer.host_indices
        if tail is not None:
            # The leaf's page loads twice: onto the leaf and into the request's own page.
            # The walk lists host rows root to leaf, so the leaf's page is last.
            if len(host_indices) < self.page_size or not (
                self.tree_core.is_full_device_evicted(node_id)
            ):
                self.dec_lock_ref(node_id, ancestor_lock_params)
                self.dec_host_lock_ref(node_id, host_anchor_params)
                self._prompt_tail.note_event("load_failed", tail.base_len)
                return False
            host_indices = torch.cat([host_indices, host_indices[-self.page_size :]])
        kv_tokens = len(host_indices)
        sidecar_xfers = self._build_sidecar_transfers(
            CacheTransferPhase.LOAD_BACK, kv_xfer, comp_xfers
        )

        # Skip if there is nothing to load, or if the Full-KV transfer is too
        # small / exceeds memory quota. Aux transfers should still run even
        # when the Full-KV load is skipped by thresholding. max(1, ...): an
        # entirely empty spec (e.g. foreign-pin rejection) must never report
        # success, even at load_back_threshold <= 0.
        if (kv_tokens < max(1, self.load_back_threshold) and not comp_xfers) or (
            mem_quota is not None and kv_tokens + result.delta > mem_quota
        ):
            # An empty spec: the node is held by another load-back (or pinned).
            empty = kv_tokens == 0 and not comp_xfers
            self._count_mamba_load_back_refusal(req, "held" if empty else "quota")
            self.dec_lock_ref(node_id, ancestor_lock_params)
            self.dec_host_lock_ref(node_id, host_anchor_params)
            return False

        c128_allocator = getattr(
            self.token_to_kv_pool_allocator, "c128_attn_allocator", None
        )
        if c128_allocator is not None:
            c128_num_pages = _c128_transfer_num_pages(
                comp_xfers.get(ComponentType.C128, ()),
                c128_allocator.page_size,
            )
            if not self.token_to_kv_pool_allocator.ensure_c128_capacity(
                self, c128_num_pages
            ):
                self._count_mamba_load_back_refusal(req, "capacity")
                self.dec_lock_ref(node_id, ancestor_lock_params)
                self.dec_host_lock_ref(node_id, host_anchor_params)
                return False

        avail = self._component_available_size(ComponentType.FULL)
        if avail < kv_tokens:
            needed = kv_tokens - avail
            self.evict_for_alloc(EvictParams(num_tokens=needed))
            if self._component_available_size(ComponentType.FULL) < kv_tokens:
                self._count_mamba_load_back_refusal(req, "capacity")
                self.dec_lock_ref(node_id, ancestor_lock_params)
                self.dec_host_lock_ref(node_id, host_anchor_params)
                return False

        # Load H→D
        aux_xfers = [x for xfers in comp_xfers.values() for x in xfers]
        aux_xfers.extend(sidecar_xfers)
        device_indices = self.cache_controller.load(
            host_indices=host_indices,
            node_id=node_id,
            extra_pools=aux_xfers or None,
        )

        self.dec_lock_ref(node_id, ancestor_lock_params)
        if device_indices is None:
            self._count_mamba_load_back_refusal(req, "alloc")
            self.dec_host_lock_ref(node_id, host_anchor_params)
            return False
        if self._demote_copied_nodes and comp_xfers.get(ComponentType.MAMBA):
            if node_id in self._demote_copied_nodes:
                self._demote_copied_nodes.discard(node_id)
                self.mamba_retention_counts["demote_copy_restores"] += 1
        if tail is not None:
            tail.page = device_indices[-self.page_size :]
            device_indices = device_indices[: -self.page_size]

        # Commit the loaded KV back onto the node + apply its emitted actions.
        self._apply_cache_actions(
            self.tree_core.commit_load_back(
                node_id, device_indices, kv_xfer, comp_xfers
            )
        )
        if self._k31_state_fate is not None:
            self._k31_state_fate.on_load_back(node_id, comp_xfers)

        self.ongoing_load_back[node_id] = _OngoingLoadBack(
            node_id,
            self.inc_lock_ref(node_id).to_dec_params(),
            host_anchor_params,
        )

        return True

    def _build_sidecar_transfers(
        self,
        phase: CacheTransferPhase,
        kv_xfer: PoolTransfer,
        comp_xfers: dict[ComponentType, list[PoolTransfer]],
    ) -> list[PoolTransfer]:
        transfers: list[PoolTransfer] = []
        for spec in self.sidecar_pool_specs:
            if spec.indices_from_pool == PoolName.KV:
                indices_source = kv_xfer
            else:
                source_component = {
                    PoolName.SWA: ComponentType.SWA,
                    PoolName.MAMBA: ComponentType.MAMBA,
                }.get(spec.indices_from_pool)
                if source_component is None:
                    raise AssertionError(
                        f"Unsupported sidecar indices source pool "
                        f"{spec.indices_from_pool}."
                    )
                matching_sources = comp_xfers.get(source_component, ())
                if not matching_sources:
                    continue
                indices_source = matching_sources[0]
                if indices_source.name != spec.indices_from_pool:
                    raise AssertionError(
                        f"Sidecar indices source pool {spec.indices_from_pool} "
                        f"resolved to {indices_source.name} during {phase}."
                    )

            indices = (
                indices_source.device_indices
                if phase == CacheTransferPhase.BACKUP_HOST
                else indices_source.host_indices
            )
            # Prefetch staging is allocated at hit time, so a prefetch sidecar
            # resolves its indices from its source then, whatever the source.
            deferred = phase == CacheTransferPhase.PREFETCH
            if (indices is None or len(indices) == 0) and not deferred:
                continue
            transfers.append(
                PoolTransfer(
                    name=spec.pool_name,
                    keys=indices_source.keys,
                    hit_policy=spec.hit_policy,
                    indices_from_pool=spec.indices_from_pool,
                )
            )
        return transfers

    def _storage_backup_is_covered(self, spec) -> bool:
        beliefs = self.storage_existence_cache
        if not beliefs.pool(PoolName.KV).covered(spec.hash_value):
            return False
        kv_xfer = PoolTransfer(
            name=PoolName.KV, host_indices=spec.host_value, keys=spec.hash_value
        )
        aux_xfers = [x for xfers in spec.comp_xfers.values() for x in xfers]
        aux_xfers.extend(
            self._build_sidecar_transfers(
                CacheTransferPhase.BACKUP_STORAGE, kv_xfer, spec.comp_xfers
            )
        )
        # KV coverage alone does not prove that a checkpoint or sidecar was written.
        return all(
            transfer.keys is not None
            and beliefs.pool(transfer.name).covered(transfer.keys)
            for transfer in aux_xfers
        )

    @rank_consensus
    def write_backup_storage(self, node_id: NodeId) -> Optional[int]:
        """Issue the node's host->storage backup; returns the operation id, or
        None when nothing was issued (no host copy or all pools covered)."""
        return self._write_backup_storage(node_id)

    def _write_backup_storage(
        self, node_id: NodeId, *, force: bool = False, ledger_reason: str = "write_behind"
    ) -> Optional[int]:
        if not self.enable_storage or self.cache_controller is None:
            return None
        if _k31_victim_l3_on():
            # The victim tier never writes at host admission: its walk writes what host
            # eviction is about to drop, off the scheduler thread.
            return None
        spec = self.tree_core.build_storage_backup_spec(
            node_id, self.hicache_storage_pass_prefix_keys
        )
        if spec is None:
            return None
        # A recompute after L2 eviction re-creates the node with backuped=False, so the
        # flag alone would re-write content L3 holds; stale positives heal on prefetch miss.
        if not force and self._storage_backup_is_covered(spec):
            return None

        kv_xfer = PoolTransfer(
            name=PoolName.KV,
            host_indices=spec.host_value,
            keys=spec.hash_value,
        )
        sidecar_xfers = self._build_sidecar_transfers(
            CacheTransferPhase.BACKUP_STORAGE, kv_xfer, spec.comp_xfers
        )
        aux_xfers = [x for xfers in spec.comp_xfers.values() for x in xfers]
        aux_xfers.extend(sidecar_xfers)

        lock_params = self.inc_host_lock_ref(node_id).to_dec_params()
        try:
            operation_id = self.cache_controller.write_storage(
                spec.host_value,
                spec.token_ids,
                spec.hash_value,
                spec.prefix_keys,
                extra_pools=aux_xfers or None,
                **(
                    {"ledger_reason": ledger_reason}
                    if force or self._l3_lifetime_ledger is not None
                    else {}
                ),
            )
        except Exception:
            self.dec_host_lock_ref(node_id, lock_params)
            raise
        self._l3_last_write_has_state = any(x.name == PoolName.MAMBA for x in aux_xfers)
        if self._l3_trace is not None:
            self._l3_trace_write(spec.hash_value, aux_xfers)
        self.ongoing_backup[operation_id] = (node_id, lock_params)
        if self._l3_lifetime_ledger is not None:
            self._l3_lifetime_ledger.emit(
                "storage_write_issue", reason=ledger_reason, node_id=node_id,
                op_id=operation_id, kv_keys=list(spec.hash_value),
                pools={x.name.value: list(x.keys or ()) for x in aux_xfers},
                depth=(
                    len(self.tree_core.get_prefix_hash_values(node_id))
                    + len(spec.hash_value)
                ) * self.page_size,
            )
        return operation_id

    def _write_behind_mamba_leaves(self) -> None:
        """A Mamba host eviction takes a host leaf whole (Full pages and state)
        without passing the Full walk below, so write the host leaves among the
        coldest Mamba host states ahead of it. Rank-replicated inputs, as there."""
        pool = self.cache_controller.mem_pool_host
        deficit = self._l3_mamba_leaf_reserve - pool.available_size(PoolName.MAMBA)
        if deficit <= 0:
            return
        stats = self._l3_tier_stats
        stats["wb_mamba_walks"] += 1
        inflight = set(self._write_behind_mamba_inflight.values())
        for node_id, num_tokens, _ in self.tree_core.peek_mamba_host_eviction_leaves(
            deficit
        ):
            if node_id in inflight:
                continue
            # None when all pools are covered already (or no host copy).
            operation_id = self.write_backup_storage(node_id)
            if operation_id is None:
                continue
            self._write_behind_mamba_inflight[operation_id] = node_id
            stats["wb_mamba_leaf_issued_tokens"] += num_tokens
            stats[f"wb_mamba_ops_{'state' if self._l3_last_write_has_state else 'nostate'}"] += 1

    def _maybe_rotate_beliefs(self) -> None:
        """Rotate the storage beliefs every half TTL, by PP0's clock agreed on all ranks
        (one small collective every 256 steps)."""
        now = time.monotonic()
        due = now - self._l3_beliefs_rotated_at >= self._l3_belief_ttl_s / 2
        if self.agree_on_all_ranks([self.pp_rank == 0 and due])[0]:
            self.storage_existence_cache.rotate()
            self._l3_beliefs_rotated_at = now
            self._l3_tier_stats["belief_rotations"] += 1

    def _write_ahead_device_tail(self) -> None:
        with pp_bubble_diag.sub("write_ahead_tail"):
            self._write_ahead_device_tail_impl()

    def _write_ahead_device_tail_impl(self) -> None:
        """Keep the device LRU tail backed on host so device eviction demotes
        without a D2H wait (SGLANG_HICACHE_DEVICE_WRITE_AHEAD).

        The tail is K x the decayed peak of per-step device evictions. Host
        eviction never reclaims its copies as duplicates; the unbacked ones are
        copied in one batch per step on a private stream behind the forward,
        locked until the rank-agreed ack commits them (_write_ahead_commit). A
        node enters the tail's hot end about K steps before eviction reaches it,
        so its copy has K steps to commit. Every input is rank-replicated: tree
        state, eviction counts and committed acks, never a local event query, so
        all ranks issue the same batch at the same step.
        """
        t0 = time.perf_counter() if pmicro_hoststats.ON else 0.0
        self._wa_step += 1
        self._wa_peak_evicted = max(
            self._wa_peak_evicted * 0.99, float(self._wa_evicted_tokens)
        )
        self._wa_evicted_tokens = 0
        target = int(
            min(
                max(
                    envs.SGLANG_HICACHE_DEVICE_WRITE_AHEAD_K.get()
                    * self._wa_peak_evicted,
                    envs.SGLANG_HICACHE_DEVICE_WRITE_AHEAD_MIN_TOKENS.get(),
                ),
                envs.SGLANG_HICACHE_DEVICE_WRITE_AHEAD_MAX_TOKENS.get(),
            )
        )
        tail = self.tree_core.peek_device_eviction_candidates(
            BASE_COMPONENT_TYPE, target
        )
        self.tree_core.set_write_ahead_spare([node_id for node_id, *_ in tail])
        if (
            len(self._wa_issue_steps)
            >= envs.SGLANG_HICACHE_DEVICE_WRITE_AHEAD_MAX_INFLIGHT.get()
        ):
            return
        cc = self.cache_controller
        # Writes queued by others keep their own ack queue and fence.
        cc.start_writing()
        budget = envs.SGLANG_HICACHE_DEVICE_WRITE_AHEAD_BATCH_MAX_TOKENS.get()
        batch = []
        for node_id, num_tokens, unbacked, pending in tail:
            if not unbacked or pending:
                continue
            if num_tokens > budget:
                break
            batch.append((node_id, num_tokens))
            budget -= num_tokens
        # One host eviction for the whole batch, not one per node.
        anchor_entry = cc.mem_pool_host.anchor_entry
        if batch and (
            anchor_entry.host_pool.shared_allocation_domain is None
            or anchor_entry.host_evict_fn is None
        ):
            needed = sum(n for _, n in batch) - cc.mem_pool_host.available_size()
            if needed > 0:
                self.evict_host(needed)
        issued = 0
        for node_id, num_tokens in batch:
            device_value, comp_xfers = self.tree_core.build_backup_spec(node_id)
            sidecar_xfers = self._build_backup_sidecar(device_value, comp_xfers)
            host_indices = self._execute_kv_backup(
                node_id, device_value, comp_xfers, sidecar_xfers
            )
            if host_indices is None:
                break
            self.tree_core.commit_backup(node_id, host_indices, comp_xfers)
            if self.branch_head_fate is not None:
                self.branch_head_fate.on_backup(comp_xfers)
            lock_params = self.inc_lock_ref(node_id).to_dec_params()
            publish_node_ids = self.tree_core.mark_write_through_pending(
                self._backup_publish_node_ids(node_id, comp_xfers), ack_id=node_id
            )
            self.ongoing_write_ahead[node_id] = _OngoingWriteThrough(
                node_id, lock_params, publish_node_ids
            )
            issued += num_tokens
        if issued:
            cc.start_writing(
                ack_queue=cc.ack_write_ahead_queue, stream=self._write_ahead_stream()
            )
            self._wa_issue_steps.append(self._wa_step)
        if pmicro_hoststats.ON:
            pmicro_hoststats.OPS["write_ahead"].add(time.perf_counter() - t0, issued)

    def _write_ahead_stream(self) -> torch.Stream:
        """A private D2H stream: an eviction's fallback copy never queues behind
        a write-ahead batch on the shared one."""
        if self._write_ahead_stream_ is None:
            engine = self.cache_controller.l2_transfer_engine
            if is_cuda() or is_hip():
                from sglang.srt.managers.utils import allocate_distinct_stream

                avoid = [
                    device_module.current_stream(),
                    engine.device_to_host_stream,
                    engine.host_to_device_stream,
                    engine.index_stream,
                ]
                if self.cache_controller.write_fence_stream is not None:
                    avoid.append(self.cache_controller.write_fence_stream)
                self._write_ahead_stream_ = allocate_distinct_stream(
                    device_module, avoid
                )
            else:
                self._write_ahead_stream_ = device_module.Stream()
        return self._write_ahead_stream_

    def _write_ahead_publish_count(self) -> int:
        """PP0's ready write-ahead acks issued at least ACK_LAG walks ago: later
        PP stages issued the same batch at the same walk, so their own copies
        have had as long to land before they commit this count."""
        lag = envs.SGLANG_HICACHE_DEVICE_WRITE_AHEAD_ACK_LAG.get()
        count = 0
        for ack, step in zip(
            self.cache_controller.ack_write_ahead_queue, self._wa_issue_steps
        ):
            if step > self._wa_step - lag or not ack.finish_event.query():
                break
            count += 1
        return count

    def _write_ahead_commit(self, finish_count: int) -> None:
        """Commit the first finish_count write-ahead batches (rank-agreed, FIFO):
        their nodes become backed host duplicates and unlock for eviction."""
        t0 = time.perf_counter() if pmicro_hoststats.ON and finish_count else None
        cc = self.cache_controller
        while finish_count > 0:
            ack = cc.ack_write_ahead_queue.pop(0)
            self._wa_issue_steps.popleft()
            with pp_bubble_diag.wait("ack_sync.write_ahead"):
                ack.finish_event.synchronize()
            for ack_id in ack.node_ids:
                self._finish_write_through_ack(ack_id, self.ongoing_write_ahead)
            self._log_write_ack_metrics(ack)
            finish_count -= 1
        if t0 is not None:
            pmicro_hoststats.OPS["write_ahead_commit"].add(time.perf_counter() - t0)

    def _write_behind_host_tail(self) -> None:
        """Keep the reserve at the LRU host tail either free or already in
        storage, so drive_host_eviction only drops pages storage holds. Every
        input (pool state, tree, beliefs, in-flight set) is rank-replicated."""
        self._write_behind_step += 1
        if self._l3_belief_ttl_s > 0 and self._write_behind_step % 256 == 0:
            self._maybe_rotate_beliefs()
        if self._write_behind_step % self._l3_wb_walk_every:
            return
        walk_start = time.perf_counter()
        if self._l3_mamba_leaf_reserve:
            self._write_behind_mamba_leaves()
        pool = self.cache_controller.mem_pool_host
        target = int(self._l3_evict_write_reserve_fraction * pool.size)
        covered = (
            pool.available_size()
            + sum(self._write_behind_inflight.values())
            + self._write_behind_clean_tokens
        )
        deficit = target - covered
        # Refill in quarter-reserve quanta: the candidate walk heapifies every
        # host leaf, so running it per freed page would eat the scheduler thread.
        if deficit < max(1, target // 4):
            self._l3_tier_stats["wb_walk_us"] += int((time.perf_counter() - walk_start) * 1e6)
            return
        stats = self._l3_tier_stats
        stats["wb_walks"] += 1
        # write_backup_storage repeats this check for its write-through callers;
        # doing it here first lets clean tail tokens count toward the reserve.
        beliefs = self.storage_existence_cache
        clean = 0
        for (
            node_id,
            num_tokens,
            hash_value,
        ) in self.tree_core.peek_host_eviction_candidates(
            BASE_COMPONENT_TYPE, target - pool.available_size()
        ):
            if hash_value and beliefs.pool(PoolName.KV).covered(hash_value):
                spec = self.tree_core.build_storage_backup_spec(
                    node_id, self.hicache_storage_pass_prefix_keys
                )
                if spec is not None and self._storage_backup_is_covered(spec):
                    clean += num_tokens
                    continue
            operation_id = self.write_backup_storage(node_id)
            if operation_id is None:
                # No host copy to write from; the page leaves L2 without an L3 copy.
                stats["wb_unbacked_tokens"] += num_tokens
                continue
            self._write_behind_inflight[operation_id] = num_tokens
            stats["wb_issued_tokens"] += num_tokens
            kind = "state" if self._l3_last_write_has_state else "nostate"
            stats[f"wb_full_ops_{kind}"] += 1
            stats[f"wb_full_tokens_{kind}"] += num_tokens
        self._write_behind_clean_tokens = clean
        stats["wb_clean_tokens"] += clean
        stats["wb_walk_us"] += int((time.perf_counter() - walk_start) * 1e6)

    def is_backuped(self, node_id: NodeId) -> bool:
        return self.tree_core.is_backuped(node_id)

    def is_root(self, node_id: NodeId) -> bool:
        return self.tree_core.is_root(node_id)

    def get_last_hash_value(self, node_id: NodeId) -> Optional[str]:
        return self.tree_core.get_last_hash_value(node_id)

    def get_prefix_hash_values(self, node_id: NodeId) -> list[str]:
        return self.tree_core.get_prefix_hash_values(node_id)

    def rotation_base_of(self, node_id: Optional[NodeId]) -> Optional[int]:
        if node_id is None:
            return None
        return self.tree_core.rotation_base_of(node_id)

    def mamba_storage_match_length(
        self, token_ids, extra_key=None, cache_salt=None
    ) -> int:
        """Usable joint prefix, including device KV behind a host-only state.

        Such KV is exposed to the request only after the existing H2D state
        load; prefix_len + host_hit_length intentionally undercounts it before
        admission and is therefore not the saved-token baseline for another L3 read.
        """
        return self.tree_core.peek_prefix_len(
            RadixKey(
                array("q", token_ids),
                extra_key=extra_key,
                cache_salt=cache_salt,
                is_bigram=self.tree_core.is_eagle,
            )
        )

    def prefetch_mamba_state_within_tree(
        self,
        request: CacheRequestHandle,
        token_ids: list[int],
        matched_tokens: int,
        full_tokens: int,
        full_node_id: Optional[NodeId],
        matched_node_id: Optional[NodeId],
        on_complete: Callable[[], None],
        extra_key: Optional[str] = None,
        cache_salt: Optional[str] = None,
    ) -> bool:
        """Queue state-only recovery before the normal v4 suffix prefetch.

        Enqueue even a local miss: worker collectives must see identical request
        order while PP intake is still relaying requests to later stages.
        """
        if (
            not envs.SGLANG_HICACHE_L3_READ_WITHIN_TREE_KV.get()
            or not self.enable_storage
            or self.host_memory_mode == "buffer_only"
            or not self.supports_mamba()
        ):
            return False
        pending = getattr(self, "_mamba_state_restores", None)
        if pending is None:
            pending = self._mamba_state_restores = {}
        if request in pending:
            return True
        key = RadixKey(
            array("q", token_ids),
            extra_key=extra_key,
            cache_salt=cache_salt,
            is_bigram=self.tree_core.is_eagle,
        ).page_aligned(self.page_size)
        operation = MambaStateRestoreOperation(
            request,
            key,
            matched_tokens,
            full_tokens,
            None,
            self.prefetch_threshold
            if envs.SGLANG_HICACHE_L3_SAVED_TOKEN_THRESHOLD.get()
            else 1,
        )
        operation.on_complete = on_complete
        # Pin both the Full endpoint and the previously usable state. An
        # intermediate state may otherwise be tombstoned during slot allocation.
        if full_node_id is not None and full_tokens > matched_tokens:
            for node_id in dict.fromkeys((full_node_id, matched_node_id)):
                if node_id is None:
                    continue
                device = self.inc_lock_ref(node_id).to_dec_params()
                host = self.inc_host_lock_ref(node_id).to_dec_params()
                operation.restore_locks.append((node_id, device, host))
            operation.state_host_indices = self.components[
                ComponentType.MAMBA
            ].alloc_prefetch_staging(1)
        stats = self._prefetch_outcome_stats
        stats["within_tree_queries"] = stats.get("within_tree_queries", 0) + 1
        if operation.restore_locks and operation.state_host_indices is None:
            stats["within_tree_alloc_failed"] = (
                stats.get("within_tree_alloc_failed", 0) + 1
            )
        pending[request] = operation
        self.cache_controller.prefetch_queue.put(operation)
        return True

    def _cancel_mamba_state_restore(self, request: CacheRequestHandle) -> None:
        operation = getattr(self, "_mamba_state_restores", {}).get(request)
        if operation is not None:
            # The worker owns the destination until its result reaches the
            # scheduler. Never free a slot while a remote get may write to it.
            operation.cancelled = True
            operation.on_complete = None

    def _finish_mamba_state_restore(self, operation) -> None:
        pending = getattr(self, "_mamba_state_restores", {})
        pending.pop(operation.handle, None)
        indices = operation.state_host_indices
        attached = False
        try:
            if not operation.cancelled and operation.state_end_tokens:
                node_id, actions = self.tree_core.prepare_mamba_host_restore(
                    operation.token_ids, operation.state_end_tokens
                )
                self._apply_cache_actions(actions)
                if node_id is not None:
                    attached = self.tree_core.commit_mamba_host_restore(
                        node_id, indices
                    )
            stats = self._prefetch_outcome_stats
            if attached:
                stats["within_tree_hits"] = stats.get("within_tree_hits", 0) + 1
                stats["within_tree_saved_tokens"] = (
                    stats.get("within_tree_saved_tokens", 0)
                    + operation.state_saved_tokens
                )
            elif operation.state_outcome in ("threshold_rejected", "transfer_failed"):
                name = "within_tree_" + operation.state_outcome
                stats[name] = stats.get(name, 0) + 1
            ledger = getattr(self, "_l3_lifetime_ledger", None)
            if ledger is not None:
                end = operation.state_end_tokens
                hashes = operation.state_hashes
                ledger.emit(
                    "state_lookup",
                    wall_ns=operation.query_wall_ns or time.time_ns(),
                    rid=operation.request_id,
                    matched_tokens=operation.matched_tokens,
                    tree_kv_tokens=operation.full_tokens,
                    checkpoint_tokens=end,
                    checkpoint_key=hashes[end // self.page_size - 1] if end else None,
                    request_end_key=hashes[-1] if hashes else None,
                    local_state_keys=[
                        key
                        for key, hit in zip(hashes, operation.state_exists)
                        if hit
                    ],
                    outcome=operation.state_outcome,
                    attached=attached,
                    cancelled=operation.cancelled,
                    saved_tokens=operation.state_saved_tokens if attached else 0,
                    loaded_kv_tokens=0,
                )
        finally:
            if indices is not None and not attached:
                self.components[ComponentType.MAMBA].free_host_values([indices])
            operation.state_host_indices = None
            for node_id, device, host in reversed(operation.restore_locks):
                self.dec_host_lock_ref(node_id, host)
                self.dec_lock_ref(node_id, device)
            operation.restore_locks.clear()
        # State-only reads do not credit Full KV storage tokens. Rematch on the
        # scheduler, then let the unchanged v4 path fetch beyond the tree's KV.
        if operation.on_complete is not None:
            operation.on_complete()

    def query_storage_hit_length(
        self,
        last_host_node_id: NodeId,
        new_input_tokens: list[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[list[str]] = None,
        extra_key: Optional[str] = None,
        cache_salt: Optional[str] = None,
    ) -> int:
        """Probe L3 with the request namespace."""
        if (
            not self.enable_storage
            or self.cache_controller is None
            or (
                not _K31_L3_PREFETCH_NOCAP
                and self.cache_controller.prefetch_rate_limited()
            )
        ):
            return 0

        prefetch_key = RadixKey(
            new_input_tokens,
            extra_key=extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=cache_salt,
        ).page_aligned(self.page_size)
        if len(prefetch_key) < self.prefetch_threshold:
            return 0

        operation = PrefetchOperation(
            CacheRequestHandle("__storage_hit_query__", 0),
            prefetch_key,
            last_hash,
            prefix_keys,
        )
        _, storage_hit_count = self.cache_controller._storage_hit_query(operation)
        storage_hit_count_tensor = torch.tensor(storage_hit_count, dtype=torch.int)
        self._all_reduce_attn_groups(
            storage_hit_count_tensor, torch.distributed.ReduceOp.MIN
        )
        storage_hit_count = storage_hit_count_tensor.item()
        storage_hit_count -= storage_hit_count % self.page_size
        return storage_hit_count

    def _k31_l3_gate_decide(self, prefetch_key, last_hash: Optional[str]) -> bool:
        """The deciding rank's verdict for an arrival lookup: True when its own L3 can hold
        neither the first page nor a queued write of it (the lookup's agreed hit is then 0);
        False when it can, or when that cannot be told (the lookup is issued as without the gate)."""
        backend = getattr(self.cache_controller, "storage_backend", None)
        peek = getattr(backend, "k31_lookup_gate_peek", None)
        held = None
        if peek is not None and len(prefetch_key) >= self.page_size:
            try:
                with pp_bubble_diag.admit_sub_in_phase("l3_gate_peek"):
                    held = peek(
                        _k31_first_page_key(prefetch_key, last_hash, self.page_size)
                    )
            except Exception:  # noqa: BLE001  (unknown: issue the lookup)
                if not getattr(self, "_k31_l3_gate_err_logged", False):
                    self._k31_l3_gate_err_logged = True
                    logger.exception("K31 victim-L3 lookup gate: peek failed; issuing lookups")
        if held is None:
            stats = self._prefetch_outcome_stats
            stats["gate_unknown"] = stats.get("gate_unknown", 0) + 1
            return False
        return not held

    @rank_consensus(same_params=["request.rid", "len(new_input_tokens)"])
    def prefetch_from_storage(
        self,
        request: CacheRequestHandle,
        last_host_node_id: NodeId,
        new_input_tokens: list[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[list[str]] = None,
        matched_prefix_tokens: Optional[list[int]] = None,
        extra_key: Optional[str] = None,
        cache_salt: Optional[str] = None,
        storage_hit_end: Optional[int] = None,
        tree_kv_tokens: int = 0,
        saved_from: Optional[int] = None,
        l3_gate: Optional[K31L3LookupGate] = None,
    ) -> Optional[bool]:
        """tree_kv_tokens: stateless tree KV between the deepest state and this anchor; a
        hit resumes the request through it, so it counts toward the threshold.
        saved_from (victim-L3 rev13): the prefix the request reuses without this lookup (its
        state-usable tree match). The lookup then asks for the deepest resumable point (no
        length threshold) and carries its saved base (storage_start - saved_from).
        l3_gate (SGLANG_K31_VICTIM_L3_LOOKUP_GATE): an arrival lookup's first-page verdict;
        "absent" declines the lookup with no queue entry and no collective."""
        if not self.enable_storage or self.cache_controller is None:
            return

        req_id = request.rid
        self.storage_prefetch_retries.cancel(req_id)
        wait = self._storage_prefetch_wait.get(request)
        if wait is not None and wait.expired:
            if saved_from is not None:
                self._k31_l3_note(req_id, cls="wait_expired")
            return
        submission = self.cache_controller.get_prefetch_submission(req_id)
        if submission is not None:
            return submission.decision

        buffer_mode = self.host_memory_mode == "buffer_only"
        if request in self.ongoing_prefetch or (
            self.buffer_pipeline is not None
            and self.buffer_pipeline.has_staged(request)
        ):
            if saved_from is not None:
                self._k31_l3_note(req_id, cls="in_flight")
            return
        # Prefix-covered writes justify extending a known hit to the left,
        # never beyond its confirmed right endpoint (including the SWA window).
        storage_start = len(matched_prefix_tokens or [])
        boundary_tokens = int(self.tree_core.is_eagle)
        assume_stored = (
            storage_hit_end is not None
            and storage_start
            < storage_hit_end
            <= storage_start + len(new_input_tokens) - boundary_tokens
        )
        if assume_stored:
            new_input_tokens = new_input_tokens[
                : storage_hit_end - storage_start + boundary_tokens
            ]
        # Key the span by the request's namespace, not the anchor's (a root
        # anchor has none): a span published under the wrong namespace gets
        # re-owned by the request's own insert (double free).
        anchor_extra_key, anchor_cache_salt = self.tree_core.prefetch_anchor_info(
            last_host_node_id
        )
        assert (anchor_extra_key is None or anchor_extra_key == extra_key) and (
            anchor_cache_salt is None or anchor_cache_salt == cache_salt
        ), (
            f"prefetch anchor namespace {(anchor_extra_key, anchor_cache_salt)} "
            f"!= request namespace {(extra_key, cache_salt)}"
        )
        prefetch_key = RadixKey(
            new_input_tokens,
            extra_key=extra_key,
            is_bigram=self.tree_core.is_eagle,
            cache_salt=cache_salt,
        ).page_aligned(self.page_size)
        assume_stored = (
            assume_stored and storage_start + len(prefetch_key) == storage_hit_end
        )
        prefetch_length = len(prefetch_key)
        stats = self._prefetch_outcome_stats
        if prefetch_length > 0:
            stats["attempts"] += 1
        saved_base = None if saved_from is None else max(0, storage_start - saved_from)
        resumable = saved_base is not None and self.k31_l3_load_resumable()
        # Loading the deepest resumable point: any span is looked up (no length threshold).
        threshold = 1 if resumable else self.prefetch_threshold
        if prefetch_length + tree_kv_tokens < threshold:
            if prefetch_length > 0:
                stats["declined_too_short"] += 1
            if saved_base is not None:
                if prefetch_length > 0:
                    self._k31_l3_gate_count("l3_declined_issue")  # the control arm only
                self._k31_l3_note(
                    req_id, cls="short", load=prefetch_length,
                    saved=prefetch_length + saved_base,
                )
            # No lookup was issued, so no retry is armed: polling here would
            # spend the re-issue budget the admission-time device-hit-loss
            # re-query needs once the device match evicts while queued.
            return
        if l3_gate is not None and not assume_stored:
            if l3_gate.decide:
                l3_gate.absent = self._k31_l3_gate_decide(prefetch_key, last_hash)
            if l3_gate.absent:
                stats["declined_l3_absent"] = stats.get("declined_l3_absent", 0) + 1
                if _K31_L3_STATE_REQUERY and saved_base:
                    self.k31_l3_requery_count("gate_absent_kv_over_state")
                    self.k31_l3_requery_count("gate_absent_kv_over_state_tokens", saved_base)
                if saved_base is not None:
                    self._k31_l3_note(
                        req_id, cls="gate_absent", load=prefetch_length, saved=saved_base
                    )
                # As a declined short span: no lookup, so no retry is armed.
                return
        if resumable and prefetch_length < self.prefetch_threshold:
            self._k31_l3_gate_count("l3_short_issued")  # issued only without the threshold
        if (
            not buffer_mode
            and not _K31_L3_PREFETCH_NOCAP
            and self.cache_controller.prefetch_rate_limited()
        ):
            stats["declined_rate_limited"] += 1
            if saved_base is not None:
                self._k31_l3_note(req_id, cls="rate_limited")
            # Paced: the limiter clears as transfers finish, not on the next pass.
            self.storage_prefetch_retries.poll_miss(req_id, storage_hit_end)
            return

        # Buffer mode holds no tree state during the fetch: buffers are
        # operation-owned, so the anchor needs no pin.
        anchor_lock_params = (
            None
            if buffer_mode
            else self.inc_host_lock_ref(last_host_node_id).to_dec_params()
        )
        comp_xfers: dict[ComponentType, list[PoolTransfer]] = {}
        for ct in self.tree_components:
            if ct == BASE_COMPONENT_TYPE:
                continue
            # Size the component's staging now; it is allocated at hit time,
            # next to the KV staging, so the query holds no host memory.
            prep = self.components[ct].prepare_prefetch(
                last_host_node_id, prefetch_tokens=len(prefetch_key)
            )
            if prep.staging_tokens == 0:
                continue
            transfers = self.tree_core.build_hicache_transfers(
                ct,
                last_host_node_id,
                CacheTransferPhase.PREFETCH,
                token_ids=prefetch_key.token_ids,
                prefetch_tokens=len(prefetch_key),
                staging_tokens=prep.staging_tokens,
                last_hash=last_hash,
            )
            if transfers:
                comp_xfers[ct] = transfers
        if buffer_mode and ComponentType.FULL in self.tree_components:
            transfers = self.components[ComponentType.FULL].build_hicache_transfers(
                None,
                CacheTransferPhase.PREFETCH,
                prefix_key=RadixKey(
                    array("q", matched_prefix_tokens or ()),
                    extra_key=extra_key,
                    is_bigram=self.tree_core.is_eagle,
                    cache_salt=cache_salt,
                ),
            )
            if transfers:
                comp_xfers[ComponentType.FULL] = transfers
        kv_xfer = PoolTransfer(name=PoolName.KV, host_indices=None)
        sidecar_xfers = self._build_sidecar_transfers(
            CacheTransferPhase.PREFETCH, kv_xfer, comp_xfers
        )

        aux_xfers = [x for xfers in comp_xfers.values() for x in xfers]
        aux_xfers.extend(sidecar_xfers)
        read_metadata = {}
        if saved_base is not None:
            read_metadata["storage_read_metadata"] = {
                "saved_base_tokens": saved_base,
                "load_resumable": resumable,
                "lookup_verdict": {},
            }
            self._k31_l3_note(req_id, cls="issued", load=prefetch_length)
        submission = self.cache_controller.submit_prefetch(
            request,
            prefetch_key,
            last_hash,
            prefix_keys,
            matched_prefix_tokens,
            aux_xfers or None,
            assume_stored=assume_stored,
            **read_metadata,
        )
        operation = submission.operation
        if operation is None:
            assert submission.decision is not None
            self.cache_controller.append_host_mem_release(extra_pools=aux_xfers or None)
            return submission.decision

        stats["issued"] += 1
        if l3_gate is not None and l3_gate.absent is False:
            operation.k31_gate_issued = True  # every stage: PP0's relayed "present"
            stats["gate_issued"] = stats.get("gate_issued", 0) + 1
        if operation.assume_stored:
            stats["issued_assumed_stored"] += 1
        if tree_kv_tokens:
            stats["issued_past_tree_kv"] += 1
        operation.stats_tree_kv_tokens = tree_kv_tokens
        # Keep the requested span stable for the wait budget and miss accounting;
        # the hit hash chain can shrink as device coverage changes.
        operation.stats_requested_tokens = prefetch_length
        operation.storage_start = storage_start
        if submission.decision is not None:
            return submission.decision

        self.ongoing_prefetch[request] = _OngoingPrefetch(
            last_host_node_id,
            prefetch_key,
            None,
            operation,
            anchor_lock_params,
            comp_xfers,
        )
        if buffer_mode:
            # The query reads no tree state; pinning across it would hold the
            # anchor cap for a storage round trip, so the pin waits for IO commit.
            self.buffer_pipeline.set_prefix_ctx(
                request,
                matched_prefix_tokens,
                extra_key=extra_key,
                cache_salt=cache_salt,
            )
        else:
            # Cache mode reserves the requested span up front; buffer mode
            # grants occupancy later at hit-alloc time, sized to the hit.
            self.cache_controller.prefetch_tokens_occupied += len(prefetch_key)

    def _start_storage_prefetch_wait(self, operation: PrefetchOperation) -> None:
        if (
            self.prefetch_stop_policy == "timeout"
            and operation.handle not in self._storage_prefetch_wait
        ):
            # Start at the first blocked admission poll; refetches keep this budget.
            pages = operation.stats_requested_tokens // self.page_size
            wait = _StoragePrefetchWait(
                timeout_s=self.prefetch_timeout_base
                + pages * self.prefetch_timeout_per_page,
            )
            wait.timer.observe(ready=False)
            self._storage_prefetch_wait[operation.handle] = wait

    def _prefetch_deadline_expired(self, operation: PrefetchOperation) -> bool:
        if operation.host_indices is not None and (
            operation.completed_tokens >= len(operation.hash_value) * self.page_size
        ):
            # KV landed: cutting the pending sidecar read would salvage nothing.
            return False
        wait = self._storage_prefetch_wait.get(operation.handle)
        return wait is not None and (
            wait.expired
            or (wait.timer.running and wait.timer.elapsed() > wait.timeout_s)
        )

    def _hold_inflight_hybrid_prefetch(self, operation: PrefetchOperation) -> bool:
        """SGLANG_HICACHE_L3_INFLIGHT_ADMISSION_WAITS: under best_effort, a read that is
        all-or-nothing (it carries a Mamba / SWA transfer) and already has its host
        staging (IO in flight) gets that many admission polls to finish; cutting it at
        the first poll discards the whole read. Rank-replicated: the staging is allocated
        and the completion committed in the synced drains, and admission polls run in
        lockstep. The cut after the last poll is a policy deadline, not absent data."""
        waits = getattr(self, "_inflight_admission_waits", 0)
        if (
            not waits
            or self.prefetch_stop_policy != "best_effort"
            or operation.host_indices is None
            or not any(
                t.indices_from_pool != PoolName.KV for t in operation.pool_transfers or ()
            )
        ):
            return False
        held = getattr(operation, "admission_waits", 0)
        if held >= waits:
            self._mark_prefetch_deadline_expired(operation)
            return False
        operation.admission_waits = held + 1
        stats = self._prefetch_outcome_stats
        stats["inflight_admission_waits"] = stats.get("inflight_admission_waits", 0) + 1
        if held == 0:
            stats["inflight_admission_held"] = stats.get("inflight_admission_held", 0) + 1
        return True

    def _mark_prefetch_deadline_expired(self, operation: PrefetchOperation) -> None:
        operation.deadline_expired = True
        self.storage_prefetch_retries.cancel(operation.handle.rid)
        # Only a rank-agreed verdict can suppress retries, including on peers
        # that have not reached their conditional admission poll yet.
        self._storage_prefetch_wait.setdefault(
            operation.handle, _StoragePrefetchWait()
        ).expired = True

    @rank_consensus(same_results=True)
    def _can_terminate_prefetch(self, operation: PrefetchOperation) -> bool:
        if self.prefetch_stop_policy == "best_effort":
            return True
        if self.prefetch_stop_policy == "wait_complete":
            # Completion is committed by the ACK drain (sync-thread MIN-reduced
            # progress, rank-min queue drain); a vote here only adds collectives.
            return False
        if self.prefetch_stop_policy == "timeout":
            # Wall clocks differ across ranks: PP0 decides, TP takes MAX (any
            # rank timed out) and _all_reduce broadcasts the verdict along PP.
            should_terminate = False
            if self.pp_rank == 0:
                should_terminate = self._prefetch_deadline_expired(operation)
            should_terminate_tensor = torch.tensor(
                int(should_terminate), dtype=torch.int, device="cpu"
            )
            self._all_reduce(should_terminate_tensor, torch.distributed.ReduceOp.MAX)
            return should_terminate_tensor.item() == 1
        return True

    def has_ongoing_prefetch(self, handle: CacheRequestHandle) -> bool:
        return handle in self.ongoing_prefetch

    def bind_prefetch_ticket(self, req_id: str, decision: bool = True) -> None:
        # PP0 also records misses/skips; only hits travel with the request relay.
        with self.cache_controller.pp_prefetch_state_lock:
            self.cache_controller.pp_prefetch_decisions[req_id] = (
                PPPrefetchDecision.TICKETED if decision else PPPrefetchDecision.SKIPPED
            )

    def _check_pp_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        req_id = request.rid
        ready = self.pp_rank == 0 and self.cache_controller.is_pp_prefetch_ready(req_id)
        ready_tensor = torch.tensor(int(ready), dtype=torch.int, device="cpu")
        self._all_reduce(ready_tensor, torch.distributed.ReduceOp.MAX)
        if ready_tensor.item() == 0:
            return False

        state = self.cache_controller.take_ready_pp_prefetch(req_id)
        if state is None:
            raise RuntimeError(
                f"PP prefetch became ready before local state existed: {req_id}"
            )

        operation = state.operation
        if operation.host_indices is None or operation.completed_tokens == 0:
            self.prefetch_loaded_tokens_by_reqid[request] = 0
            return True

        ticket = state.ticket
        prefetch_key = ticket.prefetch_key
        self.ongoing_prefetch[request] = _OngoingPrefetch(
            self.root_node_handle(prefetch_key.extra_key),
            prefetch_key,
            operation.host_indices,
            operation,
            None,
            {
                BASE_COMPONENT_TYPE: [
                    transfer
                    for transfer in operation.pool_transfers or []
                    if transfer.indices_from_pool is None
                ]
            },
        )
        self.buffer_pipeline.set_prefix_ctx(
            request,
            ticket.matched_prefix_tokens,
            extra_key=prefetch_key.extra_key,
            cache_salt=prefetch_key.cache_salt,
        )
        self.buffer_pipeline.try_lock_anchor(request, operation.completed_tokens)
        self.cache_controller.append_host_mem_release(
            operation.host_indices[operation.completed_tokens :]
        )
        self._handle_prefetch_result(operation)
        return True

    def waiting_storage_span(
        self, request: CacheRequestHandle
    ) -> Optional[tuple[int, int]]:
        if self.buffer_pipeline is None:
            return None
        info = self.ongoing_prefetch.get(request)
        if info is not None:
            if info.host_indices is None:
                return None
            # Scheduler-accepted logical span; worker progress can count pool rows.
            op = info.operation
            return op.storage_start, op.storage_start + op.storage_hit_count
        staged = self.buffer_pipeline.staged_prefetches.get(request)
        if staged is not None:
            return staged.matched_len, staged.matched_len + staged.num_tokens
        return None

    def prefetch_skip_reason(self, request: CacheRequestHandle) -> str:
        """Why check_prefetch_progress just returned False (diagnostics only)."""
        if request in getattr(self, "_mamba_state_restores", {}):
            return "kda_restore_pending"
        if (
            self.cache_controller is not None
            and self.cache_controller.pp_prefetch_decisions.get(request.rid)
            is PPPrefetchDecision.TICKETED
        ):
            return "ticket_not_ready"
        if request in self.ongoing_prefetch:
            return "prefetch_running"
        return "other"

    @rank_consensus(same_params=True, same_results=True)
    def check_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        if request in getattr(self, "_mamba_state_restores", {}):
            return False
        if (
            self.cache_controller is not None
            and self.cache_controller.pp_prefetch_decisions.get(request.rid)
            is PPPrefetchDecision.TICKETED
        ):
            return self._check_pp_prefetch_progress(request)

        if request not in self.ongoing_prefetch:
            return True

        operation = self.ongoing_prefetch[request].operation

        if self._k31_l3_hold_for_read(operation) or self._hold_inflight_hybrid_prefetch(
            operation
        ):
            return False
        if not operation.is_terminated():
            if not self._can_terminate_prefetch(operation):
                self._start_storage_prefetch_wait(operation)
                return False
            if self.prefetch_stop_policy == "timeout":
                self._mark_prefetch_deadline_expired(operation)

        self.cache_controller.terminate_prefetch(operation)
        if getattr(operation, "storage_read_metadata", None) is not None:
            self._k31_l3_count_unfinished(operation)
        if operation.host_indices is None:
            self._k31_l3_note(
                request.rid,
                cls="terminated" if not operation.deadline_expired else "deadline",
                why="before_read",
            )
            if operation.deadline_expired:
                self._finish_storage_prefetch(request, 0, reason="deadline")
            else:
                self.storage_prefetch_retries.poll_miss(request.rid)
            self.revoke_pending_prefetch(request)
        else:
            self._handle_prefetch_result(operation)
        return True

    def _handle_prefetch_result(self, operation: PrefetchOperation) -> None:
        # This function **owns**:
        # - host_indices[0 : completed_tokens]
        # - sidecar pool hits if operation.pool_transfers_done is true
        #
        # That is, when this function returns the host memory referenced must be inserted
        # into the radix tree or released to pool.

        request = operation.handle
        completed_tokens = operation.completed_tokens
        hash_value = operation.hash_value

        (
            last_host_node_id,
            prefetch_key,
            host_indices,
            _,
            anchor_lock_params,
            comp_xfers,
        ) = self.ongoing_prefetch[request]

        self._k31_l3_settle_held(operation, "l3_admission_landed")
        # All PP/TP ranks will get the same `min_completed_tokens`, because `completed_tokens`
        # and `pool_hits` in their operations are same.  No need to sync cross-rank here.
        if not self._check_hybrid_prefetch_result(
            request, operation, hash_value, host_indices
        ):
            # Hybrid all-or-nothing check failed; result already discarded.
            if self._k31_l3_a165 is not None:
                self._k31_l3_a165_commit(request.rid, None)
            self._k31_l3_note(
                request.rid,
                cls="discarded",
                why="deadline" if operation.deadline_expired else "storage_transfer",
                completed=completed_tokens,
            )
            return

        allocated_tokens = len(host_indices)
        if completed_tokens < allocated_tokens:
            self._resolve_storage_prefetch_tokens(
                request,
                allocated_tokens - completed_tokens,
                reason="deadline" if operation.deadline_expired else "storage_transfer",
            )
        if (
            completed_tokens > 0
            and self.enable_storage_metrics
            and self.storage_metrics_collector is not None
        ):
            self.storage_metrics_collector.log_prefetched_tokens(completed_tokens)
        if self._storage_write_back is not None:
            self._storage_write_back.on_storage_read(completed_tokens)
        if self._l3_tier_final is not None:
            self._l3_tier_final.read_tokens += completed_tokens

        if self.buffer_pipeline is not None:
            # No graft: release the rank-local tail beyond the synced usable
            # length, then park the bounce for admission-time consumption.
            return self.buffer_pipeline.stage_completed_prefetch(
                request, completed_tokens, hash_value
            )

        fetched_key = prefetch_key[:completed_tokens]
        insert_result = self.tree_core.insert_host(
            last_host_node_id,
            fetched_key,
            host_indices[:completed_tokens],
            hash_value[: completed_tokens // self.page_size],
        )

        # Apply the host-insert walk's actions before the transfer commit.
        self._apply_cache_actions(insert_result.cache_actions)

        # The rank-synced fetch proves L3 presence even if the host insert is dropped.
        self.storage_existence_cache.pool(PoolName.KV).add(
            hash_value[: completed_tokens // self.page_size]
        )

        if insert_result.host_insert_dropped:
            if self._storage_write_back is not None:
                self._storage_write_back.on_storage_read_dropped(completed_tokens)
            self._resolve_storage_prefetch_tokens(request, insert_result.prefix_len)
            self._finish_storage_prefetch(request, fulfilled_tokens=0, reason="dropped")
            if self._k31_l3_a165 is not None:
                self._k31_l3_a165_commit(request.rid, None)
            self._k31_l3_note(request.rid, cls="insert_dropped", completed=completed_tokens)
            self.cache_controller.append_host_mem_release(
                host_indices=host_indices[:completed_tokens],
                extra_pools=[x for xfers in comp_xfers.values() for x in xfers],
            )
            loaded_from_storage = 0
        else:
            commit_actions: list[CacheAction | ComponentAction] = []
            self.tree_core.commit_hicache_transfers(
                last_host_node_id,
                CacheTransferPhase.PREFETCH,
                comp_xfers,
                cache_actions=commit_actions,
                insert_result=insert_result,
                pool_storage_result=operation.pool_storage_result,
            )
            self._apply_cache_actions(commit_actions)
            # The commit emits via commit_actions only; the walk's were applied above.
            assert not insert_result.cache_actions
            if self._k31_l3_a165 is not None:
                self._k31_l3_a165_commit(request.rid, insert_result.inserted_host_node)
            if self._k31_l3_out is not None:
                try:
                    attached = self._k31_l3_node_has_state(insert_result.inserted_host_node)
                except Exception:  # noqa: BLE001  (a record field only)
                    attached = None
                self._k31_l3_note(
                    request.rid,
                    cls="hit",
                    completed=completed_tokens,
                    deduped=insert_result.prefix_len,
                    state_attached=attached,
                )
            walk = self._k31_l3_walk
            if walk is not None and walk.split_states:
                try:
                    walk.note_split_read(
                        hash_value[: completed_tokens // self.page_size],
                        completed_tokens - insert_result.prefix_len,
                        self._k31_l3_node_has_state(insert_result.inserted_host_node),
                    )
                except Exception:  # noqa: BLE001  (a counter only)
                    pass

            self.cache_controller.mem_pool_host.free(
                host_indices[: insert_result.prefix_len]
            )
            loaded_from_storage = completed_tokens - insert_result.prefix_len
            if self._storage_write_back is not None and insert_result.prefix_len:
                self._storage_write_back.on_storage_read_dropped(
                    insert_result.prefix_len
                )
            # Cache mode has only completed L3 -> L2 here. Keep the usable
            # storage span unresolved until admission proves that L2 -> L1
            # load-back actually materialized it for this request.
            self._resolve_storage_prefetch_tokens(request, insert_result.prefix_len)

        self.dec_host_lock_ref(last_host_node_id, anchor_lock_params)
        del self.ongoing_prefetch[request]
        self.cache_controller.prefetch_tokens_occupied -= len(prefetch_key)

        self.prefetch_loaded_tokens_by_reqid[request] = loaded_from_storage
        if loaded_from_storage > 0:
            self.prefetch_loaded_storage_start_by_reqid[request] = (
                operation.storage_start + insert_result.prefix_len
            )
        else:
            self.prefetch_loaded_storage_start_by_reqid.pop(request, None)
        logger.info(
            "HiCache prefetch %s req=%s completed=%d matched=%d loaded=%d occupied=%d",
            "dropped" if insert_result.host_insert_dropped else "success",
            request.rid,
            completed_tokens,
            insert_result.prefix_len,
            loaded_from_storage,
            self.cache_controller.prefetch_tokens_occupied,
        )
        return

    def _check_hybrid_prefetch_result(
        self,
        request: CacheRequestHandle,
        operation: PrefetchOperation,
        hash_value: list[str],
        host_indices: torch.Tensor,
    ) -> bool:
        """Decide the length of usable prefix.

        Two strategies depending on the hybrid layout:

        * DSA-style (Full attention + KV-derived ALL_PAGES sidecar such as the
          DSA / MiniMax indexer): *clamp* to the minimum fetched prefix shared by
          the Full KV pool and every sidecar. A partial prefix is still usable
          because the sidecar is page-aligned with KV and required for every page.
        * Everything else (SWA / Mamba components, mixed DeepSeekV4 stacks):
          *all-or-nothing*. Their pools only cover a window / tail and cannot be
          truncated page by page, so any shortfall discards the whole prefetch.

        Returns true if prefetch success, or false when an all-or-nothing prefetch
        was discarded (the caller should then treat the prefetch as finished).
        """
        # Sync completed tokens and per-pool hit pages across ATTN groups, taking
        # the minimum so every rank agrees on the same usable prefix length.
        #
        # Skip KV-derived pools, which do not report hits in operation.pool_storage_result.
        # Their hit lengths are stored in completed_tokens.
        pool_transfers = [
            transfer
            for transfer in operation.pool_transfers or []
            if transfer.indices_from_pool != PoolName.KV
        ]
        hit_pages = (
            operation.pool_storage_result.extra_pool_hit_pages if pool_transfers else {}
        )
        pool_hit_pages = [hit_pages.get(t.name, 0) for t in pool_transfers]
        completed_tokens = operation.completed_tokens
        # Hybrid cache state is all-or-nothing: every extra pool (SWA / Mamba / ...)
        # must cover the same fetched prefix. If any pool falls short the whole
        # prefetch result is unusable, so discard it and release everything.
        expected_tokens = len(hash_value) * self.page_size
        all_succeeded = completed_tokens == expected_tokens and all(
            transfer.keys is not None and count == len(transfer.keys)
            for transfer, count in zip(pool_transfers, pool_hit_pages)
        )
        if pool_transfers and not all_succeeded:
            # Drop each pool's beliefs beyond what it served (KV and its
            # sidecars beyond the completed span); the next insert re-writes
            # only the missing pools. A deadline is not evidence of absent data.
            invalidation_hashes = (
                operation.sidecar_hash_values
                if operation.sidecar_hash_values is not None
                else hash_value
            )
            trimmed_pages = len(invalidation_hashes) - len(hash_value)
            keep_pages = trimmed_pages + completed_tokens // self.page_size
            beliefs = self.storage_existence_cache
            if not operation.deadline_expired and keep_pages < len(invalidation_hashes):
                self._belief_policy(
                    PoolName.KV, PoolHitPolicy.ALL_PAGES
                ).heal_from_transfer(
                    beliefs.pool(PoolName.KV), invalidation_hashes, keep_pages
                )
                for transfer in operation.pool_transfers or ():
                    if transfer.indices_from_pool == PoolName.KV:
                        self._belief_policy(
                            transfer.name, transfer.hit_policy
                        ).heal_from_transfer(
                            beliefs.pool(transfer.name),
                            invalidation_hashes,
                            keep_pages,
                        )
            for transfer, count in zip(pool_transfers, pool_hit_pages):
                if (
                    not operation.deadline_expired
                    and transfer.keys is not None
                    and count < len(transfer.keys)
                ):
                    self._belief_policy(
                        transfer.name, transfer.hit_policy
                    ).heal_from_transfer(
                        beliefs.pool(transfer.name), transfer.keys, count
                    )
            reason = "deadline" if operation.deadline_expired else "storage_transfer"
            self._finish_storage_prefetch(request, fulfilled_tokens=0, reason=reason)
            # The controller's prefetch IO thread already releases the untransferred
            # tail (host_indices[completed_tokens:])
            self._retire_ongoing_prefetch(
                request,
                host_indices[:completed_tokens],
                pool_transfers if operation.pool_transfers_done else None,
            )
            self.prefetch_loaded_tokens_by_reqid[request] = 0
            self.prefetch_loaded_storage_start_by_reqid.pop(request, None)
            logger.warning(
                "HiCache hybrid prefetch discarded req=%s reason=%s completed=%d "
                "requested=%d kv_beliefs_kept_pages=%s aux_pool_hit_pages=%s",
                request.rid,
                reason,
                completed_tokens,
                expected_tokens,
                None if operation.deadline_expired else keep_pages,
                {
                    getattr(transfer.name, "value", transfer.name): count
                    for transfer, count in zip(pool_transfers, pool_hit_pages)
                },
            )
            return False
        return True

    def _record_storage_prefetch_hit(
        self, request: CacheRequestHandle, num_tokens: int
    ) -> None:
        """Start accounting one rank-agreed positive L3 query result."""
        if self._l3_lifetime_ledger is not None and num_tokens > 0:
            pending = getattr(self, "_l3_ledger_prefetch", None)
            if pending is None:
                pending = self._l3_ledger_prefetch = {}
            previous = pending.pop(request, None)
            if previous is not None:
                self._l3_lifetime_ledger.emit(
                    "storage_prefetch_discard", rid=request.rid,
                    op_id=previous["op_id"], remaining_tokens=previous["remaining"],
                    reason="replaced",
                )
            info = self.ongoing_prefetch.get(request)
            operation = info.operation if info is not None else None
            pending[request] = {
                "remaining": num_tokens,
                "storage_start": operation.storage_start if operation else None,
                "op_id": operation.id if operation else None,
            }
        if (
            num_tokens <= 0
            or not self.enable_storage_metrics
            or self.storage_metrics_collector is None
        ):
            return
        if request in self._storage_prefetch_hit_remaining_by_reqid:
            logger.warning(
                "Replacing unresolved storage-hit accounting req=%s old=%d new=%d",
                request.rid,
                self._storage_prefetch_hit_remaining_by_reqid[request],
                num_tokens,
            )
            self._storage_prefetch_hit_remaining_by_reqid.pop(request, None)
        self._storage_prefetch_hit_remaining_by_reqid[request] = num_tokens
        self.storage_metrics_collector.log_storage_prefetch_hit_tokens(num_tokens)

    def _resolve_storage_prefetch_tokens(
        self, request: CacheRequestHandle, num_tokens: int, reason: Optional[str] = None
    ) -> None:
        if num_tokens <= 0:
            return
        if self._l3_lifetime_ledger is not None:
            entry = getattr(self, "_l3_ledger_prefetch", {}).get(request)
            if entry is not None:
                resolved = min(num_tokens, entry["remaining"])
                entry["remaining"] -= resolved
                self._l3_lifetime_ledger.emit(
                    "storage_prefetch_resolved", rid=request.rid,
                    op_id=entry["op_id"], storage_start=entry["storage_start"],
                    resolved_tokens=resolved, reason=reason or "tree_overlap",
                )
        remaining = self._storage_prefetch_hit_remaining_by_reqid.get(request)
        if remaining is None:
            return
        dropped = min(num_tokens, remaining)
        if num_tokens > remaining:
            logger.warning(
                "Storage-prefetch accounting exceeded remaining "
                "tokens req=%s requested=%d remaining=%d reason=%s",
                request.rid,
                num_tokens,
                remaining,
                reason,
            )
        if reason is not None:
            self.storage_metrics_collector.log_storage_prefetch_unfulfilled_tokens(
                dropped, reason
            )
        remaining -= dropped
        if remaining:
            self._storage_prefetch_hit_remaining_by_reqid[request] = remaining
        else:
            self._storage_prefetch_hit_remaining_by_reqid.pop(request, None)

    def _finish_storage_prefetch(
        self, request: CacheRequestHandle, fulfilled_tokens: int, reason: Optional[str]
    ) -> None:
        if self._l3_lifetime_ledger is not None:
            entry = getattr(self, "_l3_ledger_prefetch", {}).pop(request, None)
            if entry is not None:
                fulfilled = min(fulfilled_tokens, entry["remaining"])
                self._l3_lifetime_ledger.emit(
                    "storage_prefetch_finish", rid=request.rid,
                    op_id=entry["op_id"], storage_start=entry["storage_start"],
                    fulfilled_tokens=fulfilled,
                    unfulfilled_tokens=entry["remaining"] - fulfilled, reason=reason,
                )
        remaining = self._storage_prefetch_hit_remaining_by_reqid.pop(request, None)
        if remaining is None:
            return
        if fulfilled_tokens > remaining:
            logger.warning(
                "Storage-prefetch fulfilled accounting exceeded remaining "
                "tokens req=%s fulfilled=%d remaining=%d",
                request.rid,
                fulfilled_tokens,
                remaining,
            )
        unfulfilled = max(0, remaining - fulfilled_tokens)
        if reason is not None:
            self.storage_metrics_collector.log_storage_prefetch_unfulfilled_tokens(
                unfulfilled, reason
            )

    def _settle_storage_prefetch_hit(
        self, request: CacheRequestHandle, credited_tokens: int
    ) -> None:
        """At buffer-mode admission, hit tokens not credited to storage were
        covered by the device's joint match; the rest resolve at the fill ack."""
        remaining = self._storage_prefetch_hit_remaining_by_reqid.get(request)
        if remaining is not None:
            self._resolve_storage_prefetch_tokens(
                request, remaining - credited_tokens, reason="device_covered"
            )

    def finish_storage_prefetch_admission(
        self, request: CacheRequestHandle, fulfilled_tokens: int, reason: Optional[str]
    ) -> None:
        """Close the admission wait budget and resolve a cache-mode L3 hit.

        Buffer mode resolves at the H2D completion ack instead, because its
        host allocation is transport staging rather than a resident L2 hit.
        """
        self._storage_prefetch_wait.pop(request, None)
        if self.host_memory_mode == "cache":
            self._finish_storage_prefetch(request, fulfilled_tokens, reason)

    def discard_storage_prefetch_accounting(self, request: CacheRequestHandle) -> None:
        """Drop lifecycle state for cases intentionally excluded from metrics."""
        if self._l3_lifetime_ledger is not None:
            entry = getattr(self, "_l3_ledger_prefetch", {}).pop(request, None)
            if entry is not None:
                self._l3_lifetime_ledger.emit(
                    "storage_prefetch_discard", rid=request.rid,
                    op_id=entry["op_id"], remaining_tokens=entry["remaining"],
                )
        self._storage_prefetch_hit_remaining_by_reqid.pop(request, None)

    def _handle_storage_prefetch_anchor_loss(self, request: CacheRequestHandle) -> None:
        operation = self.ongoing_prefetch[request].operation
        storage_hit_end = operation.storage_start + operation.storage_hit_count
        self._finish_storage_prefetch(request, fulfilled_tokens=0, reason="anchor_lost")
        self.revoke_pending_prefetch(request)
        self.storage_prefetch_retries.refetch(request.rid, storage_hit_end)

    def _log_storage_prefetch_deferred(self, num_tokens: int, reason: str) -> None:
        if self.enable_storage_metrics and self.storage_metrics_collector is not None:
            self.storage_metrics_collector.log_storage_prefetch_deferred_tokens(
                num_tokens, reason
            )

    def pop_prefetch_loaded_tokens(self, request: CacheRequestHandle) -> int:
        self.prefetch_loaded_storage_start_by_reqid.pop(request, None)
        return self.prefetch_loaded_tokens_by_reqid.pop(request, 0)

    def pop_prefetch_loaded_span(
        self, request: CacheRequestHandle
    ) -> tuple[int, Optional[int]]:
        """Pop the loaded L3 token count and its absolute prefix start."""
        loaded = self.prefetch_loaded_tokens_by_reqid.pop(request, 0)
        if loaded and self._storage_write_back is not None:
            self._storage_write_back.on_storage_hit(loaded)
        return (
            loaded,
            self.prefetch_loaded_storage_start_by_reqid.pop(request, None),
        )

    @rank_consensus(same_params=True)
    def release_aborted_request(self, request: CacheRequestHandle) -> None:
        self._cancel_mamba_state_restore(request)
        rid = request.rid
        self._storage_prefetch_wait.pop(request, None)
        if self.linker is not None:
            self.linker.release_request(rid)
        self.prefetch_loaded_tokens_by_reqid.pop(request, None)
        self.prefetch_loaded_storage_start_by_reqid.pop(request, None)
        self.storage_prefetch_retries.cancel(rid)
        if (
            self.buffer_pipeline is not None
            and self.cache_controller.pp_prefetch_command_group is not None
            and self.cache_controller.release_pp_prefetch(rid)
        ):
            return
        if (
            self.buffer_pipeline is not None
            and self.buffer_pipeline.release_staged_hold(request)
        ):
            return
        self.discard_storage_prefetch_accounting(request)
        if request not in self.ongoing_prefetch:
            return

        info = self.ongoing_prefetch[request]
        self._k31_l3_settle_held(info.operation, "l3_admission_lost")
        if info.operation.host_indices is None:
            self.cache_controller.terminate_prefetch(info.operation)
            self.revoke_pending_prefetch(request)
            return

        completed_tokens, _ = self.cache_controller.terminate_prefetch(info.operation)
        self._retire_ongoing_prefetch(
            request,
            info.host_indices[:completed_tokens],
            (
                [x for xfers in info.comp_xfers.values() for x in xfers]
                if info.operation.pool_transfers_done
                else None
            ),
        )

    def _retire_ongoing_prefetch(
        self,
        request: CacheRequestHandle,
        host_indices: Optional[torch.Tensor],
        extra_pools: Optional[list[PoolTransfer]],
    ) -> None:
        """Drop an in-flight prefetch, releasing ``host_indices`` and ``extra_pools``."""
        info = self.ongoing_prefetch.pop(request)
        if info.anchor_lock_params is not None:
            self.dec_host_lock_ref(info.anchor_node_id, info.anchor_lock_params)
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.pop_prefix_ctx(request)
            self.buffer_pipeline.release_anchor_lock(request)
        cc = self.cache_controller
        cc.append_host_mem_release(host_indices=host_indices, extra_pools=extra_pools)
        cc.prefetch_tokens_occupied = max(
            0,
            cc.prefetch_tokens_occupied
            - self._prefetch_occupied_span(
                info.prefetch_key, info.host_indices, operation=info.operation
            ),
        )

    def _belief_policy(
        self, pool: PoolName, hit_policy: PoolHitPolicy
    ) -> PoolBeliefPolicy:
        """The policy healing ``pool``'s existence beliefs: the owning
        component's, else the built-in one for the transfer's hit policy."""
        for component in self.components.values():
            policy = component.buffer_belief_policy(pool)
            if policy is not None:
                return policy
        return default_belief_policy(hit_policy)

    def _invalidate_absent_from_hit_query(self, operation) -> None:
        """Heal each pool's beliefs beyond its rank-agreed boundary (a
        chain-page pool also learns presence up to it); a pool without a
        verdict heals from the folded cut."""
        if operation.deadline_expired:
            # A cut query's agreed hit may be a MIN over skipped lookups, not a verdict.
            return
        chain = operation.all_hash_values
        if chain is None:
            return
        beliefs = self.storage_existence_cache
        verdicts = operation.query_pool_hit_pages
        # No rank-agreed KV query evidence; leave beliefs unchanged.
        if PoolName.KV not in verdicts:
            return
        folded_pages = operation.storage_hit_count // self.page_size

        def verdict(pool: PoolName) -> tuple[int, bool]:
            pages = verdicts.get(pool)
            return (folded_pages, False) if pages is None else (pages, True)

        kv_pages, kv_evidence = verdict(PoolName.KV)
        self._belief_policy(PoolName.KV, PoolHitPolicy.ALL_PAGES).heal_from_query(
            beliefs.pool(PoolName.KV), chain, chain, kv_pages, evidence=kv_evidence
        )
        for transfer in operation.pool_transfers or ():
            hit_pages, evidence = verdict(transfer.name)
            self._belief_policy(transfer.name, transfer.hit_policy).heal_from_query(
                beliefs.pool(transfer.name),
                chain,
                list(transfer.keys or ()),
                hit_pages,
                evidence=evidence,
            )

    def _account_prefetch_outcome(self, operation, revoked: bool) -> None:
        """Feed the cumulative prefetch-outcome counters at the (rank-synced)
        query outcome: T = prompt tokens, L = requested, m = L3-miss."""
        requested = operation.stats_requested_tokens
        if requested <= 0 or operation.deadline_expired:
            return
        stats = self._prefetch_outcome_stats
        hit = max(0, min(operation.storage_hit_count, requested))
        if self._l3_lifetime_ledger is not None:
            chain = operation.all_hash_values or operation.hash_value
            hit_pages = hit // self.page_size
            self._l3_lifetime_ledger.emit(
                "storage_lookup", rid=operation.request_id, op_id=operation.id,
                M=operation.storage_start - operation.stats_tree_kv_tokens,
                K=operation.storage_start,
                D=operation.storage_start + hit if hit else None,
                requested_tokens=requested, hit_tokens=hit, revoked=revoked,
                anchor_hash=operation.last_hash,
                query_end_hash=chain[-1] if chain else None,
                checkpoint_hash=chain[hit_pages - 1] if hit_pages else None,
                pool_hit_pages=dict(operation.query_pool_hit_pages or {}),
            )
        pools = (operation.query_pool_hit_pages or {}) if requested >= 8192 else {}
        kv_pages = pools.get(PoolName.KV, 0)
        if requested >= 8192 and hit == 0:
            # Diagnostics: a full miss with KV pages present lacks a state or sidecar.
            stats["full_miss_kv_present" if kv_pages else "full_miss_kv_absent"] += 1
        if (
            requested >= 8192
            and kv_pages > 0
            and stats["lookups_logged"] < envs.SGLANG_HICACHE_L3_LOOKUP_LOG_N.get()
            and self.pp_rank == 0
        ):
            stats["lookups_logged"] += 1
            # Diagnostics: per-pool boundaries tell a missing page from a missing state.
            logger.info(
                "HiCache L3 lookup: rid=%s anchor=%s storage_start=%d requested=%d "
                "hit=%d pool_hit_pages=%s restorable=%s",
                operation.request_id,
                "root" if operation.last_hash is None else "node",
                operation.storage_start,
                requested,
                hit,
                {str(k): v for k, v in (operation.query_pool_hit_pages or {}).items()},
                (operation.pool_storage_result.restorable_prefix_pages or [])[-3:],
            )
        if self._l3_trace is not None and requested >= 8192:
            self._l3_trace_lookup(operation, kv_pages)
        if hit > 0 and not revoked and operation.stats_tree_kv_tokens:
            stats["hits_past_tree_kv"] += 1
            stats["hit_tokens_past_tree_kv"] += hit + operation.stats_tree_kv_tokens
        if revoked:
            if hit > 0:
                stats["revoked_insufficient"] += 1
            else:
                stats["revoked_full_miss"] += 1
        miss = requested - hit
        stats["l3_demand_requests"] += 1
        stats["l1l2_miss_tokens"] += requested
        stats["l3_miss_tokens"] += miss

    def _l3_trace_object_keys(self, page_hashes: list[str]):
        """Diagnostics: the tagged KDA-state object keys the backend forms for these page hashes."""
        backend = self.cache_controller.storage_backend
        backend = getattr(backend, "_backend", backend)
        try:
            keys, _ = backend._get_hybrid_page_component_keys(
                list(page_hashes), PoolTransfer(name=PoolName.MAMBA)
            )
            return backend._tag_keys(keys)
        except Exception as e:  # diagnostics must not fail a write
            return f"<{e!r}>"

    def _l3_trace_write(self, hash_value: list[str], aux_xfers: list[PoolTransfer]) -> None:
        """Diagnostics (PP0): remember when each page and state hash was issued to L3."""
        trace, now = self._l3_trace, time.monotonic()
        kv, stats = trace["kv"], self._l3_tier_stats
        for h in hash_value:
            then = kv.get(h)
            if then is not None:
                stats["trace_rewrite_pages_lt10m" if now - then < 600 else "trace_rewrite_pages_ge10m"] += 1
            kv[h] = now
        stats["trace_written_pages"] += len(hash_value)
        for xfer in aux_xfers:
            if xfer.name != PoolName.MAMBA or not xfer.keys:
                continue
            state_key = xfer.keys[-1]
            then = trace["state"].get(state_key)
            if then is not None:
                stats["trace_rewrite_states_lt10m" if now - then[0] < 600 else "trace_rewrite_states_ge10m"] += 1
            stats["trace_written_states"] += 1
            trace["state"][state_key] = (now, len(hash_value))
            if state_key != hash_value[-1]:
                stats["trace_state_key_not_last_page"] += 1
            if trace["writes_logged"] < 5:
                trace["writes_logged"] += 1
                logger.info(
                    "HiCache L3 trace write: pages=%d last_page=%s state_key=%s object_keys=%s",
                    len(hash_value), hash_value[-1], state_key,
                    self._l3_trace_object_keys([state_key]),
                )

    def _l3_trace_mamba_host_eviction(self, num_states: int) -> None:
        """Diagnostics (PP0): classify the coldest host states a Mamba host eviction is about
        to take (read-only peek, same LRU order as the eviction)."""
        stats, written = self._l3_tier_stats, self._l3_trace["state"]
        inflight = set(self._write_behind_mamba_inflight.values())
        leaves = self.tree_core.peek_mamba_host_eviction_leaves(num_states)
        for node_id, num_tokens, hashes in leaves:
            if hashes and hashes[-1] in written:
                stats["trace_mamba_evict_leaf_written"] += 1
            elif node_id in inflight:
                stats["trace_mamba_evict_leaf_inflight"] += 1
            else:
                stats["trace_mamba_evict_leaf_unwritten"] += 1
                stats["trace_mamba_evict_leaf_unwritten_tokens"] += num_tokens
        stats["trace_mamba_evict_tombstone"] += max(0, num_states - len(leaves))

    def _l3_trace_lookup(self, operation, kv_pages: int) -> None:
        """Diagnostics (PP0): for one lookup, how much of the queried span PP0 ever wrote and
        where (page, age) it wrote states, against the rank-agreed KV boundary."""
        trace, now = self._l3_trace, time.monotonic()
        chain = operation.all_hash_values or []
        kv, states, stats = trace["kv"], trace["state"], self._l3_tier_stats
        if not kv:  # before PP0's first write every lookup misses trivially
            return
        if kv_pages:
            ages = [now - states[h][0] for h in chain[:kv_pages] if h in states]
            stats["trace_present_no_state" if not ages else "trace_present_state_lt7m"
                  if min(ages) < 420 else "trace_present_state_older"] += 1
        else:
            then = kv.get(chain[0]) if chain else None
            age = None if then is None else now - then
            stats["trace_absent_never" if age is None else "trace_absent_lt7m" if age < 420
                  else "trace_absent_7to15m" if age < 900 else "trace_absent_ge15m"] += 1
            if age is None:
                fresh = [i for i, h in enumerate(chain) if h in states and now - states[h][0] < 420]
                if fresh:
                    stats["trace_absent_tail_in_l3"] += 1
                    stats["trace_absent_tail_in_l3_tokens"] += (fresh[-1] + 1) * self.page_size
        counter = "present_logged" if kv_pages else "absent_logged"
        if not kv_pages and trace[counter] >= envs.SGLANG_HICACHE_L3_TRACE_ABSENT_N.get():
            return
        trace[counter] += 1
        prefix = 0
        for h in chain:
            if h not in kv:
                break
            prefix += 1
        ever = sum(h in kv for h in chain)
        first_age = round(now - kv[chain[0]]) if chain and chain[0] in kv else None
        at = [
            (i + 1, round(now - states[h][0]), states[h][1])
            for i, h in enumerate(chain)
            if h in states
        ]
        logger.info(
            "HiCache L3 trace lookup: rid=%s storage_start=%d pages=%d kv_found=%d hit_pages=%d "
            "kv_written_prefix=%d kv_written_any=%d first_page_age_s=%s "
            "states_written(page,age_s,node_pages)=%s",
            operation.request_id, operation.storage_start, len(chain), kv_pages,
            operation.storage_hit_count // self.page_size, prefix, ever, first_age, at[-8:],
        )
        if kv_pages and trace["queried_logged"] < 5:
            trace["queried_logged"] += 1
            pages = [p for p, _, _ in at[-2:]] + [min(kv_pages, len(chain))]
            logger.info(
                "HiCache L3 trace queried: rid=%s pages=%s object_keys=%s",
                operation.request_id, pages,
                self._l3_trace_object_keys([chain[p - 1] for p in pages]),
            )

    def prefetch_outcome_stats_snapshot(self) -> dict:
        stats = self._prefetch_outcome_stats.copy()
        if _K31_L3_LOOKUP_GATE:
            backend = getattr(self.cache_controller, "storage_backend", None)
            gate_stats = getattr(backend, "k31_lookup_gate_stats", None)
            if gate_stats is not None:
                stats.update(gate_stats())
        if self._l3_write_on_host_evict:
            stats.update(self._l3_tier_stats)
            stats["wb_inflight_tokens"] = sum(self._write_behind_inflight.values())
            stats["wb_mamba_inflight_ops"] = len(self._write_behind_mamba_inflight)
        return stats

    def _prefetch_occupied_span(
        self, prefetch_key, host_indices, *, operation=None
    ) -> int:
        """Occupancy units held by a prefetch: cache mode reserves the
        requested span at enqueue; buffer mode grants at hit-alloc, sized
        to the allocation (0 while still querying / parked)."""
        if self.host_memory_mode == "buffer_only":
            if (
                operation is not None
                and operation.buffer_host_occupied_units is not None
            ):
                return operation.buffer_host_occupied_units
            return len(host_indices) if host_indices is not None else 0
        return len(prefetch_key)

    def _storage_prefetch_min_hit_tokens(self, operation) -> int:
        """A positive L3 checkpoint remains mandatory even with tree KV credit."""
        if not self._l3_saved_token_threshold:
            return self.prefetch_threshold
        tree_tokens = max(0, operation.stats_tree_kv_tokens)
        return max(
            self.page_size,
            ceil_align(max(0, self.prefetch_threshold - tree_tokens), self.page_size),
        )

    def _storage_prefetch_meets_threshold(self, operation) -> bool:
        return (
            operation.storage_hit_count > 0
            and operation.storage_hit_count >= self._storage_prefetch_min_hit_tokens(operation)
        )

    def _alloc_prefetch_aux_staging(
        self, info: _OngoingPrefetch, hit_tokens: int
    ) -> bool:
        """Bind the aux staging (SWA window, mamba state) next to the KV staging;
        all pools or none, so a fetch never launches half-staged."""
        cc = self.cache_controller
        hit_pages = hit_tokens // self.page_size
        taken: list[PoolTransfer] = []
        for ct, transfers in info.comp_xfers.items():
            for transfer in transfers:
                if transfer.host_indices is not None or transfer.indices_from_pool:
                    continue
                entry = cc.mem_pool_host.entry_map.get(transfer.name)
                pool_page_size = (
                    entry.host_pool.page_size if entry is not None else self.page_size
                )
                num_tokens = min(len(transfer.keys or ()), hit_pages) * pool_page_size
                if num_tokens == 0:
                    continue
                host_indices = self.components[ct].alloc_prefetch_staging(num_tokens)
                if host_indices is None:
                    if (
                        self.enable_storage_metrics
                        and self.storage_metrics_collector is not None
                    ):
                        self.storage_metrics_collector.log_prefetch_aux_alloc_failed_tokens(
                            num_tokens
                        )
                    cc.append_host_mem_release(extra_pools=taken)
                    for t in taken:
                        t.host_indices = None
                    return False
                transfer.host_indices = host_indices
                taken.append(transfer)
        return True

    def _trim_buffer_prefetch_full_head(
        self,
        request: CacheRequestHandle,
        info: _OngoingPrefetch,
        operation,
        full_match_len: int,
        hit_tokens: int,
    ) -> tuple[_OngoingPrefetch, int, int]:
        """Drop FULL pages the hit-time rematch found on device; trailing aux
        transfers keep the query's endpoint so SWA still fetches its window."""
        # A capacity-deferred hit comes back already trimmed; size its sidecars
        # from the pre-trim boundary or the SWA staging comes up short.
        original_hit_tokens = (
            operation.sidecar_hit_pages * self.page_size
            if operation.sidecar_hash_values is not None
            else hit_tokens
        )
        trim_tokens = min(hit_tokens, max(0, full_match_len - operation.storage_start))
        if trim_tokens == 0:
            return info, hit_tokens, original_hit_tokens
        assert trim_tokens % self.page_size == 0

        old_key = info.prefetch_key
        prefix_ctx = self.buffer_pipeline._prefetch_prefix_ctx[request]
        prefix_tokens, extra_key, cache_salt = prefix_ctx
        # Prefix context excludes the boundary token; the suffix owns it even
        # when all FULL pages are trimmed and only sidecars remain to fetch.
        new_prefix_tokens = prefix_tokens + list(old_key.token_ids[:trim_tokens])
        self.buffer_pipeline._prefetch_prefix_ctx[request] = (
            new_prefix_tokens,
            extra_key,
            cache_salt,
        )
        info = info._replace(
            prefetch_key=RadixKey(
                old_key.raw_token_ids()[trim_tokens:],
                extra_key=old_key.extra_key,
                is_bigram=old_key.is_bigram,
                cache_salt=old_key.cache_salt,
            )
        )
        self.ongoing_prefetch[request] = info
        self.cache_controller.trim_prefetch_full_head(operation, trim_tokens)
        # Labeled at admission: FULL reusable only with the fetched aux tail is a
        # storage hit there, not device_covered.
        return info, hit_tokens - trim_tokens, original_hit_tokens

    def revoke_pending_prefetch(self, request: CacheRequestHandle) -> None:
        self._finish_storage_prefetch(request, fulfilled_tokens=0, reason="dropped")
        info = self.ongoing_prefetch.get(request)
        if info is None:
            return
        # Every revoke path runs before the bounce alloc, so buffer mode
        # holds no occupancy here; post-alloc aborts go through
        # release_aborted_request instead.
        assert info.host_indices is None or self.host_memory_mode != "buffer_only"
        self._retire_ongoing_prefetch(
            request, None, [x for xfers in info.comp_xfers.values() for x in xfers]
        )

    def _drain_storage_control_queues_impl(
        self,
        n_storage_hit: Optional[int],
        n_ack_prefetch: Optional[int],
        n_backup: Optional[int],
        n_release: Optional[int],
        extra_release_counts: Optional[dict[PoolName, int]],
        log_metrics: bool,
    ) -> None:
        cc = self.cache_controller
        write_back = self._storage_write_back
        acks_taken_at_entry = 0 if write_back is None else write_back.acks_taken

        def _drain_queue(
            q: Queue[T], n: Optional[int], timed: bool = False
        ) -> Iterator[T]:
            """If n is None, consume all items from the queue.
            Otherwise, consume n items from the queue.  Blocking if there are no enough n items.

            In TP, each rank consumes the a minimal number of items of all ranks.
            In PP, each rank consumes the exact number of items of PP0.  Refer to _pp_sync for more details.

            This prevents TP/PP divergence.
            """
            if n is None:
                while not q.empty():
                    item = q.get()
                    yield item
            else:
                for _ in range(n):
                    # Block when there are not enough elements.
                    # All TP/PP ranks must consume the same number of elements.
                    if timed:
                        blocked = q.empty()
                        t0 = time.perf_counter()
                        item = q.get()
                        pmicro_hoststats.note_ack_get(time.perf_counter() - t0, blocked)
                    else:
                        item = q.get()
                    yield item

        buffer_mode = self.host_memory_mode == "buffer_only"

        def _try_alloc_storage_hit(operation) -> bool:
            """Allocate the hit-sized bounce and launch the transfer.
            Returns False when staging pressure defers the allocation
            (buffer mode parks and retries; cache mode revokes)."""
            request = operation.handle
            info = self.ongoing_prefetch.get(request)
            hit_tokens = operation.storage_hit_count
            if info is None:
                return True  # aborted/cleaned; nothing to retry
            if operation.is_terminated():
                self.revoke_pending_prefetch(request)
                return True

            if buffer_mode and cc.prefetch_rate_limited():
                # Pool is load-saturated: hold the KNOWN hit until staged
                # prefetches ahead of us are consumed. The op stays in
                # ongoing_prefetch, so wait_complete keeps gating admission.
                return False
            if buffer_mode:
                # IO commit pins the splice base; a parked op held no pin, so a
                # moved or vanished anchor is detected (and recovered) here.
                anchor, full_match_len = self.buffer_pipeline.try_lock_anchor(
                    request, operation.storage_hit_count
                )
                if anchor == "anchor_lost":
                    self._prefetch_outcome_stats["declined_anchor_lost"] += 1
                    self._handle_storage_prefetch_anchor_loss(request)
                    return True
                if anchor == "cap_busy":
                    # Other prefetches hold the budget; ours fits once they
                    # drain, so park rather than launch this one unprotected.
                    return False
                if anchor == "unservable":
                    # The device prefix is resident but unreadable; the
                    # request recomputes and heals it instead of splicing.
                    self._prefetch_outcome_stats["declined_unservable_prefix"] += 1
                    logger.info(
                        "HiCache prefetch declined req=%s reason=unservable_prefix "
                        "device_prefix=%d hit=%d",
                        request.rid,
                        full_match_len,
                        hit_tokens,
                    )
                    self._finish_storage_prefetch(
                        request, fulfilled_tokens=0, reason="unservable_prefix"
                    )
                    self.revoke_pending_prefetch(request)
                    return True
                if self.buffer_pipeline.staged_span_covered(
                    request, operation.storage_hit_count
                ):
                    # Live tree already covers the span: nothing left to
                    # splice, so skip the storage read.
                    self._prefetch_outcome_stats["declined_device_covered"] += 1
                    self._finish_storage_prefetch(
                        request, fulfilled_tokens=0, reason="device_covered"
                    )
                    self.revoke_pending_prefetch(request)
                    return True
                info, hit_tokens, aux_hit_tokens = self._trim_buffer_prefetch_full_head(
                    request, info, operation, full_match_len, hit_tokens
                )
                return self.buffer_pipeline.allocate_and_queue_prefetch(
                    operation, info, hit_tokens, aux_hit_tokens
                )
            aux_hit_tokens = hit_tokens
            allow_partial, min_tokens = self._k31_l3_alloc_rule(operation, info, hit_tokens)
            host_indices, alloc_len = cc.allocate_storage_hit(
                operation,
                hit_tokens,
                allow_partial=allow_partial,
                min_tokens=min_tokens,
                evict_host=self.evict_host,
            )
            if host_indices is None:
                self._k31_l3_note(request.rid, cls="host_capacity")
                self._finish_storage_prefetch(
                    request, fulfilled_tokens=0, reason="host_capacity"
                )
                self.revoke_pending_prefetch(request)
                self.storage_prefetch_retries.poll_miss(
                    request.rid, operation.storage_start + operation.storage_hit_count
                )
                self._log_storage_prefetch_deferred(
                    max(alloc_len, aux_hit_tokens), "host_capacity"
                )
                return True
            if not self._alloc_prefetch_aux_staging(info, aux_hit_tokens):
                # Same outcome as a KV shortfall: nothing stays staged.
                self._k31_l3_note(request.rid, cls="host_capacity", why="aux_staging")
                cc.append_host_mem_release(host_indices=host_indices)
                self._finish_storage_prefetch(
                    request, fulfilled_tokens=0, reason="host_capacity"
                )
                self.revoke_pending_prefetch(request)
                self.storage_prefetch_retries.poll_miss(
                    request.rid, operation.storage_start + operation.storage_hit_count
                )
                self._log_storage_prefetch_deferred(
                    max(alloc_len, aux_hit_tokens), "host_capacity"
                )
                return True

            self._resolve_storage_prefetch_tokens(
                request, hit_tokens - alloc_len, reason="host_capacity"
            )
            operation.storage_hit_count = alloc_len
            operation.hash_value = operation.hash_value[: alloc_len // self.page_size]
            operation.host_indices = host_indices
            self.ongoing_prefetch[request] = info._replace(host_indices=host_indices)
            cc.prefetch_buffer.put(operation)
            return True

        def _drain_and_alloc_storage_hit():
            # Parked hits first (FIFO fairness with retries; buffer only).
            if buffer_mode:
                parked = self.buffer_pipeline.pending_hit_allocs
                while parked:
                    if not _try_alloc_storage_hit(parked[0]):
                        break
                    parked.popleft()
            for operation in _drain_queue(cc.prefetch_hit_queue, n_storage_hit):
                if isinstance(operation, MambaStateRestoreOperation):
                    self._finish_mamba_state_restore(operation)
                    continue
                self._invalidate_absent_from_hit_query(operation)
                request = operation.handle
                hit_tokens = operation.storage_hit_count
                info = self.ongoing_prefetch.get(request)
                if info is None:
                    if hit_tokens > 0:
                        self.discard_storage_prefetch_accounting(request)
                    continue
                if hit_tokens > 0:
                    self._record_storage_prefetch_hit(request, hit_tokens)
                if operation.is_terminated():
                    self._k31_l3_note_query(
                        operation,
                        hit_tokens,
                        "terminated" if not operation.deadline_expired else "deadline",
                    )
                    # A storage miss can retry; a policy deadline cannot.
                    if hit_tokens > 0:
                        reason = None
                        if operation.deadline_expired:
                            reason = "deadline"
                        elif not self._storage_prefetch_meets_threshold(operation):
                            reason = "below_threshold"
                        self._finish_storage_prefetch(
                            request, fulfilled_tokens=0, reason=reason
                        )
                    # The published (rank-agreed) hit count is the L3 verdict;
                    # without this, store misses never reach l3_miss_tokens.
                    self._account_prefetch_outcome(operation, revoked=True)
                    if not operation.deadline_expired:
                        self.storage_prefetch_retries.poll_miss(request.rid)
                    self.revoke_pending_prefetch(request)
                    continue
                if self._k31_l3_below_threshold(operation, hit_tokens):
                    # Below-threshold hits are not worth the transfer.
                    self._k31_l3_note_query(
                        operation,
                        hit_tokens,
                        None if hit_tokens <= 0 else "gate",
                        None if hit_tokens <= 0 else "drain",
                    )
                    self._account_prefetch_outcome(operation, revoked=True)
                    self._finish_storage_prefetch(
                        request, fulfilled_tokens=0, reason="below_threshold"
                    )
                    if self._k31_l3_a165 is None:
                        self.storage_prefetch_retries.poll_miss(request.rid)
                    else:
                        self._k31_l3_a165_miss(request.rid)
                    self.revoke_pending_prefetch(request)
                    continue
                self._account_prefetch_outcome(operation, revoked=False)
                self._k31_l3_note_query(operation, hit_tokens)
                if self._k31_l3_a165 is not None:
                    self._k31_l3_a165_hit(request.rid)
                # A parked hit keeps its turn: a newer hit must not take the
                # staging or anchor budget the parked head is waiting for.
                parked_ahead = buffer_mode and bool(
                    self.buffer_pipeline.pending_hit_allocs
                )
                if parked_ahead or not _try_alloc_storage_hit(operation):
                    # Counted once at first parking, not per retry tick.
                    self._prefetch_outcome_stats["declined_rate_limited"] += 1
                    self.buffer_pipeline.pending_hit_allocs.append(operation)

        def _drain_ack_prefetch():
            for ack in _drain_queue(cc.ack_prefetch_queue, n_ack_prefetch):
                operation = ack.operation
                info = self.ongoing_prefetch.get(operation.handle)
                is_current = info is not None and info.operation is operation
                if ack.completed_tokens is not None:
                    if is_current:
                        assert operation.completed_tokens <= ack.completed_tokens
                        operation.completed_tokens = ack.completed_tokens
                if ack.pool_hits is not None:
                    if is_current:
                        operation.pool_storage_result.update_extra_pool_hit_pages(
                            ack.pool_hits
                        )
                        operation.pool_transfers_done = True
                if ack.completed_req:
                    if is_current:
                        # check_prefetch_progress() is not called for this rid yet.
                        # Let us insert the prefetch result into the radix tree.
                        self._handle_prefetch_result(operation)
                    if operation.ack_releases_incomplete_host_indices:
                        cc.append_host_mem_release(
                            operation.host_indices[operation.completed_tokens :],
                            (
                                operation.pool_transfers
                                if not operation.pool_transfers_done
                                else None
                            ),
                        )

        def _drain_backup():
            drained = 0
            n = n_backup
            if write_back is not None and n:
                # A write-back wait inside this drain took acks off the queue
                # front; they count against the n agreed before it.
                n = max(0, n - (write_back.acks_taken - acks_taken_at_entry))
            write_back_acks = []
            for operation in _drain_queue(
                cc.ack_backup_queue, n, timed=pmicro_hoststats.ON
            ):
                if (
                    operation.id in self._l3_tombstone_quarantined_ops
                    or getattr(operation, "l3_tombstone_quarantined", False)
                ):
                    raise RuntimeError(
                        "Refusing to release a quarantined Mamba storage source"
                    )
                drained += 1
                tombstone = (
                    self._l3_tombstone_pending.pop(operation.id, None)
                    if self._l3_tombstone_pending
                    else None
                )
                if tombstone is not None:
                    # Every rank takes this ACK at the same step: unpin and free now.
                    self._check_mamba_tombstone_ack(operation, operation.id)
                    node_id, lock_params = self.ongoing_backup.pop(operation.id)
                    self.dec_host_lock_ref(node_id, lock_params)
                    # A hit since the write may have revived it: then it stays.
                    self._finish_mamba_tombstone(tombstone, revived_ok=True)
                    continue
                if buffer_mode:
                    # Storage write acked: free the staging.
                    self.buffer_pipeline.finish_storage_write_ack(operation.id)
                else:
                    entry = self.ongoing_backup.pop(operation.id, None)
                    if entry is not None:
                        node_id, lock_params = entry
                        self.dec_host_lock_ref(node_id, lock_params)
                    if write_back is not None:
                        write_back_acks.append(operation)
                    if (
                        self._l3_tier_final is not None
                        and (
                            operation.id in self._write_behind_inflight
                            or operation.id in self._write_behind_mamba_inflight
                        )
                    ):
                        self._l3_tier_final.written_tokens += operation.completed_tokens
                    acked_tokens = self._write_behind_inflight.pop(operation.id, None)
                    if acked_tokens and self._l3_wb_ack_credit:
                        # Rank-replicated (issued) count, not completed_tokens.
                        self._write_behind_clean_tokens += acked_tokens
                    self._write_behind_mamba_inflight.pop(operation.id, None)
                    # Added unconditionally: completed_tokens can diverge across ranks on
                    # backend failure and a divergent belief desyncs the rank collectives.
                    if operation.hash_value:
                        self.storage_existence_cache.pool(PoolName.KV).add(
                            operation.hash_value
                        )
                    for transfer in operation.pool_transfers or ():
                        if transfer.keys:
                            self.storage_existence_cache.pool(transfer.name).add(
                                transfer.keys
                            )
                if (
                    log_metrics
                    and self.enable_storage_metrics
                    and self.storage_metrics_collector is not None
                ):
                    self.storage_metrics_collector.log_backuped_tokens(
                        operation.completed_tokens
                    )
            if self._l3_ack_lag_steps:
                self._l3_ack_removed += drained
            if write_back_acks:
                # n is None only on the unsynchronized detach/shutdown drain.
                write_back.on_backup_acks(write_back_acks, synced=n is not None)
            return drained

        def _drain_release():
            host_indices_list = []
            released_tokens = 0
            for host_indices in _drain_queue(cc.host_mem_release_queue, n_release):
                host_indices_list.append(host_indices)
                released_tokens += len(host_indices)
            if host_indices_list:
                cc.mem_pool_host.free(torch.cat(host_indices_list, dim=0))
            return len(host_indices_list), released_tokens

        def _drain_extra_release():
            drained: dict[PoolName, tuple[int, int]] = {}
            if not extra_release_counts:
                return drained
            for pool_name, limit in extra_release_counts.items():
                release_queue = cc.extra_host_mem_release_queues.get(pool_name)
                if release_queue is None:
                    continue
                host_indices_list = []
                released_tokens = 0
                for host_indices in _drain_queue(release_queue, limit):
                    host_indices_list.append(host_indices)
                    released_tokens += len(host_indices)
                if host_indices_list:
                    cc.mem_pool_host.free(
                        torch.cat(host_indices_list, dim=0), pool=pool_name
                    )
                drained[pool_name] = (len(host_indices_list), released_tokens)
            return drained

        _drain_and_alloc_storage_hit()
        _drain_ack_prefetch()
        _drain_backup()
        _drain_release()
        _drain_extra_release()

    def drain_storage_control_queues(self) -> None:
        cc = self.cache_controller
        extra_release_queues = getattr(cc, "extra_host_mem_release_queues", {})
        extra_pool_names = list(extra_release_queues)
        local_qsize_list = [
            cc.prefetch_hit_queue.qsize(),
            cc.ack_prefetch_queue.qsize(),
            cc.ack_backup_queue.qsize(),
            cc.host_mem_release_queue.qsize(),
            *[
                extra_release_queues[pool_name].qsize()
                for pool_name in extra_pool_names
            ],
        ]
        qsizes = torch.tensor(
            local_qsize_list,
            dtype=torch.int,
        )
        self._all_reduce(qsizes, torch.distributed.ReduceOp.MIN)
        qsize_list = list(map(int, qsizes.tolist()))
        n_storage_hit, n_ack_prefetch, n_backup, n_release = qsize_list[:4]
        extra_release_counts = {
            pool_name: count
            for pool_name, count in zip(extra_pool_names, qsize_list[4:])
        }
        self._drain_storage_control_queues_impl(
            n_storage_hit=n_storage_hit,
            n_ack_prefetch=n_ack_prefetch,
            n_backup=n_backup,
            n_release=n_release,
            extra_release_counts=extra_release_counts,
            log_metrics=True,
        )

    def drain_storage_control_queues_local(self) -> None:
        """Drain the storage control queues without cross-rank synchronization.

        For the detach / shutdown path, where best-effort cleanup matters more than
        keeping the drained counts identical across ranks. The prefetch-hit queue is
        deliberately skipped: servicing it would allocate host pages for a prefetch
        that can no longer complete.
        """
        cc = self.cache_controller
        # The storage queues are created by the controller when the storage threads
        # start, so they are still None when a backend was never attached.
        if cc is None or cc.prefetch_hit_queue is None:
            return
        self._drain_storage_control_queues_impl(
            n_storage_hit=0,
            n_ack_prefetch=0,
            n_backup=None,
            n_release=None,
            extra_release_counts={
                name: None for name in cc.extra_host_mem_release_queues
            },
            log_metrics=False,
        )
        self._reset_ack_lag()

    # ---- HiCache: Storage backend lifecycle (delegated) ----

    def attach_storage_backend(
        self,
        storage_backend: str,
        storage_backend_extra_config_json: Optional[str] = None,
        served_model_name: Optional[str] = None,
        hicache_storage_prefetch_policy: Optional[str] = None,
        hicache_write_policy: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Attach (enable) the HiCache storage backend at runtime."""
        if self._storage_attachment is None:
            return (
                False,
                "HiCache is not initialized; launch with "
                "--enable-hierarchical-cache to attach a storage backend.",
            )
        # Storage threads read host rows on the CPU, after no stream wait.
        self._k31_wb_async_quiesce()
        return self._storage_attachment.attach(
            storage_backend=storage_backend,
            storage_backend_extra_config_json=storage_backend_extra_config_json,
            served_model_name=served_model_name,
            hicache_storage_prefetch_policy=hicache_storage_prefetch_policy,
            hicache_write_policy=hicache_write_policy,
        )

    def detach_storage_backend(self) -> tuple[bool, str]:
        """Detach (disable) the HiCache storage backend at runtime."""
        if self._storage_attachment is None:
            return False, "HiCache storage backend is not initialized."
        return self._storage_attachment.detach()

    def shutdown(self) -> None:
        """Best-effort auto-detach of the storage backend on process shutdown."""
        if self._storage_write_back is not None:
            try:
                self._storage_write_back.finish(reason="exit")
            except Exception:
                logger.exception("HiCache L3 write-back: final stats failed.")
        if self._l3_tier_final is not None:
            try:
                self._l3_tier_final.finish(reason="exit")
            except Exception:
                logger.exception("HiCache L3 write-on-host-evict: final stats failed.")
        if self._storage_attachment is not None:
            self._storage_attachment.shutdown()

    def clear_storage_backend(self) -> bool:
        if self._storage_attachment is None:
            return False
        ok = self._storage_attachment.clear()
        if ok:
            # L3 is empty now: every storage-presence belief is stale, and a
            # retained positive would skip that page's backup forever.
            self.storage_existence_cache.clear()
        return ok

    # ---- HiCache: Async Event Management ----

    def _init_ack_lag(self) -> None:
        # Only PP0 of a cache-mode pipeline: its counts are the ones relayed down.
        ack_lag = max(0, envs.SGLANG_HICACHE_L3_ACK_LAG_STEPS.get())
        if (
            ack_lag
            and self.pp_size > 1
            and self.pp_rank == 0
            and self.host_memory_mode != "buffer_only"
        ):
            self._l3_ack_lag_steps = ack_lag
            self._l3_ack_lag_hist = deque(maxlen=ack_lag + 1)
            logger.info(
                "HiCache L3: PP0 publishes storage write acks %d steps after they "
                "are ready (SGLANG_HICACHE_L3_ACK_LAG_STEPS).",
                ack_lag,
            )

    def _reset_ack_lag(self) -> None:
        # The queue was emptied or replaced: restart the cumulative counts at it.
        if self._l3_ack_lag_hist is not None:
            self._l3_ack_lag_hist.clear()
            self._l3_ack_removed = 0

    def _lag_backup_ack_count(self, ready: int) -> int:
        """SGLANG_HICACHE_L3_ACK_LAG_STEPS: the ack_backup_queue count to publish.

        The queue is FIFO and every removal is counted, so ready + removed is the
        cumulative number of acks that ever became ready here. Publishing that
        cumulative from D steps ago minus removed releases only acks ready for at
        least D steps; later PP stages issued the same puts at the same step and
        drain this same relayed count, so their q.get() rarely blocks.
        """
        hist = self._l3_ack_lag_hist
        hist.append(ready + self._l3_ack_removed)
        if len(hist) < hist.maxlen:
            return 0
        return max(0, min(hist[0] - self._l3_ack_removed, ready))

    def _count_ready_acks(self, ack_queue) -> int:
        ready_count = 0
        for ack in ack_queue:
            if not ack.finish_event.query():
                break
            ready_count += 1
        return ready_count

    # SGLANG_K31_PF_HOSTCOLL_FUSE: this pass's ready counts, reduced on the prefill pass row
    # (disaggregation/prefill.py _PrefillHostCollFuse); consumed once by the next sync.
    _k31_hc_fused = None

    def k31_hc_ready_row(self) -> tuple[list, tuple]:
        """This rank's gloo/MIN ready-count row of _sync_hicache_ready_counts, and what
        k31_hc_set_fused needs to finish it. Single stage, controller present."""
        cc = self.cache_controller
        extra_release_queues = getattr(cc, "extra_host_mem_release_queues", {})
        extra_pool_names = tuple(extra_release_queues) if self.enable_storage else ()
        write_acks = self._count_ready_acks(cc.ack_write_queue)
        load_acks = self._count_ready_acks(cc.ack_load_queue)
        storage_queue_sizes = (
            (
                cc.prefetch_hit_queue.qsize(),
                cc.ack_prefetch_queue.qsize(),
                cc.ack_backup_queue.qsize(),
                cc.host_mem_release_queue.qsize(),
                *(extra_release_queues[name].qsize() for name in extra_pool_names),
            )
            if self.enable_storage
            else ()
        )
        digest = self.tree_core.write_back_duplicate_reclaim_digest
        walk_vote = self._k31_l3_vote_carrier()
        row = [
            write_acks,
            load_acks,
            *storage_queue_sizes,
            digest,
            -digest,
            *(walk_vote.vote_fields() if walk_vote is not None else ()),
        ]
        ctx = (
            extra_pool_names,
            digest,
            walk_vote,
            time.perf_counter() if walk_vote is not None else 0.0,
            cc.ack_write_queue[:write_acks],
            cc.ack_load_queue[:load_acks],
        )
        return row, ctx

    def k31_hc_set_fused(self, reduced, ctx: tuple, carrier_ms: float) -> None:
        """Check the reduced row as the sync does and keep it for the next sync."""
        extra_pool_names, digest, walk_vote, t_vote, write_snap, load_snap = ctx
        count_values = list(map(int, reduced))
        vote = None
        if walk_vote is not None:
            n = _K31L3Walk.VOTE_FIELDS
            vote = count_values[-n:]
            del count_values[-n:]
        assert digest == count_values[-2] and digest == -count_values[-1], (
            "write_back duplicate-reclaim victims diverged across PP/TP ranks"
        )
        self._k31_hc_fused = (
            write_snap[: count_values[0]],
            load_snap[: count_values[1]],
            tuple(count_values[2:-2]),
            extra_pool_names,
            walk_vote,
            vote,
            t_vote,
            carrier_ms,
        )

    def _k31_hc_take_fused(self) -> tuple[int, int, tuple[int, ...], tuple]:
        fused, self._k31_hc_fused = self._k31_hc_fused, None
        write_agreed, load_agreed, sizes, pools, walk_vote, vote, t_vote, ms = fused
        cc = self.cache_controller
        # An agreed ack a blocking write_back drain consumed since the row is not popped
        # again: count only the agreed acks still at the queue head, in order.
        write_acks = _k31_hc_still_queued(cc.ack_write_queue, write_agreed)
        load_acks = _k31_hc_still_queued(cc.ack_load_queue, load_agreed)
        if walk_vote is not None:
            walk_vote.take_vote_min(vote, t_carrier=t_vote, carrier_ms=ms)
        return write_acks, load_acks, sizes, pools

    def _sync_hicache_ready_counts(
        self,
    ) -> tuple[int, int, tuple[int, ...], tuple[PoolName, ...]]:
        if self._k31_hc_fused is not None:
            return self._k31_hc_take_fused()
        cc = self.cache_controller
        extra_release_queues = getattr(cc, "extra_host_mem_release_queues", {})
        extra_pool_names = tuple(extra_release_queues) if self.enable_storage else ()
        if cc is None or (self.pp_rank > 0 and self.host_memory_mode != "buffer_only"):
            write_acks = 0
            load_acks = 0
            wa_acks = 0
            # Zero placeholders shaped like PP0's slots: _pp_sync hands the
            # received tensor back in place, so all ranks must build the same
            # length or PP1+ would recv into a mismatched buffer.
            storage_queue_sizes = (
                (0,) * (4 + len(extra_pool_names)) if self.enable_storage else ()
            )
        else:
            write_acks = self._count_ready_acks(cc.ack_write_queue)
            load_acks = self._count_ready_acks(cc.ack_load_queue)
            wa_acks = (
                self._write_ahead_publish_count() if self._device_write_ahead else 0
            )
            storage_queue_sizes = (
                (
                    cc.prefetch_hit_queue.qsize(),
                    cc.ack_prefetch_queue.qsize(),
                    cc.ack_backup_queue.qsize(),
                    cc.host_mem_release_queue.qsize(),
                    *(extra_release_queues[name].qsize() for name in extra_pool_names),
                )
                if self.enable_storage
                else ()
            )
            if self._l3_ack_lag_steps and storage_queue_sizes:
                lagged = self._lag_backup_ack_count(storage_queue_sizes[2])
                storage_queue_sizes = (
                    storage_queue_sizes[:2] + (lagged,) + storage_queue_sizes[3:]
                )

        # Piggybacked TP check: [digest, -digest] MIN-reduces to [min, -max],
        # equal iff reclaim victim order matched on every rank.
        digest = self.tree_core.write_back_duplicate_reclaim_digest
        # The write-ahead slot exists only when the flag is on (on every rank).
        head = [write_acks, load_acks] + ([wa_acks] if self._device_write_ahead else [])
        n_head = len(head)
        # Victim-L3 rev13 walk vote (ride mode): trailing fields on every rank while engaged.
        walk_vote = self._k31_l3_vote_carrier()
        t_vote = time.perf_counter() if walk_vote is not None else 0.0
        exchange = self._shm_count_exchange()
        if exchange is not None:
            values = [*head, *storage_queue_sizes, *fold_u64(digest)]
            if walk_vote is not None:
                values.append(walk_vote.vote_packed())
            # Storage adds a count per extra host pool; a row wider than the table
            # takes the gloo reduce below.
            if len(values) <= exchange.width:
                t_coll = time.perf_counter()
                rows = exchange.allgather(values)
                if walk_vote is not None:
                    walk_vote.take_vote_rows(
                        [row[-1] for row in rows],
                        t_carrier=t_vote,
                        carrier_ms=(time.perf_counter() - t_coll) * 1e3,
                    )
                    rows = [row[:-1] for row in rows]
                assert all(row[-2:] == rows[0][-2:] for row in rows), (
                    "write_back duplicate-reclaim victims diverged across TP ranks"
                )
                mins = [min(col) for col in zip(*rows)]
                self._wa_ready_count = mins[2] if self._device_write_ahead else 0
                return mins[0], mins[1], tuple(mins[n_head:-2]), extra_pool_names
        ready_counts = torch.tensor(
            [
                *head,
                *storage_queue_sizes,
                digest,
                -digest,
                *(walk_vote.vote_fields() if walk_vote is not None else ()),
            ],
            dtype=torch.int64,
            device="cpu",
        )
        t_coll = time.perf_counter()
        if self.host_memory_mode == "buffer_only" and self.pp_size > 1:
            self._all_reduce_attn_groups(ready_counts, torch.distributed.ReduceOp.MIN)
        else:
            self._all_reduce(ready_counts, torch.distributed.ReduceOp.MIN)

        count_values = list(map(int, ready_counts.tolist()))
        if walk_vote is not None:
            n = _K31L3Walk.VOTE_FIELDS
            walk_vote.take_vote_min(
                count_values[-n:],
                t_carrier=t_vote,
                carrier_ms=(time.perf_counter() - t_coll) * 1e3,
            )
            del count_values[-n:]
        assert digest == count_values[-2] and digest == -count_values[-1], (
            "write_back duplicate-reclaim victims diverged across PP/TP ranks"
        )
        self._wa_ready_count = count_values[2] if self._device_write_ahead else 0
        return (
            count_values[0],
            count_values[1],
            tuple(count_values[n_head:-2]),
            extra_pool_names,
        )

    def _shm_count_exchange(self) -> Optional[ShmTagExchange]:
        # Only the single-group, single-stage layout; anything else keeps the gloo reduce.
        if self.pp_size > 1 or self.cache_controller is None:
            return None
        groups = [
            g
            for g in (self.attn_cp_group, self.attn_tp_group)
            if g is not None and torch.distributed.get_world_size(group=g) > 1
        ]
        if len(groups) > 1:
            return None
        group = (
            groups[0] if groups else (self.tp_group if self.tp_world_size > 1 else None)
        )
        # Across hosts the leaders' all_gather beats an all-rank gloo reduce (measured at TP8);
        # the request broadcast stays on gloo there, a one-source broadcast does not gain.
        return get_shm_exchange(group, "hicache", multihost=True)

    def _is_pd_prefill_write_back(self) -> bool:
        cc = self.cache_controller
        return (
            cc is not None
            and cc.write_policy == "write_back"
            and self._wb_evict_pd_prefill
        )

    def _wb_evict_relaxed_fence(self) -> bool:
        """Whether a Full-leaf write-back eviction may fence its D2H on the
        in-flight forward's start event instead of on the whole forward.

        On a PD prefill server the in-flight forward writes only its own
        requests' pages and state slots; the only tree nodes among them belong
        to a chunked request's checkpoint, which holds the Full lock on its path.
        A Full-leaf victim has no Full lock, and its backup chain (the leaf, its
        unbacked ancestors and their SWA window) cannot descend from that
        checkpoint, so all its KV and state were written by earlier forwards.
        Internal SWA/Mamba state backups keep the full fence: an older SWA
        window of the in-flight checkpoint is evictable.
        """
        return (
            self._is_pd_prefill_write_back()
            and envs.SGLANG_HICACHE_WB_EVICT_RELAXED_FENCE.get()
            and self.cache_controller.forward_start_event is not None
        )

    def _backup_full_leaf_for_write_back(self, backup_kv: BackupKV) -> int:
        """Back up a Full-leaf victim's chain and wait for the copy."""
        stream = self._wb_evict_overlap_stream(backup_kv)
        with (
            contextlib.nullcontext() if stream is None else device_module.stream(stream)
        ):
            written = self._execute_and_commit_kv_backup(backup_kv, write_back=True)
            if written > 0:
                self.writing_check(write_back=True, relaxed_fence=True)
        return written

    def _backup_full_leaf_batched(self, backup_kv: BackupKV) -> int:
        """Queue a Full-leaf victim's chain backup without waiting for the copy;
        the walk waits once in _wb_batch_flush before it returns.

        The caller demotes the victim right away, so the walk sees the same
        victims and frees as the per-victim path. Its device slots go back to
        the allocator before the copy lands, which is safe because the walk
        writes no device memory and nothing allocates before the flush. The
        chain stays host-locked until the flush: host eviction for a later
        victim cannot reclaim these host slots and hand them to a second copy
        in the same merged transfer. A chain holding host-only aux state is not
        locked (the lock would reorder that state's host LRU); its backup waits
        at once, as on the per-victim path, and lands the queued copies too.
        """
        stream = self._wb_evict_overlap_stream(backup_kv)
        if self._wb_batch_locks and stream is not self._wb_batch_stream:
            self._wb_batch_flush()
        while True:
            with (
                contextlib.nullcontext()
                if stream is None
                else device_module.stream(stream)
            ):
                written = self._execute_and_commit_kv_backup(
                    backup_kv, write_back=True
                )
            if written > 0 or not self._wb_batch_locks:
                break
            # Queued victims may hold the host space: land them, retry once.
            if not pmicro_hoststats.ON:
                self._wb_batch_flush()
                continue
            l3_blocked = self._pmicro_l3_pending() > 0
            t0 = time.perf_counter()
            self._wb_batch_flush()
            pmicro_hoststats.note_host_wait(time.perf_counter() - t0, l3_blocked)
        if written > 0:
            self._wb_batch_stream = stream
            self._wb_batch_stats[1] += 1
            # Every node whose host slots the queued copy writes: the chain and
            # the nodes its component (Mamba) transfers cover.
            lock_ids = list(backup_kv.node_ids)
            for chain_node_id in backup_kv.node_ids:
                pending = self.ongoing_write_through.get(chain_node_id)
                if pending is not None:
                    lock_ids.extend(pending.publish_node_ids)
            lock_ids = list(dict.fromkeys(lock_ids))
            if any(map(self._has_host_only_aux_state, lock_ids)):
                # A host lock takes host-only aux state out of its host LRU and
                # the release puts it back as most recent, so a stale ancestor
                # state would outlive its descendants; wait now, unlocked.
                self._wb_batch_stats[2] += 1
                self._wb_batch_flush(force=True)
                return written
            for lock_id in lock_ids:
                params = self.inc_host_lock_ref(lock_id).to_dec_params()
                self._wb_batch_locks.append((lock_id, params))
        return written

    def _has_host_only_aux_state(self, node_id: NodeId) -> bool:
        return any(
            ct != BASE_COMPONENT_TYPE
            and self.tree_core.component_has_host_value_only(node_id, ct)
            for ct in self.tree_components
        )

    def _wb_batch_flush(self, force: bool = False) -> None:
        """Submit the walk's queued backups as one transfer, wait for it, then
        release the victims' host locks."""
        locks = self._wb_batch_locks
        if not locks and not force:
            return
        stream = self._wb_batch_stream
        self._wb_batch_locks = []
        self._wb_batch_stream = None
        try:
            with (
                contextlib.nullcontext()
                if stream is None
                else device_module.stream(stream)
            ):
                self.writing_check(write_back=True, relaxed_fence=True)
        finally:
            for node_id, params in locks:
                self.dec_host_lock_ref(node_id, params)
        stats = self._wb_batch_stats
        stats[0] += 1
        if stats[0] % 1024 == 0:
            logger.info(
                "HiCache write_back eviction batch: %d waits, %.1f victims per wait, "
                "%d victims waited unlocked (host-only aux state).",
                stats[0],
                stats[1] / stats[0],
                stats[2],
            )

    def _wb_overlap_sync_watermark(self) -> None:
        # Node ids only grow: at the first look after a WAR barrier, every id
        # seen so far belongs to a node created before that barrier.
        seq = self.cache_controller.war_barrier_seq
        if seq != self._wb_overlap_barrier_seq:
            self._wb_overlap_barrier_seq = seq
            self._wb_overlap_watermark = self._wb_overlap_max_seen_id

    def _wb_overlap_observe(self, node_id: Optional[NodeId]) -> None:
        if not isinstance(node_id, int) or not self._is_pd_prefill_write_back():
            return
        self._wb_overlap_sync_watermark()
        self._wb_overlap_max_seen_id = max(self._wb_overlap_max_seen_id, node_id)

    def _wb_overlap_chain_is_fresh(self, node_ids: Sequence[NodeId]) -> bool:
        """Whether a chain node may hold a device value written after the latest
        WAR barrier: a node created since (insert, split head) has an id above
        the watermark, and a split tail gets a new parent. Nodes not seen before
        the barrier count as fresh."""
        node_ids = list(node_ids)
        if not node_ids:
            return True
        self._wb_overlap_sync_watermark()
        watermark = self._wb_overlap_watermark
        paths = self.tree_core.collect_path_info(node_ids)
        for node_id, path in zip(node_ids, paths):
            if not path or path[-1].node_id != node_id:
                return True
            if node_id > watermark or path[-1].parent_id > watermark:
                return True
        return False

    def _wb_evict_overlap_stream(self, backup_kv: BackupKV) -> Optional[torch.Stream]:
        """The private stream a relaxed Full-leaf backup runs on after a WAR
        barrier, or None to stay on the current stream.

        After the barrier the schedule stream waits on the in-flight forward, and
        an L2 transfer started there (it records its start event on the current
        stream) would wait for that forward too. The private stream waits only on
        ``forward_start_event`` and ``war_barrier_event``, then builds the
        transfer indices, so every device tensor the backup reads must have been
        produced before those events. Inserts and splits after the barrier copy
        node values on the schedule stream, behind the forward, so a chain with
        such a node (_wb_overlap_chain_is_fresh) stays on the current stream.
        SWA trees and page-relocating allocators are out of scope.
        """
        if not self._wb_evict_relaxed_fence():
            return None
        cc = self.cache_controller
        if not cc.war_barrier_after_forward or cc.war_barrier_event is None:
            return None
        counts = self._wb_overlap_counts
        if not self._wb_overlap_in_scope:
            counts["scope"] += 1
            return None
        if self._wb_overlap_chain_is_fresh(backup_kv.node_ids):
            counts["fresh"] += 1
            stream = None
        else:
            counts["overlap"] += 1
            stream = self._wb_overlap_get_stream(cc)
            stream.wait_event(cc.forward_start_event)
            stream.wait_event(cc.war_barrier_event)
        if sum(counts.values()) % 1024 == 0:
            logger.info(
                "HiCache write_back eviction overlap: %d overlapped, "
                "%d fenced (fresh chain), %d out of scope.",
                counts["overlap"],
                counts["fresh"],
                counts["scope"],
            )
        return stream

    def _wb_overlap_get_stream(self, cc: HybridCacheController) -> torch.Stream:
        if self._wb_overlap_stream is not None:
            return self._wb_overlap_stream
        engine = cc.l2_transfer_engine
        redrawn = []
        if is_cuda() or is_hip():
            from sglang.srt.managers.utils import allocate_distinct_stream

            # Pooled streams can alias: an L2 stream that is the schedule or
            # forward stream would queue the copy behind the forward.
            scheduler_streams = [device_module.current_stream()]
            if cc.write_fence_stream is not None:
                scheduler_streams.append(cc.write_fence_stream)
            scheduler_handles = {s.cuda_stream for s in scheduler_streams}

            def avoid(*extra):
                l2 = [engine.device_to_host_stream, engine.index_stream]
                return scheduler_streams + l2 + list(extra)

            if engine.device_to_host_stream.cuda_stream in scheduler_handles:
                engine.device_to_host_stream = allocate_distinct_stream(
                    device_module, avoid()
                )
                redrawn.append("device_to_host_stream")
            if engine.index_stream.cuda_stream in scheduler_handles:
                engine.index_stream = allocate_distinct_stream(device_module, avoid())
                redrawn.append("index_stream")
            stream = allocate_distinct_stream(
                device_module, avoid(engine.host_to_device_stream)
            )
        else:
            stream = device_module.Stream()
        self._wb_overlap_stream = stream
        logger.info(
            "HiCache write_back eviction: Full-leaf backups after a WAR barrier "
            "use a private stream (redrawn L2 streams: %s).",
            ", ".join(redrawn) or "none",
        )
        return stream

    def _flush_queued_writes_fenced(self) -> None:
        # Writes queued before eviction (insert-time backups) keep the full
        # fence; the relaxed submit must not carry them.
        cc = self.cache_controller
        if cc is not None and cc.write_queue:
            cc.start_writing()

    def writing_check(
        self,
        write_back: bool = False,
        finish_count: Optional[int] = None,
        relaxed_fence: bool = False,
    ) -> None:
        """Poll write-through completions. Only Full-leaf eviction passes
        ``relaxed_fence`` (see _wb_evict_relaxed_fence)."""
        cc = self.cache_controller
        if cc is None:
            return

        if write_back:
            t0 = time.perf_counter() if self._k31_wb_stamp else None
            # Blocking: submit what is still queued, then wait for every ack.
            fence_event = None
            if relaxed_fence and self._wb_evict_relaxed_fence():
                fence_event = cc.forward_start_event
                if not self._wb_evict_relaxed_fence_logged:
                    self._wb_evict_relaxed_fence_logged = True
                    logger.info(
                        "HiCache write_back eviction: relaxed D2H fence for "
                        "Full-leaf victims (SGLANG_HICACHE_WB_EVICT_RELAXED_FENCE)."
                    )
            cc.start_writing(fence_event=fence_event)
            t_wait = (
                time.perf_counter()
                if pmicro_hoststats.ON and self.ongoing_write_through
                else None
            )
            k31_stream = self._k31_wb_async_stream(cc)
            if k31_stream is not None:
                # K31 SGLANG_K31_WB_ASYNC_ACK=1: the same acks in the same order,
                # ordered on the GPU instead of waited for on the host.
                self._k31_ack_write_back_async(cc, k31_stream)
            else:
                while self.ongoing_write_through:
                    for ack in cc.ack_write_queue:
                        with pp_bubble_diag.wait("ack_sync.write_flush"):
                            ack.finish_event.synchronize()
                        for ack_id in ack.node_ids:
                            if ack_id in self.ongoing_write_through:
                                self._finish_write_through_ack(ack_id)
                        self._log_write_ack_metrics(ack)
                    cc.ack_write_queue.clear()
                    assert len(self.ongoing_write_through) == 0
            if t_wait is not None:
                pmicro_hoststats.OPS["evict_wait"].add(time.perf_counter() - t_wait)
            if t0 is not None:
                self._k31_wb_stamp_add(time.perf_counter() - t0, k31_stream is not None)
            return

        if finish_count is None:
            # Every rank must enter the all_reduce below; ongoing_write_through can
            # diverge across ranks (e.g. write_backup returning 0 on a subset).
            finish_count = 0
            if self.pp_rank == 0:
                finish_count = self._count_ready_acks(cc.ack_write_queue)
            finish_count_tensor = torch.tensor(
                finish_count, dtype=torch.int, device="cpu"
            )
            self._all_reduce(finish_count_tensor, torch.distributed.ReduceOp.MIN)
            finish_count = finish_count_tensor.item()

        # Process completed acks
        while finish_count > 0:
            ack = cc.ack_write_queue.pop(0)
            with pp_bubble_diag.wait("ack_sync.write"):
                ack.finish_event.synchronize()
            for ack_id in ack.node_ids:
                self._finish_write_through_ack(ack_id)
            self._log_write_ack_metrics(ack)
            finish_count -= 1

    def _log_write_ack_metrics(self, ack: HiCacheAck) -> None:
        """Record D->H backup volume and duration for a completed write ack."""
        if self.metrics_collector is None:
            return
        for pool, num_tokens in (ack.num_tokens_by_pool or {}).items():
            if num_tokens > 0:
                self.metrics_collector.increment_backup_num_tokens(
                    num_tokens=num_tokens, pool=pool
                )
        if ack.num_bytes > 0:
            self.metrics_collector.increment_backup_num_bytes(ack.num_bytes)
        if ack.timing_enabled:
            duration_ms = ack.start_event.elapsed_time(ack.finish_event)
            self.metrics_collector.observe_backup_duration(duration_ms / 1000.0)

    def loading_check(self, finish_count: Optional[int] = None) -> None:
        """Poll load-back completions."""
        cc = self.cache_controller
        if cc is None:
            return
        if finish_count is None:
            # Every rank must enter the all_reduce below; ongoing_load_back can
            # diverge across ranks.
            finish_count = 0
            if self.pp_rank == 0:
                finish_count = self._count_ready_acks(cc.ack_load_queue)
            # Piggybacked TP check: [digest, -digest] MIN-reduces to [min, -max],
            # equal iff reclaim victim order matched on every rank.
            digest = self.tree_core.write_back_duplicate_reclaim_digest
            sync_tensor = torch.tensor(
                [finish_count, digest, -digest], dtype=torch.int64, device="cpu"
            )
            self._all_reduce(sync_tensor, torch.distributed.ReduceOp.MIN)
            finish_count = int(sync_tensor[0].item())
            assert sync_tensor[1].item() == -sync_tensor[2].item(), (
                "write_back duplicate-reclaim victims diverged across TP ranks"
            )

        while finish_count > 0:
            ack = cc.ack_load_queue.pop(0)
            with pp_bubble_diag.wait("ack_sync.load"):
                ack.finish_event.synchronize()
            for ack_id in ack.node_ids:
                if (
                    self.buffer_pipeline is not None
                    and self.buffer_pipeline.try_finish_load_back(ack_id)
                ):
                    continue
                node, lock_params, host_lock_params = self.ongoing_load_back.pop(ack_id)
                self.dec_lock_ref(node, lock_params)
                self.dec_host_lock_ref(node, host_lock_params)
                # Unpin the loaded nodes; host copies stay as reclaimable duplicates.
                self.tree_core.finish_load_back(node)

            if self.metrics_collector is not None:
                for pool, num_tokens in (ack.num_tokens_by_pool or {}).items():
                    if num_tokens > 0:
                        self.metrics_collector.increment_load_back_num_tokens(
                            num_tokens=num_tokens, pool=pool
                        )
                if ack.num_bytes > 0:
                    self.metrics_collector.increment_load_back_num_bytes(ack.num_bytes)
                if ack.timing_enabled:
                    duration_ms = ack.start_event.elapsed_time(ack.finish_event)
                    self.metrics_collector.observe_load_back_duration(
                        duration_ms / 1000.0
                    )
            finish_count -= 1

    # ---- HiCache: Scheduler Entry Points ----

    @rank_consensus(same_params=["params.host_hit_length"])
    def init_load_back(
        self,
        params: InitLoadBackParams,
    ) -> Optional[tuple[int, NodeId]]:
        """Only buffer mode returns None: its admission retries without
        committing a load."""
        if self.buffer_pipeline is not None:
            return self.buffer_pipeline.init_load_back(params)
        best_match_node_id = params.best_match_node
        mem_quota = params.mem_quota
        req = params.req
        assert req is not None
        if self.linker is not None and self.linker.has_hit(req.rid):
            return self.linker.load_back(req)
        last_best_match_device_node_id = req.last_node

        if (
            self.tree_core.is_full_device_evicted(best_match_node_id)
            or params.host_hit_length > 0
            or (
                req is not None
                and (req.swa_host_hit_length > 0 or req.mamba_host_hit_length > 0)
            )
        ):
            with pp_bubble_diag.admit_sub("load_back"):
                loaded = self.load_back(best_match_node_id, mem_quota, req=req)
            if loaded:
                new_indices = self.tree_core.collect_full_device_indices(
                    best_match_node_id, last_best_match_device_node_id
                )
                if new_indices.numel() == 0:
                    return 0, last_best_match_device_node_id

                logger.debug(
                    "init_load_back success: loaded %d tokens for node %d",
                    len(new_indices),
                    best_match_node_id,
                )
                tail = req.kv.prompt_tail if self._prompt_tail is not None else None
                if tail is not None and tail.from_host and tail.page is not None:
                    # The request takes the leaf's tail from its own page, not the leaf.
                    assert len(new_indices) >= params.host_hit_length
                    return params.host_hit_length, best_match_node_id
                return len(new_indices), best_match_node_id

        return 0, last_best_match_device_node_id

    def load_back_is_cache_owned(self) -> bool:
        # Linker-loaded slots stay request-owned until the load succeeds.
        # Keep cache_protected_len unchanged so failed loads can be freed.
        return self.linker is None

    def finish_external_linker_loads(self, reqs: list[Req]) -> list[Req]:
        """Wait for the external-linker loads of the batch that just ran and
        return the requests whose KV did not land, marked so their output is
        dropped and their KV never reaches the tree. Their slots are private
        (see :meth:`UnifiedCacheLinkerWrapper.load_back`), so nothing else read
        them."""
        if self.linker is None:
            return []
        failed_rids = set(self.linker.finish_loads())
        failed = [req for req in reqs if req.rid in failed_rids]
        if failed:
            from sglang.srt.managers.schedule_batch import FINISH_ABORT

            if self.load_void_recompute:
                # Voided on every stage at one relayed verdict and computed again
                # (prefill.py _wd_*); acting on this stage's verdict alone splits them.
                return failed
            if self.external_load_quarantine:
                for req in failed:
                    self.hold_load_slots(req)
            for req in failed:
                req.skip_radix_cache_insert = True
                req.discard_output_reason = FINISH_ABORT(
                    "External KV cache load failed", HTTPStatus.SERVICE_UNAVAILABLE
                )
        return failed

    def use_void_recompute(self) -> None:
        """The PP PD prefill loop settles failed loads across stages (prefill.py
        _wd_init): every stage holds the same slots and gives them back at one relayed
        take, not at its own per-step reap."""
        self.load_void_recompute = True
        self.__dict__.pop("check_hicache_events", None)

    def use_local_quarantine(self) -> None:
        """SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT (prefill.py): stage-local entries share the linker's FIFO with the
        PP-wide ones; quiet entries are popped at once, the PP-wide ones kept for the relayed take."""
        assert self._held_puts == self._held_given_back, "armed with entries held"
        self._q_mirror, self._q_pp_ready = deque(), deque()

    def quarantine_local(self, rid: str):
        """This stage's own load of ``rid`` failed and its row is freed now (counted free on every stage): the
        wait the frees are held behind until no read of it can write, or None (no load of it here)."""
        cache_linker = self.linker.cache_linker
        if cache_linker.load_keeps_slots(rid) is None:
            return None
        cache_linker.quarantine(rid, {PoolName.KV: torch.empty(0, dtype=torch.int64)})
        wait = LoadQuietWait(self._q_reap)
        self._q_mirror.append(wait)
        return wait

    def _q_reap(self) -> None:
        """Pop the linker's quiet head: a local entry ends its wait, a PP-wide one waits for the take."""
        if not self._q_mirror:
            return
        n = self.linker.cache_linker.quarantine_ready()
        if not n:
            return
        for slots in self.linker.cache_linker.quarantine_take(n):
            wait = self._q_mirror.popleft()
            if wait is None:
                self._q_pp_ready.append(slots)
            else:
                wait.quiet = True

    def quarantine_ready_pp(self) -> int:
        """PP-wide entries no read can write any more (``quarantine_ready`` of the PP-wide FIFO)."""
        if self._q_mirror is None:
            return self.linker.cache_linker.quarantine_ready()
        self._q_reap()
        return len(self._q_pp_ready)

    def hold_load_slots(self, req: Req) -> None:
        """Withhold from req's release what its external load may still write. Called
        at the same point on every rank of the group that frees together."""
        if req.load_quarantine is None:
            req.load_quarantine = self.linker.cache_linker.load_keeps_slots(req.rid)
            self._held_failed_loads += req.load_quarantine is not None

    def free_kv_row_quarantining_load(self, req: Req, *, owned_kv_len: int) -> None:
        """``free_kv_row`` of ``[cache_protected_len, owned_kv_len)`` for a request
        whose failed load may still write ``req.load_quarantine``: those rows go to
        the linker's quarantine instead, and so does the state slot the load wrote."""
        (start, end), req.load_quarantine = req.load_quarantine, None
        lo, hi = req.kv.cache_protected_len, owned_kv_len
        kept_start, kept_end = max(start, lo), min(end, hi)
        if (kept_start, kept_end) != (start, end):
            logger.error(
                "Load quarantine of %s: rows [%d, %d) are outside the row's own [%d, %d)",
                req.rid, start, end, lo, hi,
            )
        if kept_start >= kept_end:
            self._held_failed_loads -= 1
            self.free_kv_row(req.kv, [(lo, hi)])
            return
        row = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        slots = {PoolName.KV: row[kept_start:kept_end].clone()}
        self.free_kv_row(
            req.kv, [(a, b) for a, b in ((lo, kept_start), (kept_end, hi)) if a < b]
        )
        if ComponentType.MAMBA in self.components and req.kv.holds_mamba:
            slots[PoolName.MAMBA] = QuarantinedMamba(self.req_to_token_pool, req, self)
        self.linker.cache_linker.quarantine(req.rid, slots)
        if self._q_mirror is not None:
            self._q_mirror.append(None)
        self.quarantined_tokens += len(slots[PoolName.KV])
        self._held_puts += 1

    def _check_linker_events_with_quarantine(self) -> None:
        """``check_hicache_events`` with a linker and the load quarantine: the same
        reduce also agrees on how many quarantined loads every rank frees."""
        linker = self.linker
        counts = torch.tensor(
            [linker.num_completed_offloads(), linker.cache_linker.quarantine_ready()],
            dtype=torch.int,
            device="cpu",
        )
        self._all_reduce_attn_groups(counts, torch.distributed.ReduceOp.MIN)
        offload_count, quarantine_count = counts.tolist()
        local_successes = linker.take_completed_offloads(offload_count)
        if local_successes:
            successes = torch.tensor(local_successes, dtype=torch.int, device="cpu")
            self._all_reduce_attn_groups(successes, torch.distributed.ReduceOp.MIN)
            linker.commit_completed_offloads(
                [bool(success) for success in successes.tolist()]
            )
        if quarantine_count:
            self.give_back_held_loads(quarantine_count)

    def give_back_held_loads(self, n: int) -> None:
        """Free the first ``n`` quarantine entries (every rank of the group takes the same n)."""
        if self._q_mirror is None:
            taken = self.linker.cache_linker.quarantine_take(n)
        else:
            self._q_reap()
            taken = [self._q_pp_ready.popleft() for _ in range(n)]
        self._held_failed_loads -= len(taken)
        self._held_given_back += len(taken)
        for slots in taken:
            # A held range starts on a page (the load's first page).
            self.token_to_kv_pool_allocator.free_segment(slots[PoolName.KV], start_pos=0)
            self.quarantined_tokens -= len(slots[PoolName.KV])
            if PoolName.MAMBA in slots:
                slots[PoolName.MAMBA].retire(self.req_to_token_pool, load=True)

    def check_hicache_events(self) -> None:
        """Called per scheduler step to poll async HiCache events."""
        if self.linker is not None:
            finish_counts = torch.tensor(
                [self.linker.num_completed_offloads()],
                dtype=torch.int,
                device="cpu",
            )
            self._all_reduce_attn_groups(finish_counts, torch.distributed.ReduceOp.MIN)
            offload_count = int(finish_counts.item())
            local_successes = self.linker.take_completed_offloads(offload_count)
            if local_successes:
                successes = torch.tensor(local_successes, dtype=torch.int, device="cpu")
                self._all_reduce_attn_groups(successes, torch.distributed.ReduceOp.MIN)
                self.linker.commit_completed_offloads(
                    [bool(success) for success in successes.tolist()]
                )
            return

        # Reap the previous round's PP-sync sends before issuing new ones.
        self._drain_async_work()
        # Backups queued outside process_batch_result: the chunked-prefill stash
        # in get_next_batch_to_run, abort_request, and the PD prefill release.
        self.flush_pending_backups()

        (
            write_finish_count,
            load_finish_count,
            storage_queue_sizes,
            extra_pool_names,
        ) = self._sync_hicache_ready_counts()
        self.writing_check(finish_count=write_finish_count)
        self.loading_check(finish_count=load_finish_count)
        if self._device_write_ahead:
            self._write_ahead_commit(self._wa_ready_count)

        if self.enable_storage and storage_queue_sizes:
            n_storage_hit, n_ack_prefetch, n_backup, n_release = storage_queue_sizes[:4]
            extra_release_counts = {
                pool_name: count
                for pool_name, count in zip(extra_pool_names, storage_queue_sizes[4:])
            }
            self._drain_storage_control_queues_impl(
                n_storage_hit=n_storage_hit,
                n_ack_prefetch=n_ack_prefetch,
                n_backup=n_backup,
                n_release=n_release,
                extra_release_counts=extra_release_counts,
                log_metrics=True,
            )
        if self._l3_tombstone_pending is not None:
            self._refill_mamba_tombstone_reserve()
        if self._device_write_ahead:
            self._write_ahead_device_tail()
        if self._l3_write_on_host_evict:
            t0 = time.perf_counter() if pmicro_hoststats.ON else 0.0
            self._write_behind_host_tail()
            if pmicro_hoststats.ON:
                pmicro_hoststats.OPS["write_behind"].add(time.perf_counter() - t0)
        if pmicro_hoststats.ON and self.enable_storage:
            pmicro_hoststats.sample_l3_pending(
                self._pmicro_l3_pending(), len(self._write_behind_mamba_inflight)
            )
        if self.enable_storage and self.pp_rank == 0:
            # Diagnostics only: wall clock picks the log step, no decision reads it.
            now = time.monotonic()
            if now - self._l3_stats_logged_at >= 60.0:
                self._l3_stats_logged_at = now
                logger.info(
                    "HiCache L3 prefetch stats: %s", self.prefetch_outcome_stats_snapshot()
                )
        if self.buffer_pipeline is not None:
            self.buffer_pipeline.flush_pending_writes()
        self._drain_l3_lifetime_events()
        if self.enable_storage_metrics and self.storage_metrics_collector is not None:
            storage_metrics = self.cache_controller.storage_backend.get_stats()
            if storage_metrics is None:
                storage_metrics = StorageMetrics()
            if not hasattr(storage_metrics, "prefetch_stats"):
                storage_metrics.prefetch_stats = self.prefetch_outcome_stats_snapshot()
            self.storage_metrics_collector.log_storage_metrics(storage_metrics)

    def flush_pending_backups(self) -> None:
        """Submit pending D2H backups as a merged operation."""
        if self.linker is not None or self.cache_controller is None:
            return
        self.cache_controller.start_writing()

    def ready_to_load_host_cache(self) -> int:
        """Notify the cache controller to start the KV cache loading."""
        if self.linker is not None:
            return self.linker.start_layer_wise_loading()
        if self.cache_controller is not None:
            return self.cache_controller.start_loading()
        return 0

    def is_load_back_event_done(self, consumer_index: int) -> bool:
        """Return True after this rank's load-back event is complete."""
        if consumer_index < 0 or self.cache_controller is None:
            return True

        finish_event = self.cache_controller.layer_done_counter.events[
            consumer_index
        ].finish_event
        return finish_event.query()

    def has_free_load_back_slot(self) -> bool:
        """Acks are reaped in lockstep, so every rank agrees on this."""
        cc = self.cache_controller
        return len(cc.ack_load_queue) < cc.layer_done_counter.num_counters

    # ---- Query / Inspection APIs ----
    # These APIs exist for compatibility with other RadixTree implementations.
    # TODO: simplify and consolidate in a future refactor.

    @property
    def sliding_window_size(self):
        return self._sliding_window_size

    def swa_reprefill_tail_tokens(self, req=None) -> int:
        """Tokens at the end of a matched prefix to re-prefill because their SWA
        cannot be reused as is.

        unified_kv keeps SWA in a per-request ring (state_slot/pos) the tree never
        stores, so a reused window would read another request's stale slots; a
        host pool restores exact contents instead. Decoder SWA bounded replay
        writes late-layer window KV only for an extend's tail rows, so a matched
        prefix may lack it; a streaming turn borrowing its own record has it.
        """
        from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
            is_unified_kv_triton,
        )

        swa = self.components.get(ComponentType.SWA)
        if swa is None or not swa.sliding_window_size:
            return 0
        if self.decoder_swa_bounded_replay and not self.session.will_lend_record(req):
            return swa.sliding_window_size
        if not is_unified_kv_triton():
            return 0
        if self.tree_core.has_swa_host_pool:
            return 0
        return swa.sliding_window_size

    def swa_retain_floor(self, req) -> int | None:
        if not self.is_mamba_enabled or self._sliding_window_size is None:
            return None
        checkpoint = req.kv.mamba_last_track_seqlen
        if checkpoint is None:
            return None
        return checkpoint - self._sliding_window_size

    def supports_swa(self) -> bool:
        return self.is_swa_enabled

    def supports_mamba(self) -> bool:
        # A request-only cache still owns the requests' Mamba slot lifecycle.
        return self.is_mamba_enabled or self.request_mamba_only

    # ---- Session radix cache API (delegates to composed UnifiedSessionRefTracker) ----

    def open_radix_session(self, session_id: str) -> Optional[int]:
        return self.session_refs.open_radix_session(session_id)

    def ensure_session_generation(self, session_id: str) -> int:
        return self.session_refs.ensure_session_generation(session_id)

    def release_radix_session(self, session_id: str) -> int:
        return self.session_refs.release_radix_session(session_id)

    # ---- K31 H113 S3b: subagent keepalive (from sgl-project/sglang#41865) ----

    def _k31_init_u2(self) -> None:
        """K31 U2: arm the sub-agent host evict-first ranking (see
        _K31SubagentEvictFirst). Off the PD prefill role it stays off with a warning; on the
        prefill, write_back and the U2 TreeCore bindings are required (a refusal raises, so a
        run that asked for U2 never serves without it)."""
        try:
            self._k31_u2_rank0 = self.tp_group is None or (
                torch.distributed.get_rank(group=self.tp_group) == 0
            )
        except Exception:  # noqa: BLE001  (no process group: a single rank)
            self._k31_u2_rank0 = True
        role = get_disagg().disaggregation_mode
        # SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST_ANY_ROLE=1: the bake's single-server smoke only.
        any_role = os.environ.get("SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST_ANY_ROLE") == "1"
        if self.disable or (role != "prefill" and not any_role):
            logger.warning(
                "SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST requested but inactive: %s",
                "the radix cache is disabled"
                if self.disable
                else f"PD prefill only (this role: {role})",
            )
            return
        if not self.is_write_back:
            raise ValueError(
                "SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST needs --hicache-write-policy write_back"
            )
        if not getattr(self.tree_core, "k31_cache_residency_supported", lambda: False)():
            raise RuntimeError(
                "SGLANG_K31_SUBAGENT_HOST_EVICT_FIRST needs a Rust TreeCore extension with "
                "the cache-residency bindings (the U2 image); tree core "
                f"{type(self.tree_core).__name__} lacks them"
            )
        self.tree_core.configure_cache_residency(host_evict_first=True)
        grace = int(os.environ.get("SGLANG_K31_SUBAGENT_EVICT_GRACE_ADMITS") or 0)
        self._k31_u2_noted: set = set()
        self._k31_u2_interval = float(
            os.environ.get("SGLANG_K31_RESIDENCY_LOG_INTERVAL") or 300
        )
        self._k31_u2_next_log = time.monotonic() + self._k31_u2_interval
        self._k31_u2 = _K31SubagentEvictFirst(
            self.tree_core.mark_host_evict_first, grace, self._k31_u2_note_once
        )
        if self._k31_u2_rank0:
            logger.info(
                "K31 U2 cache residency: sub-agent host evict-first on (tree core %s, "
                "grace %d admits, counter log every %.0fs)",
                type(self.tree_core).__name__,
                grace,
                self._k31_u2_interval,
            )

    def _k31_u2_note_once(self, key: str, message: str, *args) -> None:
        if key not in self._k31_u2_noted:
            self._k31_u2_noted.add(key)
            if self._k31_u2_rank0:
                logger.info(message, *args)

    def _k31_u2_maybe_log(self) -> None:
        """K31 U2: cumulative counters, at most once per interval (rank 0; log only)."""
        if self._k31_u2 is None or not self._k31_u2_rank0 or self._k31_u2_interval <= 0:
            return
        now = time.monotonic()
        if now < self._k31_u2_next_log:
            return
        self._k31_u2_next_log = now + self._k31_u2_interval
        rust = self.tree_core.cache_residency_stats()
        logger.info(
            "Cache residency counters: rust %s | controller %s",
            " ".join(f"{k}={rust[k]}" for k in sorted(rust)),
            " ".join(f"{k}={v}" for k, v in sorted(self._k31_u2.counts.items())),
        )

    def _k31_init_caph(self) -> None:
        """Arm capH where the tree core carries it; else say why not."""
        mamba = self.components.get(ComponentType.MAMBA)
        why = None
        if self.disable:
            why = "the radix cache is disabled"
        elif mamba is None:
            why = "the tree holds no Mamba state"
        elif getattr(mamba, "mamba_max_states_per_path", -1) < 0:
            why = "--mamba-max-states-per-path is unset (no path cap)"
        elif not getattr(
            self.tree_core, "k31_mamba_path_cap_host_supported", lambda: True
        )():
            # A Rust TreeCore needs the capH image's extension.
            why = f"{type(self.tree_core).__name__} has no host-inclusive path cap"
        try:
            self._k31_caph_rank0 = self.tp_group is None or (
                torch.distributed.get_rank(group=self.tp_group) == 0
            )
        except Exception:  # noqa: BLE001  (no process group: a single rank)
            self._k31_caph_rank0 = True
        if why is not None:
            logger.warning("K31 capH requested but inactive: %s", why)
            return
        self.tree_core.set_k31_mamba_path_cap_host(True)
        self._k31_caph_on = True
        self._k31_caph_calls = 0
        self._k31_caph_every = max(
            1, int(os.environ.get("SGLANG_K31_MAMBA_PATH_CAP_HOST_LOG_EVERY") or 5000)
        )
        if self._k31_caph_rank0:
            logger.info(
                "K31 capH on: tree core %s, mamba states per path %d; the path "
                "cap frees superseded host copies too (tips, forks, locked and "
                "in-flight copies kept)",
                type(self.tree_core).__name__,
                mamba.mamba_max_states_per_path,
            )

    def _k31_caph_tick(self) -> None:
        """Count one path-cap action; log the core's counters now and then."""
        self._k31_caph_calls += 1
        n = self._k31_caph_calls
        if not self._k31_caph_rank0 or (n != 1 and n % self._k31_caph_every):
            return
        _, (walks, freed, host_only, kept) = (
            self.tree_core.k31_mamba_path_cap_host_stats()
        )
        logger.info(
            "K31 capH stats: cap_actions=%d walks_over_cap=%d host_freed=%d "
            "host_only_freed=%d pinned_kept=%d",
            n,
            walks,
            freed,
            host_only,
            kept,
        )

    def _k31_init_keepalive(self, params: CacheInitParams) -> None:
        """Arm the keepalive where it can reach the host Mamba LRU; else say why not."""
        refresh = getattr(self.tree_core, "k31_refresh_session_path", None)
        why = None
        if self.disable:
            why = "the radix cache is disabled"
        elif not self.is_mamba_enabled:
            why = "the tree holds no Mamba state (it needs a hybrid MAMBA model)"
        elif (refusal := k31_session_keepalive_refusal(params)) is not None:
            why = refusal
        elif refresh is None or not getattr(
            self.tree_core, "k31_session_refresh_supported", lambda: True
        )():
            # A Rust TreeCore needs the F5 image's extension (k31_refresh_session_path).
            why = f"{type(self.tree_core).__name__} has no session-path refresh"
        try:
            self._k31_log_rank0 = self.tp_group is None or (
                torch.distributed.get_rank(group=self.tp_group) == 0
            )
        except Exception:  # noqa: BLE001  (no process group: a single rank)
            self._k31_log_rank0 = True
        if why is not None:
            logger.warning(
                "K31 H113 S3b session keepalive requested but inactive: %s", why
            )
            return
        ttl = float(os.environ.get("SGLANG_K31_SESSION_KEEPALIVE_TTL_S") or 3600)
        cap = int(os.environ.get("SGLANG_K31_SESSION_KEEPALIVE_CAP") or 65536)
        every = int(os.environ.get("SGLANG_K31_SESSION_KEEPALIVE_LOG_EVERY") or 2000)
        self._k31_keepalive = _K31SessionKeepalive(ttl, cap, every)
        if self._k31_log_rank0:
            logger.info(
                "K31 H113 S3b session keepalive on: tree core %s, components %s, "
                "ttl %.0fs, cap %d (parent_session_id re-ages the parent's path tip: "
                "Full to root on both tiers, Mamba on device and host)",
                type(self.tree_core).__name__,
                tuple(ct.name for ct in self.tree_components),
                ttl,
                cap,
            )
            # K31 F5 window log (log only, this rank only).
            env = os.environ.get
            try:
                win_s = float(env("SGLANG_K31_SESSION_KEEPALIVE_WINDOW_S") or 60)
                win_n = int(env("SGLANG_K31_SESSION_KEEPALIVE_WINDOW_EVERY") or 0)
                sample_n = int(env("SGLANG_K31_SESSION_KEEPALIVE_UNKNOWN_SAMPLE") or 20)
            except ValueError:
                logger.warning("K31 F5 keepalive window log off: bad setting")
                win_s, win_n, sample_n = 0.0, 0, 0
            if win_s > 0 or win_n > 0 or sample_n > 0:
                self._k31_keepalive.diag = _K31KeepaliveWindow(
                    self._k31_keepalive, win_s, win_n, sample_n
                )
                logger.info(
                    "K31 F5 keepalive window log on: a window line every %.0fs "
                    "or %d keepalives (0 = off), one unknown-key sample of up to %d "
                    "once %d ids are recorded (TP rank 0, log only)",
                    win_s,
                    win_n,
                    self._k31_keepalive.diag.sample_n,
                    _K31KeepaliveWindow.SAMPLE_MIN_RECORDED,
                )

    _k31_release_record_noted = False

    def _k31_keepalive_record(self, req: Req, leaf, *, at_release: bool = False) -> None:
        """Record the tip a finished, non-aborted request left in the tree under
        its session_id (Dynamo's agent_context.session_id, via async_generate)."""
        from sglang.srt.managers.schedule_batch import FINISH_ABORT

        ka = self._k31_keepalive
        # A streaming-session slot's req.last_node is a virtual node, not a tree
        # node: never record it (unreachable in production, where streaming
        # sessions are off).
        if (
            isinstance(req.finished_reason, FINISH_ABORT)
            or leaf is None
            or is_virtual_node(leaf)
        ):
            return
        before = ka.counts["recorded"]
        ka.record(req.session_id, leaf, self.tree_core.is_root(leaf))
        if ka.diag is not None:  # K31 F5 window log (TP rank 0 only)
            ka.diag.maybe_emit()
        if (
            at_release
            and ka.counts["recorded"] > before
            and not self._k31_release_record_noted
        ):
            self._k31_release_record_noted = True
            if self._k31_log_rank0:
                logger.info(
                    "K31 F5 keepalive record: first session tail recorded at "
                    "the PD prefill release (last-checkpoint tip, nothing left "
                    "to insert)"
                )

    def bump_session_keepalive(self, session_id: str, sent_at: float = 0.0) -> bool:
        """Re-age the session's last cached path; False on a miss or when off."""
        ka = getattr(self, "_k31_keepalive", None)
        if ka is None:
            return False
        out = ka.bump(session_id, sent_at, self.tree_core.k31_refresh_session_path)
        if self._k31_log_rank0 and ka.should_log():
            logger.info(ka.summary())
        if ka.diag is not None:  # K31 F5 window log (TP rank 0 only)
            ka.diag.maybe_emit()
        return out is not None

    # ---- Streaming session API (delegates to self.session) ----

    def release_session(self, session_id: str) -> None:
        self.session.release_session(session_id)

    def session_records(self) -> dict[str, ReqKvInfo]:
        return {sid: slot.kv for sid, slot in self.session.slots.items()}

    def evictable_size(self) -> int:
        return self.tree_core.evictable_size()

    def protected_size(self) -> int:
        return self.tree_core.protected_size()

    def full_evictable_size(self) -> int:
        return self.tree_core.full_evictable_size()

    def full_protected_size(self) -> int:
        return self.tree_core.full_protected_size()

    def swa_evictable_size(self) -> int:
        return self.tree_core.swa_evictable_size()

    def mamba_evictable_size(self) -> int:
        return self.tree_core.mamba_evictable_size()

    def swa_protected_size(self) -> int:
        return self.tree_core.swa_protected_size()

    def mamba_protected_size(self) -> int:
        return self.tree_core.mamba_protected_size()

    def total_size(self) -> tuple[int, int]:
        return self.tree_core.total_size()

    def all_values_flatten(self) -> torch.Tensor:
        return self.tree_core.all_values_flatten()

    def all_mamba_values_flatten(self) -> torch.Tensor:
        if not self.is_mamba_enabled:
            return torch.empty((0,), dtype=torch.int64)
        return self.tree_core.all_mamba_values_flatten()

    def available_and_evictable_str(self) -> str:
        # TODO(zhangmj): need more detailed log info for session reference.
        if self.supports_swa():
            full_available_size = self.token_to_kv_pool_allocator.full_available_size()
        else:
            full_available_size = self.token_to_kv_pool_allocator.available_size()
        full_evictable = self.tree_core.component_evictable_size(BASE_COMPONENT_TYPE)
        lines = [
            f"Available full tokens: {full_available_size + full_evictable} "
            f"(full_available_size={full_available_size} + full_evictable_size_={full_evictable})"
        ]
        for ct in self.tree_components:
            if ct == BASE_COMPONENT_TYPE:
                continue
            if ct.is_swa:
                available_size = self.token_to_kv_pool_allocator.swa_available_size()
            elif ct.is_mamba:
                available_size = self.req_to_token_pool.mamba_allocator.available_size()
            else:
                continue

            lines.append(
                f"Available {ct}: {available_size + self.tree_core.component_evictable_size(ct)} "
                f"(available_size={available_size} + component_evictable_size_={self.tree_core.component_evictable_size(ct)})"
            )
        return "\n".join(lines) + "\n"

    def sanity_check(self):
        """Verify tree invariants.

        TODO(hzh): This method has relatively high latency; simplify the
        check logic once the tree implementation stabilizes.
        """
        # Skip when streaming sessions hold tree locks: the check asserts
        # all nodes are unlocked during idle, which streaming sessions break
        # by design (each slot holds a lock on its prefix across turns).
        if self.session.any_holding_kv():
            return

        # Pass ongoing ops as lightweight (id, node_id) pairs so the tree core
        # can resolve + validate them without reaching into Controller state.
        if self.buffer_pipeline is not None:
            ongoing_write_through = [
                (nid, entry.intent.snapshot.node_id)
                for nid, entry in self.buffer_pipeline.ongoing_write_through.items()
            ]
        else:
            ongoing_write_through = [
                (nid, wt.node_id)
                for ongoing in (self.ongoing_write_through, self.ongoing_write_ahead)
                for nid, wt in ongoing.items()
            ]
        ongoing_load_back = [
            (nid, lb.node_id) for nid, lb in self.ongoing_load_back.items()
        ]
        self.tree_core.sanity_check(ongoing_write_through, ongoing_load_back)

    def pretty_print(self) -> None:
        self.tree_core.pretty_print()

    # ---- TreeCore state delegation ----
    # The facade re-exposes tree-owned config (page_size, enable_storage, ...) so its
    # own coordination methods and external callers read them off the cache.

    # ``page_size`` keeps a setter: StreamingSession forwards assignment onto its
    # inner cache (the PrefixCacheTrait surface).
    @property
    def page_size(self):
        return self.tree_core.page_size

    @page_size.setter
    def page_size(self, value) -> None:
        self.tree_core.page_size = value

    @property
    def enable_storage(self):
        return self.tree_core.enable_storage

    @enable_storage.setter
    def enable_storage(self, value) -> None:
        self.tree_core.enable_storage = value

    @property
    def write_through_threshold(self):
        return self.tree_core.write_through_threshold

    @write_through_threshold.setter
    def write_through_threshold(self, value) -> None:
        self.tree_core.write_through_threshold = value

    @property
    def is_write_back(self):
        return self.tree_core.is_write_back

    @is_write_back.setter
    def is_write_back(self, value) -> None:
        self.tree_core.is_write_back = value

    @property
    def device(self):
        return self.tree_core.device

    @property
    def root_node(self):
        return self.tree_core.root_node

    def take_events(self):
        # Drain the KV event queue from the TreeCore.
        return self.tree_core.take_events()

    def resolve_node_handle(self, node_handle):
        """Look up the node object from its NodeId.

        TODO(Jialin): Remove after the Unified Radix Cache split.
        """
        if isinstance(node_handle, int):
            return self.tree_core.node_by_id(node_handle)
        # Internal callers (and the session sentinel / None) pass a non-int through.
        return node_handle

    # ---- Prompt-end checkpoint (SGLANG_MAMBA_PROMPT_END_CHECKPOINT) ----

    def _init_prompt_tail(self) -> Optional[PromptTailIndex]:
        if not envs.SGLANG_MAMBA_PROMPT_END_CHECKPOINT.get():
            return None
        mamba = self.components.get(ComponentType.MAMBA)
        chunk = mamba_cache_chunk_size()
        if (
            set(self.tree_components) != {ComponentType.FULL, ComponentType.MAMBA}
            or not isinstance(mamba, MambaComponent)
            or mamba.int8_ckpt_pool is not None
            or not self.enable_mamba_extra_buffer
            or get_disagg().disaggregation_mode != "prefill"
            or self.tree_core.is_eagle
            or self.page_size <= chunk
            or self.page_size % chunk != 0
            or not getattr(prefill_track_metadata, "mapped_checkpoint_kernel_live", False)
        ):
            logger.info(
                "Mamba prompt-end checkpoint: off (needs PD prefill, FULL + Mamba "
                "extra buffer, no bigram keys, radix page %d wider than state chunk %d, "
                "and the FlashInfer KDA prefill for the second state)",
                self.page_size,
                chunk,
            )
            return None
        return PromptTailIndex(page_size=self.page_size, chunk_size=chunk)

    def prompt_end_checkpoint_len(self, *, req: Req, seq_end: int) -> Optional[int]:
        if self._prompt_tail is None or req.skip_radix_cache_insert:
            return None
        return prompt_end_checkpoint_len(
            prompt_len=len(req.origin_input_ids),
            prefix_len=req.prefix_len,
            seq_end=seq_end,
            chunk=self._prompt_tail.chunk_size,
            page=self.page_size,
            branching_seqlen=req.mamba_branching_seqlen,
            branch_head=mamba_branch_head_len(
                req, self.components[ComponentType.MAMBA].mamba_checkpoint_grid
            ),
            row_width=self.req_to_token_pool.req_to_token.shape[1],
        )

    def alloc_prompt_end_track(self, req: Req, *, tail_end: int) -> Optional[torch.Tensor]:
        """Reserve the destination slot of the prompt-final extend's second track; the
        request holds it until the insert hands it to the padded leaf or it is freed."""
        self.free_prompt_end_track(req)
        slot = self.req_to_token_pool.mamba_allocator.alloc(1)
        if slot is None:
            self._prompt_tail.note_event("no_slot", tail_end)
            return None
        req.kv.prompt_end_track = PromptEndTrack(tail_end=tail_end, slot=slot)
        self._prompt_tail.note_event("tail_tracks", tail_end)
        return slot

    def free_prompt_end_track(self, req: Req) -> None:
        if self._prompt_tail is None or req.kv.prompt_end_track is None:
            return
        track = req.kv.prompt_end_track
        req.kv.prompt_end_track = None
        self.req_to_token_pool.mamba_allocator.free(track.slot)

    def _mark_prompt_tail_leaf_evict_first(self, req: Req) -> None:
        """Once its inserter lets go, a tail leaf goes first on host eviction, so the
        second state only takes host room nothing else needs. The page-floor node is
        locked meanwhile: the mark stops there instead of climbing the session's path."""
        held = req.kv.prompt_tail_leaf
        if held is None or self._prompt_tail is None:
            return
        req.kv.prompt_tail_leaf = None
        if self._k31_u2 is None:
            self._prompt_tail.note_event("tail_unmarked", 0)
            return
        leaf, page_floor_node = held
        probe = self.inc_lock_ref(page_floor_node)
        try:
            marked = self.tree_core.mark_host_evict_first([leaf])
        finally:
            self.dec_lock_ref(page_floor_node, probe.to_dec_params())
        self._prompt_tail.note_event("tail_marked" if marked else "tail_unmarked", 0)

    def _insert_prompt_tail_leaf(
        self,
        req: Req,
        *,
        token_ids,
        insert_params: InsertParams,
        inserted_len: int,
        inserted_node,
    ) -> None:
        """After the page-floor insert, keep the second tracked state on a padded leaf
        below it and move the request's tree lock onto that leaf."""
        track = req.kv.prompt_end_track
        page = self.page_size
        base_len = track.tail_end // page * page
        if (
            insert_params.mamba_value is None
            or inserted_len != base_len
            or len(token_ids) != len(req.origin_input_ids)
        ):
            # No page-floor state under the tail: never keep a tail without its fallback.
            self._prompt_tail.note_event("leaf_skipped", track.tail_end)
            self.free_prompt_end_track(req)
            return
        row = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, : len(token_ids)]
        key, values = self._prompt_tail_leaf(
            req, token_ids=token_ids, kv_indices=row, tail_end=track.tail_end
        )
        existing = self.tree_core.match_prefix(MatchPrefixParams(key=key))
        self._apply_cache_actions(existing.cache_actions)
        if existing.full_kv_hit_length == len(key):
            # The same prompt already left this leaf; its state is the same.
            self._prompt_tail.note_event("leaf_exists", track.tail_end)
            self.free_prompt_end_track(req)
            return
        req.kv.prompt_end_track = None
        self._prompt_tail_leaf_insert = True
        try:
            result = self.insert(
                replace(
                    insert_params,
                    key=key,
                    value=values,
                    mamba_value=track.slot,
                    mamba_keep_idx=None,
                    prev_prefix_len=base_len,
                    inserted_len=base_len,
                )
            )
        finally:
            self._prompt_tail_leaf_insert = False
        if result.mamba_exist or result.rotation_tail_declined:
            self.req_to_token_pool.mamba_allocator.free(track.slot)
            self._prompt_tail.note_event("leaf_exists", track.tail_end)
            return
        leaf = result.last_device_node
        leaf_indices = self.path_device_indices(leaf)
        assert len(leaf_indices) == base_len + page, (len(leaf_indices), base_len)
        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(base_len, base_len + page)),
            leaf_indices[base_len:],
        )
        # The KV send to decode reads the partial page, which the leaf now owns.
        self.unlock(req.lock)
        req.lock = self.lock(
            leaf,
            skip_lock_components=(
                (ComponentType.MAMBA,)
                if envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.get()
                else ()
            ),
        )
        req.kv.cache_protected_len = base_len + page
        req.last_node = leaf
        req.kv.prompt_tail_leaf = (leaf, inserted_node)
        self._prompt_tail.note(
            key=key,
            tokens=token_ids,
            base_len=base_len,
            tail_len=track.tail_end - base_len,
            leaf_id=leaf,
        )

    def _prompt_tail_leaf(
        self, req: Req, *, token_ids, kv_indices: torch.Tensor, tail_end: int
    ) -> tuple[RadixKey, torch.Tensor]:
        """The padded leaf key (real prompt tokens, then PAD to the page end) and its
        values: the path rows plus the whole partial page the prompt's tail sits in."""
        page = self.page_size
        base_len = tail_end // page * page
        tokens = array("q", token_ids[:base_len]) + padded_tail_tokens(
            array("q", token_ids[base_len:]), page
        )
        key = RadixKey(tokens, req.extra_key, cache_salt=req.cache_salt)
        page_start = kv_indices[base_len].to(torch.int64)
        torch._assert_async(page_start % page == 0, "prompt tail page is not page-aligned")
        page_slots = page_start + torch.arange(
            page, dtype=torch.int64, device=kv_indices.device
        )
        return key, torch.cat([kv_indices[:base_len].to(torch.int64), page_slots])

    def _match_prompt_tail(
        self, params: MatchPrefixParams, result: MatchResult
    ) -> tuple[MatchResult, Optional[PromptTail]]:
        req = params.req
        if req.kv.holds_kv:
            return result, None
        held = req.kv.prompt_tail
        if held is not None:
            # An unadmitted request keeps a stolen leaf's page and state across rounds.
            if held.page is not None and not held.from_host and held.state is not None:
                kept = self._prompt_tail_device_result(params.key, held)
                if kept is not None:
                    return kept, held
            self.release_prompt_tail(req)
        base_len = result.full_kv_hit_length
        found, diverged = self._prompt_tail.lookup(key=params.key, base_len=base_len)
        if diverged:
            # The cost of replacing the page-floor state: this request leaves the
            # tail on its path and falls back to the deepest other state.
            fallback = result.device_prefix_len + result.host_hit_length
            self._prompt_tail.note_diverger(rid=req.rid, base_len=base_len, fallback=fallback)
        if found is None:
            return result, None
        resolved = self._resolve_prompt_tail(params.key, base_len, *found)
        if resolved is None:
            return result, None
        req.kv.prompt_tail = tail = resolved[1]
        self._prompt_tail.note_resume(
            rid=req.rid, base_len=tail.base_len, resume=tail.base_len + tail.tail_len,
            from_host=tail.from_host,
        )
        return resolved

    def _resolve_prompt_tail(
        self, key: RadixKey, base_len: int, tail_len: int, page_key, leaf_id
    ) -> Optional[tuple[MatchResult, PromptTail]]:
        """Re-match through the padded leaf; the exact key match proves the hint."""
        index, page = self._prompt_tail, self.page_size
        leaf_key = RadixKey(
            array("q", key.token_ids[:base_len]) + page_key,
            key.extra_key,
            cache_salt=key.cache_salt,
        )
        leaf = self.tree_core.match_prefix(MatchPrefixParams(key=leaf_key))
        self._apply_cache_actions(leaf.cache_actions)
        end = base_len + page
        if (
            leaf.best_match_node != leaf_id
            or leaf.full_kv_hit_length != end
            or leaf.device_prefix_len + leaf.host_hit_length != end
        ):
            index.forget(key=key, base_len=base_len, leaf_id=leaf_id)
            index.note_event("stale", base_len)
            return None
        resume = base_len + tail_len
        if leaf.device_prefix_len < end and not self.tree_core.is_full_device_evicted(
            leaf_id
        ):
            # Host state over device rows: the load would not carry the leaf's page.
            index.note_event("backuped_device_leaf", base_len)
            return None
        if leaf.device_prefix_len < end:
            if not self.tree_core.component_has_host_value_only(leaf_id, ComponentType.MAMBA):
                # The load-back fills the request's state only from a host-only state.
                index.note_event("host_leaf_device_state", base_len)
                return None
            # Host leaf: the request's load-back brings it in and copies its page.
            index.note_event("hits_host", resume)
            index.stats["tokens"] += tail_len
            tail = PromptTail(
                base_len=base_len, tail_len=tail_len, leaf_id=leaf_id, from_host=True
            )
            return (
                leaf._replace(
                    host_hit_length=resume - leaf.device_prefix_len,
                    full_kv_hit_length=resume,
                    mamba_branching_seqlen=None,
                    cache_actions=(),
                ),
                tail,
            )
        if self.tree_core.is_backuped(leaf_id):
            index.note_event("backuped_device_leaf", base_len)
            return None
        if self._prompt_tail_leaf_busy(leaf_id):
            # drop_subtree_no_host asserts an unlocked leaf with no copy in flight.
            index.note_event("locked", base_len)
            return None
        stolen = self._steal_prompt_tail_leaf(leaf_id)
        if stolen is None:
            index.note_event("steal_failed", base_len)
            return None
        index.forget(key=key, base_len=base_len, leaf_id=leaf_id)
        tail = PromptTail(
            base_len=base_len,
            tail_len=tail_len,
            leaf_id=leaf_id,
            from_host=False,
            page=stolen[0],
            state=stolen[1],
        )
        device = self._prompt_tail_device_result(key, tail)
        if device is None:
            self._free_prompt_tail(tail)
            index.note_event("steal_failed", base_len)
            return None
        index.note_event("hits_device", resume)
        index.stats["tokens"] += tail_len
        return device, tail

    def _prompt_tail_device_result(
        self, key: RadixKey, tail: PromptTail
    ) -> Optional[MatchResult]:
        """A device hit on the tree path to base_len plus the request's own tail page."""
        matched_len, node, _ = self.tree_core.match_full_device_prefix(
            key[: tail.base_len]
        )
        if matched_len != tail.base_len:
            return None
        resume = tail.base_len + tail.tail_len
        return MatchResult(
            device_prefix_len=resume,
            last_device_node=node,
            last_host_node=node,
            best_match_node=node,
            full_kv_hit_length=resume,
            cache_protected_len=tail.base_len,
        )

    def _prompt_tail_leaf_busy(self, leaf_id) -> bool:
        """Whether a request lock (e.g. its inserter's, until the KV send ends) or
        a pending write or load still holds the leaf."""
        if leaf_id in self.ongoing_load_back or any(
            leaf_id in pending.publish_node_ids
            for pending in self.ongoing_write_through.values()
        ):
            return True
        # A lock on the leaf locks its whole path, so newly locked tokens < a page
        # means the leaf was already locked.
        probe = self.inc_lock_ref(leaf_id)
        self.dec_lock_ref(leaf_id, probe.to_dec_params())
        return probe.delta is None or probe.delta < self.page_size

    def _steal_prompt_tail_leaf(
        self, leaf_id
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Drop an unbacked device leaf from the tree, keeping its page and state slot."""
        result = self.tree_core.drop_subtree_no_host(leaf_id)
        if not result.is_dropped:
            self._apply_eviction_result(result)
            return None
        pages = result.device_frees.pop(ComponentType.FULL, [])
        states = result.device_frees.pop(ComponentType.MAMBA, [])
        page = torch.cat(pages) if pages else None
        state = torch.cat(states) if states else None
        if (
            page is None
            or state is None
            or len(page) != self.page_size
            or state.numel() != 1
        ):
            # Not the single-page, single-state leaf this mode inserted: free as usual.
            for ct, values in ((ComponentType.FULL, pages), (ComponentType.MAMBA, states)):
                if values:
                    result.device_frees[ct] = values
            self._apply_eviction_result(result)
            return None
        self._apply_eviction_result(result)
        return page, state.view(-1)

    def _adopt_prompt_tail_state(self, req: Req, tail: PromptTail, node) -> None:
        # The tail state replaces any copy-on-write the finalizers planned.
        req.kv.mamba_cow_src_index = None
        if tail.state is None:
            return
        # Copy-on-write from the stolen slot, which the tail keeps until the request is
        # released: the scheduler frees mamba_pool_idx of a request it does not admit.
        if not req.kv.holds_mamba:
            # Lock the matched path while an eviction may run, as the finalizer does.
            lock = self.inc_lock_ref(node)
            try:
                slot = self.components[ComponentType.MAMBA]._alloc_request_state_slot(req)
            finally:
                self.dec_lock_ref(node, lock.to_dec_params())
            assert slot is not None, "Can not alloc mamba cache"
        # [1], like a tree node's value: the batch concatenates every COW source.
        req.kv.mamba_cow_src_index = tail.state
        req.kv.mamba_needs_clear = False

    def _prompt_tail_to_load(self, req, node_id) -> Optional[PromptTail]:
        if self._prompt_tail is None or req is None or req.kv.prompt_tail is None:
            return None
        tail = req.kv.prompt_tail
        if tail.from_host and tail.page is None and tail.leaf_id == node_id:
            return tail
        return None

    def _free_prompt_tail(self, tail: PromptTail) -> None:
        if tail.page is not None and not tail.in_row:
            self.token_to_kv_pool_allocator.free(tail.page)
        if tail.state is not None:
            self.req_to_token_pool.mamba_allocator.free(tail.state.view(-1))
        tail.page = tail.state = None

    def release_prompt_tail(self, req: Req) -> None:
        if self._prompt_tail is None or req.kv.prompt_tail is None:
            return
        tail = req.kv.prompt_tail
        req.kv.prompt_tail = None
        consumed_host_leaf = tail.from_host and tail.in_row
        self._free_prompt_tail(tail)
        if consumed_host_leaf and self._k31_u2 is not None:
            # Its next turn holds the newer tip; let host eviction take this copy first.
            self.tree_core.mark_host_evict_first([tail.leaf_id])

    def prefix_device_indices(self, req: Req) -> torch.Tensor:
        root = self.root_node_handle(req.extra_key)
        path = self.tree_core.collect_full_device_indices(req.last_node, root)
        tail = req.kv.prompt_tail if self._prompt_tail is not None else None
        if tail is not None and tail.page is not None:
            path = torch.cat([path[: tail.base_len], tail.page[: tail.tail_len]])
            tail.in_row = True
        if self.linker is not None:
            tail = self.linker.private_load_indices.get(req.rid)
            if tail is not None:
                path = torch.cat([path, tail])
        assert len(path) >= req.prefix_len, (req.rid, len(path), req.prefix_len)
        return path[: req.prefix_len]

    def path_device_indices(self, node: NodeId) -> torch.Tensor:
        return self.tree_core.collect_full_device_indices(node, self.root_node_handle())

    def root_node_handle(self, extra_key: Optional[str] = None) -> NodeId:
        """The root's NodeId -- URC match results carry NodeIds."""
        return self.tree_core.root_node_handle(extra_key)

    def dfs_weight_order(self, node_handles: Sequence[NodeId]) -> list[int]:
        return self.tree_core.dfs_weight_order(node_handles)


# ---- K31: untraced split of the eviction path (SGLANG_K31_EVICT_SPLIT_STAMPS) ----
# Log-only. 1 times the eviction entry points and their stages; 2 also times
# each tree-core call made inside an eviction. Wall clock per scheduler pass,
# summed over passes whose cycle is at least SGLANG_K31_EVICT_SPLIT_DEEP_MS
# ("deep") and over the rest; one line per window on every rank.

# Cache methods timed while an eviction runs: (stage, method, entry point).
_K31_ES_CACHE_STAGES = (
    ("efa", "evict_for_alloc", True),
    ("ev", "_evict", True),
    ("comp", "_evict_components", False),
    ("walk", "_evict_device_walk", False),
    ("batch", "_demote_backed_up", False),
    ("wc", "writing_check", False),
    ("bk", "_execute_and_commit_kv_backup", False),
    ("he", "evict_host", False),
    ("sbk", "backup_node_for_write_back", False),
    ("fr", "_free_values", False),
    ("fr", "_k31_free_full_pages", False),
    ("act", "_apply_cache_actions", False),
)
# Controller methods timed while an eviction runs.
_K31_ES_CONTROLLER_STAGES = (("wcs", "start_writing"), ("ha", "write"))
_K31_ES_STAGES = (
    "tot", "efa", "ev", "comp", "walk", "batch", "wc", "wcs", "bk", "ha", "he",
    "sbk", "fr", "act", "he_out",
)
_K31_ES_TREE_CORE_CALLS = (
    "evict_device_start", "evict_device_next_node", "evict_device_leaf",
    "evict_device_end", "demote", "is_backuped",
    "needs_incremental_component_backup", "mark_write_back_queued",
    "build_backup_spec", "commit_backup", "mark_write_through_pending",
    "finish_write_through", "drive_host_eviction", "drop_subtree_no_host",
    "finish_mamba_state_eviction", "finish_swa_state_eviction",
    "full_evictable_size", "rotation_phase_of",
)


class _K31EvictSplit:
    """Per-pass wall-clock split of the eviction path (scheduler thread only)."""

    def __init__(self, cache, level: int, window_s: float, deep_ms: float):
        self.level = level
        self.window_s = window_s
        self.deep_s = deep_ms / 1e3
        self.tid = threading.get_ident()
        self.bound = False
        self.depth = 0
        self.in_wc = False
        n = len(_K31_ES_STAGES)
        self.idx = {name: i for i, name in enumerate(_K31_ES_STAGES)}
        # Current pass: seconds and calls per stage; tree-core [calls, seconds].
        self.cur_s = [0.0] * n
        self.cur_n = [0] * n
        self.cur_rs: dict[str, list] = {}
        self._win_reset()
        self.last_tick: Optional[float] = None
        self.window_start = time.monotonic()
        self.controller_wrapped = False
        self._wrap_cache(cache)
        if level >= 2:
            self._wrap_tree_core(cache.tree_core)
        self.wrap_us = self._calibrate_wrap_us()

    def _win_reset(self) -> None:
        n = len(_K31_ES_STAGES)
        # [deep, shallow] x (seconds, calls); tree-core {name: [calls, s]}.
        self.win_s = ([0.0] * n, [0.0] * n)
        self.win_n = ([0] * n, [0] * n)
        self.win_rs: tuple[dict, dict] = ({}, {})
        self.win_passes = [0, 0]
        self.win_evicting = [0, 0]
        self.win_deep_tot_ms: list[float] = []

    # ---- wrappers ----

    def _wrap_cache(self, cache) -> None:
        for stage, name, entry in _K31_ES_CACHE_STAGES:
            fn = getattr(cache, name)
            if entry:
                wrapped = self._entry(self.idx[stage], fn)
            elif name == "writing_check":
                wrapped = self._writing_check(fn)
            elif name == "evict_host":
                wrapped = self._evict_host(fn)
            else:
                wrapped = self._inner(self.idx[stage], fn)
            setattr(cache, name, wrapped)

    def wrap_controller(self, cc) -> None:
        self.controller_wrapped = True
        wcs = self.idx["wcs"]
        start_writing = cc.start_writing
        pc = time.perf_counter

        def timed_start_writing(*args, **kwargs):
            if not self.in_wc:
                return start_writing(*args, **kwargs)
            t0 = pc()
            try:
                return start_writing(*args, **kwargs)
            finally:
                self.cur_s[wcs] += pc() - t0
                self.cur_n[wcs] += 1

        cc.start_writing = timed_start_writing
        cc.write = self._inner(self.idx["ha"], cc.write)

    def _wrap_tree_core(self, tree_core) -> None:
        for name in _K31_ES_TREE_CORE_CALLS:
            fn = getattr(type(tree_core), name, None)
            if fn is not None:
                setattr(tree_core, name, self._tree_core_call(name, getattr(tree_core, name)))

    def _entry(self, i: int, fn):
        pc = time.perf_counter
        tot = self.idx["tot"]

        def wrapped(*args, **kwargs):
            if threading.get_ident() != self.tid:
                return fn(*args, **kwargs)
            self.depth += 1
            t0 = pc()
            try:
                return fn(*args, **kwargs)
            finally:
                dt = pc() - t0
                self.depth -= 1
                self.cur_s[i] += dt
                self.cur_n[i] += 1
                if self.depth == 0:
                    self.cur_s[tot] += dt
                    self.cur_n[tot] += 1

        return wrapped

    def _inner(self, i: int, fn):
        pc = time.perf_counter

        def wrapped(*args, **kwargs):
            if not self.depth or threading.get_ident() != self.tid:
                return fn(*args, **kwargs)
            t0 = pc()
            try:
                return fn(*args, **kwargs)
            finally:
                self.cur_s[i] += pc() - t0
                self.cur_n[i] += 1

        return wrapped

    def _writing_check(self, fn):
        pc = time.perf_counter
        wc = self.idx["wc"]

        def wrapped(*args, **kwargs):
            write_back = kwargs.get("write_back", args[0] if args else False)
            if (
                not write_back
                or not self.depth
                or threading.get_ident() != self.tid
            ):
                return fn(*args, **kwargs)
            outer = self.in_wc
            self.in_wc = True
            t0 = pc()
            try:
                return fn(*args, **kwargs)
            finally:
                self.in_wc = outer
                self.cur_s[wc] += pc() - t0
                self.cur_n[wc] += 1

        return wrapped

    def _evict_host(self, fn):
        pc = time.perf_counter
        he, he_out = self.idx["he"], self.idx["he_out"]

        def wrapped(*args, **kwargs):
            if threading.get_ident() != self.tid:
                return fn(*args, **kwargs)
            i = he if self.depth else he_out
            t0 = pc()
            try:
                return fn(*args, **kwargs)
            finally:
                self.cur_s[i] += pc() - t0
                self.cur_n[i] += 1

        return wrapped

    def _tree_core_call(self, name: str, fn):
        pc = time.perf_counter
        cur_rs = self.cur_rs

        def wrapped(*args, **kwargs):
            if not self.depth or threading.get_ident() != self.tid:
                return fn(*args, **kwargs)
            t0 = pc()
            try:
                return fn(*args, **kwargs)
            finally:
                rec = cur_rs.get(name)
                if rec is None:
                    rec = cur_rs[name] = [0, 0.0]
                rec[0] += 1
                rec[1] += pc() - t0

        return wrapped

    def _calibrate_wrap_us(self) -> float:
        """A wrapped call's own cost, which the enclosing stages also carry."""
        pc = time.perf_counter
        reps = 2000
        probe = self._inner(self.idx["act"], lambda: None)
        saved_s, saved_n = list(self.cur_s), list(self.cur_n)
        self.depth = 1
        try:
            t0 = pc()
            for _ in range(reps):
                probe()
            wrapped_s = pc() - t0
            bare = lambda: None  # noqa: E731
            t0 = pc()
            for _ in range(reps):
                bare()
            bare_s = pc() - t0
        finally:
            self.depth = 0
            self.cur_s, self.cur_n = saved_s, saved_n
        return max(0.0, (wrapped_s - bare_s) / reps * 1e6)

    # ---- per pass and per window ----

    def tick(self) -> None:
        if not self.bound:
            # Count only the thread that runs the passes (the scheduler's).
            self.bound = True
            self.tid = threading.get_ident()
        now = time.perf_counter()
        last, self.last_tick = self.last_tick, now
        cur_s, cur_n, cur_rs = self.cur_s, self.cur_n, self.cur_rs
        if last is not None:
            k = 0 if now - last >= self.deep_s else 1
            self.win_passes[k] += 1
            tot = self.idx["tot"]
            if cur_n[tot]:
                self.win_evicting[k] += 1
            if k == 0 and len(self.win_deep_tot_ms) < 8192:
                self.win_deep_tot_ms.append(cur_s[tot] * 1e3)
            ws, wn = self.win_s[k], self.win_n[k]
            for i in range(len(cur_s)):
                ws[i] += cur_s[i]
                wn[i] += cur_n[i]
            wrs = self.win_rs[k]
            for name, (calls, secs) in cur_rs.items():
                rec = wrs.get(name)
                if rec is None:
                    rec = wrs[name] = [0, 0.0]
                rec[0] += calls
                rec[1] += secs
        for i in range(len(cur_s)):
            cur_s[i] = 0.0
            cur_n[i] = 0
        cur_rs.clear()
        mono = time.monotonic()
        if mono - self.window_start >= self.window_s:
            self._log(mono - self.window_start)
            self.window_start = mono
            self._win_reset()

    def _log(self, window_s: float) -> None:
        deep, shallow = self.win_passes
        per = max(deep, 1)
        ws, wn = self.win_s[0], self.win_n[0]
        ms = " ".join(
            f"{name}={ws[i] * 1e3 / per:.3f}" for i, name in enumerate(_K31_ES_STAGES)
        )
        calls = " ".join(
            f"{name}={wn[i] / per:.1f}" for i, name in enumerate(_K31_ES_STAGES)
        )
        rs = self.win_rs[0]
        rs_calls = sum(c for c, _ in rs.values())
        rs_ms = sum(s for _, s in rs.values()) * 1e3
        top = sorted(rs.items(), key=lambda kv: -kv[1][1])
        rs_top = " ".join(
            f"{name}={c / per:.1f}x{s * 1e6 / max(c, 1):.1f}us" for name, (c, s) in top
        )
        wrapped_calls = sum(wn[1:]) + rs_calls
        tots = sorted(self.win_deep_tot_ms)

        def pct(q: float) -> float:
            return tots[min(len(tots) - 1, int(q * len(tots)))] if tots else 0.0

        ss, sn = self.win_s[1], self.win_n[1]
        tot = self.idx["tot"]
        logger.info(
            "K31 evict-split: window_s=%.0f level=%d deep_ms=%.0f passes deep=%d "
            "shallow=%d evicting deep=%d shallow=%d | deep ms/pass %s rust=%.3f | "
            "deep calls/pass %s rust=%.1f | deep tot ms p50=%.3f p90=%.3f max=%.3f | "
            "shallow ms/pass tot=%.3f calls/pass=%.2f | rust deep %s | "
            "wrap_us=%.2f wrap_ms/deep_pass=%.3f",
            window_s,
            self.level,
            self.deep_s * 1e3,
            deep,
            shallow,
            self.win_evicting[0],
            self.win_evicting[1],
            ms,
            rs_ms / per,
            calls,
            rs_calls / per,
            pct(0.5),
            pct(0.9),
            tots[-1] if tots else 0.0,
            ss[tot] * 1e3 / max(shallow, 1),
            sn[tot] / max(shallow, 1),
            rs_top or "-",
            self.wrap_us,
            wrapped_calls * self.wrap_us / 1e3 / per,
        )


# ---- PP prefill evict-ahead (SGLANG_PP_PREFILL_EVICT_AHEAD) ----
class _Ols:
    """Running least-squares fit y = a + b * x (sums only, no samples kept)."""

    __slots__ = ("n", "sx", "sy", "sxx", "sxy", "syy")

    def __init__(self):
        self.n = 0
        self.sx = self.sy = self.sxx = self.sxy = self.syy = 0.0

    def add(self, x: float, y: float) -> None:
        self.n += 1
        self.sx += x
        self.sy += y
        self.sxx += x * x
        self.sxy += x * y
        self.syy += y * y

    def reset(self) -> None:
        self.__init__()

    def text(self, label: str) -> str:
        """x in ktokens, y in ms: ``label n= mean_x= mean_y= a_ms= b_ms_per_ktok= r2=``."""
        n = self.n
        if n < 3:
            return "%s n=%d" % (label, n)
        mx, my = self.sx / n, self.sy / n
        vx = self.sxx / n - mx * mx
        vy = self.syy / n - my * my
        if vx <= 1e-12:
            return "%s n=%d mean_ktok=%.2f mean_ms=%.3f (no spread in tokens)" % (label, n, mx, my)
        cov = self.sxy / n - mx * my
        b = cov / vx
        r2 = cov * cov / (vx * vy) if vy > 1e-12 else 0.0
        return "%s n=%d mean_ktok=%.2f mean_ms=%.3f a_ms=%.3f b_ms_per_ktok=%.4f r2=%.3f" % (
            label, n, mx, my, my - b * mx, b, r2)


_EVICT_AHEAD_LB_SPANS = ("ilb", "lb", "lock", "prep", "spec", "load", "commit", "fin", "issue")


class _EvictAhead:
    """Evict-ahead at the PP prefill loop's post-launch point, and untraced stamps
    (scheduler thread only).

    Rank agreement: every input of the decision is the same on every PP/TP rank at
    this loop point: the waiting queue (same requests in the same order, matched
    against the same tree), the chunked request, the FULL pool size and its free
    size (same admissions, frees and evictions so far), the page and chunk sizes and
    the pass count. The eviction is the stock evict_to_free_tokens, so the victims
    are the stock walk's. Nothing here reads a clock, an event or a rank-local queue;
    the stamps only time and count."""

    def __init__(self, cache, *, ahead: bool, chunk_tokens: int):
        import hashlib

        self.cache = cache
        self.ahead = ahead
        self.tid = threading.get_ident()
        self.head_reqs = max(0, int(os.environ.get("SGLANG_PP_PREFILL_EVICT_AHEAD_HEAD_REQS", "2")))
        self.max_fraction = float(
            os.environ.get("SGLANG_PP_PREFILL_EVICT_AHEAD_MAX_FRACTION", "0.04")
        )
        self.log_every = max(
            1, int(os.environ.get("SGLANG_PP_PREFILL_EVICT_AHEAD_LOG_EVERY", "500"))
        )
        self.chunk_tokens = max(0, int(chunk_tokens or 0))
        self.pool_tokens = int(cache.token_to_kv_pool_allocator.size)
        page = cache.page_size
        self.cap_tokens = int(self.pool_tokens * self.max_fraction) // page * page
        self.site = "other"
        self.depth = 0
        self.in_lb = 0
        # Device evictions by site: [calls, seconds, tokens], window and total.
        self.ev: dict[str, list] = {}
        self.ev_total: dict[str, list] = {}
        self.lb = {name: [0, 0.0] for name in _EVICT_AHEAD_LB_SPANS}
        self.passes = 0
        self.win_passes = 0
        self.win_forwards = 0
        self.admit_s = 0.0
        # Decision counters (window): triggered, skipped with room, capped, short.
        self.trig = self.skip_room = self.capped = self.short = 0
        self.want_tokens = self.freed_tokens = 0
        # Queued heads passed over because admission holds their storage prefetch
        # (window), and write_back blocking fallbacks taken inside the ahead walk.
        self.skip_held = 0
        self.ahead_blocking = 0
        self.digest = hashlib.blake2b(digest_size=8)
        self.digest_passes = 0
        # SGLANG_PP_PREFILL_EVICT_AHEAD_MARK (float in (0.5, 0.999), unset: off): the
        # ahead pass keeps the device pool at this occupancy instead of sizing for the
        # next heads (the L3 writer's watermark tick, on the device pool).
        self.mark, self.mark_max_tokens = self.read_mark_words(ahead, page)
        if self.mark:
            self.mark_free = int((1.0 - self.mark) * self.pool_tokens) + 1
            # Per-pass and per-call fits of ms = a + b * tokens over the ahead site.
            self.fit_pass = [_Ols(), _Ols()]  # window, total
            self.fit_call = [_Ols(), _Ols()]
            self.mark_calls = 0
        # SGLANG_PP_PREFILL_EVICT_AHEAD_AT=ingest (mark mode only): the mark pass runs at
        # the PP loop top (loop_top) instead of here at pass_end, so it falls in the
        # stage's launch-credit or relay-input wait rather than between its relay input
        # and its relay output.
        self.at_loop_top = self.read_at_loop_top(ahead, self.mark)
        self._wrap()

    @staticmethod
    def read_mark_words(ahead: bool, page: int, warn: bool = True) -> tuple:
        """(mark, mark_max_tokens) from the two env words: (0.0, 0) when evict-ahead is
        off or the mark is unset or invalid; the cap is page-rounded up and 0 when
        unparsable. The one parse the engine's init and the stage vote both use."""
        if not ahead:
            return 0.0, 0
        raw = os.environ.get("SGLANG_PP_PREFILL_EVICT_AHEAD_MARK", "").strip()
        if not raw:
            return 0.0, 0
        try:
            mark = float(raw)
        except ValueError:
            mark = 0.0
        if not 0.5 < mark < 0.999:
            if warn:
                logger.warning(
                    "SGLANG_PP_PREFILL_EVICT_AHEAD_MARK=%r is not a float in (0.5, 0.999): "
                    "ignored, evict-ahead sizes for the next heads",
                    raw,
                )
            return 0.0, 0
        raw_cap = os.environ.get("SGLANG_PP_PREFILL_EVICT_AHEAD_MARK_MAX_TOKENS", "").strip()
        cap = 0
        if raw_cap:
            try:
                cap = max(0, int(raw_cap))
            except ValueError:
                if warn:
                    logger.warning(
                        "SGLANG_PP_PREFILL_EVICT_AHEAD_MARK_MAX_TOKENS=%r is not an integer: "
                        "ignored, the mark pass is not capped",
                        raw_cap,
                    )
        return mark, -(-cap // page) * page

    @staticmethod
    def read_at_loop_top(ahead: bool, mark: float, warn: bool = True) -> bool:
        """SGLANG_PP_PREFILL_EVICT_AHEAD_AT: post_launch (default) or ingest. ingest
        needs the mark mode (its pass reads no queue); otherwise it is ignored with a
        warning. The one parse the engine's init and the stage vote both use."""
        raw = os.environ.get("SGLANG_PP_PREFILL_EVICT_AHEAD_AT", "").strip().lower()
        if raw in ("", "post_launch"):
            return False
        if raw != "ingest":
            if warn:
                logger.warning(
                    "SGLANG_PP_PREFILL_EVICT_AHEAD_AT=%r is not post_launch or ingest: "
                    "ignored, evict-ahead runs after the launch",
                    raw,
                )
            return False
        if not (ahead and mark):
            if warn:
                logger.warning(
                    "SGLANG_PP_PREFILL_EVICT_AHEAD_AT=ingest needs SGLANG_PP_PREFILL_EVICT_AHEAD=1 "
                    "and SGLANG_PP_PREFILL_EVICT_AHEAD_MARK: ignored, evict-ahead runs after "
                    "the launch"
                )
            return False
        return True

    def mark_text(self) -> str:
        """The engage line's mark fields (empty with the word unset)."""
        if not self.mark:
            return ""
        return " mark=%.4f (free target %d of %d tokens) mark_max_tokens=%d%s" % (
            self.mark,
            self.mark_free,
            self.pool_tokens,
            self.mark_max_tokens,
            " at=ingest (PP loop top, before the launch-credit wait or relay input)"
            if self.at_loop_top
            else "",
        )

    # ---- decision ----

    def _held(self, req) -> bool:
        """Admission holds this queued request's storage prefetch: an L3 lookup or read
        it waits on for up to ADMISSION_WAIT_POLLS polls (the state re-query holds every
        node-start lookup this way), so the next admission skips it. Read from what this
        pass's admission left (its poll counters and the prefetch table, which change
        only in admission and in the synced drains), so it is the same on every rank."""
        handle = getattr(req, "cache_request_handle", None)
        if handle is None:
            return False
        info = self.cache.ongoing_prefetch.get(handle)
        if info is None:
            return False
        op = info.operation
        return bool(
            getattr(op, "k31_gate_query_waits", 0)
            or getattr(op, "k31_admission_waits", 0)
        )

    def _want(self, waiting_queue, chunked_req) -> int:
        """Device tokens the next admission takes: the host hits it loads back, and
        its new tokens up to one chunk. Held heads are passed over: admission skips
        them, so the room goes to the next requests instead."""
        page = self.cache.page_size
        loads = extend = 0
        heads = []
        if chunked_req is not None:
            heads.append((chunked_req, False))
        taken = 0
        for req in waiting_queue:
            if taken >= self.head_reqs:
                break
            if self._held(req):
                self.skip_held += 1
                continue
            heads.append((req, True))
            taken += 1
        for req, queued in heads:
            seq = len(req.origin_input_ids) + len(req.output_ids)
            # The chunked request's prefix_len advances to extend_end only when the
            # next pass processes this chunk, so its in-flight chunk is already
            # taken: count from extend_end.
            if not queued and req.extend_end is not None:
                dev = int(req.extend_end)
            else:
                dev = int(req.prefix_len or 0)
            host = int(req.host_hit_length or 0) if queued else 0
            loads += -(-host // page) * page
            extend += max(0, seq - dev - host)
        extend = min(extend, self.chunk_tokens)
        return loads + -(-extend // page) * page

    def pass_end(self, waiting_queue, chunked_req, launched: bool) -> None:
        self.passes += 1
        self.win_passes += 1
        if launched:
            self.win_forwards += 1
        if self.ahead and not self.at_loop_top:
            self._evict_ahead(waiting_queue, chunked_req)
        # Idle loop spins count as passes but not forwards: log every log_every
        # forwards, so the window is never idle and ms_fwd divides by real forwards.
        if launched and self.win_forwards >= self.log_every:
            self._log()

    def loop_top(self) -> None:
        """The mark pass at the PP loop top (SGLANG_PP_PREFILL_EVICT_AHEAD_AT=ingest).
        Its inputs are the pool sizes left by the previous pass, the same on every
        stage there: that pass's result, releases and sends are done, this pass's
        ingest, bootstrap and admission have not run."""
        self._evict_ahead(None, None)

    def _evict_ahead(self, waiting_queue, chunked_req) -> None:
        import struct

        cache = self.cache
        if self.mark:
            # Mark mode: need = int((1 - mark) * size) + 1 - available, as the L3 tick.
            # evict_to_free_tokens takes the free target (need + available).
            avail = cache._component_available_size(ComponentType.FULL)
            need = self.mark_free - avail
            if self.mark_max_tokens and need > self.mark_max_tokens:
                need = self.mark_max_tokens
                self.capped += 1
            want = avail + need if need > 0 else 0
        else:
            want = self._want(waiting_queue, chunked_req)
            if want > self.cap_tokens:
                want = self.cap_tokens
                self.capped += 1
            avail = cache._component_available_size(ComponentType.FULL)
        after = avail
        if want > avail:
            wb = getattr(cache, "_k31_wb_async_stats", None)
            wb0 = wb[2] if wb is not None else 0
            row0 = self.ev.get("ahead")
            n0, s0, t0 = row0 if row0 is not None else (0, 0.0, 0)
            self.site = "ahead"
            try:
                cache.token_to_kv_pool_allocator.evict_to_free_tokens(cache, want)
            finally:
                self.site = "other"
                if wb is not None:
                    self.ahead_blocking += wb[2] - wb0
            after = cache._component_available_size(ComponentType.FULL)
            self.trig += 1
            self.want_tokens += want - avail
            self.freed_tokens += after - avail
            if after < want:
                self.short += 1
            if self.mark:
                row = self.ev.get("ahead")
                if row is not None:
                    # This pass's eviction calls, tokens and ms.
                    dn, ds, dt = row[0] - n0, row[1] - s0, row[2] - t0
                    self.mark_calls += dn
                    for fit in self.fit_pass:
                        fit.add(dt / 1e3, ds * 1e3)
        elif want > 0 or (self.mark and avail >= self.mark_free):
            self.skip_room += 1
        self.digest.update(struct.pack("<qqqq", self.passes, want, avail, after))
        self.digest_passes = self.passes

    # ---- stamps (untraced perf_counter; timing labels only) ----

    def _wrap(self) -> None:
        cache = self.cache
        pc = time.perf_counter
        tid = self.tid

        evict_impl = cache._evict_impl

        def timed_evict_impl(*args, **kwargs):
            if self.depth or threading.get_ident() != tid:
                return evict_impl(*args, **kwargs)
            self.depth += 1
            t0 = pc()
            try:
                result = evict_impl(*args, **kwargs)
            finally:
                self.depth -= 1
            dt = pc() - t0
            key = self.site + ("/lb" if self.in_lb else "")
            row = self.ev.get(key)
            if row is None:
                row = self.ev[key] = [0, 0.0, 0]
            row[0] += 1
            row[1] += dt
            row[2] += int(result.num_tokens_evicted)
            if self.mark and key == "ahead":
                for fit in self.fit_call:
                    fit.add(int(result.num_tokens_evicted) / 1e3, dt * 1e3)
            return result

        cache._evict_impl = timed_evict_impl

        def span(name, fn, lb_only=False, enters_lb=False):
            row = self.lb[name]

            def wrapped(*args, **kwargs):
                if threading.get_ident() != tid or (lb_only and not self.in_lb):
                    return fn(*args, **kwargs)
                if enters_lb:
                    self.in_lb += 1
                t0 = pc()
                try:
                    return fn(*args, **kwargs)
                finally:
                    row[0] += 1
                    row[1] += pc() - t0
                    if enters_lb:
                        self.in_lb -= 1

            return wrapped

        cache.init_load_back = span("ilb", cache.init_load_back)
        cache.load_back = span("lb", cache.load_back, enters_lb=True)
        cache.inc_lock_ref = span("lock", cache.inc_lock_ref, lb_only=True)
        cache.inc_host_lock_ref = span("lock", cache.inc_host_lock_ref, lb_only=True)
        cache.ready_to_load_host_cache = span("issue", cache.ready_to_load_host_cache)
        for comp in cache._components_tuple:
            comp.prepare_load_back = span("prep", comp.prepare_load_back, lb_only=True)
            comp.finalize_load_back = span("fin", comp.finalize_load_back, lb_only=True)
        core = cache.tree_core
        core.build_load_back_spec = span("spec", core.build_load_back_spec, lb_only=True)
        core.commit_load_back = span("commit", core.commit_load_back, lb_only=True)
        cc = cache.cache_controller
        if cc is not None:
            cc.load = span("load", cc.load, lb_only=True)

    def _mark_text_stats(self) -> str:
        """Mark mode: this window's and the run's per-pass and per-call cost fits of the
        ahead eviction (CPU or served host time, whichever process this is)."""
        if not self.mark:
            return ""
        return " | mark=%.4f calls=%d | %s | %s | total: %s | %s%s" % (
            self.mark,
            self.mark_calls,
            self.fit_pass[0].text("pass-fit"),
            self.fit_call[0].text("call-fit"),
            self.fit_pass[1].text("pass-fit"),
            self.fit_call[1].text("call-fit"),
            " | at=ingest" if self.at_loop_top else "",
        )

    def _log(self) -> None:
        fwd = max(self.win_forwards, 1)
        parts = []
        for key in sorted(self.ev):
            n, s, tok = self.ev[key]
            parts.append("%s n=%d tok=%d ms=%.1f ms_fwd=%.3f" % (key, n, tok, s * 1e3, s * 1e3 / fwd))
            tot = self.ev_total.setdefault(key, [0, 0.0, 0])
            tot[0] += n
            tot[1] += s
            tot[2] += tok
        lb = " ".join(
            "%s=%d/%.3f" % (name, n, s * 1e3 / fwd) for name, (n, s) in self.lb.items()
        )
        logger.info(
            "PP prefill evict-ahead stats: passes=%d forwards=%d ahead=%d "
            "triggered=%d skipped_room=%d capped=%d short=%d want_tok=%d freed_tok=%d "
            "skip_held=%d ahead_blocking=%d "
            "digest=%s@%d | admit_ms_fwd=%.3f | evict %s | lb calls/ms_fwd %s%s",
            self.passes,
            self.win_forwards,
            int(self.ahead),
            self.trig,
            self.skip_room,
            self.capped,
            self.short,
            self.want_tokens,
            self.freed_tokens,
            self.skip_held,
            self.ahead_blocking,
            self.digest.hexdigest(),
            self.digest_passes,
            self.admit_s * 1e3 / fwd,
            "; ".join(parts) or "-",
            lb,
            self._mark_text_stats(),
        )
        if self.mark:
            for fit in (self.fit_pass[0], self.fit_call[0]):
                fit.reset()
            self.mark_calls = 0
        self.ev = {}
        for row in self.lb.values():
            # In place: the span wrappers hold these rows.
            row[0] = 0
            row[1] = 0.0
        self.win_passes = self.win_forwards = 0
        self.admit_s = 0.0
        self.trig = self.skip_room = self.capped = self.short = 0
        self.want_tokens = self.freed_tokens = 0
        self.skip_held = self.ahead_blocking = 0
