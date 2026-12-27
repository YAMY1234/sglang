from __future__ import annotations

import logging

from sglang.srt.environ import envs
from sglang.srt.managers.prefill_delayer import PrefillDelayerSinglePassExecutor
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    mamba_cache_chunk_size,
    mamba_checkpoint_grid,
)
from sglang.srt.utils import get_bool_env_var, is_gfx95_supported, is_hip

_ROUTING_KEY_POLICY_DEBUG_LOG = get_bool_env_var("SGLANG_ROUTING_KEY_POLICY_DEBUG_LOG")
logger = logging.getLogger(__name__)
# A served boot proves each switch by its line, printed once per process.
_SPF_TOPUP_LINE = (
    "[k31-spf-topup] on: a chunk the SPF limit cut is topped up after admission"
)
_CUT_KEPT_LINE = "[k31-branch-cut-kept] on: no branch-head cut for a request P's tree does not keep"
_spf_topup_said = False
_cut_kept_said = False

# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Request scheduler policy"""

import math
import os
import random
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple, Union

import torch

from sglang.srt.dllm.config import DllmConfig
from sglang.srt.managers.schedule_batch import (
    Req,
    ScheduleBatch,
    count_branch_split_cut,
    split_cached_prefix_by_tier,
)
from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.allocator.swa import (
    SWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.unified_hybrid_swa import (
    UnifiedMambaSWATokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.unified_mamba import (
    UnifiedMambaTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    InitLoadBackParams,
    InsertParams,
    MatchPrefixParams,
    zero_match_result,
)
from sglang.srt.mem_cache.common import match_kv_cache, touch_waiting_prefix
from sglang.srt.mem_cache.allocation import reclaim_mamba_slots
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, state_slots_needed
from sglang.srt.mem_cache.prefill_budget import park_chunked_prefill_enabled
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode
from sglang.srt.mem_cache.unified_cache.components import (
    CacheTransferPhase,
    ComponentType,
)
from sglang.srt.mem_cache.unified_cache.components.mamba import (
    mamba_branch_head_tracked,
    note_mamba_branch_head_event,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor import encoder_swa_replay

if TYPE_CHECKING:
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator

# Clip the estimation of max_new_tokens for the request whose max_new_tokens is very large.
# This can prevent the server from being too conservative.
# Note that this only clips the estimation in the scheduler but does not change the stop
# condition. The request can still generate tokens until it hits the unclipped max_new_tokens.
CLIP_MAX_NEW_TOKENS = int(
    os.environ.get("SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION", "4096")
)


@lru_cache(maxsize=1)
def _use_exact_chunk_fill() -> bool:
    """Whether to charge the chunked-prefill compute budget in tokens (gfx95 only).

    Gated on gfx95 because that is where the win is: the aiter absorb bmm picks
    its EVEN_MN specialization from M % BLOCK_SIZE_M, so a short batch costs 2x
    on that kernel, against 1% for the hipBLASLt GEMMs that just run one extra
    partial tile.
    """
    return envs.SGLANG_EXACT_CHUNK_FILL.get() and is_gfx95_supported()


# Threshold for in-batch prefix cache.
# If a request has a matched prefix length (against existing cache) less than this value,
# the scheduler runs the in-batch prefix caching check for this request.
# If we set it to -1, it means we disable in-batch prefix caching.
IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD = int(
    os.environ.get("IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD", "32")
)

# Threshold for in-batch prefix cache.
# If a request has a matched prefix length (within the waiting queue) larger than this value,
# the scheduler deprioritizes this request
IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD = int(
    os.environ.get("IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD", "32")
)

# Cache-aware ranking re-matches every waiting request each pass. With this on, it
# matches a request without output tokens on its own prompt array instead of a fresh
# concatenated copy, and keys the in-batch check on the first
# IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD tokens, the only ones that can
# decide it (as sgl-project/sglang#46022 does). Same matches, same decisions.
WAITING_PREFIX_MATCH_NO_COPY = (
    os.environ.get("SGLANG_K31_WAITING_PREFIX_MATCH_NO_COPY", "").strip() == "1"
)
# The no-copy path logs its cost every this many passes.
WAITING_PREFIX_MATCH_LOG_EVERY = 128


IGNORE_EOS_RESERVE_TOKENS = 1
# AMD/HIP-only: the prefill tile-budget admission control is part of the AMD
# compact extend-attention work and is gated on HIP (see _check_prefill_tile_budget),
# so non-AMD vendors keep the exact legacy scheduler behavior.
_IS_HIP = is_hip()
PREFILL_TILE_BUDGET = envs.SGLANG_PREFILL_TILE_BUDGET.get()
PREFILL_TILE_BUDGET_MODE = envs.SGLANG_PREFILL_TILE_BUDGET_MODE.get().strip().lower()
if PREFILL_TILE_BUDGET_MODE not in {"legacy", "compact"}:
    logger.warning(
        "Unsupported SGLANG_PREFILL_TILE_BUDGET_MODE=%s. Falling back to compact.",
        PREFILL_TILE_BUDGET_MODE,
    )
    PREFILL_TILE_BUDGET_MODE = "compact"

# Arbitrary; bounds per-round prefix work on the waiting queue.
WAITING_QUEUE_PREFIX_MATCH_MAX = 128
# Bound the walk cost using scheduling passes, which agree across TP ranks.
WAITING_PREFIX_REFRESH_INTERVAL = 32


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


# Shortest-prefill-first aging, after sgl-project/sglang#49658
# (--shortest-prefill-aging-factor); both default to 0 = off.
SPF_AGING_FACTOR_ENV = "SGLANG_SPF_AGING_FACTOR"
SPF_AGING_MIN_CHUNK_FRACTION_ENV = "SGLANG_SPF_AGING_MIN_CHUNK_FRACTION"
# Deadline on the same token clock: a request that waited this many processed prefill
# tokens takes the next chunk slot, oldest first (0 = off).
SPF_MAX_WAIT_TOKENS_ENV = "SGLANG_SPF_MAX_WAIT_TOKENS"
# Engagement lines per process: the first few events, then every Nth.
_SPF_AGING_LOG_FIRST = 8
_SPF_AGING_LOG_EVERY = 1024


def _spf_aging_env_value(name: str) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else 0.0


def _spf_aging_should_log(count: int) -> bool:
    return count <= _SPF_AGING_LOG_FIRST or count % _SPF_AGING_LOG_EVERY == 0


def estimate_prefill_extend_tile_metrics(
    extend_lens: List[int], block_m: int
) -> Dict[str, Union[int, float, List[int], None]]:
    """Estimate extend-attention query tiles per head for a prefill batch."""
    normalized_lens = [max(0, int(length)) for length in extend_lens]
    q_tiles = [
        _ceil_div(length, block_m) if length > 0 else 0 for length in normalized_lens
    ]
    legacy_tiles = len(q_tiles) * max(q_tiles) if q_tiles else 0
    compact_tiles = sum(q_tiles)
    saved_tiles = legacy_tiles - compact_tiles
    saved_ratio = saved_tiles / legacy_tiles if legacy_tiles else None
    return {
        "block_m": int(block_m),
        "request_count": len(normalized_lens),
        "extend_lens": normalized_lens,
        "q_tiles_per_request": q_tiles,
        "max_extend_len": max(normalized_lens) if normalized_lens else 0,
        "sum_extend_len": sum(normalized_lens),
        "legacy_q_tiles_per_head": legacy_tiles,
        "compact_q_tiles_per_head": compact_tiles,
        "saved_q_tiles_per_head": saved_tiles,
        "saved_q_tile_ratio": saved_ratio,
    }


class CacheAwarePolicy(Enum):
    """Scheduling policies that are aware of the tree cache."""

    LPM = "lpm"  # longest prefix match
    DFS_WEIGHT = "dfs-weight"  # depth-first search weighting
    HRRN = "hrrn"  # highest response ratio next, token-based aging
    SHORTEST_PREFILL_FIRST = "shortest-prefill-first"


class CacheAgnosticPolicy(Enum):
    """Scheduling policies that are not aware of the tree cache."""

    FCFS = "fcfs"  # first come first serve
    LOF = "lof"  # longest output first
    RANDOM = "random"
    ROUTING_KEY = "routing-key"  # prioritize by routing key frequency in running batch


class SchedulePolicy:
    Policy = Union[CacheAwarePolicy, CacheAgnosticPolicy]
    # Class defaults keep policies built without __init__ (test stubs) on the stock path.
    shortest_prefill_aging_factor: float = 0.0
    shortest_prefill_aging_min_chunk_fraction: float = 0.0
    shortest_prefill_max_wait_tokens: int = 0

    def __init__(
        self,
        policy: str,
        tree_cache: BasePrefixCache,
        enable_hierarchical_cache: bool,
        enable_priority_scheduling: bool,
        schedule_low_priority_values_first: bool,
        shortest_prefill_aging_factor: Optional[float] = None,
        shortest_prefill_aging_min_chunk_fraction: Optional[float] = None,
        shortest_prefill_max_wait_tokens: Optional[float] = None,
        shortest_prefill_chunk_size: Optional[int] = None,
    ):
        self.policy = self._validate_and_adjust_policy(policy, tree_cache)
        self.shortest_prefill_max_wait_tokens = self._resolve_shortest_prefill_deadline(
            shortest_prefill_max_wait_tokens
        )
        (
            self.shortest_prefill_aging_factor,
            self.shortest_prefill_aging_min_chunk_fraction,
        ) = self._resolve_shortest_prefill_aging(
            factor=shortest_prefill_aging_factor,
            min_chunk_fraction=shortest_prefill_aging_min_chunk_fraction,
        )
        self._spf_expired = 0
        self._spf_last_processed_tokens = 0
        self._spf_expired_sort_rank = self._expired_sort_rank(
            shortest_prefill_chunk_size
        )
        self._warn_shortest_prefill_deadline_config()
        self._spf_aged_heads = 0
        self._spf_aged_chunks = 0
        self._spf_floored_chunks = 0
        self.tree_cache = tree_cache
        self.enable_hierarchical_cache = enable_hierarchical_cache
        self.enable_priority_scheduling = enable_priority_scheduling
        self.schedule_low_priority_values_first = schedule_low_priority_values_first
        self.priority_sign = 1 if schedule_low_priority_values_first else -1
        self._shortest_prefill_calls = 0
        self._waiting_prefix_refresh_calls = 0
        self._prefix_match_passes = 0
        self._prefix_matched_at: Dict[str, int] = {}
        self._prefix_match_seconds = 0.0
        self._spf_processed_tokens = 0
        self._spf_aged_promotions = 0
        self._spf_last_promotion_call = -(1 << 30)
        # PP0 of a replayed PP prefill loop: the rids calc_priority matched (else None).
        self.match_log: Optional[List[str]] = None

        # It is used to find the matching prefix for in-batch prefix caching.
        self.waiting_queue_radix_tree = RadixCache.create_simulated()

    def calc_priority(
        self,
        waiting_queue: List[Req],
        running_batch: Optional[ScheduleBatch] = None,
        processed_tokens: int = 0,
        bootstrap_queue: List[Req] = [],
        chunked_req: Optional[Req] = None,
    ) -> None:
        policy = self._determine_active_policy(waiting_queue)

        # Cache-agnostic policies sort without matching; match anyway so the load
        # snapshot sees num_matched_prefix_tokens. Decode never prefills.
        if (
            not isinstance(policy, CacheAwarePolicy)
            and self.tree_cache.supports_fast_match_prefix()
            and get_disagg().disaggregation_mode != "decode"
        ):
            for r in waiting_queue:
                match_kv_cache(r, self.tree_cache)
                if self.match_log is not None:
                    self.match_log.append(r.rid)

        if self.policy == CacheAgnosticPolicy.FCFS:
            if self.enable_priority_scheduling:
                SchedulePolicy._sort_by_priority_and_fcfs(
                    waiting_queue, self.priority_sign
                )
        elif isinstance(policy, CacheAwarePolicy):
            match_start = time.perf_counter()
            temporary_deprioritized = self._compute_prefix_matches(
                waiting_queue, policy
            )
            self._prefix_match_seconds += time.perf_counter() - match_start
            if policy == CacheAwarePolicy.LPM:
                SchedulePolicy._sort_by_longest_prefix(
                    waiting_queue, temporary_deprioritized
                )
            elif policy == CacheAwarePolicy.DFS_WEIGHT:
                SchedulePolicy._sort_by_dfs_weight(waiting_queue, self.tree_cache)
            elif policy == CacheAwarePolicy.HRRN:
                SchedulePolicy._sort_by_hrrn(
                    waiting_queue, temporary_deprioritized, processed_tokens
                )
            elif policy == CacheAwarePolicy.SHORTEST_PREFILL_FIRST:
                if self.shortest_prefill_token_clock:
                    self._sort_by_aged_shortest_prefill(
                        waiting_queue,
                        temporary_deprioritized,
                        processed_tokens=processed_tokens,
                    )
                else:
                    SchedulePolicy._sort_by_shortest_prefill(
                        waiting_queue, temporary_deprioritized
                    )
                self._spf_processed_tokens = processed_tokens
                if chunked_req is None:
                    self._promote_aged_prefill(waiting_queue, temporary_deprioritized)
                self._shortest_prefill_calls += 1
                if waiting_queue and self._shortest_prefill_calls % 128 == 1:
                    # prefix_match_ms: mean prefix-match time per pass since the last line.
                    logger.info(
                        "Experimental shortest-prefill-first: queue=%d shortest_uncached=%d "
                        "prefix_match_ms=%.2f aged_promotions=%d",
                        len(waiting_queue),
                        self._shortest_prefill_work(waiting_queue[0]),
                        1e3 * self._prefix_match_seconds / 128,
                        self._spf_aged_promotions,
                    )
                    self._prefix_match_seconds = 0.0
            else:
                raise ValueError(f"Unknown CacheAware Policy: {policy=}")
        else:
            if policy == CacheAgnosticPolicy.FCFS:
                pass
            elif policy == CacheAgnosticPolicy.LOF:
                SchedulePolicy._sort_by_longest_output(
                    waiting_queue,
                    self.enable_priority_scheduling,
                    self.priority_sign,
                )
            elif policy == CacheAgnosticPolicy.RANDOM:
                SchedulePolicy._sort_randomly(waiting_queue)
            elif policy == CacheAgnosticPolicy.ROUTING_KEY:
                if running_batch is not None:
                    SchedulePolicy._sort_by_routing_key(waiting_queue, running_batch)
            else:
                raise ValueError(f"Unknown CacheAgnostic Policy: {policy=}")

        self._touch_waiting_prefixes(policy, waiting_queue, bootstrap_queue)

    def replay_prefix_matches(self, reqs: List[Req]) -> None:
        """PP stages 1..n-1: the matches PP0's calc_priority made in this pass, in its order."""
        for r in reqs:
            match_kv_cache(r, self.tree_cache)

    def _touch_waiting_prefixes(
        self,
        policy: Policy,
        waiting_queue: List[Req],
        bootstrap_queue: List[Req] = [],
    ) -> None:
        # Head last, so LRU evicts in reverse admission order; cache-aware policies
        # already touch while matching, and other eviction strategies ignore recency.
        bootstrap_max = envs.SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX.get()
        if (
            isinstance(policy, CacheAwarePolicy)
            or not (waiting_queue or (bootstrap_queue and bootstrap_max > 0))
            or not envs.SGLANG_ENABLE_WAITING_PREFIX_REFRESH.get()
            or get_disagg().disaggregation_mode == "decode"
            or get_memory().radix_eviction_policy.lower() != "lru"
            or self.tree_cache.supports_fast_match_prefix()
            or not self.tree_cache.supports_prefix_sharing()
        ):
            return
        refresh = (
            self._waiting_prefix_refresh_calls % WAITING_PREFIX_REFRESH_INTERVAL == 0
        )
        self._waiting_prefix_refresh_calls += 1
        if not refresh:
            return
        # Bootstrap-queued requests run after the waiting queue, so touch them first.
        for r in reversed(bootstrap_queue[:bootstrap_max]):
            touch_waiting_prefix(r, self.tree_cache)
        for r in reversed(waiting_queue[:WAITING_QUEUE_PREFIX_MATCH_MAX]):
            touch_waiting_prefix(r, self.tree_cache)

    def _determine_active_policy(self, waiting_queue: List[Req]) -> Policy:
        if (
            self.policy
            in (
                CacheAwarePolicy.LPM,
                CacheAwarePolicy.HRRN,
            )
            and len(waiting_queue) > WAITING_QUEUE_PREFIX_MATCH_MAX
        ):
            # Turn off the expensive prefix matching and sorting when the #queue is large.
            return CacheAgnosticPolicy.FCFS
        return self.policy

    def waiting_queue_prefix_matched(self, waiting_queue: List[Req]) -> bool:
        policy = self._determine_active_policy(waiting_queue)
        return (
            isinstance(policy, CacheAwarePolicy)
            or self.tree_cache.supports_fast_match_prefix()
        )

    def _resolve_shortest_prefill_aging(
        self, *, factor: Optional[float], min_chunk_fraction: Optional[float]
    ) -> Tuple[float, float]:
        if factor is None:
            factor = _spf_aging_env_value(SPF_AGING_FACTOR_ENV)
        if min_chunk_fraction is None:
            min_chunk_fraction = _spf_aging_env_value(SPF_AGING_MIN_CHUNK_FRACTION_ENV)
        if not math.isfinite(factor) or factor < 0:
            raise ValueError(
                f"{SPF_AGING_FACTOR_ENV} must be finite and >= 0, got {factor}"
            )
        if not math.isfinite(min_chunk_fraction) or not 0 <= min_chunk_fraction <= 1:
            raise ValueError(
                f"{SPF_AGING_MIN_CHUNK_FRACTION_ENV} must be in [0, 1], "
                f"got {min_chunk_fraction}"
            )
        # Env-driven, so a role on another policy (e.g. a decode sharing the env) is
        # warned and left unchanged instead of refusing to start.
        if (factor or min_chunk_fraction) and (
            self.policy != CacheAwarePolicy.SHORTEST_PREFILL_FIRST
        ):
            logger.warning(
                "Shortest-prefill-first aging ignored: schedule policy is %s",
                self.policy.value,
            )
            return 0.0, 0.0
        if min_chunk_fraction and not (factor or self.shortest_prefill_max_wait_tokens):
            logger.warning(
                "%s ignored: it needs %s > 0 or %s > 0",
                SPF_AGING_MIN_CHUNK_FRACTION_ENV,
                SPF_AGING_FACTOR_ENV,
                SPF_MAX_WAIT_TOKENS_ENV,
            )
            min_chunk_fraction = 0.0
        if factor:
            logger.info(
                "Shortest-prefill-first aging on: factor=%g min_chunk_fraction=%g "
                "(rank = uncached work - factor x prefill tokens processed while "
                "waiting; batch-derived, identical on every rank)%s",
                factor,
                min_chunk_fraction,
                "; SGLANG_SPF_MAX_WAIT_S is ignored"
                if envs.SGLANG_SPF_MAX_WAIT_S.get() > 0
                else "",
            )
        return float(factor), float(min_chunk_fraction)

    def _resolve_shortest_prefill_deadline(self, tokens: Optional[float]) -> int:
        if tokens is None:
            tokens = _spf_aging_env_value(SPF_MAX_WAIT_TOKENS_ENV)
        if not math.isfinite(tokens) or tokens < 0:
            raise ValueError(f"{SPF_MAX_WAIT_TOKENS_ENV} must be >= 0, got {tokens}")
        if tokens and self.policy != CacheAwarePolicy.SHORTEST_PREFILL_FIRST:
            logger.warning(
                "%s ignored: schedule policy is %s",
                SPF_MAX_WAIT_TOKENS_ENV,
                self.policy.value,
            )
            return 0
        if tokens:
            logger.info(
                "Shortest-prefill-first deadline on: max_wait_tokens=%d (a request of "
                "a chunk or more that waited this many processed prefill tokens takes "
                "the next chunk slot, oldest first; batch-derived, identical on every "
                "rank)",
                int(tokens),
            )
        return int(tokens)

    @property
    def shortest_prefill_token_clock(self) -> bool:
        return bool(
            self.shortest_prefill_aging_factor or self.shortest_prefill_max_wait_tokens
        )

    def _expired_sort_rank(self, chunk_size: Optional[int]) -> float:
        # Expired requests sort after the requests that fit one full pass: under SPF
        # only one request chunks at a time and admission stops at the first misfit,
        # so an expired request first in line would block every short one.
        if not self.shortest_prefill_max_wait_tokens:
            return 0.0
        if chunk_size is None:
            chunk_size = get_schedule().chunked_prefill_size
        if chunk_size is None or chunk_size <= 0:
            return -math.inf
        return float(chunk_size)

    def _warn_shortest_prefill_deadline_config(self) -> None:
        # Both settings replayed far worse on a saturated prefill (aging: aged requests
        # take the chunk slot ahead of expired ones; no floor: expired chunks take
        # whole passes), so make them visible to a startup gate.
        if self.shortest_prefill_token_clock and envs.SGLANG_SPF_AGE_TOKENS.get() > 0:
            # Two wait bounds would each move the head; the token clock takes the slot.
            logger.warning(
                "Shortest-prefill-first deadline misconfigured: SGLANG_SPF_AGE_TOKENS "
                "> 0 beside %s or %s",
                SPF_MAX_WAIT_TOKENS_ENV,
                SPF_AGING_FACTOR_ENV,
            )
        if not self.shortest_prefill_max_wait_tokens:
            return
        if self.shortest_prefill_aging_factor:
            logger.warning(
                "Shortest-prefill-first deadline misconfigured: %s > 0 with %s > 0",
                SPF_MAX_WAIT_TOKENS_ENV,
                SPF_AGING_FACTOR_ENV,
            )
        if not self.shortest_prefill_aging_min_chunk_fraction:
            logger.warning(
                "Shortest-prefill-first deadline misconfigured: %s > 0 with %s = 0",
                SPF_MAX_WAIT_TOKENS_ENV,
                SPF_AGING_MIN_CHUNK_FRACTION_ENV,
            )

    def _validate_and_adjust_policy(
        self, policy: str, tree_cache: BasePrefixCache
    ) -> Policy:
        """
        Validates the policy and adjusts it if necessary based on tree cache settings.
        """
        try:
            policy_enum = CacheAwarePolicy(policy)
            if getattr(tree_cache, "disable", True):
                if policy_enum == CacheAwarePolicy.SHORTEST_PREFILL_FIRST:
                    raise ValueError(
                        "Experimental shortest-prefill-first requires prefix caching"
                    )
                # If tree_cache is disabled, using CacheAgnosticPolicy policy
                return CacheAgnosticPolicy.FCFS
            return policy_enum
        except ValueError:
            try:
                return CacheAgnosticPolicy(policy)
            except ValueError:
                raise ValueError(f"Unknown schedule_policy: {policy=}")

    def _compute_prefix_matches(
        self, waiting_queue: List[Req], policy: CacheAwarePolicy
    ) -> Set[int]:
        temporary_deprioritized: Set[int] = set()
        no_copy = WAITING_PREFIX_MATCH_NO_COPY
        start = time.perf_counter() if no_copy else 0.0
        num_candidates = copies_skipped = 0
        self.waiting_queue_radix_tree.reset()
        rematch = self._prefix_rematch_rids(waiting_queue, policy)

        for r in waiting_queue:
            if (rematch is not None or no_copy) and not r.output_ids:
                # Read-only here: the tree copies the key, and nothing mutates
                # origin_input_ids in place.
                prefix_ids = r.origin_input_ids
                copies_skipped += 1
            else:
                prefix_ids = r.origin_input_ids + r.output_ids
            extra_key = r.extra_key
            cache_salt = r.cache_salt
            # A skipped request keeps the prefix fields of its last match.
            if rematch is None or r.rid in rematch:
                match_result = match_kv_cache(r, self.tree_cache, prefix_ids)
                if self.match_log is not None:
                    self.match_log.append(r.rid)

            # NOTE(sang): This logic is for in-batch prefix caching;
            # If there are more than 1 request that have small matching prefix from
            # existing cache, but all those requests share the same prefix, we prefer
            # to schedule only one of them so that we can increase the cache hit rate.
            # We prefer to set IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD > 0 because too small
            # threshold means we cannot use in-batch prefix caching for short prefixes.
            # It is kind of common when the engine is long running (e.g., imagine the prefix "the").
            if r.prefix_len <= IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD:
                if no_copy:
                    # A match of the first DEPRIORITIZE_THRESHOLD tokens is >= the
                    # threshold exactly when a match of the whole prompt is.
                    prefix_ids = prefix_ids[
                        : max(0, IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD)
                    ]
                    num_candidates += 1
                match_result = self.waiting_queue_radix_tree.match_prefix(
                    MatchPrefixParams(
                        key=RadixKey(
                            token_ids=prefix_ids,
                            extra_key=extra_key,
                            cache_salt=cache_salt,
                        )
                    )
                )
                if envs.SGLANG_RADIX_FORCE_MISS.get():
                    match_result = zero_match_result(
                        self.waiting_queue_radix_tree, match_result, extra_key=extra_key
                    )
                if (
                    match_result.device_prefix_len
                    >= IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD
                ):
                    temporary_deprioritized.add(r.rid)
                else:
                    # Insert with a dummy key
                    self.waiting_queue_radix_tree.insert(
                        InsertParams(
                            key=RadixKey(
                                token_ids=prefix_ids,
                                extra_key=extra_key,
                                cache_salt=cache_salt,
                            ),
                            value=torch.empty(len(prefix_ids), dtype=torch.bool),
                        )
                    )
        if no_copy:
            self._note_prefix_match_pass(
                seconds=time.perf_counter() - start,
                queue_len=len(waiting_queue),
                num_candidates=num_candidates,
                copies_skipped=copies_skipped,
                rematched=len(waiting_queue) if rematch is None else len(rematch),
            )
        return temporary_deprioritized

    # [passes, seconds, queued, candidates, copies skipped, rematched]; None until
    # the first pass.
    _prefix_match_stats: Optional[List[Union[int, float]]] = None

    def _note_prefix_match_pass(
        self,
        *,
        seconds: float,
        queue_len: int,
        num_candidates: int,
        copies_skipped: int,
        rematched: int,
    ) -> None:
        stats = self._prefix_match_stats
        if stats is None:
            logger.info(
                "Waiting-queue prefix match without token copies on "
                "(SGLANG_K31_WAITING_PREFIX_MATCH_NO_COPY=1): in-batch key %d tokens",
                max(0, IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD),
            )
            stats = self._prefix_match_stats = [0, 0.0, 0, 0, 0, 0]
        stats[0] += 1
        stats[1] += seconds
        stats[2] += queue_len
        stats[3] += num_candidates
        stats[4] += copies_skipped
        stats[5] += rematched
        if stats[0] % WAITING_PREFIX_MATCH_LOG_EVERY == 0:
            passes = WAITING_PREFIX_MATCH_LOG_EVERY
            logger.info(
                "Waiting-queue prefix match: passes=%d mean_ms=%.3f last_ms=%.3f "
                "mean_queue=%.1f mean_candidates=%.1f copies_skipped=%d "
                "rematched=%d (refresh passes %d)",
                stats[0],
                stats[1] * 1e3 / passes,
                seconds * 1e3,
                stats[2] / passes,
                stats[3] / passes,
                stats[4],
                stats[5],
                envs.SGLANG_SPF_MATCH_REFRESH_PASSES.get(),
            )
            stats[1:] = [0.0, 0, 0, 0, 0]

    def _prefix_rematch_rids(
        self, waiting_queue: List[Req], policy: CacheAwarePolicy
    ) -> Optional[Set[str]]:
        """With SGLANG_SPF_MATCH_REFRESH_PASSES=N under shortest-prefill-first,
        the rids to match this pass: new requests plus the ceil(len/N) whose last
        match is oldest. None matches every request. Admission re-matches anyway."""
        refresh_passes = envs.SGLANG_SPF_MATCH_REFRESH_PASSES.get()
        if refresh_passes <= 0 or policy != CacheAwarePolicy.SHORTEST_PREFILL_FIRST:
            return None
        this_pass = self._prefix_match_passes
        self._prefix_match_passes += 1
        matched_at = self._prefix_matched_at
        # Pass counts and queue order agree across ranks, so every rank picks
        # the same requests.
        seen = sorted(
            (r for r in waiting_queue if r.rid in matched_at),
            key=lambda r: matched_at[r.rid],
        )
        rematch = {r.rid for r in waiting_queue if r.rid not in matched_at}
        budget = -(-len(waiting_queue) // refresh_passes)
        rematch.update(r.rid for r in seen[:budget])
        self._prefix_matched_at = {
            r.rid: this_pass if r.rid in rematch else matched_at[r.rid]
            for r in waiting_queue
        }
        return rematch

    @staticmethod
    def _shortest_prefill_work(r: Req) -> int:
        return max(
            1,
            len(r.origin_input_ids) + len(r.output_ids) - r.num_matched_prefix_tokens,
        )

    @staticmethod
    def _sort_by_shortest_prefill(
        waiting_queue: List[Req], temporary_deprioritized: Set[int]
    ) -> None:
        # Prioritize short uncached prefills while deferring duplicate prefixes.
        waiting_queue.sort(
            key=lambda r: (
                r.rid in temporary_deprioritized,
                SchedulePolicy._shortest_prefill_work(r),
                r.time_stats.wait_queue_entry_time,
            )
        )

    def _spf_aged(self, req: Req) -> bool:
        # Age in prefilled tokens, which every PP/TP rank counts alike (wall time does not).
        age = envs.SGLANG_SPF_AGE_TOKENS.get()
        return age > 0 and (
            self._spf_processed_tokens - req.arrival_processed_tokens >= age
        )

    def _promote_aged_prefill(
        self, waiting_queue: List[Req], temporary_deprioritized: Set[int]
    ) -> None:
        """Move the longest-waiting aged request to the head. The caller skips
        this while a chunk is in flight: a second chunked request is refused."""
        aged = [
            i
            for i, r in enumerate(waiting_queue)
            if r.rid not in temporary_deprioritized and self._spf_aged(r)
        ]
        if not aged:
            return
        every = envs.SGLANG_SPF_AGE_EVERY_N.get()
        if every > 0 and self._shortest_prefill_calls - self._spf_last_promotion_call < every:
            return
        i = min(aged, key=lambda i: waiting_queue[i].arrival_processed_tokens)
        if i:
            waiting_queue.insert(0, waiting_queue.pop(i))
            self._spf_aged_promotions += 1
            self._spf_last_promotion_call = self._shortest_prefill_calls

    def shortest_prefill_chunk_limit(
        self,
        chunked_req: Req,
        waiting_queue: List[Req],
        budget: int,
        page_size: int,
        adder: Optional[PrefillAdder] = None,
        processed_tokens: Optional[int] = None,
    ) -> Optional[int]:
        """Cap the active prefill chunk to reserve tokens for shorter waiting requests."""
        if self.shortest_prefill_token_clock:
            return self._aged_shortest_prefill_chunk_limit(
                chunked_req=chunked_req,
                waiting_queue=waiting_queue,
                budget=budget,
                page_size=page_size,
                processed_tokens=(
                    self._spf_processed_tokens
                    if processed_tokens is None
                    else processed_tokens
                ),
                adder=adder,
            )
        if (
            self.policy != CacheAwarePolicy.SHORTEST_PREFILL_FIRST
            or budget < 2 * page_size
        ):
            return None
        remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
        # An aged chunk keeps a fixed share; shorter requests get the rest.
        keep = page_size
        if self._spf_aged(chunked_req):
            share = envs.SGLANG_SPF_AGED_CHUNK_SHARE.get()
            keep = max(page_size, int(budget * share) // page_size * page_size)
        reserved = 0
        reserved_kv = 0
        for req in waiting_queue:
            work = self._shortest_prefill_work(req)
            charge = _ceil_div(work, page_size) * page_size
            if work >= remaining or reserved + charge > budget - keep:
                break
            # A request the adder will park beside the chunk's reserved tail
            # must not shrink the chunk.
            headroom = (
                None if adder is None else adder.chunked_tail_headroom(chunked_req, req)
            )
            if headroom is not None:
                # Host hits load into device KV, so they are not free here.
                reserved_kv += (
                    _ceil_div(work + req.host_hit_length, page_size) + 1
                ) * page_size + min(
                    max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
                    CLIP_MAX_NEW_TOKENS,
                )
                if reserved_kv > headroom:
                    break
            reserved += charge
        if not reserved:
            return None
        # Page alignment keeps continuation boundaries allocator-compatible.
        return (budget - reserved) // page_size * page_size

    def _aged_shortest_prefill_rank(
        self, *, work: int, arrival_processed_tokens: int, processed_tokens: int
    ) -> Tuple[int, float]:
        # Every input is batch-derived (no clock), so every TP rank ranks alike;
        # the wait is bounded to about work / factor processed prefill tokens, or to
        # the deadline: past it a request outranks every live one, oldest first.
        waited_tokens = max(0, processed_tokens - arrival_processed_tokens)
        deadline = self.shortest_prefill_max_wait_tokens
        if deadline and waited_tokens >= deadline:
            return (0, arrival_processed_tokens)
        return (1, work - self.shortest_prefill_aging_factor * waited_tokens)

    def _sort_by_aged_shortest_prefill(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int,
    ) -> None:
        # Ties break by the arrival counter, then by the stable list order (the same
        # on every rank), not by the rank-local wait_queue_entry_time.
        def key(r: Req):
            work = SchedulePolicy._shortest_prefill_work(r)
            live, rank = self._aged_shortest_prefill_rank(
                work=work,
                arrival_processed_tokens=r.arrival_processed_tokens,
                processed_tokens=processed_tokens,
            )
            if live:
                return (r.rid in temporary_deprioritized, rank, r.arrival_processed_tokens)
            # Expired: no prefix deferral; behind only what fits one pass (or ages
            # ahead of it), oldest first.
            aged = work - self.shortest_prefill_aging_factor * (
                processed_tokens - r.arrival_processed_tokens
            )
            return (
                False,
                min(self._spf_expired_sort_rank, aged),
                r.arrival_processed_tokens,
            )

        waiting_queue.sort(key=key)
        if self.shortest_prefill_max_wait_tokens:
            self._note_expired(waiting_queue, processed_tokens)
        if waiting_queue:
            self._note_aged_head(
                waiting_queue, temporary_deprioritized, processed_tokens
            )

    def _note_expired(self, waiting_queue: List[Req], processed_tokens: int) -> None:
        # Each expiry is counted at the call whose counter interval crosses its
        # deadline (the same call on every rank).
        deadline = self.shortest_prefill_max_wait_tokens
        last, self._spf_last_processed_tokens = (
            self._spf_last_processed_tokens,
            processed_tokens,
        )
        for r in waiting_queue:
            waited = processed_tokens - r.arrival_processed_tokens
            if waited < deadline or last - r.arrival_processed_tokens >= deadline:
                continue
            self._spf_expired += 1
            if self._spf_expired <= 64 or self._spf_expired % 64 == 0:
                logger.info(
                    "SPF deadline: expired #%d rid=%s work=%d waited_tokens=%d queue=%d",
                    self._spf_expired,
                    r.rid,
                    SchedulePolicy._shortest_prefill_work(r),
                    waited,
                    len(waiting_queue),
                )

    def _note_aged_head(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        processed_tokens: int,
    ) -> None:
        head = waiting_queue[0]
        if head.rid in temporary_deprioritized:
            return
        head_work = SchedulePolicy._shortest_prefill_work(head)
        shortest = min(
            SchedulePolicy._shortest_prefill_work(r)
            for r in waiting_queue
            if r.rid not in temporary_deprioritized
        )
        if head_work <= shortest:
            return
        self._spf_aged_heads += 1
        if _spf_aging_should_log(self._spf_aged_heads):
            logger.info(
                "SPF aging: aged head #%d rid=%s work=%d waited_tokens=%d "
                "shortest_work=%d queue=%d",
                self._spf_aged_heads,
                head.rid,
                head_work,
                max(0, processed_tokens - head.arrival_processed_tokens),
                shortest,
                len(waiting_queue),
            )

    def _aged_shortest_prefill_chunk_limit(
        self,
        *,
        chunked_req: Req,
        waiting_queue: List[Req],
        budget: int,
        page_size: int,
        processed_tokens: int,
        adder: Optional[PrefillAdder] = None,
    ) -> Optional[int]:
        """sgl-project/sglang#49658: reserve only for waiters that outrank the chunk
        by aged rank. With SGLANG_SPF_AGING_MIN_CHUNK_FRACTION > 0, a chunk that aging
        lifts above the stock reservation gets at least fraction x budget instead,
        and the waiters that fit beside that floor keep the rest of the pass."""
        if budget < 2 * page_size:
            return None
        remaining = len(chunked_req.full_untruncated_fill_ids) - chunked_req.prefix_len
        chunked_rank = self._aged_shortest_prefill_rank(
            work=remaining,
            arrival_processed_tokens=chunked_req.arrival_processed_tokens,
            processed_tokens=processed_tokens,
        )
        if self.shortest_prefill_max_wait_tokens:
            # The chunk holds the only chunk slot, so it takes the rank of the oldest
            # expired waiter it blocks: it drains at the floor or more.
            chunked_rank = min(
                [chunked_rank]
                + [
                    k
                    for k in (
                        self._aged_shortest_prefill_rank(
                            work=SchedulePolicy._shortest_prefill_work(r),
                            arrival_processed_tokens=r.arrival_processed_tokens,
                            processed_tokens=processed_tokens,
                        )
                        for r in waiting_queue
                    )
                    if not k[0]
                ]
            )
        fraction = self.shortest_prefill_aging_min_chunk_fraction
        floor = max(page_size, int(budget * fraction) // page_size * page_size)
        # A waiter is reserved only if it fits beside the floor; one that cannot would
        # stop admission and leave the rest of the pass empty.
        plain_cap = budget - (floor if fraction else page_size)
        aged_reserved = plain_reserved = 0
        aged_open = plain_open = True
        # The stock rule's KV check, per reservation: a request the adder will park
        # beside the chunk's reserved tail must not shrink the chunk.
        aged_kv = plain_kv = 0
        for req in waiting_queue:
            if not (aged_open or plain_open):
                break
            work = SchedulePolicy._shortest_prefill_work(req)
            charge = _ceil_div(work, page_size) * page_size
            if aged_open:
                rank = self._aged_shortest_prefill_rank(
                    work=work,
                    arrival_processed_tokens=req.arrival_processed_tokens,
                    processed_tokens=processed_tokens,
                )
                aged_open = (
                    rank < chunked_rank and aged_reserved + charge <= budget - page_size
                )
            if plain_open:
                # The stock rule (shorter waiters first) on this queue order.
                plain_open = work < remaining and plain_reserved + charge <= plain_cap
            # Asked only for a waiter a reservation would take, as the stock rule does.
            headroom = (
                adder.chunked_tail_headroom(chunked_req, req)
                if adder is not None and (aged_open or plain_open)
                else None
            )
            if headroom is not None:
                # Host hits load into device KV, so they are not free here.
                kv_charge = (
                    _ceil_div(work + req.host_hit_length, page_size) + 1
                ) * page_size + min(
                    max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
                    CLIP_MAX_NEW_TOKENS,
                )
                if aged_open:
                    aged_kv += kv_charge
                    aged_open = aged_kv <= headroom
                if plain_open:
                    plain_kv += kv_charge
                    plain_open = plain_kv <= headroom
            aged_reserved += charge if aged_open else 0
            plain_reserved += charge if plain_open else 0
        # None means the full budget, as in the stock rule.
        aged_limit = (
            (budget - aged_reserved) // page_size * page_size if aged_reserved else None
        )
        if aged_reserved >= plain_reserved:
            return aged_limit
        self._spf_aged_chunks += 1
        limit = (budget - plain_reserved) // page_size * page_size
        if not fraction or limit >= (budget if aged_limit is None else aged_limit):
            self._log_aged_chunk(chunked_req, remaining, aged_limit, budget)
            return aged_limit
        self._spf_floored_chunks += 1
        self._log_aged_chunk(chunked_req, remaining, limit, budget)
        return limit

    def _log_aged_chunk(
        self, chunked_req: Req, remaining: int, limit: Optional[int], budget: int
    ) -> None:
        if _spf_aging_should_log(self._spf_aged_chunks):
            logger.info(
                "SPF aging: aged chunk #%d rid=%s remaining=%d limit=%d budget=%d "
                "floored=%d",
                self._spf_aged_chunks,
                chunked_req.rid,
                remaining,
                budget if limit is None else limit,
                budget,
                self._spf_floored_chunks,
            )

    @staticmethod
    def _sort_by_longest_prefix(
        waiting_queue: List[Req], temporary_deprioritized: Set[int]
    ) -> None:
        """Sorts the waiting queue based on the longest prefix match."""
        waiting_queue.sort(
            key=lambda r: (
                -r.num_matched_prefix_tokens
                if r.rid not in temporary_deprioritized
                else float("inf")
            )
        )

    @staticmethod
    def _uncached_len(r: Req) -> int:
        """Number of tokens that must actually be prefilled for this req
        (all cache levels — device + host via hicache — counted as cached)."""
        return max(0, len(r.origin_input_ids) - r.num_matched_prefix_tokens)

    @staticmethod
    def _sort_by_hrrn(
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        processed_tokens: int,
    ) -> None:
        """Highest Response Ratio Next, with token-based aging.

        Equivalence with classic HRRN when throughput is constant:
            ratio = 1 + wait_sec / est_prefill_time
                  = 1 + (processed_tokens - arrival_processed_tokens) / uncached

        Caller (Scheduler) contract:
          - Maintain a monotonically increasing counter of prefill tokens processed so far
            (accumulate batch.extend_num_tokens per forward). Pass it in as `processed_tokens`.
          - Snapshot `req.arrival_processed_tokens = counter` when the req enters waiting_queue
            (pop_bootstrapped for disagg prefill, _add_request_to_queue for unified).

        Call sites that omit `processed_tokens` (dllm, disagg decode)
        degrade to rid-lexicographic order; those queues carry no prefill work.
        """

        def _key(r: Req):
            rid = r.rid
            if rid in temporary_deprioritized:
                return (float("inf"), rid)
            uncached = SchedulePolicy._uncached_len(r)
            if uncached <= 0:
                # No prefill work; drain immediately.
                return (-float("inf"), rid)
            waited_tokens = max(0, processed_tokens - r.arrival_processed_tokens)
            ratio_delta = waited_tokens / uncached
            return (-ratio_delta, rid)

        waiting_queue.sort(key=_key)

    @staticmethod
    def _sort_by_dfs_weight(
        waiting_queue: List[Req], tree_cache: BasePrefixCache
    ) -> None:
        """Sorts the waiting queue based on a depth-first search weighting."""
        order = tree_cache.dfs_weight_order([req.last_node for req in waiting_queue])
        waiting_queue[:] = [waiting_queue[index] for index in order]

    @staticmethod
    def _sort_by_longest_output(
        waiting_queue: List[Req],
        enable_priority_scheduling: bool,
        priority_sign: int,
    ) -> None:
        """Sorts the waiting queue based on the longest output (max_new_tokens). If using priority scheduling, sort by priority first."""
        if enable_priority_scheduling:
            waiting_queue.sort(
                key=lambda x: (
                    x.priority * priority_sign,
                    -x.sampling_params.max_new_tokens,
                )
            )
        else:
            waiting_queue.sort(key=lambda x: -x.sampling_params.max_new_tokens)

    @staticmethod
    def _sort_randomly(waiting_queue: List[Req]) -> None:
        """Shuffles the waiting queue randomly."""
        random.shuffle(waiting_queue)

    @staticmethod
    def _sort_by_priority_and_fcfs(
        waiting_queue: List[Req], priority_sign: int
    ) -> None:
        """Sorts the waiting queue based on the request priority then received titmestamp."""
        waiting_queue.sort(
            key=lambda x: (
                x.priority * priority_sign,
                x.time_stats.wait_queue_entry_time,
            )
        )

    @staticmethod
    def _sort_by_routing_key(
        waiting_queue: List[Req], running_batch: ScheduleBatch
    ) -> None:
        """Sorts waiting queue by routing key frequency in running batch."""
        routing_key_counts = Counter(
            r.routing_key for r in running_batch.reqs if r.routing_key
        )

        if _ROUTING_KEY_POLICY_DEBUG_LOG:
            waiting_keys_before = [r.routing_key for r in waiting_queue]
            logger.info(
                f"routing_key_counts={dict(routing_key_counts)}, "
                f"waiting_keys_before={waiting_keys_before}"
            )

        if not routing_key_counts:
            return

        def sort_key(req: Req):
            key = req.routing_key
            if key and key in routing_key_counts:
                count = routing_key_counts[key]
                return (0, -count, key)
            else:
                return (1, 0, key or "")

        waiting_queue.sort(key=sort_key)

        if _ROUTING_KEY_POLICY_DEBUG_LOG:
            waiting_keys_after = [r.routing_key for r in waiting_queue]
            logger.info(f"waiting_keys_after={waiting_keys_after}")


class AddReqResult(Enum):
    CONTINUE = auto()  # Continue to add requests
    NO_TOKEN = auto()  # No token left
    OTHER = auto()  # Other reasons to stop adding requests


@dataclass(frozen=True, slots=True)
class _PrefillAdmission:
    prefix_len: int
    extend_len: int
    max_new_tokens: int
    is_chunked: bool
    replay_len: int
    branch_split: bool = False


def _say_spf_topup_once() -> None:
    global _spf_topup_said
    if not _spf_topup_said:
        _spf_topup_said = True
        logger.info(_SPF_TOPUP_LINE)


def _say_cut_kept_once() -> None:
    global _cut_kept_said
    if not _cut_kept_said:
        _cut_kept_said = True
        logger.info(_CUT_KEPT_LINE)


# Either switch on: batches below the chunk budget with waiters left, by what closed
# them, and the top-up's batches and tokens; one "Prefill fill" line a minute.
_fill = Counter()
_fill_logged_at = [time.monotonic()]


def note_prefill_fill(adder: "PrefillAdder", stop: str, budget: int, waiters_left: int) -> None:
    if not adder.can_run_list:
        return
    _fill["batches"] += 1
    if adder.topup_tokens:
        _fill["topup_batches"] += 1
        _fill["topup_tokens"] += adder.topup_tokens
    if waiters_left > 0 and sum(r.extend_len for r in adder.can_run_list) < budget:
        _fill["notfull." + ("branch_cut" if adder.branch_cut_left is not None else stop)] += 1
    now = time.monotonic()
    if now - _fill_logged_at[0] >= 60:
        logger.info("Prefill fill: %s", dict(sorted(_fill.items())))
        _fill.clear()
        _fill_logged_at[0] = now


def mamba_prefill_chunk_grid() -> int:
    """Grid a truncated prefill cut must land on, or 1 to leave the cut alone.

    DCP donates a mamba checkpoint only when the cached prefix is a whole
    number of kernel chunks from the extend start and also on the radix page.
    A cut off that grid costs the request every later donation. Without DCP,
    #40907 donates from a prefix-relative snapshot, so rounding the cut would
    only drop up to one grid of prefill budget. A PrefillAdder built before
    the server config is published, as in unit tests, also leaves the cut.
    """
    ctx = get_context()
    if not (
        ctx.is_config_namespace_published("exec")
        and ctx.is_config_namespace_published("parallel")
        and get_exec().mamba.enable_mamba_extra_buffer
        and get_parallel().dcp_enabled
    ):
        return 1
    return mamba_cache_chunk_size()


class PrefillAdder:
    def __init__(
        self,
        page_size: int,
        tree_cache: BasePrefixCache,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        running_batch: ScheduleBatch,
        new_token_ratio: float,
        rem_input_tokens: int,
        rem_chunk_tokens: Optional[int],
        num_mixed_decode_tokens: int = 0,
        priority_scheduling_preemption_threshold: int = 0,
        max_prefill_bs: int = 0,
        max_running_requests: Optional[int] = None,
        prefill_max_requests: Optional[int] = None,
        prefill_delayer_single_pass: Optional[PrefillDelayerSinglePassExecutor] = None,
        dllm_config: Optional[DllmConfig] = None,
        waiting_queue_len: int = 0,
        prefill_tile_block_m: int = 64,
    ):
        self.page_size = page_size
        # DCP donates a checkpoint only on the kernel chunk grid. A cut off
        # that grid costs the request every later donation, so keep it there.
        # Without DCP the prefix-relative depth rule already donates, and
        # rounding would only shorten the chunk.
        self.mamba_chunk_grid = mamba_prefill_chunk_grid()
        self.prefill_tile_block_m = prefill_tile_block_m
        self.tree_cache = tree_cache
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.running_batch = running_batch
        self.new_token_ratio = new_token_ratio
        self.rem_input_tokens = rem_input_tokens - num_mixed_decode_tokens
        self.rem_chunk_tokens = rem_chunk_tokens
        self.chunked_req_limit: Optional[int] = None
        self.spf_topup = envs.SGLANG_K31_PF_SPF_TOPUP.get()
        if self.spf_topup:
            _say_spf_topup_once()
        if envs.SGLANG_K31_PF_BRANCH_CUT_KEPT.get():
            _say_cut_kept_once()
        # Tokens chunked_req_limit cut from this pass's continuing chunk (top_up_chunked_req).
        self._spf_cap_cut = 0
        # For note_prefill_fill: tokens the top-up gave back; the chunk budget a
        # branch-head cut left unused (None: no cut in this pass).
        self.topup_tokens = 0
        self.branch_cut_left: Optional[int] = None
        # Shortest-prefill-first admits requests beside a truncated chunk, and
        # their KV stays locked until it is sent. Hold the chunk's uncomputed
        # tail in the budget, or its later chunks find no KV left.
        self.reserve_chunked_tail = (
            envs.SGLANG_K31_PF_SPF_RESERVE_CHUNKED_TAIL.get()
            and get_context().is_config_namespace_published("schedule")
            and get_schedule().schedule_policy == "shortest-prefill-first"
        )
        self.dllm_config = dllm_config
        # Mamba checkpoints only land on page-aligned chunk ends.
        self.exact_chunk_fill = (
            _use_exact_chunk_fill()
            and dllm_config is None
            and not (
                tree_cache.supports_mamba() and tree_cache.supports_prefix_sharing()
            )
        )

        if self.dllm_config is not None:
            self._init_dllm_meta(dllm_config)

        if self.rem_chunk_tokens is not None:
            self.rem_chunk_tokens -= num_mixed_decode_tokens
        self.memory_budget = token_to_kv_pool_allocator.create_prefill_budget(
            tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )

        self.req_states = None
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        # Requests whose init_load_back ran in this pass (PP0 relays it).
        self.loads_tried: Set[str] = set()
        # Requests whose fork state this pass skips for lack of a slot (PP0 relays it).
        self.fork_skipped: List[str] = []
        self.log_hit_tokens = 0
        self.reprocessed_log_hit_tokens = 0
        self.log_device_hit_tokens = 0
        self.log_host_hit_tokens = 0
        self.log_storage_hit_tokens = 0
        self.log_input_tokens = 0
        self.log_replay_tokens = 0
        self.reprocessed_log_input_tokens = 0

        if running_batch is not None:
            # Estimate the offset in the remaining token space
            self.memory_budget.total_offset += sum(
                [
                    self._get_running_request_total_token_offset(r)
                    for r in running_batch.reqs
                ]
            )

        # DeepSeek V4 HiSparse wraps an SWATokenToKVPoolAllocator internally and
        # exposes the full SWA allocator interface.
        self.is_hybrid_swa = isinstance(
            self.token_to_kv_pool_allocator,
            (SWATokenToKVPoolAllocator, DeepSeekV4HiSparseTokenToKVPoolAllocator),
        )
        self.is_hybrid_ssm_cache = self.tree_cache.supports_mamba()
        # A new state slot eats shared-gap bytes that `rem_total_tokens` counts
        # as free, so reserve per slot or admission over-commits. Gate on the
        # ALLOCATOR: the reservation holds with the radix cache disabled too.
        self._mamba_slot_cost = 0
        if isinstance(
            self.token_to_kv_pool_allocator,
            (
                UnifiedMambaTokenToKVPoolAllocator,
                UnifiedMambaSWATokenToKVPoolAllocator,
            ),
        ):
            self._mamba_slot_cost = (
                self.token_to_kv_pool_allocator.mamba_slot_full_token_cost()
            )

        # `mamba_gap_reserve` is charged to `rem_total_tokens`, which INCLUDES
        # `full_evictable_size()` — but `alloc_req_slots` can only recover
        # MAMBA-recoverable bytes for a mamba slot (shared gap + peer holes +
        # mamba-evictable radix), NOT full-evictable. Gate new mamba slots on
        # that mamba-recoverable budget separately or an over-admit hits the
        # fail-loud `RuntimeError`. `None` outside the unified Mamba pool.
        self.rem_mamba_slots = None
        if self._mamba_slot_cost:
            self.rem_mamba_slots = self.token_to_kv_pool_allocator.mamba_allocator.schedulable_available_size()
            if self.is_hybrid_ssm_cache:
                self.rem_mamba_slots += self.tree_cache.mamba_evictable_size()
        # A static Mamba pool (--max-mamba-cache-size) is counted in slots: what
        # alloc_req_slots, a load (init_load_back) and a fork state (req.kv_fork_at)
        # take, against what is free now; slots held past a release
        # (disagg_held_mamba, kv_detached, kv_fork) are not free.
        self.rem_state_slots = None
        state_pool = getattr(tree_cache, "req_to_token_pool", None)
        if not self._mamba_slot_cost and isinstance(state_pool, HybridReqToTokenPool):
            self.rem_state_slots = state_pool.mamba_allocator.takeable_size()
            if self.is_hybrid_ssm_cache and not getattr(tree_cache, "request_mamba_only", False):
                self.rem_state_slots += self.tree_cache.mamba_evictable_size()
            self._state_track_slots = state_pool.mamba_track_slots

        self.priority_scheduling_preemption_threshold = (
            priority_scheduling_preemption_threshold
        )
        self.max_running_requests = max_running_requests
        # Align sharded chunk boundaries to physical pages; 0 disables alignment.
        kv_shard_size = page_interleave_shard_size(self.token_to_kv_pool_allocator)
        self.kv_shard_granule = (
            self.token_to_kv_pool_allocator.page_size if kv_shard_size > 1 else 0
        )
        self.kv_shard_size = kv_shard_size
        # Each admission must fit the batch's prefix and chunk scratch regions.
        self.kv_shard_scratch_spec = (
            self.token_to_kv_pool_allocator.shard_spec if kv_shard_size > 1 else None
        )
        self.kv_shard_block_bound_pages = 0
        self.kv_shard_chunk_pages = 0
        # Reserve one extra page per shard class for allocation rounding.
        self.per_req_token_overhead = (
            kv_shard_size * self.kv_shard_granule
            if self.kv_shard_granule
            else self.page_size
        )
        self.prefill_max_requests = prefill_max_requests
        self.prefill_delayer_single_pass = prefill_delayer_single_pass
        self.max_prefill_bs = max_prefill_bs
        # Snapshot of scheduler waiting_queue length at the start of this
        # prefill pass. Used by PrefillDelayer's queue-based trigger.
        self.waiting_queue_len = waiting_queue_len
        # Why add_one_req last refused a request (SGLANG_LOG_PREFILL_SKIPS reads it).
        self.refused: Optional[str] = None

    def _admitted_extend_lens(self) -> List[int]:
        return [int(getattr(req, "extend_input_len", 0)) for req in self.can_run_list]

    def _tile_admission_metric_key(self) -> str:
        return f"{PREFILL_TILE_BUDGET_MODE}_q_tiles_per_head"

    def _candidate_tile_metrics(self, candidate_extend_len: int) -> Dict[str, object]:
        return estimate_prefill_extend_tile_metrics(
            [*self._admitted_extend_lens(), int(candidate_extend_len)],
            block_m=self.prefill_tile_block_m,
        )

    def _check_prefill_tile_budget(
        self, candidate_extend_len: int
    ) -> Optional[AddReqResult]:
        # AMD-only: leave non-AMD scheduler admission unchanged even if the env
        # budget is set.
        if not _IS_HIP or PREFILL_TILE_BUDGET <= 0:
            return None

        if not self.can_run_list:
            return None

        metrics = self._candidate_tile_metrics(candidate_extend_len)
        candidate_metric = int(metrics.get(self._tile_admission_metric_key()) or 0)
        if candidate_metric <= PREFILL_TILE_BUDGET:
            return None

        self.refused = "tile_budget"
        return AddReqResult.OTHER

    def _init_dllm_meta(self, dllm_config: DllmConfig):
        self.dllm_block_size = dllm_config.block_size
        max_running_reqs = dllm_config.max_running_requests

        self.rem_dllm_tokens = (
            self.rem_input_tokens
            if dllm_config.requires_separate_context_encoding
            else max_running_reqs * self.dllm_block_size
        )

    def _get_running_request_total_token_offset(self, req: Req) -> int:
        # Fixed-length requests cannot benefit from the early-EOS estimate.
        ratio = 1.0 if req.sampling_params.ignore_eos else self.new_token_ratio
        return (
            min(
                (req.sampling_params.max_new_tokens - len(req.output_ids)),
                CLIP_MAX_NEW_TOKENS,
            )
            * ratio
        )

    @property
    def rem_total_tokens(self):
        return self.memory_budget.remaining_total

    @property
    def cur_rem_tokens(self):
        return self.memory_budget.remaining_current

    def _swa_new_tokens(self, req: Req) -> int:
        """Tokens a request may still decode, for SWA headroom sizing. Mirrors
        the remaining-then-clip order of add_one_req's max_new: clip-then-subtract
        would zero out a request that has already generated >= CLIP tokens but
        still has a long decode ahead, under-reserving its window."""
        return min(
            max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
            CLIP_MAX_NEW_TOKENS,
        )

    def _check_prefill_budget(
        self,
        req: Req,
        *,
        extend_input_len: int,
        total_tokens: int,
        swa_host_hit_length: int,
        chunk_limit: Optional[int],
    ) -> tuple[bool, Optional[int]]:
        return self.memory_budget.check_prefill(
            extend_input_len=extend_input_len,
            total_tokens=total_tokens,
            max_new_tokens=self._swa_new_tokens(req),
            input_tokens=len(req.full_untruncated_fill_ids),
            swa_host_hit_length=swa_host_hit_length,
            chunk_limit=chunk_limit,
            auxiliary_swa_host_hit_length=req.auxiliary_swa_host_hit_length,
        )

    def _mamba_gap_budget_for_req(
        self, req: Req, *, include_host_hit: bool = False
    ) -> int:
        """Reserve full-token equivalents for shared-pool Mamba state slots.

        Admission includes the host checkpoint before load-back binds the
        request slot. Continuing chunks only need the request-state budget;
        their host-hit metadata may still describe an already consumed hit.
        Tracking buffers and radix CoW headroom are not included here.
        """
        if not self._mamba_slot_cost:
            return 0
        slots = int(not req.kv.holds_mamba)
        if include_host_hit:
            slots += req.mamba_host_hit_length
        return slots * self._mamba_slot_cost

    def _static_state_slots(
        self,
        req: Req,
        extend_end: int,
        holds_mamba: Optional[bool] = None,
        has_track: Optional[bool] = None,
    ) -> int:
        """Static-pool state slots an extend up to ``extend_end`` takes:
        HybridReqToTokenPool.alloc's count (state_slots_needed). ``holds_mamba`` /
        ``has_track``: whether req held its state slot / ping-pong slots before this
        admission's load took them."""
        return state_slots_needed(
            req, self._state_track_slots, extend_end, holds_mamba, has_track
        )

    def _take_load_slots(self, req: Req) -> bool:
        """A planned load makes ``req`` run in this batch whatever comes after it, so
        the slots its forward needs are taken now, before the load is posted: its
        ping-pong slots (all or nothing) with one more left for the load's state. A
        later take or pin of this pass cannot leave its commit short; only its fork
        slot is still taken at the commit, and that one may be skipped. False: none
        are taken and the load is not posted."""
        pool = self.tree_cache.req_to_token_pool
        if self.rem_state_slots is None or not isinstance(pool, HybridReqToTokenPool):
            return True
        track = (
            0 if req.kv.mamba_ping_pong_track_buffer is not None else pool.mamba_track_slots
        )
        return reclaim_mamba_slots(pool, self.tree_cache, track + 1) and (
            not track or pool._alloc_ping_pong_buffer(req)
        )

    def _request_slot_reserve_for_req(
        self, req: Req, *, extend_input_len: Optional[int] = None
    ) -> int:
        if extend_input_len is None:
            extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        return self.token_to_kv_pool_allocator.request_slot_reserve(
            has_req_pool_slot=req.kv.req_pool_idx is not None,
            prefill_tokens=req.prefix_len + extend_input_len,
        )

    def ceil_paged_tokens(self, tokens: int) -> int:
        return -(-tokens // self.page_size) * self.page_size

    def _chunked_tail_tokens(self, req: Req, start: int) -> int:
        """KV a chunked request still needs past `start`: the part of its
        admission check (extend, page overhead, decode headroom) no chunk
        has charged yet."""
        tail = len(req.full_untruncated_fill_ids) - start
        if tail <= 0:
            return 0
        return (
            self.memory_budget.ceil_paged_tokens(self.ceil_paged_tokens(tail))
            + self.per_req_token_overhead
            + min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
        )

    def _reserve_chunked_tail(self, req: Req, start: int) -> None:
        # Reserved like decode headroom: in the total budget only, since this
        # pass allocates none of it.
        if self.reserve_chunked_tail:
            self.memory_budget.total_offset += self._chunked_tail_tokens(req, start)

    def chunked_tail_headroom(self, req: Req, beside: Req) -> Optional[int]:
        """KV left for `beside` once the chunked request's whole remainder is
        held, or None when the tail is not reserved. Pins `beside`'s cached
        prefix, as its admission check will."""
        if not self.reserve_chunked_tail:
            return None
        with self._lock_waiting_prefix(beside):
            remaining = int(self.rem_total_tokens)
        return (
            remaining
            - self._chunked_tail_tokens(req, req.prefix_len)
            - self.per_req_token_overhead
        )

    def floor_chunked_tokens(self, trunc_len: int, remaining: int) -> int:
        """Round a *truncated* chunk down to the mamba kernel chunk grid.

        The chunk that finishes a request may stop anywhere, so only shorten
        when `trunc_len` really is a cut. Leave the cut alone when rounding
        would empty it: making no progress is worse than losing a donation.
        """
        if self.mamba_chunk_grid <= 1 or trunc_len >= remaining:
            return trunc_len
        return trunc_len // self.mamba_chunk_grid * self.mamba_chunk_grid or trunc_len

    def _branch_split_len(
        self, req: Req, prefix_len: int, extend_len: int, has_chunked_req: bool
    ) -> Optional[int]:
        """SGLANG_MAMBA_BRANCH_TRACK_SPLIT: the extend length that ends this forward at
        the branching point, when the forward would otherwise end the input (where the
        branching point would take the input end's track); else None. The cut makes req
        a chunked request, so none while another one is unfinished (has_chunked_req)."""
        # SGLANG_MAMBA_BRANCH_HEAD_TRACK cuts at a match-time branch head only.
        head = mamba_branch_head_tracked(req)
        if (
            not (envs.SGLANG_MAMBA_BRANCH_TRACK_SPLIT.get() or head)
            or has_chunked_req
            or self.new_chunked_req
        ):
            return None
        k = req.mamba_branching_seqlen
        if k is None or prefix_len + extend_len < len(req.full_untruncated_fill_ids):
            return None
        split, grid = k - prefix_len, mamba_checkpoint_grid(self.page_size)
        if not grid <= split < extend_len or split % grid or k % self.page_size:
            return None
        if envs.SGLANG_K31_PF_BRANCH_CUT_KEPT.get() and req.skip_radix_cache_insert:
            return None  # P's tree takes no state of req: the cut would keep nothing
        if head:
            note_mamba_branch_head_event("splits", k)
        return split

    def budget_state(self):
        no_token = not self.memory_budget.has_capacity()
        # Gate new mamba slots separately: rem_total_tokens' full_evictable can't
        # cover a mamba slot, which needs mamba-recoverable bytes (see __init__).
        if not no_token and self.rem_mamba_slots is not None:
            no_token = self.rem_mamba_slots <= 0
        if not no_token and self.rem_state_slots is not None:
            no_token = self.rem_state_slots <= 0
        if no_token:
            return AddReqResult.NO_TOKEN

        if self.rem_input_tokens <= 0:
            return AddReqResult.OTHER

        if self.dllm_config is not None:
            if self.rem_dllm_tokens <= 0:
                return AddReqResult.OTHER
        else:
            if self.rem_chunk_tokens is not None and self.rem_chunk_tokens <= 0:
                return AddReqResult.OTHER

        return AddReqResult.CONTINUE

    def _update_prefill_budget(
        self,
        prefix_len: int,
        extend_input_len: int,
        max_new_tokens: int,
        retracted_stain: bool,
        mamba_gap_reserve: int = 0,
        request_slot_reserve: int = 0,
        is_chunked_continuation: bool = False,
        replay_len: int = 0,
        charge_req_overhead: bool = True,
    ):
        """Charge one admitted request against the prefill budgets.

        The compute budgets (`rem_chunk_tokens`, `rem_input_tokens`,
        `rem_dllm_tokens`) take the rows the step runs: the extend, plus
        `replay_len` cached tokens that encoder replay recomputes. The KV
        budgets take only the page-ceiled extend. Exact-chunk-fill bills the
        compute budgets the raw extend instead, all alike, so none runs out
        first with rounding slack unspent.
        """
        # TODO(lsyin): check this workaround logic, which only ensures the prefill will not out of memory, and may be too conservative
        raw_extend_input_len = extend_input_len
        extend_input_len = self.ceil_paged_tokens(extend_input_len)
        compute_charge = (
            raw_extend_input_len if self.exact_chunk_fill else extend_input_len
        ) + replay_len

        self.memory_budget.reserve(
            extend_input_len,
            max_new_tokens,
            # reserve() already charges one page; add the remaining shard pages.
            extra_tokens=(
                mamba_gap_reserve
                + request_slot_reserve
                + (self.per_req_token_overhead if charge_req_overhead else 0)
                - self.page_size
            ),
            chunk_limit=self.rem_chunk_tokens,
            is_chunked_continuation=is_chunked_continuation,
        )
        # Debit every reserved state slot, including the load-back checkpoint.
        if mamba_gap_reserve and self.rem_mamba_slots is not None:
            self.rem_mamba_slots -= mamba_gap_reserve // self._mamba_slot_cost
        self.rem_input_tokens -= compute_charge

        if self.dllm_config is not None:
            self.rem_dllm_tokens -= compute_charge
        elif self.rem_chunk_tokens is not None:
            self.rem_chunk_tokens -= compute_charge

        # reprocessed_log_* is a subset of log_*; metrics_reporter subtracts it
        # when computing the first-attempt prefix cache hit rate.
        self.log_hit_tokens += prefix_len
        self.log_input_tokens += raw_extend_input_len
        self.log_replay_tokens += replay_len
        if retracted_stain:
            self.reprocessed_log_hit_tokens += prefix_len
            self.reprocessed_log_input_tokens += raw_extend_input_len

    def _replay_len(self, req: Req, prefix_len: int) -> int:
        if (
            get_exec().features.enable_encoder_swa_bounded_replay
            and encoder_swa_replay.resets_swa_window(req)
        ):
            return encoder_swa_replay.replay_len(prefix_len)
        return 0

    def _account_prefill_cache_admission(self, req: Req, prefix_len: int) -> None:
        if req.retracted_stain:
            # Retraction attribution is intentionally omitted for now; discard
            # its lifecycle state so a later abort cannot report it as a drop.
            self.tree_cache.discard_storage_prefetch_accounting(
                req.cache_request_handle
            )
            self.tree_cache.finish_storage_prefetch_admission(
                req.cache_request_handle, fulfilled_tokens=0, reason=None
            )
            return

        if prefix_len > 0:
            device_hit, host_hit, storage_hit = split_cached_prefix_by_tier(
                prefix_len=prefix_len,
                host_hit_len=req.materialized_host_hit_len(),
                storage_hit_len=req.storage_hit_length,
                storage_hit_start=req.storage_hit_start,
                host_hit_is_storage=req.host_hit_is_storage,
            )
            self.log_device_hit_tokens += device_hit
            self.log_host_hit_tokens += host_hit
            self.log_storage_hit_tokens += storage_hit

        fulfilled_storage_hit = req.fulfilled_storage_hit_len(prefix_len)
        reason = None
        if fulfilled_storage_hit < req.storage_hit_length:
            reason = (
                "device_capacity"
                if req.needs_host_load_back()
                and req.host_loaded_length < req.host_hit_length
                else "cache_admission_shortfall"
            )
        self.tree_cache.finish_storage_prefetch_admission(
            req.cache_request_handle,
            fulfilled_tokens=fulfilled_storage_hit,
            reason=reason,
        )

    def _get_dllm_remain_tokens(self, req: Optional[Req] = None) -> int:
        _rem_tokens = min(self.rem_dllm_tokens, int(self.rem_total_tokens))
        if not (
            self.dllm_config.requires_separate_context_encoding
            and req is not None
            and req.is_dllm_prefill()
        ):
            _rem_tokens = min(_rem_tokens, self.dllm_block_size)
        if _rem_tokens <= 0:
            _rem_tokens = self.rem_dllm_tokens

        if self.dllm_config.requires_separate_context_encoding:
            _rem_tokens = min(_rem_tokens, int(self.cur_rem_tokens) - self.page_size)
            if self.is_hybrid_swa:
                _rem_tokens = min(
                    _rem_tokens, int(self.memory_budget.remaining_swa) - self.page_size
                )
        return _rem_tokens

    def _get_dllm_extend_len(self, req: Req, prefix_len: int) -> int:
        if self.dllm_config.requires_separate_context_encoding:
            remaining = (
                req.dllm_block_offset - prefix_len
                if req.is_dllm_prefill()
                else len(req.full_untruncated_fill_ids) - prefix_len
            )
            limit = self.rem_dllm_tokens
            if not req.is_dllm_prefill():
                limit = min(limit, self.dllm_block_size)
            trunc_len = min(limit, remaining)
        else:
            trunc_len = (
                min(self.rem_dllm_tokens, self.dllm_block_size)
                // self.page_size
                * self.page_size
            )

        return trunc_len

    def _add_dllm_req(self, req: Req):
        prefix_len = req.prefix_len
        trunc_len = self._get_dllm_extend_len(req, prefix_len)
        req.extend_end = prefix_len + trunc_len

        self.can_run_list.append(req)

        self._update_prefill_budget(
            prefix_len,
            trunc_len,
            0,
            req.retracted_stain,
            mamba_gap_reserve=self._mamba_gap_budget_for_req(req),
            replay_len=self._replay_len(req, prefix_len),
        )
        self._account_prefill_cache_admission(req, prefix_len)

    def _kv_shard_reserve_scratch(self, prefix_len: int, extend_len: int) -> bool:
        """Reserve scratch or return False to defer; no-op when sharding is off.

        Prefixes use N * sum_i ceil(prefix_pages_i / N) pages; extends use
        sum_i ceil(extend_i / ps). A request must fit an empty batch or raise.
        """
        if self.kv_shard_scratch_spec is None:
            return True
        ps = self.kv_shard_granule
        shard_size = self.kv_shard_size
        block = self.kv_shard_block_bound_pages + -(-(prefix_len // ps) // shard_size)
        chunk = self.kv_shard_chunk_pages + -(-extend_len // ps)
        if (
            shard_size * block * ps > self.kv_shard_scratch_spec.max_prefix_tokens
            or chunk * ps > self.kv_shard_scratch_spec.chunk_tokens
        ):
            if self.kv_shard_block_bound_pages == 0 and self.kv_shard_chunk_pages == 0:
                # Deferring a request that cannot fit an empty batch would livelock.
                raise RuntimeError(
                    "request cannot fit the sharded assembly scratch even in "
                    f"an empty batch (prefix_len={prefix_len}, extend_len="
                    f"{extend_len}, max_prefix_tokens="
                    f"{self.kv_shard_scratch_spec.max_prefix_tokens}, "
                    f"chunk_tokens={self.kv_shard_scratch_spec.chunk_tokens}); "
                    "KV sharding requires chunked prefill sized within the "
                    "assembly scratch"
                )
            return False
        self.kv_shard_block_bound_pages = block
        self.kv_shard_chunk_pages = chunk
        return True

    def add_dllm_staging_req(self, req: Req):
        assert self.dllm_config is not None
        _rem_tokens = self._get_dllm_remain_tokens(req)

        if _rem_tokens <= 0:
            return AddReqResult.NO_TOKEN

        # Truncate input length to available tokens and update request metadata
        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        if (
            self.dllm_config.requires_separate_context_encoding
            and req.is_dllm_prefill()
        ):
            cand_extend_input_len = min(
                cand_extend_input_len,
                req.dllm_block_offset - req.prefix_len,
            )
        if (
            req.dllm_incomplete_ids
            or (
                self.dllm_config.requires_separate_context_encoding
                and not req.is_dllm_prefill()
            )
        ) and cand_extend_input_len > _rem_tokens:
            return AddReqResult.NO_TOKEN
        truncated = cand_extend_input_len > _rem_tokens
        new_len = min(cand_extend_input_len, _rem_tokens)
        req.extend_end = req.prefix_len + new_len
        self.can_run_list.append(req)

        # Update budget: reserve max_new_tokens only if not truncated
        max_new_tokens = (
            min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
            if not truncated
            else 0
        )
        self._update_prefill_budget(
            0,
            req.extend_len,
            max_new_tokens,
            req.retracted_stain,
            mamba_gap_reserve=self._mamba_gap_budget_for_req(req),
        )

        # Return based on remaining token availability
        return (
            AddReqResult.NO_TOKEN
            if self._get_dllm_remain_tokens(req) <= 0
            else AddReqResult.CONTINUE
        )

    def add_chunked_req(self, req: Req):
        if self.dllm_config is not None:
            _rem_tokens = self._get_dllm_remain_tokens(req)
        else:
            _rem_tokens = self.memory_budget.available_chunk_tokens(
                self.rem_chunk_tokens
            )
            if _rem_tokens is None:
                self._reserve_chunked_tail(req, req.prefix_len)
                return req
            if self.kv_shard_granule:
                # Align the absolute boundary to keep pages within one scratch region.
                # If no budget remains, use a full chunk to make progress.
                prefix_len = req.prefix_len
                floored = (
                    prefix_len + _rem_tokens
                ) // self.kv_shard_granule * self.kv_shard_granule - prefix_len
                if floored > 0:
                    _rem_tokens = floored
                elif (
                    park_chunked_prefill_enabled()
                    and _rem_tokens < self.rem_chunk_tokens
                ):
                    # #44823: memory holds less than one aligned step; wait for
                    # it instead of taking a full chunk past the budget.
                    self._reserve_chunked_tail(req, req.prefix_len)
                    return req
                elif not park_chunked_prefill_enabled():
                    _rem_tokens = self.rem_chunk_tokens
                # Gate on: the chunk itself is shorter than one aligned step;
                # take it unaligned so the continuation cannot park forever.

        # A mid-chunk rank prefills this pass regardless of the delayer
        # verdict, so report prefillable=True and ignore the result.
        if self.prefill_delayer_single_pass is not None:
            self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=self.running_batch.batch_size(),
                max_prefill_bs=self.max_prefill_bs,
                max_running_requests=self.max_running_requests,
                waiting_queue_len=self.waiting_queue_len,
            )

        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        spf_uncapped = 0
        if self.chunked_req_limit is not None:
            assert self.chunked_req_limit > 0
            if self.chunked_req_limit < min(_rem_tokens, cand_extend_input_len):
                spf_uncapped = min(_rem_tokens, cand_extend_input_len)
            _rem_tokens = min(_rem_tokens, self.chunked_req_limit)

        _rem_tokens = self.memory_budget.fit_chunk(
            extend_input_len=cand_extend_input_len,
            max_new_tokens=self._swa_new_tokens(req),
            chunk_limit=_rem_tokens,
        )
        if _rem_tokens is None:
            self._reserve_chunked_tail(req, req.prefix_len)
            return req
        truncated = cand_extend_input_len > _rem_tokens
        new_len = self.floor_chunked_tokens(
            min(cand_extend_input_len, _rem_tokens), cand_extend_input_len
        )
        branch_split = False
        if not truncated and self.dllm_config is None:
            # req is the scheduler's chunked request itself
            split = self._branch_split_len(req, req.prefix_len, new_len, False)
            if split is not None:
                new_len, truncated, branch_split = split, True, True
        request_slot_reserve = self._request_slot_reserve_for_req(
            req, extend_input_len=new_len
        )
        if request_slot_reserve and not self.memory_budget.can_allocate_prefill(
            paged_input=(
                self.ceil_paged_tokens(new_len)
                + self.per_req_token_overhead
                + request_slot_reserve
            ),
            extend_input_len=new_len,
            max_new_tokens=self._swa_new_tokens(req),
            chunk_limit=self.rem_chunk_tokens,
        ):
            self._reserve_chunked_tail(req, req.prefix_len)
            return req
        # The continuing chunk must fit. Keep reservation outside assert for -O.
        reserved = self._kv_shard_reserve_scratch(
            prefix_len=req.prefix_len, extend_len=new_len
        )
        if not reserved:
            raise RuntimeError("chunked request exceeds the sharded assembly scratch")
        req.extend_end = req.prefix_len + new_len
        self.can_run_list.append(req)
        if self.rem_state_slots is not None:  # (its fork slot only: skipped if short)
            self.rem_state_slots -= self._static_state_slots(req, req.extend_end)
        self._update_prefill_budget(
            0,
            req.extend_len,
            (
                min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
                if not truncated
                else 0
            ),
            req.retracted_stain,
            mamba_gap_reserve=self._mamba_gap_budget_for_req(req),
            request_slot_reserve=request_slot_reserve,
            is_chunked_continuation=True,
        )
        if truncated:
            self._reserve_chunked_tail(req, req.extend_end)
            if self.spf_topup and spf_uncapped and not branch_split:
                # From the chunk as run: the grid floor may have cut it below the limit.
                self._spf_cap_cut = spf_uncapped - new_len
        if branch_split:
            self.branch_cut_left = self.rem_chunk_tokens
            self.rem_chunk_tokens = 0  # the request stays chunked: admit no more

        # Return if chunked prefill not finished
        return req if truncated else None

    def top_up_chunked_req(self, req: Req) -> Optional[Req]:
        """SGLANG_K31_PF_SPF_TOPUP, after the admission loop and before anything reads
        req.extend_end: extend a chunk chunked_req_limit cut by the chunk budget the pass
        left unused. Returns None when the extension finishes req."""
        cut, self._spf_cap_cut = self._spf_cap_cut, 0
        if not cut or self.kv_shard_granule or self.kv_shard_scratch_spec is not None:
            return req
        limit = min(cut, self.rem_chunk_tokens or 0, self.rem_input_tokens)
        if limit <= 0:
            return req
        old_end = req.extend_end
        old_len = old_end - req.prefix_len
        cand = len(req.full_untruncated_fill_ids) - req.prefix_len
        # The tail reservation already holds the extension's KV; release it to size the extension.
        if self.reserve_chunked_tail:
            self.memory_budget.total_offset -= self._chunked_tail_tokens(req, old_end)
        new_len = self._topped_up_chunk_len(req, old_len=old_len, cand=cand, limit=limit)
        slot_delta = 0
        if new_len > old_len:
            slot_delta = max(
                0,
                self._request_slot_reserve_for_req(req, extend_input_len=new_len)
                - self._request_slot_reserve_for_req(req, extend_input_len=old_len),
            )
        if new_len <= old_len or (
            slot_delta
            and not self.memory_budget.can_allocate_prefill(
                paged_input=self.ceil_paged_tokens(new_len - old_len) + slot_delta,
                extend_input_len=new_len - old_len,
                max_new_tokens=self._swa_new_tokens(req),
                chunk_limit=self.rem_chunk_tokens,
            )
        ):
            self._reserve_chunked_tail(req, old_end)
            return req
        truncated = new_len < cand
        req.extend_end = req.prefix_len + new_len
        if self.rem_state_slots is not None:  # (a fork slot it now crosses: skipped if short)
            self.rem_state_slots -= self._static_state_slots(
                req, req.extend_end
            ) - self._static_state_slots(req, old_end)
        # add_chunked_req already charged this chunk's per-request overhead.
        self._update_prefill_budget(
            0,
            new_len - old_len,
            0 if truncated else min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS),
            req.retracted_stain,
            request_slot_reserve=slot_delta,
            is_chunked_continuation=True,
            charge_req_overhead=False,
        )
        self.topup_tokens += new_len - old_len
        if truncated:
            self._reserve_chunked_tail(req, req.extend_end)
            return req
        return None

    def _topped_up_chunk_len(self, req: Req, *, old_len: int, cand: int, limit: int) -> int:
        # add_chunked_req's bounds on the extension: KV, the budget's fit, then the mamba
        # grid on the whole chunk and the branch-head cut; no progress fallback on a full pool.
        if not self.memory_budget.has_capacity():
            return old_len
        ext = self.memory_budget.available_chunk_tokens(limit)
        if ext is not None:
            ext = self.memory_budget.fit_chunk(
                extend_input_len=cand - old_len,
                max_new_tokens=self._swa_new_tokens(req),
                chunk_limit=ext,
            )
        if ext is None:
            return old_len
        new_len = min(cand, old_len + ext)
        if new_len < cand:
            return self.floor_chunked_tokens(new_len // self.page_size * self.page_size, cand)
        split = self._branch_split_len(req, req.prefix_len, new_len, False)
        return new_len if split is None else split

    @contextmanager
    def _lock_node(self, last_node: TreeNode, *, lock_host: bool = False):
        host_lock_params = (
            self.tree_cache.inc_host_lock_ref(last_node).to_dec_params()
            if lock_host
            else None
        )
        try:
            lock = self.tree_cache.lock(last_node)
            try:
                yield None
            finally:
                self.tree_cache.unlock(lock)
        finally:
            if host_lock_params is not None:
                self.tree_cache.dec_host_lock_ref(last_node, host_lock_params)

    @contextmanager
    def _lock_waiting_prefix(self, req: Req):
        """Pin a waiting request's cached prefix. SGLANG_SPF_MATCH_REFRESH_PASSES
        keeps a skipped waiter's last match, whose node a device eviction may have
        deleted since (no host tier keeps it); re-match it as admission will."""
        if req.last_node is None:
            yield None
            return
        try:
            lock = self.tree_cache.lock(req.last_node)
        except KeyError as e:
            # Node ids are never re-minted: only this id missing means a stale match.
            if e.args[:1] != (req.last_node,):
                raise
            match_kv_cache(
                req,
                self.tree_cache,
                req.origin_input_ids if not req.output_ids else None,
            )
            lock = self.tree_cache.lock(req.last_node)
        try:
            yield None
        finally:
            self.tree_cache.unlock(lock)

    def add_one_req_ignore_eos(self, req: Req):
        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        paged_input = (
            self.ceil_paged_tokens(cand_extend_input_len) + self.per_req_token_overhead
        )
        # Shared Mamba pool: fold the new mamba state's shared-gap cost into the
        # budget gate so admission can't over-commit (0 for baseline / non-Mamba).
        paged_input += self._mamba_gap_budget_for_req(req)
        paged_input += self._request_slot_reserve_for_req(req)
        fits = self.memory_budget.can_allocate_prefill(
            paged_input=paged_input,
            extend_input_len=cand_extend_input_len,
            max_new_tokens=self._swa_new_tokens(req),
            chunk_limit=self.rem_chunk_tokens,
        )
        if not fits:
            return AddReqResult.NO_TOKEN

        def add_req_state(r, insert_sort=False):
            new_token_ratio = (
                1.0 if r.sampling_params.ignore_eos else self.new_token_ratio
            )
            tokens_left = r.sampling_params.max_new_tokens * new_token_ratio - len(
                r.output_ids
            )
            tokens_occupied = len(r.origin_input_ids) + len(r.output_ids)

            if tokens_left <= 0:
                return

            if not insert_sort:
                self.req_states.append((tokens_left, tokens_occupied))
            else:
                i = 0
                for i in range(len(self.req_states)):
                    if tokens_left <= self.req_states[i][0]:
                        break
                self.req_states.insert(i, (tokens_left, tokens_occupied))

        if self.req_states is None:
            self.req_states = []
            add_req_state(req)
            if self.running_batch is not None:
                for r in self.running_batch.reqs:
                    add_req_state(r)
            for r in self.can_run_list:
                add_req_state(r)
            self.req_states.sort(key=lambda x: x[0])
        else:
            add_req_state(req, insert_sort=True)

        if not self.is_hybrid_swa:
            # Skip this logic for swa. The SWA has different memory management, and
            # this mechanism is underestimating the memory usage.
            cur_rem_tokens = self.cur_rem_tokens - paged_input
            tokens_freed = 0
            for i, (tokens_left, tokens_occupied) in enumerate(self.req_states):
                # tokens_left gives a reservative calculation as the last token is not stored
                bs = len(self.req_states) - i
                min_free_tokens = cur_rem_tokens + tokens_freed - tokens_left * bs
                # reserve tokens for corner cases
                if min_free_tokens <= IGNORE_EOS_RESERVE_TOKENS * bs:
                    return AddReqResult.NO_TOKEN
                tokens_freed += tokens_occupied

        if (self.prefill_delayer_single_pass is not None) and (
            not self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=self.running_batch.batch_size(),
                max_prefill_bs=self.max_prefill_bs,
                max_running_requests=self.max_running_requests,
                waiting_queue_len=self.waiting_queue_len,
            )
        ):
            return AddReqResult.OTHER

        if self.dllm_config is not None:
            if self.rem_dllm_tokens <= 0:
                return AddReqResult.OTHER

            if (
                tile_stop := self._check_prefill_tile_budget(cand_extend_input_len)
            ) is not None:
                return tile_stop

            self._add_dllm_req(req)
        elif (
            self.rem_chunk_tokens is None  # chunked prefill is disabled
            or cand_extend_input_len <= self.rem_chunk_tokens  # it is the last chunk
        ):
            if (
                tile_stop := self._check_prefill_tile_budget(cand_extend_input_len)
            ) is not None:
                return tile_stop

            # Non-chunked prefill — the whole sequence is committed this iter.
            if not self._kv_shard_reserve_scratch(
                prefix_len=req.prefix_len,
                extend_len=cand_extend_input_len,
            ):
                return AddReqResult.OTHER
            req.extend_end = len(req.full_untruncated_fill_ids)
            self.can_run_list.append(req)
            self._update_prefill_budget(
                0,
                req.extend_len,
                min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS),
                req.retracted_stain,
                mamba_gap_reserve=self._mamba_gap_budget_for_req(req),
                request_slot_reserve=self._request_slot_reserve_for_req(req),
            )
        else:
            if self.rem_chunk_tokens <= 0:
                return AddReqResult.OTHER

            # Chunked prefill
            trunc_len = self.floor_chunked_tokens(
                self.rem_chunk_tokens, cand_extend_input_len
            )

            if (tile_stop := self._check_prefill_tile_budget(trunc_len)) is not None:
                return tile_stop

            # Reserve after the tile gate so rejected requests consume no scratch.
            if not self._kv_shard_reserve_scratch(prefix_len=0, extend_len=trunc_len):
                return AddReqResult.OTHER

            assert req.prefix_len == 0
            req.extend_end = req.prefix_len + trunc_len
            self.can_run_list.append(req)
            self.new_chunked_req = req
            self._update_prefill_budget(
                0,
                trunc_len,
                0,
                req.retracted_stain,
                mamba_gap_reserve=self._mamba_gap_budget_for_req(req),
                request_slot_reserve=self._request_slot_reserve_for_req(
                    req, extend_input_len=trunc_len
                ),
            )

        return self.budget_state()

    def _defer_staged_for_capacity_if_idle(self, req: Req, *, pool: str) -> None:
        # Running work and admitted prefills (including continuing chunks) can
        # release capacity. Only idle budget failures should force recomputation.
        if self.can_run_list or (
            self.running_batch is not None and self.running_batch.reqs
        ):
            return
        if self.tree_cache.buffer_pipeline is not None:
            self.tree_cache.buffer_pipeline.defer_staged_admission(req, pool)

    def add_one_req(
        self, req: Req, has_chunked_req: bool, truncation_align_size: Optional[int]
    ):
        if (x := self.prefill_max_requests) is not None and len(self.can_run_list) >= x:
            self.refused = "prefill_max_reqs"
            return AddReqResult.OTHER

        if req.sampling_params.ignore_eos and getattr(self.tree_cache, "disable", True):
            return self.add_one_req_ignore_eos(req)

        # Reserve page_size for page-alignment overhead: the paged allocator may
        # consume one extra page per request (see alloc_extend), which
        # _update_prefill_budget also deducts.
        max_new = min(
            max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
            CLIP_MAX_NEW_TOKENS,
        )
        cand_extend_input_len = len(req.full_untruncated_fill_ids) - req.prefix_len
        total_tokens = cand_extend_input_len + max_new + self.per_req_token_overhead
        # Reserve request and load-back state slots before init_load_back binds
        # the request slot. Reuse this reservation when committing admission.
        mamba_gap_reserve = self._mamba_gap_budget_for_req(req, include_host_hit=True)
        total_tokens += mamba_gap_reserve
        if self.rem_mamba_slots is not None:
            required_mamba_slots = mamba_gap_reserve // self._mamba_slot_cost
            if required_mamba_slots > self.rem_mamba_slots:
                if (
                    isinstance(self.tree_cache, UnifiedRadixCache)
                    and self.tree_cache.buffer_pipeline is not None
                ):
                    self.tree_cache.buffer_pipeline.defer_staged_admission(req, "mamba")
                self.refused = "p_mamba_slots"
                return AddReqResult.NO_TOKEN
        # Read before init_load_back takes the state slot (a load's Mamba PREPARE) and
        # _take_load_slots the ping-pong ones, so the commit debits them too, as it
        # reuses mamba_gap_reserve.
        holds_mamba = req.kv.holds_mamba
        has_track = req.kv.mamba_ping_pong_track_buffer is not None
        if self.rem_state_slots is not None and self.rem_state_slots < self._static_state_slots(
            req, len(req.full_untruncated_fill_ids)
        ):
            self.refused = "p_state_slots"
            return AddReqResult.NO_TOKEN
        request_slot_reserve = self._request_slot_reserve_for_req(req)
        total_tokens += request_slot_reserve

        # The temporary pin excludes this prefix from the evictable budget.
        # Selection itself neither allocates slots nor materializes host hits.
        with self._lock_node(req.last_node):
            admission = self._select_prefill_admission(
                req,
                total_tokens=total_tokens,
                host_hit_length=req.host_hit_length,
                swa_host_hit_length=req.swa_host_hit_length,
                truncation_align_size=truncation_align_size,
                has_chunked_req=has_chunked_req,
            )
            if isinstance(admission, AddReqResult):
                if admission is AddReqResult.NO_TOKEN:
                    self._defer_staged_for_capacity_if_idle(req, pool="prefill_budget")
                return admission

            # A rejected candidate must not report prefillable or queue H2D.
            if (self.prefill_delayer_single_pass is not None) and (
                not self.prefill_delayer_single_pass.negotiate_should_allow_prefill(
                    local_prefillable=True,
                    running_batch=self.running_batch.batch_size(),
                    max_prefill_bs=self.max_prefill_bs,
                    max_running_requests=self.max_running_requests,
                    waiting_queue_len=self.waiting_queue_len,
                )
            ):
                self.refused = "prefill_delayer"
                return AddReqResult.OTHER

            # Reserve sharded scratch before any load-back is queued: a load
            # must be consumed by this batch, whose prefix gather waits on it.
            if self.kv_shard_scratch_spec is not None:
                scratch_mark = (
                    self.kv_shard_block_bound_pages,
                    self.kv_shard_chunk_pages,
                )
                reserved_for = (admission.prefix_len, admission.extend_len)
                if not self._kv_shard_reserve_scratch(
                    prefix_len=admission.prefix_len, extend_len=admission.extend_len
                ):
                    self.refused = "kv_shard_scratch"
                    return AddReqResult.OTHER

            if req.needs_host_load_back():
                load_max_new = min(max_new, admission.max_new_tokens)
                # Reclaim can write back device victims and evict host leaves.
                # Pin the selected host/aux match until load-back owns its locks.
                with (
                    self._lock_node(req.best_match_node, lock_host=True)
                    if isinstance(self.tree_cache, UnifiedRadixCache)
                    else nullcontext()
                ):
                    full_load_tokens = req.host_hit_length
                    if (
                        self.memory_budget.load_back_needs_full_tokens
                        and isinstance(self.tree_cache, UnifiedRadixCache)
                        and self.tree_cache.buffer_pipeline is None
                        and not (
                            self.tree_cache.linker is not None
                            and self.tree_cache.linker.has_hit(req.rid)
                        )
                    ):
                        # Host hits can include resident FULL behind host-only aux.
                        # Reuse the FULL transfer spec to count only new slots.
                        full_transfer = (
                            self.tree_cache.tree_core.build_hicache_transfers(
                                ComponentType.FULL,
                                req.best_match_node,
                                CacheTransferPhase.LOAD_BACK,
                            )[0]
                        )
                        full_load_tokens = len(full_transfer.host_indices)
                    if not self.memory_budget.prepare_load_back(
                        full_tokens=(
                            full_load_tokens
                            + admission.extend_len
                            + load_max_new
                            + self.page_size
                            + mamba_gap_reserve
                        ),
                        extend_input_len=admission.extend_len,
                        max_new_tokens=load_max_new,
                        swa_host_hit_length=req.swa_host_hit_length,
                        chunk_limit=self.rem_chunk_tokens,
                    ):
                        self._defer_staged_for_capacity_if_idle(
                            req, pool="load_back_budget"
                        )
                        self.refused = "p_kv_load"
                        return AddReqResult.NO_TOKEN
                    if not self._take_load_slots(req):
                        self.refused = "p_load_slots"
                        return AddReqResult.NO_TOKEN
                    promised_host_hit = req.host_hit_length
                    self.loads_tried.add(req.rid)
                    loaded = self.tree_cache.init_load_back(
                        InitLoadBackParams(
                            best_match_node=req.best_match_node,
                            host_hit_length=req.host_hit_length,
                            req=req,
                        )
                    )
                if loaded is None:
                    self.refused = "load_failed"
                    return AddReqResult.OTHER
                req.host_loaded_length, req.last_node = loaded
                if 0 < req.host_loaded_length < promised_host_hit:
                    raise RuntimeError(
                        "HiCache load-back must commit all promised FULL tokens or none: "
                        f"req={req.rid} promised={promised_host_hit} "
                        f"loaded={req.host_loaded_length}"
                    )
                if req.host_loaded_length > promised_host_hit:
                    # A load can expose resident FULL behind host-only aux state; its
                    # H2D is queued, so keep the approved budget and shrink the work.
                    prefix_len = req.prefix_len + req.host_loaded_length
                    extend_len = admission.extend_len
                    if self.dllm_config is None:
                        extend_len = min(
                            extend_len, len(req.full_untruncated_fill_ids) - prefix_len
                        )
                    is_chunked = admission.is_chunked and (
                        prefix_len + extend_len < len(req.full_untruncated_fill_ids)
                    )
                    max_new_tokens = admission.max_new_tokens
                    if admission.is_chunked and not is_chunked:
                        max_new_tokens = min(
                            req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS
                        )
                    admission = _PrefillAdmission(
                        prefix_len,
                        extend_len,
                        max_new_tokens,
                        is_chunked,
                        self._replay_len(req, prefix_len),
                        # A split leaves chunk budget; commit must still close the batch.
                        admission.branch_split and is_chunked,
                    )
                elif req.host_loaded_length < promised_host_hit:
                    # No FULL was loaded; recomputation may no longer fit.
                    admission = self._select_prefill_admission(
                        req,
                        total_tokens=total_tokens,
                        host_hit_length=0,
                        swa_host_hit_length=0,
                        truncation_align_size=truncation_align_size,
                        has_chunked_req=has_chunked_req,
                    )
                    if isinstance(admission, AddReqResult):
                        return admission
                req.prefix_len += req.host_loaded_length
                if self.tree_cache.load_back_is_cache_owned():
                    req.kv.cache_protected_len = req.prefix_len

            if (
                self.kv_shard_scratch_spec is not None
                and (admission.prefix_len, admission.extend_len) != reserved_for
            ):
                # No FULL was loaded (sharded trees have no aux components),
                # so deferring here leaves no H2D without its consumer.
                self.kv_shard_block_bound_pages, self.kv_shard_chunk_pages = (
                    scratch_mark
                )
                if not self._kv_shard_reserve_scratch(
                    prefix_len=admission.prefix_len, extend_len=admission.extend_len
                ):
                    self.refused = "kv_shard_scratch"
                    return AddReqResult.OTHER

            self._commit_prefill_admission(
                req, admission, mamba_gap_reserve, holds_mamba, has_track
            )

        # This verdict controls the next candidate, not the committed request.
        return self.budget_state()

    def _select_prefill_admission(
        self,
        req: Req,
        *,
        total_tokens: int,
        host_hit_length: int,
        swa_host_hit_length: int,
        truncation_align_size: Optional[int],
        has_chunked_req: bool = False,
    ) -> _PrefillAdmission | AddReqResult:
        """Select a prefill shape without allocating or publishing cached KV."""
        prefix_len = req.prefix_len + host_hit_length
        extend_len = len(req.full_untruncated_fill_ids) - prefix_len
        input_tokens = self.ceil_paged_tokens(extend_len)
        # Whether the request fits whole. Against the raw length under
        # exact-chunk-fill, so a request whose ceiled length would spill is
        # not needlessly split into a second chunk.
        chunk_fit_tokens = extend_len if self.exact_chunk_fill else input_tokens
        replay_len = self._replay_len(req, prefix_len)
        chunk_limit = self.rem_chunk_tokens
        if chunk_limit is not None and replay_len:
            # The replay rows share the chunk with the extend.
            chunk_limit -= replay_len
            if chunk_limit <= 0:
                self.refused = "budget_small"
                return AddReqResult.OTHER
        can_admit, chunk_tokens_limit = self._check_prefill_budget(
            req,
            extend_input_len=extend_len,
            total_tokens=total_tokens,
            swa_host_hit_length=swa_host_hit_length,
            chunk_limit=chunk_limit,
        )
        if not can_admit:
            self.refused = "p_kv"
            return AddReqResult.NO_TOKEN

        # Without chunking, allow the first request even above the input cap.
        if (
            self.rem_chunk_tokens is None
            and self.can_run_list
            and input_tokens >= self.rem_input_tokens
        ):
            self.refused = "input_cap"
            return AddReqResult.OTHER

        is_chunked = False
        max_new_tokens = min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
        tile_tokens = input_tokens
        if self.dllm_config is not None:
            assert truncation_align_size is None, (
                "truncation_align_size is not supported for dllm prefill"
            )
            extend_len = self._get_dllm_extend_len(req, prefix_len)
            if extend_len <= 0:
                self.refused = "budget_small"
                return AddReqResult.OTHER
            max_new_tokens = 0
        elif chunk_tokens_limit is not None and chunk_fit_tokens > chunk_tokens_limit:
            if (
                has_chunked_req
                and get_schedule().schedule_policy == "shortest-prefill-first"
            ):
                # Only one unfinished chunked request can be tracked.
                self.refused = "chunk_one"
                return AddReqResult.OTHER
            if self.new_chunked_req is not None:
                # A second one would replace it, and the first would run as finished.
                self.refused = "chunk_second"
                return AddReqResult.OTHER
            if self.exact_chunk_fill:
                # Take the remainder verbatim so the batch hits exactly
                # chunked_prefill_size. `chunk_fit_tokens > chunk_tokens_limit`
                # here, so this never runs past the end of the prompt. Uses the
                # limit rather than rem_chunk_tokens so an SWA-capped chunk stays
                # capped.
                extend_len = chunk_tokens_limit
                if truncation_align_size is not None:
                    extend_len = (
                        extend_len // truncation_align_size * truncation_align_size
                    )
            else:
                extend_len = chunk_tokens_limit // self.page_size * self.page_size
                if truncation_align_size is not None:
                    extend_len = (
                        extend_len // truncation_align_size * truncation_align_size
                    )
                end = (prefix_len + extend_len) // self.page_size * self.page_size
                extend_len = end - prefix_len
            if extend_len <= 0:
                self.refused = "budget_small"
                return AddReqResult.OTHER
            is_chunked = True
            max_new_tokens = 0
            tile_tokens = extend_len

        if (verdict := self._check_prefill_tile_budget(tile_tokens)) is not None:
            return verdict

        branch_split = False
        if not is_chunked and self.dllm_config is None:
            split = self._branch_split_len(req, prefix_len, extend_len, has_chunked_req)
            if split is not None:
                extend_len, is_chunked, max_new_tokens = split, True, 0
                branch_split = True
        return _PrefillAdmission(
            prefix_len, extend_len, max_new_tokens, is_chunked, replay_len, branch_split
        )

    def _commit_prefill_admission(
        self,
        req: Req,
        admission: _PrefillAdmission,
        mamba_gap_reserve: int,
        holds_mamba: Optional[bool] = None,
        has_track: Optional[bool] = None,
    ) -> None:
        assert req.prefix_len == admission.prefix_len
        req.extend_end = admission.prefix_len + admission.extend_len
        req.lock = self.tree_cache.lock(req.last_node)
        branch_head_fate = getattr(self.tree_cache, "branch_head_fate", None)
        if branch_head_fate is not None:
            branch_head_fate.on_admit(req)
        self.can_run_list.append(req)
        if admission.is_chunked:
            self.new_chunked_req = req
        if self.rem_state_slots is not None:
            self.rem_state_slots -= self._static_state_slots(
                req, req.extend_end, holds_mamba, has_track
            )
        self._update_prefill_budget(
            admission.prefix_len,
            admission.extend_len,
            admission.max_new_tokens,
            req.retracted_stain,
            mamba_gap_reserve=mamba_gap_reserve,
            request_slot_reserve=self._request_slot_reserve_for_req(
                req, extend_input_len=admission.extend_len
            ),
            replay_len=admission.replay_len,
        )
        if admission.is_chunked:
            self._reserve_chunked_tail(req, req.extend_end)
        if admission.branch_split:
            self.branch_cut_left = self.rem_chunk_tokens
            self.rem_chunk_tokens = 0  # one chunked request per batch: admit no more
            count_branch_split_cut()
        self._account_prefill_cache_admission(req, admission.prefix_len)

    def replay_load(self, req: Req) -> None:
        """PP stages 1..n-1: the init_load_back PP0's add_one_req ran for req, under the
        same locks (every stage's linker answers it from PP0's relayed word)."""
        if not self._take_load_slots(req):
            raise RuntimeError(f"PP stage replay: {req.rid}'s load slots are short here")
        with self._lock_node(req.last_node), (
            self._lock_node(req.best_match_node, lock_host=True)
            if isinstance(self.tree_cache, UnifiedRadixCache)
            else nullcontext()
        ):
            loaded = self.tree_cache.init_load_back(
                InitLoadBackParams(
                    best_match_node=req.best_match_node,
                    host_hit_length=req.host_hit_length,
                    req=req,
                )
            )
        if loaded is None:
            raise RuntimeError(f"PP stage replay: the load of {req.rid} was refused here")
        req.host_loaded_length, req.last_node = loaded
        req.prefix_len += req.host_loaded_length
        if self.tree_cache.load_back_is_cache_owned():
            req.kv.cache_protected_len = req.prefix_len

    def replay_one_req(
        self, req: Req, extend_end: int, prefix_len: int, loaded: bool
    ) -> None:
        """PP stages 1..n-1: commit PP0's admission of req (its extend end and its load)
        with no budget check of this stage's own: PP0 decided it for every stage."""
        holds_mamba = req.kv.holds_mamba
        has_track = req.kv.mamba_ping_pong_track_buffer is not None
        mamba_gap_reserve = self._mamba_gap_budget_for_req(req, include_host_hit=True)
        if loaded:
            self.replay_load(req)
        if req.prefix_len != prefix_len or not prefix_len < extend_end <= len(
            req.full_untruncated_fill_ids
        ):
            raise RuntimeError(
                f"PP stage replay: {req.rid} has prefix {req.prefix_len} of "
                f"{len(req.full_untruncated_fill_ids)} here; PP0 ran [{prefix_len}, {extend_end})"
            )
        if self.kv_shard_scratch_spec is not None:
            self._kv_shard_reserve_scratch(
                prefix_len=prefix_len, extend_len=extend_end - prefix_len
            )
        is_chunked = extend_end < len(req.full_untruncated_fill_ids)
        self._commit_prefill_admission(
            req,
            _PrefillAdmission(
                prefix_len,
                extend_end - prefix_len,
                0
                if is_chunked
                else min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS),
                is_chunked,
                self._replay_len(req, prefix_len),
            ),
            mamba_gap_reserve,
            holds_mamba,
            has_track,
        )

    def replay_chunked_req(self, req: Req, extend_end: int) -> Optional[Req]:
        """PP stages 1..n-1: add_chunked_req's commit of PP0's next chunk of req."""
        new_len = extend_end - req.prefix_len
        if self.kv_shard_scratch_spec is not None:
            self._kv_shard_reserve_scratch(prefix_len=req.prefix_len, extend_len=new_len)
        truncated = extend_end < len(req.full_untruncated_fill_ids)
        req.extend_end = extend_end
        self.can_run_list.append(req)
        if self.rem_state_slots is not None:
            self.rem_state_slots -= self._static_state_slots(req, req.extend_end)
        self._update_prefill_budget(
            0,
            req.extend_len,
            0 if truncated else min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS),
            req.retracted_stain,
            mamba_gap_reserve=self._mamba_gap_budget_for_req(req),
            request_slot_reserve=self._request_slot_reserve_for_req(
                req, extend_input_len=new_len
            ),
            is_chunked_continuation=True,
        )
        if truncated:
            self._reserve_chunked_tail(req, req.extend_end)
        return req if truncated else None

    def preempt_to_schedule(self, req: Req) -> bool:
        """
        Preempt running requests to serve the new request if the priority threshold is met and token count sum is verified.
        Returns True if preemption was committed, and the new request can be scheduled.
        """
        # Iterate running requests to find preemptible requests
        priority_sign = 1 if get_schedule().schedule_low_priority_values_first else -1

        # NOTE: A request finishes in two phases:
        #   1) update_finish_state + release_kv_cache  (in process_batch_result)
        #   2) filter out of batch                (in get_next_batch_to_run / update_running_batch)
        # Preemption runs between these two phases (inside get_new_batch_prefill),
        # so running_batch may still contain requests whose KV cache is already freed.
        # We must skip them here to avoid a double-free on release_req.
        valid_running_reqs = (
            r
            for r in self.running_batch.reqs
            if r not in self.preempt_list and not r.finished()
        )

        sorted_valid_running_reqs = sorted(
            valid_running_reqs,
            key=lambda x: (
                x.priority * (-priority_sign),
                -x.time_stats.wait_queue_entry_time,
            ),
        )

        preemptible_reqs = []
        min_tokens_to_remove = (
            len(req.full_untruncated_fill_ids)
            - req.prefix_len
            + min(req.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKENS)
            + self._request_slot_reserve_for_req(req)
            - self.rem_total_tokens
        )
        for running_req in sorted_valid_running_reqs:
            # Priority difference needs to meet the threshold to be preemptible.
            priority_diff = (req.priority - running_req.priority) * (-priority_sign)

            if priority_diff > self.priority_scheduling_preemption_threshold:
                preemptible_reqs.append(running_req)
                min_tokens_to_remove -= self._get_running_request_total_token_offset(
                    running_req
                )
                if min_tokens_to_remove <= 0:
                    break
            else:
                break

        # Check max token count limit can be met
        if len(preemptible_reqs) == 0 or min_tokens_to_remove > 0:
            return False

        # Preempt running requests. Release allocated resources for immediate usage.
        preemptible_reqs = set(preemptible_reqs)
        keep_indices = []
        release_counter = 0
        for i, running_req in enumerate(self.running_batch.reqs):
            if running_req in preemptible_reqs:
                self.memory_budget.total_offset -= (
                    self._get_running_request_total_token_offset(running_req)
                )
                release_counter += 1
                self.running_batch.release_req(
                    i, len(self.running_batch.reqs) - release_counter
                )
            else:
                keep_indices.append(i)
        self.running_batch.filter_batch(keep_indices=keep_indices)
        self.preempt_list.extend(preemptible_reqs)
        return True
