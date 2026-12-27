from __future__ import annotations

import logging
from array import array
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional, cast

import numpy as np
import torch

from sglang.kernels.ops.memory.common import (
    _get_last_loc_safe_kernel as _get_last_loc_safe_kernel,
)
from sglang.kernels.ops.memory.common import get_last_loc_kernel as get_last_loc_kernel
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    EvictParams,
    EvictResult,
    MatchPrefixParams,
    MatchResult,
    zero_match_result,
)
from sglang.srt.mem_cache.hicache_storage import PoolTransfer
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_serving, get_spec, mamba_checkpoint_grid
from sglang.srt.speculative.dflash_draft_ring import get_draft_kv_ring
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)


class RetractionBackup(NamedTuple):
    cpu_tensors: Any = None
    host_indices: Optional[torch.Tensor] = None
    pool_transfers: Optional[list[PoolTransfer]] = None
    # Set when the KV pool leaves the recurrent state to the caller.
    mamba_cpu: Any = None


def kv_to_page_indices(kv_indices: torch.Tensor, page_size: int) -> np.ndarray:
    return (kv_indices[::page_size] // page_size).cpu().numpy()


def suffix_page_indices(
    req_to_token: torch.Tensor,
    req_pool_idx: int,
    prefix_len: int,
    seq_len: int,
    page_size: int,
) -> np.ndarray:
    """Pages of a request's tokens [prefix_len, seq_len).

    PD prefill and decode both call this with the same page-aligned prefix
    (decode_prefix_len), so their lists pair up page by page even though their
    rows point at different physical pages.
    """
    return kv_to_page_indices(req_to_token[req_pool_idx, prefix_len:seq_len], page_size)


def kv_to_page_num(num_kv_indices: int, page_size: int):
    return (num_kv_indices + page_size - 1) // page_size


def page_align_floor(length: int, page_size: int) -> int:
    return (length // page_size) * page_size


def free_swa_out_of_window_slots(
    req: Req,
    pre_len: int,
    *,
    sliding_window_size: int,
    page_size: int,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    supports_prefix_sharing: bool = True,
    retain_floor: int | None = None,
    component_type: ComponentType = ComponentType.SWA,
    free_segment: Callable[..., None] | None = None,
    eviction_interval: int = 1,
) -> None:
    if not req.kv.holds_kv:
        return

    # For SWA-capable tree caches, we need to evict the tokens that are not in the tree cache and also not in the sliding window
    assert req.kv.cache_protected_len % page_size == 0, (
        "cache_protected_len must be page aligned"
    )
    # Protected rows limit what can be freed, not where the interval starts.
    evicted_seqlen = req.kv.get_evicted_seqlen(component_type)
    if pre_len - sliding_window_size < evicted_seqlen + eviction_interval:
        return
    dead_lo = (
        req.kv.swa_dead_lo(page_size)
        if component_type == ComponentType.SWA
        else req.kv.cache_protected_len
    )
    evicted_seqlen = max(evicted_seqlen, dead_lo)
    req.kv.set_evicted_seqlen(component_type, evicted_seqlen)

    if not supports_prefix_sharing:
        # Nothing is inserted into a tree, so no tombstone-leaf concern; evict
        # up to the window boundary (the trailing floor keeps it page-aligned).
        evict_threshold = pre_len - sliding_window_size
    else:
        # Prefix-sharing cache: keep max(window, page) rounded up to whole pages, so
        # a key that ends at page_floor(pre_len) still has a full window of live SWA,
        # and the last leaf, below page_floor(seq_len), is never all-tombstone.
        evict_threshold = pre_len - ceil_align(
            max(sliding_window_size, page_size), page_size
        )
    if retain_floor is not None and supports_prefix_sharing:
        # The caller owns where the floor is (see BasePrefixCache.swa_retain_floor);
        # this only promises not to free past it. Without prefix sharing a retained
        # checkpoint could never be matched, so holding it is pure cost.
        evict_threshold = min(evict_threshold, retain_floor)

    new_evicted_seqlen = max(evicted_seqlen, evict_threshold)

    if page_size > 1:
        new_evicted_seqlen = (new_evicted_seqlen // page_size) * page_size

    if new_evicted_seqlen > evicted_seqlen:
        free_slots = req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, evicted_seqlen:new_evicted_seqlen
        ]
        if free_segment is None:
            assert component_type == ComponentType.SWA
            free_segment = token_to_kv_pool_allocator.free_swa_segment
        free_segment(free_slots, start_pos=evicted_seqlen)
        req.kv.set_evicted_seqlen(component_type, new_evicted_seqlen)


def coalesce_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge adjacent half-open ranges so a split that falls mid-page frees that page once."""
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if merged and start == merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def free_kv_row_segments(
    allocator: BaseTokenToKVPoolAllocator,
    segments: list[tuple[torch.Tensor, int]],
    *,
    swa_evicted_seqlen: int,
    swa_dead_lo: int = 0,
) -> None:
    """Free ascending disjoint ``(kv_indices, start_pos)`` segments of one
    request's kv row; ``[swa_dead_lo, swa_evicted_seqlen)`` goes back full-side only."""
    dead_lo, dead_hi = swa_dead_lo, max(swa_evicted_seqlen, swa_dead_lo)
    swa_dead: list[tuple[torch.Tensor, int]] = []
    swa_alive: list[tuple[torch.Tensor, int]] = []
    for kv_indices, start_pos in segments:
        end_pos = start_pos + kv_indices.numel()
        lo = min(max(dead_lo, start_pos), end_pos)
        hi = min(max(dead_hi, start_pos), end_pos)
        # start_pos <= lo <= hi <= end_pos
        # inside [lo, hi) is the swa dead segment
        if hi <= lo:
            swa_alive.append((kv_indices, start_pos))
            continue
        swa_dead.append((kv_indices[lo - start_pos : hi - start_pos], lo))

        if lo > start_pos:
            swa_alive.append((kv_indices[: lo - start_pos], start_pos))
        if end_pos > hi:
            swa_alive.append((kv_indices[hi - start_pos :], hi))

    if swa_dead and swa_alive:
        # The two sides are separate calls, so neither one's page-disjointness
        # check sees a boundary that splits a page between them.
        assert swa_evicted_seqlen % allocator.page_size == 0, (
            f"SWA eviction cursor {swa_evicted_seqlen} splits a page "
            f"(page_size {allocator.page_size})"
        )
    if swa_dead:
        allocator.free_full_segments(swa_dead)
    if swa_alive:
        allocator.free_segments(swa_alive)


def _req_radix_key(
    tree_cache: BasePrefixCache,
    req: Req,
    token_ids: array[int],
    max_prefix_len: Optional[int] = None,
) -> RadixKey:
    # A reused prefix may carry stale or unwritten SWA (the unified_kv ring, decoder
    # bounded replay); cap the match so the window is re-prefilled.
    reprefill_tail = tree_cache.swa_reprefill_tail_tokens(req)
    key_limit = max(0, len(token_ids) - reprefill_tail) if reprefill_tail else None
    if max_prefix_len is not None:
        key_limit = (
            max_prefix_len if key_limit is None else min(key_limit, max_prefix_len)
        )
    return RadixKey(
        token_ids=token_ids,
        extra_key=req.extra_key,
        limit=key_limit,
        cache_salt=req.cache_salt,
    )


def touch_waiting_prefix(req: Req, tree_cache: BasePrefixCache) -> None:
    tree_cache.touch_prefix(
        _req_radix_key(tree_cache, req, req.origin_input_ids + req.output_ids)
    )


def peek_uncached_tokens(req: Req, tree_cache: BasePrefixCache) -> Optional[int]:
    """Uncached tokens req would prefill now, read without changing cache state;
    None when the cache cannot answer read-only."""
    token_ids = req.origin_input_ids + req.output_ids
    cached = tree_cache.peek_prefix_len(_req_radix_key(tree_cache, req, token_ids))
    if cached is None:
        return None
    return max(
        1, len(token_ids) - min(cached, req._compute_max_prefix_len(len(token_ids)))
    )


def _message_boundary_seqlen(
    *, token_ids: array, state_len: int, grid: int
) -> Optional[int]:
    """SGLANG_MAMBA_BRANCH_HEAD_TOKEN_IDS: the grid depth just past the last
    boundary token beyond the usable state, kept MIN_GAP below the input end."""
    end = (len(token_ids) - envs.SGLANG_MAMBA_BRANCH_HEAD_MIN_GAP.get()) // grid * grid
    if end - grid <= state_len:
        return None
    # A state at depth (pos + 1) // grid * grid must stay strictly below end.
    tail = np.asarray(token_ids[state_len : end - 1], dtype=np.int64)
    ids = [int(t) for t in envs.SGLANG_MAMBA_BRANCH_HEAD_TOKEN_IDS.get()]
    hits = np.flatnonzero(np.isin(tail, ids))
    if not len(hits):
        return None
    depth = (state_len + int(hits[-1]) + 1) // grid * grid
    return depth if depth > state_len else None


def _branch_head_seqlen(req: Req, *, state_len: int, grid: int) -> Optional[int]:
    """SGLANG_MAMBA_BRANCH_HEAD_TRACK: the request's branch head (its first message
    boundary at or past one grid, floored to the grid) when it lies past the usable
    Mamba state; else None."""
    from sglang.srt.mem_cache.unified_cache.components.mamba import (
        mamba_branch_head_len,
        note_mamba_branch_head_event,
    )

    head = mamba_branch_head_len(req, grid)
    if (
        head is None
        or head <= state_len
        or head < envs.SGLANG_MAMBA_BRANCH_TRACK_MIN_TOKENS.get()
    ):
        return None
    note_mamba_branch_head_event("tracks", head)
    return head


def match_kv_cache(
    req: Req,
    tree_cache: BasePrefixCache,
    token_ids: Optional[array] = None,
    *,
    cow_mamba: bool = False,
    full_kv_only: bool = False,
    max_prefix_len: Optional[int] = None,
) -> MatchResult:
    """Match token_ids against tree_cache and adopt the hit as req's prefix."""
    if token_ids is None:
        token_ids = req.origin_input_ids + req.output_ids

    match_result = tree_cache.match_prefix(
        MatchPrefixParams(
            key=_req_radix_key(tree_cache, req, token_ids, max_prefix_len),
            cow_mamba=cow_mamba,
            req=req,
            full_kv_only=full_kv_only,
        )
    )
    if envs.SGLANG_RADIX_FORCE_MISS.get():
        match_result = zero_match_result(
            tree_cache, match_result, extra_key=req.extra_key
        )
    # Every branch-point state (split cut, tracked fork checkpoint) keys off this
    # field, so dropping a shallow one here drops all of them.
    branching_seqlen = match_result.mamba_branching_seqlen
    if (
        branching_seqlen is not None
        and branching_seqlen < envs.SGLANG_MAMBA_BRANCH_TRACK_MIN_TOKENS.get()
    ):
        match_result = match_result._replace(mamba_branching_seqlen=None)
    if (
        match_result.mamba_branching_seqlen is None
        and envs.SGLANG_MAMBA_BRANCH_HEAD_TOKEN_IDS.get()
        and envs.SGLANG_MAMBA_BRANCH_HEAD_AT_MATCH.get()
    ):
        match_result = match_result._replace(
            mamba_branching_seqlen=_message_boundary_seqlen(
                token_ids=token_ids,
                state_len=match_result.device_prefix_len + match_result.host_hit_length,
                grid=mamba_checkpoint_grid(tree_cache.page_size),
            )
        )
    elif (
        match_result.mamba_branching_seqlen is None
        and envs.SGLANG_MAMBA_BRANCH_HEAD_TOKEN_IDS.get()
        and envs.SGLANG_MAMBA_BRANCH_HEAD_TRACK.get()
    ):
        match_result = match_result._replace(
            mamba_branching_seqlen=_branch_head_seqlen(
                req,
                state_len=match_result.device_prefix_len + match_result.host_hit_length,
                grid=mamba_checkpoint_grid(tree_cache.page_size),
            )
        )
    req.prefix_len = match_result.device_prefix_len
    (
        req.last_node,
        req.last_host_node,
        req.best_match_node,
        req.host_hit_length,
        req.swa_host_hit_length,
        req.mamba_host_hit_length,
    ) = (
        match_result.last_device_node,
        match_result.last_host_node,
        match_result.best_match_node,
        match_result.host_hit_length,
        match_result.swa_host_hit_length,
        match_result.mamba_host_hit_length,
    )
    max_len = req._compute_max_prefix_len(len(token_ids))
    req.num_matched_prefix_tokens = min(req.prefix_len + req.host_hit_length, max_len)
    req.swa_branching_seqlen = match_result.swa_branching_seqlen
    req.full_kv_hit_length = match_result.full_kv_hit_length
    req.full_kv_end_node = match_result.last_visited_node_id
    # A probe match keeps what it did not report; a new round resets both.
    if match_result.mamba_branching_seqlen is not None:
        req.mamba_branching_seqlen = match_result.mamba_branching_seqlen
    if match_result.cache_protected_len is not None:
        req.kv.cache_protected_len = match_result.cache_protected_len
    branch_head_fate = getattr(tree_cache, "branch_head_fate", None)
    if branch_head_fate is not None:
        branch_head_fate.on_match(req, match_result)
    return match_result


def checkpoint_kv_cache(req: Req, tree_cache: BasePrefixCache) -> None:
    """Publish what the running request has computed so far, unless it is
    barred from the tree."""
    # The tree reads req.finished() to tell a checkpoint from the final
    # insert; a finished request belongs in release_kv_cache.
    assert not req.finished(), f"checkpointing finished request {req.rid}"
    # A load with no PP-wide verdict yet stays the row's: no insert, no dedup free
    # (prefill.py _wd_*; every stage holds the same pending set).
    if not req.skip_radix_cache_insert and not req.wd_pending and not req.disagg_kv_freed:
        if req.fsf_forward is None:
            tree_cache.checkpoint(req, up_to=req.extend_end)
        else:
            # dedup frees wait for the chunk's own forward, not for every launched one
            with tree_cache.forward_clock.request(req.fsf_forward):
                tree_cache.checkpoint(req, up_to=req.extend_end)
    # The next extend resumes after this one, published or not.
    req.prefix_len = req.extend_end


def evict_from_tree_cache(
    tree_cache: BasePrefixCache | None, num_tokens: int
) -> bool | None:
    if tree_cache is not None and tree_cache.supports_prefix_sharing():
        return tree_cache.token_to_kv_pool_allocator.evict_to_free_tokens(
            tree_cache, num_tokens
        )


def _evict_until_allocatable(
    tree_cache: BasePrefixCache, allocator, num_tokens: int
) -> EvictResult:
    """Keep evicting until `num_tokens` are allocatable; return all evicted counts.

    Under classed page sharding available_size() reports the MIN-CLASS
    capacity floor, so a single evict() sized in tokens can raise that floor by
    less than the number of tokens it freed: the evicted pages spread across
    all owner classes. Looping is deterministic, so it stays mirrored across
    the ranks of a shard group. Stock allocators need no extra pass.
    """
    total = EvictResult()
    if page_interleave_shard_size(allocator) <= 1:
        return total
    while True:
        available_size = allocator.available_size()
        if available_size >= num_tokens:
            return total
        shortfall = num_tokens - available_size
        result = tree_cache.evict(
            EvictParams(num_tokens=max(shortfall, allocator.page_size))
        )
        total.num_tokens_evicted += result.num_tokens_evicted
        total.swa_num_tokens_evicted += result.swa_num_tokens_evicted
        total.mamba_num_evicted += result.mamba_num_evicted
        if result.num_tokens_evicted == 0:
            return total


def retraction_needs_rebootstrap(
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
) -> bool:
    from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    # Neither a DeepSeek-V4 pool nor a HiSparse allocator can take a host copy of a
    # retracted request's KV, so the prefill recomputes it.
    return isinstance(
        token_to_kv_pool_allocator, HiSparseTokenToKVPoolAllocator
    ) or isinstance(token_to_kv_pool_allocator.get_kvcache(), DeepSeekV4TokenToKVPool)


def backup_kv_cache(
    req: Req,
    tree_cache: BasePrefixCache,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    backend: str,
) -> bool:
    """Returns False when the request can be neither backed up nor recomputed;
    the caller aborts it."""
    if backend == "none":
        return False
    if retraction_needs_rebootstrap(token_to_kv_pool_allocator):
        if req.multimodal_inputs is not None:
            # The recompute payload carries token ids only; images would be lost.
            return False
        # Drain the in-flight forward before its slots can receive recomputed KV.
        device = token_to_kv_pool_allocator.get_kvcache().device
        torch.get_device_module(device).synchronize(device)
        return True
    if backend == "cpu_tensor":
        req.offload_kv_cache(req_to_token_pool, token_to_kv_pool_allocator)
        return True
    if backend != "host_pool":
        raise ValueError(f"Unknown retraction backup backend: {backend}")
    if req.seqlen <= 1:
        return True

    unified_cache = cast("UnifiedRadixCache", tree_cache)
    req.kv.retraction_backup = unified_cache.backup_kv_cache(req)
    return req.kv.retraction_backup is not None


def restore_kv_cache(
    req: Req,
    tree_cache: BasePrefixCache,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    backend: str,
) -> None:
    if backend == "cpu_tensor":
        req.load_kv_cache(req_to_token_pool, token_to_kv_pool_allocator)
        return
    if backend != "host_pool":
        raise ValueError(f"Unknown retraction backup backend: {backend}")
    if req.seqlen <= 1:
        return

    unified_cache = cast("UnifiedRadixCache", tree_cache)
    assert req.kv.retraction_backup is not None
    unified_cache.restore_kv_cache(req, req.kv.retraction_backup)
    req.kv.retraction_backup = None


def start_restore_kv_cache(req: Req, tree_cache: BasePrefixCache) -> None:
    """``restore_kv_cache`` from the host pool without ordering later work after
    the copy: ``req`` may run once ``req.kv.restore_done_event`` has completed."""
    if req.seqlen <= 1:
        return

    unified_cache = cast("UnifiedRadixCache", tree_cache)
    assert req.kv.retraction_backup is not None
    unified_cache.start_restore_kv_cache(req, req.kv.retraction_backup)
    req.kv.retraction_backup = None


def finish_restore_kv_cache(req: Req, tree_cache: BasePrefixCache) -> None:
    """Return the host slots of ``req``'s restore once its copy has finished."""
    unified_cache = cast("UnifiedRadixCache", tree_cache)
    unified_cache.finish_restore_kv_cache(req)


def discard_kv_cache_backup(
    req: Req, tree_cache: BasePrefixCache, backend: str
) -> None:
    if backend == "cpu_tensor":
        req.kv.retraction_backup = None
        return
    if backend != "host_pool":
        raise ValueError(f"Unknown retraction backup backend: {backend}")
    if req.kv.retraction_backup is None:
        return

    unified_cache = cast("UnifiedRadixCache", tree_cache)
    unified_cache.discard_kv_cache_backup(req.kv.retraction_backup)
    req.kv.retraction_backup = None


def release_kv_cache(req: Req, tree_cache: BasePrefixCache, *, checkpoint: bool):
    """Give the request's kv row back; with ``checkpoint`` the tree first keeps
    what it can key."""
    if req.fsf_forward is None:
        _release_kv_cache(req, tree_cache, checkpoint=checkpoint)
        return
    # Forward-safe frees: the row waits for the request's own last forward only.
    clock = tree_cache.forward_clock
    with clock.request(req.fsf_forward, release=True), clock.holding(req.wd_load_wait):
        _release_kv_cache(req, tree_cache, checkpoint=checkpoint)


def free_kv_pages(req: Req, tree_cache: BasePrefixCache) -> int:
    """SGLANG_PP_PD_RELEASE_KV_OWN_VERDICT: free the KV pages ``release_kv_cache`` would free (the row's own range
    and the over-allocated tail), nothing else: the row, its state slots, the tree lock and the prompt tail stay for
    the release, which then skips these pages and inserts nothing. Returns the tokens freed."""
    assert req.kv.holds_kv and not req.disagg_kv_freed and req.load_quarantine is None
    owned_kv_len = req.owned_kv_len()
    clock = tree_cache.forward_clock
    with clock.request(req.fsf_forward), clock.holding(req.wd_load_wait):
        tree_cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, owned_kv_len)])
        _release_overallocated_kv_indices(
            req, owned_kv_len, req.kv.kv_allocated_len, tree_cache
        )
    req.disagg_kv_freed = True
    return max(owned_kv_len - req.kv.cache_protected_len, 0)


def free_row_early(req: Req, tree_cache: BasePrefixCache) -> int:
    """SGLANG_PP_PD_RELEASE_ROW_AT_FORWARD, after ``free_kv_pages``: free the row and its stale track slot (the
    caller holds them behind the request's forward, send and load). The working slot, the end-state track slot, the
    fork slots and the tree lock stay on the request for the release, which then frees no row. Returns the slots freed."""
    assert req.disagg_kv_freed and req.kv.holds_kv
    draft_ring = get_draft_kv_ring()
    if draft_ring is not None:
        draft_ring.forget_request(int(req.kv.req_pool_idx))
    pool = tree_cache.req_to_token_pool
    slots = pool.free_stale_tracks(req) if req.kv.holds_mamba else 0
    pool.free(req)
    req.disagg_row_freed = True
    return slots


def _release_kv_cache(req: Req, tree_cache: BasePrefixCache, *, checkpoint: bool):
    draft_ring = get_draft_kv_ring()
    if draft_ring is not None and req.kv.req_pool_idx is not None:
        # A pending draft KV unstage of this row has no request left to serve.
        draft_ring.forget_request(int(req.kv.req_pool_idx))
    if req.disagg_row_freed:
        # Row and KV pages went before (free_row_early): nothing to insert; the lock and the states that stayed go now.
        req.disagg_row_freed = False
        tree_cache.unlock(req.lock)
        req.lock = None
        tree_cache.on_release(req, checkpointed=False)
        req.kv.mark_kv_released()
        return
    assert (not req.kv.holds_kv) == req.kv.is_kv_released
    # A mamba-capable cache may alloc mamba state before alloc KV cache
    if not req.kv.holds_kv:
        assert tree_cache.supports_mamba(), (
            "Only a mamba-capable tree cache allows freeing before alloc"
        )
        # TODO (csy, hanming): clean up this early allocation logic
        tree_cache.release_prompt_tail(req)
        tree_cache.free_prompt_end_track(req)
        if req.kv.holds_mamba:
            tree_cache.req_to_token_pool.mamba_allocator.free(
                req.kv.mamba_pool_idx.unsqueeze(-1)
            )
            req.kv.mamba_pool_idx = None
        return
    if tree_cache.claim_kv_row(req):
        # A streaming session detached the kv record to keep the row.
        assert not req.kv.holds_kv
        return

    owned_kv_len = req.owned_kv_len()
    kv_freed = req.disagg_kv_freed
    if req.wd_pending:
        # A load with no PP-wide verdict yet, or a voided one (prefill.py _wd_*): not
        # the tree's, and what it may still write is held on every stage (KV pages
        # freed early: on the stage whose own load failed only, req.wd_load_wait).
        checkpoint = False
        if not kv_freed:
            tree_cache.hold_load_slots(req)
    # Pages freed before the PP-wide verdict (free_kv_pages) never enter the tree.
    checkpoint = checkpoint and not req.skip_radix_cache_insert and not kv_freed
    if checkpoint:
        # A tree that takes over component state (mamba) must see the request
        # finished, or the insert forks the state and the slot leaks.
        assert req.finished() or not tree_cache.supports_mamba(), (
            f"releasing unfinished request {req.rid} into a mamba tree"
        )
        # The fill-id array lags output_ids until the next prepare_for_decode.
        req.refresh_fill_ids()
        tree_cache.checkpoint(req, up_to=owned_kv_len)
    # The protected prefix is not this req's to free.
    if kv_freed:
        pass
    elif req.load_quarantine is None:
        ranges = [(req.kv.cache_protected_len, owned_kv_len)]
        if req.kv_detach_from is not None and not checkpoint and not req.wd_pending:
            ranges = _detach_kv(req, tree_cache, owned_kv_len)
        tree_cache.free_kv_row(req.kv, ranges)
    else:
        tree_cache.free_kv_row_quarantining_load(req, owned_kv_len=owned_kv_len)
    tree_cache.unlock(req.lock)
    req.lock = None
    if not kv_freed:
        _release_overallocated_kv_indices(
            req, owned_kv_len, req.kv.kv_allocated_len, tree_cache
        )
    tree_cache.on_release(req, checkpointed=checkpoint)

    # The DSV4-NPU ReqToTokenPool subclass's free() additionally releases the
    # c4/c128 state pages; other ReqToTokenPool subclasses are a no-op here.
    tree_cache.req_to_token_pool.free(req)
    req.kv.mark_kv_released()


def _detach_kv(
    req: Req, tree_cache: BasePrefixCache, owned_kv_len: int
) -> list[tuple[int, int]]:
    """Hand ``[kv_detach_from, end)`` of a finished request's uninserted row to
    ``req.kv_detached`` and return the row ranges left to free. A tree with Mamba
    state ends it at the tracked state the insert would have kept (no state: nothing)."""
    page = tree_cache.token_to_kv_pool_allocator.page_size
    lo = req.kv.cache_protected_len
    start = max(req.kv_detach_from, lo)
    end, state = owned_kv_len // page * page, None
    if ComponentType.MAMBA in tree_cache.components:
        end = 0
        mamba = tree_cache.components[ComponentType.MAMBA]
        if (
            tree_cache.enable_mamba_extra_buffer
            and mamba.int8_ckpt_pool is None
            and req.kv.holds_mamba
        ):
            picked = mamba._select_finished_checkpoint(req, owned_kv_len)
            if picked is not None and picked[0] % page == 0 and picked[0] > start:
                end, idx = picked
                state = req.kv.mamba_ping_pong_track_buffer[idx].unsqueeze(-1).clone()
                # The release frees the request's other slots; this one is the holder's.
                tree_cache.req_to_token_pool.set_mamba_ping_pong_slot(req, idx, -1)
    if end <= start:
        return [(lo, owned_kv_len)]
    row = tree_cache.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
    req.kv_detached = (
        start,
        end,
        row[start:end].clone(),
        state,
        req.kv.get_evicted_seqlen(ComponentType.SWA),
        req.kv.swa_dead_lo(page),
    )
    tree_cache.detached_tokens += end - start
    tree_cache.detached_mamba_slots += state is not None
    return [(a, b) for a, b in ((lo, start), (end, owned_kv_len)) if a < b]


def free_detached_kv(tree_cache: BasePrefixCache, detached: tuple) -> None:
    """Give back a ``kv_detached`` record (or a piece of one cut the same way)."""
    start, end, kv_indices, state, swa_evicted_seqlen, swa_dead_lo = detached
    if end > start:
        free_kv_row_segments(
            tree_cache.token_to_kv_pool_allocator,
            [(kv_indices, start)],
            swa_evicted_seqlen=swa_evicted_seqlen,
            swa_dead_lo=swa_dead_lo,
        )
        tree_cache.detached_tokens -= end - start
    if state is not None:
        free_detached_state(tree_cache, state)


def free_detached_state(tree_cache: BasePrefixCache, slot: torch.Tensor) -> None:
    """Give back one Mamba state slot held out of the tree (a kv_detached state, a kv_fork slot)."""
    tree_cache.req_to_token_pool.mamba_allocator.free(slot)
    tree_cache.detached_mamba_slots -= 1


def _release_overallocated_kv_indices(
    req: Req, start_p: int, end_p: int, tree_cache: BasePrefixCache
) -> None:
    allocator = tree_cache.token_to_kv_pool_allocator
    page_size = allocator.page_size
    spec_algo = get_spec().speculative_algorithm

    # strip_thinking_cache intentionally reports output tokens as overallocated
    # so they fall into the free path below (#22373).
    if spec_algo is None and not get_serving().strip_thinking_cache:
        # A stop landing before the last committed token does the same, via
        # effective_kv_committed_len().
        assert start_p == end_p or (
            req.finished_len is not None
            and len(req.origin_input_ids) + req.finished_len < req.kv.kv_committed_len
        ), (
            f"Unexpected overallocated KV cache, {req.kv.kv_committed_len=}, {req.kv.kv_allocated_len=}"
        )

    # Align to the ALLOCATOR's page, which under DCP is wider than the kernel
    # page: paged free() releases the whole page containing any freed index, so
    # a boundary aligned only to the kernel page could free a widened page whose
    # head rows are still live.
    if page_size > 1:
        start_p = ceil_align(start_p, page_size)

    if start_p < end_p:
        # start_p is aligned to the allocator's page above, so it never shares a
        # page with the tail free_kv_row in this group.
        tree_cache.free_kv_row(req.kv, [(start_p, end_p)])


def available_and_evictable_str(tree_cache: BasePrefixCache) -> str:
    return tree_cache.available_and_evictable_str()
