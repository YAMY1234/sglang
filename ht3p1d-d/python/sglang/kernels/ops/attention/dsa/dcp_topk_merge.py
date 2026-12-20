"""Exact global top-k merge for DSA decode context parallelism; the algorithm
is described in ``jit/csrc/dsa/dcp_topk_merge.cuh``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _staged_launch() -> tuple[int, int]:
    """(kStaged, kMinBlocks) of merge_kernel: SGLANG_K31_DCP_MERGE_STAGED (default
    off) and, when staged, SGLANG_K31_DCP_MERGE_MIN_BLOCKS (default 1)."""
    if not envs.SGLANG_K31_DCP_MERGE_STAGED.get():
        return 0, 1
    min_blocks = envs.SGLANG_K31_DCP_MERGE_MIN_BLOCKS.get()
    if min_blocks < 1:
        raise ValueError(f"SGLANG_K31_DCP_MERGE_MIN_BLOCKS must be >= 1, got {min_blocks}")
    logger.info(
        "DSA DCP top-k merge: staged push variant on (SGLANG_K31_DCP_MERGE_STAGED=1), "
        "launch bounds min blocks %d (SGLANG_K31_DCP_MERGE_MIN_BLOCKS)",
        min_blocks,
    )
    return 1, min_blocks


@cache_once
def _jit_dcp_topk_merge_module(
    num_ranks: int, topk: int, cand_k: int, split: bool = False
) -> Module:
    staged, min_blocks = _staged_launch()
    if staged:
        args = make_cpp_args(num_ranks, topk, cand_k, int(split), staged, min_blocks)
    else:
        args = make_cpp_args(num_ranks, topk, cand_k, int(split))
    return load_jit(
        "dcp_topk_merge",
        *args,
        cuda_files=["dsa/dcp_topk_merge.cuh"],
        cuda_wrappers=[("dcp_topk_merge", f"DcpTopKMergeKernel<{args}>::run")],
    )


# Running totals a merge adds to (int64 ``stats``): rows whose certificate
# failed, of them the rows this rank published its keys for, of those the rows
# where it had to select among more than top-k keys, and all merged rows.
DCP_TOPK_MERGE_NUM_STATS = 4
_SCRATCH_STATS: dict[torch.device, torch.Tensor] = {}


def _stats_or_scratch(stats: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
    if stats is not None:
        return stats
    if device not in _SCRATCH_STATS:
        _SCRATCH_STATS[device] = torch.zeros(
            DCP_TOPK_MERGE_NUM_STATS, dtype=torch.int64, device=device
        )
    return _SCRATCH_STATS[device]


# Entries after the full slot of a pushed-merge row slot: its stamp (kPushExtra in dcp_topk_merge.cuh).
DCP_TOPK_MERGE_PUSH_EXTRA = 16


def dcp_topk_merge_buffer_numel(
    num_ranks: int, max_rows: int, topk: int, cand_k: int, push: bool = False
) -> int:
    """int64 entries of the symmetric buffer: two parities of max_rows row slots,
    each holding every rank's candidates and this rank's full local top-k (and,
    for the pushed merge, the full slot's stamp)."""
    return 2 * max_rows * dcp_topk_merge_row_slot(num_ranks, topk, cand_k, push)


def dcp_topk_merge_row_slot(num_ranks: int, topk: int, cand_k: int, push: bool) -> int:
    return num_ranks * cand_k + topk + (DCP_TOPK_MERGE_PUSH_EXTRA if push else 0)


def dcp_topk_merge(
    candidates: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    buffer: torch.Tensor,
    multicast_ptr: int,
    peer_ptrs: torch.Tensor,
    counters: torch.Tensor,
    union_scratch: torch.Tensor,
    out_slots: torch.Tensor,
    out_fallback: torch.Tensor,
    rank: int,
    span: int,
    cand_k: int,
    split: bool = False,
    stats: Optional[torch.Tensor] = None,
) -> None:
    """Merge one batch of rows; every rank of the group must call it with the
    same rows, in the same order.

    ``candidates``: [rows, topk, 2] int32 (fp32 score bits, global position or
    -1), this rank's local top-k. ``global_lens``: [rows] int32 visible keys of
    each row. ``page_table``: [>= rows, pages] int32 widened page ids, row i
    for row i. ``buffer``: the int64 symmetric buffer
    (``dcp_topk_merge_buffer_numel``), ``multicast_ptr`` its multicast address,
    ``peer_ptrs``: [num_ranks] int64 its address on every rank. ``counters``:
    [max_rows] int64 calls per row slot, zero-initialized together with the
    buffer on every rank. ``union_scratch``: [max_rows, num_ranks * topk] int64
    working space of the fallback. ``out_slots``: [rows, topk] int32, this
    rank's selected keys as widened slots ``page_table[p // span] * span + p %
    span``, -1 after them. ``out_fallback``: [rows] int32, 1 where a
    certificate failed.

    ``split`` (KV replicated): rank q scored the 64-token pages p with
    p % num_ranks == q, and every rank writes all selected keys, not only its own.
    ``stats``: [DCP_TOPK_MERGE_NUM_STATS] int64 running totals the merge adds to.
    """
    num_ranks = peer_ptrs.shape[0]
    module = _jit_dcp_topk_merge_module(num_ranks, candidates.shape[1], cand_k, split)
    module.dcp_topk_merge(
        candidates,
        buffer,
        multicast_ptr,
        peer_ptrs,
        counters,
        global_lens,
        page_table,
        out_slots,
        out_fallback,
        union_scratch,
        _stats_or_scratch(stats, out_slots.device),
        rank,
        span,
    )


def _s16_suffix(score_bf16: int) -> str:
    # K31_IDXK4_VARLEN (wattn vl1): BF16 logits; score_bf16 2 = the vl1 unit's planted bug (S16_MUTANT 3), never in serving
    return "" if not score_bf16 else ("_s16" if score_bf16 == 1 else "_s16m3")


def _s16_flags(score_bf16: int) -> list:
    return [] if not score_bf16 else ["-DSGL_TOPK_SCORE_BF16=1"] + (["-DSGL_TOPK_S16_MUTANT=3"] if score_bf16 == 2 else [])


@cache_once
def _jit_dcp_topk_merge_pushed_module(num_ranks: int, topk: int, cand_k: int, score_bf16: int = 0) -> Module:
    args = make_cpp_args(num_ranks, topk, cand_k, is_arch_support_pdl())
    return load_jit(
        "dcp_topk_merge_pushed" + _s16_suffix(score_bf16),
        *args,
        cuda_files=["dsa/dcp_topk_merge.cuh"],
        extra_cuda_cflags=_s16_flags(score_bf16),
        cuda_wrappers=[
            ("dcp_topk_merge_pushed", f"DcpTopKMergePushedKernel<{args}>::run")
        ],
    )


@cache_once
def _jit_dcp_topk_merge_pushed_wide_module(
    num_ranks: int, topk: int, warps_per_rank: int, score_bf16: int = 0, sel_squeeze: int = 0
) -> Module:
    # sel_squeeze (M4m, SGLANG_K31_DCP_SEL_SQUEEZE bit 0, wattn 12-02): the owner merges' select_kth on squeezed keys (BF16 logits);
    # same t*. sel_squeeze 2 = the M4 unit's planted bug only, never in serving; 3 = M4.1 (the same select, keys squeezed once and
    # the threshold bin compacted into shared memory; SGLANG_K31_DCP_SEL_SQUEEZE 5 / 7), 4 = the M4.1 unit's planted bug only;
    # 11 = M4.4 (select_kth_sq44: the same t*, the keys' offsets in one shared array, the threshold bin compacted once;
    # SGLANG_K31_DCP_SEL_SQUEEZE 21 / 23), 12 = the M4.4 unit's planted bug only
    args = make_cpp_args(num_ranks, topk, warps_per_rank, is_arch_support_pdl())
    return load_jit(
        "dcp_topk_merge_pushed_wide"
        + _s16_suffix(score_bf16)
        + {0: "", 1: "_sq", 2: "_sqm", 3: "_sq41", 4: "_sq41m", 11: "_sq44", 12: "_sq44m"}[int(sel_squeeze)],
        *args,
        cuda_files=["dsa/dcp_topk_merge.cuh"],
        extra_cuda_cflags=[f"-DSGL_DCP_MERGE_WATCHDOG={int(envs.SGLANG_DCP_MERGE_WATCHDOG.get())}"]
        + _s16_flags(score_bf16)
        + ([f"-DSGL_DCP_SEL_SQUEEZE={int(sel_squeeze)}"] if sel_squeeze else []),
        cuda_wrappers=[
            ("dcp_topk_merge_pushed_wide", f"DcpTopKMergePushedWideKernel<{args}>::run"),
            ("dcp_topk_merge_pushed_owner", f"DcpTopKMergePushedWideKernel<{args}>::run_owner"),
            # bench only: the merges with a per-CTA globaltimer trace
            ("dcp_topk_merge_pushed_wide_traced", f"DcpTopKMergePushedWideKernel<{args}>::run_traced"),
            ("dcp_topk_merge_pushed_owner_traced", f"DcpTopKMergePushedWideKernel<{args}>::run_owner_traced"),
            # owner merge v2 (SGLANG_DCP4_PUSH_OWNER_MERGE_V2), its bench trace and its unit-test mutants
            ("dcp_topk_merge_pushed_owner2", f"DcpTopKMergePushedWideKernel<{args}>::run_owner2"),
            ("dcp_topk_merge_pushed_owner2_traced", f"DcpTopKMergePushedWideKernel<{args}>::run_owner2_traced"),
            ("dcp_topk_merge_pushed_owner2_mutant", f"DcpTopKMergePushedWideKernel<{args}>::run_owner2_mutant"),
            # owner merge v4 (SGLANG_DCP4_PUSH_OWNER_MERGE_V4 on top of V2), its bench trace and its unit-test mutants
            ("dcp_topk_merge_pushed_owner4", f"DcpTopKMergePushedWideKernel<{args}>::run_owner4"),
            ("dcp_topk_merge_pushed_owner4_traced", f"DcpTopKMergePushedWideKernel<{args}>::run_owner4_traced"),
            ("dcp_topk_merge_pushed_owner4_mutant", f"DcpTopKMergePushedWideKernel<{args}>::run_owner4_mutant"),
            # owner queue (SGLANG_K31_DCP_OWNER_QUEUE): the owner merges on a persistent grid, rows by ticket
            ("dcp_topk_merge_pushed_owner_q", f"DcpTopKMergePushedWideKernel<{args}>::run_owner_q"),
        ],
    )


def dcp_topk_merge_pushed(
    logits: torch.Tensor,
    local_lens: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    buffer: torch.Tensor,
    peer_ptrs: torch.Tensor,
    counters: torch.Tensor,
    out_slots: torch.Tensor,
    out_local: torch.Tensor,
    out_lengths: torch.Tensor,
    out_fallback: torch.Tensor,
    rank: int,
    span: int,
    cand_k: int,
    stats: Optional[torch.Tensor] = None,
    warps_per_rank: int = 0,
    owner_mc: Optional[int] = None,
    owner_v2: bool = False,
    owner_v4: bool = False,
    _s16_mutant: bool = False,
    sel_squeeze: int = 0,
    owner_queue: Optional[torch.Tensor] = None,
    owner_queue_grid: int = 0,
) -> None:
    """``dcp_topk_merge`` for candidates the local top-k already pushed
    (``topk_transform_candidates_dcp_push`` with the same ``buffer``,
    ``counters`` and ``cand_k``); token interleave only. Every rank must call it
    with the same rows, in the same order, right after its push.

    ``logits``: [rows, >= local_lens.max()] fp32, this rank's scores, read only
    by a row whose certificate failed on this rank. ``out_slots`` as
    ``dcp_topk_merge``; ``out_local``: [rows, topk] the same keys as this rank's
    local KV rows (slot // num_ranks), -1 after them, and ``out_lengths``: [rows]
    their count (what ``dcp_localize_compact`` returns for ``out_slots``).
    ``stats`` as ``dcp_topk_merge``. ``warps_per_rank`` > 0 (``cand_k`` == topk
    only): the merge with that many warps per rank instead of one, same outputs.
    ``owner_mc`` (with ``warps_per_rank`` > 0): the push went only to each row's owner
    (``topk_transform_candidates_dcp_push`` ``owner_peers``); the buffer's multicast address,
    for the owners' t*. Same outputs. ``owner_v2`` (with ``owner_mc``): owner merge v2 (page-table slots
    gathered off the t* path, tight t* poll), same outputs. ``owner_v4`` (with ``owner_v2``): owner merge v4
    (the owner block's gather shared by all of its threads after the t* publish), same outputs.
    ``owner_queue`` (with ``owner_mc``): int32 [1], zero before the first call; the owner merge runs on a persistent
    grid (at most ``owner_queue_grid`` blocks if > 0) whose blocks take rows by ticket, own rows first, so it cannot
    hang at any row count. Same outputs.
    """
    num_ranks = peer_ptrs.shape[0]
    topk = out_slots.shape[1]
    # vl1: BF16 logits (K31_IDXK4_VARLEN) take the _s16 module of the same form; FP32 keeps the served module
    _s = (2 if _s16_mutant else 1) if logits.dtype == torch.bfloat16 else 0
    if _s16_mutant and not _s:
        raise ValueError("_s16_mutant needs BF16 logits")
    if warps_per_rank > 0:
        if cand_k != topk:
            raise ValueError(f"warps_per_rank needs cand_k == topk, got {cand_k} != {topk}")
        # M4m (sel_squeeze, SGLANG_K31_DCP_SEL_SQUEEZE bit 0; 3 = M4.1 form): BF16 logits only (FP32 keys never squeeze); 2 / 4 = the
        # M4 / M4.1 units' bugs only
        module = _jit_dcp_topk_merge_pushed_wide_module(num_ranks, topk, warps_per_rank, _s, int(sel_squeeze) if _s else 0)
        run = module.dcp_topk_merge_pushed_wide
        if owner_mc is not None:
            if owner_queue is not None:
                variant = (4 if owner_v4 else 2) if owner_v2 else 1
                run = lambda *args: module.dcp_topk_merge_pushed_owner_q(  # noqa: E731
                    *args, owner_mc, owner_queue, variant, int(owner_queue_grid)
                )
            else:
                if owner_v2:
                    owner = module.dcp_topk_merge_pushed_owner4 if owner_v4 else module.dcp_topk_merge_pushed_owner2
                else:
                    owner = module.dcp_topk_merge_pushed_owner
                run = lambda *args: owner(*args, owner_mc)  # noqa: E731
    else:
        if owner_mc is not None or owner_queue is not None:
            raise ValueError("owner_mc needs warps_per_rank > 0")
        module = _jit_dcp_topk_merge_pushed_module(num_ranks, topk, cand_k, _s)
        run = module.dcp_topk_merge_pushed
    run(
        logits,
        local_lens,
        buffer,
        peer_ptrs,
        counters,
        global_lens,
        page_table,
        out_slots,
        out_local,
        out_lengths,
        out_fallback,
        _stats_or_scratch(stats, out_slots.device),
        rank,
        span,
    )


@cache_once
def _jit_dcp_topk_fused_module(num_ranks: int, topk: int, threads: int, trace: bool = False) -> Module:
    args = make_cpp_args(num_ranks, topk, threads, is_arch_support_pdl())
    return load_jit(
        "dcp_topk_fused" + ("_tr" if trace else ""),
        *args,
        cuda_files=["dsa/dcp_topk_fused.cuh"],
        extra_cuda_cflags=["-DSGL_DCP_FUSED_TRACE=1"] if trace else [],
        cuda_wrappers=[("dcp_topk_fused", f"DcpTopKFusedKernel<{args}>::run")],
    )


def dcp_topk_fused(
    logits: torch.Tensor,
    local_lens: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    buffer: torch.Tensor,
    multicast_ptr: int,
    counters: torch.Tensor,
    out_slots: torch.Tensor,
    out_local: torch.Tensor,
    out_lengths: torch.Tensor,
    out_fallback: torch.Tensor,
    queue: torch.Tensor,
    rank: int,
    span: int,
    slot: int,
    num_ranks: int,
    stats: Optional[torch.Tensor] = None,
    threads: int = 512,
    grid: int = 0,
    trace: Optional[torch.Tensor] = None,
) -> None:
    """The DCP decode top-k and merge in one kernel (``jit/csrc/dsa/dcp_topk_fused.cuh``; SGLANG_K31_DCP_TOPK_FUSED):
    the ranks exchange per-row histograms instead of candidates. Same outputs as the push plus
    ``dcp_topk_merge_pushed`` (value-exact; which ties at t* are taken is not fixed), BF16 logits and token interleave
    only. Every rank calls it with the same rows; ``buffer`` / ``counters`` as the pushed merge's (``slot`` int64
    entries per row slot), ``queue``: int32 [1], zero before the first call (each call leaves it zero). ``grid`` > 0
    (tests only): at most that many blocks. ``trace`` (bench only): int64 [>= rows, 8] per-row phase stamps."""
    if logits.dtype != torch.bfloat16:
        raise ValueError("dcp_topk_fused needs BF16 logits")
    module = _jit_dcp_topk_fused_module(num_ranks, out_slots.shape[1], threads, trace is not None)
    module.dcp_topk_fused(
        logits,
        local_lens,
        global_lens,
        page_table,
        buffer,
        multicast_ptr,
        counters,
        out_slots,
        out_local,
        out_lengths,
        out_fallback,
        _stats_or_scratch(stats, out_slots.device),
        queue,
        rank,
        span,
        slot,
        grid,
        trace,
    )


@cache_once
def _jit_dcp_topk_split_module(num_ranks: int, topk: int, trace: bool = False) -> Module:
    args = make_cpp_args(num_ranks, topk, is_arch_support_pdl())
    return load_jit(
        "dcp_topk_split" + ("_tr" if trace else ""),
        *args,
        cuda_files=["dsa/dcp_topk_fused.cuh", "dsa/dcp_topk_split.cuh"],
        extra_cuda_cflags=["-DSGL_DCP_SPLIT_TRACE=1"] if trace else [],
        cuda_wrappers=[("dcp_topk_split", f"DcpTopKSplitKernel<{args}>::run")],
    )


def dcp_topk_split(
    logits: torch.Tensor,
    local_lens: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    buffer: torch.Tensor,
    multicast_ptr: int,
    counters: torch.Tensor,
    out_slots: torch.Tensor,
    out_local: torch.Tensor,
    out_lengths: torch.Tensor,
    out_fallback: torch.Tensor,
    queue: torch.Tensor,
    rank: int,
    span: int,
    slot: int,
    num_ranks: int,
    row_map: Optional[torch.Tensor] = None,
    stats: Optional[torch.Tensor] = None,
    grid: int = 0,
    trace: Optional[torch.Tensor] = None,
    version: int = 2,
) -> None:
    """``dcp_topk_fused`` as two kernels (``jit/csrc/dsa/dcp_topk_split.cuh``; SGLANG_K31_DCP_TOPK_FUSED=2): a select
    that streams each local row once and never waits, then a merge that holds every row at once. Same outputs and
    arguments as ``dcp_topk_fused``, except ``queue``: int32 [2]; ``row_map``: the LPT map (used when built for these
    rows); ``trace`` (bench only): int64 [>= rows, 8 * version]. The stage lives in each row slot's private tail.
    ``version`` 3 (SGLANG_K31_DCP_TOPK_FUSED=3) takes select3: separate count and stage floors, two vectors a step;
    4 takes select4: select3 with four vectors a step, a branch-light hit loop and the floor sample loaded first."""
    if logits.dtype != torch.bfloat16:
        raise ValueError("dcp_topk_split needs BF16 logits")
    module = _jit_dcp_topk_split_module(num_ranks, out_slots.shape[1], trace is not None)
    module.dcp_topk_split(
        logits,
        local_lens,
        global_lens,
        page_table,
        buffer,
        multicast_ptr,
        counters,
        out_slots,
        out_local,
        out_lengths,
        out_fallback,
        _stats_or_scratch(stats, out_slots.device),
        queue,
        row_map,
        rank,
        span,
        slot,
        grid,
        version,
        trace,
    )
