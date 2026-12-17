from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_jit_cuda_arch,
    is_arch_support_pdl,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils import is_xpu

from .candidate_table import CANDIDATE_BLOCK_SIZE
from .utils import make_name


@cache_once
def _jit_topk_v1_module():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        make_name("topk_v1"),
        *args,
        cuda_files=["deepseek_v4/topk_v1.cuh"],
        cuda_wrappers=[("topk_transform", f"TopKKernel<{args}>::transform")],
    )


def _one_cta_per_sm_flag() -> str:
    # an SM that holds one 1024-thread block: the sampled top-k then runs (1024, 1) with an 8-deep collect
    one = not is_hip_runtime() and (
        torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).max_threads_per_multi_processor
        <= 1024
    )
    return f"-DSGL_TOPK_ONE_CTA_PER_SM={int(one)}"


@cache_once
def _jit_topk_v2_module(stable_ties: bool = False):
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    args = make_cpp_args(is_arch_support_pdl(), stable_ties)
    extra_cuda_cflags = [
        f"-DSGL_TOPK_STABLE_TIES={int(stable_ties)}",
        _one_cta_per_sm_flag(),
    ]
    # Enable each cluster path only when its occupancy probe reports capacity.
    if is_arch_support_pdl():  # set the persistent cluster size after hopper
        for cluster_size, occupancy in ((8, 2), (16, 1)):
            try:
                max_active_clusters = get_max_active_clusters(
                    cluster_size, occupancy=occupancy
                )
            except NoSchedulableClustersError:
                max_active_clusters = 0
            extra_cuda_cflags.append(
                f"-DSGL_TOPK_V2_MAX_C{cluster_size}_OCC{occupancy}={max_active_clusters}"
            )
    kernel = f"TopKKernel<{args}>"
    wrappers = [
        ("topk_transform_paged", f"{kernel}::transform_paged"),
        ("topk_transform_ragged", f"{kernel}::transform_ragged"),
        ("topk_transform_candidates", f"{kernel}::transform_candidates"),
        ("topk_transform_candidates_dcp", f"{kernel}::transform_candidates_dcp"),
        ("topk_transform_packed", f"{kernel}::transform_packed"),
        ("topk_plan", f"{kernel}::plan"),
        ("topk_transform_kpool", f"{kernel}::transform_kpool"),
        ("topk_transform_kpool_ragged", f"{kernel}::transform_kpool_ragged"),
        ("topk_lpt_row_map", f"{kernel}::lpt_row_map"),
    ]
    return load_jit(
        make_name("topk_v2"),
        *args,
        extra_cuda_cflags=extra_cuda_cflags,
        cuda_files=["deepseek_v4/topk_v2.cuh"],
        cuda_wrappers=wrappers,
    )


@cache_once
def _jit_topk_v2_push_module(
    late_trigger: bool = False, half_block: bool = False, tie_mutant: bool = False, select_rr: int = 0, select_fine: int = 0,
    score_bf16: int = 0, tie_skip: int = 0, collect_mask4: int = 0, nsf: int = 0, sample_q4: int = 0,
):
    # the DSA DCP decode merge's candidate push; always stable ties, as the
    # merge's tie order needs
    args = make_cpp_args(is_arch_support_pdl(), True)
    name = "topk_v2_push_lt" if late_trigger else "topk_v2_push"
    flags = ["-DSGL_TOPK_STABLE_TIES=1", _one_cta_per_sm_flag()]
    if half_block:
        # SGLANG_K31_DCP_PUSH_HALF_BLOCK (wattn pw1): 512-thread CTAs, two an SM; tie_mutant = the pw1 unit's planted bug only
        name += "_b512_tiemut" if tie_mutant else "_b512"
        flags = ["-DSGL_TOPK_STABLE_TIES=1", "-DSGL_TOPK_BLOCK_SIZE=512", "-DSGL_TOPK_ONE_CTA_PER_SM=0"]
        flags += ["-DSGL_TOPK_PW1_TIE_MUTANT=1"] if tie_mutant else []
    elif select_rr:
        # SGLANG_K31_DCP_PUSH_SELECT_RR (wattn sel3): the row-resident sampled select (1024-thread, one-CTA-an-SM module only);
        # select_rr 2 = the sel3 unit's planted bug only
        name += "_rr_mut" if select_rr == 2 else "_rr"
        flags += ["-DSGL_TOPK_SAMPLED_RR=1"] + (["-DSGL_TOPK_SEL3_MUTANT=1"] if select_rr == 2 else [])
    if select_fine:
        # SGLANG_K31_DCP_PUSH_SELECT_FINE (wattn sel4): the linear-bin select half (TopKSampled::select_fine) in this module;
        # select_fine 2 = the sel4 unit's planted bug only
        name += "_fmut" if select_fine == 2 else "_f"
        flags += ["-DSGL_TOPK_SELECT_FINE=1"] + (["-DSGL_TOPK_FINE_MUTANT=1"] if select_fine == 2 else [])
        if select_fine >= 3:
            # S4a CLIP (SGLANG_K31_DCP_PUSH_FINE_CLIP, wattn WATTNR172.23): select_fine's loops stop after the last round that holds a
            # candidate; same output slots. select_fine 3 = fine + clip, 4 = the S4a unit's planted bug only, never in serving.
            name += "_fc" if select_fine == 3 else "_fcm"
            flags += [f"-DSGL_TOPK_FINE_CLIP={select_fine - 2}"]
    if score_bf16:
        # K31_IDXK4_VARLEN (wattn vl1): BF16 score rows (DeepGEMM's current paged MQA logits); score_bf16 2 / 3 = the vl1 unit's
        # planted bugs only (S16_MUTANT 1 / 2), never in serving
        name += "_s16" if score_bf16 == 1 else f"_s16m{score_bf16 - 1}"
        flags += ["-DSGL_TOPK_SCORE_BF16=1"] + ([f"-DSGL_TOPK_S16_MUTANT={score_bf16 - 1}"] if score_bf16 > 1 else [])
    if tie_skip:
        # M4p (SGLANG_K31_DCP_SEL_SQUEEZE bit 1, wattn 12-02): radix_tie_select skips the rounds whose digit every tie shares; same
        # selected sets. tie_skip 2 = the M4 unit's planted bug only, never in serving
        name += "_ts" if tie_skip == 1 else "_tsm"
        flags += [f"-DSGL_TOPK_TIE_SKIP={int(tie_skip)}"]
    if collect_mask4:
        # S2' (SGLANG_K31_DCP_PUSH_SELECT_MASK512, wattn WATTNR172.19): the 512-thread module's sampled collect in the masked form
        # (collect_masked4); same candidate slots. collect_mask4 2 = the S2' unit's planted bug only, never in serving.
        if not half_block:
            raise ValueError("collect_mask4 acts on the 512-thread (half_block) module only")
        name += "_cm4" if collect_mask4 == 1 else "_cm4m"
        flags += [f"-DSGL_TOPK_COLLECT_MASK4={int(collect_mask4)}"]
    if nsf:
        # NSF (SGLANG_K31_DCP_PUSH_NSF, wattn WATTNR218.5): the linear-bin select fills a one-score threshold bin of > 32 entries in
        # buffer order: value-exact top-k, the tie subset is not fixed (serving only). nsf 2 = the nsfu unit's planted bug only
        if not select_fine:
            raise ValueError("nsf acts on the linear-bin select (select_fine) only")
        name += "_nsf" if nsf == 1 else "_nsfm"
        flags += [f"-DSGL_TOPK_NSF={int(nsf)}"]
    if sample_q4:
        # Q4 (SGLANG_K31_DCP_PUSH_SAMPLE_Q4, wattn WATTNR218.3): the sampled select samples 8 positions of every 32 (shift 2, slack 57)
        name += "_q4"
        flags += ["-DSGL_TOPK_SAMPLE_SHIFT=2", "-DSGL_TOPK_SAMPLE_SLACK=57"]
    return load_jit(
        make_name(name),
        *args,
        extra_cuda_cflags=flags
        + (["-DSGL_TOPK_SAMPLED_LATE_TRIGGER=1"] if late_trigger else []),
        cuda_files=["deepseek_v4/topk_v2.cuh"],
        cuda_wrappers=[
            (
                "topk_transform_candidates_dcp_push",
                f"TopKKernel<{args}>::transform_candidates_dcp_push",
            ),
            ("topk_lpt_row_map", f"TopKKernel<{args}>::lpt_row_map"),
        ],
    )


def _topk_v2_module(stable_ties: bool):
    # one cache entry per variant, whichever way callers spell the default
    return (
        _jit_topk_v2_module(stable_ties=True) if stable_ties else _jit_topk_v2_module()
    )


@cache_once
def _jit_topk_bf16_small_module():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        make_name("topk_bf16_small"),
        *args,
        cuda_files=["deepseek_v4/topk_bf16_small.cuh"],
        cuda_wrappers=[("topk_transform", f"TopKBF16Kernel<{args}>::transform")],
    )


def topk_transform_bf16_small(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
) -> None:
    """bf16 top-k for rows of at most 16384 scores (the DeepSeek-V4.1 sparse
    indexer's consumer rows), fused with a page-table transform.

    Row ``b`` selects the ``k = out_page_indices.shape[1]`` best of its first
    ``seq_lens[b]`` scores (``k`` at most 2048); a selected index ``i`` is
    written as ``page_table[b, i // page_size] * page_size + i % page_size``,
    in no particular order, and ``-1`` fills the slots past
    ``min(k, seq_lens[b])``. Selection is exact (two radix passes over the raw
    bf16 bytes locate the k-th largest value); which of the elements equal to
    it fill the last slots is arbitrary. NaN scores are not supported.
    """
    _jit_topk_bf16_small_module().topk_transform(
        scores, seq_lens, page_table, out_page_indices, page_size
    )


def topk_transform_paged(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    if is_hip_runtime():
        torch.ops.sgl_kernel.deepseek_v4_topk_transform_512(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )
    elif is_xpu():
        torch.ops.sgl_kernel.topk_transform(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )
    else:
        module = _jit_topk_v1_module()
        module.topk_transform(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )


# metadata is (batch+1, 2) int32: row 0 = {cluster_threshold, num_cluster_items};
# rows 1..N = {batch_id, seq_len} of items routed to the persistent cluster pool.
_PLAN_METADATA_INTS_PER_BATCH = 2


def plan_topk_v2(
    seq_lens: torch.Tensor,
    static_threshold: int = -1,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Preprocess the per-batch routing plan for :func:`topk_transform_paged_v2`.
    NOTE: every entry of ``seq_lens`` must be NON-NEGATIVE.

    :param static_threshold: If a batch item has `seq_len` > `static_threshold`,
                             prefer the cluster implementation.
                             Negative number means internal heuristic.
    """
    module = _jit_topk_v2_module()
    bs = seq_lens.shape[0]
    metadata = (
        seq_lens.new_empty(bs + 1, _PLAN_METADATA_INTS_PER_BATCH)
        if out is None
        else out
    )
    module.topk_plan(seq_lens, metadata, static_threshold)
    return metadata


def topk_v2_plan_is_written(seq_lens: torch.Tensor) -> bool:
    """Whether :func:`plan_topk_v2` writes a plan for these lengths. Small
    batches and devices without clusters leave the plan buffer untouched."""
    probe = torch.full(
        (seq_lens.shape[0] + 1, _PLAN_METADATA_INTS_PER_BATCH),
        -1,
        dtype=torch.int32,
        device=seq_lens.device,
    )
    _jit_topk_v2_module().topk_plan(seq_lens, probe, -1)
    return probe[0, 1].item() != -1


def topk_transform_ragged_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    out_offsets: torch.Tensor,
    out_indices: torch.Tensor,
    row_starts: Optional[torch.Tensor] = None,
    stable_ties: bool = False,
) -> None:
    """Ragged (prefill) fused top-k for a contiguous-KV score matrix.

    Row ``i`` selects the top-k of ``scores[i, ks : ks + seq_lens[i]]`` (``ks =
    row_starts[i]``, 0 when ``row_starts`` is omitted) and writes
    ``selected_position + out_offsets[i]`` into ``out_indices``, ``-1`` padded.
    With the production convention ``out_offsets == row_starts`` that is the
    column index itself, i.e. the token's slot in the batch's flattened KV.

    Unlike :func:`topk_transform_paged_v2` this needs no page table and no plan
    (the cluster path only pays off for very few rows, and prefill has many).

    NOTE: ``scores`` is written in place -- the <= 3 columns ahead of each
    row's window that the 16-byte-aligned read base pulls in are masked out.
    They are invalid for that row and the buffer must have no other consumer.
    ``seq_lens`` entries must be NON-NEGATIVE, as for the paged entry point.
    """
    if is_xpu():
        torch.ops.sgl_kernel.topk_transform_ragged(
            scores,
            seq_lens,
            out_indices,
            out_offsets,
            row_starts,
        )
        return
    module = _topk_v2_module(stable_ties)
    module.topk_transform_ragged(scores, seq_lens, row_starts, out_offsets, out_indices)


def topk_transform_candidates_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    out_candidates: torch.Tensor,
    world: int,
    rank: int,
    row_starts: Optional[torch.Tensor] = None,
    stable_ties: bool = False,
    cluster_floor: Optional[int] = None,
    page_bits: int = 0,
    overflow_rows: Optional[torch.Tensor] = None,
    coarse_bits: int = 10,
    cluster_size: Optional[int] = None,
    sampled: bool = False,
    sampled_min_len: int = 0,
    lpt_row_map: Optional[torch.Tensor] = None,
    lpt_trace: Optional[torch.Tensor] = None,
) -> None:
    """Ragged top-k emitting candidates for a distributed top-k merge.

    Row ``i`` selects the top-k of ``scores[i, ks : ks + seq_lens[i]]`` (``ks
    = row_starts[i]``, 0 when omitted) exactly as :func:`topk_transform_ragged_v2`
    does, and writes ``out_candidates[i]`` (``[topk, 2]`` int32) = (fp32 score
    bits, ``position * world + rank``) per selected position, ``(0, -1)``
    padded. Local position ``l`` of rank ``rank`` is global position
    ``l * world + rank`` under decode context parallelism. With ``page_bits`` b,
    pages of ``2**b`` tokens interleave instead:
    ``((l >> b) * world + rank) << b | (l & (2**b - 1))``.

    ``cluster_floor`` (no ``row_starts``) splits rows longer than it across a cluster;
    the selection stays exact. ``overflow_rows`` (int32 [1]) counts rows redone past the
    tie buffer; ``coarse_bits`` (10 / 11 / 12) is the cluster pass's coarse bin width.
    ``cluster_size`` selects the DCP decode path, where ``page_bits`` and ``coarse_bits``
    do not apply. There, with ``cluster_size`` 0, ``sampled`` runs rows longer than both
    16384 and ``sampled_min_len`` through a sampled-threshold single pass that selects the
    same set (slot order aside) and redoes on the exact path the rows it cannot certify;
    ``overflow_rows`` counts those. ``lpt_row_map`` (with ``sampled``, rows <= 1024; from
    :func:`topk_lpt_row_map`) launches the blocks longest row first, so a launch of more rows
    than resident blocks queues the shortest; each block reads its row after the PDL wait.
    ``lpt_trace`` (bench only): int64 [rows, 16], each block's {start, row read, 8 phase stamps
    of a sampled row, end} in globaltimer ns and its row (see the kernel).

    NOTE: ``scores`` is written in place as for the ragged entry point.
    """
    module = _topk_v2_module(stable_ties)
    if cluster_size is not None:
        module.topk_transform_candidates_dcp(
            scores,
            seq_lens,
            row_starts,
            out_candidates,
            world,
            rank,
            int(cluster_size),
            0 if cluster_floor is None else int(cluster_floor),
            bool(sampled),
            int(sampled_min_len),
            overflow_rows,
            lpt_row_map,
            lpt_trace,
        )
        return
    module.topk_transform_candidates(
        scores,
        seq_lens,
        row_starts,
        out_candidates,
        world,
        rank,
        -1 if cluster_floor is None else int(cluster_floor),
        int(page_bits),
        overflow_rows,
        int(coarse_bits),
    )


def topk_transform_candidates_dcp_push(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    push_mc: int,
    counters: torch.Tensor,
    world: int,
    rank: int,
    cand_k: int,
    slot: int,
    cluster_size: int = 0,
    cluster_floor: int = 0,
    sampled: bool = False,
    sampled_min_len: int = 0,
    fallback_rows: Optional[torch.Tensor] = None,
    lpt_row_map: Optional[torch.Tensor] = None,
    lpt_trace: Optional[torch.Tensor] = None,
    owner_peers: Optional[torch.Tensor] = None,
    late_trigger: bool = False,
    half_block: bool = False,
    _tie_mutant: bool = False,
    select_rr: bool = False,
    _rr_mutant: bool = False,
    select_fine: bool = False,
    _fine_mutant: bool = False,
    fine_clip: int = 0,
    _s16_mutant: int = 0,
    tie_skip: int = 0,
    collect_mask4: int = 0,
    nsf: int = 0,
    sample_q4: int = 0,
) -> None:
    """DCP decode top-k that pushes its candidates to the merge.

    Row ``i`` selects the top ``cand_k`` of ``scores[i, :seq_lens[i]]`` exactly
    as :func:`topk_transform_candidates_v2` with ``stable_ties`` does (local
    position ``l`` is global position ``l * world + rank``), and writes them,
    ``(0, -1)`` padded, as tagged int64 entries into this rank's candidate block
    of row slot ``i`` in every rank's merge buffer (``push_mc``: its multicast
    address; ``slot`` entries per row slot, ``counters.shape[0]`` row slots per
    parity; see ``jit/csrc/dsa/dcp_topk_merge.cuh``). ``counters``: [max_rows]
    int64 merge calls per row slot; the merge advances them. ``sampled``,
    ``sampled_min_len`` and ``fallback_rows``: as ``sampled``, ``sampled_min_len`` and
    ``overflow_rows`` of :func:`topk_transform_candidates_v2`, and ``lpt_row_map`` and
    ``lpt_trace`` (bench only) as there. ``owner_peers`` (owner mode, ``cluster_size`` 0): [world]
    int64, each rank's merge buffer: row ``i`` goes only to rank ``i % world``, and this rank's
    block of every row is also kept in its own buffer (``dcp_topk_merge_pushed`` ``owner_mc``).
    """
    # late_trigger (SGLANG_K31_DCP_PUSH_SAMPLED_LATE_TRIGGER): the sampled rows trigger the merge launch once their
    # selection is done, as the exact rows do; outputs unchanged (PDL trigger placement only)
    # half_block (SGLANG_K31_DCP_PUSH_HALF_BLOCK): the 512-thread module, two CTAs an SM (no cluster launch); same outputs.
    # _tie_mutant: the pw1 unit's planted tie-order bug (with half_block); never in serving.
    # select_rr (SGLANG_K31_DCP_PUSH_SELECT_RR, wattn sel3): the row-resident sampled select module; same outputs. _rr_mutant: the sel3
    # unit's planted bug (with select_rr); never in serving.
    # select_fine (SGLANG_K31_DCP_PUSH_SELECT_FINE, wattn sel4): the linear-bin select half in whichever module runs; same selected
    # sets. _fine_mutant: the sel4 unit's planted bug (with select_fine); never in serving.
    # tie_skip (SGLANG_K31_DCP_SEL_SQUEEZE bit 1, wattn M4p): the exact tie select skips the rounds whose digit every tie shares;
    # same selected sets. tie_skip 2: the M4 unit's planted bug; never in serving.
    if collect_mask4 and not half_block:  # S2': the 512-thread module only
        raise ValueError("collect_mask4 needs half_block")
    _f = (2 if _fine_mutant else 1) if select_fine else 0
    if fine_clip:  # S4a CLIP (wattn WATTNR172.23): 1 = select_fine's loops stop at the last round that holds a candidate; 2 = the S4a
        # unit's planted bug only. Acts on the linear-bin select half only.
        if not select_fine or _fine_mutant or int(fine_clip) not in (1, 2):
            raise ValueError("fine_clip needs select_fine (without _fine_mutant) and a value of 1 or 2")
        _f = 2 + int(fine_clip)
    # vl1: BF16 scores (K31_IDXK4_VARLEN's logits) take the _s16 module of the same form; FP32 keeps the served module
    _s = (1 + int(_s16_mutant)) if scores.dtype == torch.bfloat16 else 0
    _n = int(nsf) if _f else 0  # NSF acts on the linear-bin select only; calls without it keep their module
    _q4 = 1 if sample_q4 else 0
    if _s16_mutant and not _s:
        raise ValueError("_s16_mutant needs BF16 scores")
    mod = (
        _jit_topk_v2_push_module(bool(late_trigger), True, bool(_tie_mutant), 0, _f, _s, int(tie_skip), int(collect_mask4), _n, _q4)
        if half_block
        else _jit_topk_v2_push_module(bool(late_trigger), False, False, 2 if _rr_mutant else 1, _f, _s, int(tie_skip), 0, _n, _q4)
        if select_rr
        else _jit_topk_v2_push_module(bool(late_trigger), False, False, 0, _f, _s, int(tie_skip), 0, _n, _q4)
    )
    mod.topk_transform_candidates_dcp_push(
        scores,
        seq_lens,
        push_mc,
        counters,
        world,
        rank,
        cand_k,
        slot,
        int(cluster_size),
        int(cluster_floor),
        bool(sampled),
        int(sampled_min_len),
        fallback_rows,
        lpt_row_map,
        lpt_trace,
        owner_peers,
    )


def topk_lpt_row_map(seq_lens: torch.Tensor, row_map: torch.Tensor) -> None:
    """The LPT row map of a decode step (int32 [>= 1 + rows]): ``row_map[0]`` = rows and
    ``row_map[1 + r]`` = the r-th longest of the ``seq_lens`` rows (ties by row index; rows <=
    1024), one block, for the ``lpt_row_map`` argument of the sampled DCP candidates launches of
    the step. They read it after their PDL wait, so it may be launched any time before them on the
    stream, and a launch whose row count differs from ``row_map[0]`` keeps its own order."""
    _jit_topk_v2_push_module().topk_lpt_row_map(seq_lens, row_map)


def candidates_cluster_max_rows() -> int:
    """The most rows ``candidates_cluster_size`` gives a cluster launch (0: none). It follows this
    GPU's GPCs, so two GPUs of one SKU can differ."""
    if is_hip_runtime() or get_jit_cuda_arch().major not in (9, 10):
        return 0
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    rows = 0
    for size in (4, 2):
        try:
            rows = max(rows, get_max_active_clusters(size, occupancy=1))
        except NoSchedulableClustersError:
            continue
    return rows


def candidates_cluster_size(rows: int) -> int:
    if rows <= 0 or is_hip_runtime() or get_jit_cuda_arch().major not in (9, 10):
        return 0
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    for size in (4, 2):
        try:
            if rows <= get_max_active_clusters(size, occupancy=1):
                return size
        except NoSchedulableClustersError:
            continue
    return 0


def topk_transform_paged_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: Optional[torch.Tensor],
    out_page_indices: torch.Tensor,
    page_size: int,
    metadata: torch.Tensor,
    out_raw_indices: Optional[torch.Tensor] = None,
    *,
    stable_ties: bool = False,
) -> None:
    """Fused top-k + optional page-table transform (DeepSeek-V4 top-k v2 kernel).

    Output mode is chosen from ``page_tables`` and ``out_raw_indices`` and
    resolved to a device-side template parameter, so an unused page-table gather
    is compiled out rather than skipped at runtime:

    * ``page_tables=None`` -- ``out_page_indices`` receives the raw selected
      indices and no page table is read.
    * ``page_tables`` given -- ``out_page_indices`` receives the page-table
      transform of them.
    * Both outputs given -- ``out_page_indices`` receives the page-table
      transform and ``out_raw_indices`` receives the selected raw indices.

    For the packed (DSA extend prefill) layout see
    :func:`topk_transform_packed_v2`.

    NOTE: every entry of `seq_lens` must be NON-NEGATIVE, and `metadata` must
    come from :func:`plan_topk_v2` over the same `seq_lens` values.
    A length of 0 is the valid way to express "no tokens": the row takes the
    trivial path and the output is guaranteed to be all -1.

    Among scores equal to the k-th largest, which fill the last slots is
    arbitrary, unless ``stable_ties``: then the smallest indices do (the merge
    of the DSA decode context-parallel top-k relies on it). The same holds for
    the candidates and packed entry points.
    """
    if is_xpu():
        if out_raw_indices is not None:
            topk_transform_paged(
                scores,
                seq_lens,
                page_tables,
                out_page_indices,
                page_size,
                out_raw_indices,
            )
            return
        torch.ops.sgl_kernel.topk_transform_paged(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            metadata,
        )
        return
    module = _topk_v2_module(stable_ties)
    module.topk_transform_paged(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        metadata,
        out_raw_indices,
    )


def topk_transform_kpool_v2(
    scores: torch.Tensor,
    pool_lens: torch.Tensor,
    out: torch.Tensor,
    pool_size: int,
    metadata: torch.Tensor,
    *,
    token_seq_lens: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    page_size: int = 1,
    out_offsets: Optional[torch.Tensor] = None,
) -> None:
    """GLM k-pool top-k over per-pool scores, fused with pool expansion, the
    ``token_seq_lens % pool_size`` tail and the page-table or offset transform.

    ``metadata`` is :func:`plan_topk_v2` over ``pool_lens``. The kernel reads it
    before its PDL wait, so plan before launching the kernel that writes ``scores``.
    """
    _jit_topk_v2_module().topk_transform_kpool(
        scores,
        pool_lens,
        token_seq_lens,
        page_table,
        out_offsets,
        out,
        page_size,
        pool_size,
        metadata,
    )


def topk_transform_kpool_ragged_v2(
    scores: torch.Tensor,
    pool_lens: torch.Tensor,
    out: torch.Tensor,
    pool_size: int,
    *,
    row_starts: Optional[torch.Tensor] = None,
    token_seq_lens: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    page_table_row_index: Optional[torch.Tensor] = None,
    page_size: int = 1,
    out_offsets: Optional[torch.Tensor] = None,
) -> None:
    """Ragged (prefill) :func:`topk_transform_kpool_v2`: row ``i`` selects among
    ``scores[i, ks : ks + pool_lens[i]]`` (``ks = row_starts[i]``, 0 when omitted);
    no plan is needed.

    NOTE: ``scores`` is written in place, as in :func:`topk_transform_ragged_v2`.
    """
    _jit_topk_v2_module().topk_transform_kpool_ragged(
        scores,
        pool_lens,
        row_starts,
        token_seq_lens,
        page_table,
        page_table_row_index,
        out_offsets,
        out,
        page_size,
        pool_size,
    )


def topk_transform_packed_v2(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    *,
    row_starts: torch.Tensor,
    row_to_batch: Optional[torch.Tensor] = None,
    stable_ties: bool = False,
) -> None:
    """Packed (DSA extend prefill) fused top-k + page-table transform.

    Row ``i`` selects the top-k of ``scores[i, ks : ks + seq_lens[i]]``
    (``ks = row_starts[i]``) and writes the page-table transform of the selected
    row-local positions into ``out_page_indices``, ``-1`` padded. Prefill expands
    one request into many query-token rows, so ``row_to_batch[i]`` (optional,
    ``(rows,)`` int32) names the ``page_tables`` row of the request row ``i``
    belongs to; omitting it indexes the table by score row. ``row_to_batch`` is
    not range-checked.

    This is :func:`topk_transform_ragged_v2` with a page-table output instead of
    an additive offset. Like ragged, it dispatches the implementation per row at
    runtime, so it needs no plan and no :func:`plan_topk_v2` metadata.

    NOTE: ``scores`` is MODIFIED IN PLACE -- the <= 3 columns ahead of each row's
    window that the 16-byte-aligned read base pulls in are masked out. They are
    invalid for that row and the buffer must have no other consumer, so do not
    pass a view with overlapping rows.
    ``seq_lens`` entries must be NON-NEGATIVE, as for the paged entry point.
    """
    module = _topk_v2_module(stable_ties)
    module.topk_transform_packed(
        scores,
        seq_lens,
        row_starts,
        page_tables,
        out_page_indices,
        page_size,
        row_to_batch,
    )


def topk_transform_sparse(
    logits: torch.Tensor,
    valid_lens: torch.Tensor,
    blocks: torch.Tensor,
    out_indices: torch.Tensor,
) -> None:
    """Top-``k`` (``k = out_indices.shape[1]``) of each row of the bf16 sparse
    ``logits`` within its first ``valid_lens[b]`` columns, ``-1`` padded, unordered;
    column ``j`` is written as ``blocks[b, j // 8] * 8 + j % 8``: pool slots for the
    published blocks as pool slots / 8, compressed positions for logical ids."""
    topk_transform_bf16_small(
        logits, valid_lens, blocks, out_indices, CANDIDATE_BLOCK_SIZE
    )
