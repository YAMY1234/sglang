# SPDX-License-Identifier: Apache-2.0
"""ReplaySSM speculative-decode state commit for KDA (Kimi Delta Attention).

KDA keeps its own recurrent verify kernel for the per-step OUTPUT (unchanged),
so — unlike the GDN spec kernel (gdn_replayssm_spec_decode.py) — this module does
NOT reconstruct the verify output. It only replaces the per-draft-token full-SSM
snapshot cache (``intermediate_ssm``, ``max_running×(γ+1)×[HV,V,K]``, the memory
hog that collapses dspark concurrency) with a small per-request input window +
an exact-fold on commit.

Scheme (fold-every-commit, no circular ring / periodic flush):
  * during verify, the KDA backend stores the draft window's raw inputs
    (raw v, raw pre-norm k, per-K log-decay gate ``gk`` (fp32), beta (fp32)) into
    the per-slot ring at positions ``0..spec_len``;
  * on commit, :func:`commit_kda_replayssm_spec` replays the *accepted* prefix
    ``0..accept_len`` from the persistent checkpoint ``h0`` into ``h0`` in place —
    ``h0`` is always the current committed state, so the next verify reads it
    directly as its initial state (no lag, no chunked reconstruction).

The exact-fold is a BITWISE CLONE of ``fused_recurrent_gated_delta_rule_fwd_kernel``'s
``IS_KDA`` branch (fused_recurrent.py): same full-K fp32 rows with num_warps=1, so
each V column's K reduction matches; BV only partitions independent V columns
across programs and need not match the recurrent kernel's. Same division-form L2
norm (eps inside sqrt), same per-K gate decay ``h *= exp(gk)``, same
decay -> delta -> rank-1 op order. Given identical inputs the folded checkpoint
is bit-identical to the recurrent baseline's committed state (the delta-rule
recurrence is contractive, so no length-dependent error). Do NOT reorder into
tl.dot / reciprocal-multiply; keep num_warps=1 so the reduction trees match.

Linear chain only (dspark γ chain, topk<=1).
"""

from __future__ import annotations

import functools
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Measured on GB300 (K=V=128); any BV keeps the fold bit-identical, re-tune freely.
KDA_FOLD_BLOCK_V = 8

# SGLANG_OPT_KDA_REPLAYSSM_FAST_FOLD: value rows per work item of the CUDA row
# fold (128 = a whole head), its cp.async pipeline depth, the tokens a stage
# holds (longer accepted windows restage the rest in place) and the CTA width.
# Measured on VR200 (69 layers x 12 heads, 198 requests): 128/2/8/256 is fastest.
KDA_FAST_FOLD_ROWS = 128
KDA_FAST_FOLD_STAGES = 2
KDA_FAST_FOLD_MAX_TOK = 8
KDA_FAST_FOLD_THREADS = 256

_LOGGED: set = set()


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def _fast_fold_eligible(
    checkpoint_state: torch.Tensor,
    rawv_cache: torch.Tensor,
    rawk_cache: torch.Tensor,
    gk_cache: torch.Tensor,
    beta_cache: torch.Tensor,
) -> bool:
    from sglang.srt.environ import envs

    if not envs.SGLANG_OPT_KDA_REPLAYSSM_FAST_FOLD.get():
        return False
    if not checkpoint_state.is_cuda or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability(checkpoint_state.device)[0] < 10:
        return False  # packed f32x2 PTX
    num_layers, num_slots, HV, V, K = checkpoint_state.shape
    L = rawv_cache.shape[-2]
    ok = (
        V == 128
        and K == 128
        and checkpoint_state.dtype == torch.float32
        and rawv_cache.dtype == torch.bfloat16
        and rawk_cache.dtype == torch.bfloat16
        and gk_cache.dtype == torch.float32
        and beta_cache.dtype == torch.float32
        and checkpoint_state.stride()[2:] == (V * K, K, 1)
        and rawv_cache.stride()[2:] == (L * V, V, 1)
        and rawk_cache.stride()[2:] == (L * K, K, 1)
        and gk_cache.stride()[2:] == (L * K, K, 1)
        and beta_cache.stride()[2:] == (L, 1)
        and L % 4 == 0
        and all(
            t.data_ptr() % 16 == 0 and all(s % 4 == 0 for s in t.stride()[:2])
            for t in (checkpoint_state, rawv_cache, rawk_cache, gk_cache, beta_cache)
        )
    )
    if not ok:
        _log_once(
            "fast_fold_ineligible",
            "KDA ReplaySSM fast fold requested but the pool layout does not fit "
            "(state %s %s, rawv %s); keeping the Triton fold",
            tuple(checkpoint_state.shape),
            checkpoint_state.dtype,
            rawv_cache.dtype,
        )
    return ok


@functools.lru_cache(maxsize=None)
def _jit_fast_fold(
    rows: int, stages: int, max_tok: int, threads: int, has_track: bool,
    has_dst: bool = False, has_ring: bool = False, dst_is_map: bool = False,
):
    from sglang.kernels.jit.utils import load_jit

    cls = (
        f"sglang::kda_fold::KdaReplayFold<{rows}, {stages}, {max_tok}, {threads}, "
        f"{str(has_track).lower()}, {str(has_dst).lower()}, {str(has_ring).lower()}, "
        f"{str(dst_is_map).lower()}>"
    )
    return load_jit(
        "kda_replayssm_fold",
        str(rows),
        str(stages),
        str(max_tok),
        str(threads),
        str(int(has_track)),
        str(int(has_dst)),
        str(int(has_ring)),
        str(int(dst_is_map)),
        cuda_files=["mamba/kda_replayssm_fold.cuh"],
        cuda_wrappers=[("run", f"{cls}::run")],
    )


def _commit_fast_fold(
    checkpoint_state: torch.Tensor,
    rawv_cache: torch.Tensor,
    rawk_cache: torch.Tensor,
    gk_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    mamba_track_indices: torch.Tensor | None,
    mamba_steps_to_track: torch.Tensor | None,
    null_block_id: int,
    dst_state_indices: torch.Tensor | None = None,
    ring_state_indices: torch.Tensor | None = None,
    dst_state_map: torch.Tensor | None = None,
) -> None:
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    device_index = checkpoint_state.device.index
    module = _jit_fast_fold(
        KDA_FAST_FOLD_ROWS,
        KDA_FAST_FOLD_STAGES,
        KDA_FAST_FOLD_MAX_TOK,
        KDA_FAST_FOLD_THREADS,
        has_track,
        dst_state_indices is not None or dst_state_map is not None,
        ring_state_indices is not None,
        dst_state_map is not None,
    )
    _log_once(
        "fast_fold",
        "KDA ReplaySSM commit: CUDA row fold (SGLANG_OPT_KDA_REPLAYSSM_FAST_FOLD, "
        "%d rows x %d stages x %d threads, %d layers x %d heads, track=%s)",
        KDA_FAST_FOLD_ROWS,
        KDA_FAST_FOLD_STAGES,
        KDA_FAST_FOLD_THREADS,
        checkpoint_state.shape[0],
        checkpoint_state.shape[2],
        has_track,
    )
    module.run(
        checkpoint_state,
        rawv_cache,
        rawk_cache,
        gk_cache,
        beta_cache,
        ssm_state_indices,
        (dst_state_map if dst_state_map is not None else dst_state_indices)
        if dst_state_map is not None or dst_state_indices is not None
        else ssm_state_indices,
        ring_state_indices if ring_state_indices is not None else ssm_state_indices,
        accept_lens,
        mamba_track_indices if has_track else ssm_state_indices,
        mamba_steps_to_track if has_track else accept_lens,
        int(null_block_id),
        0,  # grid: every resident CTA
        torch.cuda.current_stream(device_index).cuda_stream,
    )


@triton.jit
def kda_replayssm_exact_fold_kernel(
    h0,  # [num_slots, HV, V, K] fp32 checkpoint (folded in place)
    rawv_cache,  # [num_slots, HV, L, V]  raw v
    rawk_cache,  # [num_slots, H,  L, K]  raw pre-norm k
    gk_cache,  # [num_slots, HV, L, K]  fp32 per-K log-decay gate
    beta_cache,  # [num_slots, HV, L]     fp32 beta
    ssm_state_indices,  # [B] int  physical slot per request
    accept_lens,  # [B] int  committed prefix length per request
    mamba_track_indices,  # [B] int  extra_buffer track slot (or NULL) per request
    mamba_steps_to_track,  # [B] int  crossing step (or -1) per request
    stride_state_slot: tl.constexpr,
    stride_rawv_slot: tl.constexpr,
    stride_rawk_slot: tl.constexpr,
    stride_gk_slot: tl.constexpr,
    stride_beta_slot: tl.constexpr,
    stride_state_layer: tl.constexpr,
    stride_rawv_layer: tl.constexpr,
    stride_rawk_layer: tl.constexpr,
    stride_gk_layer: tl.constexpr,
    stride_beta_layer: tl.constexpr,
    stride_indices: tl.constexpr,
    stride_accept: tl.constexpr,
    stride_track: tl.constexpr,
    stride_steps: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    dst_state_indices=None,
    stride_dst_indices: tl.constexpr = 0,
    HAS_DST: tl.constexpr = False,
    ring_state_indices=None,
    stride_ring_indices: tl.constexpr = 0,
    HAS_RING: tl.constexpr = False,
    dst_state_map=None,
    DST_IS_MAP: tl.constexpr = False,
):
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    # program_id(2) packs (layer, v-head): layer-major so a single launch folds
    # all KDA layers. num_layers=1 launches (per-layer entry) keep i_layer == 0.
    i_hvl = tl.program_id(2)
    # int64: layer stride * i_layer overflows int32 at K3 scale (69 layers x
    # ~34M-element per-layer stride > 2^31).
    i_layer = (i_hvl // HV).to(tl.int64)
    i_hv = i_hvl % HV
    i_h = i_hv // (HV // H)
    # Shift the layer-indexed bases once; every pointer below is layer-relative.
    h0 = h0 + i_layer * stride_state_layer
    rawv_cache = rawv_cache + i_layer * stride_rawv_layer
    rawk_cache = rawk_cache + i_layer * stride_rawk_layer
    gk_cache = gk_cache + i_layer * stride_gk_layer
    beta_cache = beta_cache + i_layer * stride_beta_layer

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
    if state_idx <= NULL_BLOCK_ID:
        return
    n_commit = tl.load(accept_lens + i_n * stride_accept).to(tl.int32)
    if n_commit <= 0:
        return

    # extra_buffer: snapshot the interval-crossing state into the track ping-pong
    # slot on the step it crosses (mask-gated: -1 track step / NULL slot = skip).
    if HAS_TRACK:
        track_idx = tl.load(mamba_track_indices + i_n * stride_track).to(tl.int64)
        track_step = tl.load(mamba_steps_to_track + i_n * stride_steps).to(tl.int32)
    else:
        track_idx = NULL_BLOCK_ID
        track_step = -1

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    # [BK, BV] tile: K rows / V cols, matching the recurrent baseline's memory
    # offset (v * K + k, K contiguous).
    p_h0 = (
        h0
        + state_idx * stride_state_slot
        + i_hv * V * K
        + o_v[None, :] * K
        + o_k[:, None]
    )
    b_h = tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)

    ring_idx = state_idx
    if HAS_RING:
        ring_idx = tl.load(ring_state_indices + i_n * stride_ring_indices).to(tl.int64)
        if ring_idx < 0:
            return
    dst_idx = state_idx
    if DST_IS_MAP:
        dst_idx = tl.load(dst_state_map + ring_idx).to(tl.int64)
    elif HAS_DST:
        dst_idx = tl.load(dst_state_indices + i_n * stride_dst_indices).to(tl.int64)
    if (DST_IS_MAP or HAS_DST) and dst_idx <= NULL_BLOCK_ID:
        return
    p_k = rawk_cache + ring_idx * stride_rawk_slot + i_h * MAX_CACHE_LEN * K + o_k
    p_v = rawv_cache + ring_idx * stride_rawv_slot + i_hv * MAX_CACHE_LEN * V + o_v
    p_g = gk_cache + ring_idx * stride_gk_slot + i_hv * MAX_CACHE_LEN * K + o_k
    p_b = beta_cache + ring_idx * stride_beta_slot + i_hv * MAX_CACHE_LEN
    nxt_k = tl.load(p_k, mask=mask_k, other=0.0)
    nxt_v = tl.load(p_v, mask=mask_v, other=0.0)
    nxt_g = tl.load(p_g, mask=mask_k, other=0.0)
    nxt_b = tl.load(p_b)
    for t in range(0, n_commit):
        b_k = nxt_k.to(tl.float32)
        b_v = nxt_v.to(tl.float32)
        b_gk = nxt_g.to(tl.float32)
        b_beta = nxt_b.to(tl.float32)
        has_next = t + 1 < n_commit
        nxt_k = tl.load(p_k + (t + 1) * K, mask=mask_k & has_next, other=0.0)
        nxt_v = tl.load(p_v + (t + 1) * V, mask=mask_v & has_next, other=0.0)
        nxt_g = tl.load(p_g + (t + 1) * K, mask=mask_k & has_next, other=0.0)
        nxt_b = tl.load(p_b + (t + 1), mask=has_next, other=0.0)

        # --- verbatim recurrent update, IS_KDA branch (see module docstring) ---
        if USE_QK_L2NORM_IN_KERNEL:
            b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
        b_h *= tl.exp(b_gk[:, None])  # per-K gate decay, broadcast over V
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]

        # Interval-crossing snapshot -> track slot (state AFTER step `track_step`).
        if HAS_TRACK:
            if (t == track_step) and (track_idx > NULL_BLOCK_ID):
                tl.store(
                    h0
                    + track_idx * stride_state_slot
                    + i_hv * V * K
                    + o_v[None, :] * K
                    + o_k[:, None],
                    b_h.to(h0.dtype.element_ty),
                    mask=mask_h,
                )

    if HAS_DST or DST_IS_MAP:
        p_h0 += (dst_idx - state_idx) * stride_state_slot
    tl.store(p_h0, b_h.to(p_h0.dtype.element_ty), mask=mask_h)


def commit_kda_replayssm_spec(
    checkpoint_state: torch.Tensor,  # [num_slots, HV, V, K] fp32, folded in place
    rawv_cache: torch.Tensor,  # [num_slots, HV, L, V]
    rawk_cache: torch.Tensor,  # [num_slots, H,  L, K]
    gk_cache: torch.Tensor,  # [num_slots, HV, L, K] fp32
    beta_cache: torch.Tensor,  # [num_slots, HV, L]    fp32
    ssm_state_indices: torch.Tensor,  # [B] int
    accept_lens: torch.Tensor,  # [B] int  (incl. the bonus token)
    max_cache_len: int,
    num_k_heads: int,
    mamba_track_indices: torch.Tensor | None = None,  # [B] extra_buffer track slot
    mamba_steps_to_track: torch.Tensor | None = None,  # [B] crossing step (or -1)
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    dst_state_indices: torch.Tensor | None = None,
    ring_state_indices: torch.Tensor | None = None,
    dst_state_map: torch.Tensor | None = None,
) -> None:
    """Replay each request's accepted window into its fp32 checkpoint in place.

    Full-K rows with num_warps=1 keep each V column's K reduction identical to the
    recurrent kernel, so the folded checkpoint is bit-identical to the recurrent
    baseline's committed state for any BV. With extra_buffer (mamba_track_indices
    given) the same replay snapshots the interval-crossing state into the track
    slot in one pass, so no separate track scatter / force-flush is needed.
    """
    num_slots, HV, V, K = checkpoint_state.shape
    B = ssm_state_indices.shape[0]
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), KDA_FOLD_BLOCK_V)
    grid = (triton.cdiv(V, BV), B, HV)
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    if has_track:
        track_idx_t = mamba_track_indices
        steps_t = mamba_steps_to_track
        stride_track = track_idx_t.stride(0)
        stride_steps = steps_t.stride(0)
    else:
        track_idx_t = ssm_state_indices  # unused (HAS_TRACK False); pass a valid ptr
        steps_t = accept_lens
        stride_track = 0
        stride_steps = 0
    kda_replayssm_exact_fold_kernel[grid](
        checkpoint_state,
        rawv_cache,
        rawk_cache,
        gk_cache,
        beta_cache,
        ssm_state_indices,
        accept_lens,
        track_idx_t,
        steps_t,
        checkpoint_state.stride(0),
        rawv_cache.stride(0),
        rawk_cache.stride(0),
        gk_cache.stride(0),
        beta_cache.stride(0),
        0,  # stride_*_layer unused: single-layer entry, i_layer == 0
        0,
        0,
        0,
        0,
        ssm_state_indices.stride(0),
        accept_lens.stride(0),
        stride_track,
        stride_steps,
        H=num_k_heads,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        MAX_CACHE_LEN=max_cache_len,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        NULL_BLOCK_ID=null_block_id,
        HAS_TRACK=has_track,
        dst_state_indices=dst_state_indices,
        stride_dst_indices=(dst_state_indices.stride(0) if dst_state_indices is not None else 0),
        HAS_DST=dst_state_indices is not None,
        ring_state_indices=ring_state_indices,
        stride_ring_indices=(ring_state_indices.stride(0) if ring_state_indices is not None else 0),
        HAS_RING=ring_state_indices is not None,
        dst_state_map=dst_state_map,
        DST_IS_MAP=dst_state_map is not None,
        num_warps=1,
        num_stages=3,
    )


# K31HT_KDA_FOLD=f6 (wkda port (A), default off; read once at import; decode, with SGLANG_OPT_KDA_PENDING_FOLD=0): the all-layer
# commit fold below runs the F6 CUDA fold (k31ht_kda_fold_f6.py / .cu next to this file), bit-identical to this file's Triton fold
# and to the FAST_FOLD row fold. It engages at ring length 8 (the ring bounds the accepted window to F6's 8 tokens); any other
# ring, an unsupported layout or a first call under CUDA graph capture runs the served fold (F6 logs the reason once).
import os as _k31ht_fold_os

_K31HT_FOLD_F6 = _k31ht_fold_os.environ.get("K31HT_KDA_FOLD", "0").strip() == "f6"
_K31HT_FOLD_FORM = "f6"  # the F6 form the word runs (the unit's must-fail plant swaps in another form)


def _k31ht_fold_f6(
    st, rv, rk, gk, be, idx, acc, ring_len, num_k_heads, tidx, tstep, l2norm, null_id,
    dst_state_indices=None, ring_state_indices=None, dst_state_map=None,
) -> bool:
    """Launch the F6 fold on the current stream and return True; False = the caller runs its own fold."""
    if ring_len != 8:
        _log_once(
            "k31ht_fold_ring",
            "KDA fold F6 declined (served fold runs): ring length %d (the F6 hook runs ring 8)",
            ring_len,
        )
        return False
    from sglang.kernels.ops.attention.linear.k31ht_kda_fold_f6 import try_fold_f6

    return try_fold_f6(
        _K31HT_FOLD_FORM, st, rv, rk, gk, be, idx, acc, ring_len, num_k_heads,
        tidx, tstep, l2norm, null_id, ring_state_indices, 16, dst_state_indices,
        dst_state_map,
    )


def commit_kda_replayssm_spec_all_layers(
    checkpoint_state: torch.Tensor,  # [num_layers, num_slots, HV, V, K] fp32, in place
    rawv_cache: torch.Tensor,  # [num_layers, num_slots, HV, L, V]
    rawk_cache: torch.Tensor,  # [num_layers, num_slots, H,  L, K]
    gk_cache: torch.Tensor,  # [num_layers, num_slots, HV, L, K] fp32
    beta_cache: torch.Tensor,  # [num_layers, num_slots, HV, L]    fp32
    ssm_state_indices: torch.Tensor,  # [B] int   (shared across layers)
    accept_lens: torch.Tensor,  # [B] int
    max_cache_len: int,
    num_k_heads: int,
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    dst_state_indices: torch.Tensor | None = None,
    ring_state_indices: torch.Tensor | None = None,
    dst_state_map: torch.Tensor | None = None,
) -> None:
    """Fold every layer's accepted window in a single launch.

    Replaces the per-layer Python loop over commit_kda_replayssm_spec (one launch
    per KDA layer -> ~69 tiny eager launches at bs=1, dispatch-bound). The layer
    is packed into the head grid axis (program_id(2) = layer * HV + head), so the
    result is bit-identical to the loop -- each (layer, head, v-tile) block runs
    the same per-slot recurrent replay. ssm_state_indices / accept_lens / track
    are per-request and shared across layers.
    """
    if _K31HT_FOLD_F6 and _k31ht_fold_f6(
        checkpoint_state,
        rawv_cache,
        rawk_cache,
        gk_cache,
        beta_cache,
        ssm_state_indices,
        accept_lens,
        max_cache_len,
        num_k_heads,
        mamba_track_indices,
        mamba_steps_to_track,
        use_qk_l2norm_in_kernel,
        null_block_id,
        dst_state_indices,
        ring_state_indices,
        dst_state_map,
    ):
        return
    if use_qk_l2norm_in_kernel and _fast_fold_eligible(
        checkpoint_state, rawv_cache, rawk_cache, gk_cache, beta_cache
    ):
        _commit_fast_fold(
            checkpoint_state,
            rawv_cache,
            rawk_cache,
            gk_cache,
            beta_cache,
            ssm_state_indices,
            accept_lens,
            mamba_track_indices,
            mamba_steps_to_track,
            null_block_id,
            dst_state_indices,
            ring_state_indices,
            dst_state_map,
        )
        return
    num_layers, num_slots, HV, V, K = checkpoint_state.shape
    B = ssm_state_indices.shape[0]
    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), KDA_FOLD_BLOCK_V)
    grid = (triton.cdiv(V, BV), B, HV * num_layers)
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    if has_track:
        track_idx_t = mamba_track_indices
        steps_t = mamba_steps_to_track
        stride_track = track_idx_t.stride(0)
        stride_steps = steps_t.stride(0)
    else:
        track_idx_t = ssm_state_indices  # unused (HAS_TRACK False); valid ptr
        steps_t = accept_lens
        stride_track = 0
        stride_steps = 0
    kda_replayssm_exact_fold_kernel[grid](
        checkpoint_state,
        rawv_cache,
        rawk_cache,
        gk_cache,
        beta_cache,
        ssm_state_indices,
        accept_lens,
        track_idx_t,
        steps_t,
        checkpoint_state.stride(1),
        rawv_cache.stride(1),
        rawk_cache.stride(1),
        gk_cache.stride(1),
        beta_cache.stride(1),
        checkpoint_state.stride(0),
        rawv_cache.stride(0),
        rawk_cache.stride(0),
        gk_cache.stride(0),
        beta_cache.stride(0),
        ssm_state_indices.stride(0),
        accept_lens.stride(0),
        stride_track,
        stride_steps,
        H=num_k_heads,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        MAX_CACHE_LEN=max_cache_len,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        NULL_BLOCK_ID=null_block_id,
        HAS_TRACK=has_track,
        dst_state_indices=dst_state_indices,
        stride_dst_indices=(dst_state_indices.stride(0) if dst_state_indices is not None else 0),
        HAS_DST=dst_state_indices is not None,
        ring_state_indices=ring_state_indices,
        stride_ring_indices=(ring_state_indices.stride(0) if ring_state_indices is not None else 0),
        HAS_RING=ring_state_indices is not None,
        dst_state_map=dst_state_map,
        DST_IS_MAP=dst_state_map is not None,
        num_warps=1,
        num_stages=3,
    )


# K31HT_CONV_C4 (default off; read once at import): the conv accept-rollback in commit_kda_replayssm_after_verify runs one CUDA copy
# kernel a (request, layer) (kernels/ops/mamba/k31ht_conv_c4.py / .cu), bit-identical to fused_conv_window_scatter_with_mask; every
# call it cannot take (another entry size, layout or device, a first call under CUDA graph capture) runs that function.
import os as _k31ht_c4_os

_K31HT_CONV_C4 = _k31ht_c4_os.environ.get("K31HT_CONV_C4", "0").strip() == "1"


def _k31ht_conv_c4_wrap(fn):
    from sglang.kernels.ops.mamba.k31ht_conv_c4 import wrap

    return wrap(fn)


def commit_kda_replayssm_after_verify(
    *,
    spec_state,  # MambaPool.SpeculativeState (all layers)
    state_batch_indices: torch.Tensor,  # [B] per-req mamba slot
    accept_lens: torch.Tensor,  # [B] int, incl. the bonus token
    last_correct_step_indices: torch.Tensor,  # [B] conv rollback target step
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    src_indices_raw: torch.Tensor | None = None,
    null_block_id: int = -1,
    pending: torch.Tensor | None = None,
    dst_state_batch_indices: torch.Tensor | None = None,
    ring_state_batch_indices: torch.Tensor | None = None,
    dst_state_map: torch.Tensor | None = None,
    commit_read_map: torch.Tensor | None = None,
) -> None:
    """Fold each layer's accepted window into `temporal` and roll back conv.

    With ``pending`` (SGLANG_OPT_KDA_PENDING_FOLD) the accepted counts are recorded
    per slot instead and the next verify folds them; a batch with track indices
    still folds at once (the track snapshot needs the folded state).

    Single commit entry point shared by the generic spec_utils commit and the
    dspark/dflash direct `update_mamba_state_after_mtp_verify` path. The SSM state
    lives in the per-slot ring (written during verify); the fold replays the
    accepted prefix into the fp32 checkpoint, so `temporal` stays current. Conv
    still needs its usual accept-rollback.

    ``dst_state_batch_indices`` preserves the source checkpoint and writes the
    existing fold/scatter traffic into another persistent slot. The caller must
    keep source slots read-only during verify and transfer ownership after commit.
    """
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_conv_window_scatter_with_mask,
    )

    if _K31HT_CONV_C4:
        fused_conv_window_scatter_with_mask = _k31ht_conv_c4_wrap(
            fused_conv_window_scatter_with_mask
        )

    if pending is not None and (
        dst_state_batch_indices is not None or dst_state_map is not None
    ):
        raise ValueError("KDA pending fold does not support separate state destinations")
    if dst_state_map is not None and dst_state_batch_indices is not None:
        raise ValueError("choose a state destination vector or map, not both")
    if commit_read_map is not None and dst_state_map is None and (
        dst_state_batch_indices is None or ring_state_batch_indices is None
    ):
        raise ValueError("commit_read_map requires a destination map or destination/logical vectors")
    dst_indices = (
        state_batch_indices
        if dst_state_batch_indices is None
        else dst_state_batch_indices
    )
    L = spec_state.replayssm_rawv.shape[-2]
    num_k_heads = spec_state.replayssm_rawk.shape[2]
    if pending is not None and mamba_track_indices is None:
        record_kda_pending(
            pending=pending, slots=state_batch_indices, accept_lens=accept_lens
        )
    else:
        commit_kda_replayssm_spec_all_layers(
            checkpoint_state=spec_state.temporal,
            rawv_cache=spec_state.replayssm_rawv,
            rawk_cache=spec_state.replayssm_rawk,
            gk_cache=spec_state.replayssm_g,
            beta_cache=spec_state.replayssm_beta,
            ssm_state_indices=state_batch_indices,
            accept_lens=accept_lens,
            max_cache_len=L,
            num_k_heads=num_k_heads,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            null_block_id=null_block_id,
            dst_state_indices=dst_state_batch_indices,
            ring_state_indices=ring_state_batch_indices,
            dst_state_map=dst_state_map,
        )
        if pending is not None:
            reset_kda_pending(pending=pending, slots=state_batch_indices)
    # Conv rollback + track-slot conv snapshot, per conv group (fold already did
    # the ssm side via HAS_TRACK). Loop mirrors the recurrent commit's zip; track
    # scatter is mask-gated (step -1 => skip).
    for conv_states, interm_conv in zip(
        spec_state.conv, spec_state.intermediate_conv_window
    ):
        fused_conv_window_scatter_with_mask(
            conv_states,
            interm_conv,
            (ring_state_batch_indices if ring_state_batch_indices is not None else state_batch_indices)
            if dst_state_map is not None else dst_indices,
            last_correct_step_indices,
            src_indices_raw,
            dst_state_map=dst_state_map,
            commit_read_map=commit_read_map,
            logical_state_indices=(
                ring_state_batch_indices
                if commit_read_map is not None and dst_state_map is None else None
            ),
        )
        if mamba_track_indices is not None and mamba_steps_to_track is not None:
            fused_conv_window_scatter_with_mask(
                conv_states,
                interm_conv,
                mamba_track_indices,
                mamba_steps_to_track,
                src_indices_raw,
            )


def record_kda_pending(
    *, pending: torch.Tensor, slots: torch.Tensor, accept_lens: torch.Tensor
) -> None:
    """pending[slot] = accepted rows the next verify folds; null slots (< 0) land in
    the scratch entry pending[-1], which no verify reads."""
    rows = torch.where(slots >= 0, slots, pending.numel() - 1).to(torch.int64)
    pending.index_copy_(0, rows, accept_lens.to(torch.int32))


def reset_kda_pending(*, pending: torch.Tensor, slots: torch.Tensor) -> None:
    """Forget the pending rows of ``slots`` (e.g. a slot that changes owner)."""
    rows = torch.where(slots >= 0, slots, pending.numel() - 1).to(torch.int64)
    pending.index_fill_(0, rows.reshape(-1), 0)


def fold_kda_pending(*, spec_state, pending: torch.Tensor, slots: torch.Tensor) -> None:
    """Fold the pending rows of ``slots`` into ``temporal`` (the eager commit fold) and
    clear them, so a reader of those slots sees the committed state."""
    slots = slots.reshape(-1).to(torch.int64)
    commit_kda_replayssm_spec_all_layers(
        checkpoint_state=spec_state.temporal,
        rawv_cache=spec_state.replayssm_rawv,
        rawk_cache=spec_state.replayssm_rawk,
        gk_cache=spec_state.replayssm_g,
        beta_cache=spec_state.replayssm_beta,
        ssm_state_indices=slots,
        accept_lens=pending[torch.where(slots >= 0, slots, pending.numel() - 1)].to(
            torch.int64
        ),
        max_cache_len=spec_state.replayssm_rawv.shape[-2],
        num_k_heads=spec_state.replayssm_rawk.shape[2],
        null_block_id=-1,
    )
    reset_kda_pending(pending=pending, slots=slots)
