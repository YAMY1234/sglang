"""The Domino corrector's per-slot block steps in six to eight launches (CFUSE tier 1a).

``corrector_fused_slot`` runs every block of one rollout slot of
``sglang.srt.speculative.domino_corrector.TransformerCorrector.propose`` in six
launches instead of twelve (eight above ``CONFIG["b_max_bs"]`` requests, where
B's three served launches run instead): each norm, the GEMM that reads it and
the op that reads that GEMM become one Triton launch, and the three residual
GEMMs stay the served in-place ``addmm_``:

  A ``_qkv_hist_kernel``  self norm -> query / key / value -> history attention
                          (block 0 also builds the slot's streams)
    ``addmm_``            residual += attended @ self_out (served)
  B ``_cross_kernel``     cross norm -> cross query -> context attention
    ``addmm_``            residual += attended @ cross_out (served)
  C ``_mlp_kernel``       mlp norm -> gate / up -> silu(gate) * up
    ``addmm_``            residual += hidden @ down (served)

Precision is the served one: BF16 activations and weights, FP32 accumulation
and norm statistics, and a BF16 rounding wherever the served norm, GEMM or
attention output rounds. Summation orders inside A, B and C differ from the
served Triton / cuBLAS kernels, so results match the served path to the last
BF16 bit at most cells, not at all of them. The residual GEMMs are the served
calls on the same shapes.

Memory order: every buffer a kernel reads was written by an earlier launch,
except the history, where a program appends its own request's slot from
registers and reads only the slots before it. No kernel synchronizes through
memory.
"""

import torch
import triton
import triton.language as tl

# Arbitrary: any finite value below every real score keeps the running maximum finite.
_MASKED = tl.constexpr(-1e30)
# Stream rows per program: tl.dot needs at least 16.
ROWS = tl.constexpr(16)
_ROWS = 16
# Hidden columns per program of the MLP kernel.
_MLP_BN = 64
# Which steps run fused and their launch shapes; a step that is off runs the
# served kernels. Block 0's A (which also builds the streams) is always fused.
# B runs fused only up to b_max_bs requests. Chosen by whole-rollout CUDA-graph
# timing on VR200 at K5 (c1lat C1LAT114.2, gpool rhea 20261130-133922 cfg sweep):
# 8-warp A and B gave -37..-53 us a step at 16 / 48 requests, but the 8-warp B
# cost +2..+10 us at 96 (several waves), where served B is faster.
CONFIG = dict(a_rest=True, b=True, b_max_bs=48, c=True, a_warps=8, b_warps=8, c_bn=_MLP_BN, c_warps=4)


# Rollouts (slot-0 calls) this process ran fused; the first 64 and every
# 1000th print a K31_CFUSE_CALL line (path proof: under CUDA graphs a line
# comes from each capture, eager calls print too).
STATS = dict(rollouts=0)


def fuses_cross(bs: int) -> bool:
    """Whether B (cross norm + query + context attention) runs fused at ``bs`` requests."""
    return CONFIG["b"] and bs <= CONFIG["b_max_bs"]


@triton.jit
def _norm_rows(x, weight, eps, W: tl.constexpr):
    # rmsnorm_fp32's formula on [rows, W] FP32 rows, rounded once to BF16.
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / W + eps)
    return ((x * inv_rms[:, None]) * weight[None, :]).to(tl.bfloat16)


@triton.jit
def _qkv_hist_kernel(
    S,
    TOK,
    PREV,
    HQ,
    hq_stride,
    NORM,
    eps,
    WQKV,
    HIST,
    ATT,
    rows,
    slot,
    W: tl.constexpr,
    HEADS: tl.constexpr,
    HD: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    FIRST: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    r = tile * ROWS + tl.arange(0, ROWS)
    live = r < rows
    request = r // 2
    stream = r % 2
    col = tl.arange(0, W)
    if FIRST:
        # The slot's streams: the previous pick's token row, plus the draft
        # hidden's row on the hidden stream (1); head 0 stores them. No program
        # of this launch reads S.
        ids = tl.load(PREV + request, mask=live, other=0).to(tl.int64)
        base = tl.load(
            TOK + ids[:, None] * W + col[None, :], mask=live[:, None], other=0.0
        ).to(tl.float32)
        hq = tl.load(
            HQ + request.to(tl.int64)[:, None] * hq_stride + slot * W + col[None, :],
            mask=(live & (stream == 1))[:, None],
            other=0.0,
        ).to(tl.float32)
        x = (base + hq).to(tl.bfloat16)
        xt = (base + 0.0).to(tl.bfloat16)
        tl.store(
            S + r[:, None] * W + col[None, :],
            x,
            mask=live[:, None] & (head == 0),
        )
    else:
        x = tl.load(S + r[:, None] * W + col[None, :], mask=live[:, None], other=0.0)
        xt = tl.load(
            S + (request * 2)[:, None] * W + col[None, :],
            mask=live[:, None],
            other=0.0,
        )
    weight = tl.load(NORM + col).to(tl.float32)
    xn = _norm_rows(x.to(tl.float32), weight, eps, W)
    xtn = _norm_rows(xt.to(tl.float32), weight, eps, W)
    # [W, 3 * W] input-major: the query columns, then each head's key and value.
    d = tl.arange(0, HD)
    k_rows = col[:, None] * (3 * W)
    wq = tl.load(WQKV + k_rows + (head * HD + d)[None, :])
    q = tl.dot(xn, wq).to(tl.bfloat16).to(tl.float32)
    kv_col = W + head * 2 * HD
    wk = tl.load(WQKV + k_rows + (kv_col + d)[None, :])
    wv = tl.load(WQKV + k_rows + (kv_col + HD + d)[None, :])
    # Only the token stream contributes keys and values, to both streams.
    kb = tl.dot(xtn, wk).to(tl.bfloat16)
    vb = tl.dot(xtn, wv).to(tl.bfloat16)
    key = kb.to(tl.float32)
    value = vb.to(tl.float32)
    # [request, head, slot, 2 * HD]: the slots before this one.
    past = (request.to(tl.int64) * HEADS + head) * SLOTS
    s_idx = tl.arange(0, BLOCK_SLOTS)
    seen = s_idx < slot
    rows_3 = (past[:, None] + s_idx[None, :])[:, :, None] * (2 * HD) + d[None, None, :]
    take = (live[:, None] & seen[None, :])[:, :, None]
    keys = tl.load(HIST + rows_3, mask=take, other=0.0).to(tl.float32)
    values = tl.load(HIST + rows_3 + HD, mask=take, other=0.0).to(tl.float32)
    scores = tl.sum(keys * q[:, None, :], axis=2)
    scores = tl.where(seen[None, :], scores, _MASKED)
    score = tl.sum(key * q, axis=1)
    top = tl.maximum(tl.max(scores, axis=1), score)
    weights = tl.where(seen[None, :], tl.exp(scores - top[:, None]), 0.0)
    own = tl.exp(score - top)
    attended = tl.sum(weights[:, :, None] * values, axis=1) + own[:, None] * value
    attended = attended / (tl.sum(weights, axis=1) + own)[:, None]
    tl.store(
        ATT + r[:, None] * W + (head * HD + d)[None, :],
        attended.to(tl.bfloat16),
        mask=live[:, None],
    )
    # Record this slot; no program of this launch reads it.
    append = (live & (stream == 0))[:, None]
    here = HIST + (past + slot)[:, None] * (2 * HD) + d[None, :]
    tl.store(here, kb, mask=append)
    tl.store(here + HD, vb, mask=append)


@triton.jit
def _context_tile(
    query_left,
    query_right,
    key_left,
    key_right,
    value_left,
    value_right,
    cos,
    sin,
    valid,
    top,
    total,
    left,
    right,
):
    # One stream's online-softmax update over a tile of window rows (the served tile).
    scores = tl.sum(
        query_left[None, :] * (key_left * cos - key_right * sin)
        + query_right[None, :] * (key_right * cos + key_left * sin),
        axis=1,
    )
    scores = tl.where(valid, scores, _MASKED)
    new_top = tl.maximum(top, tl.max(scores, axis=0))
    carry = tl.exp(top - new_top)
    weights = tl.where(valid, tl.exp(scores - new_top), 0.0)[:, None]
    left = left * carry + tl.sum(weights * value_left, axis=0)
    right = right * carry + tl.sum(weights * value_right, axis=0)
    total = total * carry + tl.sum(weights)
    return new_top, total, left, right


@triton.jit
def _pick_row(x, rr, which):
    # Row ``which`` of a [ROWS, N] tensor as an [N] vector (adds zeros only).
    return tl.sum(tl.where(rr[:, None] == which, x, 0.0), axis=0)


@triton.jit
def _cross_kernel(
    S,
    NORM,
    eps,
    WCQ,
    CONTEXT,
    VALID,
    SLOTS,
    ANCHORS,
    MIN_POS,
    COS,
    SIN,
    OUT,
    W: tl.constexpr,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    WINDOW: tl.constexpr,
    LAYERS: tl.constexpr,
    LAYER: tl.constexpr,
    TILE: tl.constexpr,
    RING: tl.constexpr,
    SINK_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    head = pid % HEADS
    request = pid // HEADS
    rr = tl.arange(0, ROWS)
    live = rr < 2
    row = request * 2 + rr
    col = tl.arange(0, W)
    x = tl.load(S + row[:, None] * W + col[None, :], mask=live[:, None], other=0.0)
    xn = _norm_rows(x.to(tl.float32), tl.load(NORM + col).to(tl.float32), eps, W)
    # The head's cross query, rounded like the served GEMM output, in its two halves.
    dim = tl.arange(0, HALF)
    k_rows = col[:, None] * W
    q_left = tl.dot(xn, tl.load(WCQ + k_rows + (head * 2 * HALF + dim)[None, :]))
    q_right = tl.dot(xn, tl.load(WCQ + k_rows + (head * 2 * HALF + HALF + dim)[None, :]))
    q_left = q_left.to(tl.bfloat16).to(tl.float32)
    q_right = q_right.to(tl.bfloat16).to(tl.float32)
    query_0_left = _pick_row(q_left, rr, 0)
    query_0_right = _pick_row(q_right, rr, 0)
    query_1_left = _pick_row(q_left, rr, 1)
    query_1_right = _pick_row(q_right, rr, 1)
    top_0 = tl.full([], _MASKED, tl.float32)
    total_0 = tl.zeros([], tl.float32)
    left_0 = tl.zeros([HALF], tl.float32)
    right_0 = tl.zeros([HALF], tl.float32)
    top_1 = tl.full([], _MASKED, tl.float32)
    total_1 = tl.zeros([], tl.float32)
    left_1 = tl.zeros([HALF], tl.float32)
    right_1 = tl.zeros([HALF], tl.float32)
    stride = LAYERS * 2 * W
    if RING:
        slot = tl.load(SLOTS + request).to(tl.int64)
        floor = tl.load(MIN_POS + slot).to(tl.int64)
        anchor = tl.load(ANCHORS + request).to(tl.int64)
    for start in range(0, WINDOW, TILE):
        index = start + tl.arange(0, TILE)
        inside = index < WINDOW
        if RING:
            # Window row w holds position anchor - WINDOW + w, at ring row
            # SINK_ROWS + slot * WINDOW + position % WINDOW (DFlashDraftKVRing.locs).
            position = anchor - WINDOW + index
            valid = inside & (position >= floor)
            rows = SINK_ROWS + slot * WINDOW + position % WINDOW
            take = valid[:, None]
        else:
            valid = inside & (
                tl.load(VALID + request * WINDOW + index, mask=inside, other=0) != 0
            )
            rows = (request * WINDOW + index).to(tl.int64)
            take = inside[:, None]
        keys = CONTEXT + rows[:, None] * stride + LAYER * 2 * W + head * 2 * HALF
        keys = keys + dim[None, :]
        key_left = tl.load(keys, mask=take, other=0.0).to(tl.float32)
        key_right = tl.load(keys + HALF, mask=take, other=0.0).to(tl.float32)
        value_left = tl.load(keys + W, mask=take, other=0.0).to(tl.float32)
        value_right = tl.load(keys + W + HALF, mask=take, other=0.0).to(tl.float32)
        table = index[:, None] * HALF + dim[None, :]
        cos = tl.load(COS + table, mask=inside[:, None], other=0.0)
        sin = tl.load(SIN + table, mask=inside[:, None], other=0.0)
        top_0, total_0, left_0, right_0 = _context_tile(
            query_0_left, query_0_right, key_left, key_right, value_left,
            value_right, cos, sin, valid, top_0, total_0, left_0, right_0,
        )
        top_1, total_1, left_1, right_1 = _context_tile(
            query_1_left, query_1_right, key_left, key_right, value_left,
            value_right, cos, sin, valid, top_1, total_1, left_1, right_1,
        )
    # A request with no valid window row attends to nothing.
    out_0 = OUT + request * 2 * W + head * 2 * HALF
    scale_0 = tl.where(total_0 > 0.0, 1.0 / total_0, 0.0)
    tl.store(out_0 + dim, (left_0 * scale_0).to(tl.bfloat16))
    tl.store(out_0 + HALF + dim, (right_0 * scale_0).to(tl.bfloat16))
    out_1 = out_0 + W
    scale_1 = tl.where(total_1 > 0.0, 1.0 / total_1, 0.0)
    tl.store(out_1 + dim, (left_1 * scale_1).to(tl.bfloat16))
    tl.store(out_1 + HALF + dim, (right_1 * scale_1).to(tl.bfloat16))


@triton.jit
def _mlp_kernel(
    S,
    NORM,
    eps,
    WGU,
    HID,
    rows,
    W: tl.constexpr,
    HIDDEN: tl.constexpr,
    BN: tl.constexpr,
):
    tile = tl.program_id(0)
    n_tile = tl.program_id(1)
    r = tile * ROWS + tl.arange(0, ROWS)
    live = r < rows
    col = tl.arange(0, W)
    x = tl.load(S + r[:, None] * W + col[None, :], mask=live[:, None], other=0.0)
    xn = _norm_rows(x.to(tl.float32), tl.load(NORM + col).to(tl.float32), eps, W)
    # [W, 2 * HIDDEN] input-major: the gate columns, then the up columns.
    n = n_tile * BN + tl.arange(0, BN)
    k_rows = col[:, None] * (2 * HIDDEN)
    gate = tl.dot(xn, tl.load(WGU + k_rows + n[None, :])).to(tl.bfloat16).to(tl.float32)
    up = tl.dot(xn, tl.load(WGU + k_rows + (HIDDEN + n)[None, :])).to(tl.bfloat16).to(tl.float32)
    hidden = gate / (1.0 + tl.exp(-gate)) * up
    tl.store(
        HID + r[:, None] * HIDDEN + n[None, :],
        hidden.to(tl.bfloat16),
        mask=live[:, None],
    )


def corrector_fused_applies(
    hidden_query: torch.Tensor, token_inputs: torch.Tensor, *, width: int, heads: int
) -> bool:
    """Whether ``corrector_fused_slot`` serves these activations and shapes."""
    head_dim = width // heads
    return (
        hidden_query.is_cuda
        and hidden_query.dtype == torch.bfloat16
        and token_inputs.dtype == torch.bfloat16
        and head_dim * heads == width
        and 32 <= head_dim
        and head_dim & (head_dim - 1) == 0
        and 64 <= width <= 256
        and width & (width - 1) == 0
    )


def corrector_fused_scratch(bs: int, width: int, like: torch.Tensor) -> dict:
    """The rollout's buffers: the residual, the two attentions and the MLP hidden."""
    return dict(
        s=like.new_empty((bs, 2, width)),
        att=like.new_empty((bs, 2, width)),
        catt=like.new_empty((bs, 2, width)),
        hid=like.new_empty((bs * 2, 4 * width)),
    )


def launch_qkv_hist(
    s, token_inputs, previous, hidden_query, norm, wqkv, history, att, *, slot, heads, first, num_warps=4
):
    """A: ``att`` = history attention of the slot's streams ``s`` (built into ``s`` when ``first``)."""
    bs, _, width = s.shape
    rows = bs * 2
    _qkv_hist_kernel[(triton.cdiv(rows, _ROWS), heads)](
        s,
        token_inputs,
        previous,
        hidden_query,
        hidden_query.stride(0),
        norm.weight,
        norm.eps,
        wqkv,
        history,
        att,
        rows,
        slot,
        W=width,
        HEADS=heads,
        HD=width // heads,
        SLOTS=history.shape[2],
        BLOCK_SLOTS=triton.next_power_of_2(history.shape[2]),
        FIRST=first,
        num_warps=num_warps,
    )


def launch_cross(
    s, norm, wcq, context, valid, ring, cos, sin, catt, *, heads, layer, num_warps=4
):
    """B: ``catt`` = context attention of cross_q(cross_norm(``s``))."""
    bs, _, width = s.shape
    window_rows = cos.shape[0]
    _cross_kernel[(bs * heads,)](
        s,
        norm.weight,
        norm.eps,
        wcq,
        context,
        valid,
        ring[0],
        ring[1],
        ring[2],
        cos,
        sin,
        catt,
        W=width,
        HEADS=heads,
        HALF=width // heads // 2,
        WINDOW=window_rows,
        LAYERS=context.shape[-2],
        LAYER=layer,
        TILE=min(256, triton.next_power_of_2(window_rows)),
        RING=ring[0] is not None,
        SINK_ROWS=ring[3] or 0,
        num_warps=num_warps,
    )


def launch_mlp(s, norm, wgu, hid, *, bn=_MLP_BN, num_warps=4):
    """C: ``hid`` = silu(gate) * up of gate_up(mlp_norm(``s``))."""
    bs, _, width = s.shape
    rows = bs * 2
    hidden = hid.shape[1]
    assert wgu.shape == (width, 2 * hidden) and hidden % bn == 0
    _mlp_kernel[(triton.cdiv(rows, _ROWS), hidden // bn)](
        s,
        norm.weight,
        norm.eps,
        wgu,
        hid,
        rows,
        W=width,
        HIDDEN=hidden,
        BN=bn,
        num_warps=num_warps,
    )


def corrector_fused_slot(
    *,
    slot: int,
    previous: torch.Tensor,
    token_inputs: torch.Tensor,
    hidden_query: torch.Tensor,
    plan_blocks,
    norm_blocks,
    history,
    scratch: dict,
    context_cos: torch.Tensor,
    context_sin: torch.Tensor,
    heads: int,
    context_kv=None,
    context_valid=None,
    window=None,
) -> torch.Tensor:
    """Run every block of rollout slot ``slot``; returns its streams, [batch, 2, width].

    ``previous`` [batch] is the token before the slot, ``token_inputs`` the
    [vocab, width] token table and ``hidden_query`` the [batch, slots, width]
    hidden-stream inputs. ``plan_blocks`` are ``_RolloutPlan.blocks``,
    ``norm_blocks`` the corrector's blocks (their three norms) and ``history``
    one [batch, heads, slots, 2 * head_dim] buffer a block, as in ``propose``.
    The context is ``window`` (a ``CorrectorWindow``, read in place) or the
    dense ``context_kv`` / ``context_valid`` (uint8). The returned streams are
    ``scratch``'s residual, which the next slot overwrites.
    """
    bs, slots, width = hidden_query.shape
    assert hidden_query.stride(2) == 1 and hidden_query.stride(1) == width
    if slot == 0:
        STATS["rollouts"] += 1
        n = STATS["rollouts"]
        if n <= 64 or n % 1000 == 0:
            print(
                f"K31_CFUSE_CALL rollouts={n} bs={bs} slots={slots} "
                f"b_fused={int(fuses_cross(bs))} capturing={int(torch.cuda.is_current_stream_capturing())}",
                flush=True,
            )
    previous = previous.contiguous()
    rows = bs * 2
    s, att, catt, hid = (scratch[k] for k in ("s", "att", "catt", "hid"))
    flat = s.view(rows, width)
    if window is not None:
        context, valid = window.kv, None
        ring = (
            window.req_pool_indices,
            window.anchor_positions,
            window.min_pos,
            window.sink_rows,
        )
    else:
        context, valid = context_kv, context_valid
        ring = (None, None, None, 0)
    assert context.dtype == torch.bfloat16 and context.is_contiguous()
    assert context_cos.dtype == context_sin.dtype == torch.float32
    cfg = CONFIG
    for j, (block, norms) in enumerate(zip(plan_blocks, norm_blocks)):
        if j == 0 or cfg["a_rest"]:
            launch_qkv_hist(
                s,
                token_inputs,
                previous,
                hidden_query,
                norms.self_norm,
                block.query_key_value_t[slot],
                history[j],
                att,
                slot=slot,
                heads=heads,
                first=j == 0,
                num_warps=cfg["a_warps"],
            )
            attended = att
        else:
            attended = _served_history(
                s, norms.self_norm, block.query_key_value_t[slot], history[j], slot, heads
            )
        flat.addmm_(attended.view(rows, width), block.self_out_t)
        if fuses_cross(bs):
            launch_cross(
                s,
                norms.cross_norm,
                block.cross_query_t[slot],
                context,
                valid,
                ring,
                context_cos,
                context_sin,
                catt,
                heads=heads,
                layer=j,
                num_warps=cfg["b_warps"],
            )
            attended = catt
        else:
            attended = _served_context(
                s, norms.cross_norm, block.cross_query_t[slot], context, valid, ring,
                context_cos, context_sin, heads=heads, layer=j,
            )
        flat.addmm_(attended.view(rows, width), block.cross_out_t)
        if cfg["c"]:
            launch_mlp(s, norms.mlp_norm, block.gate_up_t, hid, bn=cfg["c_bn"], num_warps=cfg["c_warps"])
            flat.addmm_(hid, block.down_t)
        else:
            gate_up = torch.matmul(_served_norm(s, norms.mlp_norm), block.gate_up_t)
            flat.addmm_(_served_act(gate_up).view(rows, -1), block.down_t)
    return s


def _served_norm(x, norm):
    from sglang.kernels.ops.layernorm.rmsnorm_fp32 import rmsnorm_fp32

    return rmsnorm_fp32(x, norm.weight, norm.eps)


_ACT = []


def _served_act(gate_up):
    # The served SiluAndMul (one module, built on first use).
    if not _ACT:
        from sglang.srt.layers.activation import SiluAndMul

        _ACT.append(SiluAndMul())
    return _ACT[0](gate_up)


def _served_history(s, norm, wqkv, history, slot, heads):
    # The served steps: rmsnorm_fp32, the QKV GEMM, the history attention kernel.
    from sglang.kernels.ops.speculative.domino_corrector import (
        corrector_history_attention,
    )

    qkv = torch.matmul(_served_norm(s, norm), wqkv)
    return corrector_history_attention(qkv, history, slot, heads=heads)


def _served_context(s, norm, wcq, context, valid, ring, cos, sin, *, heads, layer):
    # The served steps: rmsnorm_fp32, the cross-query GEMM, the context attention kernel.
    from sglang.kernels.ops.speculative.domino_corrector import (
        corrector_context_attention,
        corrector_ring_context_attention,
    )

    query = torch.matmul(_served_norm(s, norm), wcq)
    if ring[0] is not None:
        return corrector_ring_context_attention(
            query, context, ring[0], ring[1], ring[2], cos, sin,
            sink_rows=ring[3], layer=layer, heads=heads,
        )
    return corrector_context_attention(query, context, valid, cos, sin, layer=layer, heads=heads)
