# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""dv2 DPOOL step 2 kernels (DV2R131.3, 12-01 PST, Claude Code; VR200 internal; RIG ONLY; used only with SGLANG_DV2_DPOOL=2).

The Domino candidate pool's TP branch with one packed int32 all-gather (DPOOL step 1) runs about 25 small torch ops around that
gather. These three Triton kernels do the same work, bit for bit:
- dpool_pack: [bs, U] unary (max, arg) + [bs, K] local top-K (score, position) -> the [bs, U + K] int32 send buffer
  (low 16 bits = position, high 16 bits = the BF16 score bits; the packing _all_gather_candidates uses).
- dpool_unpack: the gathered [tp * bs, U + K] int32 -> the [bs, tp * K] BF16 scores in (row, rank, k) order (the served
  permute / reshape) and the [bs, U] int64 unary picks (torch.argmax over ranks: NaN first, ties to the lower rank, then
  the winning rank's global id).
- dpool_own: the global top-K positions -> candidate ids ([bs, P] int64) and the owned base logits ([bs, steps, P] in the
  logits dtype, 0 where another rank owns the id), i.e. the served gather / owned / clamp / gather / masked_fill.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _dpool_pack_k(umax_ptr, uarg_ptr, ls_ptr, lp_ptr, out_ptr, s_um, s_ua, s_ls, s_lp, W,
                  U: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < W
    is_u = c < U
    k = tl.where(is_u, 0, c - U)
    pos = tl.load(lp_ptr + b * s_lp + k, mask=m & (c >= U), other=0).to(tl.int32)
    sc = tl.load(ls_ptr + b * s_ls + k, mask=m & (c >= U), other=0.0)
    cu = tl.where(is_u, c, 0)
    upos = tl.load(uarg_ptr + b * s_ua + cu, mask=m & is_u, other=0).to(tl.int32)
    usc = tl.load(umax_ptr + b * s_um + cu, mask=m & is_u, other=0.0)
    p = tl.where(is_u, upos, pos)
    s = tl.where(is_u, usc, sc)
    sbits = s.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    v = (sbits << 16) | (p & 0xFFFF)
    tl.store(out_ptr + b * W + c, v, mask=m)


@triton.jit
def _dpool_unpack_k(g_ptr, sc_ptr, pick_ptr, BS, W, LK, LV,
                    U: tl.constexpr, TP: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    o = blk * BLOCK + tl.arange(0, BLOCK)
    n = TP * LK
    m = o < n
    r = o // LK
    k = o - r * LK
    v = tl.load(g_ptr + (r.to(tl.int64) * BS + b) * W + U + k, mask=m, other=0)
    sbits = ((v >> 16) & 0xFFFF).to(tl.int16)
    tl.store(sc_ptr + b * n + o, sbits.to(tl.bfloat16, bitcast=True), mask=m)
    if blk == 0:
        for u in tl.static_range(U):
            v0 = tl.load(g_ptr + b * W + u)
            best = ((v0 >> 16) & 0xFFFF).to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            bid = (v0 & 0xFFFF).to(tl.int64)
            for rr in tl.static_range(1, TP):
                vr = tl.load(g_ptr + (rr * BS + b) * W + u)
                cv = ((vr >> 16) & 0xFFFF).to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                # torch.argmax over ranks: a NaN wins over any number, the lower rank wins ties (and NaN vs NaN).
                take = ((cv != cv) & (best == best)) | ((best == best) & (cv > best))
                cid = (vr & 0xFFFF).to(tl.int64) + rr * LV
                best = tl.where(take, cv, best)
                bid = tl.where(take, cid, bid)
            tl.store(pick_ptr + b * U + u, bid)


@triton.jit
def _dpool_own_k(g_ptr, pos_ptr, loc_ptr, ids_ptr, base_ptr, BS, W, LK, LV, P, START, NORG, NORG_M1,
                 s_pos, s_loc_b, s_loc_s, U: tl.constexpr, STEPS: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < P
    p = tl.load(pos_ptr + b * s_pos + j, mask=m, other=0).to(tl.int64)
    r = p // LK
    k = p - r * LK
    v = tl.load(g_ptr + (r * BS + b) * W + U + k, mask=m, other=0)
    cid = (v & 0xFFFF).to(tl.int64) + r * LV
    tl.store(ids_ptr + b * P + j, cid, mask=m)
    owned = (cid >= START) & (cid < START + NORG)
    lp = tl.minimum(tl.maximum(cid - START, 0), NORG_M1)
    for s in tl.static_range(STEPS):
        x = tl.load(loc_ptr + b * s_loc_b + (U + s) * s_loc_s + lp, mask=m & owned, other=0.0)
        tl.store(base_ptr + (b * STEPS + s) * P + j, x, mask=m)


def dpool_pack(unary_max, unary_arg, local_scores, local_positions):
    bs, nu = unary_max.shape
    lk = int(local_scores.shape[1])
    unary_max, unary_arg = unary_max.contiguous(), unary_arg.contiguous()  # no-ops for the torch.max / top-k outputs
    local_scores, local_positions = local_scores.contiguous(), local_positions.contiguous()
    w = nu + lk
    if nu == 0:  # dv2 DPOOL3 (DV2R131.13): masked off in the kernel (U = 0); non-null stand-ins
        unary_max, unary_arg = local_scores, local_positions
    out = torch.empty((bs, w), dtype=torch.int32, device=unary_max.device)
    block = 1024
    _dpool_pack_k[(bs, triton.cdiv(w, block))](
        unary_max, unary_arg, local_scores, local_positions, out, unary_max.stride(0), unary_arg.stride(0),
        local_scores.stride(0), local_positions.stride(0), w, U=nu, BLOCK=block, num_warps=4)
    return out


def dpool_unpack(gathered, *, batch_size, tp, num_unary, local_k, local_vocab):
    n = tp * local_k
    dev = gathered.device
    scores = torch.empty((batch_size, n), dtype=torch.bfloat16, device=dev)
    picks = torch.empty((batch_size, max(num_unary, 1)), dtype=torch.int64, device=dev)[:, :num_unary]  # dv2 DPOOL3 (DV2R131.13)
    block = 2048
    _dpool_unpack_k[(batch_size, triton.cdiv(n, block))](
        gathered, scores, picks, batch_size, num_unary + local_k, local_k, local_vocab, U=num_unary, TP=tp, BLOCK=block,
        num_warps=8)
    return scores, picks


def dpool_own(gathered, positions, local, *, batch_size, num_unary, local_k, local_vocab, org_vocab_start, num_org,
              ids_out=None):
    if local.stride(2) != 1:
        raise ValueError("dpool_own: the logits' vocab dim must be contiguous (the caller declines first)")
    positions = positions.contiguous()  # a no-op for the top-k output
    steps = int(local.shape[1]) - num_unary
    pool = int(positions.shape[1])
    dev = gathered.device
    if ids_out is None:
        ids = torch.empty((batch_size, pool), dtype=torch.int64, device=dev)
    else:  # dv2 CANDOUT v0.1: the caller's static row block (the kernel stores id j of row b at b * pool + j)
        if (tuple(ids_out.shape) != (batch_size, pool) or ids_out.dtype != torch.int64 or ids_out.device != dev
                or tuple(ids_out.stride()) != (pool, 1)):
            raise ValueError("dpool_own: ids_out %s %s %s stride %s, want (%d, %d) int64 %s stride (%d, 1)" % (
                tuple(ids_out.shape), ids_out.dtype, ids_out.device, tuple(ids_out.stride()), batch_size, pool, dev, pool))
        ids = ids_out
    base = torch.empty((batch_size, steps, pool), dtype=local.dtype, device=dev)
    block = 256
    _dpool_own_k[(batch_size, triton.cdiv(pool, block))](
        gathered, positions, local, ids, base, batch_size, num_unary + local_k, local_k, local_vocab, pool,
        org_vocab_start, num_org, max(num_org - 1, 0), positions.stride(0), local.stride(0), local.stride(1),
        U=num_unary, STEPS=steps, BLOCK=block, num_warps=4)
    return ids, base
