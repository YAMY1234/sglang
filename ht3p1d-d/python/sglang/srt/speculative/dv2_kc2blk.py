# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""dv2 KCOMMIT2 + BLKRING v0.1 (dv2 DV2R332.24, Claude Code; default off; RIG ONLY until a bundle keeps them). Two launches fewer a
MID D step, same integers.

KCOMMIT2 (SGLANG_DV2_KCOMMIT2=1; needs SGLANG_DV2_KCOMMIT1=1): under KCOMMIT1 the commit after a verify is one launch, the KdaFlow
pending record pending[slot] = int32(commit_lens) (null slots write the scratch row pending[-1], which no verify reads). KCOMMIT2
defers that record to the corrector's verify-locs launch (the SGLANG_DV2_DCTX VLOC kernel) a few launches later in the same verify,
on the same stream, and does it there. Every other reader or writer of pending (the next verify's fold, reset_kda_pending /
flush_kda_pending on the pool's flush stream) is enqueued by the scheduler after the verify returns, so the order against them is
unchanged. When the verify-locs launch does not run or declines, flush() runs the stock record before the verify returns; a deferred
record still open at the next commit raises.

BLKRING (SGLANG_DV2_BLKRING=1): the draft-block prepare launch (_prepare_dflash_draft_block_contig_kernel) also writes the draft KV
ring locs of the positions it writes, which DFlashDraftKVRing.block_locs (the fused dflash_ring_block_locs launch) computes a few
lines later from the same req_pool_indices and positions. The locs land in a fresh torch.empty tensor, as the stock call's do.

Both decline (stock path, one DECLINED line) unless the pinned bytes the argument reads are present.
RIG ONLY words: SGLANG_DV2_KCOMMIT2_CHECK=1 / SGLANG_DV2_BLKRING_CHECK=1 recompute the stock values after every engaged launch, count
mismatches (a CHECK line every SGLANG_DV2_KC2BLK_LOG_EVERY calls, default 50) and restore the stock values;
SGLANG_DV2_KCOMMIT2_PLANT=plus1 / SGLANG_DV2_BLKRING_PLANT=plus1 (with the CHECK word) make the merged launch write a wrong value
(must-fail controls for the checks)."""

from __future__ import annotations

import hashlib
import inspect
import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
VERSION = "0.1"
KC2_WORD, KC2_CHECK, KC2_PLANT = "SGLANG_DV2_KCOMMIT2", "SGLANG_DV2_KCOMMIT2_CHECK", "SGLANG_DV2_KCOMMIT2_PLANT"
BLK_WORD, BLK_CHECK, BLK_PLANT = "SGLANG_DV2_BLKRING", "SGLANG_DV2_BLKRING_CHECK", "SGLANG_DV2_BLKRING_PLANT"
EVERY_WORD = "SGLANG_DV2_KC2BLK_LOG_EVERY"
# r41j bytes the arguments read: file md5s, and the source md5 of CorrectorContext.verify_locs (its file also carries STAGE-FUSE).
FILE_PINS = {
    "dv2_dctx.py": "0bef666ef72f9339c6425d47dedd5800",
    "dflash.py": "bdd74382834f625dcd9cd48c24d41af2",
    "dflash_ring_locs.py": "d5764e399ceca244f93f4d3b85eb4336",
    "dflash_draft_ring.py": "2228e6b090b2f016992e95d34eee834d",
}
VLOC_SRC_PIN = "ff4939898498695765ea68c84aeaedfe"


def _flag(name: str) -> bool:
    """Fail-closed parse: unset / '' / '0' off, '1' on, anything else refused."""
    v = os.environ.get(name, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{name}={v!r}: expected 0 or 1")


def _plant(name: str) -> int:
    v = os.environ.get(name, "").strip()
    if v not in ("", "plus1"):
        raise ValueError(f"{name}={v!r}: expected unset or plus1")
    return 1 if v else 0


def kc2_requested() -> bool:
    on = _flag(KC2_WORD)
    if on and not _flag("SGLANG_DV2_KCOMMIT1"):
        raise ValueError(f"{KC2_WORD}=1 needs SGLANG_DV2_KCOMMIT1=1 (it defers KCOMMIT1's record)")
    if _plant(KC2_PLANT) and not _flag(KC2_CHECK):
        raise ValueError(f"{KC2_PLANT} needs {KC2_CHECK}=1")
    return on


def blk_requested() -> bool:
    if _plant(BLK_PLANT) and not _flag(BLK_CHECK):
        raise ValueError(f"{BLK_PLANT} needs {BLK_CHECK}=1")
    return _flag(BLK_WORD)


def _every() -> int:
    return max(1, int(os.environ.get(EVERY_WORD, "50") or 50))


def _md5_file(mod) -> str:
    with open(inspect.getsourcefile(mod), "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _md5_src(fn) -> str:
    return hashlib.md5(inspect.getsource(fn).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------- kernels
@triton.jit
def _floor_divmod(a, b):
    # torch '//' and torch.remainder on int64 are floor-style; Triton's integer // and % truncate toward zero (as dv2_dctx).
    q = a // b
    r = a % b
    fix = (r != 0) & ((r < 0) != (b < 0))
    return tl.where(fix, q - 1, q), tl.where(fix, r + b, r)


@triton.jit(do_not_specialize=["pos_stride", "block_size", "span", "rows_per_req", "dcp_size", "sink_rows", "scratch"])
def _kc2_verify_locs_record_kernel(
    rpi_ptr, pos_ptr, commit_ptr, out_ptr, pending_ptr, slots_ptr, pos_stride, block_size, span, rows_per_req, dcp_size, sink_rows,
    scratch, BLOCK: tl.constexpr, PLANT: tl.constexpr,
):
    # dv2_dctx._dv2_verify_locs_kernel (MUT 0) for row r, then the KdaFlow pending record of row r (_k31ht_record_pending_kernel).
    r = tl.program_id(0)
    s = tl.arange(0, BLOCK)
    m = s < block_size
    rpi = tl.load(rpi_ptr + r).to(tl.int64)
    end = tl.load(commit_ptr + r).to(tl.int64)
    pos = tl.load(pos_ptr + r * pos_stride + s, mask=m, other=0).to(tl.int64)
    keep = (s < end) & (s >= end - span)
    q, _r0 = _floor_divmod(pos, dcp_size.to(tl.int64))
    _q1, rr = _floor_divmod(q, rows_per_req.to(tl.int64))
    local = sink_rows + rpi * rows_per_req + rr
    _q2, rd = _floor_divmod(pos, dcp_size.to(tl.int64))
    loc = local * dcp_size + rd
    tl.store(out_ptr + r * block_size + s, tl.where(keep, loc, 0), mask=m)
    slot = tl.load(slots_ptr + r).to(tl.int64)
    row = tl.where(slot >= 0, slot, scratch)
    a = tl.load(commit_ptr + r).to(tl.int32)
    if PLANT == 1:
        a = a + 1
    tl.store(pending_ptr + row, a)


@triton.jit
def _blk_prepare_ring_kernel(
    bonus_ptr, prefix_ptr, rpi_ptr, r2t_ptr, ids_ptr, pos_ptr, loc_ptr, ring_ptr,
    bonus_stride, prefix_stride, rpi_stride, r2t_row_stride, ids_row_stride, pos_row_stride, loc_row_stride,
    r2t_width, block_size, mask_token_id, rows_per_req, dcp_size, sink_rows,
    BLOCK_SIZE: tl.constexpr, PLANT: tl.constexpr,
):
    # dflash._prepare_dflash_draft_block_contig_kernel for row `row`, then dflash_ring_locs._dflash_ring_block_locs_kernel
    # (HAS_FLOORS False) for the same row's positions as stored.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    row_mask = cols < block_size

    prefix_len = tl.load(prefix_ptr + row * prefix_stride)
    req_idx = tl.load(rpi_ptr + row * rpi_stride)
    bonus_token = tl.load(bonus_ptr + row * bonus_stride)

    logical_pos = prefix_len.to(tl.int64) + cols
    valid = row_mask & (logical_pos < r2t_width)
    req_row_ptr = r2t_ptr + req_idx * r2t_row_stride
    slot_ids = tl.load(req_row_ptr + logical_pos, mask=valid, other=0)

    block_ids = tl.full((BLOCK_SIZE,), mask_token_id, tl.int64)
    block_ids = tl.where(cols == 0, bonus_token.to(tl.int64), block_ids)
    tl.store(ids_ptr + row * ids_row_stride + cols, block_ids, mask=row_mask)
    tl.store(pos_ptr + row * pos_row_stride + cols, logical_pos, mask=row_mask)
    tl.store(loc_ptr + row * loc_row_stride + cols, slot_ids.to(tl.int64), mask=row_mask)

    req = req_idx.to(tl.int64)
    pos = logical_pos.to(pos_ptr.dtype.element_ty).to(tl.int64)
    q = pos // dcp_size
    r = pos - q * dcp_size
    q = tl.where(r < 0, q - 1, q)
    r = tl.where(r < 0, r + dcp_size, r)
    rr = q % rows_per_req
    rr = tl.where(rr < 0, rr + rows_per_req, rr)
    local = sink_rows + req * rows_per_req + rr
    ring = local * dcp_size + r
    if PLANT == 1:
        ring = ring + (cols == 0).to(tl.int64)
    tl.store(ring_ptr + row * block_size + cols, ring, mask=row_mask)


# ------------------------------------------------------------------------------------------------------------------------- launches
def verify_locs_record(ring, req_pool_indices, positions, commit_lens, pending, slots, plant=0):
    """dv2_dctx.dv2_verify_locs + record_kda_pending(pending, slots, commit_lens) in one launch; None when not covered."""
    from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import _k31ht_record_fusable

    if (
        getattr(ring, "rebased", False)
        or not positions.is_cuda
        or positions.dim() != 2
        or positions.stride(1) != 1
        or req_pool_indices.dim() != 1
        or not req_pool_indices.is_contiguous()
        or commit_lens.dim() != 1
        or not commit_lens.is_contiguous()
        or req_pool_indices.numel() != positions.shape[0]
        or commit_lens.numel() != positions.shape[0]
        or slots.numel() != positions.shape[0]
        or not _k31ht_record_fusable(pending, slots, commit_lens)
    ):
        return None
    bs, block = positions.shape
    out = torch.empty((bs * block,), dtype=torch.int64, device=positions.device)
    if bs:
        _kc2_verify_locs_record_kernel[(bs,)](
            req_pool_indices, positions, commit_lens, out, pending, slots, positions.stride(0), block, int(ring.span),
            int(ring.rows_per_req), int(ring.dcp_size), int(ring.sink_rows), pending.numel() - 1,
            BLOCK=triton.next_power_of_2(block), PLANT=int(plant), num_warps=1,
        )
    return out


def prepare_block_ring(ring, *, bonus_tokens, prefix_lens, req_pool_indices, req_to_token, block_ids_out, positions_out,
                       cache_loc_out, mask_token_id, plant=0):
    """_prepare_dflash_draft_block_unchecked + ring.block_locs(req_pool_indices, positions_out.reshape(-1), block) in one launch:
    returns the ring locs (int64 [bs * block]), or None when not covered (nothing launched)."""
    from sglang.kernels.ops.speculative.dflash import _is_row_major_contiguous_2d, _pick_num_warps

    bs = int(bonus_tokens.numel())
    if (
        bs == 0
        or getattr(ring, "rebased", False)
        or req_to_token.ndim != 2
        or req_to_token.stride(1) != 1
        or not _is_row_major_contiguous_2d(block_ids_out)
        or not _is_row_major_contiguous_2d(positions_out)
        or not _is_row_major_contiguous_2d(cache_loc_out)
        or req_pool_indices.dim() != 1
        or int(req_pool_indices.numel()) != bs
        or tuple(positions_out.shape) != (bs, int(block_ids_out.shape[1]))
    ):
        return None
    block_size = int(block_ids_out.shape[1])
    block = triton.next_power_of_2(block_size)
    out = torch.empty(bs * block_size, dtype=torch.int64, device=positions_out.device)
    _blk_prepare_ring_kernel[(bs,)](
        bonus_tokens, prefix_lens, req_pool_indices, req_to_token, block_ids_out, positions_out, cache_loc_out, out,
        bonus_tokens.stride(0), prefix_lens.stride(0), req_pool_indices.stride(0), req_to_token.stride(0), block_ids_out.stride(0),
        positions_out.stride(0), cache_loc_out.stride(0), int(req_to_token.shape[1]), block_size, int(mask_token_id),
        int(ring.rows_per_req), int(ring.dcp_size), int(ring.sink_rows),
        BLOCK_SIZE=block, PLANT=int(plant), num_warps=_pick_num_warps(block),
    )
    return out


# ------------------------------------------------------------------------------------------------------------------- worker hooks
def _decline(worker, key, why):
    logger.info("DV2_%s DECLINED: %s; the stock launches run", key, why)
    return why


def _kc2_static(worker) -> str:
    st = worker.__dict__.get("_dv2_kc1_static")
    if st is None or st[0]:
        return "KCOMMIT1 is not engaged"
    if getattr(worker, "corrector", None) is None or getattr(worker, "corrector_context", None) is None:
        return "no corrector (no verify-locs launch to carry the record)"
    from sglang.srt.speculative import domino_corrector as dcm
    from sglang.srt.speculative import dv2_dctx

    if not getattr(dcm, "_DV2_DCTX", False):
        return "SGLANG_DV2_DCTX is off (verify locs run as torch ops)"
    cc = worker.corrector_context
    if type(cc) is not dcm.CorrectorContext or type(cc).verify_locs is not dcm.CorrectorContext.verify_locs:
        return f"corrector context {type(cc).__name__} is not the read CorrectorContext"
    got = _md5_src(dcm.CorrectorContext.verify_locs)
    if got != VLOC_SRC_PIN:
        return f"CorrectorContext.verify_locs source md5 {got[:8]} is not the read {VLOC_SRC_PIN[:8]}"
    got = _md5_file(dv2_dctx)
    if got != FILE_PINS["dv2_dctx.py"]:
        return f"dv2_dctx.py md5 {got[:8]} is not the read bytes"
    if getattr(cc.ring, "rebased", False):
        return "the corrector ring is rebased"
    return ""


def defer(worker, commit_lens: torch.Tensor) -> bool:
    """KCOMMIT2 at the commit (KCOMMIT1 engaged, no KCOMMIT1 CHECK): True = the record is deferred to this verify's verify-locs
    launch (the caller skips the commit); False = the KCOMMIT1 commit runs as before."""
    if worker.__dict__.get("_dv2_kc2_rec") is not None:
        raise RuntimeError("dv2 KCOMMIT2: a deferred pending record was never flushed (a verify returned without flush())")
    st = worker.__dict__.get("_dv2_kc2_static")
    if st is None:
        why = _kc2_static(worker)
        st = worker._dv2_kc2_static = why
        if why:
            _decline(worker, "KCOMMIT2", why)
        else:
            worker._dv2_kc2_n = [0, 0]  # merged launches, flushes
            worker._dv2_kc2_chk = _Check("KCOMMIT2", KC2_PLANT) if _flag(KC2_CHECK) else None
            logger.info("DV2_KCOMMIT2 ENGAGED v%s: the KdaFlow pending record rides the verify-locs launch (one launch fewer)", VERSION)
    if st:
        return False
    lin, pool = worker._dv2_kc1_static[1]
    bs = int(commit_lens.shape[0])
    worker._dv2_kc2_rec = (pool.kda_fold_pending, lin.forward_metadata.mamba_cache_indices[:bs], commit_lens)
    return True


def verify_locs(worker, req_pool_indices, positions, commit_lens):
    """The worker's corrector_context.verify_locs call; with a deferred record it launches the merged kernel."""
    rec = worker.__dict__.get("_dv2_kc2_rec")
    cc = worker.corrector_context
    if rec is None or rec[2] is not commit_lens:
        return cc.verify_locs(req_pool_indices, positions, commit_lens)
    pending, slots, _c = rec
    chk = worker._dv2_kc2_chk
    p0 = pending.clone() if chk is not None else None
    out = verify_locs_record(cc.ring, req_pool_indices, positions, commit_lens, pending, slots, chk.plant if chk else 0)
    if out is None:
        if not worker.__dict__.get("_dv2_kc2_stock_logged"):
            worker._dv2_kc2_stock_logged = True
            logger.info("DV2_KCOMMIT2 STOCK call: the merged launch does not cover this form (bs %d); flush() records",
                        int(positions.shape[0]))
        return cc.verify_locs(req_pool_indices, positions, commit_lens)
    worker._dv2_kc2_rec = None
    worker._dv2_kc2_n[0] += 1
    from sglang.srt.speculative.dv2_dctx import dv2_dctx_engaged

    dv2_dctx_engaged("VLOC")  # the same VLOC locs, from the merged launch
    if chk is not None:
        from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import record_kda_pending
        from sglang.srt.speculative.dv2_dctx import dv2_verify_locs

        want_locs = dv2_verify_locs(cc.ring, req_pool_indices, positions, commit_lens)
        record_kda_pending(pending=p0, slots=slots, accept_lens=commit_lens)
        body = slice(0, pending.numel() - 1)  # the scratch row takes every null slot's write: not compared
        m = (out != want_locs).sum() + (pending[body] != p0[body]).sum()
        pending.copy_(p0)
        out = want_locs
        chk.count(m, int(positions.shape[0]))
    return out


def flush(worker) -> None:
    """End of the verify tail: a deferred record the verify-locs launch did not take runs here (stock record)."""
    rec = worker.__dict__.get("_dv2_kc2_rec")
    if rec is None:
        return
    worker._dv2_kc2_rec = None
    from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import record_kda_pending

    pending, slots, commit_lens = rec
    record_kda_pending(pending=pending, slots=slots, accept_lens=commit_lens)
    n = worker._dv2_kc2_n
    n[1] += 1
    if n[1] == 1 or n[1] % _every() == 0:
        logger.info("DV2_KCOMMIT2 FLUSH calls %d (merged %d)", n[1], n[0])


def _blk_static(worker) -> str:
    ring = getattr(worker, "draft_kv_ring", None)
    if ring is None:
        return "no draft KV ring"
    if not getattr(ring, "_fused_block_locs", False):
        return "SGLANG_OPT_DFLASH_RING_LOCS_FUSED is off"
    if getattr(ring, "rebased", False):
        return "the draft KV ring is rebased (floors)"
    from sglang.kernels.ops.speculative import dflash, dflash_ring_locs
    from sglang.srt.speculative import dflash_draft_ring

    for mod, key in ((dflash, "dflash.py"), (dflash_ring_locs, "dflash_ring_locs.py"), (dflash_draft_ring, "dflash_draft_ring.py")):
        got = _md5_file(mod)
        if got != FILE_PINS[key]:
            return f"{key} md5 {got[:8]} is not the read bytes {FILE_PINS[key][:8]}"
    if type(ring) is not dflash_draft_ring.DFlashDraftKVRing:
        return f"ring {type(ring).__name__} is not the read DFlashDraftKVRing"
    return ""


def prepare_block(worker, stock_fn, **kw):
    """The worker's _prepare_dflash_draft_block_unchecked call. BLKRING: one launch that also returns the ring locs; otherwise the
    stock call, returning None."""
    st = worker.__dict__.get("_dv2_blk_static")
    if st is None:
        why = _blk_static(worker)
        st = worker._dv2_blk_static = why
        if why:
            _decline(worker, "BLKRING", why)
        else:
            worker._dv2_blk_chk = _Check("BLKRING", BLK_PLANT) if _flag(BLK_CHECK) else None
            logger.info("DV2_BLKRING ENGAGED v%s: the draft-block prepare launch also writes the draft KV ring locs (one launch fewer)",
                        VERSION)
    if st:
        stock_fn(**kw)
        return None
    ring = worker.draft_kv_ring
    chk = worker._dv2_blk_chk
    out = prepare_block_ring(ring, plant=chk.plant if chk else 0, **kw)
    if out is None:
        if not worker.__dict__.get("_dv2_blk_stock_logged"):
            worker._dv2_blk_stock_logged = True
            logger.info("DV2_BLKRING STOCK call: the merged launch does not cover this form (bs %d)", int(kw["bonus_tokens"].numel()))
        stock_fn(**kw)
        return None
    if chk is not None:
        got = [kw[k].clone() for k in ("block_ids_out", "positions_out", "cache_loc_out")]
        stock_fn(**kw)
        block = int(kw["block_ids_out"].shape[1])
        want = ring.block_locs(kw["req_pool_indices"], kw["positions_out"].reshape(-1), block)
        m = (out != want).sum()
        for g, k in zip(got, ("block_ids_out", "positions_out", "cache_loc_out")):
            m = m + (g != kw[k]).sum()
        out = want
        chk.count(m, int(kw["bonus_tokens"].numel()))
    return out


class _Check:
    """RIG ONLY: running mismatch count of the merged launches against the stock values (which the caller then keeps)."""

    def __init__(self, key, plant_word):
        self.key, self.calls, self.bad, self.every = key, 0, None, _every()
        self.plant = _plant(plant_word)
        logger.info("DV2_%s CHECK installed (log every %d calls; plant %s)", key, self.every, "plus1" if self.plant else "-")

    def count(self, m, bs):
        self.bad = m if self.bad is None else self.bad + m
        self.calls += 1
        if self.calls == 1 or self.calls % self.every == 0:
            logger.info("DV2_%s CHECK calls %d mismatch %d bs %d", self.key, self.calls, int(self.bad.item()), bs)
