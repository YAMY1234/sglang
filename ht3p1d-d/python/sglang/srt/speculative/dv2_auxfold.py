# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_DV2_AUXFOLD v0.1 (dv2 DV2R332.25, 12-06 PST, Claude Code; VR200 internal; RIG ONLY; plain ASCII; default 0 = stock).

The AUXEARLY v4 BSIDE path (dv2_auxearly.run_b) copies the aux B graph's four index inputs (cache_loc, positions, commit_lens,
corrector_locs) into the entry's static buffers with one try_small_copy launch on the main stream, right after the corrector's
verify-locs launch (MID R24 trace: _small_copy_kernel 2.85 us + gaps on s27, back to back with _dv2_verify_locs_kernel). With this word
the verify-locs launch (KCOMMIT2's merged launch when its record is deferred, else verify-locs alone) also writes those four buffers
from the same values, and run_b skips its copy when the token below matches (same entry, same source tensors, same corrector_locs).
Same integers in every buffer: the stores are the values the copy would copy (cache_loc, positions and commit_lens read as is;
corrector_locs = the launch's own locs output).

Order (CR): the copy and the fold both run on the main stream before run_b's aux.wait_stream(main), so B on the aux stream sees the
same bytes. The fold writes earlier in the same step (at verify-locs, not at run_b); the previous reader of these buffers is the
previous step's B, which the draft joined (_join_aux on _aux_done) before that draft forward, so it ended before this step's verify.
A(n) (early A on aux) reads only the hidden rows, not these four buffers. If run_b is not reached or takes another entry, the copy
runs as before (the token is popped and does not match), so the buffers B reads always hold this step's values.
Declines (logged once; the stock verify-locs path runs): word off, AUXEARLY off / declined, BSIDE off / declined, no corrector,
input forms _fits rejects, no captured entry for this shape yet, ring rebased, pins (dv2_dctx.py md5, the hook in run_b).
Rig only: SGLANG_DV2_AUXFOLD_CHECK=1 (stock recompute, compare, keep stock values, no token: run_b copies as stock),
SGLANG_DV2_AUXFOLD_PLANT=plus1 (commit buffer + 1; must be caught by CHECK).
"""
import hashlib
import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
VERSION = "0.1"
WORD, CHECK_WORD, PLANT_WORD = "SGLANG_DV2_AUXFOLD", "SGLANG_DV2_AUXFOLD_CHECK", "SGLANG_DV2_AUXFOLD_PLANT"
DCTX_PIN = "0bef666ef72f9339c6425d47dedd5800"  # dv2_dctx.py (VLOC kernel the fold reproduces)
_SEEN = set()


def _once(key, msg, *a):
    if key not in _SEEN:
        _SEEN.add(key)
        logger.info(msg, *a)


def _flag(name):
    v = os.environ.get(name, "0")
    if v not in ("0", "1"):
        raise RuntimeError("dv2 AUXFOLD: %s must be 0 or 1, got %r" % (name, v))
    return v == "1"


def _plant():
    v = os.environ.get(PLANT_WORD, "")
    if v not in ("", "plus1"):
        raise RuntimeError("dv2 AUXFOLD: %s must be unset or plus1, got %r" % (PLANT_WORD, v))
    return 1 if v == "plus1" else 0


def requested() -> bool:
    return _flag(WORD)


@triton.jit
def _floor_divmod(a, b):
    q = a // b
    r = a % b
    fix = (r != 0) & ((r < 0) != (b < 0))
    return tl.where(fix, q - 1, q), tl.where(fix, r + b, r)


@triton.jit(do_not_specialize=["pos_stride", "block_size", "span", "rows_per_req", "dcp_size", "sink_rows", "scratch"])
def _auxfold_kernel(
    rpi_ptr, pos_ptr, commit_ptr, out_ptr, pending_ptr, slots_ptr, cloc_ptr, eloc_ptr, epos_ptr, ecommit_ptr, ecorr_ptr,
    pos_stride, block_size, span, rows_per_req, dcp_size, sink_rows, scratch,
    BLOCK: tl.constexpr, HAS_REC: tl.constexpr, PLANT: tl.constexpr,
):
    # dv2_dctx._dv2_verify_locs_kernel for row r (as dv2_kc2blk._kc2_verify_locs_record_kernel), its locs also into the entry's corr
    # buffer, the row's positions / cache_loc / commit into the entry's pos / loc / commit buffers, then (HAS_REC) the KdaFlow record.
    r = tl.program_id(0)
    s = tl.arange(0, BLOCK)
    m = s < block_size
    rpi = tl.load(rpi_ptr + r).to(tl.int64)
    c32 = tl.load(commit_ptr + r)
    end = c32.to(tl.int64)
    praw = tl.load(pos_ptr + r * pos_stride + s, mask=m, other=0)
    pos = praw.to(tl.int64)
    keep = (s < end) & (s >= end - span)
    q, _r0 = _floor_divmod(pos, dcp_size.to(tl.int64))
    _q1, rr = _floor_divmod(q, rows_per_req.to(tl.int64))
    local = sink_rows + rpi * rows_per_req + rr
    _q2, rd = _floor_divmod(pos, dcp_size.to(tl.int64))
    v = tl.where(keep, local * dcp_size + rd, 0)
    tl.store(out_ptr + r * block_size + s, v, mask=m)
    tl.store(ecorr_ptr + r * block_size + s, v, mask=m)
    tl.store(epos_ptr + r * block_size + s, praw, mask=m)
    cl = tl.load(cloc_ptr + r * block_size + s, mask=m, other=0)
    tl.store(eloc_ptr + r * block_size + s, cl, mask=m)
    if PLANT == 1:
        tl.store(ecommit_ptr + r, c32 + 1)
    else:
        tl.store(ecommit_ptr + r, c32)
    if HAS_REC:
        slot = tl.load(slots_ptr + r).to(tl.int64)
        row = tl.where(slot >= 0, slot, scratch)
        tl.store(pending_ptr + row, c32.to(tl.int32))


def fold_launch(ring, req_pool_indices, positions2d, commit_lens, cache_loc, e, rec=None, plant=0):
    """One launch: verify-locs (+ the deferred record when rec) + the entry's four buffers. None when the form is not covered."""
    bs, block = (int(positions2d.shape[0]), int(positions2d.shape[1])) if positions2d.dim() == 2 else (-1, -1)
    mrows = bs * block
    ok = (
        bs > 0 and not getattr(ring, "rebased", False) and positions2d.is_cuda and positions2d.stride(1) == 1
        and positions2d.dtype == torch.int64 and req_pool_indices.dim() == 1 and req_pool_indices.is_contiguous()
        and req_pool_indices.numel() == bs and commit_lens.dim() == 1 and commit_lens.is_contiguous()
        and commit_lens.numel() == bs and commit_lens.dtype == torch.int32
        and cache_loc.dim() == 1 and cache_loc.is_contiguous() and cache_loc.numel() == mrows and cache_loc.dtype == torch.int64
        and e.loc.is_contiguous() and e.loc.numel() == mrows and e.loc.dtype == torch.int64
        and e.pos.is_contiguous() and e.pos.numel() == mrows and e.pos.dtype == torch.int64
        and e.commit.is_contiguous() and e.commit.numel() == bs and e.commit.dtype == torch.int32
        and e.corr is not None and e.corr.is_contiguous() and e.corr.numel() == mrows and e.corr.dtype == torch.int64
    )
    if ok and rec is not None:
        from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import _k31ht_record_fusable

        pending, slots, _c = rec
        ok = slots.numel() == bs and _k31ht_record_fusable(pending, slots, commit_lens)
    if not ok:
        return None
    out = torch.empty((mrows,), dtype=torch.int64, device=positions2d.device)
    pending, slots = (rec[0], rec[1]) if rec is not None else (out, out)
    _auxfold_kernel[(bs,)](
        req_pool_indices, positions2d, commit_lens, out, pending, slots, cache_loc, e.loc, e.pos, e.commit, e.corr,
        positions2d.stride(0), block, int(ring.span), int(ring.rows_per_req), int(ring.dcp_size), int(ring.sink_rows),
        (pending.numel() - 1) if rec is not None else 0,
        BLOCK=triton.next_power_of_2(block), HAS_REC=rec is not None, PLANT=int(plant), num_warps=1,
    )
    return out


def _static(worker) -> str:
    from sglang.srt.speculative import dv2_auxearly as ax
    from sglang.srt.speculative import dv2_dctx as dcm

    if not ax.ENABLED:
        return "SGLANG_DV2_AUXEARLY off"
    if not ax.BSIDE:
        return "SGLANG_DV2_AUXEARLY_BSIDE off"
    if getattr(ax, "AUXFOLD_HOOK", 0) != 1:
        return "dv2_auxearly.run_b carries no AUXFOLD hook"
    if worker.corrector is None or getattr(worker, "corrector_context", None) is None:
        return "no corrector"
    why = ax.decline_reason(worker) or ax._bside_reason(worker)
    if why:
        return "AUXEARLY / BSIDE declined: %s" % why
    got = hashlib.md5(open(dcm.__file__, "rb").read()).hexdigest()
    if got != DCTX_PIN:
        return "dv2_dctx.py md5 %s is not the read %s" % (got[:8], DCTX_PIN[:8])
    return ""


def verify_locs(worker, req_pool_indices, positions2d, commit_lens, *, aux_target_hidden, aux_cache_loc, aux_positions,
                aux_cache_loc_2d):
    """The worker's verify-locs call with AUXFOLD on: the fold launch when covered, else dv2_kc2blk.verify_locs (stock forms)."""
    from sglang.srt.speculative import dv2_auxearly as ax
    from sglang.srt.speculative import dv2_kc2blk as kc

    worker.__dict__.pop("_dv2_auxfold_tok", None)
    st = worker.__dict__.get("_dv2_auxfold_static")
    if st is None:
        st = worker._dv2_auxfold_static = _static(worker)
        if st:
            logger.info("DV2_AUXFOLD DECLINED: %s (stock verify-locs and copy run)", st)
        else:
            worker._dv2_auxfold_n = [0, 0, 0]  # folds, stock calls, check mismatches
            worker._dv2_auxfold_chk = _flag(CHECK_WORD)
            worker._dv2_auxfold_plant = _plant()
            logger.info("DV2_AUXFOLD ENGAGED v%s: the verify-locs launch writes the aux B inputs (one launch fewer)", VERSION)
    if st:
        return kc.verify_locs(worker, req_pool_indices, positions2d, commit_lens)
    n = worker._dv2_auxfold_n
    e = None
    if ax._fits(worker, aux_target_hidden, aux_cache_loc, aux_positions, aux_cache_loc_2d, commit_lens) is None:
        e = ax._entries(worker)["entries"].get((tuple(aux_target_hidden.shape), tuple(aux_cache_loc_2d.shape)))
    if e is None or e.corr is None or aux_positions.data_ptr() != positions2d.data_ptr():
        n[1] += 1
        return kc.verify_locs(worker, req_pool_indices, positions2d, commit_lens)
    rec = worker.__dict__.get("_dv2_kc2_rec")
    if rec is not None and (rec[2] is not commit_lens or worker.__dict__.get("_dv2_kc2_chk") is not None):
        rec = None  # not this verify's record, or KCOMMIT2's own CHECK: flush() / kc2blk keep the record
    chk = worker._dv2_auxfold_chk
    p0 = rec[0].clone() if (rec is not None and chk) else None
    cc = worker.corrector_context
    out = fold_launch(cc.ring, req_pool_indices, positions2d, commit_lens, aux_cache_loc, e, rec, worker._dv2_auxfold_plant)
    if out is None:
        n[1] += 1
        _once(("stock",), "DV2_AUXFOLD STOCK call: the fold does not cover this form (bs %d)", int(positions2d.shape[0]))
        return kc.verify_locs(worker, req_pool_indices, positions2d, commit_lens)
    n[0] += 1
    if rec is not None:
        worker._dv2_kc2_rec = None
        worker._dv2_kc2_n[0] += 1
    from sglang.srt.speculative.dv2_dctx import dv2_dctx_engaged, dv2_verify_locs

    dv2_dctx_engaged("VLOC")
    if chk:
        want = dv2_verify_locs(cc.ring, req_pool_indices, positions2d, commit_lens)
        mm = (out != want).sum() + (e.corr != want).sum() + (e.loc != aux_cache_loc).sum() + (e.pos != aux_positions).sum() \
            + (e.commit != commit_lens).sum()
        if rec is not None:
            from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import record_kda_pending

            pending = rec[0]
            got_p = pending.clone()
            pending.copy_(p0)
            record_kda_pending(pending=pending, slots=rec[1], accept_lens=commit_lens)
            body = slice(0, pending.numel() - 1)
            mm = mm + (got_p[body] != pending[body]).sum()
        out = want  # stock values kept; no token, so run_b copies as stock
        mmi = int(mm)
        n[2] += mmi
        if n[0] <= 3 or n[0] % 50 == 0 or mmi:
            logger.info("DV2_AUXFOLD CHECK call %d mismatches %d (total %d) plant %d", n[0], mmi, n[2], worker._dv2_auxfold_plant)
        return out
    worker._dv2_auxfold_tok = (e, aux_cache_loc, aux_positions, commit_lens, out)
    if n[0] in (1, 64, 1024) or n[0] % 16384 == 0:
        logger.info("DV2_AUXFOLD STATS folds %d stock %d", n[0], n[1])
    return out


def taken(w, e, cache_loc, positions, commit_lens, corrector_locs) -> bool:
    """run_b: True = this step's fold already wrote e's four buffers from these exact tensors (skip the copy)."""
    tok = w.__dict__.pop("_dv2_auxfold_tok", None)
    return (tok is not None and tok[0] is e and tok[1] is cache_loc and tok[2] is positions and tok[3] is commit_lens
            and tok[4] is corrector_locs)
