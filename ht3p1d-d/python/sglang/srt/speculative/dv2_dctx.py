# dv2_dctx.py (dv2 DV2R129.8, 11-30 PST, Claude Code; VR200 internal; plain ASCII). DCTX-FUSE v1: two Triton kernels for the
# eager single-block torch glue between the verify accept and the draft context projection (E16 trace hecate:1393516, rank 0,
# median step, all launched eagerly by cudaLaunchKernel):
#   VLOC  CorrectorContext.verify_locs (domino_corrector.py) + DFlashDraftKVRing.locs (dflash_draft_ring.py): 14 torch ops
#         (arange, 2 compares, sub, and, mul, add, floor-div, remainder, add, mul, remainder, add, fill, where) -> 1 launch.
#   SIMACC apply_dflash_simulated_acceptance (dflash_utils.py; the SGLANG_SIMULATE_ACC_LEN golden-AL knob, real-draft-token mode)
#         + the worker's new_seq_lens = prefix_lens + commit_lens recompute it forces: 8 torch ops -> 1 launch.
# Same integers as the served code (index math and copies only). Default off: SGLANG_DV2_DCTX=1 engages both.
import logging
import os

import torch
import triton
import triton.language as tl

DV2_DCTX = os.environ.get("SGLANG_DV2_DCTX", "0").strip() == "1"
_log = logging.getLogger("sglang.dv2_dctx")
_ENGAGED = set()
if DV2_DCTX:
    _log.warning("DV2_DCTX INIT v1 word=1 pid=%d", os.getpid())


def dv2_dctx_engaged(tag):
    """One 'DV2_DCTX ENGAGED <tag>' line a process: the path proof a kit greps for (rule 24 effective value)."""
    if tag not in _ENGAGED:
        _ENGAGED.add(tag)
        _log.warning("DV2_DCTX ENGAGED %s pid=%d", tag, os.getpid())


@triton.jit
def _floor_divmod(a, b):
    # torch '//' and torch.remainder on int64 are floor-style; Triton's integer // and % truncate toward zero.
    q = a // b
    r = a % b
    fix = (r != 0) & ((r < 0) != (b < 0))
    return tl.where(fix, q - 1, q), tl.where(fix, r + b, r)


@triton.jit(do_not_specialize=["pos_stride", "block_size", "span", "rows_per_req", "dcp_size", "sink_rows"])
def _dv2_verify_locs_kernel(
    rpi_ptr, pos_ptr, commit_ptr, out_ptr, pos_stride, block_size, span, rows_per_req, dcp_size, sink_rows,
    BLOCK: tl.constexpr, MUT: tl.constexpr,
):
    r = tl.program_id(0)
    s = tl.arange(0, BLOCK)
    m = s < block_size
    rpi = tl.load(rpi_ptr + r).to(tl.int64)
    end = tl.load(commit_ptr + r).to(tl.int64)
    pos = tl.load(pos_ptr + r * pos_stride + s, mask=m, other=0).to(tl.int64)
    if MUT == 3:
        sp = span - 1
    else:
        sp = span
    if MUT == 1:
        keep = (s <= end) & (s >= end - sp)
    else:
        keep = (s < end) & (s >= end - sp)
    q, _r0 = _floor_divmod(pos, dcp_size.to(tl.int64))
    _q1, rr = _floor_divmod(q, rows_per_req.to(tl.int64))
    if MUT == 4:
        rr = q % rows_per_req
    if MUT == 2:
        local = rpi * rows_per_req + rr
    else:
        local = sink_rows + rpi * rows_per_req + rr
    _q2, rd = _floor_divmod(pos, dcp_size.to(tl.int64))
    loc = local * dcp_size + rd
    tl.store(out_ptr + r * block_size + s, tl.where(keep, loc, 0), mask=m)


def dv2_verify_locs(ring, req_pool_indices, positions, commit_lens, mut=0):
    """CorrectorContext.verify_locs in one launch: [bs * block] int64 ring locs, 0 where the step is past the commit or before
    the last committed window. None when the layout is not covered (the caller then runs the served code)."""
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
    ):
        return None
    bs, block = positions.shape
    out = torch.empty((bs * block,), dtype=torch.int64, device=positions.device)
    if bs:
        _dv2_verify_locs_kernel[(bs,)](
            req_pool_indices, positions, commit_lens, out, positions.stride(0), block, int(ring.span),
            int(ring.rows_per_req), int(ring.dcp_size), int(ring.sink_rows),
            BLOCK=triton.next_power_of_2(block), MUT=mut, num_warps=1,
        )
    return out


@triton.jit(do_not_specialize=["cand_stride", "tp_stride", "out_stride", "block_size", "fa"])
def _dv2_sim_accept_kernel(
    cand_ptr, tp_ptr, acc_ptr, commit_ptr, bonus_ptr, out_ptr, prefix_ptr, nsl_ptr, cand_stride, tp_stride, out_stride,
    block_size, fa, BLOCK: tl.constexpr, MUT: tl.constexpr,
):
    r = tl.program_id(0)
    s = tl.arange(0, BLOCK)
    m = s < block_size
    fc = fa + 1
    tl.store(acc_ptr + r, fa.to(acc_ptr.dtype.element_ty))
    tl.store(commit_ptr + r, fc.to(commit_ptr.dtype.element_ty))
    if MUT == 5:
        bsel = tl.where(fa + 1 < block_size, fa + 1, 0)
    else:
        bsel = fa
    b = tl.load(tp_ptr + r * tp_stride + bsel).to(bonus_ptr.dtype.element_ty)
    tl.store(bonus_ptr + r, b)
    nxt = tl.load(cand_ptr + r * cand_stride + s + 1, mask=m & (s < fa), other=0)
    ot = out_ptr.dtype.element_ty
    val = tl.where(s < fa, nxt.to(ot), tl.where(s == fa, b.to(ot), tl.zeros([BLOCK], dtype=ot)))
    if MUT == 6:
        tl.store(out_ptr + r * out_stride + s, val, mask=m & (s <= fa))
    else:
        tl.store(out_ptr + r * out_stride + s, val, mask=m)
    p = tl.load(prefix_ptr + r)
    if MUT == 7:
        tl.store(nsl_ptr + r, (p + fa.to(p.dtype)).to(nsl_ptr.dtype.element_ty))
    else:
        tl.store(nsl_ptr + r, (p + fc.to(p.dtype)).to(nsl_ptr.dtype.element_ty))


def dv2_sim_covered(*, candidates, target_predict, accept_len, commit_lens, bonus, out_tokens, prefix_lens, new_seq_lens_out):
    """True when dv2_sim_accept covers this layout. The worker checks it BEFORE drawing the forced length, so the host RNG stream
    is the served one either way (one sample_simulated_acc_len draw a round)."""
    return bool(
        candidates.is_cuda
        and candidates.dim() == 2
        and candidates.stride(1) == 1
        and target_predict is not None
        and target_predict.dim() == 2
        and target_predict.stride(1) == 1
        and out_tokens.dim() == 2
        and out_tokens.stride(1) == 1
        and accept_len.is_contiguous()
        and commit_lens.is_contiguous()
        and bonus.is_contiguous()
        and prefix_lens.dim() == 1
        and new_seq_lens_out is not None
        and new_seq_lens_out.is_contiguous()
        and new_seq_lens_out.dtype == prefix_lens.dtype
        and target_predict.shape == candidates.shape
        and out_tokens.shape == candidates.shape
    )


def dv2_sim_accept(*, candidates, target_predict, accept_len, commit_lens, bonus, out_tokens, prefix_lens, new_seq_lens_out,
                   forced_commit_len, mut=0):
    """apply_dflash_simulated_acceptance (real-draft-token mode, forced length already drawn) plus the worker's
    new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype), in one launch. False when not covered."""
    if not dv2_sim_covered(candidates=candidates, target_predict=target_predict, accept_len=accept_len, commit_lens=commit_lens,
                           bonus=bonus, out_tokens=out_tokens, prefix_lens=prefix_lens, new_seq_lens_out=new_seq_lens_out):
        return False
    bs, block = candidates.shape
    fc = int(forced_commit_len)
    if not 1 <= fc <= block:
        return False
    if bs:
        _dv2_sim_accept_kernel[(bs,)](
            candidates, target_predict, accept_len, commit_lens, bonus, out_tokens, prefix_lens, new_seq_lens_out,
            candidates.stride(0), target_predict.stride(0), out_tokens.stride(0), block, fc - 1,
            BLOCK=triton.next_power_of_2(block), MUT=mut, num_warps=1,
        )
    return True
