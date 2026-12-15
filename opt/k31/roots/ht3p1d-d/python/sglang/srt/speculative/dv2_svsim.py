"""dv2 SVSIM v2 = v1 + SVRELAY (DV2R135.7, 12-02 PST, Claude Code; VR200 internal; RIG ONLY; SGLANG_DV2_SVSIM and
SGLANG_DV2_SVRELAY, both default off).

The forced-acceptance simulator (SGLANG_SIMULATE_ACC_LEN, real-draft-token mode) on the svport T=1 branch (SGLANG_DV2_SVPORT),
which keeps only this rank's vocab shard of the verify logits. The stock block runs LogitsProcessor.deferred_argmax over every
verify row (row argmax, an all-gather of [bs x block, 2], an argmax over ranks, a gather, a cast), then
apply_dflash_simulated_acceptance (fills, zero_, copies) reads one column of it, and the worker adds new_seq_lens later.

This path:
  1. checks coverage first (shapes, dtypes and strides only, so the answer is the same on every rank); when not covered it
     returns None WITHOUT drawing, and the caller keeps the stock path and its own single draw;
  2. draws the forced commit length (the same single host draw a round);
  3. runs the same row-argmax kernel (deferred_local_argmax: softcap_row_argmax, same valid_width and col_offset) on the forced
     row of each request only (verify_shard[fa::block]);
  4. runs the same all-gather on [bs, 2] over the same group;
  5. runs one kernel that combines the ranks (first maximal rank, NaN counted maximal: torch.argmax's rule, as the stock
     gathered[..., 0].argmax(dim=0)) and writes accept_len, commit_lens, bonus, out_tokens and new_seq_lens.
Same integers as the stock block by construction. Simulator only: served traffic never forces acceptance.

SVRELAY (v2, SGLANG_DV2_SVRELAY=1 with SGLANG_DV2_SVSIM=1): the same kernel also writes the two FutureMap rows the scheduler
would scatter after it, new_seq_lens_buf[future_indices] = new_seq_lens (FutureMap.publish via the worker's on_publish) and
output_tokens_buf[future_indices] = bonus (FutureMap.stash), into a FutureRelayBuffers that the worker offers at init and the
FutureMap adopts (the DSPark POST_FOLD mechanism, overlap_utils.py). The host then marks the step's new_seq_lens and
next_draft_input.bonus_tokens as published, so publish / stash skip their two index_put launches. Rows are exactly the
on_publish partial's future_indices tensor; the relay engages only when that partial is the adopted FutureMap's publish and the
batch has no beam tail. Same int64 values to the same rows, written earlier on the same stream.
The real accept path (served traffic, no simulator) gets the same relay from dv2_svrelay_add: when the accept leaves
new_seq_lens None, one kernel does the worker's add (prefix + commit) and writes the two rows, so the saving is not a simulator
artifact (E-4, the 12-02 05:04 JKP ruling): both modes skip the same two scatters.

v3 (dv2 DV2R233.15, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; two more default-off words, both read only on this
path, so the served real-accept path is untouched). They cut the simulator's own excess over the real path (the real T=1 accept
needs no target argmax): in situ (R24 ALLF2 PROFs10, 8 ranks, M) step 3 costs 9.3-10.1 us a call (one program a row, 10 serial
4096-column blocks) and step 4's NCCL AllGather 10.8-11.1 us for its last arriver (protocol, start spread 1.9 us).
  - SGLANG_DV2_SVSIM_SPLIT=1: step 3 as one program a (row, 4096-column block), each running exactly one iteration of
    softcap_row_argmax's loop body (same BLOCK_SIZE 4096, num_warps 8, same mask / softcap / -inf / tie_break_left max), then a
    1-warp program a row that replays the served loop's strict '>' over the blocks in order (best -inf, index 0). Same bits as
    deferred_local_argmax by construction (the unit checks rand / tie / NaN / -inf / +inf / softcap / partial-width rows).
  - SGLANG_DV2_SVSIM_LAM=1: step 4 through this module's OWN dv2_svlam.Dv2SvLam instance (one per group object; max_words 1024;
    built collectively at the first eager call on every rank of the group, never under capture), out[r] = rank r's [bs, 2]
    bytes as all_gather_into_tensor. Separate buffer and device epoch from the svport wire's instance, so the wire's
    call pairing is unchanged; this instance's calls pair by count, and the call is rank-uniform for the same reason the NCCL
    call it replaces must be (coverage reads shapes / dtypes only; every rank of the attn-TP group runs the same batch).
    Every call is on the worker's current stream inside _accept_block (no stream context there), which the SVLAM reuse (WAR)
    argument needs. Declines (NCCL, rank-uniform) when the group's world is not 4 (SGLANG_TEST_DV2_SVSIM_LAM_WORLD changes it
    for smokes ONLY), the build is not accepted on every rank, or the tensor does not fit.
Log lines: 'DV2_SVSIM SPLIT ON block=4096 warps=8' once a process; 'DV2_SVSIM LAM ON world=.. max_words=.. grank0=.. ranks=..'
or 'DV2_SVSIM LAM DECLINED reason=..' once a group (its first rank); SGLANG_DV2_SVSIM_LOG_CALLS=1 adds one 'DV2_SVSIM CALL'
line a (bs, path) on every rank.
"""
import functools
import logging
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice  # v3: the softcap form of the split argmax (as softcap_row_argmax)

DV2_SVSIM =os.environ.get("SGLANG_DV2_SVSIM", "0").strip() == "1"
DV2_SVRELAY = os.environ.get("SGLANG_DV2_SVRELAY", "0").strip() == "1"
# Unit mutants only: 1 = rank ties go to the LAST maximal rank; 2 = argmax of the next row (fa + 1); 3 = new_seq_lens from the
# accept length (p + fa); 4 = out_tokens past the forced position are not zeroed; 5 = relay row + 1; 6 = stale relay (relay
# stores skipped, published flags still set); 7 = relay stores through an int32 view; v3: 8 = SPLIT combine lets a later block
# win ties ('>='); 9 = the gathered [world, bs, 2] read with rank and row axes swapped.
_MUT = int(os.environ.get("SGLANG_DV2_SVSIM_MUT", "0"))
_LPM = None
_RELAY = None  # the FutureRelayBuffers this process offered (dv2_svsim_offer_relay)
_SAID = set()
_log = logging.getLogger(__name__)
RELAY_STEPS = 0  # steps whose kernel wrote the relay rows (unit / logs)


def _say_once(tag, msg, *args):
    if tag not in _SAID:
        _SAID.add(tag)
        _log.warning(msg, *args)


# ---- v3 (DV2R233.15): SPLIT and LAM (module doc) ----
DV2_SVSIM_SPLIT = os.environ.get("SGLANG_DV2_SVSIM_SPLIT", "0").strip() == "1"
DV2_SVSIM_LAM = os.environ.get("SGLANG_DV2_SVSIM_LAM", "0").strip() == "1"
_LOG_CALLS = os.environ.get("SGLANG_DV2_SVSIM_LOG_CALLS", "0").strip() == "1"
_LAM_WORLD = int(os.environ.get("SGLANG_TEST_DV2_SVSIM_LAM_WORLD", "4") or 4)  # smokes only; the served form is 4
_LAM_MAX_WORDS = 1024
_LAMS = {}  # id(group) -> Dv2SvLam (or None = declined without a build)
_SPLIT_BLOCK, _SPLIT_WARPS = 4096, 8  # = softcap_row_argmax's BLOCK_SIZE / num_warps (same per-block code = same bits)
STATS3 = {"split_calls": 0, "lam_calls": 0, "nccl_calls": 0}
_SEEN_CALLS = set()


@triton.jit
def _dv2_svsim_split_blk_kernel(logits_ptr, pv_ptr, pi_ptr, row_stride, valid_width, nblk, softcapping_value,
                                HAS_SOFTCAP: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # one iteration of softcap_row_argmax's loop body, for block j = program_id(1) of row program_id(0)
    row = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    start = j * BLOCK_SIZE
    cols = start + tl.arange(0, BLOCK_SIZE)
    mask = cols < valid_width
    x = tl.load(logits_ptr + row * row_stride + cols, mask=mask, other=0.0)
    x = x.to(tl.float32)
    if HAS_SOFTCAP:
        x = x / softcapping_value
        x = libdevice.tanh(x)
        x = x * softcapping_value
    x = tl.where(mask, x, -float("inf"))
    block_val, block_idx = tl.max(x, axis=0, return_indices=True, return_indices_tie_break_left=True)
    tl.store(pv_ptr + row * nblk + j, block_val)
    tl.store(pi_ptr + row * nblk + j, start + block_idx)


@triton.jit
def _dv2_svsim_split_comb_kernel(pv_ptr, pi_ptr, out_ptr, nblk, col_offset, MUT: tl.constexpr):
    # the served loop's carry over the blocks, in order: a later block wins only when strictly greater
    row = tl.program_id(0).to(tl.int64)
    best_val = -float("inf")
    best_idx = 0
    for j in range(0, nblk):
        v = tl.load(pv_ptr + row * nblk + j)
        i = tl.load(pi_ptr + row * nblk + j)
        if MUT == 8:
            take = v >= best_val  # unit mutant: a later block wins ties
        else:
            take = v > best_val
        best_idx = tl.where(take, i, best_idx)
        best_val = tl.where(take, v, best_val)
    tl.store(out_ptr + row * 2, best_val)
    tl.store(out_ptr + row * 2 + 1, (best_idx + col_offset).to(tl.float32))


def dv2_svsim_local_argmax(lp, rows, mut=None):
    """Step 3: LogitsProcessor.deferred_local_argmax(rows) (fp32 [rows, 2]: max, global index), split form under
    SGLANG_DV2_SVSIM_SPLIT (same col_offset / valid_width / softcap as the served method)."""
    if not DV2_SVSIM_SPLIT:
        return lp.deferred_local_argmax(rows)
    mut = _MUT if mut is None else mut
    group = _group(lp)
    shard_width = int(rows.shape[1])
    col_offset = int(group.rank_in_group) * shard_width
    valid = max(0, min(shard_width, int(lp.vocab_size) - col_offset))
    softcap = lp.final_logit_softcapping
    assert rows.dtype in (torch.float32, torch.bfloat16, torch.float16)
    assert rows.stride(1) == 1
    assert col_offset + shard_width < 2**24
    n = int(rows.shape[0])
    nblk = triton.cdiv(valid, _SPLIT_BLOCK)
    out = torch.empty(n, 2, dtype=torch.float32, device=rows.device)
    pv = torch.empty(max(n * nblk, 1), dtype=torch.float32, device=rows.device)
    pi = torch.empty(max(n * nblk, 1), dtype=torch.int32, device=rows.device)
    if n:
        if nblk:
            _dv2_svsim_split_blk_kernel[(n, nblk)](rows, pv, pi, rows.stride(0), valid, nblk, softcap or 1.0,
                                                   HAS_SOFTCAP=bool(softcap), BLOCK_SIZE=_SPLIT_BLOCK, num_warps=_SPLIT_WARPS)
        _dv2_svsim_split_comb_kernel[(n,)](pv, pi, out, nblk, col_offset, MUT=mut, num_warps=1)
    STATS3["split_calls"] += 1
    _say_once("split_on", "DV2_SVSIM SPLIT ON block=%d warps=%d", _SPLIT_BLOCK, _SPLIT_WARPS)
    return out


def _lam_say(group, tag, msg, *args):
    key = (tag, id(group))
    if key in _SAID:
        return
    _SAID.add(key)
    if int(group.rank_in_group) == 0:
        try:
            import torch.distributed as dist  # noqa: PLC0415

            grank = dist.get_rank() if dist.is_initialized() else 0
        except Exception:  # noqa: BLE001
            grank = -1
        _log.warning(msg + " grank0=%d ranks=%s", *args, grank, list(getattr(group, "ranks", [])))


def _svsim_lam(group, dev):
    """This module's SVLAM instance for `group` when SGLANG_DV2_SVSIM_LAM is on and its build was accepted on every rank,
    else None (NCCL). Every answer is rank-uniform (world size, capture state at the same call, voted build)."""
    if not DV2_SVSIM_LAM or int(group.world_size) < 2:
        return None
    key = id(group)
    if key in _LAMS:
        inst = _LAMS[key]
        return inst if (inst is not None and inst.ok) else None
    ws = int(group.world_size)
    if ws != _LAM_WORLD:
        _LAMS[key] = None
        _lam_say(group, "lam_off", "DV2_SVSIM LAM DECLINED reason=world=%d, served form is world=%d on one host (NCCL)", ws,
                 _LAM_WORLD)
        return None
    if torch.cuda.is_current_stream_capturing():
        _lam_say(group, "lam_defer", "DV2_SVSIM LAM DEFERRED (call under graph capture; NCCL for it)")
        return None
    from sglang.kernels.ops.speculative import dv2_svlam as _lm  # noqa: PLC0415

    inst = _lm.Dv2SvLam(group.device_group, int(group.rank_in_group), ws, dev, max_words=_LAM_MAX_WORDS)
    _LAMS[key] = inst
    if inst.ok:
        _lam_say(group, "lam_on", "DV2_SVSIM LAM ON world=%d max_words=%d deadline_s=%.0f", inst.world, inst.max_words,
                 inst.deadline_ns / 1e9)
    else:
        _lam_say(group, "lam_off", "DV2_SVSIM LAM DECLINED reason=%s (NCCL)", inst.decline)
    return inst if inst.ok else None


def dv2_svsim_gather(group, local, mut=None):
    """Step 4: [world, bs, 2] with out[r] = rank r's local, by SVLAM under SGLANG_DV2_SVSIM_LAM, else NCCL as v2."""
    mut = _MUT if mut is None else mut
    lam = _svsim_lam(group, local.device)
    if lam is not None and lam.fits(local):
        gathered = lam.gather(local)
        STATS3["lam_calls"] += 1
        path = "lam"
    else:
        gathered = torch.empty((group.world_size,) + tuple(local.shape), dtype=local.dtype, device=local.device)
        group.all_gather_into_tensor(gathered.view(-1, 2), local)
        STATS3["nccl_calls"] += 1
        path = "nccl"
    if mut == 9:  # unit mutant: the rank axis read as the row axis
        gathered = gathered.transpose(0, 1).contiguous().view(gathered.shape)
    if _LOG_CALLS and (int(local.shape[0]), path) not in _SEEN_CALLS:
        _SEEN_CALLS.add((int(local.shape[0]), path))
        _log.warning("DV2_SVSIM CALL bs=%d path=%s split=%d pid=%d", int(local.shape[0]), path, int(DV2_SVSIM_SPLIT),
                     os.getpid())
    return gathered


@triton.jit(do_not_specialize=["world", "bs", "cand_stride", "out_stride", "block_size", "fa"])
def _dv2_svsim_kernel(
    g_ptr, cand_ptr, acc_ptr, commit_ptr, bonus_ptr, out_ptr, prefix_ptr, nsl_ptr, rows_ptr, rel_nsl_ptr, rel_out_ptr,
    world, bs, cand_stride, out_stride, block_size, fa,
    BLOCK: tl.constexpr, MUT: tl.constexpr, RELAY: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    # gathered is [world, bs, 2] fp32, contiguous: (row max, global vocab index as fp32) per rank.
    bv = tl.load(g_ptr + r * 2)
    bi = tl.load(g_ptr + r * 2 + 1)
    for k in range(1, world):
        off = (k * bs + r) * 2
        v = tl.load(g_ptr + off)
        i = tl.load(g_ptr + off + 1)
        if MUT == 1:
            take = ((v != v) | (v >= bv)) & (bv == bv)
        else:
            # a later rank wins only when strictly greater, or NaN over a non-NaN best (first NaN wins)
            take = ((v != v) | (v > bv)) & (bv == bv)
        bv = tl.where(take, v, bv)
        bi = tl.where(take, i, bi)
    fc = fa + 1
    tl.store(acc_ptr + r, fa.to(acc_ptr.dtype.element_ty))
    tl.store(commit_ptr + r, fc.to(commit_ptr.dtype.element_ty))
    b = bi.to(tl.int64).to(bonus_ptr.dtype.element_ty)
    tl.store(bonus_ptr + r, b)
    s = tl.arange(0, BLOCK)
    m = s < block_size
    nxt = tl.load(cand_ptr + r * cand_stride + s + 1, mask=m & (s < fa), other=0)
    ot = out_ptr.dtype.element_ty
    val = tl.where(s < fa, nxt.to(ot), tl.where(s == fa, b.to(ot), tl.zeros([BLOCK], dtype=ot)))
    if MUT == 4:
        tl.store(out_ptr + r * out_stride + s, val, mask=m & (s <= fa))
    else:
        tl.store(out_ptr + r * out_stride + s, val, mask=m)
    p = tl.load(prefix_ptr + r)
    if MUT == 3:
        nv = (p + fa.to(p.dtype)).to(nsl_ptr.dtype.element_ty)
    else:
        nv = (p + fc.to(p.dtype)).to(nsl_ptr.dtype.element_ty)
    tl.store(nsl_ptr + r, nv)
    if RELAY:
        # FutureMap.publish: new_seq_lens_buf[rows] = new_seq_lens.to(int64); FutureMap.stash: output_tokens_buf[rows] =
        # next_draft_input.bonus_tokens (= bonus.to(int64)).
        row = tl.load(rows_ptr + r).to(tl.int64)
        if MUT == 5:
            row = row + 1
        tl.store(rel_nsl_ptr + row, nv.to(tl.int64).to(rel_nsl_ptr.dtype.element_ty))
        tl.store(rel_out_ptr + row, b.to(tl.int64).to(rel_out_ptr.dtype.element_ty))


def dv2_svsim_combine_write(gathered, candidates, accept_len, commit_lens, bonus, out_tokens, prefix_lens, new_seq_lens_out,
                            forced_commit_len, mut=None, relay=None):
    """Step 5 alone (the unit drives it directly on synthetic rank rows). gathered: fp32 [world, bs, 2] contiguous.
    relay: None or (FutureRelayBuffers-like with .new_seq_lens / .output_tokens int64, rows int32 / int64 [bs] contiguous).
    Returns True when the kernel wrote the relay rows."""
    mut = _MUT if mut is None else mut
    world, bs = int(gathered.shape[0]), int(gathered.shape[1])
    block = int(candidates.shape[1])
    on = relay is not None and mut != 6
    if on:
        rb, rows = relay
        rel_nsl, rel_out = rb.new_seq_lens, rb.output_tokens
        if mut == 7:
            rel_nsl, rel_out = rel_nsl.view(torch.int32), rel_out.view(torch.int32)
    else:
        rows, rel_nsl, rel_out = new_seq_lens_out, new_seq_lens_out, new_seq_lens_out  # unused (RELAY constexpr 0)
    if bs:
        _dv2_svsim_kernel[(bs,)](
            gathered, candidates, accept_len, commit_lens, bonus, out_tokens, prefix_lens, new_seq_lens_out, rows, rel_nsl,
            rel_out, world, bs, candidates.stride(0), out_tokens.stride(0), block, int(forced_commit_len) - 1,
            BLOCK=triton.next_power_of_2(block), MUT=mut, RELAY=1 if on else 0, num_warps=1,
        )
    return on


def _group(lp):
    """The group LogitsProcessor.deferred_argmax gathers over (the same module binding of get_parallel it uses)."""
    global _LPM
    if _LPM is None:
        from sglang.srt.layers import logits_processor as m  # noqa: PLC0415

        _LPM = m
    par = _LPM.get_parallel()
    return par.attn_tp_group if lp.use_attn_tp_group else par.tp_group


def dv2_svsim_covered(*, verify_shard, candidates, accept_len, commit_lens, bonus, out_tokens, prefix_lens):
    if verify_shard is None or prefix_lens is None or candidates is None:
        return False
    if not (candidates.is_cuda and candidates.dim() == 2 and candidates.stride(1) == 1):
        return False
    bs, block = candidates.shape
    return bool(
        bs > 0
        and block >= 1
        and verify_shard.is_cuda
        and verify_shard.dim() == 2
        and verify_shard.stride(1) == 1
        and verify_shard.shape[0] == bs * block
        and verify_shard.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and out_tokens.dim() == 2
        and out_tokens.stride(1) == 1
        and tuple(out_tokens.shape) == (bs, block)
        and accept_len.is_contiguous()
        and accept_len.numel() == bs
        and commit_lens.is_contiguous()
        and commit_lens.numel() == bs
        and bonus.is_contiguous()
        and bonus.numel() == bs
        and prefix_lens.dim() == 1
        and prefix_lens.is_contiguous()
        and prefix_lens.numel() == bs
    )


def dv2_svsim_accept(*, lp, verify_shard, candidates, accept_len, commit_lens, bonus, out_tokens, prefix_lens, draw, mut=None,
                     relay=None):
    """Returns new_seq_lens (prefix_lens + forced commit) when covered, else None WITHOUT drawing. ``draw`` returns the forced
    commit length (one host RNG draw). ``lp`` is the target LogitsProcessor (its deferred_local_argmax and group choice).
    ``relay`` is dv2_svsim_relay_rows's answer for this step (None: no relay)."""
    global RELAY_STEPS
    mut = _MUT if mut is None else mut
    if not dv2_svsim_covered(verify_shard=verify_shard, candidates=candidates, accept_len=accept_len, commit_lens=commit_lens,
                             bonus=bonus, out_tokens=out_tokens, prefix_lens=prefix_lens):
        return None
    bs, block = candidates.shape
    fc = int(draw())
    if not 1 <= fc <= block:
        raise RuntimeError(f"SVSIM: forced commit length {fc} outside [1, {block}]")
    fa = fc - 1
    col = min(fa + 1, block - 1) if mut == 2 else fa
    rows = verify_shard[col::block]
    local = dv2_svsim_local_argmax(lp, rows, mut=mut)  # v3: lp.deferred_local_argmax(rows) unless SGLANG_DV2_SVSIM_SPLIT
    group = _group(lp)
    gathered = dv2_svsim_gather(group, local, mut=mut)  # v3: the v2 all_gather_into_tensor unless SGLANG_DV2_SVSIM_LAM
    nsl = torch.empty_like(prefix_lens)
    rel = None
    if relay is not None:
        rb, rrows = relay
        if int(rrows.numel()) == bs and rrows.device == candidates.device:
            rel = relay
        else:
            _say_once("rowsize", "DV2_SVRELAY SKIP rows=%d bs=%d (no relay this step)", int(rrows.numel()), bs)
    dv2_svsim_combine_write(gathered, candidates, accept_len, commit_lens, bonus, out_tokens, prefix_lens, nsl, fc, mut=mut,
                            relay=rel)
    if rel is not None:
        # the step's new_seq_lens object: FutureMap.publish skips its scatter for it; dv2_svsim_relay_bonus marks the bonus
        rel[0].published_seq_lens = nsl
        rel[0].dv2_relayed = nsl
        RELAY_STEPS += 1
        _say_once("engaged", "DV2_SVRELAY ENGAGED rows=%d pid=%d", bs, os.getpid())
    return nsl


@triton.jit
def _dv2_svrelay_add_kernel(prefix_ptr, commit_ptr, bonus_ptr, nsl_ptr, rows_ptr, rel_nsl_ptr, rel_out_ptr, bs,
                            BLOCK: tl.constexpr, MUT: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < bs
    p = tl.load(prefix_ptr + i, mask=m, other=0)
    c = tl.load(commit_ptr + i, mask=m, other=0)
    # the worker's add: prefix_lens + commit_lens.to(prefix_lens.dtype)
    nv = (p + c.to(p.dtype)).to(nsl_ptr.dtype.element_ty)
    tl.store(nsl_ptr + i, nv, mask=m)
    if MUT != 6:
        b = tl.load(bonus_ptr + i, mask=m, other=0)
        row = tl.load(rows_ptr + i, mask=m, other=0).to(tl.int64)
        if MUT == 5:
            row = row + 1
        tl.store(rel_nsl_ptr + row, nv.to(tl.int64).to(rel_nsl_ptr.dtype.element_ty), mask=m)
        tl.store(rel_out_ptr + row, b.to(tl.int64).to(rel_out_ptr.dtype.element_ty), mask=m)


def dv2_svrelay_add(prefix_lens, commit_lens, bonus, relay, mut=None):
    """The real accept path (no simulator, or a simulator form that leaves new_seq_lens None): the worker's add
    new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype) and the two FutureMap rows in one launch. Returns
    new_seq_lens, or None when not covered (the caller keeps its add, publish and stash)."""
    global RELAY_STEPS
    if relay is None:
        return None
    mut = _MUT if mut is None else mut
    rb, rows = relay
    ints = (torch.int32, torch.int64)
    bs = int(prefix_lens.numel()) if torch.is_tensor(prefix_lens) else -1
    ok = (
        bs > 0
        and torch.is_tensor(commit_lens)
        and torch.is_tensor(bonus)
        and prefix_lens.is_cuda
        and prefix_lens.dim() == 1
        and prefix_lens.is_contiguous()
        and prefix_lens.dtype in ints
        and commit_lens.is_contiguous()
        and commit_lens.numel() == bs
        and commit_lens.dtype in ints
        and bonus.is_contiguous()
        and bonus.numel() == bs
        and bonus.dtype in ints
        and int(rows.numel()) == bs
        and commit_lens.device == prefix_lens.device
        and bonus.device == prefix_lens.device
        and rows.device == prefix_lens.device
    )
    if not ok:
        _say_once("addskip", "DV2_SVRELAY SKIP add (not covered; stock add, publish and stash)")
        return None
    nsl = torch.empty_like(prefix_lens)
    rel_nsl, rel_out = rb.new_seq_lens, rb.output_tokens
    if mut == 7:
        rel_nsl, rel_out = rel_nsl.view(torch.int32), rel_out.view(torch.int32)
    blk = 128
    _dv2_svrelay_add_kernel[(triton.cdiv(bs, blk),)](
        prefix_lens, commit_lens, bonus, nsl, rows, rel_nsl, rel_out, bs, BLOCK=blk, MUT=mut, num_warps=4,
    )
    rb.published_seq_lens = nsl
    rb.dv2_relayed = nsl
    RELAY_STEPS += 1
    _say_once("engaged_add", "DV2_SVRELAY ENGAGED ADD rows=%d pid=%d", bs, os.getpid())
    return nsl


def dv2_svsim_offer_relay(req_pool_size, device):
    """Worker init (before the scheduler builds its FutureMap): offer a FutureRelayBuffers the FutureMap adopts when its
    req_pool_size matches. No-op unless SGLANG_DV2_SVSIM and SGLANG_DV2_SVRELAY are both on."""
    global _RELAY
    if not (DV2_SVSIM and DV2_SVRELAY):
        return None
    from sglang.srt.managers.overlap_utils import FutureRelayBuffers, offer_future_relay_buffers  # noqa: PLC0415

    _RELAY = FutureRelayBuffers(req_pool_size=int(req_pool_size), device=device)
    _RELAY.dv2_relayed = None
    offer_future_relay_buffers(_RELAY)
    _say_once("offered", "DV2_SVRELAY OFFERED req_pool_size=%d pid=%d", int(req_pool_size), os.getpid())
    return _RELAY


def dv2_svsim_relay_rows(on_publish, batch):
    """At the decode verify site, before the accept: clear this process's relay flags, then return (relay, rows) when the
    step may relay (rows = the on_publish partial's future_indices tensor), else None."""
    r = _RELAY
    if r is None:
        return None
    r.published_seq_lens = None
    r.published_bonus = None
    r.dv2_relayed = None
    if not DV2_SVRELAY:
        return None
    if not r.adopted:
        _say_once("notadopted", "DV2_SVRELAY NOT_ADOPTED (the FutureMap did not adopt the offered relay; stock scatter)")
        return None
    if not isinstance(on_publish, functools.partial) or on_publish.keywords or len(on_publish.args) != 1:
        return None
    fn = on_publish.func
    if getattr(fn, "__name__", "") != "publish" or getattr(getattr(fn, "__self__", None), "_relay", None) is not r:
        return None
    if getattr(batch, "beam_tail", None) is not None:
        return None
    rows = on_publish.args[0]
    if not (torch.is_tensor(rows) and rows.is_cuda and rows.dim() == 1 and rows.dtype in (torch.int32, torch.int64)
            and rows.is_contiguous()):
        return None
    _say_once("adopted", "DV2_SVRELAY ADOPTED pid=%d", os.getpid())
    return (r, rows)


def dv2_svsim_relay_bonus(next_draft_input, new_seq_lens):
    """Before the worker returns: when this step's kernel wrote the relay rows for exactly this new_seq_lens object, mark
    next_draft_input.bonus_tokens as stashed (FutureMap.stash then skips its scatter)."""
    r = _RELAY
    if r is None:
        return
    if r.dv2_relayed is not None and r.dv2_relayed is new_seq_lens:
        r.published_bonus = next_draft_input.bonus_tokens
    r.dv2_relayed = None
