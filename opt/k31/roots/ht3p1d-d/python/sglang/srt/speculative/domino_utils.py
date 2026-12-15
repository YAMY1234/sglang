from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn


def _domino_gru_cell(
    prefix_gru: nn.GRU, input: torch.Tensor, hidden: torch.Tensor
) -> torch.Tensor:
    """Run one feedback token without cuDNN's per-call weight packing."""
    return torch.ops.aten.gru_cell.default(
        input,
        hidden,
        prefix_gru.weight_ih_l0,
        prefix_gru.weight_hh_l0,
        prefix_gru.bias_ih_l0 if prefix_gru.bias else None,
        prefix_gru.bias_hh_l0 if prefix_gru.bias else None,
    )


# A full-vocab gather is one collective; the candidate pool takes four
# all-gathers and an all-reduce. Eager stays launch bound until the gathered
# logits are large, while a captured graph pays only GPU time.
_DOMINO_TP_FULL_BASE_LOGITS_MAX_BYTES = 96 * 1024 * 1024


def _domino_prefers_tp_candidate_pool(
    *, batch_size: int, full_base_logits_bytes: int, in_cuda_graph: bool
) -> bool:
    if in_cuda_graph:
        return batch_size > 1
    return full_base_logits_bytes > _DOMINO_TP_FULL_BASE_LOGITS_MAX_BYTES


def _domino_tp_first_ids(
    local_logits: torch.Tensor,
    *,
    org_vocab_start: int,
    num_org: int,
    tp_group,
) -> torch.Tensor:
    """Select the full-vocab first argmax from contiguous vocab shards."""
    local_max, local_arg = torch.max(local_logits[:, :num_org], dim=-1)
    local_ids = local_arg.to(torch.int64) + int(org_vocab_start)
    tp_size = int(tp_group.world_size)
    batch_size = int(local_logits.shape[0])
    gathered_max = torch.empty(
        (tp_size * batch_size,), dtype=local_max.dtype, device=local_max.device
    )
    gathered_ids = torch.empty(
        (tp_size * batch_size,), dtype=torch.int64, device=local_max.device
    )
    tp_group.all_gather_into_tensor(gathered_max, local_max.contiguous())
    tp_group.all_gather_into_tensor(gathered_ids, local_ids.contiguous())
    gathered_max = gathered_max.view(tp_size, batch_size)
    gathered_ids = gathered_ids.view(tp_size, batch_size)
    best_rank = torch.argmax(gathered_max, dim=0, keepdim=True)
    return torch.gather(gathered_ids, 0, best_rank).squeeze(0)


def _topk_unsorted(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk(scores, k, dim=-1, sorted=False)``, element for element."""
    if scores.is_cuda:
        from sglang.kernels.ops.speculative.domino_corrector import corrector_topk

        out = corrector_topk(scores, k)
        if out is not None:
            return out
    return torch.topk(scores, k=k, dim=-1, sorted=False)


def _pool_max(logits: torch.Tensor) -> torch.Tensor:
    """[batch, steps, vocab] -> [batch, vocab]: the max over a block's steps."""
    if logits.is_cuda:
        from sglang.kernels.ops.speculative.domino_corrector import corrector_pool_max

        return corrector_pool_max(logits)
    return logits.amax(dim=1)


def _all_gather_candidates(
    scores: torch.Tensor,
    positions: torch.Tensor,
    *,
    tp_group,
    local_vocab_size: int,
    org_vocab_start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every shard's [batch, K] top-K scores and global ids, [tp * batch, K] rank-major."""
    tp_size = int(tp_group.world_size)
    rows, local_k = scores.shape
    if scores.element_size() != 2 or local_vocab_size > 1 << 16:
        gathered_scores = scores.new_empty((tp_size * rows, local_k))
        gathered_ids = torch.empty(
            (tp_size * rows, local_k), dtype=torch.int64, device=scores.device
        )
        tp_group.all_gather_into_tensor(gathered_scores, scores.contiguous())
        tp_group.all_gather_into_tensor(
            gathered_ids, positions.to(torch.int64) + int(org_vocab_start)
        )
        return gathered_scores, gathered_ids
    # One collective: each candidate's 16-bit local position, then its 16-bit score.
    packed = torch.stack((positions.to(torch.int16), scores.view(torch.int16)), dim=-1)
    gathered = torch.empty(
        (tp_size * rows, local_k), dtype=torch.int32, device=scores.device
    )
    tp_group.all_gather_into_tensor(gathered, packed.view(torch.int32).squeeze(-1))
    halves = gathered.view(torch.int16).view(tp_size, rows, local_k, 2)
    # Shard r starts at r * local_vocab_size (validate_domino_runtime checks it).
    starts = torch.arange(
        0, tp_size * local_vocab_size, local_vocab_size, device=scores.device
    )
    gathered_ids = (halves[..., 0].to(torch.int64) & 0xFFFF) + starts[:, None, None]
    return (
        halves[..., 1].view(scores.dtype).reshape(tp_size * rows, local_k),
        gathered_ids.view(tp_size * rows, local_k),
    )


def _domino_tp_candidate_state(
    local_feedback_logits: torch.Tensor,
    *,
    candidate_pool_size: int,
    org_vocab_start: int,
    num_org: int,
    tp_group,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build one strict global candidate pool from vocab-sharded base logits."""
    num_steps, batch_size, local_vocab_size = local_feedback_logits.shape
    tp_size = int(tp_group.world_size)
    local_k = min(int(candidate_pool_size), int(local_vocab_size))
    if int(candidate_pool_size) > tp_size * local_k:
        raise ValueError("Domino TP shards do not cover the requested candidate pool.")

    pool_scores = _pool_max(local_feedback_logits.transpose(0, 1))
    if num_org < local_vocab_size:
        pool_scores[:, num_org:].fill_(float("-inf"))
    local_scores, local_positions = _topk_unsorted(pool_scores, local_k)
    gathered_scores, gathered_ids = _all_gather_candidates(
        local_scores,
        local_positions,
        tp_group=tp_group,
        local_vocab_size=local_vocab_size,
        org_vocab_start=org_vocab_start,
    )
    gathered_scores = (
        gathered_scores.view(tp_size, batch_size, local_k)
        .permute(1, 0, 2)
        .reshape(batch_size, tp_size * local_k)
    )
    gathered_ids = (
        gathered_ids.view(tp_size, batch_size, local_k)
        .permute(1, 0, 2)
        .reshape(batch_size, tp_size * local_k)
    )
    global_positions = _topk_unsorted(gathered_scores, int(candidate_pool_size))[1]
    candidate_ids = torch.gather(gathered_ids, 1, global_positions).contiguous()

    owned = (candidate_ids >= int(org_vocab_start)) & (
        candidate_ids < int(org_vocab_start + num_org)
    )
    local_positions = (candidate_ids - int(org_vocab_start)).clamp(
        0, max(num_org - 1, 0)
    )
    candidate_base = torch.gather(
        local_feedback_logits.transpose(0, 1),
        2,
        local_positions[:, None, :].expand(-1, num_steps, -1),
    )
    # Each global candidate is owned by exactly one vocab shard, so SUM
    # reconstructs its base logit without gathering the full vocabulary.
    candidate_base.masked_fill_(~owned[:, None, :], 0)
    candidate_base = tp_group.all_reduce(candidate_base.contiguous())
    return candidate_ids, candidate_base.transpose(0, 1)



# dv2 DPOOL1 (DV2R131.2, 12-01, Claude Code; default off). SGLANG_DV2_DPOOL=1: the pooled TP branch of corrector_unary_scores sends
# each unary slot's local (max, position) in the candidate pool's packed int32 all-gather (16-bit position | 16-bit score, the
# packing _all_gather_candidates uses), so it makes one all-gather instead of 1 + 2 per unary slot. After the gather it runs the
# served torch ops on the same bits, so the outputs equal the served path bit for bit (unit: dv2 kit dpool1). It declines (served
# path, one DV2_DPOOL DECLINED line) when the packed form does not apply.
_DV2_DPOOL_WORD = os.environ.get("SGLANG_DV2_DPOOL", "0").strip()
_DV2_DPOOL = _DV2_DPOOL_WORD in ("1", "2")
_DV2_DPOOL2 = _DV2_DPOOL_WORD == "2"  # dv2 DPOOL2 (DV2R131.3): fused kernels, see _dv2_dpool2_fused
from sglang.srt.speculative import dv2_candout as _dv2_candout  # dv2 CANDOUT v0.1 (SGLANG_DV2_CANDOUT, default off)
_DV2_DPOOL_SAID = set()


def _dv2_dpool_say(msg: str) -> None:
    if msg not in _DV2_DPOOL_SAID:
        _DV2_DPOOL_SAID.add(msg)
        print(msg, flush=True)


# dv2 DPOOL2 (DV2R131.3, 12-01, Claude Code; SGLANG_DV2_DPOOL=2). The unit swaps this module reference for its mutants.
_DV2_DPOOL_KMOD = None


def _dv2_dpool2_kmod():
    global _DV2_DPOOL_KMOD
    if _DV2_DPOOL_KMOD is None:
        from sglang.kernels.ops.speculative import dv2_dpool as _kmod

        _DV2_DPOOL_KMOD = _kmod
    return _DV2_DPOOL_KMOD


# dv2 DPLAM v0.2 (DV2R233.19 / DV2R233.23, 12-04, Claude Code; default off; VR200 internal; RIG ONLY until the LEAD's
# served-use word). SGLANG_DV2_DPLAM=1: DPOOL2's candidate all-gather (below) through this module's own dv2_lammc.Dv2LamMC
# instance (one per tp_group object; multi-CTA tagged-word Lamport; the same bytes as all_gather_into_tensor). It declines to
# the NCCL gather, rank-uniformly, when the group world is not 4 (SGLANG_TEST_DV2_DPLAM_WORLD changes it for smokes only), when
# the first call comes under graph capture (deferred to the next eager call), when the voted build declines, or when a call
# does not fit max_words (SGLANG_DV2_DPLAM_MAX_WORDS, default 131072 = 64 rows of 2048). Every call of an instance runs on the
# caller's current stream (the reuse argument in dv2_lammc needs one call in flight per rank and the same call sequence on
# every rank). Log: 'DV2_DPLAM ON ..' / 'DV2_DPLAM DECLINED ..' once a group; SGLANG_DV2_DPLAM_LOG_CALLS=1 adds one
# 'DV2_DPLAM CALL bs=.. path=..' line per (bs, path) and process.
# v0.2 detectors (REVIEW_DPLAM R1 part 2 and NEW-2), both off by default and free when off (no kernel is added to any graph):
# - SGLANG_DV2_DPLAM_EPOCHS_TRIGGER=<path>: a daemon thread polls <path> once a second; each time its mtime changes after the
#   instance's build it waits for the device to go idle (torch.cuda.synchronize: a rank still inside a LAM call stays there
#   until that call's deadline trap, so a peer short of calls shows as a missing line, then a trap) and prints
#   'DV2_DPLAM EPOCHS seq= rank= world= grid= md5= v=<runs>x<CTAs>,..' (every CTA's runs; must be identical on every rank).
#   Touch <path> only at a quiet point after boot (no capture, no requests in flight).
# - SGLANG_DV2_DPLAM_SHADOW=1 (check mode, costs one NCCL gather + a compare per call; never a timing arm): every LAM call also
#   runs the NCCL gather of the same send and adds on device, in eager calls and graph replays alike: [0] calls, [1] words
#   compared, [2] words where LAM != NCCL (any nonzero is a bug), [3] words where rank 0's block != rank 1's block (the data
#   differ across ranks, so a rank mispair would show), [4] send words changed since this rank's previous call (the data differ
#   across calls, so a stale read would show). The EPOCHS dump adds 'DV2_DPLAM SHADOW seq= rank= calls= words= diff= xrank=
#   chg= ep0=' (calls must equal ep0, CTA 0's runs). SGLANG_TEST_DV2_DPLAM_SHADOW_PLANT=1 with SGLANG_TEST_DV2_SVLAM=1 (TEST
#   ONLY) adds 1 to word 0 of the NCCL side on rank 1 (the served data stay untouched): diff must then grow by one a call there.
_DV2_DPLAM = os.environ.get("SGLANG_DV2_DPLAM", "0").strip() == "1"
_DV2_DPLAM_WORLD = int(os.environ.get("SGLANG_TEST_DV2_DPLAM_WORLD", "4") or 4)
_DV2_DPLAM_MAXW = int(os.environ.get("SGLANG_DV2_DPLAM_MAX_WORDS", "131072") or 131072)
_DV2_DPLAM_LOG_CALLS = os.environ.get("SGLANG_DV2_DPLAM_LOG_CALLS", "0").strip() == "1"
_DV2_DPLAM_TRIGGER = os.environ.get("SGLANG_DV2_DPLAM_EPOCHS_TRIGGER", "").strip()
_DV2_DPLAM_SHADOW = os.environ.get("SGLANG_DV2_DPLAM_SHADOW", "0").strip() == "1"
_DV2_DPLAM_SHADOW_PLANT = (os.environ.get("SGLANG_TEST_DV2_DPLAM_SHADOW_PLANT", "0").strip() == "1"
                           and os.environ.get("SGLANG_TEST_DV2_SVLAM", "0").strip() == "1")
_DV2_DPLAM_INST = {}  # id(tp_group) -> Dv2LamMC, or None (declined without a build)
_DV2_DPLAM_SEEN = set()
_DV2_DPLAM_DUMPS = []  # this process's EPOCHS / SHADOW dumps (dicts), for units


def _dv2_dplam_dump(inst, seq):
    """One EPOCHS (+ SHADOW) dump of inst after the device is idle; returns the dict it printed."""
    import hashlib

    with torch.cuda.device(inst.ep.device):
        torch.cuda.synchronize()
        v = inst.epochs()
        sh = inst.dv2_shadow.tolist() if getattr(inst, "dv2_shadow", None) is not None else None
    rle, i = [], 0
    while i < len(v):
        j = i
        while j < len(v) and v[j] == v[i]:
            j += 1
        rle.append("%dx%d" % (v[i], j - i))
        i = j
    d = dict(seq=seq, rank=inst.rank, world=inst.world, grid=inst.grid, v=v,
             md5=hashlib.md5(",".join(str(x) for x in v).encode()).hexdigest()[:12], shadow=sh)
    print("DV2_DPLAM EPOCHS seq=%d rank=%d world=%d grid=%d md5=%s v=%s pid=%d"
          % (seq, inst.rank, inst.world, inst.grid, d["md5"], ",".join(rle), os.getpid()), flush=True)
    if sh is not None:
        print("DV2_DPLAM SHADOW seq=%d rank=%d calls=%d words=%d diff=%d xrank=%d chg=%d ep0=%d pid=%d"
              % (seq, inst.rank, sh[0], sh[1], sh[2], sh[3], sh[4], v[0], os.getpid()), flush=True)
    _DV2_DPLAM_DUMPS.append(d)
    return d


def _dv2_dplam_watch(inst, path):
    """Daemon thread: one dump per change of path's mtime after this call (a file that exists now must change first)."""
    import threading
    import time

    def mt():
        try:
            return os.stat(path).st_mtime_ns
        except OSError:
            return None

    def run():
        last, seq = mt(), 0
        while True:
            time.sleep(1.0)
            m = mt()
            if m is None or m == last:
                continue
            last, seq = m, seq + 1
            try:
                _dv2_dplam_dump(inst, seq)
            except Exception as e:  # noqa: BLE001 (a failed dump is reported, never raised into serving)
                print("DV2_DPLAM EPOCHS seq=%d rank=%d FAILED %r" % (seq, inst.rank, e), flush=True)

    threading.Thread(target=run, name="dv2_dplam_epochs", daemon=True).start()


def _dv2_dplam_shadow(inst, tp_group, gathered, send):
    """SHADOW check (see above): NCCL gather of the same send, device counters only (graph-safe, no host sync)."""
    ref = torch.empty_like(gathered)
    tp_group.all_gather_into_tensor(ref, send)
    if _DV2_DPLAM_SHADOW_PLANT and int(tp_group.rank_in_group) == 1:
        ref.view(-1)[:1].add_(1)  # TEST ONLY: the NCCL side only; gathered (served) is untouched
    sh, g, r = inst.dv2_shadow, gathered.view(-1), ref.view(-1)
    s = send.reshape(-1)
    n = s.numel()
    prev = inst.dv2_prev[:n]
    sh[0:1].add_(1)
    sh[1:2].add_(g.numel())
    sh[2:3].add_((g != r).sum())
    sh[3:4].add_((g[:n] != g[n: 2 * n]).sum())
    sh[4:5].add_((s != prev).sum())
    prev.copy_(s)


def _dv2_dplam(tp_group, dev):
    """The DPLAM instance for tp_group, or None (NCCL). Every answer is rank-uniform."""
    if not _DV2_DPLAM:
        return None
    key = id(tp_group)
    if key in _DV2_DPLAM_INST:
        inst = _DV2_DPLAM_INST[key]
        return inst if (inst is not None and inst.ok) else None
    ws = int(tp_group.world_size)
    if ws != _DV2_DPLAM_WORLD:
        _DV2_DPLAM_INST[key] = None
        _dv2_dpool_say("DV2_DPLAM DECLINED reason=world=%d, served form is world=%d (NCCL)" % (ws, _DV2_DPLAM_WORLD))
        return None
    if torch.cuda.is_current_stream_capturing():
        _dv2_dpool_say("DV2_DPLAM DEFERRED (first call under graph capture; NCCL for it)")
        return None
    from sglang.kernels.ops.speculative import dv2_lammc as _lm

    inst = _lm.Dv2LamMC(tp_group.device_group, int(tp_group.rank_in_group), ws, dev, max_words=_DV2_DPLAM_MAXW)
    _DV2_DPLAM_INST[key] = inst
    if inst.ok:
        inst.dv2_shadow = torch.zeros((5,), dtype=torch.int64, device=dev) if _DV2_DPLAM_SHADOW else None
        inst.dv2_prev = torch.zeros((inst.max_words,), dtype=torch.int32, device=dev) if _DV2_DPLAM_SHADOW else None
        _dv2_dpool_say("DV2_DPLAM ON world=%d max_words=%d block=%d grid=%d deadline_s=%.0f"
                       % (inst.world, inst.max_words, inst.block, inst.grid, inst.deadline_ns / 1e9))
        _dv2_dpool_say("DV2_DPLAM V02 shadow=%d plant=%d trigger=%s" % (int(_DV2_DPLAM_SHADOW), int(_DV2_DPLAM_SHADOW_PLANT),
                                                                         _DV2_DPLAM_TRIGGER or "-"))
        if _DV2_DPLAM_TRIGGER:
            _dv2_dplam_watch(inst, _DV2_DPLAM_TRIGGER)
    else:
        _dv2_dpool_say("DV2_DPLAM DECLINED reason=%s (NCCL)" % inst.decline)
    return inst if inst.ok else None


# dv2 PFOLD v0.1 (DV2R335.3, 12-06, Claude Code; DESIGN_DTAIL P2; default off). SGLANG_DV2_PFOLD=1 (with SGLANG_DV2_DPOOL=2): pass
# 1's CTOPK scatter writes the packed send words and pass 2 reads the gathered words in place
# (sglang/kernels/ops/speculative/dv2_pfold.py), so DPOOL2's dpool_pack and dpool_unpack kernels drop out. Same bits (unit: dv2
# kit pfold1). It declines (DPOOL2 as before, one DV2_PFOLD DECLINED line) where it does not apply: a unary slot, or a row the
# CTOPK split does not take.
_DV2_PFOLD = os.environ.get("SGLANG_DV2_PFOLD", "0").strip() == "1"
_DV2_PFOLD_KMOD = None  # the unit swaps this module reference for its mutants


def _dv2_pfold_plan(num_unary: int, local_vocab: int, local_k: int, tp_size: int, pool: int):
    """dv2 PFOLD: the kernel module when the fold applies to this DPOOL2 call, else None."""
    global _DV2_PFOLD_KMOD
    if not _DV2_PFOLD:
        return None
    if _DV2_PFOLD_KMOD is None:
        from sglang.kernels.ops.speculative import dv2_pfold as _pf

        _DV2_PFOLD_KMOD = _pf
    why = _DV2_PFOLD_KMOD.decline_reason(num_unary, local_vocab, local_k, tp_size, pool)
    if why:
        _dv2_dpool_say("DV2_PFOLD DECLINED: " + why)
        return None
    _dv2_dpool_say(
        "DV2_PFOLD ENGAGED local_vocab %d local_k %d tp %d pool %d" % (local_vocab, local_k, tp_size, pool)
    )
    return _DV2_PFOLD_KMOD


def _dv2_dpool2_fused(
    local: torch.Tensor,
    *,
    num_unary_slots: int,
    candidate_pool_size: int,
    org_vocab_start: int,
    num_org: int,
    tp_group,
    local_k: int,
    tp_size: int,
):
    """DPOOL step 2: step 1's one-gather pool with the pack, the post-gather unpack + unary pick and the candidate ownership +
    base gather each in one Triton kernel (sglang/kernels/ops/speculative/dv2_dpool.py). Same bits as step 1 and the served
    path (unit: dv2 kit dpool2), or None (step 1 runs)."""
    batch_size, num_slots, local_vocab_size = local.shape
    if not local.is_cuda or local.dtype != torch.bfloat16 or local.stride(2) != 1:
        _dv2_dpool_say(
            "DV2_DPOOL2 DECLINED: %s %s stride %d" % (local.device.type, local.dtype, local.stride(2))
        )
        return None
    kmod = _dv2_dpool2_kmod()
    _dv2_dpool_say("DV2_DPOOL2 ENGAGED unary %d local_k %d tp %d" % (num_unary_slots, local_k, tp_size))
    if num_unary_slots > 0:
        unary_max, unary_arg = torch.max(local[:, :num_unary_slots, :num_org], dim=-1)
    else:  # dv2 DPOOL3 (DV2R131.13): U = 0 (the served draft): no unary slot to pack
        unary_max = local.new_empty((batch_size, 0))
        unary_arg = torch.empty((batch_size, 0), dtype=torch.int64, device=local.device)
    pool_scores = _pool_max(local[:, num_unary_slots:])
    if num_org < local_vocab_size:
        pool_scores[:, num_org:].fill_(float("-inf"))
    pfk = _dv2_pfold_plan(num_unary_slots, local_vocab_size, local_k, tp_size, int(candidate_pool_size))  # dv2 PFOLD v0.1
    if pfk is not None:  # dv2 PFOLD: pass 1's scatter stores dpool_pack's words (no pack kernel)
        send = pfk.pfold_pack_topk(pool_scores, local_k)
    else:
        local_scores, local_positions = _topk_unsorted(pool_scores, local_k)
        send = kmod.dpool_pack(unary_max, unary_arg, local_scores, local_positions)
    gathered = torch.empty(
        (tp_size * batch_size, send.shape[1]), dtype=torch.int32, device=local.device
    )
    dplam = _dv2_dplam(tp_group, local.device)  # dv2 DPLAM v0.2 (above); None = the NCCL gather as before
    if dplam is not None and dplam.fits(send):
        dplam.gather_into(gathered, send)
        path = "lam"
        if _DV2_DPLAM_SHADOW and send.numel() > 0:  # check mode only: NCCL shadow of the same send, device counters
            _dv2_dplam_shadow(dplam, tp_group, gathered, send)
    else:
        tp_group.all_gather_into_tensor(gathered, send)
        path = "nccl"
    if _DV2_DPLAM_LOG_CALLS and (batch_size, path) not in _DV2_DPLAM_SEEN:
        _DV2_DPLAM_SEEN.add((batch_size, path))
        print("DV2_DPLAM CALL bs=%d path=%s pid=%d" % (batch_size, path, os.getpid()), flush=True)
    if pfk is not None:  # dv2 PFOLD: pass 2 reads the gathered words in place (no unpack kernel); U = 0: no unary pick
        picks = torch.empty((batch_size, 1), dtype=torch.int64, device=local.device)[:, :0]  # dpool_unpack's form at U = 0
        global_positions = pfk.pfold_topk_gathered(
            gathered,
            batch_size=batch_size,
            tp=tp_size,
            num_unary=num_unary_slots,
            local_k=local_k,
            k=int(candidate_pool_size),
        )[1]
    else:
        scores, picks = kmod.dpool_unpack(
            gathered,
            batch_size=batch_size,
            tp=tp_size,
            num_unary=num_unary_slots,
            local_k=local_k,
            local_vocab=local_vocab_size,
        )
        global_positions = _topk_unsorted(scores, int(candidate_pool_size))[1]
    _dv2_own_kw = dict(
        batch_size=batch_size,
        num_unary=num_unary_slots,
        local_k=local_k,
        local_vocab=local_vocab_size,
        org_vocab_start=int(org_vocab_start),
        num_org=int(num_org),
    )
    candidate_ids, candidate_base = kmod.dpool_own(
        gathered,
        global_positions,
        local,
        **_dv2_own_kw,
        **_dv2_candout.own_kwargs(batch_size, int(candidate_pool_size), local.device),  # dv2 CANDOUT ({} unless a dest)
    )
    _dv2_candout.after_own(kmod.dpool_own, gathered, global_positions, local, _dv2_own_kw)  # dv2 CANDOUT CHECK only
    candidate_base = tp_group.all_reduce(candidate_base)
    return picks, candidate_base, candidate_ids


def _dv2_dpool_unary_candidates(
    local: torch.Tensor,
    *,
    num_unary_slots: int,
    candidate_pool_size: int,
    org_vocab_start: int,
    num_org: int,
    tp_group,
):
    """corrector_unary_scores' pooled TP branch with one all-gather, or None (decline: run the served path)."""
    batch_size, num_slots, local_vocab_size = local.shape
    tp_size = int(tp_group.world_size)
    rank = getattr(tp_group, "rank_in_group", None)
    why = None
    if local.element_size() != 2:
        why = "dtype %s" % local.dtype
    elif local_vocab_size > 1 << 16:
        why = "local vocab %d > 65536" % local_vocab_size
    elif rank is None or int(org_vocab_start) != int(rank) * int(local_vocab_size):
        why = "shard start %s != rank %s x %d" % (org_vocab_start, rank, local_vocab_size)
    if why is not None:
        _dv2_dpool_say("DV2_DPOOL DECLINED: " + why)
        return None
    local_k = min(int(candidate_pool_size), int(local_vocab_size))
    if int(candidate_pool_size) > tp_size * local_k:
        raise ValueError("Domino TP shards do not cover the requested candidate pool.")
    _dv2_dpool_say(
        "DV2_DPOOL ENGAGED unary %d local_k %d tp %d local_vocab %d"
        % (num_unary_slots, local_k, tp_size, local_vocab_size)
    )
    if _DV2_DPOOL2:
        dv2_out2 = _dv2_dpool2_fused(
            local,
            num_unary_slots=num_unary_slots,
            candidate_pool_size=candidate_pool_size,
            org_vocab_start=org_vocab_start,
            num_org=num_org,
            tp_group=tp_group,
            local_k=local_k,
            tp_size=tp_size,
        )
        if dv2_out2 is not None:
            return dv2_out2
    # The served _domino_tp_first_ids, up to its two gathers.
    unary = []
    for slot in range(num_unary_slots):
        local_max, local_arg = torch.max(local[:, slot, :num_org], dim=-1)
        unary.append(
            torch.stack((local_arg.to(torch.int16), local_max.view(torch.int16)), dim=-1)
        )
    # The served _domino_tp_candidate_state, up to its gather.
    local_feedback_logits = local[:, num_unary_slots:].transpose(0, 1)
    num_steps = local_feedback_logits.shape[0]
    pool_scores = _pool_max(local_feedback_logits.transpose(0, 1))
    if num_org < local_vocab_size:
        pool_scores[:, num_org:].fill_(float("-inf"))
    local_scores, local_positions = _topk_unsorted(pool_scores, local_k)
    packed = torch.stack(
        (local_positions.to(torch.int16), local_scores.view(torch.int16)), dim=-1
    )
    width = num_unary_slots + local_k
    send = torch.cat([u[:, None, :] for u in unary] + [packed], dim=1)
    gathered = torch.empty(
        (tp_size * batch_size, width), dtype=torch.int32, device=local.device
    )
    tp_group.all_gather_into_tensor(
        gathered, send.contiguous().view(torch.int32).squeeze(-1)
    )
    halves = gathered.view(torch.int16).view(tp_size, batch_size, width, 2)
    starts = torch.arange(
        0, tp_size * local_vocab_size, local_vocab_size, device=local.device
    )
    unary_picks = []
    for slot in range(num_unary_slots):
        gathered_max = halves[:, :, slot, 1].view(local.dtype)
        gathered_uids = (halves[:, :, slot, 0].to(torch.int64) & 0xFFFF) + starts[:, None]
        best_rank = torch.argmax(gathered_max, dim=0, keepdim=True)
        unary_picks.append(torch.gather(gathered_uids, 0, best_rank).squeeze(0))
    cand = halves[:, :, num_unary_slots:]
    gathered_scores = cand[..., 1].view(local.dtype).reshape(tp_size * batch_size, local_k)
    gathered_ids = (
        (cand[..., 0].to(torch.int64) & 0xFFFF) + starts[:, None, None]
    ).view(tp_size * batch_size, local_k)
    # From here the served _domino_tp_candidate_state, verbatim.
    gathered_scores = (
        gathered_scores.view(tp_size, batch_size, local_k)
        .permute(1, 0, 2)
        .reshape(batch_size, tp_size * local_k)
    )
    gathered_ids = (
        gathered_ids.view(tp_size, batch_size, local_k)
        .permute(1, 0, 2)
        .reshape(batch_size, tp_size * local_k)
    )
    global_positions = _topk_unsorted(gathered_scores, int(candidate_pool_size))[1]
    candidate_ids = torch.gather(gathered_ids, 1, global_positions).contiguous()

    owned = (candidate_ids >= int(org_vocab_start)) & (
        candidate_ids < int(org_vocab_start + num_org)
    )
    local_positions = (candidate_ids - int(org_vocab_start)).clamp(
        0, max(num_org - 1, 0)
    )
    candidate_base = torch.gather(
        local_feedback_logits.transpose(0, 1),
        2,
        local_positions[:, None, :].expand(-1, num_steps, -1),
    )
    candidate_base.masked_fill_(~owned[:, None, :], 0)
    candidate_base = tp_group.all_reduce(candidate_base.contiguous())
    # corrector_unary_scores' return of the pooled branch.
    return (
        local.new_zeros((batch_size, 0), dtype=torch.int64)  # dv2 DPOOL3 (DV2R131.13): U = 0 as the served branch
        if not unary_picks
        else torch.stack(unary_picks, dim=1),
        candidate_base,
        candidate_ids,
    )


# dv2 DGPIN-CORR (DV2R132.38, default off; needs SGLANG_DV2_DGPIN=1): the scoring GEMM below runs the head pin that
# dflash_worker_v2 attached for these rows (checked bit for bit against this F.linear at attach), else F.linear.
_DV2_DGPIN_CORR = (
    os.environ.get("SGLANG_DV2_DGPIN", "0") == "1" and os.environ.get("SGLANG_DV2_DGPIN_CORR", "0") == "1"
)


def corrector_unary_scores(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    *,
    tp_group,
    vocab_size: int,
    num_unary_slots: int,
    candidate_pool_size: int,
    in_cuda_graph: bool,
    after_head=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Score a block's draft slots, [batch, slots, hidden], on the vocab-sharded head.

    The first ``num_unary_slots`` slots stay uncorrected and return their exact
    argmax, [batch, num_unary_slots]. The others return their scores over one
    block-shared candidate pool, [batch, corrected slots, K], with the pool's
    token ids, [batch, K], or over the vocabulary with ids None.
    """
    weight = lm_head.weight
    shard = getattr(lm_head, "shard_indices", None)
    if shard is not None:
        weight = weight[: shard.num_org_elements_padded]
    batch_size, num_slots = hidden.shape[:2]
    # As rows: matmul runs a strided 3-D input one request at a time, 1.3 ms
    # against 0.07 ms at batch 32 on B300.
    rows2d = hidden.reshape(batch_size * num_slots, -1)
    local = None
    if _DV2_DGPIN_CORR:
        pin = getattr(lm_head, "_dgpin_head", None)
        if pin is not None and pin.n == int(weight.shape[0]) and pin.w.data_ptr() == weight.data_ptr():
            local = pin.try_run(rows2d)
    if local is None:
        local = F.linear(rows2d, weight)
    if after_head is not None:  # dv2 ROLLWARM v0.2 (DV2R138.3; passed only with SGLANG_DV2_ROLL_WARM=1): fork after the LM head (pin or F.linear)
        after_head()
    local = local.view(batch_size, num_slots, -1)
    num_corrected = num_slots - num_unary_slots
    pool_size = min(candidate_pool_size, vocab_size)
    pooled = num_corrected > 0 and 0 < pool_size < vocab_size
    if (
        pooled
        and tp_group.world_size > 1
        and _domino_prefers_tp_candidate_pool(
            batch_size=batch_size,
            full_base_logits_bytes=num_slots
            * batch_size
            * vocab_size
            * local.element_size(),
            in_cuda_graph=in_cuda_graph,
        )
    ):
        shard_range = dict(
            org_vocab_start=shard.org_vocab_start_index,
            num_org=shard.num_org_elements,
            tp_group=tp_group,
        )
        if _DV2_DPOOL:
            dv2_out = _dv2_dpool_unary_candidates(
                local,
                num_unary_slots=num_unary_slots,
                candidate_pool_size=pool_size,
                org_vocab_start=shard.org_vocab_start_index,
                num_org=shard.num_org_elements,
                tp_group=tp_group,
            )
            if dv2_out is not None:
                return dv2_out
        unary_picks = [
            _domino_tp_first_ids(local[:, slot], **shard_range)
            for slot in range(num_unary_slots)
        ]
        candidate_ids, scores = _domino_tp_candidate_state(
            local[:, num_unary_slots:].transpose(0, 1),
            candidate_pool_size=pool_size,
            **shard_range,
        )
        return (
            local.new_zeros((batch_size, 0), dtype=torch.int64)
            if not unary_picks
            else torch.stack(unary_picks, dim=1),
            scores.transpose(0, 1),
            candidate_ids,
        )
    scores = tp_group.all_gather(local, dim=-1)[..., :vocab_size]
    unary_picks = scores[:, :num_unary_slots].argmax(dim=-1)
    scores = scores[:, num_unary_slots:]
    if not pooled:
        return unary_picks, scores, None
    candidate_ids = torch.topk(
        scores.amax(dim=1), k=pool_size, dim=-1, sorted=False
    ).indices
    scores = torch.gather(
        scores, 2, candidate_ids[:, None, :].expand(-1, num_corrected, -1)
    )
    return unary_picks, scores, candidate_ids


def validate_domino_runtime(
    *,
    device: torch.device,
    tp_size: int,
    tp_rank: int,
    target_vocab_size: int,
    draft_vocab_size: int,
    hidden_size: int,
    target_embedding: nn.Module,
    lm_head: nn.Module,
    prefix_gru: nn.GRU | None,
    embed_proj: nn.Sequential,
) -> None:
    """Validate the deliberately narrow correctness-first Domino runtime."""
    if device.type != "cuda":
        raise ValueError(f"DFLASH Domino currently requires CUDA, got {device}.")
    tp_size = int(tp_size)
    if tp_size < 1:
        raise ValueError(f"DFLASH Domino requires TP>=1, got TP={tp_size}.")
    tp_rank = int(tp_rank)
    if not 0 <= tp_rank < tp_size:
        raise ValueError(
            f"DFLASH Domino requires 0<=TP rank<TP size, got rank={tp_rank}, size={tp_size}."
        )
    if int(target_vocab_size) != int(draft_vocab_size):
        raise ValueError(
            "DFLASH Domino requires identical target and draft vocab sizes, "
            f"got target={target_vocab_size}, draft={draft_vocab_size}."
        )

    embedding_weight = getattr(target_embedding, "weight", None)
    lm_head_weight = getattr(lm_head, "weight", None)
    if embedding_weight is None or lm_head_weight is None:
        raise ValueError(
            "DFLASH Domino requires target embedding and lm_head weight tensors."
        )

    lm_head_shard = getattr(lm_head, "shard_indices", None)
    if lm_head_shard is not None:
        if (
            int(getattr(lm_head, "num_added_embeddings", 0)) != 0
            or int(lm_head_shard.num_added_elements) != 0
        ):
            raise ValueError(
                "DFLASH Domino does not support added-vocab lm_head shards."
            )
        if int(getattr(lm_head, "org_vocab_size", target_vocab_size)) != int(
            target_vocab_size
        ):
            raise ValueError(
                "DFLASH Domino lm_head original vocab size does not match the target."
            )
        if int(getattr(lm_head, "tp_size", tp_size)) != tp_size:
            raise ValueError(
                "DFLASH Domino lm_head TP size does not match the runtime TP size."
            )
        required_shard_fields = (
            "org_vocab_start_index",
            "org_vocab_end_index",
            "num_org_elements",
            "num_org_elements_padded",
        )
        missing_shard_fields = [
            name for name in required_shard_fields if not hasattr(lm_head_shard, name)
        ]
        if missing_shard_fields:
            raise ValueError(
                "DFLASH Domino lm_head shard metadata is missing: "
                + ", ".join(missing_shard_fields)
            )
        org_vocab_start = int(lm_head_shard.org_vocab_start_index)
        org_vocab_end = int(lm_head_shard.org_vocab_end_index)
        num_org = int(lm_head_shard.num_org_elements)
        num_org_padded = int(lm_head_shard.num_org_elements_padded)
        if (
            num_org <= 0
            or org_vocab_start < 0
            or org_vocab_end != org_vocab_start + num_org
            or org_vocab_end > int(target_vocab_size)
            or num_org_padded < num_org
        ):
            raise ValueError("DFLASH Domino lm_head original-vocab shard is invalid.")
        if int(lm_head_weight.shape[0]) < num_org_padded:
            raise ValueError(
                "DFLASH Domino lm_head weight is smaller than its padded vocab shard."
            )
        expected_start = tp_rank * num_org_padded
        expected_end = min(expected_start + num_org_padded, int(target_vocab_size))
        if (
            org_vocab_start != expected_start
            or org_vocab_end != expected_end
            or num_org != expected_end - expected_start
        ):
            raise ValueError(
                "DFLASH Domino lm_head vocab shard does not match its TP rank."
            )
    else:
        if tp_size != 1:
            raise ValueError("DFLASH Domino requires lm_head shard metadata for TP>1.")
        if int(lm_head_weight.shape[0]) != int(target_vocab_size):
            raise ValueError(
                "DFLASH Domino lm_head row count must equal the target vocab size, "
                f"got rows={int(lm_head_weight.shape[0])}, vocab={target_vocab_size}."
            )

    embedding_shard = getattr(target_embedding, "shard_indices", None)
    if embedding_shard is not None:
        if (
            int(getattr(target_embedding, "num_added_embeddings", 0)) != 0
            or int(embedding_shard.num_added_elements) != 0
        ):
            raise ValueError(
                "DFLASH Domino does not support added-vocab embedding shards."
            )
        if int(getattr(target_embedding, "org_vocab_size", target_vocab_size)) != int(
            target_vocab_size
        ):
            raise ValueError(
                "DFLASH Domino embedding original vocab size does not match the target."
            )
        embedding_tp_size = int(getattr(target_embedding, "tp_size", tp_size))
        if embedding_tp_size not in (1, tp_size):
            raise ValueError(
                "DFLASH Domino embedding TP size does not match the runtime TP size."
            )
        required_embedding_rows = (
            int(target_vocab_size)
            if embedding_tp_size == 1
            else int(embedding_shard.num_org_elements_padded)
        )
        if int(embedding_weight.shape[0]) < required_embedding_rows:
            raise ValueError(
                "DFLASH Domino embedding weight is smaller than its padded vocab shard."
            )
    elif int(embedding_weight.shape[0]) < int(target_vocab_size):
        if tp_size != 1:
            raise ValueError(
                "DFLASH Domino requires embedding shard metadata for TP>1."
            )
        raise ValueError(
            "DFLASH Domino target embedding has fewer rows than the target vocab "
            f"size: rows={int(embedding_weight.shape[0])}, vocab={target_vocab_size}."
        )

    if int(embedding_weight.shape[-1]) != int(hidden_size) or int(
        lm_head_weight.shape[-1]
    ) != int(hidden_size):
        raise ValueError(
            "DFLASH Domino target embedding/lm_head hidden size does not match "
            f"the draft hidden size {hidden_size}."
        )
    if prefix_gru is not None:
        if int(prefix_gru.input_size) != int(hidden_size):
            raise ValueError(
                "DFLASH Domino GRU input size does not match the draft hidden size."
            )
        if int(embed_proj[0].in_features) != int(hidden_size + prefix_gru.hidden_size):
            raise ValueError("DFLASH Domino projector input shape is inconsistent.")
    if int(embed_proj[2].out_features) != int(target_vocab_size):
        raise ValueError("DFLASH Domino projector output vocab size is inconsistent.")

    weights = (
        embedding_weight,
        lm_head_weight,
        embed_proj[0].weight,
        embed_proj[2].weight,
    )
    if prefix_gru is not None:
        weights += (prefix_gru.weight_ih_l0, prefix_gru.weight_hh_l0)
    non_bf16 = [
        str(weight.dtype) for weight in weights if weight.dtype != torch.bfloat16
    ]
    if non_bf16:
        raise ValueError(
            "DFLASH Domino currently requires BF16 target and projector weights; "
            f"found {non_bf16}."
        )


@torch.no_grad()
def domino_greedy_rollout(
    *,
    draft_hidden: torch.Tensor,
    bonus_tokens: torch.Tensor,
    target_embedding: nn.Module,
    lm_head_weight: torch.Tensor,
    prefix_gru: nn.GRU,
    embed_proj: nn.Sequential,
    vocab_size: int,
    shift_label: bool,
    candidate_pool_size: int,
    tp_group=None,
    lm_head_org_vocab_start: int = 0,
    lm_head_num_org: int | None = None,
    lm_head_num_org_padded: int | None = None,
    in_cuda_graph: bool,
) -> torch.Tensor:
    """Generate a Domino chain using one block-shared base-logit candidate pool."""
    if draft_hidden.ndim != 3:
        raise ValueError(
            f"draft_hidden must have shape [batch, block, hidden], got {tuple(draft_hidden.shape)}."
        )
    batch_size, block_size, hidden_size = draft_hidden.shape
    if bonus_tokens.shape != (batch_size,):
        raise ValueError(
            f"bonus_tokens must have shape ({batch_size},), got {tuple(bonus_tokens.shape)}."
        )

    num_proposals = int(block_size) - 1
    if num_proposals < 1:
        raise ValueError(f"Domino requires block_size > 1, got {block_size}.")
    candidate_pool_size = int(candidate_pool_size)
    if candidate_pool_size < 0:
        raise ValueError(
            "Domino candidate_pool_size must be non-negative, "
            f"got {candidate_pool_size}."
        )
    candidate_pool_size = min(candidate_pool_size, int(vocab_size))
    start = 0 if shift_label else 1
    z = draft_hidden[:, start : start + num_proposals, :]
    if int(z.shape[1]) != num_proposals:
        raise ValueError(
            "Domino draft hidden states do not contain enough proposal positions."
        )

    tp_size = int(tp_group.world_size) if tp_group is not None else 1
    if tp_size > 1 and (lm_head_num_org is None or lm_head_num_org_padded is None):
        raise ValueError(
            "Domino TP rollout requires local lm_head vocab shard metadata."
        )
    local_vocab_size = int(lm_head_num_org_padded) if tp_size > 1 else int(vocab_size)
    if tp_size > 1:
        num_org = int(lm_head_num_org)
        org_vocab_start = int(lm_head_org_vocab_start)
        if (
            num_org <= 0
            or num_org > local_vocab_size
            or org_vocab_start < 0
            or org_vocab_start + num_org > int(vocab_size)
        ):
            raise ValueError(
                "Domino TP rollout received an invalid lm_head vocab shard."
            )
    if int(lm_head_weight.shape[0]) < local_vocab_size:
        raise ValueError(
            "Domino lm_head weight is smaller than its padded vocab shard."
        )
    weight = lm_head_weight[:local_vocab_size]
    z_for_logits = z.to(weight.dtype) if z.dtype != weight.dtype else z
    logits_input = (
        z_for_logits.transpose(0, 1)
        .contiguous()
        .view(num_proposals * batch_size, hidden_size)
    )
    local_logits = F.linear(logits_input, weight).view(
        num_proposals, batch_size, local_vocab_size
    )
    use_tp_candidate_pool = (
        tp_size > 1
        and 0 < candidate_pool_size < int(vocab_size)
        and _domino_prefers_tp_candidate_pool(
            batch_size=batch_size,
            full_base_logits_bytes=num_proposals
            * batch_size
            * int(vocab_size)
            * local_logits.element_size(),
            in_cuda_graph=in_cuda_graph,
        )
    )
    first_ids = None
    candidate_ids = None
    candidate_base = None
    if tp_size == 1:
        base_logits = local_logits[:, :, : int(vocab_size)]
    elif use_tp_candidate_pool:
        first_ids = _domino_tp_first_ids(
            local_logits[0],
            org_vocab_start=int(lm_head_org_vocab_start),
            num_org=int(lm_head_num_org),
            tp_group=tp_group,
        )
        if num_proposals > 1:
            candidate_ids, candidate_base = _domino_tp_candidate_state(
                local_logits[1:],
                candidate_pool_size=candidate_pool_size,
                org_vocab_start=int(lm_head_org_vocab_start),
                num_org=int(lm_head_num_org),
                tp_group=tp_group,
            )
        base_logits = None
    else:
        local_logits_t = local_logits.view(
            num_proposals * batch_size, local_vocab_size
        ).T.contiguous()
        gathered_logits = torch.empty(
            (tp_size * local_vocab_size, num_proposals * batch_size),
            dtype=local_logits.dtype,
            device=local_logits.device,
        )
        tp_group.all_gather_into_tensor(gathered_logits, local_logits_t)
        base_logits = (
            gathered_logits.T[:, : int(vocab_size)]
            .contiguous()
            .view(num_proposals, batch_size, int(vocab_size))
        )

    if first_ids is None:
        first_ids = torch.argmax(base_logits[0], dim=-1).to(torch.long)
    proposals = [first_ids]
    if num_proposals == 1:
        return first_ids[:, None]

    candidate_weight = None
    if candidate_ids is not None:
        candidate_weight = F.embedding(candidate_ids, embed_proj[2].weight)
    elif 0 < candidate_pool_size < int(vocab_size):
        feedback_logits = base_logits[1:]
        candidate_ids = torch.topk(
            feedback_logits.amax(dim=0),
            k=candidate_pool_size,
            dim=-1,
            sorted=False,
        ).indices.contiguous()
        candidate_base = torch.gather(
            feedback_logits.transpose(0, 1),
            2,
            candidate_ids[:, None, :].expand(-1, num_proposals - 1, -1),
        ).transpose(0, 1)
        candidate_weight = F.embedding(candidate_ids, embed_proj[2].weight)

    prefix_ids = torch.stack((bonus_tokens, first_ids), dim=1)
    _, gru_hidden = prefix_gru(target_embedding(prefix_ids))

    for index in range(1, num_proposals):
        step_hidden = z[:, index, :]
        correction_hidden = embed_proj[1](
            embed_proj[0](torch.cat((step_hidden, gru_hidden[0]), dim=-1))
        )
        if candidate_ids is None:
            correction = embed_proj[2](correction_hidden)
            next_ids = torch.argmax(base_logits[index] + correction, dim=-1).to(
                torch.long
            )
        else:
            correction = torch.bmm(
                candidate_weight, correction_hidden.unsqueeze(-1)
            ).squeeze(-1)
            candidate_position = torch.argmax(
                candidate_base[index - 1] + correction, dim=-1
            )
            next_ids = torch.gather(
                candidate_ids, 1, candidate_position[:, None]
            ).squeeze(1)
        proposals.append(next_ids)
        if index + 1 < num_proposals:
            gru_hidden = _domino_gru_cell(
                prefix_gru, target_embedding(next_ids), gru_hidden[0]
            )[None]

    return torch.stack(proposals, dim=1)
