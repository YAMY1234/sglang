# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_DV2_SVPORT wire v7.2 (dv2 DV2R332.10, 12-05 PST, Claude Code, from v7.1 eaddc14f; VR200 internal; RIG ONLY;
default 0 = served code).

v7.2 (for dv2_svport_graph v3 EAGERU): accept(), accept_commit() and the SVF path take an optional uniforms=(uni [bs, gamma],
unif [bs]) float32 pair that replaces the two torch.rand draws (the caller drew them with the same generator, shapes and
order). Only the SVF path takes them; the svport v2 path raises if it is handed uniforms. UNIFORMS_IN = True marks the
capability. No word: without the kwarg every path is v7.1's.

v7.1 (unchanged below):

v7.1 (REVIEW_SVLAM R2, kit/svlamw): SVLAM runs only on its tested topology. _lam_for declines (NCCL, no collective) any
shard group whose world is not 4, and dv2_svlam v0.1's build declines a group whose ranks are on more than one host. The LAM
lines are now logged once per shard group by the group's first rank (rank_in_group 0), with that rank's global rank and the
group's ranks, so a boot log has one 'DV2_SVPORT LAM ON world=4 ...' line per shard group (the boot-line check counts them).

v7 adds SGLANG_DV2_SVPORT_LAM=1 (default 0; read only under FUSE): SVF's exchanges (1 stats, 2 totals, 3 bonus token as
all_gather + amax) run through dv2_svlam.Dv2SvLam.gather (one-kernel tagged-word Lamport all-gather on the shard group's
symmetric memory; same bytes as all_gather_into_tensor) instead of NCCL. LEAD_ANSWER 12-02 12:00:38: rigs only until
Akhil accepts served use. Every choice between SVLAM and NCCL is rank-uniform:
- the instance is built COLLECTIVELY at the group's first SVF call made outside CUDA graph capture (dv2_svport_graph runs
  a signature's first call eagerly; capture state is the same on every rank); a first call under capture uses NCCL for
  that call ('DV2_SVPORT LAM DEFERRED'); the build votes its params and mapping (MIN / MAX), so ok is the same on every
  rank ('DV2_SVPORT LAM ON' or 'LAM DECLINED reason=..', then NCCL for the process);
- per exchange, fits() reads only shape and dtype (rank-uniform) and the instance's voted ok; a tensor that does not fit
  goes through NCCL;
- SVLAM's epoch lives in device memory, so captured graphs and eager calls in any order use the right half and tag.
The ENGAGED line adds lam=<0|1>. The CHECK path keeps its NCCL broadcast.

v6 (unchanged below):

v6 adds SGLANG_DV2_SVPORT_TAIL=1 (default 0; read only under FUSE): accept_commit() returns (accept_len, bonus, out_tokens,
commit_lens) from SVF v1's tail kernel (exchange 3 as all_gather, then bonus max + the committed block + commit lengths in
one launch; bit for bit the values of v5's amax + the served _commit_accept). dv2_svport_graph v2 calls it when it commits
(SKIPSYNC rank-uniform decision); accept() is unchanged, and accept_commit() returns None whenever SVF does not run for the
call (FUSE off, unary slots), so the caller commits as in v5. TAIL forces the all_gather form of exchange 3 (AG3's).

v5 (unchanged below):

v5 adds SGLANG_DV2_SVPORT_FUSE=1 (default 0; read only when SGLANG_DV2_SVPORT=1): accept() runs SVF
(dv2_svport_fuse.shard_accept_fused: 4 Triton kernels a rank; its stats kernel packs every rank's uniforms into exchange 1,
so there is no PACKU cat / copy and no broadcast) instead of dv2_svport.shard_accept. Same decision formula, same two
torch.rand draws in the same order, rank 0's draws decide; not bitwise to v2 (the residual mass comes from the gathered
stats minus a gather over the selector support; the C-5 unit PREREG_UNIT_SVF bounds the difference to the served accept).
- SGLANG_DV2_SVPORT_AG3 (default 1, read only under FUSE): exchange 3 (the bonus token) is all_gather_into_tensor [TP, bs]
  plus a local amax instead of all_reduce MAX (same values).
- SVF needs the selector ids of a row to be distinct. The corrector's candidate pool is (top-k over disjoint vocab shards,
  CR on R4 domino_utils._domino_tp_candidate_state / torch.topk); its unary slots are not (such a row repeats one pick with
  q = 1 on every copy). So FUSE runs only when the worker's corrector sampler has num_unary_slots == 0 (served E16 / MID D:
  0, M from R5B logs); any other worker runs v2 for that call ('DV2_SVPORT FUSE OFF reason=..', logged once).
- A CHECK call under FUSE first broadcasts rank 0's draws, so the served check runs on the uniforms SVF decides on.
- The ENGAGED line adds fuse=<0|1> ag3=<0|1>.

v4 (unchanged below) adds two hooks the patched worker (svpw6) calls only inside its forced-acceptance simulator block
(SGLANG_SIMULATE_ACC_LEN > 0), so a step without the simulator runs the v3 code path:
- ab_cut(): closes the open SGLANG_DV2_SVPORT_AB record at the start of the simulator block, so the A/B window ends where a
  step without the simulator ends (after the accept, its commit and the decision syncs); ab_end() then finds no record.
- SGLANG_DV2_SIMT=1 (default 0): simt_start(worker, bs) / simt_end() time the simulator block with CUDA events on the
  current stream (read without a host sync, like the A/B records). Key = (kind, bs): kind is the form can_sample() picked
  for this step (served = an A/B served call, svport = an svport call), else other (greedy steps, declined calls, word off).
  The first SGLANG_DV2_SIMT_SKIP (default 8) blocks of each key are left out; every SGLANG_DV2_SIMT_EVERY (default 256)
  timed blocks, rank 0 of each shard group logs one cumulative line per key:
  'DV2_SIMT kind=<served|svport|other> bs=<bs> n=.. med_us=.. p10_us=.. p90_us=.. mean_us=.. grank0=<global rank>'.
The svport step itself leaves no full logits; the patched worker gives the simulator the target argmax from the shard
(LogitsProcessor.deferred_argmax), see svpw6/README.md.

v3 (unchanged below):

v3 adds an in-situ A/B tool (each word default 0 / unset, so v3 with SGLANG_DV2_SVPORT_AB unset runs the v2 code path):
- SGLANG_DV2_SVPORT_AB=P (P > 0): among the calls can_sample() would take (every condition below holds), call i runs
  svport when ((i // P) + AB_FIRST) % 2 == 1 and the served dense accept otherwise (can_sample returns False for it,
  without a decline line). i counts eligible calls in this process; every rank of the shard group sees the same eligible
  calls (the conditions read only the batch, the sampling info, the worker config and the shard shape, which agree across
  the group), so all of them pick the same form with no exchange. SGLANG_DV2_SVPORT_AB_FIRST=1 starts with svport;
  AB=P with P >= 1e9 runs one form only, timed.
- With AB on, CUDA events time each eligible call on the current stream, from can_sample (the verify-logits decision,
  before the served path's gather) to ab_end() (the worker calls it right after _accept_block returns, so the commit and
  the decision syncs are inside). Completed pairs are read without a host sync (Event.query); the first
  SGLANG_DV2_SVPORT_AB_SKIP (default 8) calls of each (form, bs) and every svport call that runs CHECK are left out.
  Every SGLANG_DV2_SVPORT_AB_EVERY (default 512) timed calls, rank 0 of each shard group logs one line per (form, bs):
  'DV2_SVPORT AB form=<served|svport> bs=<bs> n=.. med_us=.. p10_us=.. p90_us=.. mean_us=.. eligible=.. grank0=<global rank>'.
- T=0 batches never reach can_sample (the worker skips the verify logits for all-greedy batches), so these words leave
  greedy steps unchanged.

v2 adds two words (each default 0, so v2 with both at 0 runs the v1 code path):
- SGLANG_DV2_SVPORT_PACKU=1: the uniforms ride the first stats all_gather as a 5th column ([rows, 5] instead of [rows, 4]);
  every rank then copies rank 0's column into its uniform buffers before the decision kernel reads them. This replaces v1's
  separate broadcast of rank 0's uniforms and gives the same values (rank 0's draws), so the result equals v1's bit for bit.
- SGLANG_DV2_SVPORT_SKIPSYNC=1: decision_uniform(worker) is True when the worker's tp_sync group has the same ranks as the
  shard group; every one of those ranks then computed the same decision (same gathered stats, rank 0's uniforms, the same
  deterministic kernels, bonus by all_reduce MAX), so the patched worker skips the two rank-0 decision broadcasts. Any other
  group layout keeps the broadcasts (logged once).

With SGLANG_DV2_SVPORT=1, DFlashWorkerV2's T=1 block-verification selector accept runs on the verify logits' vocab shard
(dv2_svport.shard_accept: 5 Triton kernels, exchanges = 2 all_gather_into_tensor + 1 all_reduce MAX on the shard's TP group)
instead of the served finish_deferred_gather (all-gather of the bf16 shards + fp32 softcap of [rows, V]) + dense q scatter +
accept_sampling. Unit gate: PREREG_UNIT_SVC5 PASS (C-5, distribution equality to the served accept; not bitwise).

Randomness: every rank draws the same two tensors as the served accept_sampling, in the same order (torch.rand (bs, gamma),
then (bs,)), so the default generator advances exactly as on the served path; then rank 0 of the shard group broadcasts its
draws (one bs * block float32 broadcast) so every rank decides on rank 0's uniforms. The caller keeps the served
rank-0-decision sync (tp_sync / commit fuse / megakernel hop) after this accept.

Taken only when can_sample() holds: word on, block verification on, a selector sample, no grammar, no logprob, no top-k /
top-p, no custom logit processor, penalties, logit bias or sampling mask, a 2-D shard with bs * block rows and a power-of-2
selector width. Every decline reason is logged once (rank 0). SGLANG_DV2_SVPORT_CHECK=N (default 0): for the first N calls the
served dense accept also runs on the gathered logits with the same uniforms, and the mismatch count is logged (rank 0); the
sharded result is returned either way (not bitwise to served by design; C-5 bounds the difference).
"""

from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist

from sglang.kernels.ops.speculative import dv2_svport as _svp

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_DV2_SVPORT", "0").strip() == "1"
# v5 (see the module doc). The fused module is imported only under FUSE, so word 0 imports exactly what v4 imported.
FUSE = ENABLED and os.environ.get("SGLANG_DV2_SVPORT_FUSE", "0").strip() == "1"
AG3 = os.environ.get("SGLANG_DV2_SVPORT_AG3", "1").strip() == "1"
TAIL = FUSE and os.environ.get("SGLANG_DV2_SVPORT_TAIL", "0").strip() == "1"  # v6
LAM = FUSE and os.environ.get("SGLANG_DV2_SVPORT_LAM", "0").strip() == "1"  # v7
_LAM = {}  # v7: id(shard group) -> Dv2SvLam (built once; .ok voted across the group); v7.1: None = declined without a build
LAM_WORLD = 4  # v7.1: the tested topology (4 ranks of one host); any other world declines
_svf = None
if FUSE:
    from sglang.kernels.ops.speculative import dv2_svport_fuse as _svf
_FUSE_OK = {}
PACKU = os.environ.get("SGLANG_DV2_SVPORT_PACKU", "0").strip() == "1"
SKIPSYNC = os.environ.get("SGLANG_DV2_SVPORT_SKIPSYNC", "0").strip() == "1"
PLANT_U = 0  # unit harness only: 1 = take rank 1's packed uniform column instead of rank 0's
UNIFORMS_IN = True  # v7.2: accept / accept_commit / _accept_fused take uniforms=(uni, unif)
_UNIFORM = {}
CHECK_N = int(os.environ.get("SGLANG_DV2_SVPORT_CHECK", "0") or 0)
_STATE = {"check_left": CHECK_N, "check_calls": 0, "check_mis": 0, "check_acc_mis": 0, "check_draws": 0}
_SEEN = set()

# v3 A/B tool (see the module doc). AB_PLANT is for the unit harness only (1 = the schedule is shifted by one call).
AB_P = int(os.environ.get("SGLANG_DV2_SVPORT_AB", "0") or 0)
AB_FIRST = 1 if os.environ.get("SGLANG_DV2_SVPORT_AB_FIRST", "0").strip() == "1" else 0
AB_EVERY = max(1, int(os.environ.get("SGLANG_DV2_SVPORT_AB_EVERY", "512") or 512))
AB_SKIP = max(0, int(os.environ.get("SGLANG_DV2_SVPORT_AB_SKIP", "8") or 8))
AB_CAP = 20000
AB_PLANT = 0
AB_TRACE = None  # unit harness only: a list that receives the form (0 served, 1 svport) of every eligible call
# v4 (see the module doc). _SIMT["kind"]: 0 served (A/B), 1 svport, 2 other; reset to 2 by simt_end().
SIMT = os.environ.get("SGLANG_DV2_SIMT", "0").strip() == "1"
SIMT_EVERY = max(1, int(os.environ.get("SGLANG_DV2_SIMT_EVERY", "256") or 256))
SIMT_SKIP = max(0, int(os.environ.get("SGLANG_DV2_SIMT_SKIP", "8") or 8))
SIMT_KINDS = ("served", "svport", "other")
_SIMT = {"kind": 2, "open": None, "pending": [], "free": [], "seen": {}, "times": {}, "timed": 0, "logged_at": 0,
         "grank": None, "grank0": None}
_AB = {"eligible": 0, "open": None, "pending": [], "free": [], "seen": {}, "times": {}, "timed": 0, "logged_at": 0,
       "orphan": 0, "grank": None, "grank0": None}


def _ab_form(i):
    if AB_PLANT == 1:
        i += 1
    return ((i // AB_P) + AB_FIRST) % 2


def _ab_event():
    return _AB["free"].pop() if _AB["free"] else torch.cuda.Event(enable_timing=True)


def _ab_start(worker, form, bs):
    if _AB["grank"] is None:
        g = _group(worker)
        _AB["grank"] = int(g.rank_in_group)
        ranks = list(getattr(g, "ranks", []) or [])
        _AB["grank0"] = int(ranks[0]) if ranks else -1
        _once(("ab_on",), "DV2_SVPORT AB ON p=%d first=%d every=%d skip=%d", AB_P, AB_FIRST, AB_EVERY, AB_SKIP)
    if _AB["open"] is not None:
        _AB["orphan"] += 1
        _AB["free"].extend(_AB["open"][3:5])
        _AB["open"] = None
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return
    key = (form, int(bs))
    seen = _AB["seen"].get(key, 0)
    _AB["seen"][key] = seen + 1
    valid = seen >= AB_SKIP and not (form == 1 and _STATE["check_left"] > 0)
    e0 = _ab_event()
    e1 = _ab_event()
    e0.record()
    _AB["open"] = [form, int(bs), valid, e0, e1]


def _ab_drain(force=False):
    pend = _AB["pending"]
    done = 0
    while done < len(pend) and (force or pend[done][4].query()):
        form, bs, valid, e0, e1 = pend[done]
        if valid:
            lst = _AB["times"].setdefault((form, bs), [])
            if len(lst) < AB_CAP:
                lst.append(1000.0 * e0.elapsed_time(e1))
                _AB["timed"] += 1
        _AB["free"].extend((e0, e1))
        done += 1
    if done:
        del pend[:done]
    if _AB["timed"] - _AB["logged_at"] >= AB_EVERY or (force and _AB["timed"] > _AB["logged_at"]):
        _AB["logged_at"] = _AB["timed"]
        _ab_log()


def _pct(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    k = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def _ab_log():
    if _AB["grank"] != 0:
        return
    for (form, bs) in sorted(_AB["times"]):
        v = sorted(_AB["times"][(form, bs)])
        if not v:
            continue
        logger.info("DV2_SVPORT AB form=%s bs=%d n=%d med_us=%.1f p10_us=%.1f p90_us=%.1f mean_us=%.1f eligible=%d "
                    "orphan=%d grank0=%d", "svport" if form == 1 else "served", bs, len(v), _pct(v, 0.5), _pct(v, 0.1),
                    _pct(v, 0.9), sum(v) / len(v), _AB["eligible"], _AB["orphan"], _AB["grank0"])


def ab_end():
    """Called by the worker right after _accept_block returns: closes the open A/B timing record, if any."""
    rec = _AB["open"]
    if rec is None:
        return
    _AB["open"] = None
    rec[4].record()
    _AB["pending"].append(rec)
    _ab_drain()


def ab_flush():
    """Unit harness / shutdown: waits for every pending record and logs the summary (one host sync)."""
    if _AB["pending"]:
        torch.cuda.synchronize()
    _ab_drain(force=True)


def _rank0():
    try:
        return (not dist.is_initialized()) or dist.get_rank() == 0
    except Exception:
        return True


def _once(tag, msg, *args):
    if tag in _SEEN:
        return
    _SEEN.add(tag)
    if _rank0():
        logger.info(msg, *args)


def _group(worker):
    """The group the verify shard is split over (as LogitsProcessor.deferred_argmax picks it)."""
    from sglang.srt.runtime_context import get_parallel  # noqa: PLC0415

    lp = worker._target_logits_processor
    return get_parallel().attn_tp_group if lp.use_attn_tp_group else get_parallel().tp_group


def can_sample(worker, batch, sampling_info, bs, shard) -> bool:
    if not ENABLED:
        return False
    why = None
    if worker._selector_sample is None:
        why = "no_selector_sample"
    elif sampling_info is None:
        why = "no_sampling_info"
    elif not worker._block_verification:
        why = "block_verification_off"
    elif batch.has_grammar:
        why = "grammar"
    elif batch.return_logprob:
        why = "logprob"
    else:
        penalizer = sampling_info.penalizer_orchestrator
        if (
            sampling_info.need_top_k_sampling
            or sampling_info.need_top_p_sampling
            or sampling_info.has_custom_logit_processor
            or getattr(sampling_info, "acc_linear_penalties", None) is not None
            or (penalizer is not None and penalizer.is_required)
            or getattr(sampling_info, "grammar_mask", None) is not None
            or getattr(sampling_info, "logit_bias", None) is not None
            or getattr(sampling_info, "sampling_mask_batch_indices", None) is not None
        ):
            why = "sampling_params"
        elif worker._target_logits_processor is None:
            why = "no_logits_processor"
        elif shard is None or shard.dim() != 2 or shard.shape[0] != bs * int(worker.block_size):
            why = "shard_shape"
        else:
            ids = worker._selector_sample[0]
            k = int(ids.shape[-1])
            if k <= 0 or (k & (k - 1)) != 0 or int(worker.block_size) < 3:
                why = "selector_width"
    if why is not None:
        _once(("decline", why), "DV2_SVPORT DECLINE reason=%s (served dense accept runs)", why)
        return False
    if AB_P > 0:
        # v3 A/B: the eligible-call count picks the form; every rank of the shard group counts the same calls.
        i = _AB["eligible"]
        _AB["eligible"] = i + 1
        form = _ab_form(i)
        if AB_TRACE is not None:
            AB_TRACE.append(form)
        _ab_start(worker, form, bs)
        _SIMT["kind"] = form
        return form == 1
    _SIMT["kind"] = 1
    return True


def decision_uniform(worker) -> bool:
    """True when the svport decision is already the same on every rank of the worker's tp_sync group (SKIPSYNC on and that
    group's ranks equal the shard group's); the caller then skips the rank-0 decision broadcasts."""
    if not SKIPSYNC:
        return False
    key = id(worker)
    hit = _UNIFORM.get(key)
    if hit is None:
        g = _group(worker)
        sync_g = getattr(getattr(worker, "_tp_sync", None), "_tp_group", None)
        shard_ranks = list(getattr(g, "ranks", []))
        sync_ranks = list(getattr(sync_g, "ranks", [])) if sync_g is not None else None
        hit = sync_ranks is not None and len(shard_ranks) > 0 and shard_ranks == sync_ranks
        _UNIFORM[key] = hit
        _once(("skipsync", key), "DV2_SVPORT SKIPSYNC %s shard_ranks=%s sync_ranks=%s",
              "ON" if hit else "OFF (groups differ: broadcasts kept)", shard_ranks, sync_ranks)
    return hit


def _served_check(worker, shard, group, temperatures, candidates, candidate_ids, q_rows, uni, unif, softcap, vocab):
    """The served dense block-verification accept on the gathered logits with the given uniforms (CHECK mode only)."""
    from sglang.kernels.ops.speculative.dspark.dspark_accept import SoftmaxTemp  # noqa: PLC0415
    from sglang.kernels.ops.speculative.reject_sampling import chain_speculative_sampling_triton  # noqa: PLC0415

    full = worker._target_logits_processor.finish_deferred_gather(shard)
    bs, block = candidates.shape
    probs = SoftmaxTemp.execute(logits=full, temperatures=temperatures, rows_per_request=block).view(bs, block, -1)
    dense = torch.zeros((bs, block - 1, full.shape[-1]), dtype=torch.float32, device=full.device)
    dense.scatter_(-1, candidate_ids, q_rows.float())
    dev = candidates.device
    ri = torch.arange(bs * block, dtype=torch.int64, device=dev).view(bs, block)
    rn = torch.arange(1, block + 1, dtype=torch.int64, device=dev)
    rn[-1] = -1
    rnt = rn.unsqueeze(0).expand(bs, -1).contiguous()
    rs = torch.full((bs, block), -1, dtype=torch.int64, device=dev)
    pred = torch.empty((bs * block,), dtype=torch.int32, device=dev)
    aidx = torch.empty((bs, block), dtype=torch.int32, device=dev)
    anum = torch.empty((bs,), dtype=torch.int32, device=dev)
    chain_speculative_sampling_triton(
        predicts=pred, accept_index=aidx, accept_token_num=anum, candidates=candidates, retrive_index=ri,
        retrive_next_token=rnt, retrive_next_sibling=rs, uniform_samples=uni, uniform_samples_for_final_sampling=unif,
        target_probs=probs, draft_probs=dense, threshold_single=1.0, threshold_acc=1.0, deterministic=True,
        block_verification=True)
    rows = torch.arange(bs, device=dev)
    return anum, pred[aidx[rows, anum.long()].long()].long()


def _fuse_ok(worker):
    """v5: True when SVF may run for this worker (its corrector sampler has no unary slots); cached per worker."""
    key = id(worker)
    hit = _FUSE_OK.get(key)
    if hit is None:
        why = "no_corrector_sampler"
        for name in ("_draft_sampler", "_corrector_sampler"):
            s = getattr(worker, name, None)
            if s is not None and hasattr(s, "num_unary_slots"):
                why = None if int(s.num_unary_slots) == 0 else "unary_slots_%d" % int(s.num_unary_slots)
                break
        hit = why is None
        _FUSE_OK[key] = hit
        if hit:
            _once(("fuse_on", key), "DV2_SVPORT FUSE ON ag3=%d", int(AG3))
        else:
            _once(("fuse_off", key), "DV2_SVPORT FUSE OFF reason=%s (svport v2 runs)", why)
    return hit


def _lam_log(group, tag, msg, *args):
    """v7.1: once per shard group, logged by the group's first rank, with its global rank and the group's ranks."""
    key = (tag, id(group))
    if key in _SEEN:
        return
    _SEEN.add(key)
    if int(group.rank_in_group) == 0:
        try:
            grank = dist.get_rank() if dist.is_initialized() else 0
        except Exception:  # noqa: BLE001
            grank = -1
        logger.info(msg + " grank0=%d ranks=%s", *args, grank, list(getattr(group, "ranks", [])))


def _lam_for(group, dev):
    """v7: the shard group's SVLAM instance when LAM is on and its build was accepted on every rank, else None (NCCL).
    v7.1: a group whose world is not LAM_WORLD declines at once (rank-uniform, no collective)."""
    if not LAM or int(group.world_size) < 2:
        return None
    key = id(group)
    if key in _LAM:
        inst = _LAM[key]
        return inst if (inst is not None and inst.ok) else None
    ws = int(group.world_size)
    if ws != LAM_WORLD:
        _LAM[key] = None
        _lam_log(group, "lam_off", "DV2_SVPORT LAM DECLINED reason=world=%d, tested topology is world=%d on one host (NCCL)",
                 ws, LAM_WORLD)
        return None
    if torch.cuda.is_current_stream_capturing():
        _lam_log(group, "lam_defer", "DV2_SVPORT LAM DEFERRED (first SVF call under graph capture; NCCL for it)")
        return None
    from sglang.kernels.ops.speculative import dv2_svlam as _lm  # noqa: PLC0415

    inst = _lm.Dv2SvLam(group.device_group, int(group.rank_in_group), ws, dev)
    _LAM[key] = inst
    if inst.ok:
        _lam_log(group, "lam_on", "DV2_SVPORT LAM ON world=%d max_words=%d deadline_s=%.0f", inst.world, inst.max_words,
                 inst.deadline_ns / 1e9)
    else:
        _lam_log(group, "lam_off", "DV2_SVPORT LAM DECLINED reason=%s (NCCL)", inst.decline)
    return inst if inst.ok else None


def _accept_fused(worker, *, shard, temperatures, candidates, candidate_ids, q_rows, commit=False, uniforms=None):
    """v5 SVF path; same returns as accept(). v6: commit=True adds out_tokens and commit_lens (SVF v1 tail)."""
    bs, block = candidates.shape
    gamma = block - 1
    dev = candidates.device
    group = _group(worker)
    tp = int(group.world_size)
    rank = int(group.rank_in_group)
    lp = worker._target_logits_processor
    softcap = lp.final_logit_softcapping or None
    vocab = int(lp.vocab_size)
    width = int(shard.shape[1])
    col0 = rank * width
    valid = max(0, min(width, vocab - col0))
    # The served accept_sampling's two draws, same shapes and order (the generator advances as served). SVF's stats kernel
    # packs them into exchange 1 and every rank decides on rank 0's (column 4 of rank 0).
    if uniforms is not None:  # v7.2: drawn by the caller (graph v3 EAGERU), same generator / shapes / order
        uni, unif = uniforms
        assert tuple(uni.shape) == (bs, gamma) and tuple(unif.shape) == (bs,), (tuple(uni.shape), tuple(unif.shape))
    else:
        uni = torch.rand((bs, gamma), dtype=torch.float32, device=dev)
        unif = torch.rand((bs,), dtype=torch.float32, device=dev)
    check = _STATE["check_left"] > 0
    if check and tp > 1:
        u = torch.cat([uni.reshape(-1), unif])
        dist.broadcast(u, src=group.ranks[0], group=group.device_group)
        uni = u[: bs * gamma].view(bs, gamma)
        unif = u[bs * gamma:]
    lam = _lam_for(group, dev) if tp > 1 else None  # v7

    def gather(ts):
        t = ts[0].contiguous()
        if tp == 1:
            return t.unsqueeze(0)
        if lam is not None and lam.fits(t):  # v7
            return lam.gather(t)
        out = torch.empty((tp,) + tuple(t.shape), dtype=t.dtype, device=t.device)
        dist.all_gather_into_tensor(out, t, group=group.device_group)
        return out

    def amax(ts):
        t = ts[0]
        if tp == 1:
            return t
        if lam is not None and lam.fits(t):  # v7 (all_gather form, as AG3)
            return lam.gather(t.contiguous()).amax(0)
        if AG3:
            out = torch.empty((tp,) + tuple(t.shape), dtype=t.dtype, device=t.device)
            dist.all_gather_into_tensor(out, t.contiguous(), group=group.device_group)
            return out.amax(0)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group.device_group)
        return t

    temps = temperatures.reshape(-1)[:bs].to(torch.float32)
    res = _svf.shard_accept_fused(
        shards=[shard], col0s=[col0], valids=[valid], temperatures=temps, candidates=candidates,
        candidate_ids=candidate_ids, q_rows=q_rows, uniform_samples=uni, uniform_samples_final=unif, softcap=softcap,
        vocab=vocab, gather=gather, amax=amax, urank=1 if PLANT_U == 1 else 0,
        commit_candidates=candidates if commit else None)
    na, bonus = res[0], res[1]
    _once(("engaged_fuse", bs, bool(commit)), "DV2_SVPORT ENGAGED bs=%d tp=%d width=%d valid=%d vocab=%d softcap=%s packu=%d "
          "skipsync=%d qsel=%d fuse=1 ag3=%d tail=%d lam=%d", bs, tp, width, valid, vocab, softcap,
          int(PACKU and tp > 1), int(SKIPSYNC), int(getattr(_svp, "QSEL_DEFAULT", 1)), int(AG3 or commit),
          int(bool(commit)), int(lam is not None))
    if check:
        _STATE["check_left"] -= 1
        sa, sb = _served_check(worker, shard, group, temps.view(-1, 1), candidates, candidate_ids, q_rows, uni, unif,
                               softcap, vocab)
        mis = int(((sa.to(torch.int64) != na.to(torch.int64)) | (sb != bonus.to(torch.int64))).sum())
        amis = int((sa.to(torch.int64) != na.to(torch.int64)).sum())
        _STATE["check_calls"] += 1
        _STATE["check_mis"] += mis
        _STATE["check_acc_mis"] += amis
        _STATE["check_draws"] += bs
        if _rank0():
            logger.info("DV2_SVPORT CHECK call=%d bs=%d mis=%d acc_mis=%d total_mis=%d total_draws=%d fuse=1",
                        _STATE["check_calls"], bs, mis, amis, _STATE["check_mis"], _STATE["check_draws"])
    if commit:
        return na, bonus, res[2], res[3]
    return na.to(torch.int32), bonus.to(torch.int64)


def accept_commit(worker, *, shard, temperatures, candidates, candidate_ids, q_rows, uniforms=None):
    """v6: (accept_len int32 [bs], bonus int64 [bs], out_tokens int64 [bs, block], commit_lens int32 [bs]) when TAIL is on
    and SVF runs for this worker; None otherwise (the caller then runs accept() and its own commit)."""
    if not (TAIL and FUSE and _fuse_ok(worker)) or candidates.dim() != 2 or candidates.stride(1) != 1:
        return None
    return _accept_fused(worker, shard=shard, temperatures=temperatures, candidates=candidates,
                         candidate_ids=candidate_ids, q_rows=q_rows, commit=True, uniforms=uniforms)


def accept(worker, *, shard, temperatures, candidates, candidate_ids, q_rows, uniforms=None):
    """Returns (accept_len int32 [bs], bonus int64 [bs]); every rank of the shard group returns the same values."""
    if FUSE and _fuse_ok(worker):
        return _accept_fused(worker, shard=shard, temperatures=temperatures, candidates=candidates,
                             candidate_ids=candidate_ids, q_rows=q_rows, uniforms=uniforms)
    if uniforms is not None:  # v7.2: only SVF takes caller-drawn uniforms
        raise ValueError("dv2_svport_wire: uniforms given but the svport v2 path runs (FUSE off or unary slots)")
    bs, block = candidates.shape
    gamma = block - 1
    dev = candidates.device
    group = _group(worker)
    tp = int(group.world_size)
    rank = int(group.rank_in_group)
    lp = worker._target_logits_processor
    softcap = lp.final_logit_softcapping or None
    vocab = int(lp.vocab_size)
    width = int(shard.shape[1])
    col0 = rank * width
    valid = max(0, min(width, vocab - col0))
    # The served accept_sampling's two draws, same shapes and order (the generator advances as served).
    uni = torch.rand((bs, gamma), dtype=torch.float32, device=dev)
    unif = torch.rand((bs,), dtype=torch.float32, device=dev)
    packu = PACKU and tp > 1
    calls = [0]
    if packu:
        # v2: rank 0's uniforms arrive with the first stats gather (5th column); the buffers are filled there, before the
        # decision kernel (after exchange 2) reads them.
        u_local = torch.cat([uni.reshape(-1), unif]).view(bs * block, 1)
        uni = torch.empty((bs, gamma), dtype=torch.float32, device=dev)
        unif = torch.empty((bs,), dtype=torch.float32, device=dev)
    elif tp > 1:
        u = torch.cat([uni.reshape(-1), unif])
        dist.broadcast(u, src=group.ranks[0], group=group.device_group)
        uni = u[: bs * gamma].view(bs, gamma)
        unif = u[bs * gamma:]

    def gather(ts):
        t = ts[0].contiguous()
        if tp == 1:
            return t.unsqueeze(0)
        calls[0] += 1
        if packu and calls[0] == 1:
            pk = torch.cat([t, u_local], dim=1)
            out = torch.empty((tp,) + tuple(pk.shape), dtype=pk.dtype, device=pk.device)
            dist.all_gather_into_tensor(out, pk, group=group.device_group)
            u0 = out[1 if PLANT_U == 1 else 0, :, 4]
            uni.view(-1).copy_(u0[: bs * gamma])
            unif.copy_(u0[bs * gamma:])
            return out[:, :, :4].contiguous()
        out = torch.empty((tp,) + tuple(t.shape), dtype=t.dtype, device=t.device)
        dist.all_gather_into_tensor(out, t, group=group.device_group)
        return out

    def amax(ts):
        t = ts[0]
        if tp > 1:
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group.device_group)
        return t

    temps = temperatures.reshape(-1)[:bs].to(torch.float32)
    na, bonus = _svp.shard_accept(
        shards=[shard], col0s=[col0], valids=[valid], temperatures=temps, candidates=candidates,
        candidate_ids=candidate_ids, q_rows=q_rows, uniform_samples=uni, uniform_samples_final=unif, softcap=softcap,
        vocab=vocab, gather=gather, amax=amax)
    _once(("engaged", bs), "DV2_SVPORT ENGAGED bs=%d tp=%d width=%d valid=%d vocab=%d softcap=%s packu=%d skipsync=%d qsel=%d", bs, tp,
          width, valid, vocab, softcap, int(packu), int(SKIPSYNC),
          int(getattr(_svp, "QSEL_DEFAULT", 1)))  # svt1d
    if _STATE["check_left"] > 0:
        _STATE["check_left"] -= 1
        sa, sb = _served_check(worker, shard, group, temps.view(-1, 1), candidates, candidate_ids, q_rows, uni, unif,
                               softcap, vocab)
        mis = int(((sa.to(torch.int64) != na.to(torch.int64)) | (sb != bonus.to(torch.int64))).sum())
        amis = int((sa.to(torch.int64) != na.to(torch.int64)).sum())
        _STATE["check_calls"] += 1
        _STATE["check_mis"] += mis
        _STATE["check_acc_mis"] += amis
        _STATE["check_draws"] += bs
        # svt1d (dv2 DV2R131.10): bonus-only mismatches (same accept length), their token-id distance and the first pairs
        _bm = (sa.to(torch.int64) == na.to(torch.int64)) & (sb.to(torch.int64) != bonus.to(torch.int64))
        _bmis = int(_bm.sum())
        _pairs, _dmax = [], 0
        if _bmis:
            _s, _v = sb.to(torch.int64)[_bm], bonus.to(torch.int64)[_bm]
            _dmax = int((_s - _v).abs().max())
            _pairs = torch.stack([_s, _v, sa.to(torch.int64)[_bm]], 1)[:4].tolist()
        _STATE["check_bmis"] = _STATE.get("check_bmis", 0) + _bmis
        _STATE["check_bdmax"] = max(_STATE.get("check_bdmax", 0), _dmax)
        if _rank0():
            logger.info("DV2_SVPORT CHECK call=%d bs=%d mis=%d acc_mis=%d total_mis=%d total_draws=%d bonus_mis=%d "
                        "total_bonus_mis=%d bonus_dmax=%d total_bonus_dmax=%d pairs=%s",
                        _STATE["check_calls"], bs, mis, amis, _STATE["check_mis"], _STATE["check_draws"], _bmis,
                        _STATE["check_bmis"], _dmax, _STATE["check_bdmax"], _pairs)
    return na.to(torch.int32), bonus.to(torch.int64)


def ab_cut():
    """v4: the patched worker calls this at the start of its simulator block, so the A/B window excludes the simulator."""
    ab_end()


def simt_start(worker, bs):
    """v4 SGLANG_DV2_SIMT: opens a timing record for this step's simulator block (no-op when the word is off)."""
    if not SIMT:
        return
    if _SIMT["grank"] is None:
        g = _group(worker)
        _SIMT["grank"] = int(g.rank_in_group)
        ranks = list(getattr(g, "ranks", []) or [])
        _SIMT["grank0"] = int(ranks[0]) if ranks else -1
        _once(("simt_on",), "DV2_SIMT ON every=%d skip=%d", SIMT_EVERY, SIMT_SKIP)
    if _SIMT["open"] is not None:
        _SIMT["free"].extend(_SIMT["open"][2:4])
        _SIMT["open"] = None
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return
    key = (int(_SIMT["kind"]), int(bs))
    seen = _SIMT["seen"].get(key, 0)
    _SIMT["seen"][key] = seen + 1
    e0 = _SIMT["free"].pop() if _SIMT["free"] else torch.cuda.Event(enable_timing=True)
    e1 = _SIMT["free"].pop() if _SIMT["free"] else torch.cuda.Event(enable_timing=True)
    e0.record()
    _SIMT["open"] = [key, seen >= SIMT_SKIP, e0, e1]


def _simt_drain(force=False):
    pend = _SIMT["pending"]
    done = 0
    while done < len(pend) and (force or pend[done][3].query()):
        key, valid, e0, e1 = pend[done]
        if valid:
            lst = _SIMT["times"].setdefault(key, [])
            if len(lst) < AB_CAP:
                lst.append(1000.0 * e0.elapsed_time(e1))
                _SIMT["timed"] += 1
        _SIMT["free"].extend((e0, e1))
        done += 1
    if done:
        del pend[:done]
    if _SIMT["timed"] - _SIMT["logged_at"] >= SIMT_EVERY or (force and _SIMT["timed"] > _SIMT["logged_at"]):
        _SIMT["logged_at"] = _SIMT["timed"]
        if _SIMT["grank"] == 0:
            for (kind, bs) in sorted(_SIMT["times"]):
                v = sorted(_SIMT["times"][(kind, bs)])
                if v:
                    logger.info("DV2_SIMT kind=%s bs=%d n=%d med_us=%.1f p10_us=%.1f p90_us=%.1f mean_us=%.1f grank0=%d",
                                SIMT_KINDS[kind], bs, len(v), _pct(v, 0.5), _pct(v, 0.1), _pct(v, 0.9), sum(v) / len(v),
                                _SIMT["grank0"])


def simt_end():
    """v4: closes this step's simulator record (if any) and resets the step's kind to other."""
    _SIMT["kind"] = 2
    rec = _SIMT["open"]
    if rec is None:
        return
    _SIMT["open"] = None
    rec[3].record()
    _SIMT["pending"].append(rec)
    _simt_drain()


def simt_flush():
    """Unit harness / shutdown: waits for every pending simulator record and logs the summary (one host sync)."""
    if _SIMT["pending"]:
        torch.cuda.synchronize()
    _simt_drain(force=True)
