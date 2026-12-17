import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional

import msgspec
import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.disaggregation.utils import pre_alloc_fill_len
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
from sglang.srt.speculative.dv2_dctx import DV2_DCTX as _DV2_DCTX
from sglang.srt.speculative.dv2_dctx import dv2_dctx_engaged, dv2_verify_locs
from sglang.srt.speculative.domino_utils import corrector_unary_scores
from sglang.srt.speculative.dspark_components.dspark_draft import resolve_greedy_mask
from sglang.srt.speculative import dv2_stage_fuse as _dv2_stage_fuse  # dv2 STAGE-FUSE (SGLANG_DV2_STAGE_FUSE, default off)
from sglang.srt.speculative import dv2_prepfork as _dv2_prepfork  # dv2 PREPFORK v0.1 (SGLANG_DV2_PREPFORK, default off)
from sglang.srt.speculative import dv2_candout as _dv2_candout  # dv2 CANDOUT v0.1 (SGLANG_DV2_CANDOUT, default off)
_DV2_STAGE_FUSE = _dv2_stage_fuse.requested()

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

# CFUSE (default off): a rollout slot's blocks in six launches a block instead of
# twelve (domino_corrector_fused). Same pinned precision, other summation orders.
_CFUSE = os.environ.get("SGLANG_K31_CFUSE", "0") == "1"

# D1X (default off; c1lat C1LAT116.4): dv2's v2.1 rollout modules (kernels/ops/speculative d1b_rollout / d1m_rollout, built with the
# process env's SGLANG_DV2_D1B_MB / SGLANG_DV2_D1B_PDL words) run the whole rollout in one launch for batches up to
# SGLANG_K31_D1X_MAX_B (default 22): d1b up to 8 rows, d1m above. Larger batches keep the path below (CFUSE or stock). Same weights and
# rounding points, other summation orders. Every decision reads process-uniform inputs only (the word, shapes, the batch size), and a
# module that cannot build or does not fit raises at its first call, so no rank falls back alone.
_D1X = os.environ.get("SGLANG_K31_D1X", "0") == "1"
_D1X_MAX_B = int(os.environ.get("SGLANG_K31_D1X_MAX_B", "22") or 22)
_D1X_D1B_MAX_B = 8
# dv2 D1T v0.1 (DV2R138.1, 12-03, Claude Code; default off; RIG ONLY until its D-3 unit, K-BOOT smoke and a bundle arm): with
# SGLANG_DV2_D1T=1, RSR16 rank chunks of 9..SGLANG_DV2_D1T_MAX_ROWS (default 14: the 12-CTA clusters VR200 holds at once) rows run on
# d1t (12-CTA clusters, kernels/ops/speculative/d1t_rollout) instead of d1m. Process-uniform decision (word, cap, chunk size).
_DV2_D1T = os.environ.get("SGLANG_DV2_D1T", "0") == "1"
_DV2_D1T_MAX = int(os.environ.get("SGLANG_DV2_D1T_MAX_ROWS", "14") or 14)
D1X_STATS = {"calls": 0, "d1b": 0, "d1m": 0, "skipped": 0}

# RSR16 (dv2 DV2R129.18, default off, RIG ONLY until its D-3 shadow): the D1X rollout split by rows over the draft-TP group. Each rank
# rolls out ceil(bs / tp) rows on d1b (<= 8) or d1m (9..22) through the modules' row-window API and one NCCL all-gather (picks; q when
# sampling) restores the batch, so batches above D1X's one-wave limit (22) leave CFUSE, and d1m batches move to one-wave d1b chunks.
# Decisions read process-uniform inputs only (the words, the group size, the batch size), the same on every rank of the group.
_RSR16 = os.environ.get("SGLANG_DV2_RSR16", "0") == "1"
_RSR16_MIN_B = int(os.environ.get("SGLANG_DV2_RSR16_MIN_B", "9") or 9)
RSR16_STATS = {"calls": 0, "d1b": 0, "d1m": 0, "d1t": 0, "declined": 0, "empty_rank_calls": 0}
if _RSR16 and not _D1X:
    raise RuntimeError("SGLANG_DV2_RSR16=1 needs SGLANG_K31_D1X=1 (RSR16 is a D1X dispatch)")
if _DV2_D1T and not _RSR16:  # dv2 D1T v0.1
    raise RuntimeError("SGLANG_DV2_D1T=1 needs SGLANG_DV2_RSR16=1 (d1t is an RSR16 tier)")
# dv2 RSR16W (DV2R131.15, 12-01, Claude Code; default off; RIG ONLY until a bundle arm reads it). SGLANG_DV2_RSR16W=1: RSR16 builds
# the dense corrector window only for this rank's rows [lo, lo + n) and passes ctx_local=True (the d1b / d1m row-window API's RSRW
# form), so the window's index_select / clone / masked_fill touch ceil(bs / tp) rows instead of bs. =2 also packs picks and q into ONE
# all-gather when sampling (the d1b module's RSR v0.31c slot layout): one collective instead of two. Row b of the local window is row
# lo + b of the full one (each row's math is independent), so picks / q are bitwise the served RSR16's (unit: dv2 kit rsr16w).
# Decisions read process-uniform inputs only (the word, the group size, the batch size).
_RSR16W = int(os.environ.get("SGLANG_DV2_RSR16W", "0") or 0)
if _RSR16W not in (0, 1, 2):
    raise RuntimeError(f"SGLANG_DV2_RSR16W={_RSR16W}: use 0, 1 or 2")
RSR16_STATS.update(w_local=0, w_fused=0)
# dv2 RSR16W FW (DV2R131.15, 12-01, Claude Code; default off; RIG ONLY): SGLANG_DV2_RSR16W_FW=1 builds RSR16W's row window with one
# Triton kernel (sglang/kernels/ops/speculative/dv2_rsr16w_window.py), the same bits as _d1x_dense_window (unit: dv2 kit rsr16w).
_RSR16W_FW = os.environ.get("SGLANG_DV2_RSR16W_FW", "0") == "1"
# dv2 ANCSTRIDE v0.1 (DV2R335.6, 12-06, Claude Code; default off; RIG ONLY until its unit and in-situ smoke pass). SGLANG_DV2_ANCSTRIDE=1:
# the draft sampler hands the context window the strided anchor-position view (positions.view(bs, block)[:, 0]) instead of a one-CTA
# .contiguous() copy; rsr16w_dense_window reads it at that stride, _d1x_dense_window reads any stride, and the corrector's own ring /
# CFUSE path below D1X gets a contiguous copy as before. d1b reads the anchor ids at the same stride (d1b_rollout.py). Same values.
_ANCSTRIDE = os.environ.get("SGLANG_DV2_ANCSTRIDE", "0") == "1"
RSR16_STATS.update(w_fw=0)
# dv2 RSR16W MMX v0.1 (DV2R138.5, 12-03, Claude Code; default off; RIG ONLY until a bundle arm reads it). SGLANG_DV2_RSR16W_MMX=1
# (needs SGLANG_DV2_RSR16W=2): the fused slot's one collective + reshape copies become dv2_mmx's one-hop gather (v0.59 form uc: multimem
# stores into a parity half, one release arrival a CTA on every rank's counter, acquire poll; REVIEW_MMX) and its glue kernel, which
# writes recv picks / q in row order. Bytes move unchanged, so picks / q are bitwise the NCCL path's (unit: dv2 kit rsrmmx). The instance
# is built collectively at sampler init (eager, every draft-TP rank, then one probe hop); any decline keeps NCCL on every rank.
# Decisions read process-uniform inputs only (the word, the votes, the slot size).
_RSR16W_MMX = os.environ.get("SGLANG_DV2_RSR16W_MMX", "0") == "1"
RSR16_STATS.update(w_mmx=0)
# dv2 RSR16W TAG v0.1 (DV2R138.8, 12-03, Claude Code; default off; RIG ONLY until a bundle arm reads it). SGLANG_DV2_RSR16W_TAG=1
# (needs SGLANG_DV2_RSR16W=2): the fused slot's gather becomes dv2_tagx's FOLD-T transport (a push kernel that never waits stores tagged
# 64-bit words to every rank, a poll kernel spins on its own buffer and writes recv picks / q in row order; DESIGN_RSRFOLD_1203 s6). Bytes
# move unchanged, so picks / q are bitwise the NCCL path's (unit: dv2 kit rsrtag). Built collectively at sampler init (eager, every
# draft-TP rank, then two probe calls, one a half); any decline keeps MMX / NCCL on every rank. TAG is tried before MMX.
_RSR16W_TAG = os.environ.get("SGLANG_DV2_RSR16W_TAG", "0") == "1"
RSR16_STATS.update(w_tag=0)
if _RSR16W_TAG and _RSR16W != 2:
    print("DV2_RSR16W_TAG DECLINED: needs SGLANG_DV2_RSR16W=2 (got %d)" % _RSR16W, flush=True)


def _dv2_rsr16w_tag_build(corrector, tp_group, slots: int, pool: int, device) -> None:
    """dv2 RSR16W TAG: the FOLD-T gather for the fused RSR16W slot at its largest chunk (_D1X_MAX_B rows of ``slots`` picks and
    ``slots`` x ``pool`` q). COLLECTIVE: call it eagerly (outside graph capture) on every rank of the draft-TP group alike. Sets
    corrector._dv2_rsr16w_tag, or leaves it unset (MMX / NCCL path) when the word is off, the form does not apply, or any rank declined."""
    if not (_RSR16W_TAG and _RSR16 and _RSR16W == 2) or pool <= 0 or pool % 2 or slots <= 0:
        return
    tp = int(getattr(tp_group, "world_size", 1)) if tp_group is not None else 1
    if tp <= 1 or corrector.__dict__.get("_dv2_rsr16w_tag") is not None:
        return
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    from sglang.kernels.ops.speculative.dv2_tagx import Dv2Tag

    pg = getattr(tp_group, "device_group", tp_group)
    if hasattr(symm_mem, "enable_symm_mem_for_group"):
        symm_mem.enable_symm_mem_for_group(pg.group_name)
    rank = int(tp_group.rank_in_group)
    pb, qb = _D1X_MAX_B * slots * 8, _D1X_MAX_B * slots * pool * 4
    sb = -(-(pb + qb) // 16) * 16
    t = Dv2Tag(pg, rank, tp, sb, device)  # votes grid / deadline / slot / host equal on every rank, MIN vote on the mapping
    if not t.ok:
        print("DV2_RSR16W_TAG DECLINED tp %d rank %d: %s" % (tp, rank, t.decline), flush=True)
        return
    good = 1
    for k in range(2):  # two eager calls: compiles both kernels and runs each half once, every rank's bytes into row order
        def _pr(r):
            return torch.arange(sb, dtype=torch.int64, device=device).add_(r * 7 + 1 + k).remainder_(251).to(torch.uint8)
        op = torch.empty(tp * _D1X_MAX_B, slots, dtype=torch.int64, device=device)
        oq = torch.empty(tp * _D1X_MAX_B, slots, pool, dtype=torch.float32, device=device)
        t.gather_rows(_pr(rank), op=op, oq=oq, pb=pb, qb=qb)
        wp = torch.cat([_pr(r)[:pb].clone().view(torch.int64) for r in range(tp)])
        wq = torch.cat([_pr(r)[pb:pb + qb].clone().view(torch.int32) for r in range(tp)])
        good &= int(torch.equal(op.view(-1), wp) and torch.equal(oq.view(-1).view(torch.int32), wq))
    ok = torch.tensor([good], dtype=torch.int32, device=device)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=pg)
    torch.cuda.synchronize(device)
    if int(ok.item()) != 1:
        print("DV2_RSR16W_TAG DECLINED tp %d rank %d: the probe calls did not return every rank's bytes" % (tp, rank), flush=True)
        return
    corrector._dv2_rsr16w_tag = t
    print("DV2_RSR16W_TAG ENGAGED tp %d rank %d nbw %d nbp %d slot %d deadline_s %.0f symmetric_mb %.1f probe ok"
          % (tp, rank, t.nbw, t.nbp, sb, t.deadline_ns / 1e9, 2 * tp * t.maxw * 8 / 2**20), flush=True)
if _RSR16W_MMX and _RSR16W != 2:
    print("DV2_RSR16W_MMX DECLINED: needs SGLANG_DV2_RSR16W=2 (got %d)" % _RSR16W, flush=True)


def _dv2_rsr16w_mmx_build(corrector, tp_group, slots: int, pool: int, device) -> None:
    """dv2 RSR16W MMX: the one-hop gather for the fused RSR16W slot at its largest chunk (_D1X_MAX_B rows of ``slots`` picks and
    ``slots`` x ``pool`` q). COLLECTIVE: call it eagerly (outside graph capture) on every rank of the draft-TP group alike. Sets
    corrector._dv2_rsr16w_mmx, or leaves it unset (NCCL path) when the word is off, the form does not apply, or any rank declined."""
    if not (_RSR16W_MMX and _RSR16 and _RSR16W == 2) or pool <= 0 or pool % 2 or slots <= 0:
        return
    tp = int(getattr(tp_group, "world_size", 1)) if tp_group is not None else 1
    if tp <= 1 or corrector.__dict__.get("_dv2_rsr16w_mmx") is not None:
        return
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    from sglang.kernels.ops.speculative.dv2_mmx import Dv2Mmx

    pg = getattr(tp_group, "device_group", tp_group)
    if hasattr(symm_mem, "enable_symm_mem_for_group"):
        symm_mem.enable_symm_mem_for_group(pg.group_name)
    rank = int(tp_group.rank_in_group)
    sb = -(-(_D1X_MAX_B * slots * 8 + _D1X_MAX_B * slots * pool * 4) // 16) * 16
    m = Dv2Mmx(pg, rank, tp, sb, device)  # v0.59: checks grid / flag / deadline / slot equal on every rank, MIN vote on the mapping
    if not m.ok:
        print("DV2_RSR16W_MMX DECLINED tp %d rank %d: %s" % (tp, rank, m.decline), flush=True)
        return
    probe = torch.arange(sb, dtype=torch.int64, device=device).add_(rank * 7 + 1).remainder_(251).to(torch.uint8)
    got = torch.empty((tp * sb,), dtype=torch.uint8, device=device)
    m.gather(probe).copy_to(got)  # eager, every rank: compiles the gather and runs one hop
    want = torch.cat([torch.arange(sb, dtype=torch.int64, device=device).add_(r * 7 + 1).remainder_(251).to(torch.uint8) for r in range(tp)])
    ok = torch.tensor([1 if torch.equal(got, want) else 0], dtype=torch.int32, device=device)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=pg)
    torch.cuda.synchronize(device)
    if int(ok.item()) != 1:
        print("DV2_RSR16W_MMX DECLINED tp %d rank %d: the probe hop did not return every rank's bytes" % (tp, rank), flush=True)
        return
    corrector._dv2_rsr16w_mmx = m
    print("DV2_RSR16W_MMX ENGAGED tp %d rank %d flag %s nb %d slot %d deadline_s %.0f symmetric_mb %.1f probe ok"
          % (tp, rank, m.flag, m.nb, sb, m.deadline_us / 1e6, 2 * tp * sb / 2**20), flush=True)
# dv2 ROLLWARM v0.1 (DV2R137.36, 12-03, Claude Code; default off; RIG ONLY until its unit passes and a bundle arm reads it): with
# SGLANG_DV2_ROLL_WARM=1 the sampler forks a side stream right after the LM head and launches the rollout kernel once, for one row,
# from a second instance sharing the target module's plan (static inputs copied from the first eager call), so the real rollout starts
# with warm instruction and plan lines (rig LATEPF4 / 4D / 4E / 4F: -7..-14 us a call). Skipped when the target's rows + 1 exceed the
# tier's resident clusters (a second wave). Joined after corrector.propose. The warm launch writes only its own buffers (bitwise).
_ROLL_WARM = os.environ.get("SGLANG_DV2_ROLL_WARM", "0") == "1"
ROLL_WARM_STATS = {"built": 0, "armed": 0, "forks": 0, "gated": 0, "no_plan": 0, "joins": 0}
_ROLL_WARM_SHOWN = set()
# dv2 EAGERN / TGLUE v0.1 (DV2R332.11, 12-05, Claude Code; default off; RIG ONLY until a bundle arm reads it). Both act only inside the
# draft CUDA graph built by CorrectorDraftSampler.capture_hook; eager calls are unchanged.
# SGLANG_DV2_DRAFT_EAGERN=1: the rollout's Exp(1) noise draw (d1b / d1t / d1m prepare on the RSR16 path, D1X propose) is not captured.
#   The sampler draws the same tensor slices eagerly right before each replay of that graph (a wrapper on the draft runner's
#   FullCudaGraphBackend.replay), so the graph holds no RNG op and PyTorch's CUDA-graph RNG replay prologue (2 FillFunctor<long> a
#   replay, R37P01 M) is not launched. Same default generator, slices and order, so the same values and generator state (SVPRE0 / SVEU M).
#   A capture whose only draws are the stock path's per-slot draws (_draw) keeps them in the graph (DECLINED for that size).
# SGLANG_DV2_DRAFT_TGLUE=1: the RSR16 gather (TAG or NCCL non-fused; MMX and the fused NCCL fallback keep their copies) and the D1X module write picks / q straight into the sampler's
#   static out / q_out, the candidate rows go into candidate_out in one copy, and the sampler skips its cat and copies by address
#   (R37P01 M: cat 2.94 + cat 1.70 + copies 1.25 + 2.40 + 2.30 us at bucket 24). Same bytes at the same addresses.
_EAGERN = os.environ.get("SGLANG_DV2_DRAFT_EAGERN", "0") == "1"
_TGLUE = os.environ.get("SGLANG_DV2_DRAFT_TGLUE", "0") == "1"
if _EAGERN and _ROLL_WARM:
    print("DV2_DRAFT_EAGERN DECLINED reason=roll_warm (SGLANG_DV2_ROLL_WARM=1)", flush=True)
    _EAGERN = False
EAGERN_STATS = {"captures": 0, "deferred": 0, "declined": 0, "replays": 0, "draws": 0, "ingraph": 0}
TGLUE_STATS = {"rsr": 0, "d1x": 0, "cand": 0, "skip_out": 0, "skip_q": 0, "skip_cand": 0, "copies": 0}
_EAGERN_PENDING = None  # a list while capture_hook defers draws: a tensor slice per deferred draw, None per in-graph draw
_EAGERN_BACKENDS = ("FullCudaGraphBackend",)
_EAGERN_SHOWN = set()


def _dv2_same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """dv2 TGLUE: b is a at the same address and layout (a copy of b into a would rewrite its own bytes)."""
    return (a.data_ptr() == b.data_ptr() and a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape)
            and tuple(a.stride()) == tuple(b.stride()))


class _DV2RollWarm:
    """dv2 ROLLWARM: the warm twin of one rollout module (plan shared), its static one-row inputs and its side stream."""

    def __init__(self, warm, module):
        self.warm = warm
        n = module.lib.d1b_max_active_clusters() if hasattr(module.lib, "d1b_max_active_clusters") else 0
        self.clusters = int(n)
        self.tier = getattr(module, "NAME", type(module).__name__)
        self.inputs = None
        self.stream = torch.cuda.Stream(device=warm.pre.device)

    @torch.no_grad()
    def arm(self, *, hidden, anchors, context_kv, context_mask, unary_scores, candidate_ids, sampling, row, ctx_row):
        """Copy request ``row`` of the first eager call into static one-row inputs (once; never under capture). The pre-rollout
        GEMM runs on that row into the twin's own buffer; its noise comes from a private generator (the process RNG does not move)."""
        if self.inputs is not None or torch.cuda.is_current_stream_capturing():
            return
        w = self.warm
        h = hidden[row : row + 1].contiguous().clone()
        s = int(h.shape[1])
        torch.mm(h.reshape(s, -1), w.wcat.T, out_dtype=torch.float32, out=w.pre[:s])
        gen = torch.Generator(device=h.device)
        gen.manual_seed(20261203)
        w.noise[:1].exponential_(generator=gen)
        smp = None
        if sampling is not None:
            smp = CorrectorSampling(
                temperatures=sampling.temperatures[row : row + 1].float().contiguous().clone(),
                greedy_mask=sampling.greedy_mask[row : row + 1].bool().contiguous().clone(),
                noise=torch.empty(1, int(candidate_ids.shape[1]), dtype=torch.float32, device=h.device),
            )
        self.inputs = dict(
            hidden=h,
            anchors=anchors[row : row + 1].long().contiguous().clone(),
            context_kv=context_kv[ctx_row : ctx_row + 1].contiguous().clone(),
            context_mask=context_mask[ctx_row : ctx_row + 1].bool().contiguous().clone(),
            unary_picks=torch.zeros(1, 0, dtype=torch.long, device=h.device),
            unary_scores=unary_scores[row : row + 1].to(torch.bfloat16).contiguous().clone(),
            candidate_ids=candidate_ids[row : row + 1].long().contiguous().clone(),
            sampling=smp,
            out_picks=torch.empty(1, s, dtype=torch.int64, device=h.device),
            out_q=(None if smp is None else torch.empty(1, s, int(candidate_ids.shape[1]), dtype=torch.float32, device=h.device)),
        )
        ROLL_WARM_STATS["armed"] += 1

    def fork(self, token_inputs, embed_proj) -> None:
        """One launch on the side stream: no GEMM, no RNG draw, no copies (prepared=True on static inputs of the kernel's layout)."""
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.warm.propose(token_inputs=token_inputs, embed_proj=embed_proj, prepared=True, **self.inputs)

    def join(self) -> None:
        torch.cuda.current_stream().wait_stream(self.stream)
if _RSR16W and not _RSR16:
    print("DV2_RSR16W DECLINED: SGLANG_DV2_RSR16 is off", flush=True)


def _d1x_dense_window(window, rows: int):
    """``window`` as the dense call's context and mask: row w is position anchor - rows + w at ring row
    sink_rows + slot * rows + position % rows, zero and invalid below min_pos (corrector_ring_context_attention's contract)."""
    offsets = torch.arange(-rows, 0, device=window.anchor_positions.device)
    positions = window.anchor_positions.long()[:, None] + offsets
    slots = window.req_pool_indices.long()
    valid = positions >= window.min_pos[slots].long()[:, None]
    locs = window.sink_rows + slots[:, None] * rows + torch.remainder(positions, rows)
    kv = window.kv.index_select(0, locs.reshape(-1)).view(locs.shape[0], rows, *window.kv.shape[1:])
    return kv.masked_fill(~valid[:, :, None, None], 0), valid


def _dv2_rsr16w_fw(window, rows: int):
    """dv2 RSR16W FW: the one-launch window, or None (the caller runs _d1x_dense_window)."""
    from sglang.kernels.ops.speculative.dv2_rsr16w_window import rsr16w_dense_window

    return rsr16w_dense_window(window, rows)


def _dv2_rsr16w_rows(window, lo: int, n: int):
    """dv2 RSR16W: ``window`` restricted to batch rows [lo, lo + n) (the same ring, floors and sink rows)."""
    return CorrectorWindow(kv=window.kv, req_pool_indices=window.req_pool_indices[lo:lo + n],
                           anchor_positions=window.anchor_positions[lo:lo + n], min_pos=window.min_pos, sink_rows=window.sink_rows)


def _cfuse_module(hidden_query: torch.Tensor, token_inputs: torch.Tensor, *, width, heads):
    """The fused slot module when CFUSE is on and serves these activations, else None."""
    if not _CFUSE or not hidden_query.is_cuda:
        return None
    from sglang.kernels.ops.speculative import domino_corrector_fused

    if not domino_corrector_fused.corrector_fused_applies(
        hidden_query, token_inputs, width=width, heads=heads
    ):
        return None
    return domino_corrector_fused


def _rope_tables(positions: torch.Tensor, head_dim: int, dtype: torch.dtype):
    compute_dtype = torch.promote_types(dtype, torch.float32)
    dims = torch.arange(0, head_dim, 2, device=positions.device, dtype=compute_dtype)
    angles = positions[:, None] * (10000.0 ** (-dims / head_dim))
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


def _on_kernels(x: torch.Tensor) -> bool:
    """Whether the rollout's CUDA kernels take these activations: a CPU or a
    wider tensor runs the reference path, on any machine."""
    return x.is_cuda and x.dtype in (torch.bfloat16, torch.float32)


def _rms_norm(x: torch.Tensor, norm: nn.RMSNorm) -> torch.Tensor:
    """``weight * (x * rsqrt(mean(x^2) + eps))`` with FP32 statistics, rounded once."""
    if _on_kernels(x):
        from sglang.kernels.ops.layernorm.rmsnorm_fp32 import rmsnorm_fp32

        return rmsnorm_fp32(x, norm.weight, norm.eps)
    wide = x.to(torch.promote_types(x.dtype, torch.float32))
    wide = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + norm.eps)
    return (wide * norm.weight).to(x.dtype)


def _fused_attention(x: torch.Tensor, head_dim: int) -> bool:
    """Whether the one-launch attention kernels serve these activations."""
    return _on_kernels(x) and head_dim >= 2 and head_dim & (head_dim - 1) == 0


def _history_attention(
    qkv: torch.Tensor, history: torch.Tensor, slot: int, heads: int
) -> torch.Tensor:
    """Attend a slot's two streams to the slots up to it, and record the slot.

    The contract is ``corrector_history_attention``'s; this is its reference.
    """
    bs, width = qkv.shape[0], qkv.shape[-1] // 3
    head_dim = width // heads
    if _fused_attention(qkv, head_dim):
        from sglang.kernels.ops.speculative.domino_corrector import (
            corrector_history_attention,
        )

        return corrector_history_attention(qkv, history, slot, heads=heads)
    # Both streams query the same history. Only the token stream contributes keys
    # and values, so a slot's draft hidden state never reaches later slots.
    history[:, :, slot] = qkv[:, 0, width:].view(bs, heads, 2 * head_dim)
    seen = history[:, :, : slot + 1]
    query = qkv[..., :width].unflatten(-1, (heads, head_dim))
    probs = torch.einsum("bshd,bhjd->bshj", query, seen[..., :head_dim]).softmax(-1)
    return torch.einsum("bshj,bhjd->bshd", probs, seen[..., head_dim:]).flatten(2)


def _context_attention(
    query: torch.Tensor,
    context_kv: Optional[torch.Tensor],
    valid: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    layer: int,
    heads: int,
    window: Optional["CorrectorWindow"] = None,
) -> torch.Tensor:
    """Attend a slot's two streams to the window of projected target context.

    The contract is ``corrector_context_attention``'s; this is its reference.
    ``window`` reads each request's window in place from the ring instead.
    """
    head_dim = query.shape[-1] // heads
    if window is not None:
        from sglang.kernels.ops.speculative.domino_corrector import (
            corrector_ring_context_attention,
        )

        assert _fused_attention(query, head_dim)
        return corrector_ring_context_attention(
            query,
            window.kv,
            window.req_pool_indices,
            window.anchor_positions,
            window.min_pos,
            cos,
            sin,
            sink_rows=window.sink_rows,
            layer=layer,
            heads=heads,
        )
    if _fused_attention(query, head_dim):
        from sglang.kernels.ops.speculative.domino_corrector import (
            corrector_context_attention,
        )

        return corrector_context_attention(
            query, context_kv, valid, cos, sin, layer=layer, heads=heads
        )
    key, value = (
        context_kv[:, :, layer]
        .to(cos.dtype)
        .unflatten(-1, (2 * heads, head_dim))
        .chunk(2, dim=2)
    )
    key = _rotate(key, cos.repeat(1, 2)[:, None, :], sin.repeat(1, 2)[:, None, :])
    mask = valid.bool()[:, None, None, :]
    scores = torch.einsum(
        "bshd,bwhd->bshw", query.to(cos.dtype).unflatten(-1, (heads, head_dim)), key
    )
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    # A request without a window row attends to nothing.
    probs = scores.softmax(dim=-1) * mask.any(dim=-1, keepdim=True)
    return torch.einsum("bshw,bwhd->bshd", probs, value).flatten(2).to(query.dtype)


class CorrectorSampling(msgspec.Struct, frozen=True, kw_only=True):
    """How each request of a block draws its proposals."""

    # [batch], clamped above 0: a greedy row's temperature may be 0 and still divides.
    temperatures: torch.Tensor
    # [batch]; these rows take the argmax.
    greedy_mask: torch.Tensor
    # [batch, K] FP32 scratch, redrawn for every slot.
    noise: torch.Tensor


def _sampling_params(
    *, bs: int, sampling_info, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if sampling_info is None:
        return (
            torch.ones(bs, dtype=torch.float32, device=device),
            torch.ones(bs, dtype=torch.bool, device=device),
        )
    return (
        sampling_info.temperatures.view(-1)[:bs].float().clamp_min(1e-5),
        resolve_greedy_mask(bs=bs, sampling_info=sampling_info, device=device),
    )


# ``corrector_draw`` holds a request's whole pool in one program.
_FUSED_DRAW_MAX_POOL = 8192


def _draw(
    scores: torch.Tensor, candidate_ids: torch.Tensor, sampling: CorrectorSampling
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw [batch] tokens from q = softmax(scores / T) over the candidates, and
    return them with q, [batch, K].

    A greedy row takes its argmax and carries the point mass there, so one
    captured graph serves greedy and sampled rows. The contract is
    ``corrector_draw``'s; this is its reference.
    """
    if _EAGERN_PENDING is not None:  # dv2 EAGERN: this draw stays in the graph (marks the capture)
        _EAGERN_PENDING.append(None)
    noise = sampling.noise.exponential_()
    if (
        scores.is_cuda
        and scores.dtype == torch.float32
        and scores.shape[-1] <= _FUSED_DRAW_MAX_POOL
    ):
        from sglang.kernels.ops.speculative.domino_corrector import corrector_draw

        return corrector_draw(
            scores,
            noise,
            sampling.temperatures,
            sampling.greedy_mask.view(torch.uint8),
            candidate_ids,
        )
    q = (scores.float() / sampling.temperatures[:, None]).softmax(dim=-1)
    # Exponential race: argmax(q / E), E ~ Exp(1), is an exact draw from q.
    noise = noise.clamp_min(torch.finfo(torch.float32).tiny)
    greedy = sampling.greedy_mask[:, None]
    greedy_choice = scores.argmax(dim=-1, keepdim=True)
    choice = torch.where(
        greedy, greedy_choice, (q / noise).argmax(dim=-1, keepdim=True)
    )
    point_mass = torch.zeros_like(q).scatter_(1, greedy_choice, 1.0)
    return candidate_ids.gather(1, choice).squeeze(1), torch.where(
        greedy, point_mass, q
    )


def _candidate_scores(
    base: torch.Tensor,
    candidate_ids: torch.Tensor,
    table: torch.Tensor,
    correction: torch.Tensor,
) -> torch.Tensor:
    """``base`` plus the correction of each candidate, [batch, K] in the correction's
    dtype: ``table`` is the head's [vocab, emb] output layer. The contract is
    ``corrector_candidate_scores``'s; this is its reference."""
    emb = table.shape[1]
    if (
        correction.is_cuda
        and correction.dtype == torch.float32
        and table.dtype in (torch.bfloat16, torch.float32)
        and emb & (emb - 1) == 0
    ):
        from sglang.kernels.ops.speculative.domino_corrector import (
            corrector_candidate_scores,
        )

        return corrector_candidate_scores(base, candidate_ids, table, correction)
    weight = F.embedding(candidate_ids, table).to(correction.dtype)
    return torch.baddbmm(
        base.to(correction.dtype)[:, :, None], weight, correction[:, :, None]
    )[:, :, 0]


def _fused_output_head(
    hidden: torch.Tensor, embed_proj: nn.Sequential, *, width: int
) -> bool:
    """Whether one launch computes a slot's correction (``corrector_output_head``)."""
    emb = embed_proj[0].out_features
    return (
        _on_kernels(hidden)
        and isinstance(embed_proj[1], nn.SiLU)
        and width & (width - 1) == 0
        and emb & (emb - 1) == 0
    )


class CorrectorWindow(msgspec.Struct, frozen=True, kw_only=True):
    """Each request's context window, read in place from ``CorrectorContext``'s ring:
    window row ``w`` is position ``anchor - window + w`` at ring row
    ``sink_rows + slot * window + position % window``, valid from ``min_pos[slot]``."""

    kv: torch.Tensor  # [ring rows, layers, 2 * d_model]
    req_pool_indices: torch.Tensor  # [batch]
    anchor_positions: torch.Tensor  # [batch]
    min_pos: torch.Tensor  # [req pool rows], int32
    sink_rows: int


class _CorrectorBlock(nn.Module):
    """One block's parameters; ``_RolloutPlan`` lays them out for the rollout."""

    def __init__(self, hidden_size: int, width: int, heads: int, eps: float):
        super().__init__()
        self.heads = heads
        self.self_norm = nn.RMSNorm(width, eps)
        self.self_qkv = nn.Linear(width, 3 * width, bias=False)
        self.self_out = nn.Linear(width, width, bias=False)
        self.cross_norm = nn.RMSNorm(width, eps)
        self.cross_q = nn.Linear(width, width, bias=False)
        self.cross_kv = nn.Linear(hidden_size, 2 * width, bias=False)
        self.cross_out = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.RMSNorm(width, eps)
        self.mlp_gate_up = nn.Linear(width, 8 * width, bias=False)
        self.mlp_down = nn.Linear(4 * width, width, bias=False)


class TransformerCorrector(nn.Module):
    """Two-stream Domino head conditioned on prior picks and committed context."""

    def __init__(self, hidden_size: int, config: dict, eps: float):
        super().__init__()
        width, heads = config["d_model"], config["heads"]
        self.head_dim = width // heads
        self.context_window = config["context_window"]
        self.input_hidden = nn.Linear(hidden_size, width, bias=False)
        self.input_token = nn.Linear(hidden_size, width, bias=False)
        self.blocks = nn.ModuleList(
            _CorrectorBlock(hidden_size, width, heads, eps)
            for _ in range(config["layers"])
        )
        self.output_norm = nn.RMSNorm(width, eps)
        self.mlp_act = SiluAndMul()
        self._rollout_plans: dict = {}
        self._head_plans: dict = {}

    def project_context(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project committed target context to [..., layers, 2 * d_model]."""
        return torch.stack([block.cross_kv(hidden) for block in self.blocks], dim=-2)

    @torch.no_grad()
    def token_table(self, embedding: Callable, vocab_size: int) -> torch.Tensor:
        """[vocab, width]: what each token id adds to a slot's streams."""
        ids = torch.arange(vocab_size, device=self.input_token.weight.device)
        # Chunked: the embeddings of the whole vocabulary are tens of times the table.
        return torch.cat(
            [self.input_token(embedding(chunk)) for chunk in ids.split(8192)]
        )

    def _rollout_plan(self, num_slots: int) -> "_RolloutPlan":
        weight = self.input_token.weight
        key = (num_slots, weight.device, weight.dtype)
        if key not in self._rollout_plans:
            self._rollout_plans[key] = _RolloutPlan.build(self, num_slots)
        return self._rollout_plans[key]

    def _head_plan(self, head_weight: torch.Tensor, hidden_size: int) -> "_HeadPlan":
        key = (id(head_weight), head_weight.device, head_weight.dtype, hidden_size)
        if key not in self._head_plans:
            self._head_plans[key] = _HeadPlan.build(head_weight, hidden_size)
        return self._head_plans[key]

    @torch.no_grad()
    def propose(
        self,
        *,
        hidden: torch.Tensor,
        anchors: torch.Tensor,
        context_kv: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        token_inputs: torch.Tensor,
        embed_proj: nn.Sequential,
        unary_picks: torch.Tensor,
        unary_scores: torch.Tensor,
        candidate_ids: Optional[torch.Tensor] = None,
        sampling: Optional[CorrectorSampling] = None,
        context_window: Optional[CorrectorWindow] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Propose [batch, slots] tokens. Slot 1 follows the anchor.

        The first ``unary_picks.shape[1]`` slots keep those picks. The others add
        the correction to ``unary_scores``, which span ``candidate_ids`` or the
        vocabulary (see ``corrector_unary_scores``), and take the argmax. With
        ``sampling``, which needs ``candidate_ids``, they draw from the corrected
        scores instead and their q, [batch, corrected slots, K], is returned too.

        ``token_inputs`` is ``token_table``'s [vocab, width] table. The context is
        ``context_kv`` / ``context_mask`` (``CorrectorContext.gather``), or
        ``context_window`` read in place on the kernels.

        A block is a few hundred small kernels, so the rollout is laid out for few
        launches (see ``_RolloutPlan``). In the blocks, as in training, products
        round in the activation dtype and norms accumulate in FP32. The output head
        runs in FP32: its sums are the scores the picks are compared on.
        """
        if _D1X:
            out = self._d1x_propose(
                hidden=hidden,
                anchors=anchors,
                context_kv=context_kv,
                context_mask=context_mask,
                token_inputs=token_inputs,
                embed_proj=embed_proj,
                unary_picks=unary_picks,
                unary_scores=unary_scores,
                candidate_ids=candidate_ids,
                sampling=sampling,
                context_window=context_window,
            )
            if out is not None:
                return out
        if context_window is not None and not context_window.anchor_positions.is_contiguous():  # dv2 ANCSTRIDE v0.1: the ring /
            context_window = CorrectorWindow(  # CFUSE kernels below read contiguous anchors (as before the word)
                kv=context_window.kv, req_pool_indices=context_window.req_pool_indices,
                anchor_positions=context_window.anchor_positions.contiguous(), min_pos=context_window.min_pos,
                sink_rows=context_window.sink_rows)
        bs, num_slots, hidden_size = hidden.shape
        num_unary_slots = unary_picks.shape[1]
        plan = self._rollout_plan(num_slots)
        wide, width, head_dim = plan.wide, plan.width, self.head_dim
        heads = width // head_dim

        head = self._head_plan(embed_proj[0].weight, hidden_size)
        hidden_part = head.hidden_part(hidden, wide)
        fused_head = _fused_output_head(hidden, embed_proj, width=width)

        context_valid = None if context_mask is None else context_mask.to(torch.uint8)
        # [batch, slots, 2 streams, width]: what each stream adds to the token.
        hidden_query = self.input_hidden(hidden)
        fused = _cfuse_module(hidden_query, token_inputs, width=width, heads=heads)
        slot_inputs = (
            None
            if fused is not None
            else torch.stack((torch.zeros_like(hidden_query), hidden_query), dim=2)
        )
        # [batch, heads, slots, 2 * head_dim]: a slot's key, then its value.
        history = [
            hidden_query.new_empty((bs, heads, num_slots, 2 * head_dim))
            for _ in plan.blocks
        ]
        scratch = (
            None
            if fused is None
            else fused.corrector_fused_scratch(bs, width, hidden_query)
        )
        previous = anchors
        picks, q_rows = [], []
        for i in range(num_slots):
            if fused is not None:
                streams = fused.corrector_fused_slot(
                    slot=i,
                    previous=previous,
                    token_inputs=token_inputs,
                    hidden_query=hidden_query,
                    plan_blocks=plan.blocks,
                    norm_blocks=self.blocks,
                    history=history,
                    scratch=scratch,
                    context_cos=plan.context_cos,
                    context_sin=plan.context_sin,
                    heads=heads,
                    context_kv=context_kv,
                    context_valid=context_valid,
                    window=context_window,
                )
            else:
                streams = token_inputs[previous][:, None, :] + slot_inputs[:, i]
                flat = streams.view(bs * 2, width)
                for j, (block, norms) in enumerate(zip(plan.blocks, self.blocks)):
                    inputs = _rms_norm(streams, norms.self_norm)
                    attended = _history_attention(
                        torch.matmul(inputs, block.query_key_value_t[i]),
                        history[j],
                        i,
                        heads,
                    )
                    flat.addmm_(attended.reshape(bs * 2, width), block.self_out_t)

                    inputs = _rms_norm(streams, norms.cross_norm)
                    attended = _context_attention(
                        torch.matmul(inputs, block.cross_query_t[i]),
                        context_kv,
                        context_valid,
                        plan.context_cos,
                        plan.context_sin,
                        layer=j,
                        heads=heads,
                        window=context_window,
                    )
                    flat.addmm_(attended.reshape(bs * 2, width), block.cross_out_t)

                    inputs = _rms_norm(streams, norms.mlp_norm)
                    gate_up = torch.matmul(inputs, block.gate_up_t)
                    # The fused op picks its backend by machine, not by tensor.
                    hidden_mlp = (
                        self.mlp_act(gate_up)
                        if _on_kernels(gate_up)
                        else self.mlp_act.forward_native(gate_up)
                    )
                    flat.addmm_(hidden_mlp.view(bs * 2, -1), block.down_t)
            if i < num_unary_slots:
                previous = unary_picks[:, i]
            else:
                correction = self._correction(
                    streams, hidden_part[:, i], head, embed_proj, fused=fused_head
                )
                scores = unary_scores[:, i - num_unary_slots]
                if candidate_ids is None:
                    previous = (
                        scores + embed_proj[2](correction.to(scores.dtype))
                    ).argmax(dim=-1)
                else:
                    scores = _candidate_scores(
                        scores, candidate_ids, embed_proj[2].weight, correction
                    )
                    if sampling is None:
                        choice = scores.argmax(dim=-1, keepdim=True)
                        previous = candidate_ids.gather(1, choice).squeeze(1)
                    else:
                        previous, q = _draw(scores, candidate_ids, sampling)
                        q_rows.append(q)
            picks.append(previous)
        return torch.stack(picks, dim=1), torch.stack(q_rows, dim=1) if q_rows else None

    def _dv2_rsr16_module(self, kind: str, num_slots: int, embed_proj: nn.Sequential, pool: int, max_bs: int):
        """RSR16's d1b / d1m module: its own instance, buffers sized for the whole batch (prepare() runs over all rows)."""
        mods = self.__dict__.setdefault("_dv2_rsr16_modules", {})
        key = (kind, num_slots, id(embed_proj), pool, max_bs)
        if key not in mods:
            if kind == "d1b":
                from sglang.kernels.ops.speculative.d1b_rollout import D1bRollout as cls
            elif kind == "d1t":  # dv2 D1T v0.1
                from sglang.kernels.ops.speculative.d1t_rollout import D1tRollout as cls
            else:
                from sglang.kernels.ops.speculative.d1m_rollout import D1mRollout as cls
            mods[key] = cls(self, embed_proj, num_slots=num_slots, num_unary_slots=0, candidate_pool_size=pool, max_bs=max_bs)
            if kind == "d1t":  # dv2 D1T v0.1: one wave at the cap on every rank, or fail loud (all ranks alike)
                n_cl = int(mods[key].lib.d1b_max_active_clusters())
                if n_cl < _DV2_D1T_MAX:
                    raise RuntimeError(f"SGLANG_DV2_D1T: the device holds {n_cl} 12-CTA clusters < SGLANG_DV2_D1T_MAX_ROWS={_DV2_D1T_MAX}")
                self.__dict__["_dv2_d1t_clusters"] = n_cl
            if _ROLL_WARM:
                self._dv2_rw_build(mods[key], cls, embed_proj, num_slots, pool, max_bs)
        return mods[key]

    def _dv2_prepfork_key(self, module, hidden, bs, lo, n, context_window, sampling):
        """dv2 PREPFORK v0.1: what the fork and the take must agree on."""
        return (id(module), id(hidden), int(bs), int(lo), int(n), id(context_window), sampling is None,
                _EAGERN_PENDING is not None and sampling is not None)

    def _dv2_prepfork_stale(self, pf, where: str) -> None:
        """dv2 PREPFORK v0.1: join a fork nothing takes; a fork that drew noise must have been taken (the draw order moved)."""
        _dv2_prepfork.join(pf)
        _dv2_prepfork.STATS["stale"] += 1
        if pf.drew:
            raise RuntimeError(f"SGLANG_DV2_PREPFORK: a fork that drew noise was not taken (at {where}); the draw order changed")
        _dv2_prepfork.say("STALE", f"at={where} stats={dict(_dv2_prepfork.STATS)}")

    def _dv2_prepfork_drop(self) -> None:
        """dv2 PREPFORK v0.1: the sampler's exit join of a fork the corrector did not take (normally none is left)."""
        pf = self.__dict__.pop("_dv2_prepfork_pending", None)
        if pf is not None:
            self._dv2_prepfork_stale(pf, "drop")

    def _dv2_prepfork_fork(self, *, hidden, bs, sampling, context_window, pool, vocab_size, num_unary_slots, embed_proj) -> None:
        """dv2 PREPFORK v0.1 (the after_head hook): issue _dv2_rsr16_propose's window rows and module.prepare() on a side stream when
        that path will run them, decided as it decides from inputs known at the head end; else nothing (they run inline as before)."""
        old = self.__dict__.pop("_dv2_prepfork_pending", None)
        if old is not None:  # an earlier call never reached the corrector (an exception): join it first
            self._dv2_prepfork_stale(old, "fork")
        group = self.__dict__.get("_dv2_rsr16_group")
        num_slots = int(hidden.shape[1])
        tp = int(getattr(group, "world_size", 1)) if group is not None else 1
        c = -(-bs // tp)
        pooled = (num_slots - num_unary_slots) > 0 and 0 < pool < vocab_size  # corrector_unary_scores returns ids iff pooled
        if (not (_D1X and _RSR16) or _ROLL_WARM or tp <= 1 or bs < _RSR16_MIN_B or c > _D1X_MAX_B or num_unary_slots != 0
                or not pooled or not hidden.is_cuda or (context_window is not None and not _RSR16W)):  # fmt: skip
            _dv2_prepfork.STATS["decline"] += 1
            _dv2_prepfork.say("DECLINE", f"bs {bs} tp {tp} chunk {c} pooled {int(pooled)} unary {num_unary_slots} rsr16w {_RSR16W}")
            return
        rank = int(group.rank_in_group)
        kind = "d1b" if c <= _D1X_D1B_MAX_B else ("d1t" if _DV2_D1T and c <= _DV2_D1T_MAX else "d1m")
        module = self._dv2_rsr16_module(kind, num_slots, embed_proj, int(pool), tp * _D1X_MAX_B)  # on the current stream
        lo = rank * c
        n = min(bs, lo + c) - lo
        eagern = _EAGERN_PENDING is not None and sampling is not None
        self._dv2_prepfork_pending = _dv2_prepfork.fork(
            key=self._dv2_prepfork_key(module, hidden, bs, lo, n, context_window, sampling), module=module, hidden=hidden,
            prep_sampling=None if eagern else sampling, window=context_window, lo=lo, n=n, rows=self.context_window,
            rows_fn=_dv2_rsr16w_rows, fw_fn=_dv2_rsr16w_fw if _RSR16W_FW else None, dense_fn=_d1x_dense_window)
        _dv2_prepfork.say("ENGAGED", f"tp {tp} rank {rank} bs {bs} chunk {c} rows {n} kind {kind} window {int(context_window is not None)} "
                          f"eagern {int(eagern)} capturing {int(torch.cuda.is_current_stream_capturing())}")

    def _dv2_rsr16_propose(self, *, hidden, anchors, context_kv, context_mask, token_inputs, embed_proj, unary_picks, unary_scores,
                           candidate_ids, sampling, context_window):
        """RSR16: this rank's rows of the rollout, gathered over the draft-TP group; None for the D1X path (word off for this call)."""
        group = self.__dict__.get("_dv2_rsr16_group")
        bs, num_slots, _ = hidden.shape
        tp = int(getattr(group, "world_size", 1)) if group is not None else 1
        c = -(-bs // tp)
        if (tp <= 1 or bs < _RSR16_MIN_B or c > _D1X_MAX_B or unary_picks.shape[1] != 0 or candidate_ids is None
                or not hidden.is_cuda):  # fmt: skip
            RSR16_STATS["declined"] += 1
            return None
        rank = int(group.rank_in_group)
        kind = "d1b" if c <= _D1X_D1B_MAX_B else ("d1t" if _DV2_D1T and c <= _DV2_D1T_MAX else "d1m")  # dv2 D1T v0.1
        pool = int(candidate_ids.shape[1])
        module = self._dv2_rsr16_module(kind, num_slots, embed_proj, pool, tp * _D1X_MAX_B)
        lo = rank * c
        n = min(bs, lo + c) - lo
        pf = self.__dict__.pop("_dv2_prepfork_pending", None)  # dv2 PREPFORK v0.1: the side stream's preps, if they match
        if pf is not None and pf.key != self._dv2_prepfork_key(module, hidden, bs, lo, n, context_window, sampling):
            self._dv2_prepfork_stale(pf, "key")
            pf = None
        w_kw = {}
        if context_window is not None:
            if _RSR16W:  # dv2 RSR16W: this rank's rows only (none on an empty rank: the module is not called there)
                if n > 0:
                    if pf is not None:  # dv2 PREPFORK: the window came from the side stream (joined below, before propose)
                        pf_kv, pf_valid, pf_fw = pf.ctx
                        w_win, w_fw = None, ((pf_kv, pf_valid) if pf_fw else None)
                    else:
                        w_win = _dv2_rsr16w_rows(context_window, lo, n)
                        w_fw = _dv2_rsr16w_fw(w_win, self.context_window) if _RSR16W_FW else None
                    if w_fw is not None:
                        context_kv, context_mask = w_fw
                        RSR16_STATS["w_fw"] += 1
                    elif pf is not None:  # dv2 PREPFORK: _d1x_dense_window ran on the side stream
                        context_kv, context_mask = pf_kv, pf_valid
                    else:
                        context_kv, context_mask = _d1x_dense_window(w_win, self.context_window)
                    w_kw = dict(ctx_local=True)
                    RSR16_STATS["w_local"] += 1
            else:
                context_kv, context_mask = _d1x_dense_window(context_window, self.context_window)
        if _ROLL_WARM:  # dv2 ROLLWARM: the plan for this batch size (this rank's rows); the first eager call arms the twin's inputs
            twin = self.__dict__.get("_dv2_rw_twins", {}).get(id(module))
            if twin is not None and n > 0:
                twin.arm(hidden=hidden, anchors=anchors, context_kv=context_kv, context_mask=context_mask, unary_scores=unary_scores,
                         candidate_ids=candidate_ids, sampling=sampling, row=lo, ctx_row=(0 if w_kw.get("ctx_local") else lo))
            self.__dict__.setdefault("_dv2_rw_plan", {})[bs] = (twin, n)
        # The pre-GEMM and the noise draw over ALL rows (the row window reads them at its offset): the full batch's bytes.
        if pf is not None:  # dv2 PREPFORK v0.1: prepare() (and the window) ran on the side stream; join it where prepare() ran
            _dv2_prepfork.join(pf)
            _dv2_prepfork.STATS["take"] += 1
            if _EAGERN_PENDING is not None and sampling is not None:  # the fork's prepare drew nothing; record the deferred draw here
                _EAGERN_PENDING.append(module.noise[:bs])
            if _dv2_prepfork.STATS["take"] == 1:
                _dv2_prepfork.say("TAKE", f"first tp {tp} rank {rank} bs {bs} chunk {c} rows {n} kind {kind} stats {dict(_dv2_prepfork.STATS)}")
        elif _EAGERN_PENDING is not None and sampling is not None:  # dv2 EAGERN: the draw runs eagerly before each replay
            module.prepare(hidden, None)
            _EAGERN_PENDING.append(module.noise[:bs])
        else:
            module.prepare(hidden, sampling)
        w_fused = _RSR16W == 2 and sampling is not None
        g_dest = self.__dict__.get("_dv2_tglue_dest")  # dv2 TGLUE: (out [rows, S] int64, q_out [rows, S, K] FP32) of the sampler
        if g_dest is not None and not (g_dest[0].shape[0] >= tp * c and tuple(g_dest[0].shape[1:]) == (num_slots,)
                                       and tuple(g_dest[1].shape[1:]) == (num_slots, pool) and g_dest[1].shape[0] >= tp * c):
            g_dest = None
        if w_fused:  # dv2 RSR16W=2: picks [c, S] int64 then q [c, S, K] FP32 in one 16-byte aligned slot (d1b RSR v0.31c layout)
            w_pb, w_qb = c * num_slots * 8, c * num_slots * pool * 4
            w_st = -(-(w_pb + w_qb) // 16) * 16
            w_send = torch.empty(w_st, dtype=torch.uint8, device=hidden.device)
            send_p = w_send[:w_pb].view(torch.int64).view(c, num_slots)
            send_q = w_send[w_pb:w_pb + w_qb].view(torch.float32).view(c, num_slots, pool)
        else:
            send_p = torch.empty(c, num_slots, dtype=torch.int64, device=hidden.device)
            send_q = None if sampling is None else torch.empty(c, num_slots, pool, dtype=torch.float32, device=hidden.device)
        if n > 0:
            module.propose(
                hidden=hidden,
                anchors=anchors.long(),
                context_kv=context_kv,
                context_mask=context_mask.bool(),
                token_inputs=token_inputs,
                embed_proj=embed_proj,
                unary_picks=unary_picks,
                unary_scores=unary_scores,
                candidate_ids=candidate_ids.long(),
                sampling=sampling,
                out_picks=send_p,
                out_q=send_q,
                prepared=True,
                row_lo=lo,
                nrows=n,
                out_row_lo=0,
                **w_kw,
            )
        else:
            RSR16_STATS["empty_rank_calls"] += 1  # rows [lo, lo + c) are all past the batch: send rows are dropped below
        if w_fused:  # one collective; the rank-major slots reshape to row order (one copy each, as d1b's fused RSR path)
            w_tag = self.__dict__.get("_dv2_rsr16w_tag")
            w_mmx = self.__dict__.get("_dv2_rsr16w_mmx")
            if w_tag is not None and w_st <= w_tag.max_slot and pool % 2 == 0:  # dv2 RSR16W TAG v0.1: FOLD-T push + poll into row order
                if g_dest is not None:  # dv2 TGLUE: the poll writes the sampler's buffers
                    recv_p, recv_q = g_dest[0][: tp * c], g_dest[1][: tp * c]
                    TGLUE_STATS["rsr"] += 1
                else:
                    recv_p = torch.empty(tp * c, num_slots, dtype=torch.int64, device=hidden.device)
                    recv_q = torch.empty(tp * c, num_slots, pool, dtype=torch.float32, device=hidden.device)
                w_tag.gather_rows(w_send, op=recv_p, oq=recv_q, pb=w_pb, qb=w_qb)
                RSR16_STATS["w_tag"] += 1
                if RSR16_STATS["w_tag"] == 1:
                    print("DV2_RSR16W_TAG FIRST tp %d rank %d bs %d chunk %d rows %d slot %d" % (tp, rank, bs, c, n, w_st), flush=True)
            elif w_mmx is not None and w_st <= w_mmx.max_slot and pool % 2 == 0:  # dv2 RSR16W MMX v0.1: one hop + glue into row order
                recv_p = torch.empty(tp * c, num_slots, dtype=torch.int64, device=hidden.device)
                recv_q = torch.empty(tp * c, num_slots, pool, dtype=torch.float32, device=hidden.device)
                w_mmx.gather(w_send).glue(op=recv_p, oq=recv_q, oc=None, chunk=c, S=num_slots, K=pool, pb=w_pb, qb=w_qb)
                RSR16_STATS["w_mmx"] += 1
                if RSR16_STATS["w_mmx"] == 1:
                    print("DV2_RSR16W_MMX FIRST tp %d rank %d bs %d chunk %d rows %d slot %d" % (tp, rank, bs, c, n, w_st), flush=True)
            else:
                w_recv = torch.empty(tp * w_st, dtype=torch.uint8, device=hidden.device)
                group.all_gather_into_tensor(w_recv, w_send)
                w_rv = w_recv.view(tp, w_st)
                recv_p = w_rv[:, :w_pb].view(torch.int64).reshape(tp * c, num_slots)
                recv_q = w_rv[:, w_pb:w_pb + w_qb].view(torch.float32).reshape(tp * c, num_slots, pool)
            RSR16_STATS["w_fused"] += 1
        else:
            if g_dest is not None:  # dv2 TGLUE: the gathers write the sampler's buffers
                recv_p = g_dest[0][: tp * c]
                TGLUE_STATS["rsr"] += 1
            else:
                recv_p = torch.empty(tp * c, num_slots, dtype=torch.int64, device=hidden.device)
            group.all_gather_into_tensor(recv_p, send_p)
            recv_q = None
            if send_q is not None:
                if g_dest is not None:
                    recv_q = g_dest[1][: tp * c]
                else:
                    recv_q = torch.empty(tp * c, num_slots, pool, dtype=torch.float32, device=hidden.device)
                group.all_gather_into_tensor(recv_q, send_q)
        RSR16_STATS["calls"] += 1
        RSR16_STATS[kind] += 1
        if kind == "d1t" and RSR16_STATS["d1t"] == 1:  # dv2 D1T v0.1 proof line
            print("DV2_D1T ENGAGED tp %d rank %d bs %d chunk %d clusters %d max_rows %d"
                  % (tp, rank, bs, c, int(self.__dict__.get("_dv2_d1t_clusters", -1)), _DV2_D1T_MAX), flush=True)
        if RSR16_STATS["calls"] == 1:
            import logging

            logging.getLogger(__name__).info(
                "DV2_RSR16 ENGAGED tp %d rank %d min_b %d: first call bs %d chunk %d tier %s sampling %s",
                tp, rank, _RSR16_MIN_B, bs, c, kind, sampling is not None,
            )
        if _RSR16W and RSR16_STATS["calls"] == 1:
            print("DV2_RSR16W ENGAGED mode %d tp %d rank %d: first call bs %d chunk %d rows %d local %s fused %s fw %d"
                  % (_RSR16W, tp, rank, bs, c, n, bool(w_kw), w_fused, RSR16_STATS["w_fw"]), flush=True)
        return recv_p[:bs], (recv_q[:bs] if recv_q is not None else None)

    def _d1x_module(self, kind: str, num_slots: int, embed_proj: nn.Sequential, pool: int):
        """The d1b / d1m module for ``num_slots`` (built once a process; raises when it cannot serve this corrector)."""
        mods = self.__dict__.setdefault("_d1x_modules", {})
        key = (kind, num_slots, id(embed_proj), pool)
        if key not in mods:
            if kind == "d1b":
                from sglang.kernels.ops.speculative.d1b_rollout import D1bRollout as cls
            else:
                from sglang.kernels.ops.speculative.d1m_rollout import D1mRollout as cls
            # max_bs = the dispatch limit: the module's buffers are sized for it.
            mods[key] = cls(self, embed_proj, num_slots=num_slots, num_unary_slots=0, candidate_pool_size=pool, max_bs=_D1X_MAX_B)
            if _ROLL_WARM:
                self._dv2_rw_build(mods[key], cls, embed_proj, num_slots, pool, _D1X_MAX_B)
        return mods[key]

    def _dv2_rw_build(self, module, cls, embed_proj, num_slots, pool, max_bs):
        """dv2 ROLLWARM: the module's warm twin (same constructor arguments, plan shared through dv2_share_plan)."""
        from sglang.kernels.ops.speculative.d1b_rollout import dv2_share_plan

        warm = cls(self, embed_proj, num_slots=num_slots, num_unary_slots=0, candidate_pool_size=pool, max_bs=max_bs)
        dv2_share_plan(module, warm)
        self.__dict__.setdefault("_dv2_rw_twins", {})[id(module)] = _DV2RollWarm(warm, module)
        ROLL_WARM_STATS["built"] += 1

    def dv2_roll_warm_fork(self, bs: int, token_inputs, embed_proj) -> None:
        """dv2 ROLLWARM: the after-LM-head hook. Forks only with a recorded plan for bs, armed inputs and rows + 1 <= clusters."""
        plan = self.__dict__.get("_dv2_rw_plan", {}).get(bs)
        twin, n = plan if plan is not None else (None, 0)
        if twin is None or twin.inputs is None:
            ROLL_WARM_STATS["no_plan"] += 1
            return
        if n < 1 or n + 1 > twin.clusters:
            ROLL_WARM_STATS["gated"] += 1
            return
        twin.fork(token_inputs, embed_proj)
        self.__dict__["_dv2_rw_pending"] = twin
        ROLL_WARM_STATS["forks"] += 1
        if (twin.tier, bs, n) not in _ROLL_WARM_SHOWN:
            _ROLL_WARM_SHOWN.add((twin.tier, bs, n))
            print("DV2_ROLL_WARM ENGAGED tier %s bs %d rows %d clusters %d fork after_head stats %s"
                  % (twin.tier, bs, n, twin.clusters, dict(ROLL_WARM_STATS)), flush=True)

    def dv2_roll_warm_join(self) -> None:
        """dv2 ROLLWARM: the current stream waits on a pending warm launch (every corrector path ends joined)."""
        twin = self.__dict__.pop("_dv2_rw_pending", None)
        if twin is not None:
            twin.join()
            ROLL_WARM_STATS["joins"] += 1

    def _d1x_propose(self, *, hidden, anchors, context_kv, context_mask, token_inputs, embed_proj, unary_picks, unary_scores,
                     candidate_ids, sampling, context_window):
        """D1X: the rollout on dv2's module, or None for the path below (batch above the limit, unary slots, no candidate pool)."""
        if _RSR16:
            out = self._dv2_rsr16_propose(
                hidden=hidden,
                anchors=anchors,
                context_kv=context_kv,
                context_mask=context_mask,
                token_inputs=token_inputs,
                embed_proj=embed_proj,
                unary_picks=unary_picks,
                unary_scores=unary_scores,
                candidate_ids=candidate_ids,
                sampling=sampling,
                context_window=context_window,
            )
            if out is not None:
                return out
        bs, num_slots, _ = hidden.shape
        if bs > _D1X_MAX_B or unary_picks.shape[1] != 0 or candidate_ids is None or not hidden.is_cuda:
            D1X_STATS["skipped"] += 1
            return None
        kind = "d1b" if bs <= _D1X_D1B_MAX_B else "d1m"
        module = self._d1x_module(kind, num_slots, embed_proj, int(candidate_ids.shape[1]))
        if context_window is not None:
            context_kv, context_mask = _d1x_dense_window(context_window, self.context_window)
        if _ROLL_WARM:  # dv2 ROLLWARM: the plan for this batch size (all bs rows); the first eager call arms the twin's inputs
            twin = self.__dict__.get("_dv2_rw_twins", {}).get(id(module))
            if twin is not None:
                twin.arm(hidden=hidden, anchors=anchors, context_kv=context_kv, context_mask=context_mask, unary_scores=unary_scores,
                         candidate_ids=candidate_ids, sampling=sampling, row=0, ctx_row=0)
            self.__dict__.setdefault("_dv2_rw_plan", {})[bs] = (twin, bs)
        out_picks = torch.empty(bs, num_slots, dtype=torch.int64, device=hidden.device)
        out_q = (
            None
            if sampling is None
            else torch.empty(bs, num_slots, int(candidate_ids.shape[1]), dtype=torch.float32, device=hidden.device)
        )
        g_dest = self.__dict__.get("_dv2_tglue_dest")  # dv2 TGLUE: the module writes the sampler's buffers (its D3e direct path)
        if (g_dest is not None and g_dest[0].shape[0] >= bs and tuple(g_dest[0].shape[1:]) == (num_slots,)
                and (out_q is None or (g_dest[1].shape[0] >= bs and tuple(g_dest[1].shape[1:]) == tuple(out_q.shape[1:])))):
            out_picks = g_dest[0][:bs]
            out_q = None if out_q is None else g_dest[1][:bs]
            TGLUE_STATS["d1x"] += 1
        g_prep = False
        if _EAGERN_PENDING is not None and sampling is not None:  # dv2 EAGERN: prepare without the draw; it runs before each replay
            module.prepare(hidden, None)
            _EAGERN_PENDING.append(module.noise[:bs])
            g_prep = True
        D1X_STATS["calls"] += 1
        D1X_STATS[kind] += 1
        return module.propose(
            hidden=hidden,
            anchors=anchors.long(),
            context_kv=context_kv,
            context_mask=context_mask.bool(),
            token_inputs=token_inputs,
            embed_proj=embed_proj,
            unary_picks=unary_picks,
            unary_scores=unary_scores,
            candidate_ids=candidate_ids.long(),
            sampling=sampling,
            out_picks=out_picks,
            out_q=out_q,
            prepared=g_prep,
        )

    def _correction(
        self,
        streams: torch.Tensor,
        hidden_part: torch.Tensor,
        head: "_HeadPlan",
        embed_proj: nn.Sequential,
        *,
        fused: bool,
    ) -> torch.Tensor:
        """A slot's [batch, emb] correction from its hidden stream, in FP32."""
        if fused:
            from sglang.kernels.ops.speculative.domino_corrector import (
                corrector_output_head,
            )

            return corrector_output_head(
                streams,
                self.output_norm.weight,
                self.output_norm.eps,
                head.state_t,
                hidden_part,
            )
        state = _rms_norm(streams[:, 1].to(hidden_part.dtype), self.output_norm)
        return embed_proj[1](torch.addmm(hidden_part, state, head.state_t))


class _HeadPlan(msgspec.Struct, frozen=True, kw_only=True):
    """The correction head's first layer, split into its draft hidden and state inputs."""

    hidden_weight: torch.Tensor  # [emb, hidden], the head's dtype
    state_t: torch.Tensor  # [width, emb], wide

    @classmethod
    def build(cls, head_weight: torch.Tensor, hidden_size: int) -> "_HeadPlan":
        wide = torch.promote_types(head_weight.dtype, torch.float32)
        return cls(
            hidden_weight=head_weight[:, :hidden_size].contiguous(),
            state_t=head_weight[:, hidden_size:].T.to(wide).contiguous(),
        )

    def hidden_part(self, hidden: torch.Tensor, wide: torch.dtype) -> torch.Tensor:
        """[batch, slots, emb] in ``wide``: the draft hidden's share of the layer."""
        weight = self.hidden_weight
        if hidden.is_cuda and hidden.dtype == weight.dtype == torch.bfloat16:
            # BF16 products are exact in FP32, so the tensor cores change only the
            # order of the FP32 sums.
            flat = torch.mm(
                hidden.reshape(-1, hidden.shape[-1]), weight.t(), out_dtype=wide
            )
            return flat.view(*hidden.shape[:-1], -1)
        return F.linear(hidden.to(wide), weight.to(wide))


class _BlockPlan(msgspec.Struct, frozen=True, kw_only=True):
    """One block's weights as the rollout multiplies them, input-major.

    A leading [slots] axis holds a slot's rotation.
    """

    # [slots, width, 3 * width]: the query columns, then each head's key columns
    # and its value columns.
    query_key_value_t: torch.Tensor
    self_out_t: torch.Tensor  # [width, width]
    cross_query_t: torch.Tensor  # [slots, width, width]
    cross_out_t: torch.Tensor  # [width, width]
    gate_up_t: torch.Tensor  # [width, 8 * width]
    down_t: torch.Tensor  # [4 * width, width]


class _RolloutPlan(msgspec.Struct, frozen=True, kw_only=True):
    """A corrector's weights rearranged so a rollout step is few kernel launches.

    A slot's rotation and the attention scale move into the query and key rows,
    and every weight is stored input-major.
    """

    wide: torch.dtype  # what the output head runs in, and the plan is derived in
    width: int
    # [window, head_dim / 2], wide: the rotation of each window row, oldest first,
    # pairing dimension d with d + head_dim / 2.
    context_cos: torch.Tensor
    context_sin: torch.Tensor
    blocks: tuple[_BlockPlan, ...]

    @classmethod
    def build(cls, corrector: "TransformerCorrector", num_slots: int) -> "_RolloutPlan":
        token_weight = corrector.input_token.weight
        dtype = token_weight.dtype
        wide = torch.promote_types(dtype, torch.float32)
        width, head_dim = token_weight.shape[0], corrector.head_dim
        heads = width // head_dim
        positions = torch.arange(1, num_slots + 1, device=token_weight.device)
        cos, sin = _rope_tables(positions, head_dim, wide)
        offsets = torch.arange(-corrector.context_window, 0, device=token_weight.device)
        context_cos, context_sin = _rope_tables(offsets, head_dim, wide)

        def rotated(weight):
            # [slots, width, in]: each head's block of output rows, rotated per slot.
            rows = weight.unflatten(0, (heads, head_dim)).transpose(1, 2)
            rows = _rotate(rows[None], cos[:, None, None, :], sin[:, None, None, :])
            return rows.transpose(2, 3).flatten(1, 2)

        def input_major(weight):
            return weight.mT.to(dtype).contiguous()

        blocks = []
        for block in corrector.blocks:
            query, key, value = block.self_qkv.weight.to(wide).chunk(3, dim=0)
            scale = head_dim**-0.5
            blocks.append(
                _BlockPlan(
                    query_key_value_t=input_major(
                        torch.cat(
                            (
                                rotated(query) * scale,
                                torch.stack(
                                    (
                                        rotated(key).unflatten(1, (heads, head_dim)),
                                        value.unflatten(0, (heads, head_dim)).expand(
                                            num_slots, -1, -1, -1
                                        ),
                                    ),
                                    dim=2,
                                ).flatten(1, 3),
                            ),
                            dim=1,
                        )
                    ),
                    self_out_t=input_major(block.self_out.weight),
                    cross_query_t=input_major(
                        rotated(block.cross_q.weight.to(wide)) * scale
                    ),
                    cross_out_t=input_major(block.cross_out.weight),
                    gate_up_t=input_major(block.mlp_gate_up.weight),
                    down_t=input_major(block.mlp_down.weight),
                )
            )
        return cls(
            wide=wide,
            width=width,
            context_cos=context_cos[:, : head_dim // 2].contiguous(),
            context_sin=context_sin[:, : head_dim // 2].contiguous(),
            blocks=tuple(blocks),
        )


class CorrectorContext:
    """The last window of projected target keys and values for each request."""

    def __init__(self, corrector: TransformerCorrector, *, pool, req_pool_rows: int):
        window = corrector.context_window
        kv_weight = corrector.blocks[0].cross_kv.weight
        self.ring = DFlashDraftKVRing(
            rows_per_req=window,
            req_pool_rows=req_pool_rows,
            window_left=window - 1,
            dcp_size=1,
            dcp_rank=0,
            pool=pool,
            device=kv_weight.device,
        )
        self.offsets = torch.arange(-window, 0, device=kv_weight.device)
        self.kv = kv_weight.new_zeros(
            (1 + req_pool_rows * window, len(corrector.blocks), kv_weight.shape[0])
        )

    def extend_locs(
        self,
        batch: "ScheduleBatch",
        positions: torch.Tensor,
        extend_lens: torch.Tensor,
    ) -> torch.Tensor:
        self.ring.record_floors(batch.reqs, batch.prefix_lens)
        return self.ring.extend_locs(
            req_pool_indices=batch.req_pool_indices,
            positions=positions,
            extend_lens=extend_lens,
            seq_ends=batch.seq_lens,
        )

    def start_windows(self, reqs) -> None:
        """PD decode: a transferred request arrives without its window, so the
        window starts at the request's first decode position."""
        self.ring.record_floors(reqs, [pre_alloc_fill_len(req) for req in reqs])

    def verify_locs(
        self,
        req_pool_indices: torch.Tensor,
        positions: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> torch.Tensor:
        # SGLANG_DV2_DCTX (dv2 DCTX-FUSE v1, default off): the same locs in one launch (VLOC); None -> the served code.
        if _DV2_DCTX:
            fused = dv2_verify_locs(self.ring, req_pool_indices, positions, commit_lens)
            if fused is not None:
                dv2_dctx_engaged("VLOC")
                return fused
        steps = torch.arange(positions.shape[1], device=positions.device)
        # A block may be longer than the window. Only its last committed window
        # has unique ring addresses and will be visible to the next proposal.
        end = commit_lens[:, None]
        keep = (steps < end) & (steps >= end - self.ring.span)
        locs = self.ring.locs(req_pool_indices[:, None], positions)
        return torch.where(keep, locs, 0).flatten()

    def write(self, locs: torch.Tensor, context_kv: torch.Tensor) -> None:
        self.kv[locs] = context_kv

    def gather(
        self,
        req_pool_indices: torch.Tensor,
        anchor_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = anchor_positions[:, None] + self.offsets
        valid = positions >= self.ring.min_pos[req_pool_indices, None]
        locs = self.ring.locs(req_pool_indices[:, None], positions)
        context = self.kv[locs].masked_fill_(~valid[:, :, None, None], 0)
        return context, valid

    def window(
        self,
        req_pool_indices: torch.Tensor,
        anchor_positions: torch.Tensor,
    ) -> CorrectorWindow:
        """``gather``'s windows, left in the ring for the attention kernel to read."""
        # CorrectorWindow's row formula is the ring's locs for this layout.
        ring = self.ring
        assert ring.dcp_size == 1 and not ring.rebased
        assert ring.rows_per_req == self.offsets.numel()
        return CorrectorWindow(
            kv=self.kv,
            req_pool_indices=req_pool_indices,
            anchor_positions=anchor_positions,
            min_pos=ring.min_pos,
            sink_rows=ring.sink_rows,
        )


class CorrectorDraftSampler:
    """Corrector rollout over a draft block: eager, or captured in the draft graph."""

    def __init__(
        self,
        *,
        corrector: TransformerCorrector,
        context: CorrectorContext,
        embedding: Callable,
        lm_head: nn.Module,
        embed_proj: nn.Sequential,
        tp_group,
        vocab_size: int,
        block_size: int,
        num_unary_slots: int,
        candidate_pool_size: int,
        sampling_enabled: bool,
        max_bs: int,
    ):
        self.corrector = corrector
        self.context = context
        self.token_inputs = corrector.token_table(embedding, vocab_size)
        self.lm_head = lm_head
        self.embed_proj = embed_proj
        self.tp_group = tp_group
        if _RSR16:  # dv2 RSR16: the group the row-split D1X rollout gathers over (built in the draft TP scope)
            corrector._dv2_rsr16_group = tp_group
            _dv2_rsr16w_mmx_build(corrector, tp_group, block_size - 1, candidate_pool_size if sampling_enabled else 0,
                                  lm_head.weight.device)  # dv2 RSR16W MMX v0.1 (collective; word off: returns at once)
            _dv2_rsr16w_tag_build(corrector, tp_group, block_size - 1, candidate_pool_size if sampling_enabled else 0,
                                  lm_head.weight.device)  # dv2 RSR16W TAG v0.1 (collective; word off: returns at once)
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.num_unary_slots = num_unary_slots
        self.candidate_pool_size = candidate_pool_size
        self.sampling_enabled = sampling_enabled
        self.max_bs = max_bs
        device, slots = lm_head.weight.device, block_size - 1
        # Read by the worker after a replay; the address is baked into the graph.
        self.out = torch.empty((max_bs * slots,), dtype=torch.int64, device=device)
        # The sampled draw's inputs, staged before a replay, and its outputs.
        pool = candidate_pool_size if sampling_enabled else 0
        self.temperatures = torch.ones((max_bs,), dtype=torch.float32, device=device)
        self.greedy_mask = torch.ones((max_bs,), dtype=torch.bool, device=device)
        self.noise = torch.empty((max_bs, pool), dtype=torch.float32, device=device)
        self._dv2_candout = _dv2_candout.build(  # dv2 CANDOUT v0.1 (None: word off or declined; the served buffer below)
            max_bs=max_bs, slots=slots, pool=pool, device=device, tglue=_TGLUE, sampling_enabled=sampling_enabled,
            num_unary_slots=num_unary_slots,
        )
        self.candidate_out = (
            self._dv2_candout.view
            if self._dv2_candout is not None
            else torch.empty((max_bs, slots, pool), dtype=torch.int64, device=device)
        )
        self.q_out = torch.empty(
            (max_bs, slots, pool), dtype=torch.float32, device=device
        )
        # Token-major rows of each block's positions after its anchor, for up to
        # max_bs requests: one vectorized gather makes them contiguous.
        self.slot_rows = (
            torch.arange(max_bs, device=device)[:, None] * block_size
            + torch.arange(1, block_size, device=device)
        ).flatten()

    def stage_sampling_params(self, *, bs: int, sampling_info) -> None:
        if not self.sampling_enabled:
            return
        if self._dv2_candout is not None and self._dv2_candout.ref is not None:
            _dv2_candout.check(self._dv2_candout, bs)  # dv2 CANDOUT CHECK (smoke only): the previous step's view vs ref
        if _DV2_STAGE_FUSE and _dv2_stage_fuse.stage(self.temperatures, self.greedy_mask, bs, sampling_info):
            return  # dv2 STAGE-FUSE: the same rows [:bs] in one kernel (else the stock path below)
        temperatures, greedy_mask = _sampling_params(
            bs=bs, sampling_info=sampling_info, device=self.out.device
        )
        self.temperatures[:bs].copy_(temperatures)
        self.greedy_mask[:bs].copy_(greedy_mask)

    def eager_sampling(self, *, bs: int, sampling_info) -> Optional[CorrectorSampling]:
        """The sampling state of a block that runs outside the draft graph."""
        if not self.sampling_enabled:
            return None
        device = self.out.device
        temperatures, greedy_mask = _sampling_params(
            bs=bs, sampling_info=sampling_info, device=device
        )
        return CorrectorSampling(
            temperatures=temperatures,
            greedy_mask=greedy_mask,
            noise=torch.empty(
                (bs, self.candidate_pool_size), dtype=torch.float32, device=device
            ),
        )

    def propose(
        self,
        *,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        req_pool_indices: torch.Tensor,
        positions: torch.Tensor,
        in_cuda_graph: bool,
        sampling: Optional[CorrectorSampling] = None,
        dv2_tglue: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """[batch, block_size - 1] proposals for a draft block given token-major.
        dv2_tglue (TGLUE, capture_hook only): outputs at the sampler's out / q_out / candidate_out addresses where the path allows.

        With ``sampling``, also each slot's candidates and their q, both
        [batch, block_size - 1, K], for the accept.
        """
        bs = hidden_states.shape[0] // self.block_size
        hidden = self._slot_hidden(hidden_states, bs)
        # A block's first position is its anchor's.
        anchor_positions = positions.view(bs, self.block_size)[:, 0]
        context_kv = context_mask = context_window = None
        if _fused_attention(hidden_states, self.corrector.head_dim):
            context_window = self.context.window(
                req_pool_indices, anchor_positions if _ANCSTRIDE else anchor_positions.contiguous()  # dv2 ANCSTRIDE v0.1
            )
        else:
            context_kv, context_mask = self.context.gather(
                req_pool_indices, anchor_positions
            )
        unary_picks, unary_scores, candidate_ids = _dv2_candout.call_with_dest(  # dv2 CANDOUT: DEST only during this call
            self._dv2_candout if dv2_tglue else None,
            corrector_unary_scores,
            hidden,
            self.lm_head,
            tp_group=self.tp_group,
            vocab_size=self.vocab_size,
            num_unary_slots=self.num_unary_slots,
            candidate_pool_size=self.candidate_pool_size,
            in_cuda_graph=in_cuda_graph,
            **({"after_head": (lambda: self.corrector.dv2_roll_warm_fork(bs, self.token_inputs, self.embed_proj))}
               if _ROLL_WARM else
               {"after_head": (lambda: self.corrector._dv2_prepfork_fork(  # dv2 PREPFORK v0.1: the rollout preps fork after the LM head
                   hidden=hidden, bs=bs, sampling=sampling, context_window=context_window,
                   pool=min(self.candidate_pool_size, self.vocab_size), vocab_size=self.vocab_size,
                   num_unary_slots=self.num_unary_slots, embed_proj=self.embed_proj))}
               if _dv2_prepfork.ENABLED else {}),  # dv2 ROLLWARM v0.1: the warm launch forks after the LM head
        )
        if candidate_ids is None:
            sampling = None
        if dv2_tglue:
            self.corrector._dv2_tglue_dest = (self.out.view(self.max_bs, self.block_size - 1), self.q_out)
        try:
            tokens, q_rows = self._dv2_corrector_propose(
                hidden, input_ids, bs, context_kv, context_mask, unary_picks, unary_scores, candidate_ids, sampling, context_window
            )
        finally:
            if dv2_tglue:
                self.corrector.__dict__.pop("_dv2_tglue_dest", None)
            if _dv2_prepfork.ENABLED:  # dv2 PREPFORK v0.1: join a fork the corrector did not take
                self.corrector._dv2_prepfork_drop()
        if _ROLL_WARM:  # dv2 ROLLWARM v0.1: join the warm launch (also when the corrector took a non-D1X path)
            self.corrector.dv2_roll_warm_join()
        if q_rows is None:
            return tokens, None, None
        num_unary_slots, pool = unary_picks.shape[1], q_rows.shape[-1]
        if dv2_tglue and num_unary_slots == 0:  # dv2 TGLUE: candidates written once into candidate_out; q needs no cat
            cand = self.candidate_out[:bs]
            if tuple(cand.shape) == (bs, q_rows.shape[1], pool):
                if self._dv2_candout is not None:  # dv2 CANDOUT: base[:bs] holds the ids (direct) or takes one [bs, pool] copy
                    cand = _dv2_candout.finish(self._dv2_candout, candidate_ids, bs)
                else:
                    cand.copy_(candidate_ids[:, None, :].expand(-1, q_rows.shape[1], -1))
                TGLUE_STATS["cand"] += 1
                return tokens, cand, q_rows
        return self._dv2_join_rows(tokens, bs, unary_picks, candidate_ids, q_rows)

    def _dv2_corrector_propose(self, hidden, input_ids, bs, context_kv, context_mask, unary_picks, unary_scores, candidate_ids, sampling,
                               context_window):
        """The rollout call (served v2 text, moved here unchanged so TGLUE can bracket it)."""
        return self.corrector.propose(
            hidden=hidden,
            anchors=input_ids.view(bs, self.block_size)[:, 0],
            context_kv=context_kv,
            context_mask=context_mask,
            token_inputs=self.token_inputs,
            embed_proj=self.embed_proj,
            unary_picks=unary_picks,
            unary_scores=unary_scores,
            candidate_ids=candidate_ids,
            sampling=sampling,
            context_window=context_window,
        )

    def _dv2_join_rows(self, tokens, bs, unary_picks, candidate_ids, q_rows):
        """The served v2 row join (unchanged text)."""
        num_unary_slots, pool = unary_picks.shape[1], q_rows.shape[-1]
        # An uncorrected slot is a point mass on a pick that may sit outside the
        # pool: its row repeats the pick, with q = 1 on every copy.
        candidates = torch.cat(
            (
                unary_picks[:, :, None].expand(-1, -1, pool),
                candidate_ids[:, None, :].expand(-1, q_rows.shape[1], -1),
            ),
            dim=1,
        )
        q_rows = torch.cat(
            (q_rows.new_ones((bs, num_unary_slots, pool)), q_rows), dim=1
        )
        return tokens, candidates, q_rows

    def _slot_hidden(self, hidden_states: torch.Tensor, bs: int) -> torch.Tensor:
        """[batch, block_size - 1, hidden], contiguous: a block's draft hidden states
        after its anchor, copied once for the head and the corrector."""
        rows = bs * (self.block_size - 1)
        if rows <= self.slot_rows.numel():
            return hidden_states[self.slot_rows[:rows]].view(
                bs, self.block_size - 1, -1
            )
        return hidden_states.view(bs, self.block_size, -1)[:, 1:].contiguous()

    def capture_hook(self, runner, out, forward_batch, num_tokens) -> None:
        """Draft graph tail hook. The request slots and positions it reads are the
        graph's own input buffers, so a replay stages only the sampling parameters."""
        global _EAGERN_PENDING
        bs = out.hidden_states.shape[0] // self.block_size
        sampling = None
        if self.sampling_enabled:
            sampling = CorrectorSampling(
                temperatures=self.temperatures[:bs],
                greedy_mask=self.greedy_mask[:bs],
                noise=self.noise[:bs],
            )
        defer = False
        if _EAGERN and sampling is not None and torch.cuda.is_current_stream_capturing():  # dv2 EAGERN: only a real capture defers
            bname = type(getattr(runner, "backend", None)).__name__
            if bname in _EAGERN_BACKENDS and callable(getattr(runner, "_capture_graph_size", None)):
                defer = True
            elif ("backend", bname) not in _EAGERN_SHOWN:
                _EAGERN_SHOWN.add(("backend", bname))
                print("DV2_DRAFT_EAGERN DECLINED reason=backend %s" % bname, flush=True)
        if defer:
            _EAGERN_PENDING = []
        try:
            tokens, candidates, q_rows = self.propose(
                hidden_states=out.hidden_states,
                input_ids=forward_batch.input_ids,
                req_pool_indices=forward_batch.req_pool_indices,
                positions=forward_batch.positions,
                in_cuda_graph=True,
                sampling=sampling,
                dv2_tglue=_TGLUE,
            )
        finally:
            pend, _EAGERN_PENDING = _EAGERN_PENDING, None
        if defer:
            self._dv2_eagern_register(runner, bs, num_tokens, pend)
        flat = tokens.reshape(-1)
        if _TGLUE and _dv2_same(self.out[: flat.numel()], flat):
            TGLUE_STATS["skip_out"] += 1
        else:
            self.out[: tokens.numel()].copy_(flat)
            TGLUE_STATS["copies"] += 1
        if q_rows is not None:
            if _TGLUE and _dv2_same(self.candidate_out[:bs], candidates):
                TGLUE_STATS["skip_cand"] += 1
            else:
                if self._dv2_candout is not None:  # dv2 CANDOUT: the stride-0 view takes slot 0 into base (U = 0)
                    _dv2_candout.fallback(self._dv2_candout, candidates, bs)
                else:
                    self.candidate_out[:bs].copy_(candidates)
                TGLUE_STATS["copies"] += 1
            if _TGLUE and _dv2_same(self.q_out[:bs], q_rows):
                TGLUE_STATS["skip_q"] += 1
            else:
                self.q_out[:bs].copy_(q_rows)
                TGLUE_STATS["copies"] += 1
        if _TGLUE:
            key = ("tglue", bs)
            if key not in _EAGERN_SHOWN and self._dv2_rank0():
                _EAGERN_SHOWN.add(key)
                print("DV2_DRAFT_TGLUE %s bs=%d stats %s" % ("ENGAGED" if (TGLUE_STATS["skip_q"] or TGLUE_STATS["skip_out"]) else "DECLINED",
                                                              bs, dict(TGLUE_STATS)), flush=True)

    def _dv2_rank0(self) -> bool:
        g = self.tp_group
        return g is None or int(getattr(g, "rank_in_group", 0)) == 0

    def _dv2_eagern_register(self, runner, bs: int, num_tokens: int, pend) -> None:
        """dv2 EAGERN: record this capture's deferred draws under its graph size and wrap the runner's backend.replay once."""
        EAGERN_STATS["captures"] += 1
        size = int(runner._capture_graph_size(bs=bs, num_tokens=num_tokens))
        draws = self.__dict__.setdefault("_dv2_eagern_draws", {})
        key = (id(runner), size)
        if any(t is None for t in pend):
            if any(t is not None for t in pend):
                raise RuntimeError("DV2_DRAFT_EAGERN: one capture mixed deferred and in-graph draws (bs %d)" % bs)
            EAGERN_STATS["declined"] += 1
            draws[key] = ()
            if ("ingraph", size) not in _EAGERN_SHOWN and self._dv2_rank0():
                _EAGERN_SHOWN.add(("ingraph", size))
                print("DV2_DRAFT_EAGERN DECLINED bs=%d reason=ingraph_draw (%d in-graph draws kept)" % (size, len(pend)), flush=True)
            return
        sig = tuple((t.data_ptr(), t.numel(), t.dtype) for t in pend)
        old = draws.get(key)
        if old is not None and tuple((t.data_ptr(), t.numel(), t.dtype) for t in old) != sig:
            raise RuntimeError("DV2_DRAFT_EAGERN: two captures of graph size %d defer different draws" % size)
        draws[key] = tuple(pend)
        EAGERN_STATS["deferred"] += len(pend)
        backend = runner.backend
        if not backend.__dict__.get("_dv2_eagern_wrapped", False):
            orig = backend.replay
            rid = id(runner)

            def replay(shape_key, *args, **kwargs):
                d = draws.get((rid, getattr(shape_key, "size", None)), ())
                for t in d:
                    t.exponential_()
                EAGERN_STATS["replays"] += 1
                EAGERN_STATS["draws"] += len(d)
                return orig(shape_key, *args, **kwargs)

            backend.replay = replay
            backend._dv2_eagern_wrapped = True
        if ("eng", size) not in _EAGERN_SHOWN and self._dv2_rank0():
            _EAGERN_SHOWN.add(("eng", size))
            print("DV2_DRAFT_EAGERN ENGAGED bs=%d draws=%d numel=%s" % (size, len(pend), [int(t.numel()) for t in pend]), flush=True)
