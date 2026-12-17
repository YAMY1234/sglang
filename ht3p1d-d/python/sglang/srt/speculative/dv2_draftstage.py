"""dv2 DRAFT-STAGE form B2 (word SGLANG_DV2_DRAFTSTAGE=2, default off). dv2 DV2R129.17, 12-01 PST, Claude Code.

VR200 internal. RIG ONLY. One Triton launch at the DFlash v2 draft graph's load_batch writes what today takes 5-11 eager
launches: the draft block's input embeddings (row gather from the replicated full-vocab table, times the noise scale with torch's
rounding: fp32 product, RNE to the table dtype), the GPU copy slots of fill_from (input_ids, positions, out_cache_loc,
req_pool_indices, seq_lens) with each padded tail by the slot's own policy (FOREACH_COPY none, ZERO, FILL_SENTINEL), the
mrope_positions padded tail (ZERO), num_token_non_padded (the worker's bs * block count) and, on a gathered-buffer runner, the
global_num_tokens slots (padded token count). It replaces: the worker's F.embedding + scale multiply + torch.full, fill_from
phase 1 resets of the covered slots, the phase 2 grouped copy (when no other GPU copy slot is enabled), the phase 3 post_fill
copies of the covered slots, and load_batch's input_embeds DtoD copy. CPU slots (seq_lens_cpu) and any slot B2 does not cover
stay with fill_from.

Placement (DESIGN_DRAFTSTAGE_B2_1201.md): B2 runs where fill_from runs today (inside the draft runner's load_batch, after
_join_aux), so it opens no new aliasing window on the process-wide input-buffer pool, and the worker's private tensors
(block_ids, positions, ring locs) are unchanged.

Hooks (instance attributes on the draft DecodeCudaGraphRunner only; no edit to the runner file):
- buffer_registry.fill_from: consumes forward_batch._dv2_ds2 (a Spec), runs the kernel, calls the original fill_from with the
  covered slots added to skip_slots. A batch it cannot take (missing / non-contiguous / wrongly sized source, global token
  count set) is materialized the old way and goes through the original path unchanged.
- can_run_graph: when it returns False for a batch carrying a Spec, the Spec is materialized (embeds + count tensor) so the
  eager draft forward sees today's inputs.
- load_batch: if a Spec survives load_batch (fill_from did not run, e.g. a pre-planned batch), it is materialized and the
  embeds copied into the static buffer as today (counted as 'late').
Boot lines: 'SGLANG_DV2_DRAFTSTAGE ENGAGED form B2 ...' or 'SGLANG_DV2_DRAFTSTAGE DECLINED <why>'.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

WORD = "SGLANG_DV2_DRAFTSTAGE"
VERSION = "b2-v1"
COPY_SLOTS = ("input_ids", "positions", "out_cache_loc", "req_pool_indices", "seq_lens")
# expected registry policy per covered copy slot (cuda_graph_buffer_registry.build_decode_registry)
_POLICY = {
    "input_ids": "foreach_copy",
    "positions": "zero",
    "out_cache_loc": "zero",
    "req_pool_indices": "zero",
    "seq_lens": "fill_sentinel",
}
_AXIS = {"input_ids": "tokens", "positions": "tokens", "out_cache_loc": "tokens", "req_pool_indices": "bs", "seq_lens": "bs"}
_GNT = ("global_num_tokens_gpu", "global_num_tokens_for_logprob_gpu")


def requested() -> bool:
    return os.environ.get(WORD, "0") == "2"


@triton.jit
def _seg(src, dst, raw_n, pad_n, fill, MODE: tl.constexpr, BLOCK: tl.constexpr, NO_TAIL: tl.constexpr):
    # head [0, raw_n) copied with torch copy_ semantics (cast to dst dtype); tail [raw_n, pad_n) by policy:
    # MODE 0 = FOREACH_COPY (tail untouched), 1 = ZERO, 2 = FILL_SENTINEL(fill)
    for i0 in range(0, raw_n, BLOCK):
        offs = i0 + tl.arange(0, BLOCK)
        m = offs < raw_n
        v = tl.load(src + offs, mask=m)
        tl.store(dst + offs, v.to(dst.dtype.element_ty), mask=m)
    if MODE != 0:
        if not NO_TAIL:
            for i0 in range(raw_n, pad_n, BLOCK):
                offs = i0 + tl.arange(0, BLOCK)
                m = offs < pad_n
                if MODE == 1:
                    val = tl.zeros([BLOCK], dtype=tl.int64)
                else:
                    val = tl.zeros([BLOCK], dtype=tl.int64) + fill
                tl.store(dst + offs, val.to(dst.dtype.element_ty), mask=m)


@triton.jit(
    do_not_specialize=[
        "n_rows", "raw_bs", "pad_bs", "raw_tok", "pad_tok", "fill_seq", "ntnp_value", "gnt_value", "gnt_numel",
        "mrope_stride", "scale",
    ]
)
def _ds2_kernel(
    ids_src, pos_src, loc_src, rpi_src, sl_src,
    ids_dst, pos_dst, loc_dst, rpi_dst, sl_dst,
    mrope_dst, ntnp_dst, gnt_dst, gntl_dst,
    table, emb_dst,
    n_rows, raw_bs, pad_bs, raw_tok, pad_tok,
    fill_seq, ntnp_value, gnt_value, gnt_numel, mrope_stride,
    scale,
    H: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK: tl.constexpr,
    HAS_SCALE: tl.constexpr, HAS_MROPE: tl.constexpr, HAS_NTNP: tl.constexpr, HAS_GNT: tl.constexpr,
    PLANT: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < n_rows:
        tok = tl.load(ids_src + pid).to(tl.int64)
        src = table + tok * H
        dst = emb_dst + pid.to(tl.int64) * H
        for h0 in tl.static_range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            m = offs < H
            x = tl.load(src + offs, mask=m)
            if HAS_SCALE:
                if PLANT == 2:
                    # must-fail plant: scale rounded to bf16 and the product taken in bf16
                    y = (x * scale.to(tl.bfloat16)).to(emb_dst.dtype.element_ty)
                else:
                    y = (x.to(tl.float32) * scale).to(emb_dst.dtype.element_ty)
            else:
                y = x
            tl.store(dst + offs, y, mask=m)
    else:
        _seg(ids_src, ids_dst, raw_tok, pad_tok, 0, 0, BLOCK, PLANT == 1)
        _seg(pos_src, pos_dst, raw_tok, pad_tok, 0, 1, BLOCK, PLANT == 1)
        _seg(loc_src, loc_dst, raw_tok, pad_tok, 0, 1, BLOCK, PLANT == 1)
        _seg(rpi_src, rpi_dst, raw_bs, pad_bs, 0, 1, BLOCK, PLANT == 1)
        _seg(sl_src, sl_dst, raw_bs, pad_bs, fill_seq, 2, BLOCK, PLANT == 1)
        if HAS_MROPE:
            if PLANT != 1:
                if PLANT != 3:
                    for r in tl.static_range(3):
                        for i0 in range(raw_tok, pad_tok, BLOCK):
                            offs = i0 + tl.arange(0, BLOCK)
                            m = offs < pad_tok
                            z = tl.zeros([BLOCK], dtype=tl.int64)
                            tl.store(mrope_dst + r * mrope_stride + offs, z.to(mrope_dst.dtype.element_ty), mask=m)
        if HAS_NTNP:
            tl.store(ntnp_dst, ntnp_value.to(ntnp_dst.dtype.element_ty))
        if HAS_GNT:
            for i in range(0, gnt_numel):
                tl.store(gnt_dst + i, gnt_value.to(gnt_dst.dtype.element_ty))
                tl.store(gntl_dst + i, gnt_value.to(gntl_dst.dtype.element_ty))


class Spec:
    """What the worker would have materialized eagerly; B2 writes it into the static slots instead."""

    __slots__ = ("block_ids", "table", "scale", "ntnp")

    def __init__(self, block_ids, table, scale, ntnp):
        self.block_ids = block_ids  # [bs, B] int64, the worker's private buffer view
        self.table = table  # replicated full-vocab table, or None (the worker then passed input_embeds itself)
        self.scale = scale  # python float
        self.ntnp = ntnp  # int (bs * B) or None (num_token_non_padded disabled)

    def materialize(self, fb) -> None:
        """Today's eager tensors, bit for bit (worker _draft_block_embeds + torch.full)."""
        if self.table is not None and fb.input_embeds is None:
            x = torch.nn.functional.embedding(self.block_ids, self.table)
            if self.scale != 1.0:
                x = x * self.scale
            fb.input_embeds = x.view(-1, x.shape[-1])
        if self.ntnp is not None and fb.num_token_non_padded is None:
            fb.num_token_non_padded = torch.full((), self.ntnp, dtype=torch.int32, device=self.block_ids.device)


def _pol(slot) -> str:
    p = slot.padding_policy
    return getattr(p, "value", str(p))


class DS2Stage:
    """B2 on one draft decode graph runner (or any object with buffer_registry, buffers.input_embeds,
    require_gathered_buffer). Raises ValueError with the decline reason when the runner does not fit."""

    def __init__(self, runner, *, block_h: int = 1024, block: int = 256):
        reg = runner.buffer_registry
        self.reg = reg
        self._orig_fill = reg.fill_from  # bound method (or an earlier wrapper)
        slots = []
        for n in COPY_SLOTS:
            if not reg.has_slot(n):
                raise ValueError(f"slot {n} not enabled")
            s = reg.get_slot(n)
            b = s.buffer
            if b is None or b.device.type != "cuda" or not s.copy_from_fb or s.source_fn is not None or s.slice_fn is not None:
                raise ValueError(f"slot {n} not a plain GPU copy slot")
            if s.post_fill is not None or _pol(s) != _POLICY[n] or s.axis != _AXIS[n] or b.dim() != 1 or not b.is_contiguous():
                raise ValueError(f"slot {n} layout/policy {_pol(s)}/{s.axis}/{tuple(b.shape)} not the expected one")
            slots.append(s)
        self.bufs = tuple(s.buffer for s in slots)
        self.fill_seq = int(slots[4].pad_value)
        covered = set(COPY_SLOTS)
        self.mrope = None
        if reg.has_slot("mrope_positions"):
            s = reg.get_slot("mrope_positions")
            b = s.buffer
            if (b is not None and b.device.type == "cuda" and _pol(s) == "zero" and b.dim() == 2 and b.shape[0] == 3
                    and b.is_contiguous() and s.post_fill is None):
                self.mrope = b
                covered.add("mrope_positions")
            # else: left to fill_from (phase 1 resets it; costs its launch when padded)
        self.ntnp = None
        if reg.has_slot("num_token_non_padded"):
            s = reg.get_slot("num_token_non_padded")
            if s.buffer is not None and s.buffer.device.type == "cuda" and s.buffer.numel() == 1:
                self.ntnp = s.buffer
                covered.add("num_token_non_padded")
        self.gnt = None
        self.gnt_on = bool(getattr(runner, "require_gathered_buffer", False))
        if all(reg.has_slot(n) for n in _GNT):
            g0, g1 = (reg.get_slot(n).buffer for n in _GNT)
            if (g0 is not None and g1 is not None and g0.device.type == "cuda" and g0.numel() == g1.numel()
                    and g0.is_contiguous() and g1.is_contiguous()):
                self.gnt = (g0, g1)
                covered.update(_GNT)
        self.skip = frozenset(covered)
        self.residual = sorted(
            s.name for s in reg._slots.values()
            if s.enabled and s.buffer is not None and s.buffer.device.type == "cuda" and s.name not in covered
        )
        emb = getattr(runner.buffers, "input_embeds", None)
        self.emb = emb if (emb is not None and emb.dim() == 2 and emb.is_contiguous()) else None
        self.block_h = block_h
        self.block = block
        self.plant = 0  # unit only: 1 no padded tails, 2 bf16 scale, 3 no mrope tail
        self.table = None  # set by engage(): the worker's replicated full-vocab table when B2 gathers the embeds
        self.stats = {"b2": 0, "fallback": 0, "eager": 0, "late": 0}
        self._dummy_i32 = torch.zeros(1, dtype=torch.int32, device=self.bufs[0].device)
        self._last_fallback = ""

    # ---- per call ----------------------------------------------------------------------------------------------
    def _take(self, fb, spec, raw_bs, padded_bs, raw_tok, padded_tok) -> bool:
        srcs = (fb.input_ids, fb.positions, fb.out_cache_loc, fb.req_pool_indices, fb.seq_lens)
        want = (raw_tok, raw_tok, raw_tok, raw_bs, raw_bs)
        for t, n, b in zip(srcs, want, self.bufs):
            if t is None or t.dim() != 1 or t.numel() != n or not t.is_contiguous() or t.device != b.device or n > b.numel():
                self._last_fallback = "source"
                return False
        if padded_tok > self.bufs[0].numel() or padded_bs > self.bufs[3].numel():
            self._last_fallback = "padded size"
            return False
        if self.mrope is None and getattr(fb, "mrope_positions", None) is not None:
            pass  # not covered: fill_from copies it
        elif self.mrope is not None and getattr(fb, "mrope_positions", None) is not None:
            self._last_fallback = "mrope source"
            return False
        if self.ntnp is not None and (getattr(fb, "global_num_token_non_padded", None) is not None or spec.ntnp is None):
            self._last_fallback = "global count"
            return False
        table = spec.table
        emb = self.emb
        if table is not None:
            if (emb is None or fb.input_embeds is not None or table.dtype != emb.dtype or table.dim() != 2
                    or table.shape[1] != emb.shape[1] or not table.is_contiguous() or raw_tok > emb.shape[0]
                    or spec.block_ids.numel() != raw_tok):
                self._last_fallback = "embeds"
                return False
            n_rows = raw_tok
            H = table.shape[1]
        else:
            n_rows = 0
            table = emb if emb is not None else self._dummy_i32
            emb = table
            H = 1
        mro = self.mrope if self.mrope is not None else self._dummy_i32
        ntnp = self.ntnp if self.ntnp is not None else self._dummy_i32
        g0, g1 = self.gnt if (self.gnt is not None and self.gnt_on) else (self._dummy_i32, self._dummy_i32)
        b = self.bufs
        _ds2_kernel[(n_rows + 1,)](
            srcs[0], srcs[1], srcs[2], srcs[3], srcs[4],
            b[0], b[1], b[2], b[3], b[4],
            mro, ntnp, g0, g1,
            table, emb,
            n_rows, raw_bs, padded_bs, raw_tok, padded_tok,
            self.fill_seq, spec.ntnp if spec.ntnp is not None else 0, padded_tok, g0.numel(),
            mro.shape[-1] if self.mrope is not None else 0,
            float(spec.scale),
            H=H, BLOCK_H=min(self.block_h, triton.next_power_of_2(H)), BLOCK=self.block,
            HAS_SCALE=(spec.table is not None and spec.scale != 1.0), HAS_MROPE=self.mrope is not None,
            HAS_NTNP=self.ntnp is not None, HAS_GNT=(self.gnt is not None and self.gnt_on),
            PLANT=self.plant,
        )
        return True

    def fill_from(self, forward_batch, *, raw_bs, padded_bs, raw_num_tokens, padded_num_tokens,
                  pp_proxy_tensors=None, skip_slots=frozenset()):
        spec = getattr(forward_batch, "_dv2_ds2", None)
        if spec is None:
            return self._orig_fill(forward_batch, raw_bs=raw_bs, padded_bs=padded_bs, raw_num_tokens=raw_num_tokens,
                                   padded_num_tokens=padded_num_tokens, pp_proxy_tensors=pp_proxy_tensors,
                                   skip_slots=skip_slots)
        forward_batch._dv2_ds2 = None
        if self._take(forward_batch, spec, raw_bs, padded_bs, raw_num_tokens, padded_num_tokens):
            self.stats["b2"] += 1
            return self._orig_fill(forward_batch, raw_bs=raw_bs, padded_bs=padded_bs, raw_num_tokens=raw_num_tokens,
                                   padded_num_tokens=padded_num_tokens, pp_proxy_tensors=pp_proxy_tensors,
                                   skip_slots=skip_slots | self.skip)
        self.stats["fallback"] += 1
        if self.stats["fallback"] <= 3:
            logger.warning("SGLANG_DV2_DRAFTSTAGE B2 fallback (%s) at raw_bs %d", self._last_fallback, raw_bs)
        spec.materialize(forward_batch)
        return self._orig_fill(forward_batch, raw_bs=raw_bs, padded_bs=padded_bs, raw_num_tokens=raw_num_tokens,
                               padded_num_tokens=padded_num_tokens, pp_proxy_tensors=pp_proxy_tensors,
                               skip_slots=skip_slots)


def _install(runner, ds: DS2Stage) -> None:
    ds.reg.fill_from = ds.fill_from
    orig_can = runner.can_run_graph
    orig_lb = runner.load_batch

    def can_run_graph(forward_batch):
        ok = orig_can(forward_batch)
        if not ok:
            spec = getattr(forward_batch, "_dv2_ds2", None)
            if spec is not None:
                forward_batch._dv2_ds2 = None
                spec.materialize(forward_batch)
                ds.stats["eager"] += 1
        return ok

    def load_batch(forward_batch, pp_proxy_tensors=None):
        out = orig_lb(forward_batch, pp_proxy_tensors)
        spec = getattr(forward_batch, "_dv2_ds2", None)
        if spec is not None:
            forward_batch._dv2_ds2 = None
            spec.materialize(forward_batch)
            if forward_batch.input_embeds is not None and runner.buffers.input_embeds is not None:
                n = forward_batch.input_embeds.shape[0]
                runner.buffers.input_embeds[:n].copy_(forward_batch.input_embeds)
            ds.stats["late"] += 1
            if ds.stats["late"] <= 3:
                logger.warning("SGLANG_DV2_DRAFTSTAGE B2 late materialize (fill_from did not run)")
        return out

    runner.can_run_graph = can_run_graph
    runner.load_batch = load_batch


def _warm(ds: DS2Stage, table: Optional[torch.Tensor], scale: float) -> None:
    """Compile the serving specialization once at engage, on scratch tensors (no live buffer written)."""
    dev = ds.bufs[0].device
    scratch = [torch.zeros(8, dtype=b.dtype, device=dev) for b in ds.bufs]
    srcs = [torch.zeros(8, dtype=torch.int64, device=dev) for _ in ds.bufs]
    emb = torch.zeros(1, table.shape[1], dtype=table.dtype, device=dev) if table is not None else None

    class _NS:
        pass

    saved = (ds.bufs, ds.mrope, ds.ntnp, ds.gnt, ds.emb)
    try:
        ds.bufs = tuple(scratch)
        ds.mrope = torch.zeros(3, 8, dtype=ds.mrope.dtype, device=dev) if ds.mrope is not None else None
        ds.ntnp = torch.zeros(1, dtype=ds.ntnp.dtype, device=dev) if ds.ntnp is not None else None
        ds.gnt = (torch.zeros_like(ds.gnt[0]), torch.zeros_like(ds.gnt[1])) if ds.gnt is not None else None
        ds.emb = emb
        fb = _NS()
        fb.input_ids, fb.positions, fb.out_cache_loc, fb.req_pool_indices, fb.seq_lens = (
            srcs[0][:1], srcs[1][:1], srcs[2][:1], srcs[3][:1], srcs[4][:1])
        fb.mrope_positions = None
        fb.global_num_token_non_padded = None
        fb.input_embeds = None
        spec = Spec(torch.zeros(1, 1, dtype=torch.int64, device=dev), table, scale, 1 if ds.ntnp is not None else None)
        if not ds._take(fb, spec, 1, 2, 1, 2):
            raise ValueError(f"warm-up declined ({ds._last_fallback})")
        torch.cuda.synchronize(dev)
    finally:
        ds.bufs, ds.mrope, ds.ntnp, ds.gnt, ds.emb = saved


def engage(worker) -> Optional[DS2Stage]:
    """Called once by the patched worker at its first draft forward. Returns the stage or None (declined)."""
    if not requested():
        return None
    why = None
    ds = None
    try:
        mr = worker.draft_model_runner
        runner = getattr(mr, "decode_cuda_graph_runner", None)
        if runner is None:
            why = "no draft decode cuda graph runner"
        elif getattr(runner, "ragged_verify_mode", False):
            why = "ragged verify runner"
        elif getattr(runner, "dllm_uses_input_embeds", False) or getattr(runner, "dllm_input_preparation", None) is not None:
            why = "dllm runner"
        elif getattr(runner, "_early_verify_metadata", None) is not None:
            why = "early verify staging on this runner"
        else:
            ds = DS2Stage(runner)
            table = getattr(worker, "_full_embed_gpu", None)
            if table is not None and ds.emb is None:
                table = None
            _warm(ds, table, float(getattr(worker, "_noise_embed_scale", 1.0)))
            _install(runner, ds)
            ds.table = table
    except Exception as e:  # decline loudly, never break serving
        why = f"{type(e).__name__}: {e}"
        ds = None
    rank0 = int(getattr(worker, "_target_tp_rank", 0)) == 0
    if ds is None:
        if rank0:
            logger.warning("SGLANG_DV2_DRAFTSTAGE DECLINED %s (%s)", why, VERSION)
        return None
    if rank0:
        logger.info(
            "SGLANG_DV2_DRAFTSTAGE ENGAGED form B2 %s covers %s residual GPU slots %s embeds %s scale %r gathered %s",
            VERSION, sorted(ds.skip), ds.residual, "full_embed" if ds.table is not None else "worker",
            float(getattr(worker, "_noise_embed_scale", 1.0)), ds.gnt_on,
        )
    return ds


def worker_spec(worker, ds: Optional[DS2Stage], *, block_ids, bs: int, block_size: int, ntnp_enabled: bool):
    """The Spec for this draft block, or None (today's path). table is set only where the worker would gather from the
    replicated full table itself (not the megakernel embed, not a borrowed embedding module)."""
    if ds is None:
        return None
    table = ds.table
    if table is not None:
        embed = worker._megakernel_embed
        if embed is not None and bs in embed.draft_embed_requests:
            table = None
    return Spec(block_ids, table, float(worker._noise_embed_scale), bs * block_size if ntnp_enabled else None)
