# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SGLANG_K31_DSAIDX=1 (wattn L-DSAIDX, default 0; needs K31_IDXK4=1): the decode / target-verify indexer inputs of one DSA layer in
ONE kernel after the indexer wq_b GEMM: vLLM's DsaIndex (vendored k31v .../cutedsl/dsa/index.py, wzhao18/vllm eafa84b50, MXFP4 cache
path) in place of k_norm + idxk4_store (KPREP alt stream) and idxmx.quantize_query. One 256-thread CTA a token: MXFP4 index query
(UE8M0 scale 2^ceil(log2(max(amax, 6 x 2^-126) / 6)) per 32 values, E2M1 RNE satfinite), head weights BF16(gate x 2^-6) (exact), key
LayerNorm (FP32) -> BF16 -> MXFP4 into this rank's index-K page row. griddepcontrol wait + launch_dependents at its start (PDL), so
the logits kernel after it may launch early.

Formats: the query lives in one [T, 32, 128] uint8 buffer as vLLM's fp4_query_views lays it out (E2M1 [T, 32, 64] from its start, the
UE8M0 x4 words [T, 32] at T x 2048 B), handed on as idxmx.Fp4Query(q4, sf, wb) views; weights FP32 [T, 32, 1] (the same values as
wb, written by the same kernel: DsaIndexW32 below, a subclass whose kernel adds that one store). Index-K page = idxk4's
[64 x 64 B E2M1 | 64 x 4 B UE8M0] (the vendored kernel's FP4_ENTRY layout). DCP: a per-forward slot map (row loc // dcp where
loc % dcp == rank, else -1; -1 = not written), made at the lowest DSA layer id of a forward and reused by its other layers.
Numerics vs the served writers (both vLLM's served form, rule 7 default; our kernel-correctness gate applies): the scale rule above vs
amax.clamp_min(1e-4) / 6 with an exponent ceil (equal except blocks with amax < 6e-4 and log2f rounding at exact powers of two), head
weights exact vs bf16(gate x 32^-0.5) x 128^-0.5, key LayerNorm in the kernel's FP32 order.
Proof: 'K31_DSAIDX ENGAGED rank=<r> pid=<p>: rows=.. pitch=.. key_col=.. weight_col=.. compile_s=..' once per compiled shape;
'K31_DSAIDX DECLINE rank=<r> pid=<p>: reason=..' once per reason (the caller then runs the served path); STATS['calls'] per call.
Unit-only plants (argument `plant`, never read from the environment): 1 slots unfiltered (no DCP owner filter), 2 row = loc (no
// dcp), 3 weight column + 1, 4 key column + 8, 5 query scale bytes + 1, 6 query nibbles swapped, 7 weights by the served double
rounding.
"""

from __future__ import annotations

import os
import sys
import time

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("SGLANG_K31_DSAIDX", "0") == "1"
HEADS, DIM, PAGE, ROW_B = 32, 128, 64, 68
FP4_ROW = HEADS * DIM // 2  # E2M1 query bytes a row
CAP = 1024  # rows a call (the indexer's DUAL_STREAM_TOKEN_THRESHOLD)
PAGES_MAX = 2**31 - 1  # index-K pages the compiled instance is declared for (an upper bound of any pool)
STATS = {"calls": 0, "declines": 0, "slot_maps": 0}
_SAID: set = set()
_COMPILED: dict = {}
_SLOTS = {"layer": None, "key": None, "rows": None}
_IX = "sglang.kernels.ops.attention.k31v.models.kimi_k3.nvidia.specialized_decode.cutedsl"


def _rank_pid() -> str:
    r = -1
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            r = dist.get_rank()
    except Exception:
        pass
    return f"rank={r} pid={os.getpid()}"


def _say(kind: str, msg: str) -> None:
    key = (kind, msg)
    if key not in _SAID:
        _SAID.add(key)
        print(f"K31_DSAIDX {kind} {_rank_pid()}: {msg}", file=sys.stderr, flush=True)


def decline(reason: str) -> None:
    STATS["declines"] += 1
    _say("DECLINE", f"reason={reason}")


@triton.jit(do_not_specialize=["n", "dcp", "rank"])
def _k31_dsaidx_slots_kernel(LOC, OUT, n, dcp, rank, PLANT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    loc = tl.load(LOC + i, mask=m, other=-1).to(tl.int64)
    if PLANT == 1:
        own = loc >= 0
    else:
        own = (loc >= 0) & ((loc % dcp) == rank)
    if PLANT == 2:
        row = loc
    else:
        row = loc // dcp
    tl.store(OUT + i, tl.where(own, row, -1), mask=m)


def slot_rows(loc: torch.Tensor, dcp_size: int, dcp_rank: int, layer_id, plant: int = 0) -> torch.Tensor:
    """This rank's index-K rows of the step's slots (int64 [T], -1 = not this rank's / padding); made at the lowest layer id of a
    forward (and whenever the slot tensor or its size changes), reused by the forward's other layers (the varlen_step_ops pattern)."""
    if _SLOTS["layer"] is None or (layer_id is not None and layer_id < _SLOTS["layer"]):
        _SLOTS["layer"] = layer_id
    key = (loc.data_ptr(), int(loc.numel()), int(dcp_size), int(dcp_rank), int(plant), loc.device.index)
    if layer_id is None or layer_id == _SLOTS["layer"] or _SLOTS["key"] != key:
        n = int(loc.numel())
        rows = torch.empty((n,), dtype=torch.int64, device=loc.device)
        if n:
            _k31_dsaidx_slots_kernel[(triton.cdiv(n, 256),)](loc, rows, n, int(dcp_size), int(dcp_rank), PLANT=int(plant),
                                                             BLOCK=256, num_warps=4)
        _SLOTS.update(key=key, rows=rows)
        STATS["slot_maps"] += 1
    return _SLOTS["rows"]


def _kernel_class():
    import cutlass

    from .dsaidx_kernel import DsaIndexW32  # imports CuTe DSL and the vendored index.py (only when the port runs)

    return DsaIndexW32, cutlass


def _compiled(rows: int, pitch: int, device: torch.device, key_col: int, weight_col: int):
    ck = (rows, pitch, device.index, key_col, weight_col)
    hit = _COMPILED.get(ck)
    if hit is not None:
        return hit
    import importlib

    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream

    host = importlib.import_module(_IX + ".common.host")
    cls, cutlass = _kernel_class()
    t0 = time.time()
    k = cls(key_col, weight_col, mx=False)
    args = (
        host.fake((rows, DIM + HEADS), (pitch, 1)),  # kw: [key | gate] columns of the projection row
        host.fake((rows, HEADS * DIM), (HEADS * DIM, 1)),
        host.fake((DIM,), (1,), torch.float32, 4),
        host.fake((DIM,), (1,), torch.float32, 4),
        # The kernel reads only the page layout (same code for any page count), so one instance covers every pool size up
        # to the int32 bound; the pool's own size (set by free memory at boot) would make a new instance every boot.
        host.fake((PAGES_MAX, PAGE, ROW_B), None, torch.uint8),
        host.fake((rows,), (1,), torch.int64, 8),
        host.fake((rows, HEADS, DIM), None, torch.uint8),
        host.fake((rows, HEADS), None, torch.bfloat16, 4),
        host.fake((rows, HEADS), None, torch.float32, 4),
        cutlass.Float32(1e-6),
    )
    fn = cute.compile(k, *args, make_fake_stream())
    _COMPILED[ck] = fn
    _say("ENGAGED", f"rows={rows} pitch={pitch} key_col={key_col} weight_col={weight_col} "
                    f"compile_s={time.time() - t0:.1f}")
    return fn


def why_not(kw, q, norm_w, norm_b, cache2d, loc) -> str | None:
    """None when the call can take the port (shape / layout checks only, rank-uniform), else the reason."""
    if not ENABLED:
        return "SGLANG_K31_DSAIDX is not 1"
    if kw.dtype != torch.bfloat16 or kw.dim() != 2 or kw.shape[1] != DIM + HEADS or kw.stride(1) != 1:
        return f"kw {kw.dtype} {tuple(kw.shape)} {tuple(kw.stride())}"
    if kw.stride(0) % 8 or kw.data_ptr() % 16:
        return f"kw row stride {kw.stride(0)} / base alignment"
    t = kw.shape[0]
    if not (0 < t <= CAP):
        return f"rows {t}"
    if q.dtype != torch.bfloat16 or q.numel() != t * HEADS * DIM or not q.is_contiguous() or q.data_ptr() % 16:
        return f"query {q.dtype} {tuple(q.shape)} contiguous={q.is_contiguous()}"
    for name, v in (("norm weight", norm_w), ("norm bias", norm_b)):
        if v is None or v.dtype != torch.float32 or tuple(v.shape) != (DIM,) or not v.is_contiguous():
            return f"{name} {None if v is None else (v.dtype, tuple(v.shape))}"
    if (cache2d.dtype != torch.uint8 or cache2d.dim() != 2 or cache2d.shape[1] != PAGE * ROW_B or not cache2d.is_contiguous()
            or cache2d.data_ptr() % 16):
        return f"index-K cache {cache2d.dtype} {tuple(cache2d.shape)}"
    if loc.numel() != t or loc.dtype not in (torch.int32, torch.int64):
        return f"slots {loc.dtype} {loc.numel()} for {t} rows"
    return None


def run(kw, q, norm_w, norm_b, eps: float, cache2d, loc, dcp_size: int, dcp_rank: int, layer_id=None, plant: int = 0):
    """kw: [T, 160] BF16 [key | gate] (row stride = the projection row), q: the BF16 indexer query [T, 4096] (or [T, 32, 128]),
    cache2d: this layer's index-K pages [pages, 4352] uint8, loc: the step's (widened) slots. Returns (idxmx.Fp4Query(q4, sf, wb),
    weights FP32 [T, 32, 1]) after the key rows are written; None (and a DECLINE line) when why_not refuses."""
    reason = why_not(kw, q, norm_w, norm_b, cache2d, loc)
    if reason is not None:
        decline(reason)
        return None
    from sglang.kernels.ops.attention.dsa.k31ht_idxmx.idxmx import Fp4Query

    from ...k31v.models.common.ops.moe_tail_fusion.primitives import to_cute
    from ...k31v.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import stream as cstream

    t = kw.shape[0]
    dev = kw.device
    pages = cache2d.shape[0]
    key_col, weight_col = (8 if plant == 4 else 0), DIM + (1 if plant == 3 else 0)
    fn = _compiled(t, kw.stride(0), dev, key_col, weight_col)
    loc64 = loc if loc.dtype == torch.int64 else loc.to(torch.int64)
    rows = slot_rows(loc64, dcp_size, dcp_rank, layer_id, plant if plant in (1, 2) else 0)
    qbuf = torch.empty((t, HEADS, DIM), dtype=torch.uint8, device=dev)
    wb = torch.empty((t, HEADS), dtype=torch.bfloat16, device=dev)
    w32 = torch.empty((t, HEADS), dtype=torch.float32, device=dev)
    cache3 = cache2d.view(pages, PAGE, ROW_B)
    import cutlass

    fn(to_cute(kw), to_cute(q.reshape(t, HEADS * DIM)), to_cute(norm_w, 4), to_cute(norm_b, 4), to_cute(cache3), to_cute(rows, 8),
       to_cute(qbuf), to_cute(wb, 4), to_cute(w32, 4), cutlass.Float32(eps), cstream(dev))
    flat = qbuf.view(-1)
    q4 = flat[: t * FP4_ROW].view(torch.int8).view(t, HEADS, DIM // 2)
    sf = flat[t * FP4_ROW: t * FP4_ROW + t * HEADS * 4].view(torch.int32).view(t, HEADS)
    if plant == 5:  # unit only: every UE8M0 byte + 1
        sf.add_(0x01010101)
    elif plant == 6:  # unit only: nibble order swapped
        u = q4.view(torch.uint8)
        u.copy_(((u & 0x0F) << 4) | (u >> 4))
    elif plant == 7:  # unit only: the served double-rounded head weights
        g = kw[:, DIM:].float()
        wbad = ((g * HEADS ** -0.5).to(torch.bfloat16).float() * DIM ** -0.5)
        w32.copy_(wbad)
        wb.copy_(wbad.to(torch.bfloat16))
    STATS["calls"] += 1
    return Fp4Query(q4, sf, wb), w32.unsqueeze(-1)
