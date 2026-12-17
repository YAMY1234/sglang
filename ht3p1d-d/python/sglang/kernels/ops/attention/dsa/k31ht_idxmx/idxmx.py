# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""K31_IDXK4=1: MXFP4 index-K cache, MXFP4 index query and MXFP4 index logits for the DSA indexer (Kimi-K3.1). Set the same value
on the prefill and the decode servers (one index-K page format on both sides). Default off: unset / '0' imports nothing.

Label: "MXFP4 indexer (k + q)". The switch is process config (one value on every rank, fixed at pool build), so every decision below
is rank-uniform.
- pool: index-K pages hold 64 tokens as [64 x 64 B e2m1, element 2i in the low nibble][64 x 4 B ue8m0, byte b = 32-block b] = 4,352 B
  (DeepGEMM's fused FP4 paged layout; prefill and decode pools have the same page bytes, so a PD transfer moves 4,352 B a page and
  its DCP relayout moves 64 B keys + 4 B scales a token).
- store: idxk4.idxk4_store (DeepGEMM per_token_cast_to_fp4(x, True, 32, True) row math on BF16 keys) with the DCP slot mapping of
  the FP8 store (slot % dcp == rank -> row slot // dcp).
- query: BF16 index query [T, 32, 128] -> MXFP4 per 32-element block with the SAME row math as the key store (amax.clamp_min(1e-4) / 6,
  ceil to UE8M0, x * (1 / sf), RTNE E2M1 edges), packed [T, 32, 64] int8 + int32 [T, 32] scales; head gates folded WITHOUT a q scale:
  w = float(bf16(gate * heads**-0.5)) * softmax_scale (the served head_gate kernel's w with its q-scale factor removed; the MX block
  scales feed the MMA). One Triton launch, the served indexer_q_quant_head_gate kernel's grid (32 (token, head) rows a program).
- paged logits (decode, target verify): paged_fn wraps the call dsa_indexer's _chunked_fp8_paged_mqa_logits makes: WQ-MX
  (wqmx_logits) on eligible DG-native verify calls, else the stock deep_gemm.fp8_fp4_paged_mqa_logits on the same operands.
- ragged logits (prefill / extend): ragged_fn runs deep_gemm.fp8_fp4_mqa_logits_legacy (the kernel deep_gemm.fp8_mqa_logits calls
  for the served FP8 operands) on the MXFP4 query and the index-K rows of the MXFP4 gather (IndexKeyCache.get_k_and_scale).
- refusals (fail closed, raise): an FP8 query reaching the MXFP4 logits, the FP8 fallback store (SetKAndS), the RoPE indexer query,
  index_kpool > 1, an index-K cache subclass, cute-DSL / aiter / XPU / HIP logits. The fused and the per-window ragged top-k forms
  (FP8-only) are skipped under the switch.
Path proof: 'K31_IDXK4 ENGAGED site=<pool|store|query|logits|ragged> rank=<r> pid=<p>: ...' once per site; per-call counters through
k31ht_word_stats when the tree has it ('K31_IDXK4_Q stats rank=<r> pid=<p> tick=<n>: query=..', '_S ..: store=..', '_L ..: wqmx=.. dg=..',
'_R ..: ragged=..'; one bump a forward per site). CHECK mode (K31_IDXK4_CHECK=N, eager calls only, default 0): the first N engaged
WQ-MX calls also run the stock DeepGEMM FP4 call on the same operands and print 'K31_IDXK4 CHECK ... bitwise=<0|1> cells=<n> bad=<m>'.
"""

from __future__ import annotations

import os
import sys

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache import k31_idxk4_fmt as fmt

ENABLED = fmt.ENABLED
# K31_IDXK4_VARLEN=1 (wattn vl1, default 0): target-verify index logits on DeepGEMM's current kernel (see varlen_logits below)
VARLEN = ENABLED and os.environ.get("K31_IDXK4_VARLEN", "0") == "1"
COLDW_N1 = [os.environ.get("SGLANG_K31_COLDW", "0") == "1"]  # K31 COLDW: varlen logits on num_sms - 1 (a list: rigs toggle it)
# wcore DSAMETA Form H (SGLANG_K31_DSAMETA_HOIST=1, default 0: nothing imported): the first DSA layer's step ops made at forward start
_DSAMETA = None
if os.environ.get("SGLANG_K31_DSAMETA_HOIST", "0") == "1":
    from sglang.kernels.ops.attention.dsa.k31ht_idxmx import dsameta as _DSAMETA
HEADS, HEAD_DIM, PAGE, ROW_B = 32, 128, 64, 68
_SAID: set = set()
_CHECK = int(os.environ.get("K31_IDXK4_CHECK", "0") or "0")
_CHECKED = [0]
STATS = {"query": 0, "store": 0, "wqmx": 0, "dg": 0, "ragged": 0, "varlen": 0}


def _rank_pid() -> str:
    r = -1
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            r = dist.get_rank()
    except Exception:
        pass
    return f"rank={r} pid={os.getpid()}"


def _once(site: str, msg: str) -> None:
    key = (site, msg)
    if key not in _SAID:
        _SAID.add(key)
        print(f"K31_IDXK4 ENGAGED site={site} {_rank_pid()}: {msg}", file=sys.stderr, flush=True)


# per-call counters, one word a site so each has its own anchor key (the first key it sees: an indexer id for the query, a layer id
# for store / logits); fields 0 query, 1 store, 2 wqmx, 3 dg, 4 ragged
_WS_WORDS = {0: ("K31_IDXK4_Q", ("query",), 0), 1: ("K31_IDXK4_S", ("store",), 0), 2: ("K31_IDXK4_L", ("wqmx", "dg"), 0),
             3: ("K31_IDXK4_L", ("wqmx", "dg"), 1), 4: ("K31_IDXK4_R", ("ragged",), 0)}


def _bump(field: int, key) -> None:
    try:
        from sglang.srt.layers.attention import k31ht_word_stats as _ws
    except Exception:
        return
    word, fields, idx = _WS_WORDS[field]
    _ws.bump(word, key, idx, fields)


def refuse(what: str):
    raise RuntimeError(f"K31_IDXK4=1 (MXFP4 index-K): {what} is not supported under this switch (fail closed)")


# ------------------------------------------------------------------------------------------------------------------------------
# Query: BF16 [T, 32, 128] -> MXFP4 + head gates without a q scale. Unit-only mutants (MUT != 0 never served): 1 'thr' strict E2M1
# thresholds (fp4_indexer_quant's row math), 2 'sfo' sf = max(amax / 6, 1e-4), 3 'nib' nibble order, 4 'gbf' gate without the BF16 round.
@triton.jit(do_not_specialize=["ROWS"])
def _k31_idx_mxq_kernel(Q, G, Q4, QSF, W, WB, ROWS, HEADS_: tl.constexpr, GATE_STRIDE: tl.constexpr, GATE_SCALE: tl.constexpr,
                        SOFTMAX_SCALE: tl.constexpr, BLOCK_M: tl.constexpr, MUT: tl.constexpr, WBF16: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rm = rows < ROWS
    r64 = rows.to(tl.int64)
    x = tl.load(Q + r64[:, None] * 128 + tl.arange(0, 128)[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    xb = tl.reshape(x, (BLOCK_M, 4, 32))
    am = tl.max(tl.abs(xb), axis=2)
    if MUT == 2:
        sf = tl.maximum(tl.math.div_rn(am, tl.full(am.shape, 6.0, tl.float32)), 1e-4)
    else:
        sf = tl.math.div_rn(tl.maximum(am, 1e-4), tl.full(am.shape, 6.0, tl.float32))  # IEEE amax.clamp_min(1e-4) / 6
    bits = sf.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)  # ceil_to_ue8m0
    e = tl.minimum(tl.maximum(e, 1), 254)
    sfv = (e << 23).to(tl.float32, bitcast=True)
    inv = tl.math.div_rn(tl.full(sfv.shape, 1.0, tl.float32), sfv)  # a power of two: exact
    xs = xb * inv[:, :, None]
    ax = tl.abs(xs)
    if MUT == 1:
        code = ((ax > 0.25).to(tl.int32) + (ax > 0.75).to(tl.int32) + (ax > 1.25).to(tl.int32) + (ax > 1.75).to(tl.int32)
                + (ax > 2.5).to(tl.int32) + (ax > 3.5).to(tl.int32) + (ax > 5.0).to(tl.int32))
    else:
        code = ((ax > 0.25).to(tl.int32) + (ax >= 0.75).to(tl.int32) + (ax > 1.25).to(tl.int32) + (ax >= 1.75).to(tl.int32)
                + (ax > 2.5).to(tl.int32) + (ax >= 3.5).to(tl.int32) + (ax > 5.0).to(tl.int32))  # RTNE (DeepGEMM's edges)
    code = code | (((xs < 0.0) & (code != 0)).to(tl.int32) << 3)
    lo, hi = tl.split(tl.reshape(code, (BLOCK_M, 64, 2)))
    if MUT == 3:
        pk = (hi & 0xF) | ((lo & 0xF) << 4)
    else:
        pk = (lo & 0xF) | ((hi & 0xF) << 4)
    tl.store(Q4 + r64[:, None] * 64 + tl.arange(0, 64)[None, :], pk.to(tl.int8), mask=rm[:, None])
    sh = tl.arange(0, 4) * 8
    sw = tl.sum(e << sh[None, :], axis=1)
    tl.store(QSF + r64, sw, mask=rm)
    gate = tl.load(G + (rows // HEADS_) * GATE_STRIDE + rows % HEADS_, rm, other=0).to(tl.float32)
    if MUT == 4:
        gate = gate * GATE_SCALE
    else:
        gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
    tl.store(W + rows, gate * SOFTMAX_SCALE, rm)
    if WBF16:  # K31_IDXK4_VARLEN: wb = bf16(w), one RTNE rounding (MUT 5 'wbt': truncation, unit only)
        if MUT == 5:
            tl.store(WB + rows, (gate * SOFTMAX_SCALE).to(tl.bfloat16, fp_downcast_rounding="rtz"), rm)
        else:
            tl.store(WB + rows, (gate * SOFTMAX_SCALE).to(tl.bfloat16), rm)


class Fp4Query:
    """The MXFP4 index query handed from the q kernel to the logits: q4 int8 [..., 32, 64] packed, sf int32 [..., 32]. Supports the
    tensor operations dsa_indexer applies to its FP8 query between the two (shape, device, dim-0 slices, view to [B, N, 32, 128],
    unsqueeze(1)); anything else raises AttributeError (fail closed)."""

    __slots__ = ("q4", "sf", "wb")

    def __init__(self, q4: torch.Tensor, sf: torch.Tensor, wb=None):
        # wb (K31_IDXK4_VARLEN): BF16 head gates, the same leading dims as sf, carried through every operation below
        self.q4, self.sf, self.wb = q4, sf, wb

    @property
    def shape(self):
        return torch.Size((*self.q4.shape[:-1], self.q4.shape[-1] * 2))

    @property
    def device(self):
        return self.q4.device

    def dim(self) -> int:
        return self.q4.dim()

    def __getitem__(self, idx):
        if not isinstance(idx, slice):
            refuse(f"indexing the MXFP4 query with {type(idx).__name__}")
        return Fp4Query(self.q4[idx], self.sf[idx], None if self.wb is None else self.wb[idx])

    def view(self, *dims):
        if len(dims) != 4 or dims[2] != HEADS or dims[3] != HEAD_DIM:
            refuse(f"view {dims} of the MXFP4 query")
        return Fp4Query(self.q4.view(dims[0], dims[1], HEADS, HEAD_DIM // 2), self.sf.view(dims[0], dims[1], HEADS),
                        None if self.wb is None else self.wb.view(dims[0], dims[1], HEADS))

    def unsqueeze(self, d: int):
        if d != 1:
            refuse(f"unsqueeze({d}) of the MXFP4 query")
        return Fp4Query(self.q4.unsqueeze(1), self.sf.unsqueeze(1), None if self.wb is None else self.wb.unsqueeze(1))

    def contiguous(self):
        return Fp4Query(self.q4.contiguous(), self.sf.contiguous(), None if self.wb is None else self.wb.contiguous())


def quantize_query(query: torch.Tensor, gate: torch.Tensor, softmax_scale: float, key=None, mutant: int = 0, varlen: bool = False):
    """query BF16 contiguous [T, 32, 128], gate BF16 [T, 32] (unit column stride) -> (Fp4Query, weights FP32 [T, 32, 1])."""
    if query.dtype != torch.bfloat16 or query.dim() != 3 or tuple(query.shape[1:]) != (HEADS, HEAD_DIM) or not query.is_contiguous():
        refuse(f"index query {query.dtype} {tuple(query.shape)} contiguous={query.is_contiguous()} (need BF16 [T, 32, 128])")
    t = query.shape[0]
    if tuple(gate.shape) != (t, HEADS) or gate.stride(-1) != 1 or gate.dtype != torch.bfloat16:
        refuse(f"head gate {gate.dtype} {tuple(gate.shape)} (need BF16 [T, 32], unit column stride)")
    q4 = torch.empty((t, HEADS, HEAD_DIM // 2), dtype=torch.int8, device=query.device)
    sf = torch.empty((t, HEADS), dtype=torch.int32, device=query.device)
    w = torch.empty((t, HEADS, 1), dtype=torch.float32, device=query.device)
    wb = torch.empty((t, HEADS), dtype=torch.bfloat16, device=query.device) if (VARLEN or varlen) else None
    if t:
        _k31_idx_mxq_kernel[(triton.cdiv(t * HEADS, 32),)](
            query, gate, q4, sf, w, w if wb is None else wb, t * HEADS, HEADS, gate.stride(0), HEADS ** -0.5, softmax_scale, 32,
            int(mutant), wb is not None, num_warps=4)
    STATS["query"] += 1
    _once("query", f"MXFP4 index query (one rounding, DeepGEMM row math), w = bf16(gate * 32^-0.5) * {softmax_scale!r}, T={t}")
    if key is not None:
        _bump(0, key)
    return Fp4Query(q4, sf, wb), w


# ------------------------------------------------------------------------------------------------------------------------------
def store(pool, layer_id: int, key: torch.Tensor, out_cache_loc: torch.Tensor, dcp_size: int, dcp_rank: int, write_targets) -> None:
    """MXFP4 counterpart of dsa_indexer._store_index_k_cache's fused store: DCP > 1 -> this rank's rows (slot % dcp == rank at
    slot // dcp); DCP 1 -> every write target (shard pools) as the FP8 path does."""
    from .idxk4 import idxk4_store

    if key.dim() != 2 or key.shape[1] != HEAD_DIM or key.dtype != torch.bfloat16:
        refuse(f"index key {key.dtype} {tuple(key.shape)} (need BF16 [T, 128])")
    page = pool.index_page_size
    if page != PAGE:
        refuse(f"index page size {page}")
    loc = out_cache_loc if out_cache_loc.dtype == torch.int64 else out_cache_loc.to(torch.int64)
    if dcp_size > 1:
        idxk4_store(key, pool.get_index_k_with_scale_buffer(layer_id=layer_id), loc, PAGE, dcp_size, dcp_rank)
    else:
        for buf, tloc, rows in write_targets(pool, layer_id, loc):
            k = key if rows is None else key.index_select(0, rows)
            idxk4_store(k, buf, tloc if tloc.dtype == torch.int64 else tloc.to(torch.int64), PAGE, 1, 0)
    STATS["store"] += 1
    _once("store", f"MXFP4 index-K store (idxk4_store), dcp {dcp_size} rank {dcp_rank}, page {PAGE} x {ROW_B} B")
    _bump(1, layer_id)


# ------------------------------------------------------------------------------------------------------------------------------
def _stock_fp4(q: Fp4Query, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len, clean_logits):
    import deep_gemm

    return deep_gemm.fp8_fp4_paged_mqa_logits((q.q4, q.sf), kv_cache, weights, context_lens, block_table, schedule_meta,
                                              max_context_len, clean_logits, logits_dtype=torch.float32)


def _check(q, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len, out) -> None:
    """CHECK mode: the stock DeepGEMM FP4 call on the same operands, compared bitwise on every valid cell (eager only)."""
    ref = _stock_fp4(q, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len, False)
    lens = context_lens.reshape(-1).tolist()
    bad = cells = 0
    for r, n in enumerate(lens):
        n = max(0, min(int(n), out.shape[1]))
        cells += n
        bad += int((out[r, :n].view(torch.int32) != ref[r, :n].view(torch.int32)).sum())
    print(f"K31_IDXK4 CHECK {_rank_pid()} call={_CHECKED[0]} B={q.q4.shape[0]} next_n={q.q4.shape[1]} cells={cells} bad={bad} "
          f"bitwise={int(bad == 0)} stride_eq={int(out.stride(0) == ref.stride(0))}", file=sys.stderr, flush=True)


def paged_fn(dcp_size: int, use_cute_dsl: bool, layer_id=None):
    """deep_gemm.fp8_paged_mqa_logits's call signature on MXFP4 operands: WQ-MX when eligible, else the stock DeepGEMM FP4 call."""
    if use_cute_dsl:
        refuse("the cute-DSL paged logits")
    from . import wqmx_logits as wm

    successor = wm.successor_waits_first(dcp_size)
    # a DCP successor that is not the gvr_2 top-k gets the NT form (no early launch_dependents) instead of a decline
    nt = successor is not None and dcp_size > 1
    if nt:
        successor = None

    def fn(q, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len, clean_logits=False):
        if not isinstance(q, Fp4Query):
            refuse(f"an FP8 index query ({type(q).__name__}) reaching the MXFP4 logits")
        reason = successor or wm.why_not(q.q4, q.sf, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len,
                                         clean_logits, nt)
        if reason is not None:
            wm.decline(reason)
            STATS["dg"] += 1
            _once("logits", "stock deep_gemm.fp8_fp4_paged_mqa_logits (WQ-MX declined; reason in the WQMX DECLINE line)")
            if layer_id is not None:
                _bump(3, layer_id)
            return _stock_fp4(q, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len, clean_logits)
        out, kernel = wm.logits_wqmx(q.q4, q.sf, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len,
                                     nt=nt)
        wm.engaged_line(q.q4, max_context_len, kernel, nt)
        STATS["wqmx"] += 1
        _once("logits", f"WQ-MX (MXFP4 q x MXFP4 index-K, wq2 shape, kv stages {wm.KV_STAGES}, {'NT' if nt else 'trigger'} form), "
                        f"dcp {dcp_size}")
        if layer_id is not None:
            _bump(2, layer_id)
        if _CHECKED[0] < _CHECK and not torch.cuda.is_current_stream_capturing():
            _CHECKED[0] += 1
            _check(q, kv_cache, weights, context_lens, block_table, schedule_meta, max_context_len, out)
        return out

    return fn


# ------------------------------------------------------------------------------------------------------------------------------
def ragged_fn(layer_id=None):
    """deep_gemm.fp8_mqa_logits's call signature (the ragged prefill / extend index logits) on MXFP4 operands: the query from
    quantize_query (Fp4Query) and the index-K rows the MXFP4 gather returns (packed int8 [N, 64]; the 4 UE8M0 bytes a token as one
    32-bit word [N], any 4-byte dtype). Runs deep_gemm.fp8_fp4_mqa_logits_legacy, the kernel deep_gemm.fp8_mqa_logits calls for
    the served FP8 operands: FP32 head gates, FP32 logits, the same column range semantics."""
    import deep_gemm

    legacy = getattr(deep_gemm, "fp8_fp4_mqa_logits_legacy", None)
    if legacy is None:
        refuse("the ragged index logits (this DeepGEMM has no fp8_fp4_mqa_logits_legacy)")

    def fn(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, clean_logits=False, max_seqlen_k=0):
        if not isinstance(q, Fp4Query):
            refuse(f"an FP8 index query ({type(q).__name__}) reaching the MXFP4 ragged logits")
        k4, ksf = kv
        if ksf.dtype != torch.int32 and ksf.element_size() == 4:
            ksf = ksf.view(torch.int32)
        if (k4.dtype != torch.int8 or k4.dim() != 2 or k4.shape[1] != HEAD_DIM // 2 or ksf.dtype != torch.int32
                or tuple(ksf.shape) != (k4.shape[0],)):
            refuse(f"index-K operands {k4.dtype} {tuple(k4.shape)} / {ksf.dtype} {tuple(ksf.shape)} (need int8 [N, 64], int32 [N])")
        if q.q4.dim() != 3 or tuple(q.q4.shape[1:]) != (HEADS, HEAD_DIM // 2):
            refuse(f"ragged MXFP4 query {tuple(q.q4.shape)} (need [T, 32, 64])")
        out = legacy((q.q4, q.sf), (k4, ksf), weights, cu_seq_len_k_start, cu_seq_len_k_end, clean_logits, max_seqlen_k,
                     torch.float)
        STATS["ragged"] += 1
        _once("ragged", f"MXFP4 ragged index logits (deep_gemm.fp8_fp4_mqa_logits_legacy), rows {q.q4.shape[0]} keys {k4.shape[0]}")
        if layer_id is not None:
            _bump(4, layer_id)
        return out

    return fn


# ------------------------------------------------------------------------------------------------------------------------------
# K31_IDXK4_VARLEN=1 (wattn vl1; default 0; needs K31_IDXK4=1): target-verify index logits on DeepGEMM's current SM100 paged MQA
# logits kernel (the one vLLM's served decode runs): one row a query token (q [rows, 1, 32, 64], per-row context length, the per-row
# page table the caller already holds), int32 indices = the row's request, metadata made with those indices, BF16 head gates (wb, from
# quantize_query) and BF16 logits (the push top-k and its merge read them through their _s16 modules). The legacy call it replaces is
# selected by idxmx._stock_fp4's clean_logits / logits_dtype arguments (deep_gemm/__init__.py _is_legacy_mqa_call). Precision: BF16
# head gates and logits are a relaxation against the FP32 legacy logits (vLLM's served precision; P-1 row with the LEAD).
# Proof lines: 'K31_IDXK4 ENGAGED site=varlen ...' once, 'K31_IDXK4 VARLEN DECLINE reason=...' once a reason, CHECK mode
# (K31_IDXK4_CHECK=N, eager only): 'K31_IDXK4 VARLEN CHECK ... max_abs=.. ref_max=.. top_overlap=..' against the legacy FP32 call.
_VSTEP = {"layer": None, "key": None, "idx": None, "sched": None}
_VDECL: set = set()


def varlen_ok(q, q_offset: int, batch: int, next_n: int, ctx_2d) -> bool:
    """True when the call can take the varlen form; else prints the reason once (rank-uniform process config and shapes)."""
    reason = None
    if not isinstance(q, Fp4Query) or q.wb is None:
        reason = "no BF16 head gates on the query (quantize_query ran without K31_IDXK4_VARLEN)"
    elif q.q4.dim() != 3 or q.q4.shape[0] < q_offset or not q.q4.is_contiguous() or not q.wb.is_contiguous():
        reason = f"query {tuple(q.q4.shape)} for {q_offset} rows"
    elif ctx_2d is None or tuple(ctx_2d.shape) != (batch, next_n) or ctx_2d.dtype != torch.int32 or not ctx_2d.is_contiguous():
        reason = f"context lengths {None if ctx_2d is None else (tuple(ctx_2d.shape), ctx_2d.dtype)}"
    elif q_offset != batch * next_n or q_offset == 0:
        reason = f"rows {q_offset} != {batch} x {next_n}"
    if reason is None:
        return True
    if reason not in _VDECL:
        _VDECL.add(reason)
        print(f"K31_IDXK4 VARLEN DECLINE {_rank_pid()} reason={reason}", file=sys.stderr, flush=True)
    return False


def varlen_step_ops(ctx_rows: torch.Tensor, rows: int, next_n: int, layer_id: int, num_sms: int):
    """(indices, metadata) of this forward's rows, made at the lowest DSA layer id of a forward and reused by its other layers (the
    served LPT row-map pattern); inside a decode graph the first layer's kernels are captured, so a replay remakes them."""
    import deep_gemm

    if _VSTEP["layer"] is None or layer_id < _VSTEP["layer"]:
        _VSTEP["layer"] = layer_id
    key = (rows, next_n, ctx_rows.device.index, int(num_sms))  # K31 COLDW: one schedule per SM count
    if layer_id == _VSTEP["layer"] or _VSTEP["key"] != key:
        got = None if _DSAMETA is None else _DSAMETA.take_vstep(ctx_rows, key, layer_id)  # wcore DSAMETA (default off)
        if got is not None:
            idx, sched = got
        else:
            idx = torch.arange(rows, dtype=torch.int32, device=ctx_rows.device) // next_n
            sched = deep_gemm.get_paged_mqa_logits_metadata(ctx_rows, PAGE, num_sms, idx)
        _VSTEP.update(key=key, idx=idx, sched=sched)
    return _VSTEP["idx"], _VSTEP["sched"]


def varlen_logits(q, kv_cache, weights, ctx_2d, block_tables, max_seq_len, *, q_offset: int, next_n: int, layer_id: int,
                  num_sms: int, _mut: int = 0):
    """BF16 logits [q_offset, >= max_seq_len] (row stride a multiple of 512 elements). kv_cache: the [pages, 64, 1, 68] uint8 view;
    block_tables: [>= q_offset, pages] int32, one row a query row (target verify's per-row table); weights: the FP32 head gates (CHECK
    mode only). _mut (unit only, never served): 1 = indices of the next request, 2 = FP32 gates cast here instead of wb."""
    import deep_gemm

    rows = int(q_offset)
    ns = getattr(deep_gemm, "get_num_sms", None)
    nsm = int(ns()) if ns is not None else int(num_sms)
    nl = COLDW_N1[0] and ns is not None and hasattr(deep_gemm, "set_num_sms")  # K31 COLDW: the logits on one SM fewer
    if nl:
        nsm -= 1
    ctx_rows = ctx_2d.reshape(rows, 1)
    idx, sched = varlen_step_ops(ctx_rows, rows, next_n, layer_id, nsm)
    if _mut == 1:
        idx = torch.clamp(idx + 1, max=rows // next_n - 1)
    q4 = q.q4[:rows].unsqueeze(1)
    sf = q.sf[:rows].unsqueeze(1)
    wb = weights[:rows].to(torch.bfloat16) if _mut == 2 else q.wb[:rows]
    if nl:  # K31 COLDW: DeepGEMM's SM count set around the launch, restored right after
        deep_gemm.set_num_sms(nsm)
    try:
        out = deep_gemm.fp8_fp4_paged_mqa_logits((q4, sf), kv_cache, wb, ctx_rows, block_tables[:rows], sched, max_seq_len,
                                                 indices=idx)
    finally:
        if nl:
            deep_gemm.set_num_sms(nsm + 1)
    if nl:
        STATS["coldw_n1"] = STATS.get("coldw_n1", 0) + 1
        if STATS["coldw_n1"] in (1, 10, 100, 1000) or STATS["coldw_n1"] % 10000 == 0:
            print(f"K31 COLDW N1 x{STATS['coldw_n1']} {_rank_pid()} rows {rows} num_sms {nsm} (restored {nsm + 1})", file=sys.stderr,
                  flush=True)
    STATS["varlen"] = STATS.get("varlen", 0) + 1
    _once("varlen", f"DeepGEMM current paged MQA logits (varlen rows, BF16 head gates, BF16 logits), rows {rows} next_n {next_n}, "
                    f"num_sms {nsm}")
    if _CHECKED[0] < _CHECK and not torch.cuda.is_current_stream_capturing():
        _CHECKED[0] += 1
        _varlen_check(q, kv_cache, weights, ctx_2d, block_tables, max_seq_len, rows, next_n, out)
    return out


def _varlen_check(q, kv_cache, weights, ctx_2d, block_tables, max_seq_len, rows, next_n, out) -> None:
    """CHECK mode: the legacy FP32 call on the same operands (FP32 gates); max abs difference on valid cells and the mean top-2048
    set overlap of up to 8 rows (eager only; INFO, the unit owns the pass rule)."""
    import deep_gemm

    b = rows // next_n
    q4 = Fp4Query(q.q4[:rows].view(b, next_n, HEADS, HEAD_DIM // 2), q.sf[:rows].view(b, next_n, HEADS))
    sched = deep_gemm.get_paged_mqa_logits_metadata(ctx_2d, PAGE, int(deep_gemm.get_num_sms()) if hasattr(deep_gemm, "get_num_sms")
                                                    else torch.cuda.get_device_properties(out.device).multi_processor_count)
    ref = _stock_fp4(q4, kv_cache, weights[:rows].contiguous(), ctx_2d, block_tables[:rows:next_n], sched, max_seq_len, False)
    lens = ctx_2d.reshape(-1).tolist()
    mx = rmax = 0.0
    ov = []
    for r in range(rows):
        n = max(0, min(int(lens[r]), out.shape[1], ref.shape[1]))
        if n == 0:
            continue
        a, c = out[r, :n].float(), ref[r, :n].float()
        mx = max(mx, float((a - c).abs().max()))
        rmax = max(rmax, float(c.abs().max()))
        if len(ov) < 8 and n > 2048:
            ia = set(torch.topk(a, 2048).indices.tolist())
            ic = set(torch.topk(c, 2048).indices.tolist())
            ov.append(len(ia & ic) / 2048.0)
    print(f"K31_IDXK4 VARLEN CHECK {_rank_pid()} call={_CHECKED[0]} rows={rows} next_n={next_n} max_abs={mx:.6g} ref_max={rmax:.6g} "
          f"top_overlap={(sum(ov) / len(ov)) if ov else -1:.4f} n_overlap_rows={len(ov)}", file=sys.stderr, flush=True)
