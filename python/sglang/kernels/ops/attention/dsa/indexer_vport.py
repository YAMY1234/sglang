# SPDX-License-Identifier: Apache-2.0
"""Opt-in record MXFP4 prefill indexer; numerics change, accuracy pending.

The FP8 KV pool remains authoritative. Keys are gathered/dequantized/re-encoded
in one transient bandwidth pass on every call, including radix/Atrium prefixes.
Default serving never imports this module. See _indexer_vport/SOURCE.md.
"""
import functools
import logging
import os

import torch
import triton
import triton.language as tl

from ._indexer_vport.quant import _fp32x2_to_fp4x2, _mxfp4_q_quant_kernel


@functools.cache
def precompile_gb300_v1():
    """Compile existing symbolic CuTe factories once, without launching kernels.

    Explicit cute.compile bypasses its disk cache. Preparing these process-local
    factories during model construction lets PP ranks compile independently,
    before any OFF/V1 accuracy traffic or engagement counters exist.
    """
    if os.environ.get("SGLANG_K31_IDX_V1_GB300") != "1":
        return
    device = torch.cuda.current_device()
    if torch.cuda.get_device_capability(device) != (10, 3):
        return
    from ._indexer_vport import indexer as pidx

    sms = torch.cuda.get_device_properties(device).multi_processor_count
    # Match the serving factories' positional cache keys exactly. Their tensor
    # dimensions and streams are symbolic; no plan or device data is created.
    pidx._score_kernel(sms, pidx.STORE, 2048, 0, False)
    pidx._score_kernel(sms, pidx.PUBLISH, 2048, 0, False)
    pidx._score_kernel(sms, 0, 2048, 0, True)
    pidx._thr_select_kernel(pidx.samples_for(pidx.CAP + 1, 2048))
    pidx._cand_select2_kernel(2048, pidx.CS2_CTAS_PER_SM * sms, False, None, False)
    pidx._rec_plan_kernel()
    pidx._split_kernels(sms, 2048)
    pidx._select_kernels(sms * 4, 2048)
    logging.getLogger(__name__).info(
        "[k31-v1acc-precompile] pid=%d device=%d sms=%d kernels=11 "
        "compile_only=1 scoring_calls=0",
        os.getpid(), device, sms,
    )


@functools.cache
def precompile_gb300_v2():
    """Prepare V2's symbolic CuTe factories without launches or score data."""
    if os.environ.get("SGLANG_K31_IDX_V2_GB300") != "1":
        return
    device = torch.cuda.current_device()
    if torch.cuda.get_device_capability(device) != (10, 3):
        return
    from ._indexer_vport import indexer_fp8 as pidx

    sms = torch.cuda.get_device_properties(device).multi_processor_count
    pidx._score_kernel(sms, pidx.STORE, 2048, 0, False)
    pidx._score_kernel(sms, pidx.PUBLISH, 2048, 0, False)
    pidx._score_kernel(sms, 0, 2048, 0, True)
    pidx._thr_select_kernel(pidx.samples_for(pidx.CAP + 1, 2048))
    pidx._cand_select2_kernel(2048, pidx.CS2_CTAS_PER_SM * sms, False, None, False)
    pidx._rec_plan_kernel()
    pidx._split_kernels(sms, 2048)
    pidx._select_kernels(sms * 4, 2048)
    logging.getLogger(__name__).info(
        "[k31-v2acc-precompile] pid=%d device=%d sms=%d kernels=11 "
        "compile_only=1 scoring_calls=0",
        os.getpid(), device, sms,
    )


@triton.jit
def _encode_keys(K, S, PT, SRC, DST, LENS, OUT, SF, PT_STRIDE: tl.constexpr,
                 PAGE: tl.constexpr, PAGED: tl.constexpr, BR: tl.constexpr):
    req = tl.program_id(1)
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    n = tl.load(LENS + req)
    db = tl.load(DST + req)
    valid = rows < n
    padded = rows < tl.cdiv(n, 128) * 128
    dim = tl.arange(0, 128)
    if PAGED:
        page = tl.load(PT + req * PT_STRIDE + rows // PAGE, valid, 0).to(tl.int64)
        off = rows % PAGE
        x = tl.load(K + page[:, None] * (PAGE * 132) + off[:, None] * 128 + dim[None, :],
                    valid[:, None], 0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale = tl.load(S + page * (PAGE * 33) + PAGE * 32 + off, valid, 0)
    else:
        base = tl.load(SRC + req)
        x = tl.load(K + (base + rows[:, None]) * 128 + dim[None, :],
                    valid[:, None], 0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale = tl.load(S + base + rows, valid, 0)
    x = x * scale[:, None]
    # Verbatim encoder arithmetic, batched over key rows (blocks never cross rows).
    lo, hi = tl.split(tl.reshape(x, (BR * 4, 16, 2)))
    amax = tl.maximum(tl.max(tl.abs(lo), 1), tl.max(tl.abs(hi), 1))
    exponent = tl.math.ceil(tl.math.log2(tl.maximum(amax, 6.0 * (2**-126)) / 6.0))
    exponent = tl.minimum(tl.maximum(exponent, -127.0), 127.0)
    inv = (1.0 / tl.math.exp2(exponent))[:, None]
    packed = tl.reshape(_fp32x2_to_fp4x2(lo * inv, hi * inv), (BR, 64))
    scales = tl.reshape((exponent + 127.0).to(tl.uint8), (BR, 4))
    tl.store(OUT + (db + rows[:, None]) * 64 + tl.arange(0, 64)[None, :], packed, padded[:, None])
    tl.store(SF + (db + rows[:, None]) * 4 + tl.arange(0, 4)[None, :], scales, padded[:, None])


@triton.jit
def _gather_fp8_keys(K, S, PT, DST, LENS, OUT, SF,
                     PT_STRIDE: tl.constexpr, BR: tl.constexpr):
    req = tl.program_id(1)
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    n = tl.load(LENS + req)
    db = tl.load(DST + req)
    valid = rows < n
    padded = rows < tl.cdiv(n, 128) * 128
    dim = tl.arange(0, 128)
    page = tl.load(PT + req * PT_STRIDE + rows // 64, valid, 0).to(tl.int64)
    off = rows % 64
    x = tl.load(K + page[:, None] * 8448 + off[:, None] * 128 + dim[None, :],
                valid[:, None], 0)
    scale = tl.load(S + page * 2112 + 2048 + off, valid, 0)
    tl.store(OUT + (db + rows[:, None]) * 128 + dim[None, :], x, padded[:, None])
    tl.store(SF + db + rows, scale, padded)


@triton.jit
def _physical_indices(IN, OUT, RB, PT, T: tl.constexpr, PS: tl.constexpr,
                      PT_STRIDE: tl.constexpr, OUT_STRIDE: tl.constexpr,
                      B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    j = tl.load(IN + row * 2048 + col)
    req = tl.load(RB + row)
    page = tl.load(PT + req * PT_STRIDE + tl.maximum(j, 0) // PS, j >= 0, 0)
    slot = page * PS + j % PS
    tl.store(OUT + row * OUT_STRIDE + col, tl.where(j >= 0, slot, -1))


class VPortPlan:
    """Per-forward host geometry and device metadata, reused across DSA layers.

    Keys are unique per request, padded to 128. Query runs can describe a sparse
    captured row sample without pretending those rows have consecutive positions.
    Recovery is split at 4 GiB, as in the record driver; publish stays unified.
    """
    def __init__(self, seq_lens, extend_lens, device, *, runs=None):
        from ._indexer_vport import indexer as pidx
        from ._indexer_vport.plan import SelectivePlan
        self.seq_lens = list(map(int, seq_lens))
        self.extend_lens = list(map(int, extend_lens))
        if len(self.seq_lens) != len(self.extend_lens):
            raise ValueError('vport1 requires one query length per key request')
        self.t = sum(self.extend_lens)
        if not self.seq_lens or any(n <= 0 for n in self.seq_lens):
            raise ValueError('vport1 requires nonempty positive key lengths')
        if any(e < 0 or e > s for e, s in zip(self.extend_lens, self.seq_lens)):
            raise ValueError('vport1 requires causal prefill rows within each request')
        bases, src, total, source = [], [], 0, 0
        for n in self.seq_lens:
            bases.append(total); src.append(source)
            total += triton.cdiv(n, 128) * 128
            source += n
        self.nk = total
        self.max_keys = max(self.seq_lens)
        self.dst_bases = torch.tensor(bases, dtype=torch.int64, device=device)
        self.src_bases = torch.tensor(src, dtype=torch.int64, device=device)
        self.lengths = torch.tensor(self.seq_lens, dtype=torch.int32, device=device)
        if runs is None:
            runs = [(e, s, i) for i, (e, s) in enumerate(zip(self.extend_lens, self.seq_lens)) if e]
        self.runs = runs
        self.sp = SelectivePlan([r for r, _, _ in runs], [s for _, s, _ in runs],
                                [bases[i] for _, _, i in runs], device)
        # Bound recovery scratch, while keeping the original unified PUBLISH pass.
        recovery_groups = []
        publish_bytes = (self.t + 1) * (pidx.REGION * 4 + pidx.SAMPLES * 2)
        budget = (4 << 30) - publish_bytes
        if budget <= 0:
            raise ValueError('vport1 publish scratch exceeds the record 4 GiB budget')
        start, group, group_rows, pitch = 0, [], 0, 0
        for rows, last, req in runs:
            done = 0
            while done < rows:
                # A request may itself need splitting; keys stay shared.
                first = last - rows + done + 1
                cap = min(rows - done, max(1, budget // (triton.cdiv(last, 128) * 128 * 2 + triton.cdiv(last, 128) * 16 + pidx.CAND * 4) - 1))
                end_last = first + cap - 1
                np = max(pitch, triton.cdiv(end_last, 128) * 128)
                need = (group_rows + cap + 1) * (np * 2 + np // 8 + pidx.CAND * 4) + np * 2
                if group and need > budget:
                    recovery_groups.append((start, start + group_rows, group))
                    start += group_rows; group = []; group_rows = 0; pitch = 0
                    continue
                group.append((cap, end_last, req)); group_rows += cap; pitch = np; done += cap
        if group:
            recovery_groups.append((start, start + group_rows, group))
        # A single recovery uses the publish plan; do not build a discarded copy.
        if len(recovery_groups) == 1:
            self.recs = [(0, self.t, self.sp)]
        else:
            self.recs = [(a, b, SelectivePlan(
                [r for r, _, _ in group], [s for _, s, _ in group],
                [bases[i] for _, _, i in group], device))
                for a, b, group in recovery_groups]


class VPortCall:
    def __init__(self, plan, q_bf16, w_raw, weight_scale, k, scale,
                 row_to_batch, page_table, page_size=64, *, paged=False,
                 key_page_table=None, out=None):
        capability = torch.cuda.get_device_capability(q_bf16.device)
        if capability != (10, 7) and not (
            capability == (10, 3)
            and os.environ.get('SGLANG_K31_IDX_V1_GB300') == '1'
        ):
            raise RuntimeError(
                'vport1 requires Rubin SM107; GB300 SM103 accuracy testing '
                'requires SGLANG_K31_IDX_V1_GB300=1'
            )
        if q_bf16.shape != (plan.t, 32, 128) or q_bf16.dtype != torch.bfloat16:
            raise ValueError('vport1 requires BF16 Q [rows,32,128]')
        if w_raw.shape != (plan.t, 32) or page_size != 64:
            raise ValueError('vport1 requires weights [rows,32] and 64-token pages')
        from ._indexer_vport import indexer
        self.pidx = indexer
        self.plan, self.q_bf16 = plan, q_bf16
        self.w_raw, self.weight_scale = w_raw, weight_scale
        self.k, self.scale, self.paged = k.view(torch.uint8), scale, paged
        self.key_pt = key_page_table if paged else page_table
        self.rb, self.pt, self.page_size = row_to_batch, page_table, page_size
        dev = q_bf16.device
        self.keys = torch.empty((plan.nk, 64), dtype=torch.uint8, device=dev)
        self.sf = torch.empty((plan.nk, 4), dtype=torch.uint8, device=dev)
        self.logical = torch.empty((plan.t, 2048), dtype=torch.int32, device=dev)
        self.out = out if out is not None else torch.empty_like(self.logical)
        self.raw_bf16 = w_raw.to(torch.bfloat16)
        self.q = torch.empty((plan.t, 32, 64), dtype=torch.uint8, device=dev)
        self.qsf = torch.empty((plan.t, 32), dtype=torch.int32, device=dev)
        self.w32 = torch.empty((plan.t, 32), dtype=torch.float32, device=dev)
        self.w = torch.empty((plan.t, 32), dtype=torch.bfloat16, device=dev)

    def query_encode(self):
        # Record query encoder: raw BF16 head gates, scalar in FP32, then BF16
        # logits weights. The scale product is shared with the original driver.
        # Stable outputs also let separately captured phase graphs share inputs.
        t = self.plan.t
        hb = 2 if t < 128 else 8 if t < 1024 else 16
        qs_bytes = self.qsf.view(torch.uint8)
        _mxfp4_q_quant_kernel[(t, triton.cdiv(32, hb))](
            self.q_bf16, self.q_bf16.stride(0), self.q_bf16.stride(1),
            self.raw_bf16, self.raw_bf16.stride(0), self.q, self.q.stride(0),
            qs_bytes, qs_bytes.stride(0), self.w32, self.w32.stride(0),
            self.weight_scale, 32, HEAD_DIM=128, HEADS_PER_PROGRAM=hb,
            EVEN_HEADS=True, num_warps=1)
        self.w.copy_(self.w32)
        return self.q

    def key_encode(self):
        p = self.plan
        _encode_keys[(triton.cdiv(p.max_keys, 128) * 8, len(p.seq_lens))](
            self.k, self.scale, self.key_pt, p.src_bases, p.dst_bases, p.lengths,
            self.keys, self.sf, self.key_pt.stride(0), self.page_size, self.paged,
            16, num_warps=4)
        return self.keys

    def score_select(self):
        pidx = self.pidx
        p = self.plan
        key_scale = self.sf if self.sf.dtype == torch.float32 else self.sf.view(torch.int32).view(-1)
        args = (p.sp, self.q, self.qsf, self.keys, key_scale, self.w)
        pidx.thresholds(*args)
        cand = pidx.publish(*args)
        pidx.cand_select(p.sp, cand, self.logical)
        del cand
        for a, b, sp in p.recs:
            if sp is not p.sp:
                sp.row_bin[:3*(b-a)].copy_(p.sp.row_bin[3*a:3*b])
            pidx.recover(sp, self.q[a:b], self.qsf[a:b], self.keys,
                         key_scale, self.w[a:b], self.logical[a:b])
        _physical_indices[(p.t, 4)](self.logical, self.out, self.rb, self.pt, p.t,
                                    self.page_size, self.pt.stride(0), self.out.stride(0),
                                    512, num_warps=4)
        return self.out

    def total(self):
        self.query_encode()
        self.key_encode()
        return self.score_select()


class VPort2Call(VPortCall):
    """Record structure with authoritative served FP8 inputs and BF16 head math.

    The serving caller runs its unchanged Q/K/gate preparation. This call only
    gathers FP8 key bytes/scales into the scorer's transient contiguous layout.
    """
    def __init__(self, plan, q_fp8, weights, k, scale, row_to_batch,
                 page_table, key_page_table, out=None):
        from ._indexer_vport import indexer_fp8
        capability = torch.cuda.get_device_capability(q_fp8.device)
        if capability != (10, 7) and not (
            capability == (10, 3)
            and os.environ.get('SGLANG_K31_IDX_V2_GB300') == '1'
        ):
            raise RuntimeError(
                'vport2 requires Rubin SM107; GB300 SM103 accuracy testing '
                'requires SGLANG_K31_IDX_V2_GB300=1'
            )
        if q_fp8.shape != (plan.t, 32, 128) or q_fp8.dtype != torch.float8_e4m3fn:
            raise ValueError('vport2 requires served E4M3 Q [rows,32,128]')
        if not q_fp8.is_contiguous():
            raise ValueError('vport2 requires contiguous served Q')
        self.pidx, self.plan, self.q = indexer_fp8, plan, q_fp8
        self.k, self.scale, self.key_pt = k.view(torch.uint8), scale, key_page_table
        self.rb, self.pt, self.page_size = row_to_batch, page_table, 64
        self.keys = torch.empty((plan.nk, 128), dtype=torch.float8_e4m3fn, device=q_fp8.device)
        self.sf = torch.empty((plan.nk,), dtype=torch.float32, device=q_fp8.device)
        self.qsf = torch.empty((plan.t, 0), dtype=torch.int32, device=q_fp8.device)
        self.w32 = weights.reshape(plan.t, 32)
        self.w = torch.empty((plan.t, 32), dtype=torch.bfloat16, device=q_fp8.device)
        self.logical = torch.empty((plan.t, 2048), dtype=torch.int32, device=q_fp8.device)
        self.out = out if out is not None else torch.empty_like(self.logical)

    def query_encode(self):
        self.w.copy_(self.w32)
        return self.q

    def key_encode(self):
        p = self.plan
        _gather_fp8_keys[(triton.cdiv(p.max_keys, 128) * 8, len(p.seq_lens))](
            self.k, self.scale, self.key_pt, p.dst_bases, p.lengths,
            self.keys.view(torch.uint8), self.sf, self.key_pt.stride(0), 16, num_warps=4)
        return self.keys


def prepare_bench(inp, segs=None, mode="vport1"):
    """Harness API: immutable input mapping, timed calls on prebuilt geometry."""
    if mode not in ("vport1", "vport2"):
        raise ValueError(f"Unknown vport mode {mode!r}")
    if segs is not None:
        seq, ext = [r+c for r,c in segs], [r for r,c in segs]
        runs = None
    else:
        ks, ke, rb = (inp[k].cpu().tolist() for k in ('ks', 'ke', 'rb'))
        seq = []
        srcs = sorted(set(ks))
        for i, s in enumerate(srcs):
            seq.append((srcs[i+1] if i+1<len(srcs) else inp['kv'].shape[0])-s)
        ext = [rb.count(i) for i in range(len(seq))]
        runs = []
        a = 0
        while a < len(ks):
            b = a+1
            while b < len(ks) and ks[b] == ks[a] and ke[b] == ke[b-1]+1:
                b += 1
            runs.append((b-a, ke[b-1]-ks[a], rb[a])); a = b
    p = VPortPlan(seq, ext, inp['q_bf16'].device, runs=runs)
    # Materialize the actual served page byte layout outside the timed region.
    # Reverse each key page table to exercise nonidentity gather. Output slots
    # still use the supplied consumer table, independently of the key-store map.
    page_size = inp.get('page_size', 64)
    if page_size != 64:
        raise ValueError('vport benchmark requires 64-token pages')
    key_pt = inp['pt'].flip(-1).contiguous()
    pages = int(key_pt.max()) + 1
    raw = torch.zeros((pages, page_size * 132), dtype=torch.uint8, device=inp['kv'].device)
    start = 0
    for b, n in enumerate(seq):
        j = torch.arange(n, device=raw.device)
        page = key_pt[b, j // page_size].long()
        off = j % page_size
        raw[page[:, None], off[:, None] * 128 + torch.arange(128, device=raw.device)[None, :]] = inp['kv'][start:start+n].view(torch.uint8)
        raw.view(torch.float32)[page, page_size * 32 + off] = inp['sc'][start:start+n]
        start += n
    if mode == 'vport2':
        return VPort2Call(p, inp['q'], inp['w32'], raw, raw.view(torch.float32),
                          inp['rb'], inp['pt'], key_pt)
    return VPortCall(p, inp['q_bf16'], inp['w_bf16'], inp['softmax_scale'],
                     raw, raw.view(torch.float32), inp['rb'], inp['pt'], page_size,
                     paged=True, key_page_table=key_pt)


def forward_prefill(indexer, batch, layer_id, query, weights_raw, metadata, mode):
    if mode not in ('vport1', 'vport2'):
        raise ValueError(f'Unknown vport mode {mode!r}')
    from sglang.srt.layers.attention.dsa.dsa_indexer import get_token_to_kv_pool
    pool = get_token_to_kv_pool()
    if pool.index_kpool != 1 or pool.index_page_size != 64 or pool.quant_block_size != 128:
        raise NotImplementedError('vport1 requires unpooled E4M3 index keys, one FP32 scale per 128 values, page64')
    seq = metadata.get_indexer_seq_len_cpu().tolist()
    ext = list(batch.extend_seq_lens_cpu)
    if sum(ext) != metadata.get_indexer_kvcache_range()[0].shape[0] or sum(ext) > query.shape[0]:
        raise ValueError('vport1 query segment lengths disagree with prefill metadata')
    # Metadata belongs to this forward, shared by all indexer layers.
    key = (tuple(seq), tuple(ext), query.device)
    cached = getattr(batch, '_r1210_vport_plan', None)
    if cached is None or cached[0] != key:
        cached = (key, VPortPlan(seq, ext, query.device))
        batch._r1210_vport_plan = cached
    p = cached[1]
    buf = indexer._get_index_k_read_buffer(pool, layer_id)
    if buf.dtype != torch.uint8 or buf.ndim != 2 or buf.shape[1] != 64*132 or not buf.is_contiguous():
        raise ValueError('vport1 requires the served [pages,8448] index KV byte layout')
    result = torch.full((query.shape[0], 2048), -1, dtype=torch.int32, device=query.device)
    if mode == 'vport2':
        call = VPort2Call(p, query[:p.t], weights_raw[:p.t], buf, buf.view(torch.float32),
                          metadata.get_token_to_batch_idx(), metadata.attn_metadata.real_page_table,
                          metadata.get_logical_page_table(), out=result[:p.t])
        call.total()
        return result
    call = VPortCall(p, query[:p.t], weights_raw[:p.t], indexer.softmax_scale * indexer.n_heads**-0.5,
                     buf, buf.view(torch.float32), metadata.get_token_to_batch_idx(),
                     metadata.attn_metadata.real_page_table, 64, paged=True,
                     key_page_table=metadata.get_logical_page_table(), out=result[:p.t])
    call.total()
    return result
