#!/usr/bin/env python3
"""Same-device idx-vport timings and set overlaps; run only in a claimed GPU container.

The factory receives (inputs, segs=..., mode=...). It returns a prepared object
with total(), key_encode(), score_select(), and optional query_encode(). The
total and score_select methods return physical-slot indices [rows, 2048].

Inputs preserve pre-quant BF16 q and head weights, while the key encoder always
reads the served FP8 key store. FP32 reference uses the original BF16 q/k and
original head weights, scalar-scaled, with TF32 disabled, as in p3_ref.py.
Captured inputs retain the actual BF16 query/key tensors; they do not substitute
dequantized FP8 queries for the captured queries. Captured queries are sparse
sampled rows, so their explicit ks/ke bounds are authoritative.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

from bench_common import (
    Call, ClockSampler, D, H, PAGE, TOPK, Reporter, SHAPE_SOURCE,
    build_meta, capture_keys_served_store, csv, device_meta, graph_call,
    load_vllm, pairs_of, quant_fp8, sha, shapes_for, time_block, warm,
)

HERE = Path(__file__).resolve().parent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=HERE / 'evidence/vport.jsonl')
    p.add_argument('--cluster', default='unspecified')
    p.add_argument('--shapes', default='all')
    p.add_argument('--shapes-json', type=Path)
    p.add_argument('--hc-log', type=Path)
    p.add_argument('--kinds', default='random,meanheavy')
    p.add_argument('--parts', default='time,numerics', help='time,numerics; all rows checked by default')
    p.add_argument('--modes', default='vport1', help='vport1; add vport2 only after V1 is timed on Rubin')
    p.add_argument('--factory', default='sglang.kernels.ops.attention.dsa.indexer_vport:prepare_bench')
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--warm-s', type=float, default=3.0)
    p.add_argument('--time-s', type=float, default=1.0)
    p.add_argument('--timing-arms', default=None,
                   help='comma-separated timing subset only; served brackets added automatically; readiness/numerics unchanged')
    p.add_argument('--seed', type=int, default=1210)
    p.add_argument('--graph', action='store_true', help='capture each prepared arm; report graph timings explicitly')
    p.add_argument('--ref-row-chunk', type=int, default=64)
    p.add_argument('--ref-key-chunk', type=int, default=16384)
    p.add_argument('--numerics-row-limit', type=int, default=0,
                   help='0=all rows; positive selects evenly spaced rows and labels partial coverage')
    p.add_argument('--capture-dir', type=Path)
    p.add_argument('--capture-layers', default='all')
    p.add_argument('--capture-limit', type=int, default=0)
    p.add_argument('--capture-quantization', choices=('tilelang', 'triton'), default='tilelang')
    p.add_argument('--capture-raw-gate-rounding', choices=('bf16', 'fp32'), default='bf16',
                   help='served head-normalization rounding when capture wsrc=weights_raw; Kimi uses bf16')
    p.add_argument('--capture-time', action='store_true')
    p.add_argument('--capture-timing-policy', choices=('all', 'unique-geometry'), default='all',
                   help='with --capture-time, time every file or first occurrence of exact sampled-query geometry')
    p.add_argument('--capture-expected-files', type=int, default=0,
                   help='require this many selected input files before replay; prevents premature completion during transfer')
    p.add_argument('--vllm-hc', type=Path, help='original bench_hc.py; enables original-input vLLM timed arm')
    p.add_argument('--vllm-overlay', type=Path)
    p.add_argument('--record-original', action='store_true',
                   help='original record own-input driver/layout via copied AST; no vLLM installation; current served image')
    p.add_argument('--dry-run', action='store_true', help='stdlib-only geometry/CLI check; no torch import')
    a = p.parse_args(argv)
    if a.reps < 3:
        p.error('--reps must be >=3')
    if a.warm_s <= 0 or a.time_s <= 0:
        p.error('--warm-s and --time-s must be positive')
    if min(a.ref_row_chunk, a.ref_key_chunk) < 1 or a.numerics_row_limit < 0:
        p.error('positive reference chunk sizes and nonnegative row limit required')
    if not set(csv(a.modes)) <= {'vport1', 'vport2'}:
        p.error('--modes accepts only vport1,vport2')
    if not set(csv(a.parts)) <= {'time', 'numerics'}:
        p.error('--parts accepts only time,numerics')
    if a.record_original and a.vllm_hc:
        p.error('--record-original and --vllm-hc are alternative original-vLLM loaders')
    allowed_timing_arms = {'served', 'vllm_original',
                          'vport1_score_select', 'vport1_key_encode', 'vport1_query_encode', 'vport1_total',
                          'vport2_score_select', 'vport2_key_gather', 'vport2_weight_cast', 'vport2_total'}
    if a.timing_arms is not None:
        selected = csv(a.timing_arms)
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= allowed_timing_arms:
            p.error('--timing-arms must be nonempty, unique, known arm names: ' + ','.join(sorted(allowed_timing_arms)))
    return a


def synthetic(torch, name, segs, kind, seed):
    dev = torch.device('cuda', 0)
    gen = torch.Generator(device=dev).manual_seed(seed)
    rows, keys = sum(r for r, _ in segs), sum(r + c for r, c in segs)
    q = torch.randn(rows, H, D, dtype=torch.bfloat16, device=dev, generator=gen)
    k = torch.randn(keys, D, dtype=torch.float32, device=dev, generator=gen)
    if kind == 'meanheavy':
        mu = torch.randn(D, dtype=torch.float32, device=dev, generator=gen)
        k = mu + 0.16 * k
    elif kind != 'random':
        raise ValueError(f'unknown input kind {kind}')
    k = k.to(torch.bfloat16)
    w = torch.randn(rows, H, dtype=torch.bfloat16, device=dev, generator=gen)
    scale = (D * H) ** -0.5
    inp = quant_fp8(torch, q, k, w.float() * scale)
    inp.update(build_meta(torch, segs, dev))
    inp.update(q_bf16=q, key_bf16=k, w_bf16=w, softmax_scale=scale)
    info = dict(shape=name, kind=kind, rows=rows, keys=keys, pairs=pairs_of(segs), segs=segs,
                shape_source=SHAPE_SOURCE, input_source='synthetic; p3_ref FP8 encoding; independent of vLLM RNG',
                key_source='served FP8 E4M3 plus per-key FP32 scale; V1 reencodes inside total',
                query_source='original pre-quant BF16', weight_source='original BF16 before scalar scale',
                fp32_reference_source='original BF16 q/k, original BF16 weights times softmax_scale')
    return inp, info


def captured_inputs(torch, a):
    """Replay the served quantizers while retaining the saved pre-quant tensors."""
    quant = importlib.import_module('sglang.kernels.ops.quantization.act_quant_' + a.capture_quantization).act_quant
    files = sorted(a.capture_dir.glob('L??-[0-9]*.pt'), key=lambda p: (p.name[:3], int(p.stem.rsplit('-', 1)[1])))
    layers = set(csv(a.capture_layers)) if a.capture_layers != 'all' else None
    files = [p for p in files if layers is None or p.name[:3] in layers]
    if not files:
        raise ValueError(f'no indexer capture files under {a.capture_dir}')
    if a.capture_expected_files and len(files) != a.capture_expected_files:
        raise ValueError(f'capture transfer incomplete or selection differs: expected {a.capture_expected_files} files, found {len(files)}')
    last_layer, prompt, key_parts, key_count, emitted = None, -1, [], 0, 0
    for path in files:
        c = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        layer = path.name[:3]
        pos = c['positions'].reshape(-1).to(torch.int64)
        if layer != last_layer or int(pos[0]) == 0:
            key_parts, key_count, prompt = [], 0, prompt + 1 if layer == last_layer else 0
            last_layer = layer
        expected = torch.arange(key_count, key_count + pos.numel(), dtype=torch.int64)
        if not torch.equal(pos, expected):
            raise ValueError(f'capture position gap/multi-request layout in {path}; expected start {key_count}, got {int(pos[0])}')
        key_parts.append(c['key'])
        key_count += pos.numel()
        if not c['query'].shape[0]:
            continue
        q = c['query'].to(device='cuda').contiguous()
        k = torch.cat(key_parts).to(device='cuda').contiguous()
        w = c['w'].to(device='cuda').contiguous()
        softmax_scale = float(c['softmax_scale'])
        wsrc = c.get('wsrc')
        if wsrc == 'weights_raw':
            head_scale = float(c['n_heads']) ** -0.5
            if a.capture_raw_gate_rounding == 'bf16':
                normalized = (w.to(torch.bfloat16) * head_scale).float()
            else:
                normalized = w.float() * head_scale
            scale = softmax_scale * head_scale
            gate_replay = 'original captured raw weights; V1 applies combined head and softmax scalar'
            gate_proxy = False
        elif wsrc == 'project_and_scale_head_gates':
            normalized = w.float()
            scale = softmax_scale
            gate_replay = ('saved head-normalized weights; original raw gates were not captured; '
                           'V1 uses saved-normalized-gate proxy then softmax scalar')
            gate_proxy = True
        else:
            raise ValueError(f"unknown capture gate source {wsrc!r} in {path}; cannot reconstruct served weights")
        q8, qs = quant(q, int(c['block_size']), c['scale_fmt'])
        k8, sc = capture_keys_served_store(torch, k)
        ke = (pos[c['rows'].long()] + 1).to(device='cuda', dtype=torch.int32)
        ke_cpu = (pos[c['rows'].long()] + 1).to(torch.int64)
        geometry = dict(rows=q.shape[0], keys=key_count, row_ends=ke_cpu.tolist(),
                        page_size=PAGE, head_dim=D, heads=H)
        geometry_sha = hashlib.sha256(json.dumps(geometry, separators=(',', ':')).encode()).hexdigest()
        n = q.shape[0]
        inp = dict(q=q8.contiguous(), kv=k8.reshape(-1, D).contiguous(), sc=sc.reshape(-1).contiguous(),
                   w32=(normalized.unsqueeze(-1) * qs * softmax_scale).reshape(n, H).contiguous(),
                   ks=torch.zeros(n, dtype=torch.int32, device='cuda'), ke=ke, lengths=ke,
                   rb=torch.zeros(n, dtype=torch.int32, device='cuda'),
                   pt=torch.arange((key_count + PAGE - 1) // PAGE, device='cuda', dtype=torch.int32)[None, :],
                   page_size=PAGE, q_bf16=q, key_bf16=k, w_bf16=w, softmax_scale=scale)
        info = dict(shape=path.stem, kind='real_capture_reconstructed', rows=n, keys=key_count,
                    pairs=int(ke.long().sum()), input_source=str(path), input_sha256=sha(path), layer=layer,
                    capture_geometry_sha256=geometry_sha, capture_selected_files=len(files),
                    prompt_index=prompt, segs=None,
                    reconstructed_capture_segments=[[int(pos.numel()), int(pos[0])]],
                    captured_query_rows=n, captured_forward_new_rows=int(pos.numel()),
                    captured_seq_lens=None if c.get('seq_lens') is None else c['seq_lens'].tolist(),
                    capture_quantization=a.capture_quantization, capture_key_quantization='served fused_store_index_k_cache',
                    capture_block_size=int(c['block_size']), capture_scale_fmt=c['scale_fmt'], capture_wsrc=wsrc,
                    capture_raw_gate_rounding=a.capture_raw_gate_rounding,
                    query_source='original captured pre-quant tensor', weight_source=f"captured {w.dtype}",
                    capture_gate_replay=gate_replay, missing_raw_weight_proxy=gate_proxy,
                    capture_original_raw_weights_available=not gate_proxy,
                    fp32_reference_source='original captured q/k; saved raw/normalized w times corresponding FP32 scalar',
                    coverage='all captured sampled rows; original FP8 store replayed, not saved',
                    timing_geometry='sampled query rows, full causal key history; not a full forward')
        yield inp, info
        emitted += 1
        if a.capture_limit and emitted >= a.capture_limit:
            return


def overlap(torch, reference, candidate):
    """Set intersection / valid reference-set size; -1 padding never overlaps."""
    if reference.shape != candidate.shape:
        raise ValueError(f'selection shapes differ: {reference.shape} vs {candidate.shape}')
    a = reference.sort(1).values.contiguous()
    b = candidate.sort(1).values.contiguous()
    valid = b >= 0
    duplicate = valid[:, 1:] & (b[:, 1:] == b[:, :-1])
    unique = valid.clone()
    unique[:, 1:] &= ~duplicate
    where = torch.searchsorted(a, b).clamp_max(a.shape[1] - 1)
    hit = unique & (a.gather(1, where) == b)
    denom = (a >= 0).sum(1)
    fraction = hit.sum(1).float() / denom.clamp_min(1).float()
    fraction = torch.where(denom == 0, (valid.sum(1) == 0).float(), fraction)
    v = fraction.cpu()
    hits = hit.sum(1)
    # Integer histograms retain the exact pooled distribution; averaging per-file
    # p1 values would not give the p1 of all captured rows.
    code, count = torch.unique(denom * (TOPK + 1) + hits, return_counts=True)
    histogram = [[int(x) // (TOPK + 1), int(x) % (TOPK + 1), int(n)]
                 for x, n in zip(code.cpu().tolist(), count.cpu().tolist())]
    return dict(min=float(v.min()), p1=float(torch.quantile(v, 0.01)), mean=float(v.mean()),
                rows=v.numel(), exact_set_rows=int((v == 1).sum()),
                intersection_histogram=histogram,
                rows_with_duplicate_slots=int(duplicate.any(1).sum()),
                min_reference_valid=int(denom.min()), max_reference_valid=int(denom.max()),
                candidate_valid_min=int(valid.sum(1).min()), candidate_valid_max=int(valid.sum(1).max()))


class CaptureOverlapCollector:
    """Exact row-weighted aggregate; keeps integer hit/denominator histograms."""
    def __init__(self):
        self.groups = {}

    def add(self, info, arm, reference, metrics):
        proxy = bool(info.get('missing_raw_weight_proxy'))
        raw_available = info.get('capture_original_raw_weights_available', not proxy)
        categories = [('all', 'all'), ('gate_source', 'raw_saved' if raw_available else 'normalized_saved'),
                      ('layer', info['layer']), ('prompt', str(info['prompt_index'])),
                      ('geometry', info['capture_geometry_sha256'])]
        for category, name in categories:
            key = category, name, arm, reference
            state = self.groups.setdefault(key, dict(hist=collections.Counter(), chunks=0, proxy_chunks=0,
                                                    duplicates=0, files=[]))
            state['chunks'] += 1
            state['proxy_chunks'] += int(proxy)
            state['duplicates'] += metrics['rows_with_duplicate_slots']
            state['files'].append(info['shape'])
            for denom, hits, count in metrics['intersection_histogram']:
                if denom == 0:
                    raise ValueError('captured overlap aggregate requires positive causal key counts')
                state['hist'][(denom, hits)] += count

    def emit(self, report):
        for (category, name, arm, reference), state in sorted(self.groups.items()):
            values = sorted((hits / denom, count) for (denom, hits), count in state['hist'].items())
            n = sum(count for _, count in values)
            target = 0.01 * (n - 1)
            lo, hi = int(target), min(int(target) + 1, n - 1)
            cumulative, vlo, vhi = 0, None, None
            for value, count in values:
                if vlo is None and lo < cumulative + count:
                    vlo = value
                if vhi is None and hi < cumulative + count:
                    vhi = value
                cumulative += count
            report.emit('overlap_aggregate', category=category, group=name, arm=arm, reference=reference,
                        rows=n, chunks=state['chunks'], proxy_chunks=state['proxy_chunks'],
                        missing_raw_weight_proxy=bool(state['proxy_chunks']),
                        min=values[0][0], p1=vlo + (vhi - vlo) * (target - lo),
                        mean=sum(value * count for value, count in values) / n,
                        rows_with_duplicate_slots=state['duplicates'],
                        aggregation='all per-row integer intersections pooled; linear p1; no averaging of per-file p1',
                        input_shapes=state['files'])


def fp32_exact_topk(torch, inp, rows, row_chunk=64, key_chunk=16384):
    """Chunked p3_ref score; no TF32, stable ties prefer smaller logical column.

    The reference compares pre-quant BF16 data, so it intentionally includes both
    FP8 input quantization error and V1's additional key re-encoding error. It is
    a float32 reference, not a float64 ideal and not the served MMA emulation.
    """
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        q = inp['q_bf16'].float()
        k = inp['key_bf16'].float()
        w = inp['w_bf16'].float() * inp['softmax_scale']
        out = torch.full((rows.numel(), TOPK), -1, dtype=torch.int32, device=q.device)
        # The CPU metadata only bounds reference work; it is never part of a timed arm.
        ks_cpu, ke_cpu = inp['ks'].cpu(), inp['ke'].cpu()
        for start in range(0, rows.numel(), row_chunk):
            rr = rows[start:start + row_chunk]
            rr_cpu = rr.cpu()
            low = int(ks_cpu[rr_cpu].min())
            high = int(ke_cpu[rr_cpu].max())
            best_v = torch.empty((rr.numel(), 0), device=q.device, dtype=torch.float32)
            best_i = torch.empty((rr.numel(), 0), device=q.device, dtype=torch.int64)
            for base in range(low, high, key_chunk):
                end = min(base + key_chunk, high)
                col = torch.arange(base, end, device=q.device, dtype=torch.int64)
                score = torch.zeros((rr.numel(), end - base), dtype=torch.float32, device=q.device)
                kk = k[base:end].t()
                for head in range(H):
                    score.add_(torch.relu(q[rr, head] @ kk) * w[rr, head:head + 1])
                valid = (col[None, :] >= inp['ks'][rr, None]) & (col[None, :] < inp['ke'][rr, None])
                score.masked_fill_(~valid, float('-inf'))
                vals = torch.cat((best_v, score), dim=1)
                inds = torch.cat((best_i, col[None, :].expand(rr.numel(), -1)), dim=1)
                order = torch.argsort(vals, dim=1, descending=True, stable=True)[:, :TOPK]
                best_v, best_i = vals.gather(1, order), inds.gather(1, order)
            local = best_i - inp['ks'][rr, None]
            valid = best_v.isfinite()
            safe = torch.where(valid, local, 0).clamp_min(0)
            physical = inp['pt'][inp['rb'][rr, None].long(), (safe // inp['page_size']).long()].long()
            physical = physical * inp['page_size'] + safe % inp['page_size']
            physical.masked_fill_(~valid, -1)
            out[start:start + rr.numel(), :physical.shape[1]] = physical.to(torch.int32)
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def output_of(value):
    return value.out if hasattr(value, 'out') else value


def run_case(torch, a, report, served_module, factory, inp, info, vllm=None, timing=True, overlap_collector=None):
    served = Call(torch, served_module, inp, 'fused_indexer_topk', served=True)
    prepared = {mode: factory(inp, segs=info['segs'], mode=mode) for mode in csv(a.modes)}
    calls = {'served': served}
    for mode, port in prepared.items():
        calls[mode + '_score_select'] = port.score_select
        calls[mode + ('_key_gather' if mode == 'vport2' else '_key_encode')] = port.key_encode
        if hasattr(port, 'query_encode'):
            calls[mode + ('_weight_cast' if mode == 'vport2' else '_query_encode')] = port.query_encode
        calls[mode + '_total'] = port.total
    if vllm is not None and info['kind'] != 'real_capture_reconstructed':
        calls['vllm_original'], groups, vinfo = vllm['build'](info['shape'], info['kind'], seed=1209)
        report.emit('vllm_build', **vinfo, input_relationship='independent original harness inputs; not used for overlap')
    timing_names = csv(a.timing_arms) if a.timing_arms is not None else list(calls)
    unavailable = set(timing_names) - set(calls)
    if unavailable and 'time' in csv(a.parts) and timing:
        raise ValueError(f'requested timing arms unavailable for this case: {sorted(unavailable)}')
    report.emit('case', **info, selected_arms=list(calls), requested_modes=csv(a.modes),
                timing_arms=['served', *[name for name in timing_names if name != 'served'], 'served'])
    for mode, port in prepared.items():
        t0 = time.monotonic()
        port.total()
        torch.cuda.synchronize()
        report.emit('ready', **info, arm=mode + '_total', first_call_wall_s=time.monotonic() - t0)
    for name, fn in calls.items():
        t0 = time.monotonic()
        fn()
        torch.cuda.synchronize()
        report.emit('ready', **info, arm=name, first_call_wall_s=time.monotonic() - t0)
    if 'time' in csv(a.parts) and timing:
        timed, graphs = {}, []
        for name, fn in calls.items():
            if name != 'served' and name not in timing_names:
                continue
            if a.graph:
                timed[name], graph = graph_call(torch, fn)
                graphs.append(graph)
            else:
                timed[name] = fn
        # Bracket the complete score/convert/total block; tiny encoders do not
        # need extra full served blocks between them. Every arm still has >=3
        # full-duty rounds and the same order in each round.
        order = ['served', *[name for name in timing_names if name != 'served'], 'served']
        records = collections.defaultdict(list)
        with ClockSampler(torch) as clocks:
            for rep in range(a.reps):
                for position, name in enumerate(order):
                    warm(torch, timed[name], a.warm_s)
                    row = time_block(torch, timed[name], a.time_s)
                    clock = clocks.between(row.pop('begin'), row.pop('end'))
                    mhz = clock['clock_mhz']
                    cycles = row['ms'] * mhz * 1000 * torch.cuda.get_device_properties(0).multi_processor_count / info['pairs'] if mhz else None
                    row.update(clock, cycles_per_pair_per_sm=cycles)
                    records[name].append(row)
                    report.emit('timing', **info, arm=name, rep=rep, order_position=position,
                                execution='cuda_graph' if a.graph else 'eager', **row)
        for name, records_for_arm in records.items():
            ms = [r['ms'] for r in records_for_arm]
            metric = lambda key: statistics.median(v) if (v := [r[key] for r in records_for_arm if r.get(key) is not None]) else None
            report.emit('summary', **info, arm=name, reps=len(ms), independent_rounds=a.reps,
                        median_ms=statistics.median(ms), min_ms=min(ms), max_ms=max(ms), spread_ms=max(ms) - min(ms),
                        median_cycles_per_pair_per_sm=metric('cycles_per_pair_per_sm'),
                        median_clock_mhz=metric('clock_mhz'), median_power_w=metric('power_w'),
                        power_limit_w=metric('power_limit_w'), execution='cuda_graph' if a.graph else 'eager',
                        all_repetition_ms=ms)
        served_values = [r['ms'] for r in records['served']]
        baseline = statistics.median(served_values)
        for mode in prepared:
            if mode + '_total' not in records:
                continue
            vals = [r['ms'] for r in records[mode + '_total']]
            med = statistics.median(vals)
            tied = max(min(served_values), min(vals)) <= min(max(served_values), max(vals))
            gain = 3 * (baseline - med)
            report.emit('comparison', **info, arm=mode, relative_to_served=med / baseline,
                        verdict='tied' if tied else ('faster' if med < baseline else 'slower'),
                        layer_gain_ms=baseline - med, stage_forward_gain_ms_estimate=gain,
                        stage_period_126ms_improvement_pct_estimate=100 * gain / 126.04,
                        stage_period_134ms_improvement_pct_estimate=100 * gain / 134.40,
                        stage_estimate_basis='3 DSA layers per PP stage; excludes integration interactions; accuracy pending')
    if 'numerics' in csv(a.parts):
        total_rows = inp['q'].shape[0]
        if a.numerics_row_limit and a.numerics_row_limit < total_rows:
            rows = torch.linspace(0, total_rows - 1, a.numerics_row_limit, device='cuda').round().long().unique()
        else:
            rows = torch.arange(total_rows, device='cuda')
        ref_served = output_of(served())[rows].clone()
        t0 = time.monotonic()
        ref_fp32 = fp32_exact_topk(torch, inp, rows, a.ref_row_chunk, a.ref_key_chunk)
        torch.cuda.synchronize()
        coverage = dict(checked_rows=rows.numel(), total_rows=total_rows, partial=rows.numel() != total_rows)
        report.emit('reference', **info, **coverage, reference='FP32 original q/k', wall_s=time.monotonic() - t0,
                    tf32=False, head_accumulation='head 0..31 sequential FP32 add', ties='smaller logical column',
                    row_chunk=a.ref_row_chunk, key_chunk=a.ref_key_chunk)
        metrics = overlap(torch, ref_fp32, ref_served)
        served_info = dict(info, missing_raw_weight_proxy=False)
        report.emit('overlap', **served_info, **coverage, arm='served', reference='FP32 original q/k', overlap=metrics)
        if overlap_collector is not None:
            overlap_collector.add(served_info, 'served', 'FP32 original q/k', metrics)
        for mode, port in prepared.items():
            got = output_of(port.total())[rows].clone()
            for refname, ref in [('served', ref_served), ('FP32 original q/k', ref_fp32)]:
                metrics = overlap(torch, ref, got)
                mode_info = dict(info, missing_raw_weight_proxy=mode == 'vport1' and info.get('missing_raw_weight_proxy', False))
                report.emit('overlap', **mode_info, **coverage, arm=mode, reference=refname, overlap=metrics,
                            i2_mx4a_comparator=[0.794, 0.791],
                            comparator_note='CHECKPOINT.md item 3; different input populations, no accuracy verdict')
                if overlap_collector is not None:
                    overlap_collector.add(mode_info, mode, refname, metrics)


def main(argv=None):
    a = parse_args(argv)
    shapes, names = shapes_for(a)
    if a.dry_run:
        print(json.dumps(dict(shapes={n: dict(segs=shapes[n], rows=sum(r for r, _ in shapes[n]), pairs=pairs_of(shapes[n])) for n in names},
                              modes=csv(a.modes), reps=a.reps, parts=csv(a.parts), factory=a.factory,
                              numerics_rows='all' if not a.numerics_row_limit else a.numerics_row_limit), indent=2))
        return 0
    import torch
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    report = Reporter(a.out)
    try:
        report.emit('environment', **device_meta(torch), cluster=a.cluster, argv=sys.argv,
                    benchmark_sha256=sha(__file__), helpers_sha256=sha(HERE / 'bench_common.py'),
                    execution='cuda_graph' if a.graph else 'eager',
                    full_duty='active operator warmup then back-to-back timed calls; inspect logged power/clock',
                    numerics_contract='set overlap; numerics-changing switch; no accuracy verdict',
                    public_op_config=dict(select2=True, sample_stride=16, rank=192))
        served_module = importlib.import_module('sglang.kernels.ops.attention.dsa.fused_indexer_topk')
        module, symbol = a.factory.split(':', 1)
        adapter = importlib.import_module(module)
        factory = getattr(adapter, symbol)
        report.emit('code', served=served_module.__file__, served_sha256=sha(served_module.__file__),
                    adapter=adapter.__file__, adapter_sha256=sha(adapter.__file__),
                    candidate_sources={str(p.name): sha(p) for p in
                                       sorted((Path(adapter.__file__).parent / '_indexer_vport').glob('*.py'))})
        vllm = None
        if a.record_original:
            from record_original import load_record
            vllm, vi = load_record(torch, shapes)
            report.emit('vllm_environment', **vi)
        elif a.vllm_hc:
            vllm, vi = load_vllm(torch, a, shapes)
            report.emit('vllm_environment', **vi)
        for name in names:
            for kind in csv(a.kinds):
                inp, info = synthetic(torch, name, shapes[name], kind, a.seed)
                run_case(torch, a, report, served_module, factory, inp, info, vllm=vllm)
                del inp
                torch.cuda.empty_cache()
        count = 0
        if a.capture_dir:
            collector = CaptureOverlapCollector()
            seen_geometry, case_wall = {}, []
            for inp, info in captured_inputs(torch, a):
                begin = time.monotonic()
                geometry = info['capture_geometry_sha256']
                timing = a.capture_time and (a.capture_timing_policy == 'all' or geometry not in seen_geometry)
                if timing:
                    seen_geometry.setdefault(geometry, info['shape'])
                info['capture_timing_policy'] = a.capture_timing_policy
                info['capture_timing_representative'] = seen_geometry.get(geometry)
                if 'numerics' in csv(a.parts) or ('time' in csv(a.parts) and timing):
                    run_case(torch, a, report, served_module, factory, inp, info, timing=timing, overlap_collector=collector)
                count += 1
                case_wall.append(time.monotonic() - begin)
                remaining = statistics.median(case_wall[-10:]) * (info['capture_selected_files'] - count)
                estimate_basis = 'last up to 10 case wall times; excludes file loading/quantization and compilation changes'
                if a.capture_time and a.capture_timing_policy == 'unique-geometry':
                    remaining = None
                    estimate_basis = 'remaining exact geometries unknown until read; use timed_unique_geometries progress'
                report.emit('capture_progress', completed_chunks=count, selected_files=info['capture_selected_files'],
                            shape=info['shape'], case_wall_s=case_wall[-1],
                            timed=timing, geometry_sha256=geometry,
                            timing_representative=seen_geometry.get(geometry),
                            timed_unique_geometries=len(seen_geometry),
                            remaining_wall_s_estimate=remaining, estimate_basis=estimate_basis)
                del inp
                torch.cuda.empty_cache()
            collector.emit(report)
            report.emit('capture_coverage', chunks=count, capture_dir=str(a.capture_dir), layers=a.capture_layers,
                        limit=a.capture_limit, partial=bool(a.capture_limit or a.capture_layers != 'all'),
                        expected_files=a.capture_expected_files, timed_geometry_representatives=seen_geometry)
        report.emit('done', rc=0, capture_chunks=count)
    except Exception as exc:
        import traceback
        report.emit('error', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
