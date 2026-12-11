#!/usr/bin/env python3
"""Untimed exact-source V2 capture export, then CPU cross-GPU set comparison.

The native call is executed once per capture. For L59 only, a Python wrapper
retains the existing publish candidate tensor until after total() completes.
No kernel, argument, threshold, stream synchronization, or arithmetic changes.
Formula disagreement is diagnostic and never stops the 24-capture export.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import time


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def bf16_value(bits):
    return struct.unpack('<f', struct.pack('<I', (int(bits) & 65535) << 16))[0]


def bf(x):
    import torch
    return x.to(torch.bfloat16).float()


def tensor_sha256(tensor):
    import torch
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def formula_scores(q8, k8, weights, key_scales, ends, diagnostic=None):
    import torch
    rows = []
    keys = k8.float()
    for start in range(0, len(q8), 8):
        query = q8[start:start + 8].float()
        dot = (query.reshape(-1, 128) @ keys.T).reshape(len(query), 32, len(keys))
        if diagnostic is not None and start <= 103 < start + len(query):
            diagnostic['fp32_full_shape_raw_dot'] = {
                str(key): dot[103 - start, :, key].cpu().tolist() for key in [7521, 6494]}
        dot = bf(dot.clamp_min(0))
        accum = [torch.zeros((len(query), len(keys)), device=q8.device) for _ in range(4)]
        for h in range(32):
            accum[h % 4] = bf(torch.addcmul(
                accum[h % 4], dot[:, h], weights[start:start + 8, h, None]))
        score = bf(bf(accum[0] + accum[2]) + bf(accum[1] + accum[3]))
        score = bf(score * key_scales[None, :])
        score.masked_fill_(torch.arange(len(keys), device=q8.device)[None, :] >=
                           ends[start:start + 8, None], -torch.inf)
        rows.append(score)
    return torch.cat(rows)


def candidate_row(cand, row, pidx):
    """Decode the native PUBLISH buffer, including signed BF16 scores."""
    words = cand.reshape(-1, pidx.REGION)[row].cpu().tolist()
    scores = {}
    counts = words[:pidx.TILE]
    for lane, count in enumerate(counts):
        if count >= pidx.SLOTS:
            raise ValueError(f'target row candidate overflow: lane {lane} count {count}')
        for slot in range(count):
            word = words[(slot + 1) * pidx.TILE + lane] & 0xffffffff
            key = (word >> 16) * pidx.TILE + 4 * (lane % 32) + lane // 32
            if key in scores:
                raise ValueError(f'duplicate native candidate key {key}')
            scores[key] = bf16_value(word)
    return scores, counts


def target_diagnostics(q8, k8, wref, ks, score, got, cand, row_bin, pidx, ends, items, formula_debug):
    import torch
    row = 103
    native, counts = candidate_row(cand, row, pidx)
    end = int(ends[row])
    if sorted(native) != list(range(end)):
        raise ValueError('target native publish did not retain every causal key')
    keys = [7521, 6494]
    # This is an exact two-key dot diagnostic: E4M3 products/sums of 128 terms
    # are represented exactly in FP64. It does not substitute for native scores.
    query64 = q8[row].double()
    key64 = k8.float()[keys].double()
    dot64 = query64 @ key64.T
    dot32 = q8[row].float() @ k8.float()[keys].T
    target = []
    for col, key in enumerate(keys):
        vals = bf(dot64[:, col].clamp_min(0)).float()
        acc = [torch.zeros((), device=q8.device) for _ in range(4)]
        trace = []
        for h in range(32):
            acc[h % 4] = bf(torch.addcmul(acc[h % 4], vals[h], wref[row, h]))
            trace.append(float(acc[h % 4]))
        exact_dot_formula = bf(bf(bf(acc[0] + acc[2]) + bf(acc[1] + acc[3])) * ks[key])
        acc64 = [torch.zeros((), dtype=torch.float64, device=q8.device) for _ in range(4)]
        trace64 = []
        for h in range(32):
            acc64[h % 4] = (acc64[h % 4] + vals[h].double() * wref[row, h].double()).to(torch.bfloat16).double()
            trace64.append(float(acc64[h % 4]))
        exact_fma_formula = bf(bf(bf(acc64[0] + acc64[2]) + bf(acc64[1] + acc64[3])) * ks[key])
        target.append(dict(key=key, native_score=native[key],
                           formula_score=float(score[row, key]),
                           native_selected=bool((got[row] == key).any()),
                           exact_fp64_dot_formula_score=float(exact_dot_formula),
                           torch_fp64_dot_and_bf16_fma_score=float(exact_fma_formula),
                           fp64_raw_dot=dot64[:, col].tolist(),
                           fp32_two_key_raw_dot=dot32[:, col].tolist(),
                           fp32_full_shape_raw_dot=formula_debug['fp32_full_shape_raw_dot'][str(key)],
                           q8_values=query64.tolist(), k8_values=key64[col].tolist(),
                           bf16_relu_from_exact_dot=vals.tolist(),
                           bf16_weights=wref[row].tolist(),
                           exact_dot_fma_chain_trace=trace,
                           fp64_dot_torch_fp64_conversion_chain_trace=trace64,
                           key_scale=float(ks[key])))
    native_ranked = sorted(native, key=lambda key: (-native[key], key))[:2048]
    actual = sorted(int(k) for k in got[row].tolist() if k >= 0)
    native_set = set(native_ranked)
    actual_set = set(actual)
    native_boundary = native[native_ranked[-1]]
    return dict(sample_row=row, causal_end=end,
                score_source='unchanged native PUBLISH candidate buffer retained after total()',
                native_candidate_count=len(native), candidate_lane_min=min(counts),
                candidate_lane_max=max(counts), row_bin=row_bin[3 * row:3 * row + 3].cpu().tolist(),
                plan_items=[it for it in items.cpu().tolist() if it[0] <= row < it[0] + it[1]],
                native_score_topk_equals_actual_set=native_set == actual_set,
                native_score_topk_missing=sorted(native_set - actual_set),
                native_score_topk_extra=sorted(actual_set - native_set),
                native_boundary=native_boundary,
                native_boundary_tied_keys=[k for k in sorted(native) if native[k] == native_boundary],
                keys=target), native


def run(args):
    import numpy as np
    import torch
    from bench_common import capture_keys_served_store
    from sglang.kernels.ops.attention.dsa import indexer_vport
    from sglang.kernels.ops.quantization.act_quant_triton import act_quant

    expected_cc = {'rubin': (10, 7), 'gb300': (10, 3)}[args.arm]
    if torch.cuda.get_device_capability() != expected_cc:
        raise ValueError(f'{args.arm} requires {expected_cc}')
    if os.environ.get('SGLANG_K31_IDX_V1_GB300') == '1':
        raise ValueError('V1 switch changes shared geometry; it must be unset')
    if args.arm == 'gb300' and os.environ.get('SGLANG_K31_IDX_V2_GB300') != '1':
        raise ValueError('GB300 requires SGLANG_K31_IDX_V2_GB300=1')
    manifests = json.loads(args.source_manifest.read_text())
    expected = manifests[args.arm]
    source_root = Path(indexer_vport.__file__).resolve().parents[6]
    source_hashes = {}
    for rel, digest in expected['files'].items():
        path = source_root / rel
        actual = sha256(path)
        if actual != digest:
            raise ValueError(f'not exact {expected["commit"]} source: {path}: {actual} != {digest}')
        source_hashes[rel] = actual
    manifest = json.loads(args.capture_manifest.read_text())
    # Frozen order/history only. All identities are checked before any V2 call.
    for capture in manifest['captures']:
        for name in capture['history']:
            path = args.capture_dir / name
            expected_capture = next(c for c in manifest['captures'] if c['name'] == name)
            if sha256(path) != expected_capture['sha256']:
                raise ValueError(f'capture digest differs from frozen V1: {name}')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'events.jsonl').open('x', buffering=1) as stream:
        def emit(event, **kwargs):
            record = dict(event=event, utc=time.time(), arm=args.arm, **kwargs)
            stream.write(json.dumps(record) + '\n')
            print(json.dumps(record), flush=True)

        emit('selection', source_commit=expected['commit'], source_root=str(source_root),
             source_hashes=source_hashes, gpu=torch.cuda.get_device_name(),
             cc=list(expected_cc), torch=torch.__version__,
             manifest_sha256=sha256(args.capture_manifest),
             captures=[c['name'] for c in manifest['captures']], timing_claim=False,
             kernel_calls_per_capture=1, formula_mismatch_is_diagnostic=True,
             ties='score descending then smaller logical key index; signed zeros equal')
        totals = dict(captures=0, rows=0, formula_exact_set_rows=0)
        for capture in manifest['captures']:
            path = args.capture_dir / capture['name']
            captures = [torch.load(args.capture_dir / name, map_location='cpu',
                                   weights_only=False, mmap=True) for name in capture['history']]
            captured = captures[-1]
            q = captured['query'].cuda().contiguous()
            raw_k = torch.cat([c['key'] for c in captures]).cuda().contiguous()
            raw_w = captured['w'].cuda().contiguous()
            if raw_w.dtype != torch.bfloat16:
                raise ValueError('expected captured BF16 raw head gate')
            q8, qs = act_quant(q, int(captured['block_size']), captured['scale_fmt'])
            k8, ks = capture_keys_served_store(torch, raw_k)
            n, rows = len(k8), len(q)
            if (n, rows) != (capture['keys'], capture['rows']):
                raise ValueError(f'capture geometry differs: {path}')
            normalized = bf(raw_w.float() * float(captured['n_heads'])**-.5)
            w32 = (normalized.unsqueeze(-1) * qs * float(captured['softmax_scale'])).reshape(-1, 32)
            wref = bf(w32)
            ends = (captured['positions'].reshape(-1)[captured['rows'].long()] + 1).cuda().int()
            inp = dict(q_bf16=q, q=q8.contiguous(), w32=w32.contiguous(), kv=k8, sc=ks,
                       ks=torch.zeros(rows, device='cuda', dtype=torch.int32), ke=ends,
                       rb=torch.zeros(rows, device='cuda', dtype=torch.int32),
                       pt=torch.arange((n + 63)//64, device='cuda', dtype=torch.int32)[None, :])
            call = indexer_vport.prepare_bench(inp, mode='vport2')
            retained = []
            target = capture['name'] == 'L59-000000.pt'
            original_publish = call.pidx.publish
            if target:
                def retain_publish(*a, **kw):
                    value = original_publish(*a, **kw)
                    retained.append(value)
                    return value
                call.pidx.publish = retain_publish
            try:
                got = call.total()
                torch.cuda.synchronize()
            finally:
                call.pidx.publish = original_publish
            encoding = dict(q=torch.equal(q8.view(torch.uint8), call.q.view(torch.uint8)),
                            k=torch.equal(k8.view(torch.uint8), call.keys[:n].view(torch.uint8)),
                            ks=torch.equal(ks, call.sf[:n]), w=torch.equal(wref, call.w.float()))
            input_hashes = dict(q=tensor_sha256(call.q), k=tensor_sha256(call.keys[:n]),
                                ks=tensor_sha256(call.sf[:n]), w=tensor_sha256(call.w))
            if not all(encoding.values()):
                raise ValueError(f'native input encoding mismatch: {path}: {encoding}')
            formula_debug = {} if target else None
            score = formula_scores(q8, k8, wref, ks, ends, formula_debug)
            ranked = torch.argsort(score, descending=True, stable=True, dim=1)[:, :2048]
            valid = torch.arange(2048, device='cuda')[None, :] < ends[:, None]
            ref = torch.where(valid, ranked, -1).int()
            equal_rows = (got.sort(1).values == ref.sort(1).values).all(1)
            boundary = score.gather(1, ranked[:, -1:])
            tie_counts = ((score == boundary) & torch.isfinite(score)).sum(1)
            tie_rows = ((tie_counts > 1) & (ends > 2048)).nonzero().flatten().tolist()
            boundary_ties = [dict(sample_row=row, causal_end=int(ends[row]),
                                  score=float(boundary[row, 0]), tied_keys=int(tie_counts[row]),
                                  keys_above=int((score[row] > boundary[row, 0]).sum()))
                             for row in tie_rows]
            mismatch_rows = (~equal_rows).nonzero().flatten().tolist()
            diffs = []
            for row in mismatch_rows:
                actual = set(int(k) for k in got[row].tolist())
                reference = set(int(k) for k in ref[row].tolist())
                diffs.append(dict(sample_row=row, causal_end=int(ends[row]),
                                  native_only=sorted(actual - reference),
                                  formula_only=sorted(reference - actual),
                                  exchanged_formula_scores={str(k): float(score[row, k])
                                                            for k in (actual ^ reference) if k >= 0}))
            archive = args.out / (path.stem + '.npz')
            np.savez_compressed(archive, native=got.cpu().numpy(), formula=ref.cpu().numpy(),
                                causal_ends=ends.cpu().numpy())
            row_set_sha256 = [hashlib.sha256(row.tobytes()).hexdigest()
                              for row in np.sort(got.cpu().numpy(), axis=1)]
            details = None
            if target:
                if len(retained) != 1:
                    raise ValueError(f'expected one native publish buffer, got {len(retained)}')
                details, native_scores = target_diagnostics(
                    q8, k8, wref, ks, score, got, retained[0], call.plan.sp.row_bin,
                    call.pidx, ends, call.plan.sp.items, formula_debug)
                (args.out / 'L59-row103.json').write_text(json.dumps(details, indent=2) + '\n')
                np.savez_compressed(args.out / 'L59-row103-scores.npz',
                                    native=np.array([native_scores[k] for k in range(int(ends[103]))]),
                                    formula=score[103, :int(ends[103])].cpu().numpy())
            emit('capture', name=path.name, sha256=capture['sha256'], rows=rows, keys=n,
                 min_keys=int(ends.min()), max_keys=int(ends.max()), encoding=encoding,
                 input_sha256=input_hashes, native_row_set_sha256=row_set_sha256,
                 formula_boundary_ties=boundary_ties,
                 formula_exact_set_rows=int(equal_rows.sum()), formula_diffs=diffs,
                 artifact=archive.name, artifact_sha256=sha256(archive),
                 l59_row103=details)
            totals['captures'] += 1
            totals['rows'] += rows
            totals['formula_exact_set_rows'] += int(equal_rows.sum())
            del call, score, got, q8, k8, q, raw_k, raw_w, captures, captured, retained
        emit('done', verdict='EXPORTED', **totals)
        (args.out / 'COMPLETE.json').write_text(json.dumps(dict(arm=args.arm, **totals)) + '\n')


def compare(args):
    import numpy as np
    manifest = json.loads(args.capture_manifest.read_text())
    events = {}
    for label, root in [('rubin', args.rubin), ('gb300', args.gb300)]:
        complete = json.loads((root / 'COMPLETE.json').read_text())
        if complete['arm'] != label or complete['captures'] != 24 or complete['rows'] != 4608:
            raise ValueError(f'incomplete {label} export: {complete}')
        events[label] = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
        selection = events[label][0]
        if selection['manifest_sha256'] != sha256(args.capture_manifest):
            raise ValueError(f'{label} uses a different manifest')
    records, diffs, input_diffs = [], [], []
    for capture in manifest['captures']:
        name = Path(capture['name']).stem + '.npz'
        event_r = next(e for e in events['rubin'] if e.get('name') == capture['name'])
        event_g = next(e for e in events['gb300'] if e.get('name') == capture['name'])
        for label, root, event in [('rubin', args.rubin, event_r), ('gb300', args.gb300, event_g)]:
            if sha256(root / name) != event['artifact_sha256']:
                raise ValueError(f'changed {label} artifact: {name}')
        if event_r['input_sha256'] != event_g['input_sha256']:
            input_diffs.append(dict(name=capture['name'], rubin=event_r['input_sha256'],
                                   gb300=event_g['input_sha256']))
        r, g = np.load(args.rubin / name), np.load(args.gb300 / name)
        for label, archive in [('rubin', r), ('gb300', g)]:
            for array in ['native', 'formula']:
                if archive[array].shape != (capture['rows'], 2048):
                    raise ValueError(f'unexpected {label} {array} shape: {name}: {archive[array].shape}')
            if archive['causal_ends'].shape != (capture['rows'],):
                raise ValueError(f'unexpected {label} ends shape: {name}')
        if not np.array_equal(r['causal_ends'], g['causal_ends']):
            raise ValueError(f'causal ends disagree: {name}')
        same = (np.sort(r['native'], axis=1) == np.sort(g['native'], axis=1)).all(axis=1)
        fr = (np.sort(r['native'], axis=1) == np.sort(r['formula'], axis=1)).all(axis=1)
        fg = (np.sort(g['native'], axis=1) == np.sort(g['formula'], axis=1)).all(axis=1)
        formulas = (np.sort(r['formula'], axis=1) == np.sort(g['formula'], axis=1)).all(axis=1)
        records.append(dict(name=capture['name'], rows=len(same), rubin_port_equal_rows=int(same.sum()),
                            rubin_formula_equal_rows=int(fr.sum()), port_formula_equal_rows=int(fg.sum()),
                            formula_cross_gpu_equal_rows=int(formulas.sum())))
        for row in np.flatnonzero(~same):
            rs, gs = set(r['native'][row].tolist()), set(g['native'][row].tolist())
            diffs.append(dict(name=capture['name'], sample_row=int(row),
                              causal_end=int(r['causal_ends'][row]),
                              rubin_only=sorted(rs-gs), port_only=sorted(gs-rs)))
    detail = {arm: json.loads((root / 'L59-row103.json').read_text())
              for arm, root in [('rubin', args.rubin), ('gb300', args.gb300)]}
    result = dict(verdict='BLOCKED' if diffs or input_diffs else 'PASS', captures=24, rows=4608,
                  exact_rows=sum(r['rubin_port_equal_rows'] for r in records),
                  rule='PASS iff exact native top-2048 sets agree on all rows of all 24 captures',
                  per_capture=records, row_diffs=diffs, input_diffs=input_diffs, l59_row103=detail,
                  formula_is_diagnostic_only=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'l59_row103'}, indent=2))
    if not diffs and not input_diffs:
        args.out.with_name('PASS.json').write_text(json.dumps(dict(
            event='done', verdict='PASS', utc=time.time(), evidence=str(args.out),
            evidence_sha256=sha256(args.out), captures=24, rows=4608)) + '\n')
    return int(bool(diffs or input_diffs))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    run_p = sub.add_parser('run')
    run_p.add_argument('--arm', choices=['rubin', 'gb300'], required=True)
    run_p.add_argument('--capture-dir', type=Path, required=True)
    run_p.add_argument('--source-manifest', type=Path, default=Path(__file__).with_name('v2-cross-gpu-sources.json'))
    run_p.add_argument('--out', type=Path, required=True)
    compare_p = sub.add_parser('compare')
    compare_p.add_argument('--rubin', type=Path, required=True)
    compare_p.add_argument('--gb300', type=Path, required=True)
    compare_p.add_argument('--out', type=Path, required=True)
    for p in (run_p, compare_p):
        p.add_argument('--capture-manifest', type=Path, default=Path(__file__).with_name('v1acc-capture-manifest.json'))
    args = parser.parse_args()
    raise SystemExit(run(args) if args.command == 'run' else compare(args))


if __name__ == '__main__':
    main()
