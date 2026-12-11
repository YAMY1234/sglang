#!/usr/bin/env python3
"""Untimed V2 formula equality on the exact 24 V1 accuracy captures.

The serving Q quantizer and K-store operator reconstruct authoritative FP8
inputs. Independent torch FP32 arithmetic then models V2's BF16 rounding at
every ReLU, FMA and add, and its FP32 per-key scaling followed by BF16 rounding.
Equal final scores select the smaller logical key index, including signed zero.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from bench_common import capture_keys_served_store
from verify_gb300_v1 import selected_captures
from sglang.kernels.ops.attention.dsa.indexer_vport import prepare_bench
from sglang.kernels.ops.quantization.act_quant_triton import act_quant


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def bf(x):
    return x.to(torch.bfloat16).float()


def formula_scores(q8, k8, weights, key_scales, ends):
    """FP32 model of indexer_fp8.reduce_half/combine2/scale_logits_bf16x2.

    Q scale is folded into weights, while K scale is applied after the head
    sum. Multiplying dequantized Q/K before the ReLU would change this formula.
    """
    rows = []
    keys = k8.float()
    for start in range(0, len(q8), 8):
        query = q8[start:start + 8].float()
        dot = (query.reshape(-1, 128) @ keys.T).reshape(len(query), 32, len(keys))
        dot = bf(dot.clamp_min(0))
        accum = [torch.zeros((len(query), len(keys)), device=q8.device) for _ in range(4)]
        for h in range(32):
            # A BF16 product is exact in FP32; addcmul then one BF16 conversion
            # models fma.rn.bf16, without an intermediate BF16 product rounding.
            accum[h % 4] = bf(torch.addcmul(
                accum[h % 4], dot[:, h], weights[start:start + 8, h, None]))
        score = bf(bf(accum[0] + accum[2]) + bf(accum[1] + accum[3]))
        score = bf(score * key_scales[None, :])
        score.masked_fill_(torch.arange(len(keys), device=q8.device)[None, :] >=
                           ends[start:start + 8, None], -torch.inf)
        rows.append(score)
    return torch.cat(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('SGLANG_K31_IDX_V2_GB300') != '1':
        raise ValueError('requires SGLANG_K31_IDX_V2_GB300=1')
    if os.environ.get('SGLANG_K31_IDX_V1_GB300') == '1':
        raise ValueError('unset V1 GB300 switch: V2 keeps the original eight-row plan')
    manifest_path = Path(__file__).with_name('v1acc-capture-manifest.json')
    manifest = json.loads(manifest_path.read_text())
    selected = selected_captures(args.capture_dir)
    names = [path.name for path, _, _, _ in selected]
    if names != [row['name'] for row in manifest['captures']]:
        raise ValueError('capture selection differs from the frozen V1 proof')
    # Verify all file identities before evaluating V2, not just the filenames.
    for (path, history, keys, rows), expected in zip(selected, manifest['captures']):
        if (sha256(path) != expected['sha256'] or keys != expected['keys'] or
                rows != expected['rows'] or [h.name for h in history] != expected['history']):
            raise ValueError(f'capture bytes/geometry differ from V1: {path}')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    assert torch.cuda.get_device_capability() == (10, 3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', buffering=1) as stream:
        def emit(event, **kwargs):
            row = dict(event=event, utc=time.time(), **kwargs)
            stream.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)

        emit('selection', gpu=torch.cuda.get_device_name(), cc=list(torch.cuda.get_device_capability()),
             torch=torch.__version__, manifest_sha256=sha256(manifest_path),
             v1_evidence_sha256=manifest['v1_evidence_sha256'],
             files=[dict(path=str(p), history=[str(h) for h in hs], keys=n, rows=r)
                    for p, hs, n, r in selected],
             ties='score descending then smaller logical key index; -0 equals +0',
             timing_claim=False)
        total_rows = 0
        for capture_index, (path, history, n, _) in enumerate(selected):
            captures = [torch.load(h, map_location='cpu', weights_only=False, mmap=True) for h in history]
            captured = captures[-1]
            q = captured['query'].cuda().contiguous()
            raw_k = torch.cat([c['key'] for c in captures]).cuda().contiguous()
            raw_w = captured['w'].cuda().contiguous()
            if raw_w.dtype != torch.bfloat16:
                raise ValueError('K3.1 served NoPE head gate must be captured BF16')
            q8, qs = act_quant(q, int(captured['block_size']), captured['scale_fmt'])
            k8, ks = capture_keys_served_store(torch, raw_k)
            # K3.1's served _bf16_head_gate rounds normalization in BF16,
            # then multiplies by Q scale and softmax scale in FP32, in order.
            normalized = bf(raw_w.float() * float(captured['n_heads'])**-.5)
            w32 = (normalized.unsqueeze(-1) * qs * float(captured['softmax_scale'])).reshape(-1, 32)
            wref = bf(w32)
            ends = (captured['positions'].reshape(-1)[captured['rows'].long()] + 1).cuda().int()
            rows = len(q)
            informative_rows = int((ends > 2048).sum())
            if not informative_rows:
                raise ValueError(f'no indexer-sensitive rows in {path}')
            inp = dict(q_bf16=q, q=q8.contiguous(), w32=w32.contiguous(), kv=k8, sc=ks,
                       ks=torch.zeros(rows, device='cuda', dtype=torch.int32), ke=ends,
                       rb=torch.zeros(rows, device='cuda', dtype=torch.int32),
                       pt=torch.arange((n + 63)//64, device='cuda', dtype=torch.int32)[None, :])
            call = prepare_bench(inp, mode='vport2')
            got = call.total()
            torch.cuda.synchronize()
            encoding = dict(q=torch.equal(q8.view(torch.uint8), call.q.view(torch.uint8)),
                            k=torch.equal(k8.view(torch.uint8), call.keys[:n].view(torch.uint8)),
                            ks=torch.equal(ks, call.sf[:n]), w=torch.equal(wref, call.w.float()))
            score = formula_scores(q8, k8, wref, ks, ends)
            ranked = torch.argsort(score, descending=True, stable=True, dim=1)[:, :2048]
            valid = torch.arange(2048, device='cuda')[None, :] < ends[:, None]
            ref = torch.where(valid, ranked, -1).int()
            equal_rows = (got.sort(1).values == ref.sort(1).values).all(1)
            boundary = score.gather(1, ranked[:, -1:])
            tie_counts = ((score == boundary) & torch.isfinite(score)).sum(1)
            tie_rows = ((tie_counts > 1) & (ends > 2048)).nonzero().flatten()
            above_counts = (score > boundary).sum(1)
            boundary_ties = [dict(sample_row=row, query_position=end - 1,
                                  score=value, tied_keys=count, keys_above=above,
                                  selected_from_tie=2048 - above)
                             for row, end, value, count, above in zip(
                                 tie_rows.tolist(), ends[tie_rows].tolist(),
                                 boundary[tie_rows, 0].tolist(), tie_counts[tie_rows].tolist(),
                                 above_counts[tie_rows].tolist())]
            mismatched = (~equal_rows).nonzero().flatten().tolist()
            emit('capture', path=str(path), sha256=sha256(path), rows=rows, keys=n,
                 informative_rows=informative_rows, min_keys=int(ends.min()), max_keys=int(ends.max()),
                 encoding=encoding, exact_set_rows=int(equal_rows.sum()), mismatch_rows=mismatched,
                 boundary_tie_rows=int(((tie_counts > 1) & (ends > 2048)).sum()),
                 boundary_tie_max=int(tie_counts.max()), set_rule='lower logical index wins equal score',
                 boundary_ties=boundary_ties,
                 q_source='captured BF16 replayed through served act_quant_triton',
                 k_source='captured BF16 replayed through served fused_store_index_k_cache',
                 formula='raw FP8 dot -> BF16 ReLU -> four BF16 FMA chains -> BF16 (a0+a2)+(a1+a3) -> FP32 K scale -> BF16')
            if not all(encoding.values()) or mismatched:
                torch.save(dict(got=got.cpu(), ref=ref.cpu(), ends=ends.cpu(), scores=score.cpu(),
                                encoding=encoding), args.out.with_suffix('.failure.pt'))
                emit('done', verdict='BLOCKED', reason='V2 differs from torch formula',
                     captures=capture_index, rows=total_rows)
                raise SystemExit(1)
            total_rows += rows
            del captures, captured, q, raw_k, raw_w, call, score, got, q8, k8
        emit('done', verdict='PASS', captures=len(selected), rows=total_rows, rubin_equality='OPEN')
        with args.out.with_name('PASS.json').open('x') as marker:
            json.dump(dict(event='done', verdict='PASS', utc=time.time(), captures=len(selected),
                           rows=total_rows, evidence=str(args.out), rubin_equality='OPEN'), marker)
            marker.write('\n')


if __name__ == '__main__':
    main()
