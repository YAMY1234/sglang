#!/usr/bin/env python3
"""GB300 V1 formula check on captured BF16 inputs; no performance claim.

The served FP8 K store is replayed with bench_common's serving store operator.
The independent torch model then quantizes that dequantized FP8 K and BF16 Q.
It emulates indexer.py's four BF16 FMA chains and lower-key-index tie rule.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from bench_common import capture_keys_served_store
from sglang.kernels.ops.attention.dsa.indexer_vport import prepare_bench


def mxfp4(x):
    """Independent FP32 UE8M0/E2M1 RNE model, including even-code ties."""
    shape = x.shape
    blocks = x.float().reshape(-1, 32)
    exponent = torch.ceil(torch.log2(blocks.abs().amax(1).clamp_min(6 * 2.0**-126) / 6))
    exponent = exponent.clamp(-127, 127)
    scale = torch.exp2(exponent)
    y = blocks / scale[:, None]
    mag = y.abs()
    code = torch.zeros_like(mag, dtype=torch.uint8)
    for i, mid in enumerate((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        code += ((mag > mid) | ((mag == mid) & (i % 2 == 1))).to(torch.uint8)
    code |= torch.signbit(y).to(torch.uint8) * 8
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=x.device)
    values = levels[(code & 7).long()] * torch.where((code & 8) != 0, -1., 1.)
    decoded = (values * scale[:, None]).reshape(shape)
    code = code.reshape(*shape[:-1], shape[-1])
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    scales = (exponent + 127).to(torch.uint8).reshape(*shape[:-1], shape[-1] // 32)
    return decoded, packed, scales


def bf(x):
    return x.to(torch.bfloat16).float()


def formula_scores(q, k, w, ends):
    rows = []
    for start in range(0, len(q), 8):
        query = q[start:start + 8]
        dot = (query.reshape(-1, 128) @ k.T).reshape(len(query), 32, len(k))
        dot = bf(dot.clamp_min(0))
        accum = [torch.zeros((len(query), len(k)), device=q.device) for _ in range(4)]
        for h in range(32):
            accum[h % 4] = bf(torch.addcmul(accum[h % 4], dot[:, h], w[start:start + 8, h, None]))
        score = bf(bf(accum[0] + accum[2]) + bf(accum[1] + accum[3]))
        score.masked_fill_(torch.arange(len(k), device=k.device)[None, :] >= ends[start:start + 8, None], -torch.inf)
        rows.append(score)
    return torch.cat(rows)


def selected_captures(root):
    # Selection is metadata-only and completed before any V1 evaluation.
    groups = {}
    for path in sorted(root.glob('L??-[0-9]*.pt'), key=lambda p: (p.name[:3], int(p.stem.rsplit('-', 1)[1]))):
        groups.setdefault(path.name[:3], []).append(path)
    chosen = []
    for layer, paths in sorted(groups.items()):
        history, count = [], 0
        for path in paths:
            c = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            pos = c['positions'].reshape(-1).long()
            if int(pos[0]) == 0:
                history, count = [], 0
            if not torch.equal(pos, torch.arange(count, count + len(pos))):
                raise ValueError(f'capture history gap: {path}')
            history.append(path)
            count += len(pos)
            if c['query'].shape[0] and c.get('wsrc') == 'weights_raw':
                if c['query'].dtype != torch.bfloat16:
                    raise ValueError(f'non-BF16 captured query: {path}')
                chosen.append((path, list(history), count, len(c['query'])))
                break
        else:
            raise ValueError(f'no saved raw-gate query in layer {layer}')
    if not chosen:
        raise ValueError('no captures')
    return chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--capture-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--expected-captures', type=int, default=24)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    assert torch.cuda.get_device_capability() == (10, 3)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('w', buffering=1) as stream:
        def emit(event, **kw):
            row = dict(event=event, utc=time.time(), **kw)
            stream.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)
        selected = selected_captures(a.capture_dir)
        if len(selected) != a.expected_captures:
            raise ValueError(f'expected {a.expected_captures} layer captures, got {len(selected)}')
        emit('selection', gpu=torch.cuda.get_device_name(), cc=list(torch.cuda.get_device_capability()),
             torch=torch.__version__, files=[dict(path=str(f), history=[str(h) for h in hs], keys=n, rows=r) for f, hs, n, r in selected],
             ties='score descending then smaller logical key index', timing_claim=False)
        total_rows = 0
        for capture_index, (path, history, n, _) in enumerate(selected):
            captures = [torch.load(h, map_location='cpu', weights_only=False, mmap=True) for h in history]
            c = captures[-1]
            q = c['query'].cuda().contiguous()
            raw_k = torch.cat([h['key'] for h in captures]).cuda().contiguous()
            raw_w = c['w'].cuda().contiguous()
            k8, scale8 = capture_keys_served_store(torch, raw_k)
            ends = (c['positions'].reshape(-1)[c['rows'].long()] + 1).cuda().int()
            rows = len(q)
            informative_rows = int((ends > 2048).sum())
            if not informative_rows:
                raise ValueError(f'no indexer-sensitive rows in {path}')
            inp = dict(q_bf16=q, w_bf16=raw_w,
                       softmax_scale=float(c['softmax_scale']) * float(c['n_heads'])**-.5,
                       kv=k8, sc=scale8,
                       ks=torch.zeros(rows, device='cuda', dtype=torch.int32), ke=ends,
                       rb=torch.zeros(rows, device='cuda', dtype=torch.int32),
                       pt=torch.arange((n + 63)//64, device='cuda', dtype=torch.int32)[None, :])
            call = prepare_bench(inp)
            got = call.total()
            torch.cuda.synchronize()
            qref, qp, qs = mxfp4(q)
            kref, kp, ks = mxfp4(k8.float() * scale8[:, None])
            wref = bf(raw_w.to(torch.bfloat16).float() * inp['softmax_scale'])
            encoding = dict(q=torch.equal(qp, call.q), qs=torch.equal(qs, call.qsf.view(torch.uint8).reshape(rows, 32, 4)),
                            k=torch.equal(kp, call.keys[:n]), ks=torch.equal(ks, call.sf[:n]), w=torch.equal(wref, call.w.float()))
            score = formula_scores(qref, kref, wref, ends)
            ranked = torch.argsort(score, descending=True, stable=True, dim=1)[:, :2048]
            valid = torch.arange(2048, device='cuda')[None, :] < ends[:, None]
            ref = torch.where(valid, ranked, -1).int()
            equal_rows = (got.sort(1).values == ref.sort(1).values).all(1)
            boundary = score.gather(1, ranked[:, -1:])
            tie_counts = ((score == boundary) & torch.isfinite(score)).sum(1)
            mismatched = (~equal_rows).nonzero().flatten().tolist()
            emit('capture', path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 rows=rows, keys=n, informative_rows=informative_rows, min_keys=int(ends.min()), max_keys=int(ends.max()), encoding=encoding,
                 exact_set_rows=int(equal_rows.sum()), mismatch_rows=mismatched,
                 boundary_tie_rows=int(((tie_counts > 1) & (ends > 2048)).sum()),
                 boundary_tie_max=int(tie_counts.max()),
                 set_rule='lower logical index wins equal score',
                 k_source='captured BF16 replayed through served FP8 store, then V1 MXFP4 re-encode')
            if not all(encoding.values()) or mismatched:
                torch.save(dict(got=got.cpu(), ref=ref.cpu(), ends=ends.cpu(), scores=score.cpu(), encoding=encoding), a.out.with_suffix('.failure.pt'))
                emit('done', verdict='BLOCKED', reason='V1 differs from torch formula', captures=capture_index, rows=total_rows)
                raise SystemExit(1)
            total_rows += rows
            del captures, c, q, raw_k, raw_w, call, score, got, qref, kref
        emit('done', verdict='PASS', captures=len(selected), rows=total_rows, rubin_equality='OPEN')
        a.out.with_name('PASS.json').write_text(json.dumps(dict(event='done', verdict='PASS', utc=time.time(), captures=len(selected), rows=total_rows, evidence=str(a.out), rubin_equality='OPEN')) + '\n')


if __name__ == '__main__':
    main()
