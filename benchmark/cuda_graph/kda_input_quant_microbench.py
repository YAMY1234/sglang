#!/usr/bin/env python3
"""KDA same-precision small-projection screen, with the served wide GEMM intact."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import time


def log(msg):
    print(time.strftime('%H:%M:%SZ', time.gmtime()), msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--args', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rows', default='6,504,564,576,672')
    ap.add_argument('--copies', type=int, default=9)
    ap.add_argument('--calls', type=int, default=69)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--replays', type=int, default=9)
    ap.add_argument('--trace-only', action='store_true')
    a = ap.parse_args()
    import torch
    import flashinfer
    from functools import lru_cache
    from flashinfer.gemm import gemm_base
    from safetensors import safe_open
    from flashinfer.autotuner import autotune
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.runtime_context import SpawnRanks, publish
    from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
    sa = prepare_server_args(['--model-path', a.model] + shlex.split(Path(a.args).read_text()) +
                             ['--nnodes', '4', '--node-rank', '0', '--dist-init-addr', '127.0.0.1:29651'])
    publish(sa, role='scheduler', ranks=SpawnRanks(world_rank=0, gpu_id=0))
    initialize_bf16_gemm_config()
    # Keep the wide M564/M576 kernel seen in the accepted owner94 traces.
    wide_tactic = ((512, 256), (4, 1), True, 256)
    original_runner = gemm_base._cute_dsl_gemm_mxfp8_sm107_runner
    @lru_cache(maxsize=2)
    def fixed_wide_runner(out_dtype):
        runner = original_runner(out_dtype)
        original_forward = runner.forward
        def forward(inputs, tactic=None, do_preparation=False, **kwargs):
            x, w = inputs[:2]
            if x.shape[0] in (564, 576) and (w.shape[1], x.shape[1]) == (12288, 7168):
                tactic = wide_tactic
            return original_forward(inputs, tactic=tactic, do_preparation=do_preparation, **kwargs)
        runner.forward = forward
        return runner
    gemm_base._cute_dsl_gemm_mxfp8_sm107_runner = fixed_wide_runner
    from sglang.srt.layers.quantization import fp8_utils, unquant
    from sglang.srt.models.kimi_k3_basisb import _BasisBMxfp8Config, _BasisBMxfp8LinearMethod
    from sglang.srt.models import kimi_k3
    from sglang.kernels.ops.gemm import cutedsl_bf16_gemm as cg
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
    cg.register_tgv_m_ranges(kimi_k3._K31_TGV_M_RANGES)
    cg.register_tgv_m_ranges(kimi_k3._k31_sm107_tables()[0])
    method = _BasisBMxfp8LinearMethod(_BasisBMxfp8Config())
    assert method.mxfp8_dense_backend.is_flashinfer_cutedsl(), method.mxfp8_dense_backend
    torch.cuda.set_device(0)
    torch.manual_seed(20261130)
    index = json.loads(Path(a.model, 'model.safetensors.index.json').read_text())['weight_map']
    ids = sorted(int(k.split('.layers.')[1].split('.')[0]) for k in index if k.endswith('.self_attn.f_a_proj.weight'))[:a.copies]
    assert len(ids) == a.copies

    def weight(layer, op, shard=True):
        key = f'language_model.model.layers.{layer}.self_attn.{op}.weight'
        with safe_open(str(Path(a.model, index[key])), framework='pt', device='cpu') as sf:
            t = sf.get_tensor(key)
        assert t.dtype == torch.bfloat16, (key, t.dtype)
        if shard:
            t = t[:t.shape[0] // 4]
        return t.to('cuda').contiguous()

    def mx(w):
        n, k = w.shape
        layer = torch.nn.Module()
        layer.tp_group = None
        layer.deepgemm_mxfp8_input = False
        with torch.device('cuda'):
            method.create_weights(layer, input_size_per_partition=k, output_partition_sizes=[n],
                                  input_size=k, output_size=n, params_dtype=torch.bfloat16, weight_loader=None)
        layer.weight.data.copy_(w)
        method.process_weights_after_loading(layer)
        return layer

    weights = []
    for lid in ids:
        q = mx(torch.cat([weight(lid, p) for p in ('q_proj', 'k_proj', 'v_proj', 'g_proj')]))
        fa, b, fb = mx(weight(lid, 'f_a_proj', False)), mx(weight(lid, 'b_proj')), weight(lid, 'f_b_proj')
        merged = torch.nn.Module()
        merged.weight = torch.nn.Parameter(torch.cat([fa.weight.view(torch.uint8), b.weight.view(torch.uint8)]).view(torch.float8_e4m3fn), requires_grad=False)
        merged.weight_scale_inv = torch.nn.Parameter(torch.cat([fa.weight_scale_inv, b.weight_scale_inv]), requires_grad=False)
        merged.output_size_per_partition = 256
        merged.deepgemm_mxfp8_input = False
        method._process_mxfp8_linear_weight_scale(merged)
        assert torch.equal(merged.weight[:128].view(torch.uint8), fa.weight.view(torch.uint8))
        assert torch.equal(merged.weight[128:].view(torch.uint8), b.weight.view(torch.uint8))
        assert torch.equal(merged.weight_scale_inv[:128], fa.weight_scale_inv)
        assert torch.equal(merged.weight_scale_inv[128:], b.weight_scale_inv)
        weights.append((q, b, fa, fb, merged))
        log(f'loaded layer={lid} q={tuple(q.weight.shape)} b={tuple(b.weight.shape)} fa={tuple(fa.weight.shape)} fb={tuple(fb.shape)}')
    rec = dict(torch=torch.__version__, flashinfer=flashinfer.__version__, device=torch.cuda.get_device_name(),
               source=fp8_utils.__file__, source_sha256=hashlib.sha256(Path(fp8_utils.__file__).read_bytes()).hexdigest(),
               layers=ids, copies=a.copies, calls=a.calls, rounds=a.rounds, replays=a.replays,
               weight_bytes=sum(t.numel()*t.element_size() for ws in weights for mod in (ws[0], ws[1], ws[2], ws[4]) for t in (mod.weight, mod.weight_scale_inv, mod.weight_scale_inv_swizzled)) + sum(w[3].numel()*2 for w in weights),
               inputs='real checkpoint weights; deterministic random BF16 activations; captured serving inputs pending',
               tolerance=dict(atol=0.001, rtol=0.01, relative_l2=0.002), shapes={})
    rec['wide_tactic_564_576'] = wide_tactic
    alt = torch.cuda.Stream()
    arms = ['base', 'reuse_side', 'reuse_all', 'merge_side', 'merge_all']

    def quant(x):
        return Mxfp8SwizzledInput(*fp8_utils.flashinfer_mxfp8_quantize(x, True, 32))

    def run(x, i, arm, fork=True):
        q, b, fa, fb, merged = weights[i % a.copies]
        all_share = arm in ('reuse_all', 'merge_all')
        qx = quant(x) if all_share else None
        cur = torch.cuda.current_stream()
        if fork:
            alt.wait_stream(cur)
        wide = method.apply(q, qx if all_share else x)
        with torch.cuda.stream(alt if fork else cur):
            sx = qx if all_share else (quant(x) if arm != 'base' else x)
            if arm.startswith('merge'):
                bfa = method.apply(merged, sx)
                f_a, beta = bfa[:, :128], bfa[:, 128:152]
            else:
                beta = method.apply(b, sx)
                f_a = method.apply(fa, sx)
            f_b = unquant._bf16_gemm_dispatch_impl(f_a, fb, None)
        if fork:
            cur.wait_stream(alt)
        return wide, beta, f_a, f_b

    def error(ref, out):
        d = (out.float() - ref.float()).abs()
        scale = ref.float().abs()
        return dict(bitwise=bool(torch.equal(ref, out)), max_abs=d.max().item(),
                    relative_l2=(d.norm()/ref.float().norm().clamp_min(1e-20)).item(),
                    relative_max=(d/scale.clamp_min(0.001)).max().item(),
                    pass_tolerance=bool(torch.all(d <= 0.001+0.01*scale)) and (d.norm()/ref.float().norm().clamp_min(1e-20)).item() <= 0.002)

    for m in map(int, a.rows.split(',')):
        x = (torch.randn(m, 7168, device='cuda')*.5).to(torch.bfloat16)
        r = rec['shapes'][str(m)] = dict(correctness=[], timing={})
        with autotune(True):
            for arm in arms:
                run(x, 0, arm, False)
        torch.cuda.synchronize()
        for i in range(a.copies):
            ref = run(x, i, 'base', False)
            q1, q2 = quant(x), quant(x)
            assert torch.equal(q1.data.view(torch.uint8), q2.data.view(torch.uint8))
            rows = torch.arange(m, device='cuda')[:, None]
            cols = torch.arange(7168//32, device='cuda')[None, :]
            offsets = (rows//128)*((7168//32+3)//4)*512 + (cols//4)*512 + ((rows%32)*4+(rows//32)%4)*4 + cols%4
            assert torch.equal(q1.scales[offsets], q2.scales[offsets])
            # Padding scales are not read by the GEMM and may be uninitialized.
            for arm in arms:
                out = run(x, i, arm, False)
                es = [error(b, c) for b, c in zip(ref, out)]
                if not arm.startswith('merge'):
                    assert all(e['bitwise'] for e in es), (m, i, arm, es)
                else:
                    assert es[0]['bitwise'] and all(e['pass_tolerance'] for e in es), (m, i, arm, es)
                r['correctness'].append(dict(layer=ids[i], arm=arm, outputs=es))
        graphs = {}
        for arm in arms:
            for i in range(3):
                run(x, i, arm)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for i in range(a.calls):
                    result = run(x, i, arm)
            graph.replay()
            torch.cuda.synchronize()
            eager = [t.clone() for t in result]
            serial = run(x, a.calls-1, arm, False)
            assert all(torch.equal(t, e) for t, e in zip(serial, eager)), (m, arm, 'captured fork differs from serial')
            baseline = run(x, a.calls-1, 'base', False)
            graph_errors = [error(b, c) for b, c in zip(baseline, eager)]
            assert all(e['pass_tolerance'] if arm.startswith('merge') else e['bitwise'] for e in graph_errors), (m, arm, graph_errors)
            r.setdefault('graph_correctness', {})[arm] = graph_errors
            for t in result:
                t.fill_(float('nan'))
            graph.replay()
            torch.cuda.synchronize()
            assert all(torch.equal(t, e) for t, e in zip(result, eager)), (m, arm, 'replay overwrite')
            graphs[arm] = graph
        if a.trace_only:
            torch.cuda.cudart().cudaProfilerStart()
            for arm in ('base', 'reuse_all'):
                with torch.cuda.nvtx.range(arm):
                    graphs[arm].replay()
                    torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            Path(a.out).write_text(json.dumps(rec, indent=2)+'\n')
            log('PASS: bounded trace captured')
            return
        for round_ in range(a.rounds):
            for arm in (arms if round_%2 == 0 else arms[::-1]):
                g = graphs[arm]
                g.replay()
                times = []
                for j in range(a.replays):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record(); g.replay(); end.record(); end.synchronize()
                    times.append(start.elapsed_time(end)*1000/a.calls)
                r['timing'].setdefault(arm, []).append(times)
                log(f'M={m} round={round_} arm={arm} us/layer={statistics.median(times):.3f}')
        for arm in arms:
            med = [statistics.median(t) for t in r['timing'][arm]]
            r.setdefault('summary', {})[arm] = dict(mean_us=statistics.mean(med), sd_us=statistics.stdev(med), round_medians=med)
        if m == 564:
            for arm in arms:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    graphs[arm].replay()
                    torch.cuda.synchronize()
                kernels = {}
                for event in prof.events():
                    if event.device_type == torch.autograd.DeviceType.CUDA:
                        k = kernels.setdefault(event.name, dict(count=0, total_us=0.0))
                        k['count'] += 1
                        k['total_us'] += event.time_range.elapsed_us()
                r.setdefault('kernel_census', {})[arm] = kernels
        Path(a.out).write_text(json.dumps(rec, indent=2)+'\n')
        del graphs
        torch.cuda.empty_cache()
    log('PASS: all measured arms and numerical checks complete')

if __name__ == '__main__':
    main()
