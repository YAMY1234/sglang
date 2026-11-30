"""Replay actual KDA projection methods on captured inputs and every graph bucket."""
import argparse
import json
import os
from pathlib import Path
import shlex
from types import SimpleNamespace, MethodType


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--captures', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--rank', type=int, required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--args', type=Path, required=True)
    args = ap.parse_args()
    import torch
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.runtime_context import publish, SpawnRanks
    from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
    sa = prepare_server_args(['--model-path', args.model] + shlex.split(args.args.read_text()) +
                            ['--nnodes','4','--node-rank','0','--dist-init-addr','127.0.0.1:29651'])
    publish(sa, role='scheduler', ranks=SpawnRanks(world_rank=0, gpu_id=0))
    initialize_bf16_gemm_config()
    from sglang.srt.layers.quantization import unquant
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
    from sglang.srt.models import kimi_k3
    from sglang.srt.models.kimi_k3_basisb import _BasisBMxfp8Config, _BasisBMxfp8LinearMethod
    from sglang.kernels.ops.gemm import cutedsl_bf16_gemm as cg
    cg.register_tgv_m_ranges(kimi_k3._K31_TGV_M_RANGES)
    cg.register_tgv_m_ranges(kimi_k3._k31_sm107_tables()[0])
    from flashinfer.autotuner import autotune
    kimi_k3.get_is_capture_mode = lambda: True
    torch.cuda.set_device(0)
    method = _BasisBMxfp8LinearMethod(_BasisBMxfp8Config())
    forward = kimi_k3.KimiK3DeltaAttention.forward_qkvbfg_fused
    buckets = sa.cuda_graph_bs_decode
    assert len(buckets) == 26 and 94 in buckets and max(buckets) == 116
    alt = torch.cuda.Stream()

    class Linear(torch.nn.Module):
        def __init__(self, state, bf16=False):
            super().__init__()
            self.weight = torch.nn.Parameter(state['weight'].cuda(), requires_grad=False)
            self.output_size_per_partition = state['output_size_per_partition']
            self.deepgemm_mxfp8_input = False
            self.bf16 = bf16
            self.quant_method = None if bf16 else method
            if not bf16:
                self.weight_scale_inv = torch.nn.Parameter(state['scale'].cuda(), requires_grad=False)
                self.weight_scale_inv_swizzled = torch.nn.Parameter(state['swizzled'].cuda(), requires_grad=False)
            self.last_input = None
        def forward(self, x):
            self.last_input = x
            out = unquant._bf16_gemm_dispatch_impl(x, self.weight, None) if self.bf16 else method.apply(self, x)
            return out, None

    def compare(ref, out):
        records = []
        for a,b in zip(ref,out):
            d = (a.float()-b.float()).abs()
            records.append(dict(bitwise=bool(torch.equal(a,b)), max_abs=d.max().item() if d.numel() else 0,
                                relative_l2=(d.norm()/a.float().norm().clamp_min(1e-20)).item(),
                                relative_max=(d/a.float().abs().clamp_min(.001)).max().item() if d.numel() else 0))
        return records

    files = sorted(args.captures.glob(f'*-rank{args.rank}.pt'))
    # Native R94 early/middle/late inputs plus R84. The R112 shape is
    # covered below by extending captured R94 rows, not a native R112 input.
    expected={(0,564),(44,564),(90,564),(44,504)}
    assert len(files)==4, (args.rank,files)
    result=dict(rank=args.rank,buckets=buckets,cases=[],passed=False,
                criterion='baseline and patched operations on identical captured BF16 inputs: bitwise for every output')
    seen=set()
    with torch.inference_mode():
        for file in files:
            data=torch.load(file,map_location='cpu',weights_only=False)
            seen.add((data['layer'],data['rows']))
            owner=SimpleNamespace(use_full_rank_gate=True,_bfa_w=None,_basisb_bfao=True,
                                  _share_kda_input_quant=False,_bfa_alt_stream=alt,_bfa_bs_limit=1344,
                                  split_sizes=(9216,3072))
            for name,state in data['weights'].items():
                setattr(owner,name,Linear(state,bf16=name=='f_b_proj'))
            owner._unfused_b_f=MethodType(kimi_k3.KimiK3DeltaAttention._unfused_b_f,owner)
            original=data['hidden'].cuda()
            assert original.dtype==torch.bfloat16 and torch.isfinite(original).all()
            rows=sorted(set([data['rows']] + ([6]+[6*b for b in buckets] if (data['layer'],data['rows'])==(44,564) else [])))
            for m in rows:
                x=original[torch.arange(m,device='cuda')%original.shape[0]].clone()
                # Shape coverage outside the native capture reuses captured rows;
                # it does not claim they came from serving at those batch sizes.
                with autotune(True):
                    for enabled in (False,True):
                        owner._share_kda_input_quant=enabled
                        forward(owner,x)
                torch.cuda.synchronize()
                graphs=[]; outputs=[]; memory=[]
                for enabled in (False,True):
                    owner._share_kda_input_quant=enabled
                    forward(owner,x)
                    torch.cuda.synchronize()
                    before=torch.cuda.memory_allocated()
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out=forward(owner,x)
                    graph.replay();torch.cuda.synchronize()
                    graphs.append(graph);outputs.append(out)
                    memory.append(dict(enabled=enabled,allocated_delta=torch.cuda.memory_allocated()-before,
                                       reserved=torch.cuda.memory_reserved(),free=torch.cuda.mem_get_info()[0]))
                    projections=(owner.fused_qkvg_proj,owner.b_proj,owner.f_a_proj)
                    if enabled:
                        first=projections[0].last_input
                        assert isinstance(first,Mxfp8SwizzledInput)
                        assert all(p.last_input is first for p in projections)
                    else:
                        assert all(p.last_input is x for p in projections)
                checks=[]
                for change in range(3):
                    if change:
                        previous=x.clone()
                        x.mul_(1.03125).add_(0.125)
                        assert not torch.equal(x,previous), 'changed-input test requires a real change'
                        del previous
                    owner._bfa_alt_stream=None
                    owner._share_kda_input_quant=False
                    serial=forward(owner,x)
                    owner._bfa_alt_stream=alt
                    for out in outputs:
                        for t in out:t.fill_(float('nan'))
                    for graph in graphs:graph.replay()
                    torch.cuda.synchronize()
                    errors=compare(outputs[0],outputs[1])
                    assert all(e['bitwise'] for e in errors),(file.name,m,change,errors)
                    serial_errors=[compare(serial,out) for out in outputs]
                    assert all(e['bitwise'] for es in serial_errors for e in es),(file.name,m,change,serial_errors)
                    checks.append(dict(paired=errors,serial=serial_errors))
                row=dict(file=file.name,layer=data['layer'],rows=m,native_shape=m==data['rows'],checks=checks,memory=memory)
                if m==data['rows']:
                    # Different offline autotuning can reorder accumulation;
                    # retain this diagnostic separately from the paired test.
                    x.copy_(original);graphs[0].replay();torch.cuda.synchronize()
                    row['saved_server_vs_offline_baseline']=compare([v.cuda() for v in data['baseline_output']],outputs[0])
                result['cases'].append(row)
                args.output.write_text(json.dumps(result,indent=2)+'\n')
                print(json.dumps(dict(rank=args.rank,layer=data['layer'],rows=m,bitwise=True)),flush=True)
                del graphs,outputs,out,graph,x
                torch.cuda.empty_cache()
            del owner,original,data
        assert seen==expected,seen
    result['passed']=True
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('KDAPROJ_CAPTURE_CHECK_PASS',args.rank,flush=True)

if __name__=='__main__': main()
