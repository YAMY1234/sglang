"""FMK sliding-window FP8 prefill (SWA_BUILD, served through FmkPrefill) vs stock trtllm-gen:
relative L2 error against an fp32 windowed reference on sampled rows and heads."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.fmk_prefill import FmkPrefill
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-diffusion-unit", runner_config="1-gpu-b300")

F8, HQ, HKV, D, PAGE, WL = torch.float8_e4m3fn, 128, 16, 64, 128, 2047
SCALE = D**-0.5 * 5.4730064863875
HEADS = [0, 7, 64, 127]
GROUPS = [h // (HQ // HKV) for h in HEADS]
sm103 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="SM103 / SM107",
)


@sm103
@pytest.mark.parametrize("std", [0.5, 0.75])
@pytest.mark.parametrize(
    "reqs", [[(8192, 65536)], [(3000, 0), (700, 300), (4492, 50000)]]
)
def test_window_fmha_error_vs_trtllm_gen(std, reqs):
    import flashinfer

    torch.manual_seed(0)
    dev = torch.device("cuda")
    q_lens, kv_lens = [u for u, _ in reqs], [u + c for u, c in reqs]
    pages = [-(-kv // PAGE) for kv in kv_lens]
    n = sum(pages)
    # K and V of one layer: the two halves of one token-major allocation, as in SGLang's pool
    kv = (torch.randn(2 * n * PAGE, HKV, D, device=dev) * std).to(F8)
    k, v = kv[: n * PAGE], kv[n * PAGE :]
    perm = torch.randperm(n, device=dev).int()
    pt = torch.zeros(len(reqs), max(pages), dtype=torch.int32, device=dev)
    for b, p in enumerate(pages):
        pt[b, :p] = perm[sum(pages[:b]) :][:p]
    q = (torch.randn(sum(q_lens), HQ, D, device=dev) * std).to(F8)
    cu_q = torch.tensor([0, *q_lens], device=dev).cumsum(0).int()
    cu_kv = torch.tensor([0, *kv_lens], device=dev).cumsum(0).int()
    seq = torch.tensor(kv_lens, dtype=torch.int32, device=dev)

    fp = FmkPrefill(dev, PAGE, early_qk=False, exp_f16x2=True, dynamic=True, swa=False)
    fp.swa = True  # swa=True asks get_disagg(), which is not initialised here
    fp._plan_heads, fp._plan_window = (HQ, HKV), WL  # set by the server's first layer call
    layer = SimpleNamespace(sliding_window_size=WL, attn_type=AttentionType.DECODER, logit_cap=0.0, tp_k_head_num=HKV, layer_id=0)  # fmt: skip
    fb = SimpleNamespace(batch_size=len(reqs), extend_seq_lens_cpu=q_lens, seq_lens_cpu=torch.tensor(kv_lens), extend_prefix_lens_cpu=None, forward_mode=ForwardMode.EXTEND)  # fmt: skip
    md = SimpleNamespace(cu_seqlens_q=cu_q, cache_seqlens_int32=seq)
    fp.plan_ahead(md, fb)
    served = fp.maybe_run(q=q, layer=layer, forward_batch=fb, metadata=md, page_table=pt, k_cache=k, v_cache=v, bmm1_scale=SCALE, bmm2_scale=1.0, out=None, out_dtype=torch.bfloat16, is_window_layer=True)  # fmt: skip
    assert served is not None

    kc, vc = (t.view(n, PAGE, HKV, D).permute(0, 2, 1, 3) for t in (k, v))
    stock = torch.empty(q.shape, dtype=torch.bfloat16, device=dev)
    ws = torch.zeros(512 << 20, dtype=torch.uint8, device=dev)
    flashinfer.prefill.trtllm_batch_context_with_kv_cache(query=q, kv_cache=(kc, vc), workspace_buffer=ws, block_tables=pt, seq_lens=seq, max_q_len=max(q_lens), max_kv_len=1 << 20, bmm1_scale=SCALE, bmm2_scale=1.0, batch_size=len(reqs), cum_seq_lens_q=cu_q, cum_seq_lens_kv=cu_kv, window_left=WL, out=stock, out_dtype=torch.bfloat16, causal=True)  # fmt: skip

    gen, refs, outs = torch.Generator().manual_seed(0), [], []
    for b, (u, c) in enumerate(reqs):
        tok = (pt[b, : pages[b], None].long() * PAGE + torch.arange(PAGE, device=dev)).flatten()  # fmt: skip
        r = torch.randperm(u, generator=gen)[:64].to(dev)
        kp = c + r[:, None] + torch.arange(-WL, 1, device=dev)  # keys p - 2047 .. p of row p
        K, V = (t.view(torch.uint8)[tok[kp.clamp(min=0)]][:, :, GROUPS].view(F8).float() for t in (k, v))  # fmt: skip
        rows = sum(q_lens[:b]) + r
        s = torch.einsum("rlhd,rhd->rhl", K, q.view(torch.uint8)[rows][:, HEADS].view(F8).float())  # fmt: skip
        p = (s * SCALE).masked_fill(kp[:, None] < 0, -torch.inf).softmax(-1)
        refs.append(torch.einsum("rhl,rlhd->rhd", p, V))
        outs.append(torch.stack([o[rows][:, HEADS] for o in (served, stock)]).float())
    ref, out = torch.cat(refs), torch.cat(outs, 1)
    assert out.isfinite().all()
    served_err, stock_err = ((out - ref).pow(2).sum((1, 2, 3)) / ref.pow(2).sum()).sqrt().tolist()  # fmt: skip
    assert served_err <= 1.05 * stock_err, (served_err, stock_err)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
