"""DEP1 rung 1 (one GPU, M15 image + overlay with q38_dep1's q38_mtp_moe / hcpf_local): the draft MoE at rows 1,
EP1 (512 local FP8 experts, TP1 BF16 shared expert, local finalize + HC fold) against the EP4 per-rank slices
(128 local experts at offsets 0/128/256/384, TP4 shared expert), each through the served D2a form (ii) module
(q38_mtp_moe.run: MoeDecodeFront fp8 + FlashInfer DeepSeek-FP8 DA body unfinalized, fallback tactic [-1, -1] as the
served rows-1 draft) with the shared expert + shared_expert_gate on a side stream joined before the finalize.

Per config one CUDA graph: [side: shared_expert_gate, shared gate_up, silu_and_mul, down] || [front, FC1, act, FC2]
-> join -> hcpf_local.finalize_fold (the DEP1 served finalize; at an EP4 slice it is the local part only).
Timing: torch.profiler (Kineto) over graph replays, each after an L2 flush (1 GiB fill; --flush 0 = warm), per replay
  pre = last non-finalize kernel end - first kernel start   (inputs ready for the finalize)
  fin = finalize end - pre end                              (W: the local finalize + fold after its inputs)
Per routing sample (random hidden through the real MTP router weight), EP4 pre = max over the 4 rank slices.
Decision (REVIEW4 row 2, lead 13:4x):  AR share = span_served - W1, penalty = pre1 - max_r pre4_r;
  kill if penalty > AR share - 1.0 us/pass.  span_served = inputs ready -> last end of the served hcpf_finalize at
  rows 1 from 4-rank Kineto (dep1/bin/arshare.py: 4.11-4.24 us p50 over 4 M14 windows, 4.15 M11 led35-93a).
Also: KL.q38_preflight (dep1_fin numerics), the EP1 routed sum vs the stock FP8 op finalized at 512 local experts.
usage: python3 dep1_rig.py --out res.json [--samples 16] [--reps 20] [--flush 1] [--tuned 0] [--span 4.15]
"""
import argparse
import json
import os
import re
import statistics as st
import sys
import time
import types

os.environ.setdefault("SGLANG_TRTLLM_MOE_SM107_PDL", "all")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
MODEL = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54"
FI_SO = f"{Y}/mtpeng2/fiso/fused_moe_trtllm_sm107_me2-bb52ac7c.so"
H, I, IS, TOPK, NE = 2560, 640, 640, 10, 512
F8 = torch.float8_e4m3fn


def router_weight(dev):
    from safetensors import safe_open
    wm = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
    gk = [k for k in wm if re.match(r"^.*(?:mtp|nextn).*\.mlp\.gate\.weight$", k, re.I)]
    assert len(gk) == 1, gk
    with safe_open(os.path.join(MODEL, wm[gk[0]]), framework="pt", device="cpu") as h:
        gw = h.get_tensor(gk[0])
    assert gw.dtype == torch.bfloat16 and tuple(gw.shape) == (NE, H), (gw.dtype, gw.shape)
    return gw.to(dev).contiguous(), gk[0]


def rand_f8(shape, dev, g):
    out = torch.empty(shape, dtype=F8, device=dev)
    flat = out.view(-1)
    step = 1 << 28
    for i in range(0, flat.numel(), step):
        n = min(step, flat.numel() - i)
        flat[i:i + n] = (torch.randn(n, device=dev, generator=g) * 0.5).to(F8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--flush", type=int, default=1)
    ap.add_argument("--tuned", type=int, default=0, help="1: autotune rows 1 instead of the served fallback tactic")
    ap.add_argument("--span", type=float, default=4.15, help="served hcpf_finalize span at rows 1 (arshare.py)")
    ap.add_argument("--fi-so", default=FI_SO)
    a = ap.parse_args()
    os.environ["SGLANG_MTPENG2_FI_SO"] = a.fi_so
    os.environ["SGLANG_MTPENG1_MOE"] = "2"
    sys.path.insert(0, f"{Y}/bin")
    from rigserved import served

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    res = {"meta": {"host": os.uname().nodename, "args": vars(a)}, "checks": {}, "timing": {}}
    t0 = time.time()

    from flashinfer.autotuner import AutoTuner, autotune
    from flashinfer.fused_moe import core as _fic

    # served gate (flashinfer_trtllm_pdl, M15 SGLANG_TRTLLM_MOE_SM107_PDL=all + _PDL_EP=1): PDL on for TP1 / MoE-TP-1
    _fic._device_support_moe_pdl = lambda device: bool(_fic.device_support_pdl(device))
    from flashinfer.fused_moe import Fp8QuantizationType
    from flashinfer.fused_moe import trtllm_fp8_block_scale_moe as FP8MOE

    from sglang.kernels.ops.gemm import hcpf_local as KL
    from sglang.kernels.ops.moe.shared_expert_gate import shared_expert_gate
    from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8 as PTGQ
    from sglang.srt.layers.moe.moe_runner import q38_mtp_moe as M
    from sglang.srt.layers.moe.utils import RoutingMethodType
    try:
        from sgl_kernel import silu_and_mul
    except Exception:  # noqa: BLE001
        from sglang.srt.layers.activation import silu_and_mul  # type: ignore

    # 0. the DEP1 local finalize numerics (ovlpre hook)
    KL.q38_preflight()
    res["checks"]["hcpf_local_preflight"] = "PASS"
    print("# hcpf_local preflight PASS", flush=True)

    gw, gname = router_weight(dev)
    res["meta"]["router"] = gname
    w13 = rand_f8((NE, 2 * I, H), dev, g)
    w2 = rand_f8((NE, H, I), dev, g)
    s13 = (torch.rand((NE, 2 * I // 128, H // 128), device=dev, generator=g) * 2e-3 + 1e-3).contiguous()
    s2 = (torch.rand((NE, H // 128, I // 128), device=dev, generator=g) * 2e-3 + 1e-3).contiguous()
    wsh13 = (torch.randn((2 * IS, H), device=dev, generator=g) * 0.02).to(torch.bfloat16)
    wsh2 = (torch.randn((H, IS), device=dev, generator=g) * 0.02).to(torch.bfloat16)
    wsg = (torch.randn((1, H), device=dev, generator=g) * 0.02).to(torch.bfloat16)
    print("# weights ready %.0fs" % (time.time() - t0), flush=True)

    def mk(nl, r):
        """One config: EP1 (nl 512, r 0) or EP4 rank r (nl 128). Own weight copies (q38_mtp_moe keys tables by ptr)."""
        sl = slice(r * nl, (r + 1) * nl)
        W = dict(w13=w13[sl].clone(), s13=s13[sl].clone(), w2=w2[sl].clone(), s2=s2[sl].clone())
        tp = NE // nl  # shared expert TP width: EP1 -> TP1, EP4 -> TP4 (rank r's shard)
        ish = IS // tp
        gu = torch.cat([wsh13[r * ish:(r + 1) * ish], wsh13[IS + r * ish:IS + (r + 1) * ish]]).contiguous()
        dn = wsh2[:, r * ish:(r + 1) * ish].contiguous()

        def stock(logits, a_q, a_sf_t, fin):
            return FP8MOE(routing_logits=logits, routing_bias=None, hidden_states=a_q, hidden_states_scale=a_sf_t,
                          gemm1_weights=W["w13"], gemm1_weights_scale=W["s13"], gemm2_weights=W["w2"],
                          gemm2_weights_scale=W["s2"], num_experts=NE, top_k=TOPK, n_group=None, topk_group=None,
                          intermediate_size=I, local_expert_offset=r * nl, local_num_experts=nl,
                          routed_scaling_factor=1.0, routing_method_type=int(RoutingMethodType.RenormalizeNaive),
                          use_shuffled_weight=False, tune_max_num_tokens=1 << (a_q.shape[0] - 1).bit_length(),
                          do_finalize=fin, fp8_quantization_type=Fp8QuantizationType.DeepSeekFp8, enable_pdl=True)

        def fre(hidden, defer_finalize=True):
            logits = torch.mm(hidden, gw.t())
            a_q, a_sf = PTGQ(hidden, 128, column_major_scales=True)
            g2, ew, e2p = stock(logits, a_q, a_sf.t(), False)[:3]
            return types.SimpleNamespace(gemm2_out=g2, expanded_idx_to_permuted_idx=e2p, expert_weights=ew)

        ex = types.SimpleNamespace(w13_weight=W["w13"], w13_weight_scale_inv=W["s13"], w2_weight=W["w2"],
                                   w2_weight_scale_inv=W["s2"], num_local_experts=nl, num_experts=NE, moe_ep_rank=r)
        mlp = types.SimpleNamespace(experts=ex, gate=types.SimpleNamespace(weight=gw), _q38_d6=True,
                                    _forward_router_experts=fre)
        return dict(label="ep1" if nl == NE else f"ep4r{r}", nl=nl, r=r, mlp=mlp, stock=stock, gu=gu, dn=dn)

    cfgs = [mk(NE, 0)] + [mk(NE // 4, r) for r in range(4)]
    x = torch.randn((1, H), device=dev, generator=g).to(torch.bfloat16)
    R = torch.randn((1, 4 * H), device=dev, generator=g).to(torch.bfloat16)
    part = torch.randn((1, 8 * 4), device=dev, generator=g, dtype=torch.float32)
    nw = (torch.randn((4 * H,), device=dev, generator=g) * 0.1).to(torch.bfloat16)
    side = torch.cuda.Stream()
    cap = torch.cuda.Stream()

    choose = AutoTuner.choose_one

    def untuned(self, custom_op, runners, tuning_config, inputs, **kw):
        r_, t_ = choose(self, custom_op, runners, tuning_config, inputs, **kw)
        return (r_, -1) if custom_op == M._OP else (r_, t_)

    if not a.tuned:
        AutoTuner.choose_one = untuned

    def body(c):
        cur = torch.cuda.current_stream()
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            gate = shared_expert_gate(x, wsg)
            sh = F.linear(silu_and_mul(F.linear(x, c["gu"])), c["dn"])
        d = M.run(x, c["mlp"])
        cur.wait_stream(side)
        return d, KL.finalize_fold(d.gemm2_out, d.expanded_idx_to_permuted_idx, d.expert_weights, sh, gate, R, part,
                                   nw)

    for c in cfgs:
        try:
            if a.tuned:
                with autotune(True):
                    c["mlp"]._forward_router_experts(x)
            with torch.cuda.stream(cap):
                body(c)  # eager: records the stock op, compiles the front, loads the module
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, stream=cap):
                    c["out"] = body(c)
            gr.replay()
            torch.cuda.synchronize()
            c["graph"] = gr
            print("# %s captured (tactic %s)" % (c["label"], M._RUN.get((id(c["mlp"].experts), 1), (0, 0, "?"))[2]),
                  flush=True)
        except Exception as e:  # noqa: BLE001
            c["err"] = repr(e)[:600]
            print("# %s FAILED %s" % (c["label"], c["err"]), flush=True)
    res["checks"]["capture"] = {c["label"]: c.get("err", "ok") for c in cfgs}
    if "err" in cfgs[0]:
        res["verdict"] = "VOID: EP1 config did not run (FI module / front at 512 local)"
        json.dump(res, open(a.out, "w"), indent=1)
        print("# verdict", res["verdict"], flush=True)
        return

    # 1. numerics at 512 local: the EP1 D2a routed rows through the D6/DEP1 finalize vs the stock op finalized
    c1 = cfgs[0]
    dbg = {}
    M.DEBUG[0] = dbg
    d = M.run(x, c1["mlp"])
    zero = torch.zeros((1, H), device=dev, dtype=torch.bfloat16)
    y = KL.finalize(d.gemm2_out, d.expanded_idx_to_permuted_idx, d.expert_weights, zero,
                    torch.zeros((1,), device=dev, dtype=torch.float32))
    ysf = c1["stock"](dbg["logits"], dbg["xq"], dbg["xsf"], True)
    ysf = ysf[0] if isinstance(ysf, (list, tuple)) else ysf
    torch.cuda.synchronize()
    M.DEBUG[0] = None
    res["checks"]["ep1_vs_stock_fin"] = dict(
        bitwise=bool(torch.equal(y.view(torch.int16), ysf.view(torch.int16))),
        ndiff=int((y.view(torch.int16) != ysf.view(torch.int16)).sum()),
        max_rel=float((y.float() - ysf.float()).abs().max() / ysf.float().abs().max().clamp_min(1e-30)),
        local_slots=int((d.expanded_idx_to_permuted_idx >= 0).sum()), finite=bool(torch.isfinite(y.float()).all()))
    print("# ep1 vs stock finalized", json.dumps(res["checks"]["ep1_vs_stock_fin"]), flush=True)

    # 2. timing
    served("ep4r*", "M15 draft MoE rows 1 per EP4 rank: D2a form ii (SGLANG_MTPENG1_MOE=2, fallback tactic) + TP4 shared "
           "expert on the side stream (topx/items/m15.env); its served finalize is hcpf_finalize with the TP4 AR, priced "
           "from Kineto (--span), here replaced by the local part")
    # the separator is a float64 fill (FillFunctor<double>): no graph kernel fills doubles, so segments stay aligned
    flush = torch.empty(1 << 27 if a.flush else 1, dtype=torch.float64, device=dev)
    samples = [(torch.randn((1, H), device=dev, generator=g)).to(torch.bfloat16) for _ in range(a.samples)]
    counts = []
    for s in samples:
        top = torch.topk(torch.mm(s, gw.t()).float(), TOPK, dim=1).indices[0] // (NE // 4)
        counts.append([int((top == r).sum()) for r in range(4)])
    live = [c for c in cfgs if "graph" in c]
    order = []
    from torch.profiler import ProfilerActivity, profile
    for c in live:  # warm
        for _ in range(3):
            c["graph"].replay()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for si, s in enumerate(samples):
            x.copy_(s)
            for _ in range(a.reps):
                for c in live:
                    flush.fill_(float(si))
                    c["graph"].replay()
                    order.append((si, c["label"]))
        torch.cuda.synchronize()
    path = a.out.replace(".json", ".trace.json")
    prof.export_chrome_trace(path)
    ev = json.load(open(path))["traceEvents"]
    os.remove(path)
    ks = sorted((e for e in ev if e.get("cat") == "kernel" and "dur" in e), key=lambda e: e["ts"])
    segs, cur_ = [], None
    for e in ks:
        if "FillFunctor<double>" in e["name"]:
            cur_ = []
            segs.append(cur_)
        elif cur_ is not None and "copy" not in e["name"].lower():
            cur_.append(e)
    print("# segments %d, replays %d, kernels/seg %s" % (len(segs), len(order), sorted({len(sg) for sg in segs})),
          flush=True)
    if len(segs) != len(order):
        print("# SEGMENT MISMATCH; first names", [e["name"][:80] for e in ks[:40]], flush=True)
    assert len(segs) == len(order), (len(segs), len(order))
    per = {}
    names = {}
    for (si, lab), sg in zip(order, segs):
        fin = [e for e in sg if "dep1_fin" in e["name"]]
        oth = [e for e in sg if "dep1_fin" not in e["name"]]
        if len(fin) != 1 or not oth:
            continue
        t0_ = min(e["ts"] for e in sg)
        pre_end = max(e["ts"] + e["dur"] for e in oth)
        fin_end = fin[0]["ts"] + fin[0]["dur"]
        per.setdefault((si, lab), []).append((pre_end - t0_, fin_end - pre_end, fin_end - t0_))
        names.setdefault(lab, [e["name"][:60] for e in sg])
    med = lambda xs: st.median(xs)  # noqa: E731
    rows = []
    for si in range(len(samples)):
        r_ = {"sample": si, "counts": counts[si]}
        for lab in [c["label"] for c in live]:
            v = per.get((si, lab), [])
            if v:
                r_[lab] = [round(med([t[k] for t in v]), 3) for k in range(3)]
        if all(f"ep4r{r}" in r_ for r in range(4)) and "ep1" in r_:
            r_["pre4max"] = max(r_[f"ep4r{r}"][0] for r in range(4))
            r_["pen"] = r_["ep1"][0] - r_["pre4max"]
            r_["W1"] = r_["ep1"][1]
            r_["gain"] = r_["pre4max"] + a.span - r_["ep1"][2]
        rows.append(r_)
    ok = [r_ for r_ in rows if "gain" in r_]
    summ = {}
    if ok:
        for k in ("pen", "W1", "gain", "pre4max"):
            summ[k] = round(st.mean(r_[k] for r_ in ok), 3)
        summ["pre1"] = round(st.mean(r_["ep1"][0] for r_ in ok), 3)
        summ["W4_local_mean"] = round(st.mean(r_[f"ep4r{r}"][1] for r_ in ok for r in range(4)), 3)
        summ["AR_share"] = round(a.span - summ["W1"], 3)
        summ["kill_line"] = round(summ["AR_share"] - 1.0, 3)
        summ["gain_ms_step_x3"] = round(3 * summ["gain"] / 1000, 4)
        summ["verdict"] = "PASS" if summ["pen"] <= summ["kill_line"] else "KILL"
    res["timing"] = dict(rows=rows, summary=summ, kernels={k: v for k, v in names.items()},
                         maxrank_count_hist={str(m): sum(1 for c_ in counts if max(c_) == m) for m in range(11)})
    for r_ in rows:
        print("ROW", json.dumps(r_), flush=True)
    print("SUMMARY", json.dumps(summ), flush=True)
    for k, v in names.items():
        print("KERNELS", k, v, flush=True)
    res["verdict"] = summ.get("verdict", "VOID")
    res["meta"]["wall_s"] = round(time.time() - t0, 1)
    AutoTuner.choose_one = choose
    json.dump(res, open(a.out, "w"), indent=1)
    print("# verdict", res["verdict"], flush=True)


if __name__ == "__main__":
    main()
