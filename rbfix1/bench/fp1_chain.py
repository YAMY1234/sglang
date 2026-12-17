#!/usr/bin/env python3
"""MOEB2 rank-balanced MoE rig (MOEB1 SGLANG_Q38_MOE_RB, STRAT3 item A) = MOEC6's chain bench + engine key `rb`:
the front (opt rb, num_local 512, local_start = rank index) cuts the layer's routed union (sorted by id) into 4
contiguous chunks and the engine runs this rank's chunk on 512-expert weights (WR, --copies copies of layer 5's 512).
Timing arms: `fcf.pq.e2.ll` (EP4, the max-D rank as rank 0) vs `fcf.pq.e2.ll.rb` (RB rank --rb-rank, default 3 =
ceil(U/4) experts). `rb_checks`: per check layer, EP ranks 0..3 (weights / alphas sliced) vs RB ranks 0..3: one owner
per (token, k) slot, nct == hi - lo, cte[:nct] == sorted union[lo:hi], each RB owner's FC2 row bitwise the EP owner's,
tw bitwise, err 0, LL words cleared; finalize partial sums EP vs RB vs fp64 (Q2 report). Cluster-portable (paths are
the same on Rhea and Hecate; deps in $Y/moeb1/deps).
MOEC6 chain bench = MOEC5's + fcf opt `bal` (byte-balanced job map), per-nv stamps, --check-layers nv (every
layer with nv >= 11 plus layers 0 / 17), and a bal-vs-twin chain bitwise check.
MOEC5 chain bench (2b): MOEC4's + family `fcf` = the served MoeDecodeFront (tile 8 tables) -> FC engine E4 behind it
(sglang.kernels.ops.moe.q38fce_front.FceFrontRunner from the overlay) -> finalize stand-in; the shared gate stays on
the side stream. `fcf_checks`: engine g2 rows vs served FC2 (bitwise), act / sh / finalize vs fp64 and the served
shared (Q2). --rows 4 / 5 / 6 (k3 / k4 / k5 verify); rows past the capture's are taken from the next captured forwards.
MOEC4 chain bench: MOEC3's (arms isl*) + engine E4 arms fce[.t][.nox][.nobar][.ps] (moec4/kernels/q38_fce_tep.py).
MOEC3 chain bench (MOEC2's mb4 chain + the TEP4 island arms `isl` / `isl.t` (stamps) and a per-layer island check).
MOEC2 chain bench: the TEP4 B1 per-rank MoE layer as served (one GPU, 48-layer CUDA graphs, real layer-5 weights,
captured AgentX verify routing rotated so the max-D EP rank runs as rank 0).

Per layer (served order, qwen4_decode.qwen4_decode_moe):
  main: HC down' -> HC up' (two 80-CTA full-smem split-K GEMMs, the HC mix footprint) -> fork
  alt : shared_expert_gate (Triton) -> shared gate_up (unquant dispatch) -> act_and_mul + down (stock) | q38_shared_down
  main: MoeDecodeFront (router weights W'_l give the captured top-10) -> FC1 -> FC2 (trtllm-gen DA body, PDL per arm)
  join -> finalize stand-in (moe_finalize_fuse_shared, PDL) -> next layer's HC down'
Island arm `isl` (MOEC3, moec3/kernels/q38_isl_tep.py): HC down' -> HC up' -> one island launch (router + top-10 +
local FC1/FC2 + shared expert + gate) -> finalize stand-in; `isl.t` = the stamped build (per-layer per-CTA stamps).
Arm = '.'-joined flags: p (PDL_EP on) | n (off); s (stock shared) | f (fused down); g (gate early launch);
e1 / e2 (front early trigger mode). Checks: fused down vs stock pair bitwise (rows 1-16, real shared weights, random
and extreme gates); every arm's 48-layer output vs the first arm's (bitwise); graph replay == eager.
usage: python3 moec2_chain.py --arms p.s,p.f,... --out res.json
"""
import argparse
import glob
import json
import os
import statistics
import sys
import types

os.environ.setdefault("SGLANG_TRTLLM_MOE_SM107_PDL", "all")
import numpy as np  # noqa: E402
import torch  # noqa: E402

Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
sys.path.insert(0, os.environ.get("MB_DEPS", Y + "/moeb1/deps"))
sys.path.insert(0, os.environ.get("ISL_KDIR", Y + "/moec3/kernels"))
sys.path.insert(0, os.environ.get("FCE_KDIR", Y + "/moec4/kernels"))
MODEL = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54"
H, I, TOPK, NE, NL, LAYERS = 2560, 640, 10, 512, 128, 48


def load_shared(layer, dev, tp=4):
    from safetensors import safe_open

    idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
    pre = f"model.language_model.layers.{layer}.mlp."
    T = {}
    for k in ("shared_expert.gate_proj.weight", "shared_expert.up_proj.weight", "shared_expert.down_proj.weight",
              "shared_expert_gate.weight"):
        with safe_open(f"{MODEL}/{idx[pre + k]}", framework="pt", device=str(dev)) as sf:
            T[k] = sf.get_tensor(pre + k)
    g, u, d = T["shared_expert.gate_proj.weight"], T["shared_expert.up_proj.weight"], T["shared_expert.down_proj.weight"]
    i0 = g.shape[0] // tp  # TP rank 0 shard
    wgu = torch.cat([g[:i0], u[:i0]]).contiguous().to(torch.bfloat16)
    wd = d[:, :i0].contiguous().to(torch.bfloat16)
    wg = T["shared_expert_gate.weight"].reshape(-1).contiguous().to(torch.bfloat16)
    return wgu, wd, wg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="p.s,p.f")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--copies", type=int, default=8)
    ap.add_argument("--rb-copies", type=int, default=0, help="RBFIX1 fp1: RB weight copies (0 = --copies); layer li "
                    "uses copy li %% rb-copies, so the RB touched pool is rb-copies x 1.41 GB while EP keeps --copies")
    ap.add_argument("--rb-alloc", default="copy", choices=("copy", "one"),
                    help="RBFIX1 fp1: copy = one tensor per copy and key (MOEB2); one = every copy of a key is a view "
                    "of one allocation (one cudaMalloc per key: tests whether the mapping, not the pool, sets the cost)")
    ap.add_argument("--nsets", type=int, default=2, help="captured verify forwards (one 48-layer graph each)")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--profile", type=int, default=1)
    ap.add_argument("--sgu", default="sk", help="sk = served CuTe split-K [5,4,1] | disp = unquant dispatch")
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--cap", default="/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/k48/data/cap/*.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-layers", default="0,5,17,33,47")
    ap.add_argument("--bal-reserve", type=int, default=0)  # unused (stk26 has no bal)
    ap.add_argument("--rb-rank", type=int, default=3, help="RB rank timed (3 always holds ceil(U/4) experts)")
    ap.add_argument("--skip-down-check", type=int, default=1)
    a = ap.parse_args()
    R = a.rows
    dev = torch.device("cuda")
    torch.manual_seed(0)
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass.cute.runtime import from_dlpack
    import k5_trtllm_bench as k5
    from flashinfer.fused_moe.core import TrtllmMoERoutingMetadataSlot
    from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
    from sglang.kernels.ops.gemm import dense_bf16_gemm_sm100_splitk as fsk
    from sglang.kernels.ops.moe import q38_shared_down as qsd
    from sglang.kernels.ops.moe import shared_expert_gate as seg
    from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.moe.moe_runner import decode_front as dfm
    LLF = hasattr(dfm, "AUX_PAD")   # MOEC7 2a-LL tree: the front takes ctrl_ptr and pads its tables for the LL words
    APAD = dfm.AUX_PAD if LLF else 64
    XA = (cutlass.Int64(0),) if LLF else ()
    from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm_pdl as _pdl
    from sglang.srt.layers.moe.moe_runner import q38_fused_routing as qfr
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import get_activation_type
    from sglang.srt.layers.moe.utils import RoutingMethodType
    from sglang.srt.layers.quantization import unquant

    _pdl.get_parallel = lambda: types.SimpleNamespace(tp_size=4, moe_tp_size=1)
    _pdl.apply_trtllm_moe_sm107_pdl()
    disp = lambda x, w: unquant._bf16_gemm_dispatch_impl(x, w, None)  # noqa: E731
    act = lambda x: SiluAndMul.forward_cuda(None, x)  # noqa: E731
    stream = lambda: cuda.CUstream(torch.cuda.current_stream().cuda_stream)  # noqa: E731
    res = {"meta": {"arms": a.arms, "rows": R, "host": os.uname().nodename, "warps": a.warps}, "checks": {}}
    print("RIG_SERVED arm=none form=served M14 is the TEP4 pub+TKE+VPUB FCE (EP, 17 GB experts/rank); this rig runs "
          "MOEB2's stk26-era non-pub E4/2b engine (overlay moeb1b-59cb3203) only to price the RB weight-footprint "
          "cost (RB - EP vs RB pool size), not a kernel delta", flush=True)

    # ---- weights
    raw = k5.load_layer(5, dev)
    p0 = k5.prepare(raw)
    isl_norm = (1.0 / raw["w2_in"]).float().reshape(1)
    del raw
    gscale = p0["w13_q"].float().reshape(1).contiguous()
    keys = ("w1", "s1", "w2", "s2", "g1_alphas", "g1_scale_c", "g2_alphas")
    WX = [{k: (p0[k][:NL].clone() if p0[k].dim() >= 1 and p0[k].shape[0] == NE else p0[k]) for k in keys}
          for _ in range(a.copies)]
    RBARMS = any("rb" in n.split(".")[1:] for n in a.arms.split(","))
    WR, A1R, A2R = [], None, None
    if RBARMS:   # all 512 experts per copy (~1.4 GB each); EP slices of these feed rb_checks
        nrb = a.rb_copies or a.copies
        if a.rb_alloc == "one":
            big = {k: torch.empty((nrb,) + tuple(p0[k].shape), dtype=p0[k].dtype, device=dev) for k in keys}
            for k in keys:
                big[k].copy_(p0[k].unsqueeze(0).expand_as(big[k]))
            WR = [{k: big[k][c] for k in keys} for c in range(nrb)]
        else:
            WR = [{k: p0[k].clone() for k in keys} for _ in range(nrb)]
        res["meta"].update(rb_copies=nrb, rb_alloc=a.rb_alloc, rb_pool_gb=round(
            nrb * sum(WR[0][k].numel() * WR[0][k].element_size() for k in keys) / 1e9, 2))
        A1R = WR[0]["g1_alphas"].float().contiguous()
        A2R = WR[0]["g2_alphas"].float().contiguous()
        assert WR[0]["w1"].shape[0] == NE and A1R.numel() == NE, (tuple(WR[0]["w1"].shape), A1R.numel())
        print(f"# rb weights: {nrb} copies ({a.rb_alloc}) of {NE} experts, {WR[0]['w1'].numel() * 2 / 1e9:.2f} GB w1 "
              f"bytes x2, pool {res['meta']['rb_pool_gb']} GB; EP copies {a.copies}", flush=True)
    del p0
    wgu0, wd0, wg0 = load_shared(5, dev)
    SH = [(wgu0.clone(), wd0.clone(), wg0.clone()) for _ in range(LAYERS)]
    HC = [((torch.randn(H, H, device=dev) * 0.02).to(torch.bfloat16), (torch.randn(H, H, device=dev) * 0.02).to(
        torch.bfloat16)) for _ in range(4)]
    print(f"# weights: {a.copies} expert copies of {NL} local, {LAYERS} shared copies {tuple(wgu0.shape)} "
          f"{tuple(wd0.shape)}", flush=True)

    # ---- (1) kernel-level exactness of the fused down
    chk = {}
    if a.skip_down_check:
        res["checks"]["fused_down"] = "skipped"
    gen = torch.Generator(device=dev).manual_seed(7)
    for rows in (() if a.skip_down_check else (1, 2, 4, 8, 12, 16)):
        for trial in range(3):
            x = (torch.randn(rows, H, generator=gen, device=dev) * (0.3 if trial < 2 else 4.0)).to(torch.bfloat16)
            gu = disp(x, wgu0)
            if trial == 2:  # extreme gates incl. the < -87.3 edge
                gu[:, : wd0.shape[1]] = (torch.randn(rows, wd0.shape[1], generator=gen, device=dev) * 60).to(
                    torch.bfloat16)
            ref = disp(act(gu), wd0)
            got = qsd.shared_down_act(gu, wd0, warps=a.warps)
            torch.cuda.synchronize()
            eq = bool(torch.equal(got.view(torch.int16), ref.view(torch.int16)))
            r64 = act(gu).double() @ wd0.double().t()
            e_got = float((got.double() - r64).norm() / r64.norm())
            e_ref = float((ref.double() - r64).norm() / r64.norm())
            nd = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
            chk[f"r{rows}t{trial}"] = dict(bitwise=eq, ndiff=nd, rel_got=e_got, rel_ref=e_ref)
    for w_ in (() if a.skip_down_check else (2, 8)):
        gu = disp((torch.randn(4, H, generator=gen, device=dev) * 0.3).to(torch.bfloat16), wgu0)
        chk[f"warps{w_}"] = bool(torch.equal(qsd.shared_down_act(gu, wd0, warps=w_).view(torch.int16),
                                             qsd.shared_down_act(gu, wd0, warps=a.warps).view(torch.int16)))
    if not a.skip_down_check:
        res["checks"]["fused_down"] = chk
        print("# fused down vs stock act+down:", json.dumps(chk), flush=True)

    # ---- captured routing (4 verify rows = one request), rotated: max-D EP rank -> rank 0
    allf = []
    for f in sorted(glob.glob(a.cap)):
        q = np.load(f)
        for i in range(len(q["c"])):
            m = q["meta"][i]
            if int(m[0, 3]) == 5 and int(m[0, 1]) >= 96:
                allf.append((int(q["c"][i]), q[f"ids_{i}"]))
    allf.sort(key=lambda t: t[0])
    pidx = [int(round((k + 0.5) * len(allf) / a.nsets)) % len(allf) for k in range(a.nsets)]
    pick = [allf[i_] for i_ in pidx]
    SETS, DR, URB = [], [], []
    res["meta"]["capture_rows"] = int(pick[0][1].shape[1])
    for pi_, (c_, ids) in zip(pidx, pick):
        lay = []
        for li in range(LAYERS):
            rows_, j_ = [ids[li]], 1
            while sum(r_.shape[0] for r_ in rows_) < R:
                rows_.append(allf[(pi_ + j_) % len(allf)][1][li])
                j_ += 1
            idn = np.concatenate(rows_)[:R].astype(np.int64)
            dr = [len(np.unique(idn[(idn >= qq * NL) & (idn < (qq + 1) * NL)])) for qq in range(NE // NL)]
            qq = int(np.argmax(dr))
            DR.append(dr[qq])
            URB.append(-(-len(np.unique(idn)) // 4))
            lay.append((idn - qq * NL) % NE)
        SETS.append(lay)
    res["meta"]["D_r_max_mean"] = float(np.mean(DR))
    res["meta"]["rb_ceil_U4_mean"] = float(np.mean(URB))
    res["meta"]["per_layer_D_ep_vs_rb"] = [[int(x), int(y)] for x, y in zip(DR, URB)]
    print(f"# per-layer max-rank experts: EP {np.mean(DR):.3f} -> RB ceil(U/4) {np.mean(URB):.3f}", flush=True)
    print(f"# routing: {len(allf)} captured verify forwards, picked {[p[0] for p in pick]}, max-rank D_r mean "
          f"{np.mean(DR):.2f}", flush=True)

    # ---- per (forward, layer) state: x' and W' give the captured top-10 from the served front kernel
    g = torch.Generator().manual_seed(R)
    act_type = get_activation_type("silu", is_gated=True)

    def mkstate(idn):
        logits = torch.randn(R, NE, generator=g) * 0.1
        top = 4.0 + 0.25 * torch.arange(TOPK, 0, -1, dtype=torch.float32)
        logits.scatter_(1, torch.from_numpy(idn), top.expand(R, TOPK).contiguous())
        wr = torch.zeros(NE, H)
        wr[:, :R] = logits.t()
        xr = torch.randn(R, H, generator=g) * 0.5
        xr[:, :R] = torch.eye(R)
        st = types.SimpleNamespace(
            wr=wr.to(torch.bfloat16).to(dev).contiguous(), xr=xr.to(torch.bfloat16).to(dev).contiguous(),
            logits=torch.empty(R, NE, dtype=torch.bfloat16, device=dev),
            xq=torch.empty(R, H // 2, dtype=torch.uint8, device=dev),
            xsf=torch.empty(R, H // 16, dtype=torch.uint8, device=dev), idn=idn)
        st.lfix = (st.xr.float() @ st.wr.float().t()).to(torch.bfloat16).contiguous()
        return st

    S = [[mkstate(idn) for idn in lay] for lay in SETS]
    TAB = {}

    def front_tables(st, tile):
        key = (id(st), tile)
        if key not in TAB:
            sizes = dfm._table_sizes(R, NL, tile)
            tab = torch.zeros(sum(sizes) + APAD, dtype=torch.int32, device=dev)
            tw = torch.zeros((R, TOPK), dtype=torch.bfloat16, device=dev)
            tids = torch.zeros((R, TOPK), dtype=torch.int32, device=dev)
            stage = torch.zeros(32 * NE, dtype=torch.int32, device=dev)
            e2p, p2t, cte, ctl, nct, npd = torch.split(tab[: sum(sizes)], sizes)
            i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
            md = TrtllmMoERoutingMetadataSlot(
                tile_n=tile, total_num_padded_tokens=npd, expanded_idx_to_permuted_idx=e2p,
                permuted_idx_to_token_idx=p2t, expert_weights=tw, expert_count_histogram=i32(1024),
                num_tokens_per_expert=i32(512), cta_idx_xy_to_batch_idx=cte, cta_idx_xy_to_mn_limit=ctl,
                num_non_exiting_ctas=nct)
            TAB[key] = (tab, tids, tw, stage, md, e2p)
        return TAB[key]

    def routed(st, w, out):
        """MoeDecodeFront + FC1 + FC2 as decode_front.run (tactic: the stock op's tuner pick)."""
        from flashinfer.autotuner import AutoTuner

        mk = dict(routing_logits=st.logits, routing_bias=None, hidden_states=st.xq,
                  hidden_states_scale=st.xsf.view(torch.float8_e4m3fn).reshape(R, -1),
                  gemm1_weights=w["w1"], gemm1_weights_scale=w["s1"].view(torch.float8_e4m3fn), gemm1_bias=None,
                  gemm1_alpha=None, gemm1_beta=None, gemm1_clamp_limit=None, gemm2_weights=w["w2"],
                  gemm2_weights_scale=w["s2"].view(torch.float8_e4m3fn), gemm2_bias=None,
                  output1_scale_scalar=w["g1_scale_c"], output1_scale_gate_scalar=w["g1_alphas"],
                  output2_scale_scalar=w["g2_alphas"], per_token_scale=None, num_experts=NE, top_k=TOPK, n_group=0,
                  topk_group=0, intermediate_size=I, local_expert_offset=0, local_num_experts=NL,
                  routed_scaling_factor=None, routing_method_type=RoutingMethodType.RenormalizeNaive,
                  do_finalize=False, activation_type=act_type, tune_max_num_tokens=1 << (R - 1).bit_length(),
                  enable_pdl=True, output=out)
        tab, tids, tw, stage, md, e2p = front_tables(st, 8)
        inputs = MoeRunnerInputs(output=out, routing_logits=st.logits, topk_ids=tids, expert_weights=tw,
                                 hidden_states=mk["hidden_states"], hidden_states_scale=mk["hidden_states_scale"],
                                 gemm1_lora_delta=None, per_token_scale=None)
        runner, tcfg, rkw = qfr._stock_runner(mk, inputs)
        _, tactic = AutoTuner.get().choose_one(qfr._MOE_OP, [runner], tcfg, inputs.to_list(), **rkw)
        tactic = [-1, -1] if isinstance(tactic, int) else [int(v) for v in tactic]
        tile = tactic[0] if min(tactic) >= 0 else qfr._default_tile_n(R, NL, True)
        if tile != 8:
            tab, tids, tw, stage, md, e2p = front_tables(st, tile)
            inputs = MoeRunnerInputs(output=out, routing_logits=st.logits, topk_ids=tids, expert_weights=tw,
                                     hidden_states=mk["hidden_states"], hidden_states_scale=mk["hidden_states_scale"],
                                     gemm1_lora_delta=None, per_token_scale=None)
        fn = dfm._compile(R, H, NL, tile)
        assert fn is not None, "front compile happens eagerly before capture"
        P = lambda t: cutlass.Int64(t.data_ptr())  # noqa: E731
        fn(from_dlpack(st.xr, assumed_align=16), from_dlpack(st.wr, assumed_align=16),
           from_dlpack(st.logits, assumed_align=16), P(gscale), P(st.xq), P(st.xsf), P(tids), P(tw), P(tab),
           P(stage), cutlass.Int32(0), *XA, stream())
        flat = inputs.to_list()
        mdl = list(md.tensors())
        ws = runner.forward(flat, tactic=tactic, do_preparation=True, da_routing_metadata=mdl, **rkw)
        dv = [f + (".t" if "t" in CURF["f"] else "") for f in CURF["f"] if f in D1V]
        if dv:
            as_t = lambda v: v if isinstance(v, torch.Tensor) else torch.from_dlpack(v)  # noqa: E731
            hq, hsf = as_t(ws[0]).view(torch.uint8), as_t(ws[1]).view(torch.uint8)
            D1[dv[0]](w["w1"], w["s1"], st.xq, st.xsf, md, hq, hsf)
            WSL.append((hq, hsf))
        g2 = runner.forward(flat, tactic=tactic, da_routing_metadata=mdl, da_body_workspace=ws, **rkw)[0]
        g2 = g2 if isinstance(g2, torch.Tensor) else torch.from_dlpack(g2)
        return g2, tw, e2p, tactic

    HCK = {}

    def skg(x, w, tac=(64, 8, 2, 5)):
        """CuTe split-K dense GEMM x @ w^T with PDL. HC mix stand-in: (64, 8, 2, 5) = 80 CTAs (the served HC
        footprint); shared gate_up: (64, 8, 4, 5) = grid [5, 4, 1], the served SGU kernel."""
        out = torch.empty(x.shape[0], w.shape[0], dtype=torch.bfloat16, device=dev)
        tensors = fsk._to_cute_swap(x, w.T, out, None)
        key = (tensors[4], tac)
        if key not in HCK:
            HCK[key] = fsk._get_compiled_splitk_kernel(device_index=dev.index or 0, dtype=x.dtype,
                                                       tactic=fsk.SplitKTactic(*tac), use_pdl=True,
                                                       has_bias=False, leading_dims=tensors[4], early_trigger=False)
        HCK[key](*tensors[:3], stream())
        return out

    hc = skg

    alt = torch.cuda.Stream()
    TACT = {}
    arm_names = a.arms.split(",")
    IR = {}
    FAMS = sorted({n.split(".")[0] for n in arm_names} & {"isl", "fce"})
    if FAMS:
        import q38_isl_tep as it
        import q38_fce_tep as fe
        print("# island kernel", it.__file__, it.d3.__file__, fe.__file__, flush=True)
        sdie = torch.full((1024,), -1, dtype=torch.int32)
        for fam in FAMS:
            for key in sorted({tuple(sorted(n.split(".")[1:])) for n in arm_names if n.split(".")[0] == fam} | {()}):
                tsf = "t" in key
                if fam == "isl":
                    IR[(fam, key)] = it.IslTepRunner(dev, R, sdie, WX[0]["g1_alphas"].float(), WX[0]["g2_alphas"].float(),
                                                     isl_norm, gscale, nb=8, ts=tsf, nts=LAYERS if tsf else 1,
                                                     smem_cap=327680 if "s5" in key else 0,
                                                     opts=[o for o in key if o in ("nox", "nodot", "nobar", "fw")])
                else:
                    IR[(fam, key)] = fe.FceTepRunner(dev, R, sdie, WX[0]["g1_alphas"].float(), WX[0]["g2_alphas"].float(),
                                                     isl_norm, gscale, nb=8, ts=tsf, nts=LAYERS if tsf else 1,
                                                     opts=[o for o in key if o in ("nox", "nodot", "nobar", "fw", "ps", "tmpf",
                                                                                 "w2mid", "w2late", "spread", "xu")])
                print(f"# {fam} {key}", IR[(fam, key)].info(), flush=True)

    FF = {}
    if any(n.split(".")[0] == "fcf" for n in arm_names):
        from sglang.kernels.ops.moe import q38fce_front as ff
        from sglang.kernels.ops.moe import q38fce_isl_tep as ffi
        MAXT = dfm._table_sizes(R, NL, 8)[2]
        A1, A2 = WX[0]["g1_alphas"].float().contiguous(), WX[0]["g2_alphas"].float().contiguous()
        print("# fcf kernel", ff.__file__, "maxt", MAXT, flush=True)
        fkeys = {tuple(sorted(n.split(".")[1:])) for n in arm_names if n.split(".")[0] == "fcf"} | {()}
        fkeys |= {tuple(k for k in key if k != "rb") for key in fkeys if "rb" in key}   # EP twin of every rb key
        for key in sorted(fkeys):
            FF[key] = ff.FceFrontRunner(dev, R, MAXT, ts="t" in key, nts=LAYERS if "t" in key else 1,
                                        opts=ff.OPTS + tuple(k for k in key if k in ff.XOPTS + ("spread", "ps", "w2late")))
            print(f"# fcf {key}", FF[key].info(), flush=True)

    def front8(st, key=(), ls=0):
        """The served MoeDecodeFront with tile 8 tables (decode_front.run's launch) -> (md, tw, e2p). Engine key
        with ll: the 2a-LL front (LL words + the engine's ctrl for its launch tag). Key with rb: the MOEB1 rb front
        (num_local 512, ls = the rank index); otherwise ls = the EP rank's first expert."""
        tab, tids, tw, stage, md, e2p = front_tables(st, 8)
        ll = "ll" in key
        if "rb" in key:
            fn = dfm._compile(R, H, NE, 8, ll=ll, rb=4)
        else:
            fn = dfm._compile(R, H, NL, 8, ll=ll) if LLF else dfm._compile(R, H, NL, 8)
        assert fn is not None, "front compile happens eagerly before capture"
        P = lambda t: cutlass.Int64(t.data_ptr())  # noqa: E731
        xa = (P(FF[key].ctrl) if ll else cutlass.Int64(0),) if LLF else ()
        fn(from_dlpack(st.xr, assumed_align=16), from_dlpack(st.wr, assumed_align=16),
           from_dlpack(st.logits, assumed_align=16), P(gscale), P(st.xq), P(st.xsf), P(tids), P(tw), P(tab),
           P(stage), cutlass.Int32(ls), *xa, stream())
        return md, tw, e2p

    def fcf_call(key, st, w, x, wgu, wd, li, ls=None):
        rb = "rb" in key
        md, tw, e2p = front8(st, key, (a.rb_rank if rb else 0) if ls is None else ls)
        a1, a2 = w.get("_a") or ((A1R, A2R) if rb else (A1, A2))
        g2, sh = FF[key](w["w1"], w["s1"], w["w2"], w["s2"], a1, a2, isl_norm, x, wgu, wd,
                         md.permuted_idx_to_token_idx, md.cta_idx_xy_to_batch_idx, md.cta_idx_xy_to_mn_limit,
                         md.num_non_exiting_ctas, st.xq, st.xsf, ts_slot=li)
        return g2, sh, tw, e2p

    CURF = {"f": ()}
    WSL = []
    D1 = {}
    D1V = {"d1": ("tma", 0), "d1e": ("epi", 0), "d1x": ("exit", 0), "d1g": ("tma", 24), "d1eg": ("epi", 24),
           "d1xg": ("exit", 24)}   # flag -> (FC2 trigger, SMs left to the shared chain)
    for n_ in arm_names:
        fl_ = n_.split(".")
        for dv in [f for f in fl_ if f in D1V]:
            k_ = dv + (".t" if "t" in fl_ else "")
            if k_ in D1:
                continue
            import q38_fc1_drop as fd
            D1[k_] = fd.Fc1DropRunner(dev, R, WX[0]["g1_alphas"].float(), isl_norm, trig=D1V[dv][0],
                                      spare=D1V[dv][1], ts="t" in fl_, nts=LAYERS)
            print("# d1 kernel", k_, fd.__file__, D1[k_].info(), flush=True)

    def drop_fc1(gph):
        """Remove every trtllm-gen FC1 cubin node (a bmm_* kernel node with a bmm_* successor) from the captured graph;
        each predecessor -> successor keeps the predecessor's edge data (PDL), as l44_lowm_drop_fc2."""
        import cuda.bindings.driver as drv
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as ft

        graph = drv.CUgraph(gph.raw_cuda_graph())
        n_ = ft._l44_drv_ok(drv.cuGraphGetNodes(graph, 0))[-1]
        nodes = list(ft._l44_drv_ok(drv.cuGraphGetNodes(graph, n_))[1])
        names = {int(x_): ft._l44_node_name(x_) for x_ in nodes}
        fr, to, ed = ft._l44_edges(graph)
        ins, outs = {}, {}
        for a_, b_, d_ in zip(fr, to, ed):
            ins.setdefault(int(b_), []).append((a_, d_))
            outs.setdefault(int(a_), []).append(b_)
        fc1 = [x_ for x_ in nodes if names[int(x_)].startswith("bmm_")
               and any(names[int(s_)].startswith("bmm_") for s_ in outs.get(int(x_), []))]
        pre = []
        for x_ in fc1:
            succ = outs.get(int(x_), [])
            preds = ins.get(int(x_), [])
            if not pre:
                pre = [names[int(p_)][:72] for p_, _ in preds]
            # D1 (an Fc1Drop node up to 3 hops above) must precede FC2 even if a node in between skips its PDL wait
            d1n, front, seen = None, [p_ for p_, _ in preds], set()
            for _ in range(3):
                nxt = []
                for p_ in front:
                    if int(p_) in seen:
                        continue
                    seen.add(int(p_))
                    if "Fc1Drop" in names[int(p_)]:
                        d1n = p_
                    nxt += [pp for pp, _ in ins.get(int(p_), [])]
                front = nxt
            ft._l44_drv_ok(drv.cuGraphDestroyNode(x_))
            for p_, pe in preds:
                for s_ in succ:
                    ft._l44_add_edge(graph, p_, s_, pe)
            if d1n is not None and all(int(p_) != int(d1n) for p_, _ in preds):
                for s_ in succ:
                    ft._l44_add_edge(graph, d1n, s_, None)
        print("# FC1 predecessors:", pre, flush=True)
        cnt = {}
        for v_ in names.values():
            cnt[v_[:72]] = cnt.get(v_[:72], 0) + 1
        return len(fc1), sorted({names[int(x_)][:96] for x_ in fc1}), cnt

    def layer(flags, q, li, xprev):
        st = S[q][li]
        w = WR[li % len(WR)] if "rb" in flags else WX[li % a.copies]
        wgu, wd, wg = SH[li]
        cur = torch.cuda.current_stream()
        x = hc(hc(xprev, HC[li % 4][0]), HC[li % 4][1])
        if flags[0] == "fcf":
            alt.wait_stream(cur)
            with torch.cuda.stream(alt):
                gate = seg.shared_expert_gate(x, wg)
            g2, sh, tw, e2p = fcf_call(tuple(sorted(flags[1:])), st, w, x, wgu, wd, li)
            cur.wait_stream(alt)
            gate.record_stream(cur)
            return moe_finalize_fuse_shared(g2, e2p, tw, sh, TOPK, enable_pdl=True)
        if flags[0] in ("isl", "fce"):
            ir = IR[(flags[0], tuple(sorted(flags[1:])))]
            ir(w["w1"], w["s1"], w["w2"], w["s2"], x, st.lfix, st.wr, wgu, wd, wg, eoff=0, ts_slot=li)
            return moe_finalize_fuse_shared(ir.g2, ir.e2p, ir.wts, ir.sh, TOPK, enable_pdl=True)
        alt.wait_stream(cur)
        with torch.cuda.stream(alt):
            gate = seg.shared_expert_gate(x, wg)
            gu = skg(x, wgu, (64, 8, 4, 5)) if a.sgu == "sk" else disp(x, wgu)
            if "f" in flags:
                shared = qsd.shared_down_act(gu, wd, warps=a.warps)
                assert shared is not None, "fused down not taken"
            else:
                shared = disp(act(gu), wd)
        out = torch.empty(R, H, dtype=torch.bfloat16, device=dev)
        g2, tw, e2p, tactic = routed(st, w, out)
        TACT[flags] = tactic
        cur.wait_stream(alt)
        for t in (gate, shared):
            t.record_stream(cur)
        return moe_finalize_fuse_shared(g2, e2p, tw, shared, TOPK, enable_pdl=True)

    def set_flags(flags):
        CURF["f"] = tuple(flags)
        _pdl._EP = "p" in flags
        seg._EARLY = "g" in flags
        dfm._EARLY = 2 if "e2" in flags else 1 if "e1" in flags else 0

    x0 = (torch.randn(R, H, device=dev) * 0.5).to(torch.bfloat16)

    def isl_checks(fam, key=()):
        """Island (x = xr, top-k from its own router) vs the served pieces on the same layer state: top-10 ids /
        weights / e2p, x NVFP4 bytes + scales, routed FC2 rows (bitwise targets); act / shared / gate (Q2) against
        fp64; finalize stand-in output island vs stock and both vs fp64."""
        ir = IR[(fam, key)]
        out_c = {}
        set_flags(("p",))
        ok_all = True
        for q in range(a.nsets):
            for li in [int(v) for v in a.check_layers.split(",") if v]:
                st = S[q][li]
                w = WX[li % a.copies]
                wgu, wd, wg = SH[li]
                outb = torch.empty(R, H, dtype=torch.bfloat16, device=dev)
                g2s, tws, e2ps, _ = routed(st, w, outb)
                g2s, tws, e2ps = g2s.clone(), tws.clone(), e2ps.clone()
                tids = front_tables(st, 8)[1].clone()
                gus = skg(st.xr, wgu, (64, 8, 4, 5))
                acts = act(gus)
                shs = disp(acts, wd)
                gates = seg.shared_expert_gate(st.xr, wg)
                fins = moe_finalize_fuse_shared(g2s, e2ps, tws, shs, TOPK)
                ir.ctrl[it.C_ERR] = 0
                ir(w["w1"], w["s1"], w["w2"], w["s2"], st.xr, ir.lbuf, st.wr, wgu, wd, wg, eoff=0)
                fini = moe_finalize_fuse_shared(ir.g2, ir.e2p, ir.wts, ir.sh, TOPK)
                torch.cuda.synchronize()
                c = {}
                c["logits_bitwise"] = bool(torch.equal(ir.lbuf.view(torch.int16), st.lfix.view(torch.int16)))
                es, ei = e2ps.reshape(-1).long(), ir.e2p.long()
                c["e2p_mask_eq"] = bool(torch.equal(es < 0, ei < 0))
                c["n_local"] = int((ei >= 0).sum())
                c["ids_bitwise"] = bool(torch.equal(ir.ids.reshape(R, TOPK).cpu(), tids.cpu().int()))
                c["ids_set_eq"] = bool(all(set(ir.ids.reshape(R, TOPK)[m].tolist()) == set(
                    (st.idn[m] % NE).tolist()) for m in range(R)))
                c["wts_bitwise"] = bool(torch.equal(ir.wts.view(torch.int16), tws.view(torch.int16)))
                c["xq_bitwise"] = bool(torch.equal(ir.xq, st.xq))
                c["xsf_bitwise"] = bool(torch.equal(ir.xsf, st.xsf))
                k_ = (es >= 0) & (ei >= 0)
                ga, gb = g2s[es[k_]], ir.g2[ei[k_]]
                c["g2_rows_bitwise"] = [int((ga.view(torch.int16) == gb.view(torch.int16)).all(dim=1).sum()),
                                        int(k_.sum())]
                x64 = st.xr.double()
                gu64 = x64 @ wgu.double().t()
                act64 = torch.nn.functional.silu(gu64[:, :160]) * gu64[:, 160:]
                sh64 = act64 @ wd.double().t()
                gate64 = torch.sigmoid(x64 @ wg.double())

                def err(t, ref):
                    d_ = t.double() - ref
                    return [round(float(d_.norm() / ref.norm().clamp_min(1e-300)), 7), float(d_.abs().max())]
                c["act_isl_vs64"], c["act_srv_vs64"] = err(ir.act, act64), err(acts, act64)
                c["act_bitwise"] = bool(torch.equal(ir.act.view(torch.int16), acts.view(torch.int16)))
                c["sh_isl_vs64"], c["sh_srv_vs64"] = err(ir.sh, sh64), err(shs, sh64)
                c["sh_bitwise"] = bool(torch.equal(ir.sh.view(torch.int16), shs.view(torch.int16)))
                c["gate_isl_vs64"], c["gate_srv_vs64"] = err(ir.gate, gate64), err(gates, gate64)
                c["gate_bitwise"] = bool(torch.equal(ir.gate.view(torch.int32), gates.view(torch.int32)))
                rt64 = torch.zeros(R, H, dtype=torch.float64, device=dev)
                for m in range(R):
                    for kk in range(TOPK):
                        p_ = int(es[m * TOPK + kk])
                        if p_ >= 0:
                            rt64[m] += tws[m, kk].double() * g2s[p_].double()
                ref = rt64 + sh64
                c["fin_isl_vs64"], c["fin_srv_vs64"] = err(fini, ref), err(fins, ref)
                c["fin_isl_vs_srv"] = err(fini, fins.double())
                c["err_flag"] = int(ir.ctrl[it.C_ERR])
                ok = (c["logits_bitwise"] and c["e2p_mask_eq"] and c["ids_set_eq"] and c["wts_bitwise"]
                      and c["xq_bitwise"] and c["xsf_bitwise"] and c["g2_rows_bitwise"][0] == c["g2_rows_bitwise"][1]
                      and c["fin_isl_vs64"][0] <= 2 * c["fin_srv_vs64"][0] + 1e-4)
                c["ok"] = bool(ok)
                ok_all = ok_all and ok
                out_c[f"{q}/{li}"] = c
                print(f"# {fam}{''.join('.' + k for k in key)} check {q}/{li}:", json.dumps(c), flush=True)
        out_c["all_ok"] = bool(ok_all)
        print(f"# {fam}{''.join('.' + k for k in key)} check all_ok:", ok_all, flush=True)
        return out_c

    def nv_of(q, li):
        idn = S[q][li].idn
        return int(len(np.unique(idn[idn < NL])))

    def chk_layers(q):
        if a.check_layers != "nv":
            return [int(v) for v in a.check_layers.split(",") if v]
        return sorted({0, 17} | {li for li in range(LAYERS) if nv_of(q, li) >= 11})

    def fcf_checks(key=()):
        """Engine behind the served front vs the served pieces on the same layer state (x = xr): routed FC2 rows
        (bitwise, matched per (row, top-k slot) through each side's e2p), weights / e2p mask (same front), act / sh
        (Q2) and the finalize stand-in vs fp64 and vs the served."""
        r_ = FF[key]
        out_c = {}
        set_flags(("p",))
        ok_all = True
        for q in range(a.nsets):
            for li in chk_layers(q):
                st = S[q][li]
                w = WX[li % a.copies]
                wgu, wd, wg = SH[li]
                outb = torch.empty(R, H, dtype=torch.bfloat16, device=dev)
                g2s, tws, e2ps, tac = routed(st, w, outb)
                g2s, tws, e2ps = g2s.clone(), tws.clone(), e2ps.clone()
                gus = skg(st.xr, wgu, (64, 8, 4, 5))
                acts = act(gus)
                shs = disp(acts, wd)
                fins = moe_finalize_fuse_shared(g2s, e2ps, tws, shs, TOPK)
                r_.ctrl[ffi.C_ERR] = 0
                r_.g2.fill_(float("nan"))
                g2e, she, twe, e2pe = fcf_call(key, st, w, st.xr, wgu, wd, 0)
                fini = moe_finalize_fuse_shared(g2e, e2pe, twe, she, TOPK)
                torch.cuda.synchronize()
                c = {"tactic": list(tac), "nv": nv_of(q, li)}
                es, ei = e2ps.reshape(-1).long(), e2pe.reshape(-1).long()
                c["e2p_mask_eq"] = bool(torch.equal(es < 0, ei < 0))
                c["n_local"] = int((ei >= 0).sum())
                c["wts_bitwise"] = bool(torch.equal(twe.view(torch.int16), tws.view(torch.int16)))
                k_ = (es >= 0) & (ei >= 0)
                ga, gb = g2s[es[k_]], g2e[ei[k_]]
                c["g2_rows_bitwise"] = [int((ga.view(torch.int16) == gb.view(torch.int16)).all(dim=1).sum()),
                                        int(k_.sum())]
                x64 = st.xr.double()
                gu64 = x64 @ wgu.double().t()
                act64 = torch.nn.functional.silu(gu64[:, :160]) * gu64[:, 160:]
                sh64 = act64 @ wd.double().t()

                def err(t, ref):
                    d_ = t.double() - ref
                    return [round(float(d_.norm() / ref.norm().clamp_min(1e-300)), 7), float(d_.abs().max())]
                c["act_fcf_vs64"], c["act_srv_vs64"] = err(r_.act, act64), err(acts, act64)
                c["act_bitwise"] = bool(torch.equal(r_.act.view(torch.int16), acts.view(torch.int16)))
                c["sh_fcf_vs64"], c["sh_srv_vs64"] = err(she, sh64), err(shs, sh64)
                c["sh_fcf_vs_srv"] = err(she, shs.double())
                c["sh_bitwise"] = bool(torch.equal(she.view(torch.int16), shs.view(torch.int16)))
                rt64 = torch.zeros(R, H, dtype=torch.float64, device=dev)
                for m in range(R):
                    for kk in range(TOPK):
                        p_ = int(es[m * TOPK + kk])
                        if p_ >= 0:
                            rt64[m] += tws[m, kk].double() * g2s[p_].double()
                ref = rt64 + sh64
                c["fin_fcf_vs64"], c["fin_srv_vs64"] = err(fini, ref), err(fins, ref)
                c["fin_fcf_vs_srv"] = err(fini, fins.double())
                c["fin_finite"] = bool(torch.isfinite(fini.float()).all())
                c["err_flag"] = int(r_.ctrl[ffi.C_ERR])
                ll_ok = True
                if "ll" in key:   # 2a-LL: the engine's last CTA cleared the LL words and reset its counter
                    oa = sum(dfm._table_sizes(R, NL, 8)) + 64
                    c["ll_words_left"] = int((TAB[(id(st), 8)][0][oa: oa + 64] != 0).sum())
                    c["ll_count"] = int(r_.ctrl[ff.C_LL])
                    ll_ok = c["ll_words_left"] == 0 and c["ll_count"] == 0
                ok = (c["e2p_mask_eq"] and c["wts_bitwise"] and c["g2_rows_bitwise"][0] == c["g2_rows_bitwise"][1]
                      and c["fin_finite"] and c["err_flag"] == 0 and ll_ok
                      and c["fin_fcf_vs64"][0] <= 2 * c["fin_srv_vs64"][0] + 1e-4)
                c["ok"] = bool(ok)
                ok_all = ok_all and ok
                out_c[f"{q}/{li}"] = c
                print(f"# fcf{''.join('.' + k for k in key)} check {q}/{li}:", json.dumps(c), flush=True)
        out_c["all_ok"] = bool(ok_all)
        print(f"# fcf{''.join('.' + k for k in key)} check all_ok:", ok_all, flush=True)
        return out_c

    def rb_checks(key):
        """MOEB1 rb vs EP4 on one layer state (x = xr), all 4 ranks each (EP: weight / alpha slices r*128.., local
        start r*128; RB: 512-expert weights, local start r): one owner per (token, k) slot, nct == hi - lo,
        cte[:nct] == sorted union[lo:hi], RB owner's FC2 row bitwise the EP owner's, ids / tw bitwise, err 0, LL words
        cleared; finalize sum over ranks (shared partial on rank 0 only) EP vs RB vs fp64 (Q2)."""
        kep = tuple(k for k in key if k != "rb")
        sz = dfm._table_sizes(R, NL, 8)
        assert sz == dfm._table_sizes(R, NE, 8), (sz, dfm._table_sizes(R, NE, 8))
        o_cte, o_nct = sz[0] + sz[1], sz[0] + sz[1] + sz[2] + sz[3]
        oa = sum(sz) + 64
        nslot = R * TOPK
        out_c = {}
        set_flags(("p",) + tuple(f for f in key if f in ("e1", "e2")))
        ok_all = True

        def err(t, ref):
            d_ = t.double() - ref
            return [round(float(d_.norm() / ref.norm().clamp_min(1e-300)), 7), float(d_.abs().max())]
        for q in range(a.nsets):
            for li in chk_layers(q):
                st = S[q][li]
                wf = WR[li % len(WR)]
                wgu, wd, wg = SH[li]
                tab = front_tables(st, 8)[0]
                runs = {}
                for mode in ("ep", "rb"):
                    for r in range(4):
                        k_ = kep if mode == "ep" else key
                        rr = FF[k_]
                        if mode == "ep":
                            sl = slice(r * NL, (r + 1) * NL)
                            w = {k: wf[k][sl] for k in ("w1", "s1", "w2", "s2")}
                            w["_a"] = (A1R[sl].contiguous(), A2R[sl].contiguous())
                            ls = r * NL
                        else:
                            w, ls = wf, r
                        rr.ctrl[ffi.C_ERR] = 0
                        rr.g2.fill_(float("nan"))
                        g2e, she, twe, e2pe = fcf_call(k_, st, w, st.xr, wgu, wd, 0, ls=ls)
                        torch.cuda.synchronize()
                        nct = int(tab[o_nct])
                        d = dict(g2=g2e.clone(), sh=she.clone(), tw=twe.clone(), e2p_raw=e2pe.clone(),
                                 e2p=e2pe.reshape(-1).long().clone(), tids=front_tables(st, 8)[1].clone(), nct=nct,
                                 cte=tab[o_cte:o_cte + max(nct, 0)].long().cpu().numpy(), err=int(rr.ctrl[ffi.C_ERR]))
                        if "ll" in key:
                            d["ll_left"] = int((tab[oa: oa + 64] != 0).sum())
                            d["ll_count"] = int(rr.ctrl[ff.C_LL])
                        runs[(mode, r)] = d
                U = np.unique(st.idn)
                nu = len(U)
                c = {"U": nu, "nv_ep": [int(((U >= r * NL) & (U < (r + 1) * NL)).sum()) for r in range(4)],
                     "rb_max": -(-nu // 4)}
                ref = runs[("ep", 0)]
                c["ids_eq"] = all(torch.equal(v["tids"], ref["tids"]) for v in runs.values())
                c["ids_set_eq"] = all(set(ref["tids"][m].tolist()) == set(st.idn[m].tolist()) for m in range(R))
                c["tw_bitwise"] = all(torch.equal(v["tw"].view(torch.int16), ref["tw"].view(torch.int16))
                                      for v in runs.values())
                own = {}
                for mode in ("ep", "rb"):
                    E2 = torch.stack([runs[(mode, r)]["e2p"] for r in range(4)])
                    c[f"{mode}_one_owner"] = bool(((E2 >= 0).sum(0) == 1).all())
                    own[mode] = (E2 >= 0).int().argmax(0).cpu()
                c["moved_slots"] = int((own["ep"] != own["rb"]).sum())
                c["rb_nct"] = [runs[("rb", r)]["nct"] for r in range(4)]
                c["ep_nct"] = [runs[("ep", r)]["nct"] for r in range(4)]
                rb_ok, ep_ok = True, True
                for r in range(4):
                    lo, hi = (r * nu) // 4, ((r + 1) * nu) // 4
                    d = runs[("rb", r)]
                    rb_ok = rb_ok and d["nct"] == hi - lo and np.array_equal(d["cte"], U[lo:hi])
                    loc = U[(U >= r * NL) & (U < (r + 1) * NL)] - r * NL
                    ep_ok = ep_ok and runs[("ep", r)]["nct"] == len(loc) and np.array_equal(runs[("ep", r)]["cte"], loc)
                c["rb_chunks_ok"], c["ep_tables_ok"] = bool(rb_ok), bool(ep_ok)
                eq, tot = 0, 0
                rt64 = torch.zeros(R, H, dtype=torch.float64, device=dev)
                twf = ref["tw"].reshape(-1)
                for s_ in range(nslot):
                    re_, rr_ = int(own["ep"][s_]), int(own["rb"][s_])
                    pe, pr = int(runs[("ep", re_)]["e2p"][s_]), int(runs[("rb", rr_)]["e2p"][s_])
                    if pe < 0 or pr < 0:
                        continue
                    ge, gr = runs[("ep", re_)]["g2"][pe], runs[("rb", rr_)]["g2"][pr]
                    tot += 1
                    eq += int(torch.equal(ge.view(torch.int16), gr.view(torch.int16)))
                    rt64[s_ // TOPK] += twf[s_].double() * ge.double()
                c["g2_rows_bitwise"] = [eq, tot]
                c["err"] = [runs[k_]["err"] for k_ in sorted(runs)]
                if "ll" in key:
                    c["ll_left"] = [runs[k_]["ll_left"] for k_ in sorted(runs)]
                    c["ll_count"] = [runs[k_]["ll_count"] for k_ in sorted(runs)]
                sh0 = ref["sh"]
                z = torch.zeros_like(sh0)

                def fin(mode):
                    acc = torch.zeros(R, H, dtype=torch.float32, device=dev)
                    for r in range(4):
                        d = runs[(mode, r)]
                        acc += moe_finalize_fuse_shared(d["g2"], d["e2p_raw"], d["tw"], d["sh"] if r == 0 else z,
                                                        TOPK).float()
                    return acc.to(torch.bfloat16)
                fe, fr = fin("ep"), fin("rb")
                ref64 = rt64 + sh0.double()
                c["fin_ep_vs64"], c["fin_rb_vs64"] = err(fe, ref64), err(fr, ref64)
                c["fin_rb_vs_ep"] = err(fr, fe.double())
                c["fin_bitwise_frac"] = round(float((fr.view(torch.int16) == fe.view(torch.int16)).float().mean()), 5)
                c["fin_finite"] = bool(torch.isfinite(fr.float()).all() and torch.isfinite(fe.float()).all())
                ok = (c["ids_eq"] and c["ids_set_eq"] and c["tw_bitwise"] and c["ep_one_owner"] and c["rb_one_owner"]
                      and c["rb_chunks_ok"] and c["ep_tables_ok"] and eq == tot and tot == nslot
                      and not any(c["err"]) and c["fin_finite"]
                      and (("ll" not in key) or (not any(c["ll_left"]) and not any(c["ll_count"])))
                      and c["fin_rb_vs64"][0] <= 2 * c["fin_ep_vs64"][0] + 1e-4)
                c["ok"] = bool(ok)
                ok_all = ok_all and ok
                out_c[f"{q}/{li}"] = c
                print(f"# rb_check fcf{''.join('.' + k for k in key)} {q}/{li}:", json.dumps(c), flush=True)
        out_c["all_ok"] = bool(ok_all)
        print(f"# rb_check fcf{''.join('.' + k for k in key)} all_ok:", ok_all, flush=True)
        return out_c

    def run(flags, q):
        x = x0
        for li in range(LAYERS):
            x = layer(flags, q, li, x)
        return x

    arms = [tuple(s.split(".")) for s in a.arms.split(",")]
    if FF:
        res["checks"]["fcf"] = fcf_checks()
        for key in sorted(k for k in FF if k and not set(k) & {"t", "np", "rb"}):
            res["checks"][".".join(("fcf",) + key)] = fcf_checks(key)
        for key in sorted(k for k in FF if "rb" in k and not set(k) & {"t", "np"}):
            res["checks"][".".join(("fcf",) + key)] = rb_checks(key)
    for fam in FAMS:
        res["checks"][fam] = isl_checks(fam)
        for key in sorted(k for f_, k in IR if f_ == fam and k and not set(k) & {"nox", "nodot", "nobar", "fw", "t"}):
            res["checks"][".".join((fam,) + key)] = isl_checks(fam, key)
    G, OUT = {}, {}
    for flags in arms:
        set_flags(flags)
        for q in range(a.nsets):
            e1 = run(flags, q).clone()
            e2 = run(flags, q).clone()
            torch.cuda.synchronize()
            cs = torch.cuda.Stream()
            cs.wait_stream(torch.cuda.current_stream())
            surg = "n1" in flags or any(f in D1V for f in flags)
            gph = torch.cuda.CUDAGraph(keep_graph=True) if surg else torch.cuda.CUDAGraph()
            WSL.clear()
            with torch.cuda.graph(gph, stream=cs):
                gout = run(flags, q)
            if surg:
                nd, dn, cnt = drop_fc1(gph)
                print(f"# {'.'.join(flags)}/{q}: FC1 cubin nodes dropped {nd} ({dn}); d1 calls {len(WSL)}", flush=True)
                if q == 0:
                    print("# graph kernel nodes:", json.dumps(cnt), flush=True)
                res.setdefault("surgery", {})[".".join(flags) + f"/{q}"] = dict(dropped=nd, names=dn, d1=len(WSL))
                gph.instantiate()
                for hq_, hsf_ in WSL:   # poison: the graph's FC2 must read only what D1 wrote
                    hq_.fill_(0xFF)
                    hsf_.fill_(0xFF)
                torch.cuda.synchronize()
            gph.replay()
            torch.cuda.synchronize()
            G[(flags, q)] = (gph, gout)
            OUT[(flags, q)] = dict(eager=e1, eager2=e2, graph=gout.clone())
    set_flags(())
    # numerics: graph == eager per arm; every arm == the first arm (same forward)
    num = {}
    for (flags, q), o in OUT.items():
        ref = OUT[(arms[0], q)]["graph"]
        num[".".join(flags) + f"/{q}"] = dict(
            eager_eq_eager2=bool(torch.equal(o["eager"].view(torch.int16), o["eager2"].view(torch.int16))),
            graph_eq_eager=bool(torch.equal(o["graph"].view(torch.int16), o["eager"].view(torch.int16))),
            eq_first_arm=bool(torch.equal(o["graph"].view(torch.int16), ref.view(torch.int16))),
            rel_first_arm=float((o["graph"].float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)),
            finite=bool(torch.isfinite(o["graph"].float()).all()))
    for (flags, q), o in OUT.items():
        if "bal" in flags:
            tw = tuple(f for f in flags if f != "bal")
            if (tw, q) in OUT:
                num[".".join(flags) + f"/{q}"]["eq_twin"] = bool(torch.equal(o["graph"].view(torch.int16),
                                                                               OUT[(tw, q)]["graph"].view(torch.int16)))
    res["checks"]["chain"] = num
    res["meta"]["tactic"] = {".".join(k): v for k, v in TACT.items()}
    print("# chain numerics:", json.dumps(num), flush=True)
    print("# tactic:", res["meta"]["tactic"], flush=True)

    # ---- timing: arms alternated per round; per round the median replay per forward, mean over forwards
    T = {".".join(f): [] for f in arms}
    TS_ = {".".join(f): [] for f in arms}     # per round, per set (us/layer): load-slope regressions
    for _ in range(a.rounds):
        for flags in arms:
            per = []
            for q in range(a.nsets):
                gph = G[(flags, q)][0]
                ts = []
                for _ in range(a.iters):
                    e0, e1_ = torch.cuda.Event(True), torch.cuda.Event(True)
                    e0.record()
                    gph.replay()
                    e1_.record()
                    e1_.synchronize()
                    ts.append(e0.elapsed_time(e1_) * 1e3 / LAYERS)
                per.append(statistics.median(ts))
            T[".".join(flags)].append(statistics.fmean(per))
            TS_[".".join(flags)].append([round(x, 3) for x in per])
    res["time_sets"] = TS_
    base = ".".join(arms[0])
    summ = {}
    for k, v in T.items():
        d = [x - y for x, y in zip(v, T[base])]
        summ[k] = dict(us_layer=round(statistics.median(v), 3), d_first=round(statistics.median(d), 3),
                       d_sd=round(statistics.pstdev(d), 3), rounds=[round(x, 3) for x in v])
        print(f"TIME {k:12s} {summ[k]['us_layer']:8.3f} us/layer  d vs {base}: {summ[k]['d_first']:+.3f} "
              f"(sd {summ[k]['d_sd']:.3f})", flush=True)
    res["time"] = summ

    # ---- island stamps: one replay of the stamped build's graph per forward, per layer per CTA (ns vs median wait)
    SLF = {"isl": {0: "entry", 1: "wait", 9: "router_arrive", 10: "R_seen", 2: "tables", 3: "first_claim",
                   4: "first_tma", 5: "first_data", 6: "first_acc", 7: "last_fc1_flag", 8: "first_fc2_acc",
                   11: "producer_done", 12: "epi_done", 13: "exit", 31: "sdown_done"},
           "fce": {0: "entry", 1: "wait", 9: "router_arrive", 10: "R_seen", 2: "tables", 4: "first_tma",
                   5: "fc1_first_data", 14: "fc1_all_data", 6: "fc1_acc", 7: "last_ll_store", 15: "fc2_w_seen",
                   3: "b2_ready", 8: "fc2_acc", 11: "producer_done", 12: "epi_done", 13: "exit", 31: "sdown_done"},
           "fcf": {0: "entry", 1: "wait", 2: "tables", 4: "first_tma", 5: "fc1_first_data", 14: "fc1_all_data",
                   6: "fc1_acc", 7: "last_ll_store", 15: "fc2_w_seen", 3: "b2_ready", 8: "fc2_acc", 9: "pairs_done",
                   10: "S_seen", 11: "producer_done", 12: "epi_done", 13: "exit", 16: "x_ready", 17: "pair0_done",
                   20: "sdown_done"}}
    NV = [[len(np.unique(S[q][li].idn[S[q][li].idn < NL])) for li in range(LAYERS)] for q in range(a.nsets)]
    res["meta"]["nv"] = NV
    res["stamps"] = {}
    res["stamps_nv"] = {}
    res["stamps_kind"] = {}
    KF = {4: "first_tma", 14: "fc1_all_data", 6: "fc1_acc", 7: "last_ll_store", 15: "fc2_w_seen", 3: "b2_ready",
          10: "S_seen", 20: "sdown_done",
          8: "fc2_acc", 11: "producer_done", 13: "exit"}

    def cta_kinds(irt, nvl, G_):
        """Per CTA: bal table kind (piece quarters + E / L units) or E4's job count, for one layer's nv."""
        if getattr(irt.k, "bal", False) and irt.k.nvb0 <= nvl <= irt.k.nvb1:
            from sglang.kernels.ops.moe.q38fce_front import bal_decode
            jm_ = irt.jm.view(G_, -1).cpu().numpy().astype(np.int64) & 0xFFFFFFFF
            out = []
            for c in range(G_):
                ps, us = bal_decode(int(jm_[c, 2 * (nvl - irt.k.nvb0)]), int(jm_[c, 2 * (nvl - irt.k.nvb0) + 1]))
                out.append("+".join(str(x[3]) for x in ps) + "|" + "".join("L" if u[2] else "E" for u in us))
            return out
        return [f"{len(range(c, nvl * 20, G_))}J" for c in range(G_)]
    for ft in [f for f in arms if f[0] in ("isl", "fce", "fcf") and "t" in f]:
        SL = SLF[ft[0]]
        irt = FF[tuple(sorted(ft[1:]))] if ft[0] == "fcf" else IR[(ft[0], tuple(sorted(ft[1:])))]
        stres = {}
        bynv = {}
        for q in range(a.nsets):
            irt.tsb.zero_()
            G[(ft, q)][0].replay()
            torch.cuda.synchronize()
            tb = irt.tsb.view(LAYERS, irt.k.G, 32).long().cpu().numpy()
            per = {v: {"p50": [], "max": [], "min": []} for v in SL.values()}
            for li in range(LAYERS):
                t = tb[li]
                w_ = t[:, 1]
                ref = int(np.median(w_))
                lay = {}
                for sl, nm in SL.items():
                    col = t[:, sl]
                    if ft[0] == "fcf" and sl in (16, 17):   # pair CTAs only (their entry / wait clock slots)
                        col = t[irt.k.p0: irt.k.p0 + 40, sl]
                    v = col[col != 0]
                    if len(v) == 0:
                        continue
                    d_ = (((v - ref + (1 << 31)) % (1 << 32)) - (1 << 31)) / 1e3
                    per[nm]["p50"].append(float(np.median(d_)))
                    per[nm]["max"].append(float(d_.max()))
                    per[nm]["min"].append(float(d_.min()))
                    lay[nm] = (float(np.median(d_)), float(d_.max()))
                if 11 <= NV[q][li] <= 14:
                    kinds = cta_kinds(irt, NV[q][li], irt.k.G)
                    wt = t[:, 2][t[:, 2] != 0]
                    tref = int(np.median(wt)) if len(wt) else ref
                    for kd in set(kinds):
                        sel = np.array([x == kd for x in kinds])
                        e_ = res["stamps_kind"].setdefault(".".join(ft), {}).setdefault(f"nv{NV[q][li]}", {}).setdefault(
                            kd, {"n": 0})
                        e_["n"] += int(sel.sum())
                        for sl, nm in KF.items():
                            col = t[sel, sl]
                            v = col[col != 0]
                            if len(v):
                                e_.setdefault(nm, []).append(float(np.median(
                                    (((v - tref + (1 << 31)) % (1 << 32)) - (1 << 31)) / 1e3)))
                if "tables" in lay and "exit" in lay:
                    nvl = NV[q][li]
                    bk = "nv<=10" if nvl <= 10 else ("nv>=15" if nvl >= 15 else f"nv{nvl}")
                    bynv.setdefault(bk, []).append((lay["tables"][0], lay["exit"][1], lay["exit"][1] - lay["tables"][0]))
            stres[str(q)] = {nm: {k: round(float(np.median(v)), 3) for k, v in dd.items() if v}
                             for nm, dd in per.items()}
        res["stamps"][".".join(ft)] = stres
        res["stamps_nv"][".".join(ft)] = {k: dict(n=len(v), tables=round(float(np.median([x[0] for x in v])), 3),
                                                  exit_max=round(float(np.median([x[1] for x in v])), 3),
                                                  tables_to_exit=round(float(np.median([x[2] for x in v])), 3),
                                                  tables_to_exit_mean=round(float(np.mean([x[2] for x in v])), 3))
                                          for k, v in sorted(bynv.items())}
        sk = res["stamps_kind"].get(".".join(ft), {})
        for nvk in sorted(sk):
            for kd in sorted(sk[nvk]):
                e_ = sk[nvk][kd]
                for nm in KF.values():
                    if nm in e_:
                        e_[nm] = round(float(np.median(e_[nm])), 3)
                print(f"# kind {'.'.join(ft)} {nvk} {kd:8s} ctas {e_['n']:4d} (us after tables): "
                      + " ".join(f"{nm} {e_[nm]:.2f}" for nm in KF.values() if nm in e_), flush=True)
        for q, dd in stres.items():
            print(f"# stamps {'.'.join(ft)} forward {q} (us vs median PDL wait; median over 48 layers of per-layer p50 / min / max "
                  f"over CTAs)", flush=True)
            for nm, v in dd.items():
                print(f"   {nm:14s} p50 {v.get('p50', float('nan')):7.3f}  min {v.get('min', float('nan')):7.3f}  "
                      f"max {v.get('max', float('nan')):7.3f}", flush=True)
        print(f"# stamps {'.'.join(ft)} by nv (median over layers; tables p50, exit max, tables->exit max):",
              json.dumps(res["stamps_nv"][".".join(ft)]), flush=True)

    # ---- D1 stamps (arms with a d1 variant and "t"): us after the layer's median PDL wait, median over layers
    D1SL = {1: "prod_tables", 2: "tma_issued", 3: "stage0_in", 4: "stage3_in", 5: "epi_tables", 6: "acc", 7: "stored",
            8: "exit", 9: "entry"}
    for ft in [f for f in arms if "t" in f and any(x in D1V for x in f)]:
        r_ = D1[[x for x in ft if x in D1V][0] + ".t"]
        r_.tsb.zero_()
        r_.calls = 0
        G[(ft, 0)][0].replay()
        torch.cuda.synchronize()
        tb = r_.tsb.view(LAYERS, r_.k.G, 16).long().cpu().numpy()
        per = {nm: {"p50": [], "max": []} for nm in D1SL.values()}
        for li in range(LAYERS):
            t_ = tb[li]
            w_ = t_[:, 0]
            w_ = w_[w_ != 0]
            if len(w_) == 0:
                continue
            ref = int(np.median(w_))
            for sl, nm in D1SL.items():
                v = t_[:, sl]
                v = v[v != 0]
                if len(v):
                    d_ = (((v - ref + (1 << 31)) % (1 << 32)) - (1 << 31)) / 1e3
                    per[nm]["p50"].append(float(np.median(d_)))
                    per[nm]["max"].append(float(d_.max()))
        out_ = {nm: {k: round(float(np.median(v)), 3) for k, v in dd.items() if v} for nm, dd in per.items()}
        res["stamps"][".".join(ft)] = out_
        print(f"# d1 stamps {'.'.join(ft)} (us after the median PDL wait; median over layers of CTA p50 / max)", flush=True)
        for nm, v in out_.items():
            print(f"   {nm:12s} p50 {v.get('p50', float('nan')):7.3f}  max {v.get('max', float('nan')):7.3f}", flush=True)

    # ---- profile: per-layer kernel timeline relative to HC up' end (median over layers of forward 0)
    if a.profile:
        from torch.profiler import ProfilerActivity, profile

        prof_res = {}
        for flags in arms:
            gph = G[(flags, 0)][0]
            gph.replay()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                gph.replay()
                torch.cuda.synchronize()
            path = f"/tmp/moec2_{os.getpid()}.json"
            prof.export_chrome_trace(path)
            ev = [e for e in json.load(open(path))["traceEvents"] if e.get("cat") == "kernel"]
            os.unlink(path)
            ev.sort(key=lambda e: e["ts"])

            kinds = {}
            for e in ev:
                kk = (e["name"][:70], str(e.get("args", {}).get("grid")))
                kinds[kk] = kinds.get(kk, 0) + 1
            print(f"# profile {'.'.join(flags)}: {len(ev)} kernels;", sorted(kinds.items(), key=lambda kv: -kv[1])[:16],
                  flush=True)

            def lab(e):
                n = e["name"]
                gr = e.get("args", {}).get("grid") or [0]
                if "splitk" in n.lower() or "SplitK" in n:
                    return "SGU" if int(np.prod(gr)) == 20 else "HC"
                if "IslTep" in n or "isltep" in n.lower():
                    return "ISL"
                if "FceTep" in n or "fcetep" in n.lower() or "FceFront" in n or "fcefront" in n.lower():
                    return "FCE"
                if "Fc1Drop" in n:
                    return "D1"
                for k_, v_ in (("MoeDecodeFront", "FRONT"), ("gate_sigmoid", "GATE"), ("act_and_mul", "ACT"),
                               ("bmm_E2m1", "FC1"), ("bmm_Bfloat16", "FC2"), ("SharedDownAct", "SDF"),
                               ("finalize", "FIN")):
                    if k_.lower() in n.lower():
                        return v_
                if "gemm" in n.lower() or "cutlass" in n.lower() or "nvjet" in n.lower():
                    return "SDN"
                return "other"

            fins = [i for i, e in enumerate(ev) if lab(e) == "FIN"]
            rec = {}
            names = {}
            for j in range(1, len(fins)):
                seg_ = ev[fins[j - 1] + 1: fins[j] + 1]
                hcs = [e for e in seg_ if lab(e) == "HC"]
                if len(hcs) < 2:
                    continue
                t0 = hcs[1]["ts"] + hcs[1]["dur"]
                seen = {}
                for e in seg_:
                    k_ = lab(e)
                    seen[k_] = seen.get(k_, 0) + 1
                    k2 = k_ if seen[k_] == 1 else f"{k_}#{seen[k_]}"
                    names.setdefault(k2, (e["name"][:90], e.get("args", {}).get("grid"),
                                          e.get("args", {}).get("shared memory"),
                                          e.get("args", {}).get("registers per thread")))
                    r_ = rec.setdefault(k2, {"st": [], "en": []})
                    r_["st"].append(e["ts"] - t0)
                    r_["en"].append(e["ts"] + e["dur"] - t0)
            tl = {k_: dict(st=round(statistics.median(v_["st"]), 2), en=round(statistics.median(v_["en"]), 2),
                           n=len(v_["en"]), name=names[k_]) for k_, v_ in rec.items()}
            prof_res[".".join(flags)] = tl
            print(f"# timeline {'.'.join(flags)} (us after HC up' end, median over layers)", flush=True)
            for k_, v_ in sorted(tl.items(), key=lambda kv: kv[1]["en"]):
                print(f"   {k_:8s} {v_['st']:7.2f} {v_['en']:7.2f}  n={v_['n']}  {v_['name']}", flush=True)
        res["profile"] = prof_res
    json.dump(res, open(a.out, "w"), indent=1)
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
