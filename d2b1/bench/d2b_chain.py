#!/usr/bin/env python3
"""D2B1 rig (copy of mtpeng1/bench/me1_chain.py 12-17 10:5x md5 b58ace37): + arm family `d8e` = d8f with the D2b
rung-1 FP8 FC1 job (sglang.kernels.ops.moe.q38fce_fp8.Fp8Fc1, overlay) between the DA preparation and the DA body;
in the graph the stock FC1 cubin (bmm_E4m3*) node is dropped and Fp8Fc1 feeds its successors (activationDeepSeek),
FFI[0] / FFI[1] poisoned after instantiate. Eager runs Fp8Fc1 then the stock FC1 (which overwrites FFI[0..1]), so
graph == eager and eq_first_arm vs d8f.p are bitwise checks of Fp8Fc1 vs the stock FC1. d8e_check: FFI[0] bytes /
FFI[1] bits vs the stock FC1 on captured and random routing (all 48 runtime rounding forms pv x qv; the best form is
used for the graphs), Fp8Fc1's K-block partials vs a float64 reference. --d8-default 1: the DA at tactic [-1, -1]
(in-server rows-1 form since sglang 8006cc12). Readout line RUNG: front end -> FC1 end, DA vs Fp8Fc1.
MTPENG1 rig (copy of moec14/bench/m14_chain.py 12-17 08:0x md5 0d11135a): + arm family `d8` = the C1 draft island's
served FP8 MoE chain (STRAT4 D2 kill test): main router split-K GEMM [8,4,1] (crafted x' / W' give the captured
top-10, as the fcf front) -> per_token_group_quant_fp8 (128) -> flashinfer trtllm_fp8_block_scale_moe (routing
logits, RenormalizeNaive, DeepSeekFp8 128x128 block scales, do_finalize=False, PDL) on the checkpoint's real MTP FP8
experts [0, 128) (--copies rotated copies); alt stream: shared_expert_gate + shared gate_up split-K [5,4,1] +
act_and_mul + BF16 down (the stock `s` form); join -> the same finalize stand-in as every arm. Flag `p` = PDL_EP as
served. The d8 trtllm tactic is autotuned once per R before capture (the served extend runs the tuned schedS FC1).
Arm family `d8f` (STRAT4 D2a, 08:3x): the served MoeDecodeFront (tables at the FP8 tactic's tile; its NVFP4 x
quant is the timing proxy for an FP8 quant) -> the trtllm-gen FP8 DA body (runner / tactic / kwargs taken from the
stock FP8 op's AutoTuner.choose_one) with static FP8 x; check d8f: DA body vs stock FP8 op on the front's logits.
MOEC14 rig (copy of moec12/bench/m12_chain.py 12-17 07:xx md5 c7561d1b; tk_checks only for tk arms whose
non-tk twin is an arm, so M12OPTS tk arms are checked by fcf_checks + chain eq vs the served arm).
MOEC12 rig (copy of moec10/bench/m10_chain.py 12-17 06:0x md5 4edaf234; + engine opts pg / sfh / shd as the tree has them).
MOEC10 rig (copy of shx2/bench/shx2_chain.py 12-17 05:xx): + engine opt `tk` (TKE: every engine CTA routes from the
front's staging rows itself; the front writes only the LL header and leaves the rows to the engine's last reader).
tk_checks: the tk engine vs its non-tk twin on the same layer state, `reps` launches each (g2 rows / sh / act / tw /
e2p mask bitwise, or under pub the four rings bitwise), LL words and staging rows cleared, C_LL reset; chain eq_twin
for every non-pub tk arm.
SHX2 rig (copy of shx1/bench/shx_chain.py 12-17 04:2x): + flag `ft` on fcf arms (the front's probe stamps, as
moec8 fce_pub_chain), stamped fcf arms run the FceFrontX probe (+ FC2 accumulator-ready stamp: the MMA warp waits on
the first FC2 unit's accumulator barrier after its issues and writes globaltimer into clock slot 6), and a raw per-CTA
stamp dump (--dump, --stamp-reps replays per forward) for the last-exit analysis (shx2/an/lastexit.py).
SHX1 rig (copy of moec6/bench/moec6_chain.py 12-17 03:5x on the stk28 tree; bal dropped): + engine opt `pub`
(moec8 fce_pub_chain's four local rings, pub_checks vs the base engine) and opt `shx` (shared expert off the critical
path). shx_checks: the shx engine's g2 rows / sh / act vs its non-shx twin on the same layer state (bitwise, Q1); in the
chain every shx arm's 48-layer output vs its twin (eq_twin, bitwise; pub arms are timing-only, their finalize reads
stale g2).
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
sys.path.insert(0, Y + "/moef/bench/deps")
sys.path.insert(0, os.environ.get("ISL_KDIR", Y + "/moec3/kernels"))
sys.path.insert(0, os.environ.get("FCE_KDIR", Y + "/moec4/kernels"))
MODEL = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54"
H, I, TOPK, NE, NL, LAYERS = 2560, 640, 10, 512, 128, 48


def load_mtp_fp8(dev, lo=0):
    """The checkpoint's MTP experts [lo, lo + 128) as served (copy of dmoe1/bench/fp8d3_bench.ckpt_weights): w13 =
    [gate; up] E4M3, w2 = down E4M3, fp32 128 x 128 weight_scale_inv."""
    import re

    from safetensors import safe_open
    wm = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))["weight_map"]
    pat = re.compile(r"^(?P<pre>.*(?:mtp|nextn).*?\.experts\.)(?P<e>\d+)\.(?P<p>gate_proj|up_proj|down_proj)\."
                     r"(?P<k>weight|weight_scale_inv|weight_scale)$", re.I)
    found = {}
    for k in wm:
        m = pat.match(k)
        if m:
            found.setdefault(m["pre"], {})[(int(m["e"]), m["p"], m["k"])] = k
    assert found, "no MTP expert keys in the index"
    pre = sorted(found)[0]
    keys = found[pre]
    sk = "weight_scale_inv" if any(k[2] == "weight_scale_inv" for k in keys) else "weight_scale"
    files = {}
    for e in range(lo, lo + NL):
        for p in ("gate_proj", "up_proj", "down_proj"):
            for kk in ("weight", sk):
                files.setdefault(wm[keys[(e, p, kk)]], []).append(keys[(e, p, kk)])
    raw = {}
    for f, names in files.items():
        with safe_open(os.path.join(MODEL, f), framework="pt", device="cpu") as h:
            for n in names:
                raw[n] = h.get_tensor(n)
    g = lambda e, p, kk: raw[keys[(e, p, kk)]]  # noqa: E731
    F8 = torch.float8_e4m3fn
    w13 = torch.stack([torch.cat([g(e, "gate_proj", "weight"), g(e, "up_proj", "weight")]) for e in range(lo, lo + NL)])
    s13 = torch.stack([torch.cat([g(e, "gate_proj", sk), g(e, "up_proj", sk)]) for e in range(lo, lo + NL)]).float()
    w2 = torch.stack([g(e, "down_proj", "weight") for e in range(lo, lo + NL)])
    s2 = torch.stack([g(e, "down_proj", sk) for e in range(lo, lo + NL)]).float()
    assert w13.dtype == F8 and tuple(w13.shape) == (NL, 2 * I, H) and tuple(s13.shape) == (NL, 2 * I // 128, H // 128)
    assert w2.dtype == F8 and tuple(w2.shape) == (NL, H, I) and tuple(s2.shape) == (NL, H // 128, I // 128)
    return dict(w13=w13.to(dev), s13=s13.to(dev).contiguous(), w2=w2.to(dev), s2=s2.to(dev).contiguous(),
                src=f"ckpt:{pre}* [{lo},{lo + NL}) scale={sk}")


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
    ap.add_argument("--nsets", type=int, default=2, help="captured verify forwards (one 48-layer graph each)")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--profile", type=int, default=1)
    ap.add_argument("--sgu", default="sk", help="sk = served CuTe split-K [5,4,1] | disp = unquant dispatch")
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--cap", default="/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/k48/data/cap/*.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-layers", default="0,5,17,33,47")
    ap.add_argument("--skip-down-check", type=int, default=1)
    ap.add_argument("--dump", default="", help="npz: raw per-CTA stamps of every stamped fcf arm")
    ap.add_argument("--stamp-reps", type=int, default=3)
    ap.add_argument("--d8-default", type=int, default=0, help="DA body at tactic [-1, -1] (in-server rows 1)")
    ap.add_argument("--f8e-cl", type=int, default=2, help="Fp8Fc1 cluster size (2: 64-row jobs, 4: 32-row)")
    ap.add_argument("--f8e-fit", type=int, default=1, help="d8e_check fits pv x qv (0: pv 0 qv 0 only)")
    ap.add_argument("--f8e-ts", type=int, default=1, help="eager stamped Fp8Fc1 phase readout after timing")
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
    from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as _fit
    from flashinfer.fused_moe import trtllm_fp8_block_scale_moe as FP8MOE
    PTGQ = _fit.per_token_group_quant_fp8   # the served draft quant (fused_experts_none_to_flashinfer_trtllm_fp8)

    _pdl.get_parallel = lambda: types.SimpleNamespace(tp_size=4, moe_tp_size=1)
    _pdl.apply_trtllm_moe_sm107_pdl()
    disp = lambda x, w: unquant._bf16_gemm_dispatch_impl(x, w, None)  # noqa: E731
    act = lambda x: SiluAndMul.forward_cuda(None, x)  # noqa: E731
    stream = lambda: cuda.CUstream(torch.cuda.current_stream().cuda_stream)  # noqa: E731
    res = {"meta": {"arms": a.arms, "rows": R, "host": os.uname().nodename, "warps": a.warps}, "checks": {}}
    sys.path.insert(0, Y + "/bin")
    from rigserved import served
    served("d8f.p", "D2a DA body (FlashInfer DeepSeek FP8 bmm_E4m3 FC1 + activationDeepSeek + bmm_Bfloat16 FC2) behind "
           "MoeDecodeFront, D2b's OFF arm D2a form (ii) per mtpeng3/README s7 (sglang q38fn-rubin-mtpeng2 8006cc12)")

    # ---- weights
    raw = k5.load_layer(5, dev)
    p0 = k5.prepare(raw)
    isl_norm = (1.0 / raw["w2_in"]).float().reshape(1)
    del raw
    gscale = p0["w13_q"].float().reshape(1).contiguous()
    keys = ("w1", "s1", "w2", "s2", "g1_alphas", "g1_scale_c", "g2_alphas")
    WX = [{k: (p0[k][:NL].clone() if p0[k].dim() >= 1 and p0[k].shape[0] == NE else p0[k]) for k in keys}
          for _ in range(a.copies)]
    del p0
    W8 = []
    if any(n.split(".")[0] in ("d8", "d8f", "d8e") for n in a.arms.split(",")):
        w8 = load_mtp_fp8(dev, 0)
        res["meta"]["mtp_fp8"] = w8.pop("src")
        W8 = [{k: v.clone() for k, v in w8.items()} for _ in range(a.copies)]
        del w8
        print(f"# d8: {a.copies} copies of the MTP FP8 experts ({res['meta']['mtp_fp8']})", flush=True)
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
    SETS, DR = [], []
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
            lay.append((idn - qq * NL) % NE)
        SETS.append(lay)
    res["meta"]["D_r_max_mean"] = float(np.mean(DR))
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

    F8R, K1 = {}, {}

    def fp8_stock(logits, a_q, a_sf, w8):
        return FP8MOE(
            routing_logits=logits, routing_bias=None, hidden_states=a_q, hidden_states_scale=a_sf.t(),
            gemm1_weights=w8["w13"], gemm1_weights_scale=w8["s13"], gemm2_weights=w8["w2"],
            gemm2_weights_scale=w8["s2"], num_experts=NE, top_k=TOPK, n_group=None, topk_group=None,
            intermediate_size=I, local_expert_offset=0, local_num_experts=NL, routed_scaling_factor=1.0,
            routing_method_type=int(RoutingMethodType.RenormalizeNaive), use_shuffled_weight=False,
            weight_layout=0, enable_pdl=True, do_finalize=False)[:3]

    def fp8_runner(w8, a_q, a_sf):
        """MTPENG1 d8f: the MoERunner, tactic and runner kwargs the stock FP8 op uses at R, taken from its
        AutoTuner.choose_one call (tuned first), so the DA body runs the stock op's tactic."""
        if "runner" in F8R:
            return F8R
        from flashinfer.autotuner import AutoTuner, autotune
        logits = torch.randn(R, NE, device=dev).to(torch.bfloat16)
        with autotune(True):
            fp8_stock(logits, a_q, a_sf, w8)
        torch.cuda.synchronize()
        orig = AutoTuner.choose_one

        def spy(self, *args, **kw):
            out = orig(self, *args, **kw)
            inputs = args[3] if len(args) > 3 else kw.get("inputs", [])
            F8R.update(op=args[0], runner=args[1][0], kw={k: v for k, v in kw.items() if k != "inputs"},
                       tactic=out[1], nargs=len(args),
                       inputs=[(type(t).__name__, tuple(t.shape) if hasattr(t, "shape") else None) for t in inputs])
            return out

        AutoTuner.choose_one = spy
        try:
            fp8_stock(logits, a_q, a_sf, w8)
            torch.cuda.synchronize()
        finally:
            AutoTuner.choose_one = orig
        assert "runner" in F8R, "stock FP8 op did not go through AutoTuner.choose_one"
        return F8R

    def routed8(st, w8, a_q, a_sf, fin=True, f8e=False, hook=None):
        """MTPENG1 d8f (STRAT4 D2a timing proxy): the served MoeDecodeFront (router + top-10 + tables; its NVFP4 x
        quant stands in for an FP8 quant of the same size class) -> the trtllm-gen FP8 DeepSeek DA body (FC1, act,
        FC2) on the front's tables at the stock FP8 op's tactic, with FP8 x (a_q, a_sf) from outside the chain."""
        from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs

        f8 = fp8_runner(w8, a_q, a_sf)
        tac = f8["tactic"]
        tac = [-1, -1] if isinstance(tac, int) or a.d8_default else [int(v) for v in tac]
        tile = tac[0] if min(tac) >= 0 else 8
        tab, tids, tw, stage, md, e2p = front_tables(st, tile)
        fn = dfm._compile(R, H, NL, tile)
        assert fn is not None, "front compile happens eagerly before capture"
        P = lambda t: cutlass.Int64(t.data_ptr())  # noqa: E731
        fn(from_dlpack(st.xr, assumed_align=16), from_dlpack(st.wr, assumed_align=16),
           from_dlpack(st.logits, assumed_align=16), P(gscale), P(st.xq), P(st.xsf), P(tids), P(tw), P(tab),
           P(stage), cutlass.Int32(0), *XA, stream())
        out = torch.empty(R, H, dtype=torch.bfloat16, device=dev)
        inputs = MoeRunnerInputs(output=out, routing_logits=st.logits, topk_ids=tids, expert_weights=tw,
                                 hidden_states=a_q, hidden_states_scale=a_sf.t(), gemm1_lora_delta=None,
                                 per_token_scale=None)
        flat = inputs.to_list()
        mdl = list(md.tensors())
        kw = dict(f8["kw"])
        kw["do_finalize"] = fin   # r1b/r4b: the vendored DeepSeek FP8 DA body refuses do_finalize=False
        ws = f8["runner"].forward(flat, tactic=tac, do_preparation=True, da_routing_metadata=mdl, **kw)
        if f8e:   # D2B1: Fp8Fc1 writes FFI[0] / FFI[1] (eager: the stock FC1 in the body overwrites them)
            as_t = lambda v: v if isinstance(v, torch.Tensor) else torch.from_dlpack(v)  # noqa: E731
            f0, f1 = as_t(ws[0]), as_t(ws[1])
            F8E["r"](w8["w13"], w8["s13"], a_q, a_sf.t(), md, tile, f0, f1, PVQV["pv"], PVQV["qv"])
            WSL.append((f0.view(torch.uint8), f1.view(torch.uint8)))
            if hook is not None:
                hook(md, tile, f0, f1)
        r8 = f8["runner"].forward(flat, tactic=tac, da_routing_metadata=mdl, da_body_workspace=ws, **kw)
        g2 = r8[0] if len(r8) else out   # finalized DA bodies write `output` and return [] (r1c/r4c)
        g2 = g2 if isinstance(g2, torch.Tensor) else torch.from_dlpack(g2)
        return g2, tw, e2p, tac, tids

    def d8f_check():
        """Eager, layer state S[0][0]: the stock FP8 op on the front's own logits vs the DA body on the front's
        tables. FC2 rows per (token, top-k slot) through each side's e2p (bitwise expected: same kernels, same
        tactic), routing weights (front arithmetic vs trtllm-gen RenormalizeNaive)."""
        st, w8 = S[0][0], W8[0]
        a_q, a_sf = PTGQ(x0, 128, column_major_scales=True)
        yd, twd, e2pd, tac, tids = routed8(st, w8, a_q, a_sf, fin=True)
        yd = yd.clone()
        torch.cuda.synchronize()
        lg = st.logits.clone()
        g2s, tws, e2ps = fp8_stock(lg, a_q, a_sf, w8)
        torch.cuda.synchronize()
        ys = FP8MOE(routing_logits=lg, routing_bias=None, hidden_states=a_q, hidden_states_scale=a_sf.t(),
                    gemm1_weights=w8["w13"], gemm1_weights_scale=w8["s13"], gemm2_weights=w8["w2"],
                    gemm2_weights_scale=w8["s2"], num_experts=NE, top_k=TOPK, n_group=None, topk_group=None,
                    intermediate_size=I, local_expert_offset=0, local_num_experts=NL, routed_scaling_factor=1.0,
                    routing_method_type=int(RoutingMethodType.RenormalizeNaive), use_shuffled_weight=False,
                    weight_layout=0, enable_pdl=True, do_finalize=True)
        ys = (ys[0] if isinstance(ys, (list, tuple)) else ys).float()
        torch.cuda.synchronize()
        # torch reference from the stock unfinalized rows with the FRONT's weights (isolates the DA body + finalize)
        es = e2ps.reshape(-1)[: R * TOPK].long()
        ref = (g2s[es].float().reshape(R, TOPK, H) * twd.float().reshape(R, TOPK, 1)).sum(1)
        yf = yd.float()
        twd_, tws_ = twd.float(), tws.float().reshape(R, TOPK)
        rel = lambda u, v: float((u - v).norm() / v.norm().clamp_min(1e-30))  # noqa: E731
        return {"tactic": tac, "op": str(F8R.get("op")), "inputs": F8R.get("inputs"),
                "kw_keys": sorted(F8R.get("kw", {}).keys())[:40], "da_fin": True,
                "bitwise_vs_stock_fin": int((yd.float().view(torch.int32) == ys.view(torch.int32)).all(1).sum()),
                "rows": R, "rel_vs_stock_fin": rel(yf, ys), "rel_vs_ref_frontw": rel(yf, ref),
                "rel_stock_vs_ref_frontw": rel(ys, ref), "w_max_abs": float((twd_ - tws_).abs().max()),
                "finite": bool(torch.isfinite(yf).all()), "nz": float(yf.abs().mean())}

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
        from sglang.kernels.ops.moe import q38fce_tep as ffe
        from sglang.kernels.ops.moe import q38fce_tcg_moe as ffd
        import cutlass.cute as cute_

        class FceFrontX(ff.FceFront):
            """SHX2 probe: + FC2 accumulator-ready stamp. After its FC2 issues the MMA warp waits on the first FC2
            unit's accumulator barrier (the epilogue's own wait is unchanged) and writes globaltimer into clock slot 6."""

            @cute_.jit
            def _e_mma(self, base, nv, tsb):
                ffe.FceTep._e_mma(self, base, nv, tsb)
                if cutlass.const_expr(self.ts):
                    bidx_, _, _ = cute_.arch.block_idx()
                    if self._f2(bidx_) < nv * ffe.J2E:
                        self._wait(self._fb(base, ffe.BAC2), 0)
                        if cute_.arch.lane_idx() == 0:
                            self._tsv(tsb, ffd.TS_SLOTS + 6, ffd._gtimer())

        for key in sorted({tuple(sorted(n.split(".")[1:])) for n in arm_names if n.split(".")[0] == "fcf"} | {()}):
            FF[key] = ff.FceFrontRunner(dev, R, MAXT, ts="t" in key, nts=LAYERS if "t" in key else 1,
                                        opts=ff.OPTS + tuple(k for k in key if k in ff.XOPTS + ("spread", "ps", "w2late") + getattr(ff, "M12OPTS", ())))
            if "t" in key:
                k0 = FF[key].k
                FF[key].k = FceFrontX(k0.G, R, MAXT, ts=True, opts=k0.opts)
            print(f"# fcf {key}", FF[key].info(), flush=True)
        NEG0 = -32768
        RINGS = [torch.full((3, 14, 8, H), NEG0, dtype=torch.int16, device=dev).view(torch.bfloat16) for _ in range(4)]
        PUBT = torch.tensor([r_.data_ptr() for r_ in RINGS] + [10 * 8 * H * 2], dtype=torch.int64, device=dev)

    def front8(st, key=()):
        """The served MoeDecodeFront with tile 8 tables (decode_front.run's launch) -> (md, tw, e2p). Engine key
        with ll: the 2a-LL front (LL words + the engine's ctrl for its launch tag)."""
        tab, tids, tw, stage, md, e2p = front_tables(st, 8)
        ll = "ll" in key
        tkw = {}   # MOEC12: tk kwargs only on a TKE tree (the base 9b38878f _compile has none)
        if "tk" in key:
            tkw = dict(tk=True, tkc="tkc" in key, **({"tkr": 8} if "tr" in key else {}))
        fn = dfm._compile(R, H, NL, 8, ts="ft" in CURF["f"], ll=ll, **tkw)
        assert fn is not None, "front compile happens eagerly before capture"
        P = lambda t: cutlass.Int64(t.data_ptr())  # noqa: E731
        xa = (P(FF[key].ctrl) if ll else cutlass.Int64(0),) if LLF else ()
        fn(from_dlpack(st.xr, assumed_align=16), from_dlpack(st.wr, assumed_align=16),
           from_dlpack(st.logits, assumed_align=16), P(gscale), P(st.xq), P(st.xsf), P(tids), P(tw), P(tab),
           P(stage), cutlass.Int32(0), *xa, stream())
        return md, tw, e2p, stage

    def fcf_call(key, st, w, x, wgu, wd, li):
        md, tw, e2p, stage = front8(st, key)
        kw = {"pub": PUBT} if "pub" in key else {}
        if "tk" in key:
            kw.update(stage=stage, local_start=0)
        g2, sh = FF[key](w["w1"], w["s1"], w["w2"], w["s2"], A1, A2, isl_norm, x, wgu, wd,
                         md.permuted_idx_to_token_idx, md.cta_idx_xy_to_batch_idx, md.cta_idx_xy_to_mn_limit,
                         md.num_non_exiting_ctas, st.xq, st.xsf, ts_slot=li, **kw)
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

    def drop_e4m3(gph):
        """D2B1: remove every bmm_E4m3* node (the stock FP8 FC1) from the captured graph; predecessor -> successor
        edges keep the predecessor's edge data, and the Fp8Fc1 node up to 3 hops above precedes the successors."""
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
        fc1 = [x_ for x_ in nodes if names[int(x_)].startswith("bmm_E4m3")]
        pre, nlink = [], 0
        for x_ in fc1:
            succ = outs.get(int(x_), [])
            preds = ins.get(int(x_), [])
            if not pre:
                pre = [names[int(p_)][:72] for p_, _ in preds] + ["->"] + [names[int(s_)][:72] for s_ in succ]
            fn_, front, seen = None, [p_ for p_, _ in preds], set()
            for _ in range(3):
                nxt = []
                for p_ in front:
                    if int(p_) in seen:
                        continue
                    seen.add(int(p_))
                    if "Fp8Fc1" in names[int(p_)] and fn_ is None:
                        fn_ = p_
                    nxt += [pp for pp, _ in ins.get(int(p_), [])]
                front = nxt
            assert fn_ is not None, "no Fp8Fc1 node above the stock FC1"
            ft._l44_drv_ok(drv.cuGraphDestroyNode(x_))
            for p_, pe in preds:
                for s_ in succ:
                    ft._l44_add_edge(graph, p_, s_, pe)
            if all(int(p_) != int(fn_) for p_, _ in preds):
                for s_ in succ:
                    ft._l44_add_edge(graph, fn_, s_, None)
                    nlink += 1
        print("# FC1 neighbours:", pre, "extra Fp8Fc1 edges", nlink, flush=True)
        cnt = {}
        for v_ in names.values():
            cnt[v_[:72]] = cnt.get(v_[:72], 0) + 1
        return len(fc1), sorted({names[int(x_)][:96] for x_ in fc1}), cnt

    def layer(flags, q, li, xprev):
        st = S[q][li]
        w = WX[li % a.copies]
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
        if flags[0] == "d8":   # MTPENG1: the island's served FP8 draft MoE chain (qwen4_decode_moe + D6 deferred)
            w8 = W8[li % a.copies]
            alt.wait_stream(cur)
            with torch.cuda.stream(alt):
                gate = seg.shared_expert_gate(x, wg)
                gu = skg(x, wgu, (64, 8, 4, 5))
                shared = disp(act(gu), wd)
            logits = skg(st.xr, st.wr, (64, 8, 4, 5))   # router [8,4,1]: x' W'^T = the captured top-10
            a_q, a_sf = PTGQ(x, 128, column_major_scales=True)
            g2, tw, e2p = FP8MOE(
                routing_logits=logits, routing_bias=None, hidden_states=a_q, hidden_states_scale=a_sf.t(),
                gemm1_weights=w8["w13"], gemm1_weights_scale=w8["s13"], gemm2_weights=w8["w2"],
                gemm2_weights_scale=w8["s2"], num_experts=NE, top_k=TOPK, n_group=None, topk_group=None,
                intermediate_size=I, local_expert_offset=0, local_num_experts=NL, routed_scaling_factor=1.0,
                routing_method_type=int(RoutingMethodType.RenormalizeNaive), use_shuffled_weight=False,
                weight_layout=0, enable_pdl=True, do_finalize=False)[:3]
            cur.wait_stream(alt)
            for t in (gate, shared):
                t.record_stream(cur)
            return moe_finalize_fuse_shared(g2, e2p, tw, shared, TOPK, enable_pdl=True)
        if flags[0] in ("d8f", "d8e"):   # MTPENG1 D2a: served front -> FP8 DA body (FP8 x static); D2B1 d8e
            w8 = W8[li % a.copies]
            alt.wait_stream(cur)
            with torch.cuda.stream(alt):
                gate = seg.shared_expert_gate(x, wg)
                gu = skg(x, wgu, (64, 8, 4, 5))
                shared = disp(act(gu), wd)
            y = routed8(st, w8, *A8, fin=True, f8e=flags[0] == "d8e")[0]   # DA body finalizes in-kernel
            cur.wait_stream(alt)
            for t in (gate, shared):
                t.record_stream(cur)
            if "k1" in flags:   # D2a form (i): the finalize stand-in at top-k 1 (y + shared in one kernel, as D6 k=1)
                if "k1" not in K1:
                    K1["k1"] = (torch.arange(R, dtype=torch.int32, device=dev),
                                torch.ones(R, 1, dtype=torch.bfloat16, device=dev))
                return moe_finalize_fuse_shared(y, K1["k1"][0], K1["k1"][1], shared, 1, enable_pdl=True)
            return y + shared   # finalize stand-in for d8f: the shared add (the routed sum is already in y)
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
    A8 = PTGQ(x0, 128, column_major_scales=True) if any(n.split(".")[0] in ("d8f", "d8e") for n in a.arms.split(",")) \
        else None   # MTPENG1 d8f: static FP8 x (timing proxy; values do not matter for time)

    F8E, PVQV = {}, {"pv": 0, "qv": 0}
    if any(n.split(".")[0] == "d8e" for n in a.arms.split(",")):
        from sglang.kernels.ops.moe import q38fce_fp8 as f8m
        F8E["r"] = f8m.Fp8Fc1Runner(dev, R, cl=a.f8e_cl)
        F8E["m"] = f8m
        res["meta"]["f8e"] = dict(F8E["r"].info(), file=f8m.__file__)
        print("# d8e Fp8Fc1", json.dumps(res["meta"]["f8e"]), flush=True)

    def d8e_check():
        """D2B1 gate: FFI[0] bytes / FFI[1] bits of Fp8Fc1 vs the stock FC1 on the same tables (valid rows only), on
        captured layer states and two random routings (uniform over 512; all 10 local -> the most tiles, multi-round);
        every runtime form pv x qv; K-block partials vs float64 on the first state and rand_local."""
        f8m, rn = F8E["m"], F8E["r"]
        w8 = W8[0]
        a_q, a_sf = A8
        rng = np.random.default_rng(11)
        sts = [("cap0_l0", S[0][0]), ("cap0_l17", S[0][17]), (f"cap{1 % a.nsets}_l5", S[1 % a.nsets][5]),
               ("rand_uniform", mkstate(np.stack([rng.choice(NE, TOPK, replace=False) for _ in range(R)]))),
               ("rand_local", mkstate(np.stack([rng.choice(NL, TOPK, replace=False) for _ in range(R)])))]
        npv, nqv = (f8m.NPV, f8m.NQV) if a.f8e_fit else (1, 1)
        fit = np.zeros((npv, nqv), dtype=np.int64)
        tot = 0
        out = {"states": {}}
        PVQV.update(pv=0, qv=0)
        for name, st in sts:
            cap = {}

            def hook(md, tile, f0, f1):
                cap.update(md=md, tile=tile, f0=f0, f1=f1, m0=f0.view(torch.uint8).clone(),
                           m1=f1.view(torch.int32).clone())
            WSL.clear()
            routed8(st, w8, a_q, a_sf, fin=True, f8e=True, hook=hook)
            torch.cuda.synchronize()
            WSL.clear()
            md, tile = cap["md"], cap["tile"]
            s0, s1 = cap["f0"].view(torch.uint8).clone(), cap["f1"].view(torch.int32).clone().reshape(-1)
            nct = int(md.num_non_exiting_ctas.reshape(-1)[0])
            npd = int(md.total_num_padded_tokens.reshape(-1)[0])
            ctl = md.cta_idx_xy_to_mn_limit.reshape(-1)[:nct].cpu().tolist()
            cte = md.cta_idx_xy_to_batch_idx.reshape(-1)[:nct].cpu().tolist()
            p2t = md.permuted_idx_to_token_idx.reshape(-1).cpu().tolist()
            val = [y * tile + k for y in range(nct) for k in range(ctl[y] - y * tile)]
            Pv = torch.tensor(val, dtype=torch.long, device=dev)
            i1 = (torch.arange(10, device=dev).view(10, 1) * npd + Pv.view(1, -1)).reshape(-1)
            st0, st1 = s0[Pv], s1[i1]
            m0, m1 = cap["m0"][Pv], cap["m1"].reshape(-1)[i1]
            bd = (m0.int() - st0.int()).abs()
            rec = dict(nct=nct, npd=npd, tile=tile, valid=len(val), jobs=10 * nct, d_bytes=int((m0 != st0).sum()),
                       d_bytes_max=int(bd.max()) if bd.numel() else 0, d_scales=int((m1 != st1).sum()),
                       scale_rel_max=float(((m1.view(torch.float32) - st1.view(torch.float32)).abs()
                                            / st1.view(torch.float32).abs().clamp_min(1e-30)).max()))
            z0, z1 = torch.zeros_like(cap["f0"]), torch.zeros_like(cap["f1"])
            for pv in range(npv):
                for qv in range(nqv):
                    rn(w8["w13"], w8["s13"], a_q, a_sf.t(), md, tile, z0, z1, pv, qv)
                    torch.cuda.synchronize()
                    fit[pv, qv] += int((z0.view(torch.uint8)[Pv] != st0).sum()) + int(
                        (z1.view(torch.int32).reshape(-1)[i1] != st1).sum())
            tot += st0.numel() + st1.numel()
            if name in ("cap0_l0", "rand_local"):   # partials vs float64 (MMA / layout / staging check)
                dbg = rn.dbg_buffer(10 * nct, dev)
                rn(w8["w13"], w8["s13"], a_q, a_sf.t(), md, tile, z0, z1, 0, 0, dbg=dbg)
                torch.cuda.synchronize()
                dv = dbg.view(10 * nct, 128, f8m.KB, f8m.NTMAX).double()
                xs = a_sf.t().double()
                err, emax, deq = 0.0, 0.0, []
                for jp in range(10 * nct):
                    y, rb = divmod(jp, 10)
                    e = cte[y]
                    W = w8["w13"][e, rb * 128:(rb + 1) * 128].double().view(128, f8m.KB, 128)
                    for k in range(ctl[y] - y * tile):
                        tok = p2t[y * tile + k]
                        X = a_q[tok].double().view(f8m.KB, 128)
                        ref = (W * X.unsqueeze(0)).sum(-1)                     # [128, 20]
                        got = dv[jp, :, :, k]
                        e_ = float(((got - ref).abs() / ref.abs().clamp_min(1e-6)).max())
                        emax = max(emax, e_)
                        acc = (ref * xs[:, tok].view(1, -1) * w8["s13"][e, rb].double().view(1, -1)).sum(-1)
                        p = y * tile + k
                        sd = st0[val.index(p), rb * 128:(rb + 1) * 128]
                        q8 = sd.view(torch.float8_e4m3fn).double() * float(st1.view(torch.float32)[rb * len(val) + val.index(p)])
                        deq.append((float((q8 - acc).norm()), float(acc.norm())))
                rec["partials_relmax_vs_f64"] = emax
                rec["stock_deq_rel_vs_f64"] = (sum(a_ ** 2 for a_, _ in deq) ** 0.5) / max(1e-30, sum(b_ ** 2 for _, b_ in deq) ** 0.5)
            out["states"][name] = rec
            print(f"# d8e_check {name}: {json.dumps(rec)}", flush=True)
        best = np.unravel_index(int(np.argmin(fit)), fit.shape)
        PVQV.update(pv=int(best[0]), qv=int(best[1]))
        out.update(fit=fit.tolist(), compared=tot, best=dict(PVQV), best_mismatch=int(fit[best]),
                   bitwise=bool(fit[best] == 0), exact_forms=[[int(i), int(j)] for i, j in zip(*np.nonzero(fit == 0))])
        print(f"# d8e_check fit (mismatches of {tot} compared, pv x qv): {fit.tolist()}; best {PVQV} "
              f"mismatch {int(fit[best])}", flush=True)
        return out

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
                if c["g2_rows_bitwise"][0] != c["g2_rows_bitwise"][1]:   # MOEC14: where the bad bits sit (s2a cause)
                    mm = ga.view(torch.int16) != gb.view(torch.int16)
                    sl = k_.nonzero().flatten().tolist()
                    dg = []
                    for rb in mm.any(dim=1).nonzero().flatten().tolist()[:6]:
                        bm = mm[rb].reshape(H // 128, 128)
                        blk = bm.any(dim=1).nonzero().flatten().tolist()
                        ln = bm[blk[0]].nonzero().flatten().tolist()
                        dg.append({"slot": sl[rb], "blocks": blk, "n_rows_blk0": len(ln), "rows_blk0": ln[:32]})
                    c["bad_diag"] = dg
                    g2e2, _, _, e2pe2 = fcf_call(key, st, w, st.xr, wgu, wd, 0)   # second launch: same bad rows?
                    torch.cuda.synchronize()
                    gb2 = g2e2[e2pe2.reshape(-1).long()[k_]]
                    c["relaunch_eq"] = bool(torch.equal(gb2.view(torch.int16), gb.view(torch.int16)))
                    c["relaunch_rows_bitwise"] = int((ga.view(torch.int16) == gb2.view(torch.int16)).all(dim=1).sum())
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
                if "tk" in key:   # TKE: the engine's last CTA cleared the staging rows
                    c["stage_left"] = int((TAB[(id(st), 8)][3] != 0).sum())
                    ll_ok = ll_ok and c["stage_left"] == 0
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

    def pub_checks(key):
        """The pub engine's four rings vs the base engine's g2 / sh on the same layer state (bitwise, -0 -> +0); the base
        is the key without pub and shx (the served engine) when that arm exists."""
        bk = tuple(k for k in key if k not in ("pub", "shx") + getattr(ff, "M12OPTS", ()) + ("ps",))  # MOEC12: vs served
        if bk not in FF:
            bk = tuple(k for k in key if k != "pub")
        assert bk in FF, ("pub_checks needs the base arm", bk)
        set_flags(("p",))
        out_c, ok_all = {"base": ".".join(bk)}, True
        for q in range(a.nsets):
            for li in chk_layers(q):
                st = S[q][li]
                w = WX[li % a.copies]
                wgu, wd, wg = SH[li]
                FF[bk].g2.fill_(float("nan"))
                g2e, she, twe, e2pe = fcf_call(bk, st, w, st.xr, wgu, wd, 0)
                g2e, she, e2pe = g2e.clone(), she.clone(), e2pe.clone()
                for r_ in RINGS:
                    r_.view(torch.int16).fill_(NEG0)
                FF[key].ctrl[ffi.C_ERR] = 0
                fcf_call(key, st, w, st.xr, wgu, wd, 0)
                torch.cuda.synchronize()
                ei = e2pe.reshape(-1).long().cpu()
                g2i = g2e.view(torch.int16)
                shi = she.view(torch.int16)
                exp = torch.full((14, 8, H), NEG0, dtype=torch.int16, device=dev)
                nloc = 0
                for m in range(R):
                    for kk in range(TOPK):
                        p_ = int(ei[m * TOPK + kk])
                        if p_ >= 0:
                            exp[kk, m] = g2i[p_]
                            nloc += 1
                    exp[TOPK, m] = shi[m]
                exp = torch.where(exp == NEG0, torch.zeros_like(exp), exp)
                for kk in range(14):  # vectors no writer owns stay the marker
                    for m in range(8):
                        own = m < R and (kk == TOPK or (kk < TOPK and int(ei[m * TOPK + kk]) >= 0))
                        if not own:
                            exp[kk, m] = NEG0
                c = {"nv": nv_of(q, li), "n_local": nloc, "err_flag": int(FF[key].ctrl[ffi.C_ERR])}
                for i_, r_ in enumerate(RINGS):
                    got = r_.view(torch.int16)
                    c[f"ring{i_}_slot0_eq"] = bool(torch.equal(got[0], exp))
                    c[f"ring{i_}_bad_vec"] = int((got[0] != exp).any(dim=2).sum())
                    c[f"ring{i_}_slots12_clean"] = bool((got[1:] == NEG0).all())
                ok = c["err_flag"] == 0 and all(c[f"ring{i_}_slot0_eq"] and c[f"ring{i_}_slots12_clean"]
                                                 for i_ in range(4))
                c["ok"] = bool(ok)
                ok_all = ok_all and ok
                out_c[f"{q}/{li}"] = c
                print(f"# pub{''.join('.' + k for k in key)} check {q}/{li}:", json.dumps(c), flush=True)
        out_c["all_ok"] = bool(ok_all)
        print(f"# pub{''.join('.' + k for k in key)} check all_ok:", ok_all, flush=True)
        return out_c

    def shx_checks(key, reps=3):
        """shx engine vs its non-shx twin on the same layer state, `reps` launches each (the decision is timing-
        dependent): g2 rows (matched through each side's e2p), sh, act, tw, e2p mask, all bitwise; error flag clear."""
        tk = tuple(k for k in key if k != "shx")
        assert tk in FF, ("shx_checks needs the twin arm", tk)
        set_flags(("p",))
        out_c, ok_all = {"twin": ".".join(tk)}, True
        for q in range(a.nsets):
            for li in chk_layers(q):
                st = S[q][li]
                w = WX[li % a.copies]
                wgu, wd, wg = SH[li]
                FF[tk].g2.fill_(float("nan"))
                g2t, sht, twt, e2pt = fcf_call(tk, st, w, st.xr, wgu, wd, 0)
                torch.cuda.synchronize()
                g2t, sht, twt, e2pt, actt = g2t.clone(), sht.clone(), twt.clone(), e2pt.clone(), FF[tk].act.clone()
                c = {"nv": nv_of(q, li), "reps": reps, "g2_rows_bitwise": [0, 0], "sh_bitwise": 0, "act_bitwise": 0,
                     "tw_bitwise": 0, "e2p_mask_eq": 0, "err_flag": 0}
                for _ in range(reps):
                    FF[key].ctrl[ffi.C_ERR] = 0
                    FF[key].g2.fill_(float("nan"))
                    FF[key].sh.fill_(float("nan"))
                    FF[key].act.fill_(float("nan"))
                    g2e, she, twe, e2pe = fcf_call(key, st, w, st.xr, wgu, wd, 0)
                    torch.cuda.synchronize()
                    es, ei = e2pt.reshape(-1).long(), e2pe.reshape(-1).long()
                    k_ = (es >= 0) & (ei >= 0)
                    c["g2_rows_bitwise"][0] += int((g2t[es[k_]].view(torch.int16) == g2e[ei[k_]].view(torch.int16))
                                                   .all(dim=1).sum())
                    c["g2_rows_bitwise"][1] += int(k_.sum())
                    c["sh_bitwise"] += int(torch.equal(she.view(torch.int16), sht.view(torch.int16)))
                    c["act_bitwise"] += int(torch.equal(FF[key].act.view(torch.int16), actt.view(torch.int16)))
                    c["tw_bitwise"] += int(torch.equal(twe.view(torch.int16), twt.view(torch.int16)))
                    c["e2p_mask_eq"] += int(torch.equal(es < 0, ei < 0))
                    c["err_flag"] += int(FF[key].ctrl[ffi.C_ERR])
                ok = (c["g2_rows_bitwise"][0] == c["g2_rows_bitwise"][1] and
                      all(c[k_] == reps for k_ in ("sh_bitwise", "act_bitwise", "tw_bitwise", "e2p_mask_eq"))
                      and c["err_flag"] == 0)
                c["ok"] = bool(ok)
                ok_all = ok_all and ok
                out_c[f"{q}/{li}"] = c
                print(f"# shx{''.join('.' + k for k in key)} check {q}/{li}:", json.dumps(c), flush=True)
        out_c["all_ok"] = bool(ok_all)
        print(f"# shx{''.join('.' + k for k in key)} check all_ok:", ok_all, flush=True)
        return out_c

    def tk_checks(key, reps=3):
        """TKE engine vs its non-tk twin on the same layer state, `reps` launches each: g2 rows (matched through each
        side's e2p) / sh / act / tw / e2p mask, under pub the four rings (slot 0, -0 -> +0 as written) and act, all
        bitwise; error flag clear; LL words, staging rows and C_LL cleared after every launch."""
        tw_ = tuple(k for k in key if k not in ("tk", "tkb", "tkc", "tq", "tr"))
        assert tw_ in FF, ("tk_checks needs the twin arm", tw_)
        set_flags(("p",))
        out_c, ok_all = {"twin": ".".join(tw_)}, True
        pub = "pub" in key
        oa = sum(dfm._table_sizes(R, NL, 8)) + 64

        def launch(k_, st, w, wgu, wd):
            FF[k_].ctrl[ffi.C_ERR] = 0
            FF[k_].g2.fill_(float("nan"))
            FF[k_].sh.fill_(float("nan"))
            FF[k_].act.fill_(float("nan"))
            for r_ in RINGS:
                r_.view(torch.int16).fill_(NEG0)
            o = fcf_call(k_, st, w, st.xr, wgu, wd, 0)
            torch.cuda.synchronize()
            o = [t.clone() for t in o] + [FF[k_].act.clone(), torch.stack([r_[0].clone() for r_ in RINGS])]
            tab, stg = TAB[(id(st), 8)][0], TAB[(id(st), 8)][3]
            return o, int(FF[k_].ctrl[ffi.C_ERR]), int((tab[oa: oa + 64] != 0).sum()), int((stg != 0).sum()), int(
                FF[k_].ctrl[ff.C_LL])

        for q in range(a.nsets):
            for li in chk_layers(q):
                st = S[q][li]
                w = WX[li % a.copies]
                wgu, wd, wg = SH[li]
                (g2t, sht, twt, e2pt, actt, rgt), _, _, _, _ = launch(tw_, st, w, wgu, wd)
                c = {"nv": nv_of(q, li), "reps": reps, "g2_rows_bitwise": [0, 0], "sh_bitwise": 0, "act_bitwise": 0,
                     "tw_bitwise": 0, "e2p_mask_eq": 0, "rings_bitwise": 0, "err_flag": 0, "ll_left": 0,
                     "stage_left": 0, "ll_count": 0}
                for _ in range(reps):
                    (g2e, she, twe, e2pe, acte, rge), err_, ll_, sg_, cnt_ = launch(key, st, w, wgu, wd)
                    es, ei = e2pt.reshape(-1).long(), e2pe.reshape(-1).long()
                    k_ = (es >= 0) & (ei >= 0)
                    if not pub:
                        c["g2_rows_bitwise"][0] += int((g2t[es[k_]].view(torch.int16) == g2e[ei[k_]].view(torch.int16))
                                                       .all(dim=1).sum())
                        c["g2_rows_bitwise"][1] += int(k_.sum())
                        c["sh_bitwise"] += int(torch.equal(she.view(torch.int16), sht.view(torch.int16)))
                    c["rings_bitwise"] += int(torch.equal(rge.view(torch.int16), rgt.view(torch.int16)))
                    c["act_bitwise"] += int(torch.equal(acte.view(torch.int16), actt.view(torch.int16)))
                    c["tw_bitwise"] += int(torch.equal(twe.view(torch.int16), twt.view(torch.int16)))
                    c["e2p_mask_eq"] += int(torch.equal(es < 0, ei < 0))
                    c["err_flag"] += err_
                    c["ll_left"] += ll_
                    c["stage_left"] += sg_
                    c["ll_count"] += cnt_
                need = ("act_bitwise", "tw_bitwise", "e2p_mask_eq", "rings_bitwise") + (() if pub else ("sh_bitwise",))
                ok = (c["g2_rows_bitwise"][0] == c["g2_rows_bitwise"][1] and all(c[k_] == reps for k_ in need)
                      and c["err_flag"] == 0 and c["ll_left"] == 0 and c["stage_left"] == 0 and c["ll_count"] == 0)
                c["ok"] = bool(ok)
                ok_all = ok_all and ok
                out_c[f"{q}/{li}"] = c
                print(f"# tk{''.join('.' + k for k in key)} check {q}/{li}:", json.dumps(c), flush=True)
        out_c["all_ok"] = bool(ok_all)
        print(f"# tk{''.join('.' + k for k in key)} check all_ok:", ok_all, flush=True)
        return out_c

    def run(flags, q):
        x = x0
        for li in range(LAYERS):
            x = layer(flags, q, li, x)
        return x

    arms = [tuple(s.split(".")) for s in a.arms.split(",")]
    if FF:
        res["checks"]["fcf"] = fcf_checks()
        for key in sorted(k for k in FF if k and not set(k) & {"t", "np", "npk", "pub", "xsd", "xpb", "xnx", "xnc"}):
            res["checks"][".".join(("fcf",) + key)] = fcf_checks(key)
        for key in sorted(k for k in FF if "pub" in k and not set(k) & {"t", "tk", "tkb", "tkc", "tq", "tr", "xsd", "xpb", "xnx", "xnc"}):  # tk pub arms: tk_checks vs the pub twin
            res["checks"][".".join(("pub",) + key)] = pub_checks(key)
        for key in sorted(k for k in FF if "shx" in k and not set(k) & {"t", "pub"}):
            res["checks"][".".join(("shx",) + key)] = shx_checks(key)
        for key in sorted(k for k in FF if "tk" in k and "t" not in k
                          and tuple(x for x in k if x not in ("tk", "tkb", "tkc", "tq", "tr")) in FF):  # MOEC14
            res["checks"][".".join(("tk",) + key)] = tk_checks(key)
    for fam in FAMS:
        res["checks"][fam] = isl_checks(fam)
        for key in sorted(k for f_, k in IR if f_ == fam and k and not set(k) & {"nox", "nodot", "nobar", "fw", "t"}):
            res["checks"][".".join((fam,) + key)] = isl_checks(fam, key)
    if any(f[0] == "d8" for f in arms):   # MTPENG1: tune the d8 trtllm FP8 tactic at R before any capture
        from flashinfer.autotuner import autotune
        f8 = next(f for f in arms if f[0] == "d8")
        set_flags(f8)
        try:
            with autotune(True):
                layer(f8, 0, 0, x0)
            torch.cuda.synchronize()
            res["meta"]["d8_autotune"] = "ok"
        except Exception as ex:  # noqa: BLE001
            res["meta"]["d8_autotune"] = repr(ex)[:300]
        print("# d8 autotune at rows", R, res["meta"]["d8_autotune"], flush=True)
    if any(f[0] == "d8e" for f in arms):   # D2B1: Fp8Fc1 vs the stock FC1 (eager; fits the rounding form)
        set_flags(next(f for f in arms if f[0] == "d8e"))
        fp8_runner(W8[0], *A8)
        try:
            res["checks"]["d8e"] = d8e_check()
        except Exception as ex:  # noqa: BLE001
            import traceback
            res["checks"]["d8e"] = {"error": repr(ex)[:400], "tb": traceback.format_exc()[-2000:]}
            print("# d8e_check ERROR", json.dumps(res["checks"]["d8e"]), flush=True)
    if any(f[0] == "d8f" for f in arms):   # MTPENG1 D2a: FP8 DA body behind the served front (check, eager)
        set_flags(next(f for f in arms if f[0] == "d8f"))
        try:
            res["checks"]["d8f"] = d8f_check()
        except Exception as ex:  # noqa: BLE001
            import traceback
            res["checks"]["d8f"] = {"error": repr(ex)[:400], "tb": traceback.format_exc()[-1500:],
                                    "f8": {k: str(v)[:300] for k, v in F8R.items() if k != "runner"}}
            try:
                import flashinfer as _fi
                hits = []
                for f_ in glob.glob(os.path.join(os.path.dirname(_fi.__file__), "**", "*moe_kernel_launcher*.cu"),
                                    recursive=True):
                    ln = open(f_, errors="replace").read().split("\n")
                    for i_, t_ in enumerate(ln):
                        if "require finalized" in t_ or "prepare_deepseek_da_body" in t_:
                            hits.append((f_[-60:], i_ + 1, "\n".join(x_[:140] for x_ in ln[max(0, i_ - 12): i_ + 4])))
                res["checks"]["d8f"]["src"] = hits[:4]
            except Exception as ex2:  # noqa: BLE001
                res["checks"]["d8f"]["src"] = repr(ex2)[:200]
            arms = [f for f in arms if f[0] != "d8f"]
        print("# d8f check", json.dumps(res["checks"]["d8f"])[:1500], flush=True)
    G, OUT = {}, {}
    for flags in arms:
        set_flags(flags)
        for q in range(a.nsets):
            e1 = run(flags, q).clone()
            e2 = run(flags, q).clone()
            torch.cuda.synchronize()
            cs = torch.cuda.Stream()
            cs.wait_stream(torch.cuda.current_stream())
            surg = "n1" in flags or any(f in D1V for f in flags) or flags[0] == "d8e"
            gph = torch.cuda.CUDAGraph(keep_graph=True) if surg else torch.cuda.CUDAGraph()
            WSL.clear()
            with torch.cuda.graph(gph, stream=cs):
                gout = run(flags, q)
            if surg:
                nd, dn, cnt = (drop_e4m3 if flags[0] == "d8e" else drop_fc1)(gph)
                print(f"# {'.'.join(flags)}/{q}: FC1 cubin nodes dropped {nd} ({dn}); d1 calls {len(WSL)}", flush=True)
                if q == 0:
                    print("# graph kernel nodes:", json.dumps(cnt), flush=True)
                res.setdefault("surgery", {})[".".join(flags) + f"/{q}"] = dict(dropped=nd, names=dn, d1=len(WSL))
                gph.instantiate()
                assert flags[0] != "d8e" or (nd == LAYERS and len(WSL) == LAYERS), (nd, len(WSL))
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
        if ("shx" in flags or "tk" in flags) and "pub" not in flags:
            tw = tuple(f for f in flags if f not in ("shx", "tk"))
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

    # ---- D2B1 Fp8Fc1 phase stamps (eager, stamped build; us after the median griddepcontrol.wait return)
    if F8E and a.f8e_ts:
        try:
            rt = F8E["m"].Fp8Fc1Runner(dev, R, cl=a.f8e_cl, ts=True)
            r0 = F8E["r"]
            F8E["r"] = rt
            PH = {0: "entry", 1: "wait", 2: "tma_issued", 3: "x_staged", 4: "umma_done", 5: "parts_in_regs",
                  6: "amax_xchg", 7: "stored"}
            per = {nm: {"p50": [], "max": []} for nm in PH.values()}
            set_flags(next(f for f in arms if f[0] == "d8e"))
            for q in range(a.nsets):
                for li in [int(v) for v in a.check_layers.split(",") if v]:
                    for _rep in range(3):
                        rt.tsb.zero_()
                        routed8(S[q][li], W8[li % a.copies], *A8, fin=True, f8e=True)
                        torch.cuda.synchronize()
                    tb = rt.tsb.view(rt.k.G, 16).long().cpu().numpy() & 0xFFFFFFFF
                    act_ = tb[:, 7] != 0
                    if not act_.any():
                        continue
                    ref = int(np.median(tb[act_, 1]))
                    for sl, nm in PH.items():
                        v = tb[act_, sl]
                        v = v[v != 0]
                        if len(v):
                            d_ = (((v - ref + (1 << 31)) % (1 << 32)) - (1 << 31)) / 1e3
                            per[nm]["p50"].append(float(np.median(d_)))
                            per[nm]["max"].append(float(d_.max()))
            F8E["r"] = r0
            WSL.clear()
            out_ = {nm: {k: round(float(np.median(v)), 3) for k, v in dd.items() if v} for nm, dd in per.items()}
            res["f8e_stamps"] = out_
            print("# f8e stamps (eager; us after the median wait return; median over states of CTA p50 / max)",
                  flush=True)
            for nm, v in out_.items():
                print(f"   {nm:14s} p50 {v.get('p50', float('nan')):7.3f}  max {v.get('max', float('nan')):7.3f}",
                      flush=True)
        except Exception as ex:  # noqa: BLE001
            print("# f8e stamps ERROR", repr(ex)[:300], flush=True)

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
                        c10, c6 = t[sel, 10], t[sel, 6]
                        both = (c10 != 0) & (c6 != 0)
                        if both.any():   # SHX mode 0 (shared down before the FC1 epilogues): S seen before fc1_acc
                            dd_ = (((c10[both] - c6[both] + (1 << 31)) % (1 << 32)) - (1 << 31))
                            e_.setdefault("s_before_fc1", []).append(float((dd_ < 0).mean()))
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
                for nm in list(KF.values()) + ["s_before_fc1"]:
                    if nm in e_:
                        e_[nm] = round(float(np.median(e_[nm])) if nm != "s_before_fc1" else float(np.mean(e_[nm])), 3)
                print(f"# kind {'.'.join(ft)} {nvk} {kd:8s} ctas {e_['n']:4d} (us after tables): "
                      + " ".join(f"{nm} {e_[nm]:.2f}" for nm in list(KF.values()) + ["s_before_fc1"] if nm in e_), flush=True)
        for q, dd in stres.items():
            print(f"# stamps {'.'.join(ft)} forward {q} (us vs median PDL wait; median over 48 layers of per-layer p50 / min / max "
                  f"over CTAs)", flush=True)
            for nm, v in dd.items():
                print(f"   {nm:14s} p50 {v.get('p50', float('nan')):7.3f}  min {v.get('min', float('nan')):7.3f}  "
                      f"max {v.get('max', float('nan')):7.3f}", flush=True)
        print(f"# stamps {'.'.join(ft)} by nv (median over layers; tables p50, exit max, tables->exit max):",
              json.dumps(res["stamps_nv"][".".join(ft)]), flush=True)

    # ---- SHX2 raw dump: every stamped fcf arm, --stamp-reps replays per forward; globaltimer slots as int32 ns after
    # the layer's earliest engine entry (slot 0), unstamped = INT32_MIN; slot 30 = smid; front aux words (ft) likewise
    if a.dump:
        GTS = list(range(16)) + [16, 17, 18, 19, 20, 21, 22, 23, 24, 27, 31]   # MOEC10: + tk stamps 18 19 21 23 24; MOEC11: 20 27
        FMIN_ = (3, 8, 10, 12)
        OFFA = sum(dfm._table_sizes(R, NL, 8)) + 64
        NONE = -(1 << 31)
        dump = {"gts": np.array(GTS, dtype=np.int32), "nv": np.array(NV, dtype=np.int32)}
        for ft in [f for f in arms if f[0] == "fcf" and ("t" in f or "ft" in f)]:
            irt = FF[tuple(sorted(ft[1:]))]
            Gn = irt.k.G
            eng = "t" in ft   # engine stamps; ft-only arms: front words relative to the router CTA's entry
            set_flags(ft)
            ts_all, sm_all, fa_all = [], [], []
            for _ in range(a.stamp_reps):
                for q in range(a.nsets):
                    irt.tsb.zero_()
                    for li in range(LAYERS):
                        TAB[(id(S[q][li]), 8)][0][OFFA: OFFA + 128].zero_()
                    G[(ft, q)][0].replay()
                    torch.cuda.synchronize()
                    if eng:
                        tb = irt.tsb.view(LAYERS, Gn, 32).long().cpu().numpy() & 0xFFFFFFFF
                        ref = np.array([int(np.min(tb[li, :, 0][tb[li, :, 0] != 0])) for li in range(LAYERS)],
                                       dtype=np.int64)
                        sub = tb[:, :, GTS]
                        rel = ((sub - ref[:, None, None] + (1 << 31)) % (1 << 32)) - (1 << 31)
                        rel[sub == 0] = NONE
                        ts_all.append(rel.astype(np.int32))
                        sm_all.append(tb[:, :, 30].astype(np.int32))
                    else:
                        ref = np.array([int(TAB[(id(S[q][li]), 8)][0][OFFA + 64].item()) & 0xFFFFFFFF
                                        for li in range(LAYERS)], dtype=np.int64)
                    fa = np.full((LAYERS, 16), NONE, dtype=np.int64)
                    if "ft" in ft:
                        for li in range(LAYERS):
                            aux = TAB[(id(S[q][li]), 8)][0][OFFA + 64: OFFA + 80].long().cpu().numpy() & 0xFFFFFFFF
                            for sl in range(16):
                                v = int(aux[sl])
                                if v == 0:
                                    continue
                                if sl in FMIN_:
                                    v = (~v) & 0xFFFFFFFF
                                fa[li, sl] = (((v - int(ref[li])) + (1 << 31)) % (1 << 32)) - (1 << 31)
                    fa_all.append(fa.astype(np.int32))
            nm = ".".join(ft)
            if eng:
                dump[nm + "/ts"] = np.stack(ts_all).reshape(a.stamp_reps, a.nsets, LAYERS, Gn, len(GTS))
                dump[nm + "/smid"] = np.stack(sm_all).reshape(a.stamp_reps, a.nsets, LAYERS, Gn)
            dump[nm + "/front"] = np.stack(fa_all).reshape(a.stamp_reps, a.nsets, LAYERS, 16)
            print(f"# dump {nm}: reps {a.stamp_reps} sets {a.nsets} grid {Gn}", flush=True)
        set_flags(())
        np.savez_compressed(a.dump, **dump)
        print("# dump written", a.dump, os.path.getsize(a.dump), flush=True)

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
                    pg = int(np.prod(gr))
                    return "SGU" if pg == 20 else "RTR" if pg == 32 else "HC"
                for k_, v_ in (("bmm_E4m3", "FC1"), ("per_token_group_quant", "QNT"), ("routingIndices", "ROUTE"),
                               ("activationDeepSeek", "ACTD")):   # MTPENG1 d8 kernels
                    if k_.lower() in n.lower():
                        return v_
                if "IslTep" in n or "isltep" in n.lower():
                    return "ISL"
                if "FceTep" in n or "fcetep" in n.lower() or "FceFront" in n or "fcefront" in n.lower():
                    return "FCE"
                if "Fc1Drop" in n:
                    return "D1"
                if "Fp8Fc1" in n:
                    return "F8E"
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
        rung = {}
        for k_, tl in prof_res.items():
            fe = tl.get("FRONT", {}).get("en")
            c1 = tl.get("F8E", tl.get("FC1", {})).get("en")
            if fe is not None and c1 is not None:
                rung[k_] = round(c1 - fe, 3)
        res["rung"] = rung
        print("RUNG front end -> FC1 end (us; F8E for d8e arms):", json.dumps(rung), "kill bar: DA - 2.5 (rows 1) / "
              "- 3.0 (rows 4) us; spec DA 6.56 / 7.07", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
