#!/usr/bin/env python3
"""MOEC20 copy (12-17 15:0x, STRAT6 design 3 first kill test): + arm tokens b<p><k|h> = FceFront body-delay probe
(bdl point p 0-5, k = 2400 / h = 1200 SM clocks; sglang q38fn-rubin-moec20): 0 token warps after the logit row is seen,
before the top-k (W -> tables); 1 warp 7 before its first FC1 TMA; 2 FC1 epilogue before the first job's LL lines; 3
epilogue before the first FC2 unit's pub; 4 as 3 on the last 66 blocks only (late-entry band = exit tail); 5 thread 0
after the final barrier (grid exit). --reps-t N: stamped (.t) arms get N instances (default --reps). STAMPS add the
TKE phase words (tk_quant_acq, tk_row_min / max, tk_picks, tk_header), p90 / p95 per phase, and the exit-tail block
(exit_late: blocks G-66.., exit_early: the rest; late_max_frac = share of layers whose max-exit block is late;
exit max - p90). RIG_SERVED names the M16 served form pub.tk.vp.vs.pg when --served carries pg (SGLANG_Q38_FCE_PG=1
is a Rubin TEP default since M16 nlc).
SX1 copy (12-17 13:5x): + arm token 'sx' (MOER1 SX, FceFront opt sx: shared gate_up on tensor cores in 10 dedicated
CTAs, routed roles on 10..211). sx is an accumulation reorder (Q2), so sx arms are checked with tolerances, not bitwise:
CHECK y / comb / yw / ss rel L2 <= 1e-3 and act (the engine's [4, 640] act) rel L2 <= 3e-3 vs REF (served non-pub
engine; act_nb is reported for every arm, 0 expected on non-sx arms); CHAIN rel L2 <= 1e-2 vs the first arm and the sx
arm's graph == its eager chain bitwise. STAMPS: routed phases over CTAs D..G-1; sx block over CTAs 0..D-1 (cols 5 x
ready, 4 A landed (seen after x), 6 UMMA done, 7 act stored, 9 S release) and exit of routed CTAs 0..39 for every arm.
MOEC19 copy (12-17): + arm token 'hs' (head-span mock, FceFront opt hs; needs fob.tkw.relp): main = HC down' ->
engine (PDL dependent of down'); the engine's first 80 claiming CTAs run the HC up' fold tiles in place (x into a static
per-layer buffer, relp flag per tile); no separate up'. Static per-layer rstd / pn / y / comb / yw / ss (the engine reads
up weight / t_pad / y_w / rstd through a per-layer pointer table in the tsb slot). Gate stand-in: shared_expert_gate on
alt (after the front) reads a snapshot of x taken from the first (served) arm's eager pass of the same set; the hs x is
checked bitwise against that snapshot on the check layers (chk 'x'), so a wrong x also fails CHECK / CHAIN through sh.
MOEC14 pr4: the served-faithful 4-rank pub rig (torchrun --nproc_per_node 4, one node, V6f image + overlay).

Per rank r (owns experts [128 r, 128 r + 128), real layer-5 weights, TP shard r of the shared expert), per MoE layer,
in served order (qwen4_decode_moe under SGLANG_Q38_FCE_LL / _TK / SGLANG_Q38_FIN_F):
  main: HC down' fold [80 CTAs] -> HC up' fold [5,16] -> x
  alt : shared_expert_gate(x)
  main: MoeDecodeFront (early 2, ll, tk, tkr 8; local offset 128 r) -> FceFront (ENGINE_OPTS + ll + pub [+ tk tq tr]
        [+ arm opts]) publishing into the four ranks' hcpf_finred rings (3 remote + 1 local, slot = layer % 3)
  join -> hcpf_finred_w (reduce-only finalize + fold) -> y, comb (next layer's residual), yw / ss (next down')
Captured AgentX verify routing (srv1), global ids, real EP4 ownership (no rotation); 48 layers per CUDA graph.
Checks: per check layer, pub engine + finred vs the non-pub engine + K.finalize_fold (the LLHC2 served path), bitwise;
every arm's 48-layer chain (all y) vs the first arm, bitwise (probe arms x*: timing only); graph == eager; rings clean.
TIME: µs/layer = graph time / 48 (rank 0; max over ranks too). PROF: Kineto exposed time per kernel group per launch
(exposed = end - max(start, max end of earlier kernels), the ledger rule). STAMPS: .t arms, phases vs median wait.
Arm = '.'-joined tokens: 'pub' (required first), 'tk' (+ tq tr), 't' (stamped), any other = an extra engine opt.
"""
import argparse
import glob
import json
import os
import statistics
import sys
import time
import types

rank = int(os.environ["RANK"])
for k_, v_ in (("CUTE_DSL_CACHE_DIR", "/tmp/m14p4-cute"), ("SGLANG_JIT_CACHE_DIR", "/tmp/m14p4-jit")):
    os.environ[k_] = f"{os.environ.get(k_, v_)}-r{rank}"
os.environ["SGLANG_Q38_HC_UPF"] = "1"
os.environ["SGLANG_Q38_HC_GE"] = "1"
os.environ.setdefault("SGLANG_TRTLLM_MOE_SM107_PDL", "all")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)
dist.init_process_group("nccl", device_id=dev)
Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
sys.path.insert(0, Y + "/moef/bench/deps")
MODEL = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38c-rubin/rhea-smoke/models/Qwen3.8-Flash-Next-NVFP4-fc694b54"
H, I, TOPK, NE, NL, LAYERS = 2560, 640, 10, 512, 128, 48
HC, ROW, LOW, EPS = 4, 10240, 320, 1e-6
LO = NL * rank


def say(*a):
    if rank == 0:
        print(time.strftime("%H:%M:%SZ", time.gmtime()), *a, flush=True)


def gather(obj):
    out = [None] * 4
    dist.all_gather_object(out, obj)
    return out


def all_ok(flag):
    t = torch.tensor([1 if flag else 0], device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def sync():
    torch.cuda.synchronize()
    dist.barrier()


def rel2(a, b):
    """||a - b|| / ||b|| in fp64."""
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def nbits(a, b):
    it = torch.int16 if a.element_size() == 2 else torch.int32
    return int((a.contiguous().view(it) != b.contiguous().view(it)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="pub.tk.vp.vs,pub.tk")
    ap.add_argument("--served", default="pub.tk.vp.vs", help="the served arm (M13: pub + TKE + VPUB vp vs)")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--copies", type=int, default=48)
    ap.add_argument("--nsets", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--reps-t", type=int, default=0, help="MOEC20: instances per stamped (.t) arm (0 = --reps)")
    ap.add_argument("--reps", type=int, default=1, help="instances per arm (own runner + own graphs): arm#k; TIMEG groups them, the served arm's instance spread is the A/A floor")
    ap.add_argument("--cap", default=Y + "/moeb1/cap/srv1.npz")
    ap.add_argument("--check-layers", default="0,5,17,33,47")
    ap.add_argument("--profile", default="first", help="first | all | none: Kineto exposed table for these arms")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = a.rows
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute_
    from cutlass.cute.runtime import from_dlpack
    import k5_trtllm_bench as k5
    from flashinfer.fused_moe.core import TrtllmMoERoutingMetadataSlot
    from sglang.kernels.ops.gemm import hcpf_finred as FR
    from sglang.kernels.ops.gemm import hcpf_kern as K
    from sglang.kernels.ops.gemm import hcpf_splitk as FK
    from sglang.kernels.ops.gemm.hc_mix_splitk import permute_pad_up_weight
    from sglang.kernels.ops.moe import q38fce_front as ff
    from sglang.kernels.ops.moe import q38fce_isl_tep as ffi
    from sglang.kernels.ops.moe import q38fce_tcg_moe as ffd
    from sglang.kernels.ops.moe import q38fce_tep as ffe
    from sglang.kernels.ops.moe import shared_expert_gate as seg
    from sglang.srt.layers.moe.moe_runner import decode_front as dfm
    from sglang.srt.layers.moe.moe_runner import q38_fce as qf

    stream = lambda: cuda.CUstream(torch.cuda.current_stream().cuda_stream)  # noqa: E731
    P = lambda t: cutlass.Int64(t.data_ptr())  # noqa: E731
    res = {"meta": {"arms": a.arms, "rows": R, "host": os.uname().nodename, "copies": a.copies, "cap": a.cap,
                    "engine_opts": list(qf.ENGINE_OPTS), "tk_opts": list(qf.TK_OPTS), "ff": ff.__file__,
                    "finred": FR.__file__}, "checks": {}}

    # ---- weights: this rank's 128 experts (copies), shared shard r, per-layer HC fold weights (layer 3's, cloned)
    raw = k5.load_layer(5, dev)
    p0 = k5.prepare(raw)
    norm2 = (1.0 / raw["w2_in"]).float().reshape(1)
    del raw
    gscale = p0["w13_q"].float().reshape(1).contiguous()
    keys = ("w1", "s1", "w2", "s2", "g1_alphas", "g2_alphas")
    WX = [{k: (p0[k][LO:LO + NL].clone() if p0[k].dim() >= 1 and p0[k].shape[0] == NE else p0[k]) for k in keys}
          for _ in range(a.copies)]
    del p0
    A1, A2 = WX[0]["g1_alphas"].float().contiguous(), WX[0]["g2_alphas"].float().contiguous()
    from safetensors import safe_open
    idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]

    def tget(name):
        with safe_open(f"{MODEL}/{idx[name]}", framework="pt", device=str(dev)) as sf:
            return sf.get_tensor(name)
    pre = "model.language_model.layers.5.mlp."
    g_, u_, d_ = (tget(pre + f"shared_expert.{n}_proj.weight") for n in ("gate", "up", "down"))
    i0 = g_.shape[0] // 4
    wgu0 = torch.cat([g_[i0 * rank:i0 * (rank + 1)], u_[i0 * rank:i0 * (rank + 1)]]).contiguous().to(torch.bfloat16)
    wd0 = d_[:, i0 * rank:i0 * (rank + 1)].contiguous().to(torch.bfloat16)
    wg0 = tget(pre + "shared_expert_gate.weight").reshape(-1).contiguous().to(torch.bfloat16)
    SH = [(wgu0.clone(), wd0.clone(), wg0.clone()) for _ in range(LAYERS)]
    hpre = "model.language_model.layers.3.mlp_hyper_connection."
    hw = {n.split(".")[0]: tget(hpre + n).contiguous() for n in (
        "hc_norm.weight", "block_inject_weight.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")}
    UPP = permute_pad_up_weight(hw["input_mix_weight_up"], HC)
    HCW = [dict(norm=hw["hc_norm"].clone(), inj=hw["block_inject_weight"].clone(),
                down=hw["input_mix_weight_down"].clone(), up=UPP.clone()) for _ in range(LAYERS)]
    del hw, UPP
    import sglang.kernels.ops.gemm.hc_mix_splitk as HM
    import sglang.srt.layers.dp_attention as DPA
    HM.get_parallel = lambda: types.SimpleNamespace(tp_size=4)
    DPA.is_sm103_tep = lambda: True
    ta, tb = HM._get_tactic(R, LOW, ROW), HM._get_tactic(R, ROW, HCW[0]["up"].shape[1])
    TD = FK.SplitKTactic(ta.mma_m, ta.mma_n, ta.split_k, ta.ab_stages)
    TU = FK.SplitKTactic(tb.mma_m, tb.mma_n, tb.split_k, tb.ab_stages)
    res["meta"]["hc_tactics"] = [str(TD), str(TU)]
    say(f"weights: {a.copies} copies of experts [{LO}, {LO + NL}) per rank, shared shard, HC fold x{LAYERS}; "
        f"tactics {TD} {TU}")

    # ---- captured routing: global ids, rank-replicated (no rotation)
    allf = []
    for f in sorted(glob.glob(a.cap)):
        q_ = np.load(f)
        for i in range(len(q_["c"])):
            m = q_["meta"][i]
            if int(m[0, 3]) == 5 and int(m[0, 1]) >= 96:
                allf.append((int(q_["c"][i]), q_[f"ids_{i}"]))
    allf.sort(key=lambda t: t[0])
    pidx = [int(round((k + 0.5) * len(allf) / a.nsets)) % len(allf) for k in range(a.nsets)]
    SETS = []
    for pi_ in pidx:
        lay = []
        for li in range(LAYERS):
            rows_, j_ = [allf[pi_][1][li]], 1
            while sum(r_.shape[0] for r_ in rows_) < R:
                rows_.append(allf[(pi_ + j_) % len(allf)][1][li])
                j_ += 1
            lay.append(np.concatenate(rows_)[:R].astype(np.int64))
        SETS.append(lay)
    DRK = [[[len(np.unique(idn[(idn >> 7) == r_])) for r_ in range(4)] for idn in lay] for lay in SETS]
    res["meta"]["D_rank_mean"] = [round(float(np.mean([[d[r_] for d in lay] for lay in DRK])), 3) for r_ in range(4)]
    res["meta"]["D_max_mean"] = round(float(np.mean([max(d) for lay in DRK for d in lay])), 3)
    say(f"routing: {len(allf)} captured verify forwards, picked {pidx}; D per rank mean {res['meta']['D_rank_mean']} "
        f"max-rank mean {res['meta']['D_max_mean']}")

    g = torch.Generator().manual_seed(R)
    APAD = dfm.AUX_PAD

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
        sizes = dfm._table_sizes(R, NL, 8)
        st.tab = torch.zeros(sum(sizes) + APAD + 128, dtype=torch.int32, device=dev)   # + MOEC17 relp flag words
        st.tw = torch.zeros((R, TOPK), dtype=torch.bfloat16, device=dev)
        st.tids = torch.zeros((R, TOPK), dtype=torch.int32, device=dev)
        st.stage = torch.zeros(32 * NE, dtype=torch.int32, device=dev)
        st.e2p, p2t, cte, ctl, nct, npd = torch.split(st.tab[: sum(sizes)], sizes)
        st.aux = st.tab[sum(sizes) + 64:]   # MOEC15 fob: the 128 LL aux words (front off_aux = off_npd + 1 + 64)
        i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
        st.md = TrtllmMoERoutingMetadataSlot(
            tile_n=8, total_num_padded_tokens=npd, expanded_idx_to_permuted_idx=st.e2p, permuted_idx_to_token_idx=p2t,
            expert_weights=st.tw, expert_count_histogram=i32(1024), num_tokens_per_expert=i32(512),
            cta_idx_xy_to_batch_idx=cte, cta_idx_xy_to_mn_limit=ctl, num_non_exiting_ctas=nct)
        return st

    S = [[mkstate(idn) for idn in lay] for lay in SETS]
    MAXT = dfm._table_sizes(R, NL, 8)[2]

    # ---- MOEC19 hs: static per-layer buffers and the engine's pointer table [up weight, t_pad, y_w, rstd]
    t_pad = torch.zeros((32, 384), dtype=torch.bfloat16, device=dev)
    HB = types.SimpleNamespace(
        rstd=[torch.zeros(R, HC, dtype=torch.float32, device=dev) for _ in range(LAYERS)],
        pn=[torch.zeros(R, 16 * HC, dtype=torch.float32, device=dev) for _ in range(LAYERS)],
        x=[torch.zeros(R, H, dtype=torch.bfloat16, device=dev) for _ in range(LAYERS)],
        y=[torch.zeros(R, H, dtype=torch.bfloat16, device=dev) for _ in range(LAYERS)],
        comb=[torch.zeros(R, ROW, dtype=torch.bfloat16, device=dev) for _ in range(LAYERS)],
        yw=[torch.zeros(R, ROW, dtype=torch.bfloat16, device=dev) for _ in range(LAYERS)],
        ss=[torch.zeros(R, K.NPP * HC, dtype=torch.float32, device=dev) for _ in range(LAYERS)],
        xs=[[torch.zeros(R, H, dtype=torch.bfloat16, device=dev) for _ in range(LAYERS)] for _ in range(a.nsets)])
    HSD = torch.tensor([[HCW[li]["up"].data_ptr(), t_pad.data_ptr(),
                         0 if li == 0 else HB.yw[li - 1].data_ptr(), HB.rstd[li].data_ptr(), 0, 0, 0, 0]
                        for li in range(LAYERS)], dtype=torch.int64, device=dev)

    # ---- engines
    class FceFrontX(ff.FceFront):
        """SHX2 probe (as the m14_chain .t arms): + FC2 accumulator-ready stamp in clock slot TS_SLOTS + 6."""

        @cute_.jit
        def _e_mma(self, base, nv, tsb):
            ffe.FceTep._e_mma(self, base, nv, tsb)
            if cutlass.const_expr(self.ts):
                if cutlass.const_expr(hasattr(self, "_rb")):
                    bidx_ = self._rb()   # shd: routed CTA index (shared-only CTAs map past every unit)
                else:
                    bidx_, _, _ = cute_.arch.block_idx()
                if self._f2(bidx_) < nv * ffe.J2E:
                    self._wait(self._fb(base, ffe.BAC2), 0)
                    if cute_.arch.lane_idx() == 0:
                        self._tsv(tsb, ffd.TS_SLOTS + 6, ffd._gtimer())

    def toks(arm):   # arm#k: instance k of arm
        return arm.split("#")[0].split(".")
    rt = a.reps_t or a.reps
    ARMS = [x if k == 0 else f"{x}#{k}" for k in range(a.reps) for x in a.arms.split(",")
            if k < (rt if "t" in toks(x) else a.reps)]
    import re as re_
    BDLT = re_.compile(r"^b([0-5])([kh])$")

    def bdl_of(arm):   # MOEC20: b<p><k|h> -> FceFront bdl (point, SM clocks); at most one per arm
        b = [BDLT.match(t) for t in toks(arm) if BDLT.match(t)]
        assert len(b) <= 1, arm
        return (int(b[0].group(1)), 2400 if b[0].group(2) == "k" else 1200) if b else None
    assert "hs" not in toks(ARMS[0]), "the first arm feeds the hs gate snapshot"
    for arm in ARMS:
        assert "hs" not in toks(arm) or {"fob", "tkw", "relp"} <= set(toks(arm)), (arm, "hs needs fob.tkw.relp")
    PROBES = ("xsd", "xpb", "xnx", "xnc", "np")

    def opts_of(arm):
        tok = toks(arm)
        assert tok[0] == "pub", arm
        ex = tuple(t for t in tok[1:] if t not in ("tk", "t", "fob") and not t.startswith(("no", "z", "fd"))
                   and not BDLT.match(t))
        drop = {t[2:] for t in tok[1:] if t.startswith("no")}   # no<x>: drop served opt x (e.g. tkc.notq.notr)
        o = qf.ENGINE_OPTS + ("ll", "pub") + (qf.TK_OPTS if "tk" in tok else ()) + ex
        return tuple(x for x in o if x not in drop)

    FF = {}
    ZBUF = {"zctrl": ("ctrl",), "zlines": ("lines",), "zsh": ("sh", "act"), "ztm": ("tmaps",),
            "zall": ("ctrl", "lines", "sh", "act", "tmaps", "g2")}
    for arm in list(ARMS):
        ts = "t" in toks(arm)
        if set(toks(arm)) & {"xsd", "xpb"}:   # no shared-down stores: finred's spin on the shared source traps
            say(f"BUILD-REFUSED {arm}: xsd / xpb leave the shared ring source empty (finred traps); use xnc / xnx")
            ARMS.remove(arm)
            continue
        try:
            FF[arm] = ff.FceFrontRunner(dev, R, MAXT, ts=ts, nts=LAYERS if ts else 1, opts=opts_of(arm),
                                        bdl=bdl_of(arm))
        except (AssertionError, ValueError) as e:   # an opt mix the engine refuses (smem, exclusive opts): drop the arm
            assert arm != ARMS[0], (arm, e)
            say(f"BUILD-REFUSED {arm}: {type(e).__name__} {e}")
            ARMS.remove(arm)
            continue
        if ts:
            k0 = FF[arm].k
            FF[arm].k = FceFrontX(k0.G, R, MAXT, ts=True, opts=k0.opts, bdl=k0.bdl)
        if "hs" in toks(arm):   # MOEC19: the tsb slot carries the per-layer hs pointer table
            FF[arm].tsb, FF[arm].nts = HSD, LAYERS
        zs = [t for t in toks(arm) if t.startswith("z")]   # rig-only: share runner buffers with the first arm
        for z in zs:
            assert opts_of(arm) == opts_of(ARMS[0]) and arm != ARMS[0], (arm, "z tokens need the first arm's opts")
            for nm in ZBUF[z]:
                setattr(FF[arm], nm, getattr(FF[ARMS[0]], nm))
        say(f"engine {arm}", FF[arm].info(), f"shares {zs} with {ARMS[0]}" if zs else "")
    SERVED = a.served   # M13 served form: ENGINE_OPTS + ll + pub + TK_OPTS + vp vs (SGLANG_Q38_FCE_LL/_TK/_VPUB, FIN_F = 1)
    res["meta"]["form"] = {arm: dict(served=arm == SERVED, rings="remote (3 remote + 1 local, hcpf_finred_w)",
                                     engine="pub", ranks=4, opts=list(opts_of(arm)), bdl=bdl_of(arm))
                         for arm in ARMS}
    for arm in [x for x in ARMS if "#" not in x]:
        say(f"FORM {arm}: {'SERVED FORM' if arm == SERVED else 'variant'}; rings: remote (3 remote + 1 local) + "
            f"hcpf_finred_w; engine: pub; ranks: 4; opts {'.'.join(opts_of(arm))}"
            f"{'; bdl point %d clk %d' % bdl_of(arm) if bdl_of(arm) else ''}"
            f"{'; front probe ' + '.'.join(t for t in toks(arm) if t.startswith('fd')) if any(t.startswith('fd') for t in toks(arm)) else ''}"
            f"{'; fob mock: front (noqf) on alt after the previous finalize, HC up rel releases the x acquire' if 'fob' in toks(arm) else ''}"
              f"{' (relp: per-CTA flags, engine polls 80)' if 'relp' in toks(arm) else ''}"
              f"{' (pdl: no rel, engine warp 0 griddepcontrol.wait on HC up' + chr(39) + ')' if 'pdl' in toks(arm) else ''}")
    if rank == 0:   # TOOLS20 rule: one line naming the served arm, before any result
        m16 = "pg" in toks(SERVED)
        print(f"RIG_SERVED arm={SERVED if SERVED in ARMS else 'none'} form="
              f"{'M16 served MoE pub.tk.vp.vs.pg (+ SGLANG_Q38_FCE_PG=1, Rubin TEP default since M16 nlc)' if m16 else 'M15 served MoE pub.tk.vp.vs'} "
              f"(SGLANG_Q38_FCE_LL/_TK/_VPUB=1, FIN_F=1, FRONT_EARLY {qf.FRONT_EARLY}; topx/items/m15.env; "
              f"engine opts {'.'.join(opts_of(SERVED)) if SERVED in ARMS else '?'})", flush=True)
    REF = ff.FceFrontRunner(dev, R, MAXT, opts=qf.ENGINE_OPTS + ("ll",))   # the LLHC2 served path's engine (non-pub)
    os.environ["SGLANG_SKIP_P2P_CHECK"] = "1"
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
    gloo = dist.new_group(backend="gloo")
    comm = CustomAllReduceV2(gloo, dev, max_pull_size=0, max_pull_blocks=0, max_push_size=4 * 1024 * 1024,
                             max_push_blocks=512)
    assert not comm.disabled
    ring = FR.build_ring(rank)
    PT = [ring.pub_table(s) for s in range(FR.SLOTS)]
    FR._module_w(16)

    def fd_of(arm):   # MOEC15 fd1: fdl<ns> / fdq<ns> = front delay before the GEMM CTAs' logit stores / the quant
        dl = dq = 0     # CTAs' x stores (rig probe in moe_decode_front; engine opts unchanged)
        for t in toks(arm):
            if t.startswith("fdl"):
                dl = int(t[3:])
            elif t.startswith("fdq"):
                dq = int(t[3:])
            elif t.startswith("fdb"):
                dl = dq = int(t[3:])
        return dl, dq

    def front(st, tk, ctrl, tkc=False, fd=(0, 0), noqf=False):
        fn = dfm._compile(R, H, NL, 8, early=qf.FRONT_EARLY, ll=True, tk=tk, tkc=tkc, tkr=qf.TK_REPS if tk else 1,
                          **({"fdl": fd[0], "fdq": fd[1]} if fd != (0, 0) else {}), **({"noqf": True} if noqf else {}))
        assert fn is not None, "front compile happens eagerly before capture"
        fn(from_dlpack(st.xr, assumed_align=16), from_dlpack(st.wr, assumed_align=16),
           from_dlpack(st.logits, assumed_align=16), P(gscale), P(st.xq), P(st.xsf), P(st.tids), P(st.tw), P(st.tab),
           P(st.stage), cutlass.Int32(LO), P(ctrl), stream())

    def engine(r_, st, w, x, wgu, wd, li, pub, tk):
        md = st.md
        kw = {"pub": PT[li % FR.SLOTS]} if pub else {}
        if tk:
            kw.update(stage=st.stage, local_start=LO)
        return r_(w["w1"], w["s1"], w["w2"], w["s2"], A1, A2, norm2, x, wgu, wd, md.permuted_idx_to_token_idx,
                  md.cta_idx_xy_to_batch_idx, md.cta_idx_xy_to_mn_limit, md.num_non_exiting_ctas, st.xq, st.xsf,
                  ts_slot=li, **kw)

    alt = torch.cuda.Stream()

    def hc_in(li, carry, rel=None, rel_mode=1):
        """HC down' fold -> up' fold (the served MoE input x) from the previous finalize's yw / ss."""
        comb, yw, ss = carry
        hw_ = HCW[li]
        rstd = torch.empty(R, HC, dtype=torch.float32, device=dev)
        pn = torch.empty(R, 16 * HC, dtype=torch.float32, device=dev)
        FK.run_splitk_dense_silu_fold(yw, hw_["down"].T, t_pad[:R, :LOW], True, TD, 1.0 / HC, ss, rstd, hw_["inj"],
                                      pn, npp=K.NPP, eps=EPS, slots=16)
        x = torch.empty(R, H, dtype=torch.bfloat16, device=dev)
        FK.run_splitk_dense_gate_fold(t_pad[:R], hw_["up"].T, yw, x, True, TU, 1.0 / HC, HC, rstd,
                                      **({"rel": rel, "rel_mode": rel_mode} if rel is not None else {}))
        return x, pn

    def layer_hs(arm, q, li, carry):
        """MOEC19 hs: alt = front (noqf) + gate stand-in (x snapshot); main = HC down' -> engine (up' tiles in grid)."""
        st, w = S[q][li], WX[li % a.copies]
        wgu, wd, wg = SH[li]
        r_ = FF[arm]
        comb, yw, ss = carry
        hw_ = HCW[li]
        if not torch.cuda.is_current_stream_capturing():
            assert yw.data_ptr() == int(HSD[li, 2]) and comb.data_ptr() == (comb0 if li == 0 else HB.comb[li - 1]).data_ptr()
        cur = torch.cuda.current_stream()
        alt.wait_stream(cur)
        with torch.cuda.stream(alt):
            front(st, True, r_.ctrl, "tkc" in toks(arm), fd=fd_of(arm), noqf=True)
            gate = seg.shared_expert_gate(HB.xs[q][li], wg)
        FK.run_splitk_dense_silu_fold(yw, hw_["down"].T, t_pad[:R, :LOW], True, TD, 1.0 / HC, ss, HB.rstd[li],
                                      hw_["inj"], HB.pn[li], npp=K.NPP, eps=EPS, slots=16)
        engine(r_, st, w, HB.x[li], wgu, wd, li, True, True)
        cur.wait_stream(alt)
        gate.record_stream(cur)
        FR._module_w(16, True, False).run(HB.y[li], ring.buffer, li % FR.SLOTS, st.tids, st.tw, gate, comb, HB.pn[li],
                                         hw_["norm"], HB.comb[li], HB.yw[li], HB.ss[li])
        return HB.y[li], HB.comb[li], HB.yw[li], HB.ss[li]

    def layer(arm, q, li, carry, ref=False):
        """One served MoE layer; ref: the non-pub engine + K.finalize_fold instead (LLHC2 path)."""
        if not ref and "hs" in toks(arm):
            return layer_hs(arm, q, li, carry)
        st, w = S[q][li], WX[li % a.copies]
        wgu, wd, wg = SH[li]
        tk = (not ref) and "tk" in toks(arm)
        r_ = REF if ref else FF[arm]
        fob = (not ref) and "fob" in toks(arm)
        cur = torch.cuda.current_stream()
        if fob:
            # MOEC15 fob mock (front-less hop structure): the front (input st.xr, independent of HC up') runs on the
            # alt stream right after the previous finalize; HC up' releases the engine's x acquire at its end (rel).
            alt.wait_stream(cur)
            with torch.cuda.stream(alt):
                front(st, tk, r_.ctrl, tk and "tkc" in toks(arm), fd=fd_of(arm), noqf=True)
        # MOEC17 relp: HC up' sets one flag per CTA (aux + 128 + CTA id), the engine (opt relp) polls all 80
        # MOEC18 pdl (REVIEW2 item 1): HC up' without rel; the engine's warp 0 griddepcontrol.waits on it (opt pdl)
        x, pn = hc_in(li, carry, rel=st.aux if fob and "pdl" not in toks(arm) else None,
                      rel_mode=2 if "relp" in toks(arm) else 1)
        if arm == ARMS[0] and not ref and not torch.cuda.is_current_stream_capturing():
            HB.xs[q][li].copy_(x)   # MOEC19: the hs arms' gate stand-in and x check
        alt.wait_stream(cur)
        with torch.cuda.stream(alt):
            gate = seg.shared_expert_gate(x, wg)
        if not fob:
            front(st, tk, r_.ctrl, tk and "tkc" in toks(arm), fd=(0, 0) if ref else fd_of(arm))
        g2, sh = engine(r_, st, w, x, wgu, wd, li, not ref, tk)
        cur.wait_stream(alt)
        gate.record_stream(cur)
        if ref:
            out = K.finalize_fold(g2, st.e2p, st.tw, sh, gate, comm.obj, carry[0], pn, HCW[li]["norm"])
        else:
            out = FR.finred(ring.buffer, li % FR.SLOTS, st.tids, st.tw, gate, carry[0], pn, HCW[li]["norm"])
        return out   # y, comb, yw, ss

    gi = torch.Generator(device=dev).manual_seed(11)   # same seed on every rank: rank-replicated carry
    comb0 = (torch.randn(R, ROW, generator=gi, device=dev) * 0.5).to(torch.bfloat16)
    yw0 = (torch.randn(R, ROW, generator=gi, device=dev) * 0.5).to(torch.bfloat16)
    ss0 = torch.full((R, K.NPP * HC), float(yw0.float().pow(2).sum(1).mean()) / (HC * K.NPP), device=dev)
    HSD[0, 2] = yw0.data_ptr()   # MOEC19 hs: layer 0 reads the chain's carry0 y_w

    def chain(arm, q):
        carry, ys = (comb0, yw0, ss0), []
        for li in range(LAYERS):
            y, comb, yw, ss = layer(arm, q, li, carry)
            carry = (comb, yw, ss)
            ys.append(y)
        return torch.stack(ys)

    # ---- (1) eager: compile everything, pub + finred vs non-pub + finalize_fold per check layer (bitwise)
    FR.warm(npins=(16,), ges=(True,))
    for arm in list(ARMS):
        say(f"eager {arm} ...")
        try:
            chain(arm, 0)
        except Exception as e:   # DSL compile refusal is deterministic on every rank; a CUDA fault is not caught here
            if arm == ARMS[0] or "CUDA" in str(e):
                raise
            say(f"COMPILE-FAILED {arm}: {type(e).__name__} {str(e)[:300]}")
            ARMS.remove(arm)
        sync()
    say("eager chains done (compiled)", ARMS)
    chk, ok_all = {}, True
    for arm in [x for x in ARMS if not set(toks(x)) & set(PROBES)]:
        for q in range(a.nsets):
            carry = (comb0, yw0, ss0)
            for li in range(LAYERS):
                if str(li) in a.check_layers.split(","):
                    REF.ctrl[ffi.C_ERR] = 0
                    FF[arm].ctrl[ffi.C_ERR] = 0
                    sync()
                    rf = [t.clone() for t in layer(arm, q, li, carry, ref=True)]
                    sync()
                    got = layer(arm, q, li, carry)
                    sync()
                    d = {n: nbits(x_, y_) for n, x_, y_ in zip(("y", "comb", "yw", "ss"), rf, got)}
                    act_nb = nbits(REF.act, FF[arm].act)
                    if "sx" in toks(arm):   # SX1: Q2 reorder, tolerances (nbits kept as info)
                        rl = {n: rel2(y_, x_) for n, x_, y_ in zip(("y", "comb", "yw", "ss"), rf, got)}
                        rl["act"] = rel2(FF[arm].act, REF.act)
                        sxok = all(rl[n] <= 1e-3 for n in ("y", "comb", "yw", "ss")) and rl["act"] <= 3e-3
                        d = {"rel": {n: float("%.3g" % v) for n, v in rl.items()},
                             "nb": dict(d, act=act_nb), "sx_ok": sxok}
                    if "hs" in toks(arm):   # MOEC19: x tiles vs the served up' x of this set / layer; claim word clean
                        d["x"] = nbits(HB.x[li], HB.xs[q][li])
                        d["hs_claim"] = int(FF[arm].ctrl[ff.C_HS])
                    if "sx" in toks(arm):
                        ok = d["sx_ok"] and int(FF[arm].ctrl[ffi.C_ERR]) == 0
                    else:
                        ok = all(v == 0 for v in d.values()) and int(FF[arm].ctrl[ffi.C_ERR]) == 0
                        d["act_nb"] = act_nb   # info (both engines run pq: 0 expected)
                    ok = all_ok(ok)
                    ok_all &= ok
                    chk[f"{arm}/{q}/{li}"] = dict(ok=ok, err=int(FF[arm].ctrl[ffi.C_ERR]), **d)
                    if not ok or li == 0:
                        say(f"CHECK {arm} {q}/{li}", json.dumps(chk[f'{arm}/{q}/{li}']))
                    carry = tuple(got[1:])
                else:
                    carry = tuple(layer(arm, q, li, carry)[1:])
    sync()
    res["checks"]["pub_vs_llhc2"] = chk
    res["checks"]["pub_vs_llhc2_all_ok"] = ok_all
    res["checks"]["ring_clean_after_eager"] = all_ok(ring.clean())
    say("CHECK pub+finred vs non-pub+finalize_fold all_ok", ok_all, "ring clean", res["checks"]["ring_clean_after_eager"])

    # ---- (2) graphs: one per (arm, set); graph == eager (first arm); chains vs the first arm (bitwise)
    G = {}
    for arm in ARMS:
        for q in range(a.nsets):
            chain(arm, q)
            sync()
            s_ = torch.cuda.Stream()
            s_.wait_stream(torch.cuda.current_stream())
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.stream(s_):
                with torch.cuda.graph(gr, stream=s_):
                    out = chain(arm, q)
            sync()
            G[(arm, q)] = (gr, out)
    say("graphs captured", len(G))
    base = ARMS[0]
    eq = {}
    for q in range(a.nsets):
        e_ = chain(base, q).clone()
        sync()
        G[(base, q)][0].replay()
        sync()
        eq[f"graph_eq_eager/{q}"] = all_ok(nbits(e_, G[(base, q)][1]) == 0)
        ref_ = G[(base, q)][1].clone()
        fin = bool(torch.isfinite(ref_.float()).all())
        eq[f"finite/{q}"] = all_ok(fin)
        eq[f"absmax/{q}"] = float(ref_.float().abs().max())
        for arm in ARMS[1:]:
            if set(toks(arm)) & set(PROBES):
                continue
            if "sx" in toks(arm):   # SX1: graph == eager (bitwise), chain vs the first arm by rel L2
                ex_ = chain(arm, q).clone()
                sync()
            G[(arm, q)][0].replay()
            sync()
            nb = nbits(ref_, G[(arm, q)][1])
            eq[f"{arm}/{q}"] = dict(bitwise=all_ok(nb == 0), nbits=nb)
            if "sx" in toks(arm):
                rl = rel2(G[(arm, q)][1], ref_)
                eq[f"{arm}/{q}"].update(rel=float("%.3g" % rl), tol_ok=all_ok(rl <= 1e-2),
                                        graph_eq_eager=all_ok(nbits(ex_, G[(arm, q)][1]) == 0),
                                        finite=all_ok(bool(torch.isfinite(G[(arm, q)][1].float()).all())))
    eq["ring_clean"] = all_ok(ring.clean())
    res["checks"]["chain"] = eq
    say("CHAIN", json.dumps(eq))

    # ---- (3) TIME: rounds x arms (rotated order) x sets; µs/layer
    T = {arm: [] for arm in ARMS}
    for rd in range(a.rounds):
        order = ARMS[rd % len(ARMS):] + ARMS[:rd % len(ARMS)]
        for arm in order:
            v = []
            for q in range(a.nsets):
                gr = G[(arm, q)][0]
                sync()
                for _ in range(3):
                    gr.replay()
                torch.cuda.synchronize()
                dist.barrier()
                ts = []
                for _ in range(a.iters):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    gr.replay()
                    e1.record()
                    e1.synchronize()
                    ts.append(e0.elapsed_time(e1) * 1000.0 / LAYERS)
                v.append(statistics.median(ts))
            T[arm].append(statistics.mean(v))
    sync()
    allT = gather(T)
    summ = {}
    for arm in ARMS:
        d = [x - y for x, y in zip(T[arm], T[base])]
        summ[arm] = dict(us_layer=round(statistics.median(T[arm]), 3), d=round(statistics.median(d), 3),
                         d_sd=round(statistics.pstdev(d), 3), rounds=[round(x, 3) for x in T[arm]],
                         rank_us=[round(statistics.median(t_[arm]), 3) for t_ in allT])
        say(f"TIME {arm:24s} {summ[arm]['us_layer']:8.3f} us/layer  d vs {base}: {summ[arm]['d']:+.3f} "
            f"(sd {summ[arm]['d_sd']:.3f}) ranks {summ[arm]['rank_us']}")
    res["time"] = summ
    if a.reps > 1:   # TIMEG: per round, mean over an arm's instances; inst = each instance's d vs the base group
        grp = {}
        for arm in ARMS:
            grp.setdefault(arm.split("#")[0], []).append(arm)
        gm = {b: [statistics.mean(T[i][rd] for i in ins) for rd in range(a.rounds)] for b, ins in grp.items()}
        bg = base.split("#")[0]
        res["timeg"] = {}
        for b, ins in grp.items():
            d = [x - y for x, y in zip(gm[b], gm[bg])]
            idd = [round(statistics.median([x - y for x, y in zip(T[i], gm[bg])]), 3) for i in ins]
            res["timeg"][b] = dict(us_layer=round(statistics.median(gm[b]), 3), d=round(statistics.median(d), 3),
                                   d_sd=round(statistics.pstdev(d), 3), inst_d=idd)
            say(f"TIMEG {b:24s} {res['timeg'][b]['us_layer']:8.3f} us/layer  d vs {bg}: {res['timeg'][b]['d']:+.3f} "
                f"(sd {res['timeg'][b]['d_sd']:.3f}) inst d {idd} spread {max(idd) - min(idd):.3f}")
    res["checks"]["ring_clean_after_time"] = all_ok(ring.clean())

    # ---- (4) PROF: Kineto exposed per kernel group per launch (ledger rule), every rank
    parms = {"first": ARMS[:1], "all": ARMS, "none": []}[a.profile]
    res["prof"] = {}
    for arm in parms:
        gr = G[(arm, 0)][0]
        sync()
        for _ in range(3):
            gr.replay()
        sync()
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                gr.replay()
                torch.cuda.synchronize()
        dist.barrier()
        tp = f"{os.path.splitext(a.out)[0]}.{arm}.r{rank}.trace.json"
        prof.export_chrome_trace(tp)
        ev = [e for e in json.load(open(tp))["traceEvents"] if e.get("cat") == "kernel"]
        if rank != 0:
            os.remove(tp)
        ev.sort(key=lambda e: e["ts"])
        # the middle replay: kernels between the 2nd and 3rd FceFront-group boundaries (by count)
        n_ = len(ev) // 3
        mid = ev[n_:2 * n_]

        def grp(e):
            n = e["name"]
            gd = tuple(e.get("args", {}).get("grid", []))
            for k_, s_ in (("FceFront", "FceFront"), ("hcpf_finred_w", "finred_w"), ("MoeDecodeFront", "front"),
                           ("shared_expert_gate", "gate")):
                if s_ in n or k_ in n:
                    return k_
            if "SplitKDense" in n:
                return f"hc[{gd[0] if gd else '?'}]"
            return n[:40]
        mx, ex = -1e30, {}
        for e in mid:
            s0, e0 = float(e["ts"]), float(e["ts"]) + float(e["dur"])
            ex.setdefault(grp(e), []).append((max(0.0, e0 - max(s0, mx)), float(e["dur"])))
            mx = max(mx, e0)
        tab = {k: dict(n=len(v), exposed_per=round(sum(x[0] for x in v) / len(v), 3),
                       raw_per=round(sum(x[1] for x in v) / len(v), 3), exposed_sum=round(sum(x[0] for x in v), 2))
               for k, v in ex.items()}
        tot = round((float(mid[-1]["ts"]) + float(mid[-1]["dur"]) - float(mid[0]["ts"])) / LAYERS, 3) if mid else 0
        allp = gather({"tab": tab, "span_per_layer": tot})
        res["prof"][arm] = allp
        if rank == 0:
            say(f"PROF {arm} span/layer {tot}")
            for k, v in sorted(tab.items(), key=lambda kv: -kv[1]["exposed_sum"]):
                say(f"   {k:44s} n {v['n']:3d} exposed/launch {v['exposed_per']:6.3f} raw {v['raw_per']:6.3f} "
                    f"ranks exp " + " ".join(f"{p_['tab'].get(k, {}).get('exposed_per', float('nan')):.3f}"
                                              for p_ in allp))

    # ---- (5) STAMPS (.t arms): phases vs the median wait stamp, per rank
    SL = {0: "entry", 1: "wait", 2: "tables", 4: "first_tma", 5: "fc1_first_data", 14: "fc1_all_data", 6: "fc1_acc",
          7: "last_ll_store", 15: "fc2_w_seen", 3: "b2_ready", 8: "fc2_acc", 9: "pairs_done", 10: "S_seen",
          11: "producer_done", 12: "epi_done", 13: "exit", 16: "x_ready", 17: "pair0_done", 20: "sdown_done",
          18: "tk_quant_acq", 19: "tk_row_min", 21: "tk_row_max", 23: "tk_picks", 24: "tk_header"}   # MOEC20: TKE words
    res["stamps"] = {}
    for arm in [x for x in ARMS if "t" in toks(x) and "#" not in x]:
        r_ = FF[arm]
        lo = r_.k.D if "sx" in toks(arm) else 0   # SX1: routed rows D..G-1; sx rows 0..D-1
        XL = [("exit_rb0_39", lo, lo + 40, 13)] + ([(nm, 0, lo, c) for c, nm in (
            (5, "sx_x_ready"), (4, "sx_A_landed"), (6, "sx_umma_done"), (7, "sx_act_stored"), (9, "sx_S_release"))]
            if lo else [])
        XL += [("exit_early", lo, r_.k.G - ff.BDL_LATE, 13), ("exit_late", r_.k.G - ff.BDL_LATE, r_.k.G, 13),
               ("tables_late", r_.k.G - ff.BDL_LATE, r_.k.G, 2), ("fc2_acc_late", r_.k.G - ff.BDL_LATE, r_.k.G, 8)]
        per = {v: {"p50": [], "max": [], "min": [], "p90": [], "p95": []} for v in list(SL.values()) + [x[0] for x in XL]}
        tail = {"late_max": 0, "n": 0, "max_m_p90": [], "max_m_p95": [], "max_m_2nd": []}   # MOEC20 exit-tail block
        for q in range(a.nsets):
            r_.tsb.zero_()
            sync()
            G[(arm, q)][0].replay()
            sync()
            tb = r_.tsb.view(LAYERS, r_.k.G, 32).long().cpu().numpy()
            for li in range(LAYERS):
                t = tb[li]
                ref = int(np.median(t[:, 1]))
                for sl, nm, col in ([(sl, nm, t[r_.k.p0: r_.k.p0 + 40, sl] if sl in (16, 17) else t[lo:, sl])
                                     for sl, nm in SL.items()] + [(c, nm, t[a_:b_, c]) for nm, a_, b_, c in XL]):
                    v = col[col != 0]
                    if len(v) == 0:
                        continue
                    d_ = (((v - ref + (1 << 31)) % (1 << 32)) - (1 << 31)) / 1e3
                    per[nm]["p50"].append(float(np.median(d_)))
                    per[nm]["max"].append(float(d_.max()))
                    per[nm]["min"].append(float(d_.min()))
                    per[nm]["p90"].append(float(np.percentile(d_, 90)))
                    per[nm]["p95"].append(float(np.percentile(d_, 95)))
                ex_ = t[lo:, 13]
                ok_ = ex_ != 0
                if ok_.sum() > 2:
                    d_ = (((ex_ - ref + (1 << 31)) % (1 << 32)) - (1 << 31)) / 1e3
                    d_ = np.where(ok_, d_, -1e9)
                    o_ = np.argsort(d_)
                    tail["n"] += 1
                    tail["late_max"] += int(lo + int(o_[-1]) >= r_.k.G - ff.BDL_LATE)
                    v_ = d_[ok_]
                    tail["max_m_p90"].append(float(v_.max() - np.percentile(v_, 90)))
                    tail["max_m_p95"].append(float(v_.max() - np.percentile(v_, 95)))
                    tail["max_m_2nd"].append(float(d_[o_[-1]] - d_[o_[-2]]))
        mine = {nm: {k: round(float(np.median(v)), 3) for k, v in dd.items() if v} for nm, dd in per.items()}
        mine["exit_tail"] = {"late_max_frac": round(tail["late_max"] / max(1, tail["n"]), 3),
                             **{k: round(float(np.median(tail[k])), 3) for k in ("max_m_p90", "max_m_p95", "max_m_2nd")
                                if tail[k]}}
        res["stamps"][arm] = gather(mine)
        if rank == 0:
            say(f"STAMPS {arm} (us vs median wait; median over layers and sets of per-layer p50 / max; ranks 0..3)")
            for nm in list(SL.values()) + [x[0] for x in XL]:
                row = [p_.get(nm, {}) for p_ in res["stamps"][arm]]
                if any(row):
                    say(f"   {nm:14s} p50 " + " ".join(f"{x.get('p50', float('nan')):6.2f}" for x in row)
                        + "   p90 " + " ".join(f"{x.get('p90', float('nan')):6.2f}" for x in row)
                        + "   max " + " ".join(f"{x.get('max', float('nan')):6.2f}" for x in row))
            say("   exit_tail      " + " | ".join(
                " ".join(f"{k} {v}" for k, v in p_.get("exit_tail", {}).items()) for p_ in res["stamps"][arm]))
    res["checks"]["ring_clean_end"] = all_ok(ring.clean())
    if rank == 0:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    sync()
    say("PR4-DONE")


try:
    main()
except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    print(f"PR4-FAILED rank={rank} {e!r}"[:400], flush=True)
    os._exit(2)
dist.destroy_process_group()
