#!/usr/bin/env python3
"""MOEC16 copy of MOEC15's pr4 (md5 01231a0f) + the s0t per-warp stamp readout (arms with tokens t and s0t; raw stamps
to $Y/moec16/results/<tag>-s0t-<arm>-r<rank>.npz, summary lines S0T on rank 0 and S0TR per rank).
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


def nbits(a, b):
    it = torch.int16 if a.element_size() == 2 else torch.int32
    return int((a.contiguous().view(it) != b.contiguous().view(it)).sum())


def s0t_report(raw, G, npc):
    """raw [sets, layers, 2G, 32] int64 stamps (first G rows: ts slots; next G rows: s0t words). Returns {name: value}."""
    M32 = 1 << 32
    out = {}
    acc = {}

    def put(k, v):
        acc.setdefault(k, []).extend([float(x) for x in np.atleast_1d(v) if np.isfinite(x)])

    for q in range(raw.shape[0]):
        for li in range(raw.shape[1]):
            B = raw[q, li, :G]
            X = raw[q, li, G:2 * G]
            W = int(np.median(B[:, 1]))

            def rel(col):
                c = col.astype(np.int64)
                r = (((c - W + (M32 >> 1)) % M32) - (M32 >> 1)) / 1e3
                return np.where(c != 0, r, np.nan)
            b = {k: rel(B[:, k]) for k in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15)}
            x = {k: rel(X[:, k]) for k in list(range(0, 27)) + [29, 30]}
            n1, n2 = X[:, 27], X[:, 28]
            cta = np.arange(G)
            pair = cta < npc
            # FC1 tail: last stage landed (ts 14) -> issue returned (x2) -> complete seen by warp 4 (x3); 1-job CTAs
            one1 = n1 == 1
            t1 = x[3] - b[14]
            iss1 = x[2] - b[14]
            lat1 = x[3] - x[2]
            lo, hi = b[14], x[3]
            cov_dot = np.clip(np.minimum(hi, x[9]) - np.maximum(lo, x[8]), 0, None)
            cov_sum = np.clip(np.minimum(hi, x[10]) - np.maximum(lo, x[9]), 0, None)
            cov = np.nan_to_num(cov_dot) + np.nan_to_num(cov_sum)
            fr = cov / np.where(t1 > 0, t1, np.nan)
            for nm, sel in (("idle", one1 & (np.nan_to_num(fr) == 0)), ("part", one1 & (fr > 0) & (fr < 0.5)),
                            ("busy", one1 & (fr >= 0.5)), ("nopair", one1 & ~pair), ("pair", one1 & pair)):
                put(f"fc1.tail[{nm}]", t1[sel])
                put(f"fc1.issue[{nm}]", iss1[sel])
                put(f"fc1.lat[{nm}]", lat1[sel])
                put(f"fc1.n[{nm}]", np.ones(int(sel.sum())))
            put("fc1.seen_lag w0 (x12 - x3)", (x[12] - x[3])[one1])
            put("fc1.seen_lag epi (ts6 - x3)", (b[6] - x[3])[one1])
            put("fc1.epi w0 (x13 - x12)", (x[13] - x[12])[one1])
            # FC2 tail: lines in (ts 3) -> issue returned (x6) -> complete seen by warp 4 (x7); 1-unit CTAs
            one2 = n2 == 1
            t2 = x[7] - b[3]
            iss2 = x[6] - b[3]
            lat2 = x[7] - x[6]
            lo, hi = b[3], x[7]
            ph = {"spin": (x[14], x[15]), "act": (x[15], x[16]), "dot": (x[16], x[17]), "store": (x[17], x[18]),
                  "fc1epi": (x[12], x[13])}
            covs = {k: np.nan_to_num(np.clip(np.minimum(hi, e) - np.maximum(lo, s_), 0, None)) for k, (s_, e) in ph.items()}
            cuda_core = covs["act"] + covs["dot"] + covs["store"] + covs["fc1epi"]
            fr2 = cuda_core / np.where(t2 > 0, t2, np.nan)
            for nm, sel in (("idle", one2 & (np.nan_to_num(fr2) == 0)), ("part", one2 & (fr2 > 0) & (fr2 < 0.5)),
                            ("busy", one2 & (fr2 >= 0.5))):
                put(f"fc2.tail[{nm}]", t2[sel])
                put(f"fc2.issue[{nm}]", iss2[sel])
                put(f"fc2.lat[{nm}]", lat2[sel])
                put(f"fc2.n[{nm}]", np.ones(int(sel.sum())))
            for k, v in covs.items():
                put(f"fc2.w0 cover {k} (mean over CTAs)", np.array([np.mean(v[one2]) if one2.any() else np.nan]))
            put("fc2.seen_lag w0 (x19 - x7)", (x[19] - x[7])[one2])
            blk = one2 & (x[18] > x[7])
            put("fc2.frac sdown_done > fc2_done", np.array([blk.sum() / max(one2.sum(), 1)]))
            put("fc2.seen_lag[blocked]", (x[19] - x[7])[blk])
            put("fc2.seen_lag[free]", (x[19] - x[7])[one2 & ~blk])
            put("fc2.epi w0 (x20 - x19)", (x[20] - x[19])[one2])
            put("sd.spin (x15 - x14)", x[15] - x[14])
            put("sd.act (x16 - x15)", x[16] - x[15])
            put("sd.dot (x17 - x16)", x[17] - x[16])
            put("sd.store (x18 - x17)", x[18] - x[17])
            put("sd.S_seen (x15)", x[15])
            put("sd.done (x18)", x[18])
            put("fc2.done (x7)", x[7])
            put("fc2.b2 (ts3)", b[3])
            # engine publish end per layer: max over CTAs of max(FC2 epilogue done x20, shared-down done x18)
            pubt = np.fmax(x[20], x[18])
            c = int(np.nanargmax(pubt))
            put("L.pub_end max (per layer)", np.array([pubt[c]]))
            put("L.pub_end p50 (per layer)", np.array([np.nanmedian(pubt)]))
            put("L.max-CTA set by fc2 (1) / sdown (0)", np.array([1.0 if x[20][c] >= x[18][c] else 0.0]))
            put("L.max-CTA blocked (sdown > fc2 done)", np.array([1.0 if x[18][c] > x[7][c] else 0.0]))
            put("L.max-CTA fc2 tail", np.array([t2[c]]))
            put("L.max-CTA fc2 seen lag", np.array([x[19][c] - x[7][c]]))
            # what-if bounds (us per layer at the engine's publish end; no knock-on modelled)
            wf_unblock = np.fmax(x[18], x[7] + (x[20] - x[19]))     # FC2 epilogue starts at completion
            put("WI.unblock fc2 epi (max pub delta)", np.array([np.nanmax(wf_unblock) - pubt[c]]))
            idle_t2 = np.nanmedian(t2[one2 & (np.nan_to_num(fr2) == 0)]) if (one2 & (np.nan_to_num(fr2) == 0)).any() else np.nan
            sh = np.where(one2 & (t2 > idle_t2), t2 - idle_t2, 0.0) if np.isfinite(idle_t2) else np.zeros(G)
            wf_quiet = np.fmax(x[18], np.fmax(x[7] - np.nan_to_num(sh), x[18]) + (x[20] - x[19]))
            put("WI.fc2 tail -> idle p50 (max pub delta)", np.array([np.nanmax(wf_quiet) - pubt[c]]))
            put("WI.both (max pub delta)", np.array([np.nanmax(np.fmax(x[18], x[7] - np.nan_to_num(sh) + (x[20] - x[19])))
                                                     - pubt[c]]))
            # FC1 -> FC2 hop: the unit's expert v = cta // 20 (1-job / 1-unit layers only)
            if (n1 <= 1).all() and (n2 <= 1).all():
                for cc in range(G):
                    if n2[cc] == 1:
                        v = cc // 20
                        prod = range(v * 20, min(v * 20 + 20, G))
                        ell = np.nanmax(b[7][list(prod)])
                        put("hop.b2 - expert last_ll", np.array([b[3][cc] - ell]))
                        put("hop.poll_end - expert last_ll", np.array([x[30][cc] - ell]))
                        put("hop.expert last_ll - own last_ll", np.array([ell - b[7][cc]]))
            # gap #6: tables -> warp 7 path start -> vinfo in hand -> first FC1 job issued
            put("g6.tables (ts2)", b[2])
            put("g6.w7 start - tables", x[22] - b[2])
            put("g6.w7 vinfo - start", x[24] - x[22])
            put("g6.w7 issued - vinfo", x[23] - x[24])
            put("g6.w5 x-stage (x26 - x25)", x[26] - x[25])
            put("g6.w5 x-stage start - w7 start", x[25] - x[22])
            put("fc1.data0 (ts5)", b[5])
            put("fc1.all (ts14)", b[14])
            put("fc1.done (x3)", x[3])
            put("exit (ts13)", b[13])
    for k, v in acc.items():
        if k.startswith(("fc1.n[", "fc2.n[")):
            out[k] = int(len(v))
        elif v:
            out[k] = round(float(np.median(v)), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="pub.tk.vp.vs,pub.tk")
    ap.add_argument("--served", default="pub.tk.vp.vs", help="the served arm (M13: pub + TKE + VPUB vp vs)")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--copies", type=int, default=48)
    ap.add_argument("--nsets", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=20)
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
        st.tab = torch.zeros(sum(sizes) + APAD, dtype=torch.int32, device=dev)
        st.tw = torch.zeros((R, TOPK), dtype=torch.bfloat16, device=dev)
        st.tids = torch.zeros((R, TOPK), dtype=torch.int32, device=dev)
        st.stage = torch.zeros(32 * NE, dtype=torch.int32, device=dev)
        st.e2p, p2t, cte, ctl, nct, npd = torch.split(st.tab[: sum(sizes)], sizes)
        i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
        st.md = TrtllmMoERoutingMetadataSlot(
            tile_n=8, total_num_padded_tokens=npd, expanded_idx_to_permuted_idx=st.e2p, permuted_idx_to_token_idx=p2t,
            expert_weights=st.tw, expert_count_histogram=i32(1024), num_tokens_per_expert=i32(512),
            cta_idx_xy_to_batch_idx=cte, cta_idx_xy_to_mn_limit=ctl, num_non_exiting_ctas=nct)
        return st

    S = [[mkstate(idn) for idn in lay] for lay in SETS]
    MAXT = dfm._table_sizes(R, NL, 8)[2]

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

    ARMS = [x if k == 0 else f"{x}#{k}" for k in range(a.reps) for x in a.arms.split(",")]

    def toks(arm):   # arm#k: instance k of arm
        return arm.split("#")[0].split(".")
    PROBES = ("xsd", "xpb", "xnx", "xnc", "np")

    def opts_of(arm):
        tok = toks(arm)
        assert tok[0] == "pub", arm
        ex = tuple(t for t in tok[1:] if t not in ("tk", "t") and not t.startswith(("no", "z", "fd")))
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
            FF[arm] = ff.FceFrontRunner(dev, R, MAXT, ts=ts, nts=LAYERS if ts else 1, opts=opts_of(arm))
        except (AssertionError, ValueError) as e:   # an opt mix the engine refuses (smem, exclusive opts): drop the arm
            assert arm != ARMS[0], (arm, e)
            say(f"BUILD-REFUSED {arm}: {type(e).__name__} {e}")
            ARMS.remove(arm)
            continue
        if ts:
            k0 = FF[arm].k
            FF[arm].k = FceFrontX(k0.G, R, MAXT, ts=True, opts=k0.opts)
        zs = [t for t in toks(arm) if t.startswith("z")]   # rig-only: share runner buffers with the first arm
        for z in zs:
            assert opts_of(arm) == opts_of(ARMS[0]) and arm != ARMS[0], (arm, "z tokens need the first arm's opts")
            for nm in ZBUF[z]:
                setattr(FF[arm], nm, getattr(FF[ARMS[0]], nm))
        say(f"engine {arm}", FF[arm].info(), f"shares {zs} with {ARMS[0]}" if zs else "")
    SERVED = a.served   # M13 served form: ENGINE_OPTS + ll + pub + TK_OPTS + vp vs (SGLANG_Q38_FCE_LL/_TK/_VPUB, FIN_F = 1)
    res["meta"]["form"] = {arm: dict(served=arm == SERVED, rings="remote (3 remote + 1 local, hcpf_finred_w)",
                                     engine="pub", ranks=4, opts=list(opts_of(arm))) for arm in ARMS}
    for arm in [x for x in ARMS if "#" not in x]:
        say(f"FORM {arm}: {'SERVED FORM' if arm == SERVED else 'variant'}; rings: remote (3 remote + 1 local) + "
            f"hcpf_finred_w; engine: pub; ranks: 4; opts {'.'.join(opts_of(arm))}"
            f"{'; front probe ' + '.'.join(t for t in toks(arm) if t.startswith('fd')) if any(t.startswith('fd') for t in toks(arm)) else ''}")
    if rank == 0:   # TOOLS20 rule: one line naming the served arm, before any result
        print(f"RIG_SERVED arm={SERVED if SERVED in ARMS else 'none'} form=M13 served MoE pub.tk.vp.vs "
              f"(SGLANG_Q38_FCE_LL/_TK/_VPUB=1, FIN_F=1, FRONT_EARLY {qf.FRONT_EARLY}; topx/items/m13.env; "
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

    def front(st, tk, ctrl, tkc=False, fd=(0, 0)):
        fn = dfm._compile(R, H, NL, 8, early=qf.FRONT_EARLY, ll=True, tk=tk, tkc=tkc, tkr=qf.TK_REPS if tk else 1,
                          **({"fdl": fd[0], "fdq": fd[1]} if fd != (0, 0) else {}))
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
    t_pad = torch.zeros((32, 384), dtype=torch.bfloat16, device=dev)

    def hc_in(li, carry):
        """HC down' fold -> up' fold (the served MoE input x) from the previous finalize's yw / ss."""
        comb, yw, ss = carry
        hw_ = HCW[li]
        rstd = torch.empty(R, HC, dtype=torch.float32, device=dev)
        pn = torch.empty(R, 16 * HC, dtype=torch.float32, device=dev)
        FK.run_splitk_dense_silu_fold(yw, hw_["down"].T, t_pad[:R, :LOW], True, TD, 1.0 / HC, ss, rstd, hw_["inj"],
                                      pn, npp=K.NPP, eps=EPS, slots=16)
        x = torch.empty(R, H, dtype=torch.bfloat16, device=dev)
        FK.run_splitk_dense_gate_fold(t_pad[:R], hw_["up"].T, yw, x, True, TU, 1.0 / HC, HC, rstd)
        return x, pn

    def layer(arm, q, li, carry, ref=False):
        """One served MoE layer; ref: the non-pub engine + K.finalize_fold instead (LLHC2 path)."""
        st, w = S[q][li], WX[li % a.copies]
        wgu, wd, wg = SH[li]
        x, pn = hc_in(li, carry)
        cur = torch.cuda.current_stream()
        alt.wait_stream(cur)
        with torch.cuda.stream(alt):
            gate = seg.shared_expert_gate(x, wg)
        tk = (not ref) and "tk" in toks(arm)
        r_ = REF if ref else FF[arm]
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
                    ok = all(v == 0 for v in d.values()) and int(FF[arm].ctrl[ffi.C_ERR]) == 0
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
            G[(arm, q)][0].replay()
            sync()
            nb = nbits(ref_, G[(arm, q)][1])
            eq[f"{arm}/{q}"] = dict(bitwise=all_ok(nb == 0), nbits=nb)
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
          11: "producer_done", 12: "epi_done", 13: "exit", 16: "x_ready", 17: "pair0_done", 20: "sdown_done"}
    res["stamps"] = {}
    S0 = {}
    for arm in [x for x in ARMS if "t" in toks(x) and "#" not in x]:
        r_ = FF[arm]
        per = {v: {"p50": [], "max": [], "min": []} for v in SL.values()}
        for q in range(a.nsets):
            r_.tsb.zero_()
            sync()
            G[(arm, q)][0].replay()
            sync()
            tball = r_.tsb.view(LAYERS, -1, 32).long().cpu().numpy()
            tb = tball[:, :r_.k.G]
            if getattr(r_.k, "s0t", False):
                S0[(arm, q)] = tball
            for li in range(LAYERS):
                t = tb[li]
                ref = int(np.median(t[:, 1]))
                for sl, nm in SL.items():
                    col = t[r_.k.p0: r_.k.p0 + 40, sl] if sl in (16, 17) else t[:, sl]
                    v = col[col != 0]
                    if len(v) == 0:
                        continue
                    d_ = (((v - ref + (1 << 31)) % (1 << 32)) - (1 << 31)) / 1e3
                    per[nm]["p50"].append(float(np.median(d_)))
                    per[nm]["max"].append(float(d_.max()))
                    per[nm]["min"].append(float(d_.min()))
        mine = {nm: {k: round(float(np.median(v)), 3) for k, v in dd.items() if v} for nm, dd in per.items()}
        res["stamps"][arm] = gather(mine)
        if rank == 0:
            say(f"STAMPS {arm} (us vs median wait; median over layers and sets of per-layer p50 / max; ranks 0..3)")
            for nm in SL.values():
                row = [p_.get(nm, {}) for p_ in res["stamps"][arm]]
                if any(row):
                    say(f"   {nm:14s} p50 " + " ".join(f"{x.get('p50', float('nan')):6.2f}" for x in row)
                        + "   max " + " ".join(f"{x.get('max', float('nan')):6.2f}" for x in row))
    for arm in sorted({k_[0] for k_ in S0}):
        tag_ = os.path.basename(a.out).rsplit(".", 1)[0]
        raw = np.stack([S0[(arm, q)] for q in range(a.nsets)]).astype(np.int64)
        np.savez_compressed(f"{Y}/moec16/results/{tag_}-s0t-{arm.replace('.', '_')}-r{rank}.npz", tsb=raw,
                            G=FF[arm].k.G, npc=FF[arm].k.npc, p0=FF[arm].k.p0)
        rep_ = s0t_report(raw, FF[arm].k.G, FF[arm].k.npc)
        allr = gather(rep_)
        res.setdefault("s0t", {})[arm] = allr
        if rank == 0:
            say(f"S0T {arm}: per-warp stamps (us; p50 over CTAs x layers x sets unless noted; ranks 0..3 in [])")
            for key in rep_:
                vals = [r__.get(key) for r__ in allr]
                say(f"   {key:46s} " + " ".join("   nan" if v is None else (f"{v:6.3f}" if isinstance(v, float) else f"{v:6d}")
                                                for v in vals))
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
