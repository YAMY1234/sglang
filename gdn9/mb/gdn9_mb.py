"""GDN9 fs4s rig = gdn8_mb.py plus HC-stand-in smem per variant ("_hc", bytes) and front split-4 variants. Question: if
HC up' were slim enough to co-reside with the GDN front (the blocker of GDN3 R2's reopen line and of the GDN5 cluster
route), what does the front gain? base = served (front split 2 / 10 stages, HC spins 232,448 B, front CTAs cannot share
an SM with a spin); base_s = same front, spins 40,960 B (front CTAs co-reside); FS4 = front split 4 / 5 stages
(~100 KB, 260 CTAs) with 232 KB spins (in-server FS4 measured +0.019 / +0.053 ms/step); FS4_s = FS4 with slim spins
(the ceiling). FS4 is an fp32 split-K reorder (Q2; GDN3 G1c-class), so its numerics are reported, not gated.
Everything below is the gdn8 rig unchanged (prints keep the GDN8_ prefixes).

"""
import argparse, gzip, json, os, re, statistics as st, sys
import torch

CH, K, PACKED, HK, HV, OUT_K = 2560, 2560, 4120, 4, 12, 1536
L = 36
SLOTS = 4
FRONT = {"SGLANG_Q38_GDN_FRONT_SPLITK": "2", "SGLANG_Q38_GDN_FRONT_SPLITK_MIN_ROWS": "4",
         "SGLANG_Q38_GDN_FRONT_SPLITK_STAGES": "10", "SGLANG_Q38_GDN_FRONT_CONV_PRE": "1",
         "SGLANG_Q38_MK_GDN_EARLY_HIST": "1", "SGLANG_Q38_MK_GDN_NO_O": "1"}
FRONT["SGLANG_PDLR1_TAW"] = "1"  # served (M14); LMP_R requires it
VARIANTS = {"base": {}, "base2": {}, "LMP": {"_lmp": 1}, "LMPD": {"_lmp": 2},
            "LMPR": {"_lmp": 5}, "LMPR2": {"_lmp": 5},  # GDN8 LMP_R
            "PRO": {"SGLANG_GDN8_PRO": "1"}, "LMPRP": {"_lmp": 5, "SGLANG_GDN8_PRO": "1"}}
HC_SLIM = 40960  # GDN9: a slim HC up' stand-in; 187,656 (front S10) + 40,960 + 2 KB reserve fits one SM
_FS4 = {"SGLANG_Q38_GDN_FRONT_SPLITK": "4", "SGLANG_Q38_GDN_FRONT_SPLITK_STAGES": "5"}
VARIANTS.update({"base_s": {"_hc": HC_SLIM}, "FS4": dict(_FS4), "FS4_s": dict(_FS4, _hc=HC_SLIM)})


def reorders(v):
    return v.startswith("FS4")
KEYS = sorted({k for v in VARIANTS.values() for k in v if not k.startswith("_")})
TAC = (64, 8, 4, 3)  # served out_proj tactic since stk2x (GDN3 S4)
SPIN_SRC = r"""
extern "C" __global__ void gdn5_spin(unsigned long long ns) {
  extern __shared__ unsigned char hold[];
  if (threadIdx.x == 0) hold[0] = 0;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < ns);
}
"""


def bits_ne(a, b):
    it = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return int((a.contiguous().view(it) != b.contiguous().view(it)).sum())


def setv(v):
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ.update(FRONT)
    os.environ.update({k: x for k, x in VARIANTS[v].items() if not k.startswith("_")})


def tac(v):
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk import SplitKTactic
    return SplitKTactic(*VARIANTS[v].get("_tactic", TAC))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="base,LMP,base2")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--pre-ns", default="hc2200:2600")
    ap.add_argument("--rows", default="", help="out_proj-alone rows (after a 1-CTA spin)")
    ap.add_argument("--prof", type=int, default=0)
    ap.add_argument("--ridx", default="0,1,2,3", help="replay rows for numerics: (write_pos, cache_base) = "
                    "(7,5) (0,15) (12,2) (7,9)")
    a = ap.parse_args()
    names = a.variants.split(",")
    os.environ.update(FRONT)
    import sglang.srt.q38.q38_mkgdn_front as front
    from sglang.kernels.ops.attention import q38_mkgdn as mk
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk import SplitKTactic
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_pub import run_splitk_dense_pub
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    props = torch.cuda.get_device_properties(dev)
    sys.path.insert(0, "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/bin")
    from rigserved import served
    served("base", "M14 GDN chain: front split-K 2 / 10 stages / CONV_PRE, MK core EARLY_HIST NO_O fused norm "
           "(no LMP, no PRO2), out pub S4 64,8,4,3 with PDLR1 TAW (topx/items/m14.env)")
    print(f"GDN8_START gpu={props.name} sm={props.major}{props.minor} sms={props.multi_processor_count} "
          f"variants={names} pre={a.pre_ns}", flush=True)
    tactic = SplitKTactic(64, 8, 2, 6)
    import ctypes
    from cuda.bindings import driver as cu, nvrtc
    prog = mk._check(nvrtc.nvrtcCreateProgram(SPIN_SRC.encode(), b"gdn5_spin.cu", 0, [], []), "create")
    opts = [f"--gpu-architecture=sm_{props.major}{props.minor}a".encode()]
    assert int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) == 0
    cubin = b" " * mk._check(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
    mk._check(nvrtc.nvrtcGetCUBIN(prog, cubin), "cubin")
    spin_fn = mk._check(cu.cuModuleGetFunction(mk._check(cu.cuModuleLoadData(cubin), "module"), b"gdn5_spin"), "fn")
    HC_SMEM = 232448
    mk._check(cu.cuFuncSetAttribute(spin_fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                    HC_SMEM), "spin smem")

    def spin(ns, ctas=1, smem=16):  # the spin kernel writes hold[0]: never 0 bytes of dynamic smem
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = ctas, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 32, 1, 1
        cfg.sharedMemBytes = smem
        cfg.hStream = cu.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        at = cu.CUlaunchAttribute()
        at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs, cfg.numAttrs = [at], 1
        arg = ctypes.c_uint64(ns)
        args = (ctypes.c_void_p * 1)(ctypes.addressof(arg))
        mk._check(cu.cuLaunchKernelEx(cfg, spin_fn, ctypes.addressof(args), 0), "spin launch")

    gen = torch.Generator(device=dev).manual_seed(38)
    rn = lambda shape, s: (torch.randn(shape, device=dev, generator=gen) * s).bfloat16()
    Win = [rn((PACKED, K), 0.02) for _ in range(L)]
    Wout = [rn((CH, OUT_K), 0.02) for _ in range(L)]
    conv_w = [rn((CH, 4), 0.3) for _ in range(L)]
    A_log = [torch.rand(HV, device=dev, generator=gen) * 2.0 for _ in range(L)]
    dt_bias = [torch.randn(HV, device=dev, generator=gen) * 0.5 for _ in range(L)]
    norm_w = [(1.0 + 0.1 * torch.randn(128, device=dev, generator=gen)).bfloat16() for _ in range(L)]

    def make_pool():
        return dict(conv_state=rn((SLOTS, CH, 3), 1.0), phys=rn((SLOTS, CH, 6), 1.0),
                    temporal=rn((SLOTS, HV, 128, 128), 0.02), d=rn((SLOTS, HV, 16, 128), 0.05),
                    k=rn((SLOTS, HK, 16, 128), 0.09),
                    g=torch.randn((SLOTS, HV, 16), device=dev, generator=gen) * 0.1 - 0.2,
                    dlo=rn((SLOTS, HV, 16, 128), 1e-4), klo=rn((SLOTS, HK, 16, 128), 1e-4))

    pristine = [make_pool() for _ in range(L)]
    pools = [{k: v.clone() for k, v in p.items()} for p in pristine]
    win = lambda p: p["phys"].as_strided((SLOTS, 4, CH, 3), (CH * 6, 1, 6, 1))

    def reset():
        for p, q in zip(pools, pristine):
            for k in p:
                p[k].copy_(q[k])

    write_pos = torch.tensor([7, 0, 12, 7], device=dev, dtype=torch.int32)
    cache_base = torch.tensor([5, 15, 2, 9], device=dev, dtype=torch.int32)
    no_flush = torch.zeros(SLOTS, device=dev, dtype=torch.int8)
    x0 = torch.randn(4, K, device=dev, generator=gen).bfloat16()
    i32 = lambda v: torch.tensor(v, device=dev, dtype=torch.int32)
    sidx, iidx, ridx = i32([2]), i32([1]), torch.tensor([0], device=dev, dtype=torch.int64)
    ridx_list = [int(r) for r in a.ridx.split(",") if r]
    bufs, pubs, slots = {}, {}, {}
    PRE = [a.pre_ns]

    cnts = {}

    def cnt(v, l):  # allocate once, outside capture (setdefault would capture a fill kernel between front and core)
        if (v, l) not in cnts:
            cnts[(v, l)] = torch.zeros(64, dtype=torch.int32, device=dev)
        return cnts[(v, l)]

    def slot(v, l):
        if VARIANTS[v].get("_lmp") == 5:
            v = "r:" + v  # LMP_R slots are their own set, as in gdn_backend
        if (v, l) not in slots:
            slots[(v, l)] = tuple(torch.full((4, n), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
                                  for n in (PACKED, CH))
        return slots[(v, l)]

    def chain(v, keep, chained=True):
        setv(v)
        R = 4
        x = x0
        outs = []
        for l in range(L):
            p = pools[l]
            if PRE[0].startswith("hc"):
                for ns in PRE[0][2:].split(":"):
                    spin(int(ns), 80, VARIANTS[v].get("_hc", HC_SMEM))
            elif int(PRE[0]):
                spin(int(PRE[0]))
            lmp = VARIANTS[v].get("_lmp", False)
            packed, conv = front.run(x, Win[l], conv_w[l], None, p["conv_state"], sidx, win(p), iidx, pad_slot=-1,
                                     **({"out": slot(v, l)} if lmp else {}))
            z = packed[:, CH:CH + HV * 128].view(R, HV, 128)
            b = packed[:, CH + HV * 128:CH + HV * 129]
            a_ = packed[:, CH + HV * 129:]
            key = (v, l)
            lmp2 = VARIANTS[v].get("_lmp2", False)
            if key not in bufs:
                nb = (torch.full((R, HV, 128), -1, device=dev, dtype=torch.int16).view(torch.bfloat16) if lmp2 else
                      torch.zeros((R, HV, 128), device=dev, dtype=torch.bfloat16))
                if lmp2:
                    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_pub import LMP2_SLOTS
                    LMP2_SLOTS.add(nb.data_ptr())
                bufs[key] = (torch.empty((R, HV, 128), device=dev, dtype=torch.bfloat16), nb,
                             torch.empty((R, CH), device=dev, dtype=torch.bfloat16))
            o, nrm, y = bufs[key]
            pv = pubs.setdefault(key, [torch.empty((R, CH), device=dev, dtype=torch.bfloat16) for _ in range(3)])
            if keep:
                for t in pv:
                    t.view(torch.int16).fill_(-32768)
            if lmp == 5:
                ppk, pcv = slot(v, (l - 1) % L)
                prev = (pcv, ppk[:, CH:CH + HV * 128], ppk[:, CH + HV * 129:], ppk[:, CH + HV * 128:CH + HV * 129])
            mk.core(conv, a_, b, A_log[l], dt_bias[l], p["temporal"], p["d"], p["k"], p["g"], p["dlo"],
                    p["klo"], sidx, ridx, write_pos, cache_base, no_flush, o, z=z, norm_weight=norm_w[l],
                    normalized=nrm, eps=1e-6, lmp=lmp, **({"lmp2": lmp2} if lmp2 else {}),
                    **({"lmp_cnt": cnt(v, l)} if lmp == 2 else {}), **({"lmp_prev": prev} if lmp == 5 else {}))
            run_splitk_dense_pub(nrm.view(R, HV * 128), Wout[l].T, y, True, tac(v), pv)
            if keep:
                outs.append((packed.clone(), conv.clone(), nrm.clone(), y.clone(), tuple(t.clone() for t in pv)))
            if chained:
                x = y
        return outs

    snap = lambda: [{k: v.clone() for k, v in p.items()} for p in pools]
    summary = {"variants": names, "numerics": {}, "timing": {}, "prof": {}}
    ok_all = True
    ref = None
    def taken(v):  # slot elements not 0xFFFF after the run: LMP / LMPD none; LMPR exactly layer L-1's polled regions
        m = VARIANTS[v].get("_lmp")
        sv = "r:" + v if m == 5 else v
        bad = 0
        for (vv, l), (pk, cv) in slots.items():
            if vv != sv:
                continue
            n = sum(int((t.view(torch.int16) != -1).sum()) for t in (pk[:, CH:], cv))
            if m == 5 and l == L - 1:
                full = 4 * (HV * 128 + 2 * HV) + 4 * CH  # z, a, b and q | k | v of all 4 rows
                bad += full - n  # the last layer's slots stay taken until the next step's layer-0 core
            else:
                bad += n
        bad += sum(int((c != 0).sum()) for (vv, _), c in cnts.items() if vv == v)
        return bad

    for ri in ridx_list:
        ridx.fill_(ri)
        ref = None
        for v in names:  # numerics, unchained, two steps back to back (pools not reset between them)
            reset()
            outs = chain(v, True, chained=False)
            outs += chain(v, True, chained=False)
            torch.cuda.synchronize()
            fin = snap()
            if ref is None:
                ref = (outs, fin)
                continue
            od = [sum(bits_ne(o1[i][:, :CH] if i == 0 else o1[i], o0[i][:, :CH] if i == 0 else o0[i])
                      for o1, o0 in zip(outs, ref[0])) for i in (0, 2, 3)]
            if VARIANTS[v].get("_lmp"):
                od.append(taken(v))
            pd = sum(bits_ne(t1, t0) for o1, o0 in zip(outs, ref[0]) for t1, t0 in zip(o1[4], o0[4]))
            sd = sum(bits_ne(f1[k], f0[k]) for f1, f0 in zip(fin, ref[1]) for k in f1)
            ok = sum(od) == 0 and pd == 0 and sd == 0
            ok_all &= ok
            summary["numerics"][f"{v}@r{ri}"] = {"packed_conv_nrm_y": od, "pub": pd, "state": sd, "ok": ok}
            print(f"GDN8_NUM ridx={ri} variant={v} ok={int(ok)} packedqkv/nrm/y[/slots_bad] ndiff={od} pub_ndiff={pd} "
                  f"state_ndiff={sd} (2 steps x {L} layers)", flush=True)
    ridx.fill_(ridx_list[0])

    def gtime(g, n=L):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(3):
            g.replay()
        e0.record()
        for _ in range(a.reps):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) * 1000.0 / (a.reps * n)

    def capture(fn):
        reset()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        return g

    graphs = {}
    for v in names:
        graphs[v] = capture(lambda: chain(v, False))
        reset()
        eager = chain(v, True)
        torch.cuda.synchronize()
        for _ in range(3):  # LMP_R: each replay's layer 0 resets the previous replay's layer-35 slots
            reset()
            graphs[v].replay()
        torch.cuda.synchronize()
        gy = sum(bits_ne(bufs[(v, l)][2], eager[l][3]) for l in range(L))
        if VARIANTS[v].get("_lmp"):
            gy += taken(v)
        ok_all &= gy == 0
        print(f"GDN8_GRAPH variant={v} graph_eq_eager={int(gy == 0)} y_ndiff[+slots_bad]={gy} (3 replays)", flush=True)

    def abba(gs_, tag, n=L):
        per = {v: [] for v in names}
        order = names + names[::-1]
        for r in range(a.rounds):
            seq = order if r % 2 == 0 else order[::-1]
            got = {v: [] for v in names}
            for v in seq:
                got[v].append(gtime(gs_[v], n))
            for v in names:
                per[v].append(st.mean(got[v]))
        base = per[names[0]]
        for v in names:
            d = [x - b for x, b in zip(per[v], base)]
            summary["timing"][f"{v}@{tag}"] = {"us_med": st.median(per[v]), "delta_med": st.median(d),
                                               "delta_sd": st.pstdev(d), "ms_step": st.median(d) * L / 1000.0}
            print(f"GDN8_TIME {tag} variant={v} us={st.median(per[v]):.3f} delta_vs_{names[0]}={st.median(d):+.3f} "
                  f"(sd {st.pstdev(d):.3f}, n {len(d)}) ms_step={st.median(d) * L / 1000.0:+.4f}", flush=True)

    abba(graphs, f"chain_pre{a.pre_ns}")

    # rows 4/5/6: out_proj alone after a 1-CTA spin (stand-in for the core: triggers at once, ends after 2 us)
    for R in [int(r) for r in a.rows.split(",") if r]:
        xin = torch.randn(R, OUT_K, device=dev, generator=gen).bfloat16()
        ys = {v: torch.empty((R, CH), device=dev, dtype=torch.bfloat16) for v in names}
        pvs = {v: [torch.empty((R, CH), device=dev, dtype=torch.bfloat16) for _ in range(3)] for v in names}

        def solo(v):
            setv(v)
            for l in range(L):
                spin(2000)
                run_splitk_dense_pub(xin, Wout[l].T, ys[v], True, tac(v), pvs[v])
        gs_ = {v: capture(lambda v=v: solo(v)) for v in names}
        for v in names:
            gs_[v].replay()
        torch.cuda.synchronize()
        for v in names[1:]:
            nd = bits_ne(ys[v], ys[names[0]]) + sum(bits_ne(t1, t0) for t1, t0 in zip(pvs[v], pvs[names[0]]))
            ok_all &= nd == 0 or reorders(v)
            print(f"GDN8_NUM_ROWS rows={R} variant={v} ndiff={nd}", flush=True)
        abba(gs_, f"solo_rows{R}")

    if a.prof:
        from torch.profiler import ProfilerActivity, profile
        odir = os.path.dirname(os.path.abspath(a.out))
        for v in names:
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    graphs[v].replay()
                torch.cuda.synchronize()
            path = os.path.join(odir, f"{os.path.basename(a.out)}.{v}.trace.json")
            prof.export_chrome_trace(path)
            ev = json.load(open(path))["traceEvents"]
            ks = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"), key=lambda e: e["ts"])
            acc, prev_end = {}, None
            for e in ks:
                nm = re.sub(r"\(.*", "", e["name"])
                lab = ("out" if ("SplitK" in nm or "Pub" in nm) else
                       "front" if ("TgvGemm" in nm or "MkGdn" in nm) else
                       "core" if "mkgdn_core" in nm else "spin" if "gdn5_spin" in nm else "other:" + nm[:60])
                s_, en = e["ts"], e["ts"] + e["dur"]
                exp = en - max(prev_end, s_) if prev_end is not None else e["dur"]
                acc.setdefault(lab, {"exp": [], "dur": [], "lead": []})
                acc[lab]["exp"].append(exp)
                acc[lab]["dur"].append(e["dur"])
                acc[lab]["lead"].append(s_ - prev_end if prev_end is not None else 0.0)
                prev_end = en if prev_end is None else max(prev_end, en)
            summary["prof"][v] = {lab: {k: st.median(x) for k, x in d.items()} for lab, d in acc.items()}
            print(f"GDN8_PROF variant={v} " + " ".join(
                f"{lab}: exp {d['exp']:.2f} dur {d['dur']:.2f} lead {d['lead']:+.2f}"
                for lab, d in summary["prof"][v].items()), flush=True)
            with open(path, "rb") as f:
                data = f.read()
            with gzip.open(path + ".gz", "wb") as f:
                f.write(data)
            os.remove(path)
    summary["ok"] = ok_all
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"GDN8_DONE ok={int(ok_all)} out={a.out}", flush=True)
    sys.exit(0 if ok_all else 3)


if __name__ == "__main__":
    main()
