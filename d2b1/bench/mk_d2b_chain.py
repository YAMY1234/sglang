#!/usr/bin/env python3
"""Build d2b_chain.py (D2B1 rig) from mtpeng1/bench/me1_chain.py by exact-anchor patches (each anchor must occur once)."""
import hashlib
import os

L = "/home/yangminl/Documents/Projects/current/q38fn-rubin-solis"
src = open(f"{L}/mtpeng1/bench/me1_chain.py").read()
md5 = hashlib.md5(src.encode()).hexdigest()[:8]
P = []


def patch(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:120])
    src = src.replace(old, new)
    P.append(old[:60])


patch('"""MTPENG1 rig (copy of', f'''"""D2B1 rig (copy of mtpeng1/bench/me1_chain.py 12-17 10:5x md5 {md5}): + arm family `d8e` = d8f with the D2b
rung-1 FP8 FC1 job (sglang.kernels.ops.moe.q38fce_fp8.Fp8Fc1, overlay) between the DA preparation and the DA body;
in the graph the stock FC1 cubin (bmm_E4m3*) node is dropped and Fp8Fc1 feeds its successors (activationDeepSeek),
FFI[0] / FFI[1] poisoned after instantiate. Eager runs Fp8Fc1 then the stock FC1 (which overwrites FFI[0..1]), so
graph == eager and eq_first_arm vs d8f.p are bitwise checks of Fp8Fc1 vs the stock FC1. d8e_check: FFI[0] bytes /
FFI[1] bits vs the stock FC1 on captured and random routing (all 48 runtime rounding forms pv x qv; the best form is
used for the graphs), Fp8Fc1's K-block partials vs a float64 reference. --d8-default 1: the DA at tactic [-1, -1]
(in-server rows-1 form since sglang 8006cc12). Readout line RUNG: front end -> FC1 end, DA vs Fp8Fc1.
MTPENG1 rig (copy of''')
patch('    ap.add_argument("--stamp-reps", type=int, default=3)\n',
      '    ap.add_argument("--stamp-reps", type=int, default=3)\n'
      '    ap.add_argument("--d8-default", type=int, default=0, help="DA body at tactic [-1, -1] (in-server rows 1)")\n'
      '    ap.add_argument("--f8e-cl", type=int, default=2, help="Fp8Fc1 cluster size (2: 64-row jobs, 4: 32-row)")\n'
      '    ap.add_argument("--f8e-fit", type=int, default=1, help="d8e_check fits pv x qv (0: pv 0 qv 0 only)")\n')
patch('    if any(n.split(".")[0] in ("d8", "d8f") for n in a.arms.split(",")):',
      '    if any(n.split(".")[0] in ("d8", "d8f", "d8e") for n in a.arms.split(",")):')
patch('''        tac = f8["tactic"]
        tac = [-1, -1] if isinstance(tac, int) else [int(v) for v in tac]
        tile = tac[0] if min(tac) >= 0 else 8
        tab, tids, tw, stage, md, e2p = front_tables(st, tile)''',
      '''        tac = f8["tactic"]
        tac = [-1, -1] if isinstance(tac, int) or a.d8_default else [int(v) for v in tac]
        tile = tac[0] if min(tac) >= 0 else 8
        tab, tids, tw, stage, md, e2p = front_tables(st, tile)''')
patch('''        ws = f8["runner"].forward(flat, tactic=tac, do_preparation=True, da_routing_metadata=mdl, **kw)
        r8 = f8["runner"].forward(flat, tactic=tac, da_routing_metadata=mdl, da_body_workspace=ws, **kw)''',
      '''        ws = f8["runner"].forward(flat, tactic=tac, do_preparation=True, da_routing_metadata=mdl, **kw)
        if f8e:   # D2B1: Fp8Fc1 writes FFI[0] / FFI[1] (eager: the stock FC1 in the body overwrites them)
            as_t = lambda v: v if isinstance(v, torch.Tensor) else torch.from_dlpack(v)  # noqa: E731
            f0, f1 = as_t(ws[0]), as_t(ws[1])
            F8E["r"](w8["w13"], w8["s13"], a_q, a_sf.t(), md, tile, f0, f1, PVQV["pv"], PVQV["qv"])
            WSL.append((f0.view(torch.uint8), f1.view(torch.uint8)))
            if hook is not None:
                hook(md, tile, f0, f1)
        r8 = f8["runner"].forward(flat, tactic=tac, da_routing_metadata=mdl, da_body_workspace=ws, **kw)''')
patch('    def routed8(st, w8, a_q, a_sf, fin=True):',
      '    def routed8(st, w8, a_q, a_sf, fin=True, f8e=False, hook=None):')
# layer(): d8e = d8f with Fp8Fc1
patch('''            y = routed8(st, w8, *A8, fin=True)[0]   # DA body finalizes in-kernel (DeepSeek FP8 DA needs it)''',
      '''            y = routed8(st, w8, *A8, fin=True, f8e=flags[0] == "d8e")[0]   # DA body finalizes in-kernel''')
patch('''        if flags[0] == "d8f":   # MTPENG1 D2a: served front -> FP8 DA body (FP8 x static, outside the chain)''',
      '''        if flags[0] in ("d8f", "d8e"):   # MTPENG1 D2a: served front -> FP8 DA body (FP8 x static); D2B1 d8e''')
patch('''    A8 = PTGQ(x0, 128, column_major_scales=True) if any(n.split(".")[0] == "d8f" for n in a.arms.split(",")) \\''',
      '''    A8 = PTGQ(x0, 128, column_major_scales=True) if any(n.split(".")[0] in ("d8f", "d8e") for n in a.arms.split(",")) \\''')
# Fp8Fc1 runner + check (defined after A8 / mkstate)
patch('''    def isl_checks(fam, key=()):''', '''    F8E, PVQV = {}, {"pv": 0, "qv": 0}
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

    def isl_checks(fam, key=()):''')
# drop the stock FC1 cubin for d8e graphs
patch('''    def layer(flags, q, li, xprev):''', '''    def drop_e4m3(gph):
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

    def layer(flags, q, li, xprev):''')
patch('''            surg = "n1" in flags or any(f in D1V for f in flags)''',
      '''            surg = "n1" in flags or any(f in D1V for f in flags) or flags[0] == "d8e"''')
patch('''                nd, dn, cnt = drop_fc1(gph)''', '''                nd, dn, cnt = (drop_e4m3 if flags[0] == "d8e" else drop_fc1)(gph)''')
patch('''                for hq_, hsf_ in WSL:   # poison: the graph's FC2 must read only what D1 wrote''',
      '''                assert flags[0] != "d8e" or (nd == LAYERS and len(WSL) == LAYERS), (nd, len(WSL))
                for hq_, hsf_ in WSL:   # poison: the graph's FC2 must read only what D1 wrote''')
# run the check before the captures; d8f check stays
patch('''    if any(f[0] == "d8f" for f in arms):   # MTPENG1 D2a: FP8 DA body behind the served front (check, eager)''',
      '''    if any(f[0] == "d8e" for f in arms):   # D2B1: Fp8Fc1 vs the stock FC1 (eager; fits the rounding form)
        set_flags(next(f for f in arms if f[0] == "d8e"))
        fp8_runner(W8[0], *A8)
        try:
            res["checks"]["d8e"] = d8e_check()
        except Exception as ex:  # noqa: BLE001
            import traceback
            res["checks"]["d8e"] = {"error": repr(ex)[:400], "tb": traceback.format_exc()[-2000:]}
            print("# d8e_check ERROR", json.dumps(res["checks"]["d8e"]), flush=True)
    if any(f[0] == "d8f" for f in arms):   # MTPENG1 D2a: FP8 DA body behind the served front (check, eager)''')
# profile label + readout
patch('''                if "Fc1Drop" in n:
                    return "D1"''', '''                if "Fc1Drop" in n:
                    return "D1"
                if "Fp8Fc1" in n:
                    return "F8E"''')
patch('''        res["profile"] = prof_res
    json.dump(res, open(a.out, "w"), indent=1)''', '''        res["profile"] = prof_res
        rung = {}
        for k_, tl in prof_res.items():
            fe = tl.get("FRONT", {}).get("en")
            c1 = tl.get("F8E", tl.get("FC1", {})).get("en")
            if fe is not None and c1 is not None:
                rung[k_] = round(c1 - fe, 3)
        res["rung"] = rung
        print("RUNG front end -> FC1 end (us; F8E for d8e arms):", json.dumps(rung), "kill bar: DA - 2.5 (rows 1) / "
              "- 3.0 (rows 4) us; spec DA 6.56 / 7.07", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)''')
# RIG_SERVED line once, before results
patch('''    res = {"meta": {"arms": a.arms, "rows": R, "host": os.uname().nodename, "warps": a.warps}, "checks": {}}''',
      '''    res = {"meta": {"arms": a.arms, "rows": R, "host": os.uname().nodename, "warps": a.warps}, "checks": {}}
    sys.path.insert(0, Y + "/bin")
    from rigserved import served
    served("d8f.p", "D2a DA body (FlashInfer DeepSeek FP8 bmm_E4m3 FC1 + activationDeepSeek + bmm_Bfloat16 FC2) behind "
           "MoeDecodeFront, D2b's OFF arm D2a form (ii) per mtpeng3/README s7 (sglang q38fn-rubin-mtpeng2 8006cc12)")''')
patch("""    # ---- island stamps: one replay of the stamped build's graph per forward, per layer per CTA (ns vs median wait)""",
      """    # ---- D2B1 Fp8Fc1 phase stamps (eager, stamped build; us after the median griddepcontrol.wait return)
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

    # ---- island stamps: one replay of the stamped build's graph per forward, per layer per CTA (ns vs median wait)""")
patch('    ap.add_argument("--f8e-fit", type=int, default=1, help="d8e_check fits pv x qv (0: pv 0 qv 0 only)")\n',
      '    ap.add_argument("--f8e-fit", type=int, default=1, help="d8e_check fits pv x qv (0: pv 0 qv 0 only)")\n'
      '    ap.add_argument("--f8e-ts", type=int, default=1, help="eager stamped Fp8Fc1 phase readout after timing")\n')
out = f"{L}/d2b1/bench/d2b_chain.py"
open(out, "w").write(src)
print("wrote", out, len(P), "patches, base md5", md5)
