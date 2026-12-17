# SPDX-License-Identifier: Apache-2.0
"""GDN3 rung 0 self-test (ovlpre MB_PREFLIGHT 'sglang.kernels.ops.gemm.gdn3_selftest:run(0)', or by hand on one GPU):
compiles the stamped out_proj publish GEMM and the stamped GDN front at the C1 shapes, checks their outputs are
bitwise the unstamped kernels', that every CTA of every launch wrote its stamps, and prints the rig phase medians."""

from __future__ import annotations

import os


def _med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def _phases(rows, names, base_word=3):
    """Median clock deltas (word - word base_word) over CTAs and launches; rows: [launch, cta, 16] int64."""
    out = []
    for w, n in names:
        d = [int((r[w] - r[base_word]) & 0xFFFFFFFF) for launch in rows for r in launch]
        d = [x - (1 << 32) if x >= 1 << 31 else x for x in d]
        out.append(f"{n}={_med(d)}")
    return " ".join(out)


def run(dev: int = 0, launches: int = 4):
    import torch

    from sglang.kernels.ops.gemm import gdn3_stamp as gs
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk import SplitKTactic, run_splitk_dense
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_pub import run_splitk_dense_pub

    torch.cuda.set_device(dev)
    on = gs.ON
    g = torch.Generator(device="cuda").manual_seed(3)
    bf = torch.bfloat16
    rn = lambda shape, s: (torch.randn(shape, device="cuda", generator=g) * s).to(bf)
    try:
        # out_proj: K 1536 -> N 2560, rows 4, SplitKTactic(64, 8, 2, 6) (the served (4, 2560, 1536) tactic).
        a, w = rn((4, 1536), 1.0), rn((2560, 1536), 0.02)
        t = SplitKTactic(64, 8, 2, 6)
        ref = torch.empty((4, 2560), device="cuda", dtype=bf)
        run_splitk_dense(a, w.T, None, ref, True, t)
        gs.ON = True
        out = torch.empty_like(ref)
        peers = [torch.empty_like(ref) for _ in range(3)]
        for _ in range(launches):
            run_splitk_dense_pub(a, w.T, out, True, t, peers)
        torch.cuda.synchronize()
        want = (ref.float() + 0.0).to(bf).view(torch.int16)
        bad = int((out.view(torch.int16) != ref.view(torch.int16)).sum()) + sum(
            int((p.view(torch.int16) != want).sum()) for p in peers)
        rings, ctr = gs._bufs[torch.cuda.current_device()]
        c = ctr[0, :80, :3].cpu()
        ok_ctr = bool((c == launches).all())
        r = rings[0][:launches].cpu().long()
        print(f"GDN3_SELFTEST out_proj bad_bits={bad} ctr_ok={ok_ctr} slots={sorted(set(r[:, :, 15].flatten().tolist()))} "
              f"clk from W: " + _phases(r.tolist(), [(1, "entry"), (4, "Bissued"), (5, "full1"), (6, "fullN"),
                                                      (7, "commit"), (8, "mma_seen"), (9, "tmem"), (10, "red"),
                                                      (11, "out"), (12, "pub")]), flush=True)
        assert bad == 0 and ok_ctr, "GDN3 stamped out_proj differs from the served kernel or missed stamps"

        # front: rows 4, TP4 channels 2560, split-K 2, 10 stages, conv preload (the stk19 C1 form).
        os.environ.update({"SGLANG_Q38_GDN_FRONT_SPLITK": "2", "SGLANG_Q38_GDN_FRONT_SPLITK_MIN_ROWS": "4",
                           "SGLANG_Q38_GDN_FRONT_SPLITK_STAGES": "10", "SGLANG_Q38_GDN_FRONT_CONV_PRE": "1"})
        import sglang.srt.q38.q38_mkgdn_front as front

        x, wp, cw = rn((4, 2560), 1.0), rn((4120, 2560), 0.02), rn((2560, 4), 0.3)
        cs0, ph0 = rn((4, 2560, 3), 1.0), rn((4, 2560, 6), 1.0)
        sidx = torch.tensor([2], device="cuda", dtype=torch.int32)
        iidx = torch.tensor([1], device="cuda", dtype=torch.int32)
        res = []
        for st in (False, True):
            gs.ON = st
            cs, ph = cs0.clone(), ph0.clone()
            win = ph.as_strided((4, 4, 2560, 3), (2560 * 6, 1, 6, 1))
            for _ in range(launches if st else 1):
                cs.copy_(cs0)
                ph.copy_(ph0)
                packed, conv = front.run(x, wp, cw, None, cs, sidx, win, iidx, pad_slot=-1)
            torch.cuda.synchronize()
            res.append([packed, conv, cs, ph])
        bad = sum(int((u.view(torch.int16) != v.view(torch.int16)).sum()) for u, v in zip(*res))
        c = ctr[1, :130, :3].cpu()
        ok_ctr = bool((c == launches).all())
        r = rings[1][:launches].cpu().long()
        print(f"GDN3_SELFTEST front bad_bits={bad} ctr_ok={ok_ctr} clk from W: "
              + _phases(r.tolist(), [(1, "entry"), (4, "Bissued"), (5, "full1"), (6, "fullN"), (7, "commit"),
                                     (8, "mma_seen"), (9, "tmem"), (10, "red"), (11, "out"), (12, "conv")]),
              flush=True)
        assert bad == 0 and ok_ctr, "GDN3 stamped front differs from the served kernel or missed stamps"
        ctr.zero_()
        for ring in rings:
            ring.zero_()
        torch.cuda.synchronize()
    finally:
        gs.ON = on
    return True


def run_b(dev: int = 0):
    """GDN3 R4/R2 preflight ('sglang.kernels.ops.gemm.gdn3_selftest:run_b(0)'): out_proj publish GEMM with the
    cp.async B loader (SGLANG_GDN3_OUT_B=1) and/or static MMA loops (SGLANG_GDN3_MMA_U=1) at rows 4/5/6, and the
    front with FRONT_B / MMA_U at rows 4, bitwise vs the served form (outputs, peers, conv state and window)."""
    import torch

    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk import SplitKTactic
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_pub import run_splitk_dense_pub

    torch.cuda.set_device(dev)
    g = torch.Generator(device="cuda").manual_seed(5)
    bf = torch.bfloat16
    rn = lambda shape, s: (torch.randn(shape, device="cuda", generator=g) * s).to(bf)
    keys = ("SGLANG_GDN3_OUT_B", "SGLANG_GDN3_FRONT_B", "SGLANG_GDN3_MMA_U")
    forms = [("0", "0"), ("1", "0"), ("0", "1"), ("1", "1")]  # (B loader key, MMA_U)
    saved = {k: os.environ.get(k) for k in keys}
    ne = lambda u, v: int((u.view(torch.int16) != v.view(torch.int16)).sum())
    try:
        t = SplitKTactic(64, 8, 2, 6)
        w = rn((2560, 1536), 0.02)
        for rows in (4, 5, 6):
            a = rn((rows, 1536), 1.0)
            res = []
            for v, u in forms:
                os.environ["SGLANG_GDN3_OUT_B"], os.environ["SGLANG_GDN3_MMA_U"] = v, u
                out = torch.full((rows, 2560), 7.0, device="cuda", dtype=bf)
                peers = [torch.full_like(out, 3.0) for _ in range(3)]
                run_splitk_dense_pub(a, w.T, out, True, t, peers)
                torch.cuda.synchronize()
                res.append([out] + peers)
            bad = [sum(ne(u, v) for u, v in zip(res[0], r)) for r in res[1:]]
            print(f"GDN3_SELFTEST_B out_proj rows={rows} bad_bits[OB,MU,OB+MU]={bad}", flush=True)
            assert not any(bad), "GDN3 OUT_B / MMA_U out_proj differs from the served form"

        os.environ.update({"SGLANG_Q38_GDN_FRONT_SPLITK": "2", "SGLANG_Q38_GDN_FRONT_SPLITK_MIN_ROWS": "4",
                           "SGLANG_Q38_GDN_FRONT_SPLITK_STAGES": "10", "SGLANG_Q38_GDN_FRONT_CONV_PRE": "1"})
        import sglang.srt.q38.q38_mkgdn_front as front

        x, wp, cw = rn((4, 2560), 1.0), rn((4120, 2560), 0.02), rn((2560, 4), 0.3)
        cs0, ph0 = rn((4, 2560, 3), 1.0), rn((4, 2560, 6), 1.0)
        sidx = torch.tensor([2], device="cuda", dtype=torch.int32)
        iidx = torch.tensor([1], device="cuda", dtype=torch.int32)
        res = []
        for v, u in forms:
            os.environ["SGLANG_GDN3_FRONT_B"], os.environ["SGLANG_GDN3_MMA_U"] = v, u
            cs, ph = cs0.clone(), ph0.clone()
            win = ph.as_strided((4, 4, 2560, 3), (2560 * 6, 1, 6, 1))
            packed, conv = front.run(x, wp, cw, None, cs, sidx, win, iidx, pad_slot=-1)
            torch.cuda.synchronize()
            res.append([packed, conv, cs, ph])
        bad = [sum(ne(u, v) for u, v in zip(res[0], r)) for r in res[1:]]
        print(f"GDN3_SELFTEST_B front rows=4 bad_bits[FB,MU,FB+MU]={bad}", flush=True)
        assert not any(bad), "GDN3 FRONT_B / MMA_U front differs from the served form"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return True
