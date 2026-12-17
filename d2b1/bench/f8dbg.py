#!/usr/bin/env python3
"""D2B1 Fp8Fc1 layout debug (1 GPU, synthetic tables, no front): K-block partials vs float64 under structured inputs.
  ones   : W = 1, x = 1             -> every partial 128 (garbage reads show up)
  rows   : W[n] = n % 16 + 1, x = 1 -> partial / 128 - 1 = (W row read) % 16
  kblk   : W = 1, x[k] = k/128 % 8 + 1 -> partial / 128 - 1 = (K block read) % 8
  kin    : W[n, k] = 1 iff granule (k % 128) // 16 == n % 8, x[k] = 2^(granule - 3) -> partial / 16 = x of the
           granule the MMA paired with W's (in-block 16 B K permutation; MOEC18)
  rand   : random fp8 W, x; plus FFI0 / FFI1 vs a float64 + torch-quant emulation
usage: f8dbg.py --out RES.json [--cl 2] [--nct 6]"""
import argparse
import json
import math
import types

import torch

H, N1, KB, NL = 2560, 1280, 20, 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cl", type=int, default=2)
    ap.add_argument("--nct", default="6,12")
    a = ap.parse_args()
    from sglang.kernels.ops.moe import q38fce_fp8 as f8m
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(5)
    R, tile = 4, 8
    rn = f8m.Fp8Fc1Runner(dev, R, cl=a.cl)
    res = {"info": rn.info()}
    F8 = torch.float8_e4m3fn
    for nct in [int(v) for v in a.nct.split(",")]:
        cnt = [1 + (y % 4) for y in range(nct)]
        ex = torch.randperm(NL, generator=torch.Generator().manual_seed(nct))[:nct].tolist()
        p2t = torch.zeros(nct * tile + 64, dtype=torch.int32)
        for y in range(nct):
            for k in range(cnt[y]):
                p2t[y * tile + k] = (y + k) % R
        md = types.SimpleNamespace(
            permuted_idx_to_token_idx=p2t.to(dev), cta_idx_xy_to_batch_idx=torch.tensor(ex + [0] * 64, dtype=torch.int32, device=dev),
            cta_idx_xy_to_mn_limit=torch.tensor([y * tile + cnt[y] for y in range(nct)] + [0] * 64, dtype=torch.int32, device=dev),
            num_non_exiting_ctas=torch.tensor([nct], dtype=torch.int32, device=dev),
            total_num_padded_tokens=torch.tensor([nct * tile], dtype=torch.int32, device=dev))
        npd = nct * tile
        f0 = torch.zeros(npd + 64, N1, dtype=torch.uint8, device=dev)
        f1 = torch.zeros(10, npd + 64, dtype=torch.float32, device=dev)
        for test in ("ones", "rows", "kblk", "kin", "rand"):
            w13 = torch.ones(NL, N1, H, dtype=torch.float32, device=dev)
            x = torch.ones(R, H, dtype=torch.float32, device=dev)
            if test == "kin":
                gk = torch.arange(H, device=dev) % 128 // 16
                w13 = (gk.view(1, 1, H) == (torch.arange(N1, device=dev) % 8).view(1, N1, 1)).float().expand(NL, N1, H)
                x = torch.exp2(gk.float() - 3).view(1, H).expand(R, H)
            if test == "rows":
                w13 *= (torch.arange(N1, device=dev) % 16 + 1).float().view(1, N1, 1)
            elif test == "kblk":
                x *= (torch.arange(H, device=dev) // 128 % 8 + 1).float().view(1, H)
            elif test == "rand":
                w13 = torch.randn(NL, N1, H, generator=g, device=dev) * 64
                x = torch.randn(R, H, generator=g, device=dev) * 64
            w13 = w13.to(F8).contiguous()
            xq = x.to(F8).contiguous()
            s13 = (torch.rand(NL, 10, KB, generator=g, device=dev) * 1e-3 + 1e-3) if test == "rand" else \
                torch.ones(NL, 10, KB, device=dev)
            xs = (torch.rand(KB, R, generator=g, device=dev) * 1e-2 + 1e-2) if test == "rand" else torch.ones(KB, R, device=dev)
            dbg = rn.dbg_buffer(10 * nct, dev)
            rn.tmaps.clear()
            rn(w13, s13.contiguous(), xq, xs.contiguous(), md, tile, f0, f1, 0, 0, dbg=dbg)
            torch.cuda.synchronize()
            dv = dbg.view(10 * nct, 128, KB, f8m.NTMAX).double()
            W, X = w13.double(), xq.double()
            bad, tot, rows_bad, kb_bad, samp = 0, 0, [0, 0], [0] * KB, []
            ffi = {"d_bytes": 0, "bytes": 0, "d_scale": 0, "scale_relmax": 0.0}
            for jp in range(10 * nct):
                y, rb = divmod(jp, 10)
                e = ex[y]
                Wb = W[e, rb * 128:(rb + 1) * 128].view(128, KB, 128)
                for k in range(cnt[y]):
                    tok = int(p2t[y * tile + k])
                    ref = (Wb * X[tok].view(1, KB, 128)).sum(-1)
                    got = dv[jp, :, :, k]
                    ok = (got - ref).abs() <= 1e-4 * ref.abs() + 1e-3
                    bad += int((~ok).sum())
                    tot += ok.numel()
                    rows_bad[0] += int((~ok[:64]).sum())
                    rows_bad[1] += int((~ok[64:]).sum())
                    for kb in range(KB):
                        kb_bad[kb] += int((~ok[:, kb]).sum())
                    if test == "kin" and len(samp) < 3:   # paired granule per (row, kb 0): log2(partial / 16) + 3
                        samp.append({"jp": jp, "k": k, "want_g_r0_16": [n % 8 for n in range(16)],
                                     "got_g_r0_16": [round(math.log2(max(v, 1e-30) / 16) + 3, 2) for v in got[:16, 0].tolist()],
                                     "got_g_r64_8": [round(math.log2(max(v, 1e-30) / 16) + 3, 2) for v in got[64:72, 0].tolist()]})
                    if test in ("rows", "kblk", "ones") and len(samp) < 3:
                        samp.append({"jp": jp, "k": k, "got_r0_8": [round(v / 128, 3) for v in got[:8, 0].tolist()],
                                     "got_r64_8": [round(v / 128, 3) for v in got[64:72, 0].tolist()],
                                     "got_kb_row0": [round(v / 128, 3) for v in got[0, :].tolist()],
                                     "ref_kb_row0": [round(v / 128, 3) for v in ref[0, :].tolist()]})
                    if test == "rand":
                        acc = (ref * xs[:, tok].double().view(1, KB) * s13[e, rb].double().view(1, KB)).sum(-1)
                        am = acc.abs().max()
                        s = max(float(am) / 448.0, 1.1754943508222875e-38)
                        p = y * tile + k
                        q = (acc / s).float().to(F8).view(torch.uint8)
                        gb = f0[p, rb * 128:(rb + 1) * 128]
                        ffi["d_bytes"] += int((gb != q).sum())
                        ffi["bytes"] += 128
                        gs = float(f1.view(-1)[rb * npd + p])
                        ffi["scale_relmax"] = max(ffi["scale_relmax"], abs(gs - s) / s)
                        ffi["d_scale"] += int(abs(gs - s) / s > 1e-6)
            rec = dict(bad=bad, tot=tot, rows_bad_lo_hi=rows_bad, kb_bad=kb_bad, samples=samp)
            if test == "rand":
                rec["ffi"] = ffi
            res[f"nct{nct}/{test}"] = rec
            print(f"# nct {nct} {test}: bad {bad}/{tot} rows lo/hi {rows_bad} kb {kb_bad}", flush=True)
            for s_ in samp:
                print("   ", json.dumps(s_), flush=True)
            if test == "rand":
                print("    ffi", json.dumps(ffi), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
