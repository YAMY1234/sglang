"""Q10B1 kill rig for H1 SDS (1 GPU, gpumicro). Four TP ranks are emulated on one GPU inside ONE launch per draft
point (q10_sds emu=4: rank r = grid axis 2, owns vocabulary columns [r * 62080, (r + 1) * 62080)); the partials go
through one local buffer with relaxed system-scope stores (IO=1; served: multimem, one rank per GPU). sdsrig1 ran
one launch per rank on 4 streams and deadlocked: rank 0's poller spun while rank 1's kernel module loaded (lazy
loading needs a context sync), until the spin-limit trap (q10b1/README.md section 8). Bars:
  (a) argmax rows bit for bit: SDS rs=0 and rs=1/top_k=1 tokens == torch.argmax of the FP32 logits (the served
      _g3_key_ll3 semantics, NaN modes 1 and 2), and == the served kernel itself where a 1-rank multicast exists;
  (b) sampled X ~ stock sample_draft_proposal: chi-square of >= 1e6 SDS draws per arm against softmax(l / T) in
      float64 (stock draws as the control), at T 1.0 / top_k 20 / top_p 0.95; q(X) vs the stock FP32 q;
  (c) SDS sample cost over the top-1 form (rs=0) <= +2 us/step at C1 (3 draft points of rows 1), and rows 4.
usage: python sdsrig.py --out OUT.json [--cap DIR] [--draws 1048576] [--iters 400] [--upto a|b|c] [--served-check 1]
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/bin")
from rigserved import served  # noqa: E402

from sglang.srt.speculative import q10_sds as sds  # noqa: E402
from sglang.srt.speculative import sharded_verify as sv  # noqa: E402
from sglang.srt.speculative.spec_utils import fast_sample, sample_draft_proposal  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--cap", default="")
ap.add_argument("--draws", type=int, default=1 << 20)
ap.add_argument("--iters", type=int, default=400)
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--upto", default="c", choices=("a", "b", "c"))  # run bars a..UPTO (mb.sh SAN=1: --upto a)
ap.add_argument("--served-check", type=int, default=1)
a = ap.parse_args()

dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
W, VS = 4, 62080
V = W * VS
res = {"bars": {}, "notes": []}
t_start = time.time()


def log(*x):
    print(*x, flush=True)


def finish():
    res["pass"] = all(b["pass"] for b in res["bars"].values())
    res["wall_s"] = time.time() - t_start
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    log("SDSRIG", "PASS" if res["pass"] else "FAIL", "bars", "".join(res["bars"]), "wall", round(res["wall_s"], 1),
        "s ->", a.out)
    sys.exit(0 if res["pass"] else 1)


# ---- logits: captured draft logits (q10_sds dump ring, one file per rank) or a synthetic regime suite
def synthetic():
    g = torch.Generator(device="cpu").manual_seed(1217)
    rows = []
    for pmax, sigma in ((0.98, 2.0), (0.85, 2.0), (0.6, 2.5), (0.35, 2.5), (0.15, 3.0), (0.05, 3.5), (0.5, 1.0),
                        (0.9, 4.0)):
        x = torch.randn(V, generator=g) * sigma
        # a few strong alternatives, then lift the top token to the target mass
        alt = torch.randint(0, V, (6,), generator=g)
        x[alt] += torch.linspace(9, 5, 6)
        top = int(torch.randint(0, V, (1,), generator=g))
        lse_rest = torch.logsumexp(torch.cat([x[:top], x[top + 1:]]), 0).item()
        x[top] = lse_rest + math.log(pmax / (1 - pmax))
        rows.append(x)
    return torch.stack(rows).to(torch.bfloat16), "synthetic: 8 rows, p_max 0.98..0.05, N(0, sigma) bulk + 6 strong alternatives"


if a.cap:
    shards = [torch.load(os.path.join(a.cap, f"r{r}.pt"), map_location="cpu") for r in range(W)]
    # align the four rank rings on the probe's call counter (meta[:, 0]); keep calls every rank holds
    common = set(shards[0]["meta"][:, 0].tolist())
    for sh in shards[1:]:
        common &= set(sh["meta"][:, 0].tolist())
    common = sorted(c for c in common if c > 0 or len(common) == 1)
    rings = []
    for sh in shards:
        pos = {c: i for i, c in enumerate(sh["meta"][:, 0].tolist())}
        rings.append(sh["ring"][[pos[c] for c in common]])
    full = torch.cat(rings, dim=-1)[:, :V].contiguous()
    keep = torch.isfinite(full.float()).all(-1)
    full = full[keep]
    src = f"captured: {a.cap} ({full.shape[0]} rows)"
else:
    full, src = synthetic()
res["logits"] = src
log("LOGITS", src, tuple(full.shape), full.dtype)
full = full.to(dev)
NR = full.shape[0]

# ---- the emulated 4-rank exchange: one launch, grid (rows, splits, W). Its only spin is each rank's poller CTA
# waiting for CTAs of the SAME grid, so progress needs just one free CTA slot beside the W pollers. Every CTA is
# 256 threads (<= 255 regs each fits one SM), so W < SM count suffices. No co-residency of separate kernels, lazy
# module loads or stream concurrency is assumed (each of these can break sdsrig1's one-launch-per-rank form).
NSM = torch.cuda.get_device_properties(dev).multi_processor_count
assert W < NSM and sds._WARPS * 32 <= 1024, f"precondition: {W} spinning pollers need fewer than {NSM} SMs"
buf = torch.zeros(sds._SLOTS * W * sds._MAXN * sds._NW, dtype=torch.int64, device=dev)
epochs = torch.zeros(W, dtype=torch.int32, device=dev)
SPL = sv.key_splits(VS)
SHARD = sv.VocabShard(start=0, valid=VS, vocab_size=V)  # rank r adds r * VS in the kernel (emu)
res["form"] = f"emu: {W} ranks = grid axis 2 of one launch per point (IO=1 local relaxed.sys stores), {NSM} SMs"
log("FORM", res["form"])


def shard_of(x, r):
    return x[:, r * VS:(r + 1) * VS]


def outs_for(*shape):
    return (torch.empty(*shape, dtype=torch.int64, device=dev), torch.empty(*shape, dtype=torch.float32, device=dev),
            torch.empty(*shape, dtype=torch.float32, device=dev))


def emu(x, nan_mode, args, out=None, base=(0x1234567, 0x89ABCDE), spl=None):
    """one SDS draft point on 4 emulated ranks in one launch; returns per rank (tokens, qx, logz) (all ranks agree).
    out: (tokens, qx, logz), each [W, rows]."""
    assert x.shape[-1] == W * VS and x.stride(-1) == 1
    tok, qx, lz = sds.launch(x, SHARD, nan_mode, args, rank=0, world=W, mc_addr=buf.data_ptr(), uc_addr=buf.data_ptr(),
                             epoch=epochs, base=base, splits=spl or SPL, io=1, out=out, emu=W)
    return [(tok[r], qx[r], lz[r]) for r in range(W)]


def argmax_ref(x, nan_mode):
    f = x.float()
    if nan_mode == 1:
        f = torch.where(torch.isnan(f), torch.full_like(f, -1e30), f)
    return torch.argmax(f, dim=-1)


def args_for(rows, topk, temps=None, seeds=None, pos=None, step=1):
    t = torch.ones(rows, 1, dtype=torch.float32, device=dev) if temps is None else temps
    return sds.SdsArgs(torch.full((rows,), topk, dtype=torch.int32, device=dev), t, seeds, pos, 1, step)


served("rs0", "SGLANG_Q38_DRAFT_SHARD_TOP1=1 + SGLANG_Q38_G3_LLFUSE=3 (_g3_key_ll3, argmax key + LL max-merge, "
       "rows <= 2) as served by M13 (topx/items/m13.env); rig arm rs0 = SDS with rejection sampling off, the same key")

# ---- (a) argmax rows, bit for bit
a_fail = []
a_n = 0
a_agree = [0, 0]  # all 4 ranks finalize the same (X, q(X), logZ)
g = torch.Generator(device=dev).manual_seed(5)
cases = []
for rows in (1, 2, 3, 4):
    for i in range(0, NR, rows):
        blk = full[i:i + rows]
        if blk.shape[0] == rows:
            cases.append(blk)
for k in range(24):  # ties, -0.0, NaN, fp32 input
    rows = 1 + k % 4
    x = (torch.randn(rows, V, generator=g, device=dev) * 3)
    if k % 6 == 1:
        x[:, 11] = 40.0
        x[:, 2 * VS + 3] = 40.0
    if k % 6 == 2:
        x = -x.abs() - 1
        x[:, VS + 5] = -0.0
        x[:, 9] = 0.0
    if k % 6 == 3:
        x[0, 3 * VS + 1] = float("nan")
        x[-1, 7] = float("nan")
    cases.append(x.to(torch.bfloat16) if k % 2 else x)
stock_greedy = [0, 0]
for x in cases:
    for nan_mode in (1, 2):
        ref = argmax_ref(x, nan_mode)
        for rs_arm in ("rs0", "rs1k1"):
            args = None if rs_arm == "rs0" else args_for(x.shape[0], 1)
            for spl in (SPL, sds._MAXN // x.shape[0]):
                got = emu(x, nan_mode, args, spl=spl)
                torch.cuda.synchronize()
                a_n += 1
                a_agree[1] += 1
                a_agree[0] += int(all(torch.equal(got[r][k], got[0][k]) for r in range(W)
                                      for k in range(1 if args is None else 3)))
                for r in range(W):
                    if not torch.equal(got[r][0], ref):
                        a_fail.append((rs_arm, nan_mode, x.shape[0], spl, r, got[r][0].tolist(), ref.tolist()))
            if rs_arm == "rs1k1" and nan_mode == 1 and not torch.isnan(x.float()).any():
                # stock RS greedy rows: sample_draft_proposal's probs.argmax and probs[X]
                tk1 = torch.ones(x.shape[0], dtype=torch.int32, device=dev)
                sp, sq, si = sample_draft_proposal(x, torch.ones(x.shape[0], 1, device=dev), tk1)
                stock_greedy[1] += 1
                ok = torch.equal(got[0][0], si.view(-1)) and torch.allclose(got[0][1], sq.view(-1), rtol=1e-5, atol=0)
                stock_greedy[0] += int(ok)
                if not ok:
                    a_fail.append(("stock-greedy", x.shape[0], got[0][0].tolist(), si.view(-1).tolist(),
                                   got[0][1].tolist(), sq.view(-1).tolist()))
# the served kernel itself on one rank, if this GPU gives a 1-rank multicast mapping
served_chk = "not run"
try:
    if not a.served_check:
        raise RuntimeError("skipped (--served-check 0)")
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 2000))
    dist.init_process_group("nccl", rank=0, world_size=1, device_id=dev)
    grp = dist.group.WORLD
    sb = symm_mem.empty((sv._LL_SLOTS * 1 * sv._LL_MAX_ROWS * 2,), dtype=torch.int64, device=dev)
    hdl = symm_mem.rendezvous(sb, group=grp)
    if hdl.multicast_ptr == 0:
        served_chk = "no 1-rank multicast mapping on this GPU"
    else:
        sb.zero_()
        ep_ll3 = torch.zeros(1, dtype=torch.int32, device=dev)
        sbuf = symm_mem.empty((sds._SLOTS * 1 * sds._MAXN * sds._NW,), dtype=torch.int64, device=dev)
        shdl = symm_mem.rendezvous(sbuf, group=grp)
        sbuf.zero_()
        ep_sds = torch.zeros(1, dtype=torch.int32, device=dev)
        nbad = ncmp = 0
        for x in cases:
            if x.shape[0] > 2:
                continue
            for r in range(W):
                for nan_mode in (1, 2):
                    lg = shard_of(x, r)
                    shard = sv.VocabShard(start=r * VS, valid=VS, vocab_size=V)
                    tok = torch.empty(x.shape[0], dtype=torch.int64, device=dev)
                    sv._g3_key_ll3_kernel[(x.shape[0], SPL)](
                        lg, lg.stride(0), shard.start, shard.valid, shard.vocab_size, -(-shard.valid // SPL),
                        x.shape[0], hdl.multicast_ptr, hdl.buffer_ptrs[hdl.rank], ep_ll3, tok,
                        KEY_FLOOR=sv._KEY_FLOOR, BLOCK=sv._KEY_BLOCK, NAN_MODE=nan_mode, RANK=0, WORLD=1,
                        MAXR=sv._LL_MAX_ROWS, BLOCK_N=sv._LL_MAX_ROWS, SPIN_LIMIT=sv._LL_SPIN_LIMIT, num_warps=8)
                    t2, _, _ = sds.launch(lg, shard, nan_mode, None, rank=0, world=1, mc_addr=shdl.multicast_ptr,
                                          uc_addr=shdl.buffer_ptrs[shdl.rank], epoch=ep_sds, base=(1, 2),
                                          splits=SPL, io=0)
                    torch.cuda.synchronize()
                    ncmp += 1
                    nbad += int(not torch.equal(tok, t2))
        served_chk = f"served _g3_key_ll3 (1-rank multicast) vs SDS io0 rs0 per shard: {ncmp - nbad}/{ncmp} equal"
        if nbad:
            a_fail.append(("served-ll3", nbad, ncmp))
except Exception as e:  # report, the emulated check above stands
    served_chk = f"not run: {type(e).__name__}: {str(e)[:200]}"
if a_agree[0] != a_agree[1]:
    a_fail.append(("ranks-disagree", a_agree))
res["bars"]["a"] = {"pass": not a_fail, "checks": a_n, "fails": a_fail[:5], "served_kernel": served_chk,
                    "ranks_agree": f"{a_agree[0]}/{a_agree[1]}",
                     "stock_greedy_rows": f"{stock_greedy[0]}/{stock_greedy[1]}"}
log("BAR_A", "PASS" if not a_fail else "FAIL", a_n, "checks; ranks agree", f"{a_agree[0]}/{a_agree[1]};", served_chk,
    "; stock RS greedy rows", f"{stock_greedy[0]}/{stock_greedy[1]}", a_fail[:3])
if a.upto == "a":
    # SAN pass (compute-sanitizer memcheck): also walk the sampled-row forms (b) uses, unseeded and seeded, once
    nsan = 0
    for rows in (1, 2, 4):
        x = (full[:rows] if NR >= rows else full[:1].expand(rows, V)).contiguous()
        for spl in (SPL, sds._MAXN // rows):
            emu(x, 1, args_for(rows, 20), spl=spl)
            sd = torch.arange(rows, dtype=torch.int64, device=dev) + 7
            emu(x, 1, args_for(rows, 20, seeds=sd, pos=sd + 4096, step=2), spl=spl)
            nsan += 2
    torch.cuda.synchronize()
    log("SAN_EXTRA", nsan, "sampled-row launches (rows 1/2/4, unseeded + seeded, both split counts)")
    finish()

# ---- (b) distribution at T 1.0, top_k 20, top_p 0.95 (stock draft ignores top_k > 1 and top_p)
from scipy.stats import chi2 as chi2d  # noqa: E402


def binned_chi2(counts, p, n):
    """chi-square of counts [V] against p [V] (float64), tokens with n p >= 5 binned alone, the rest pooled."""
    order = torch.argsort(p, descending=True)
    ps = p[order]
    cs = counts[order].double()
    big = (ps * n >= 5).sum().item()
    big = max(1, min(big, 4000))
    e = torch.cat([ps[:big] * n, (ps[big:].sum() * n).view(1)])
    o = torch.cat([cs[:big], cs[big:].sum().view(1)])
    m = e > 0
    stat = (((o - e) ** 2) / e.clamp_min(1e-300))[m].sum().item()
    dof = int(m.sum().item()) - 1
    return stat, dof, float(chi2d.sf(stat, dof))


drows = min(NR, 8)
per_row = max(1, a.draws // drows)
temps_b = torch.ones(4, 1, dtype=torch.float32, device=dev)
b_rows = []
qerr_max = 0.0
qerr_stock_max = 0.0
G = 256  # draft points per graph replay
for i in (int(k * NR / drows) for k in range(drows)):  # spread over a captured ring
    x = full[i:i + 1].expand(4, V).contiguous()  # rows 4 of the same logits: 4 draws a point
    y64 = x[0].double() / 1.0
    p64 = torch.softmax(y64, -1)
    q32 = torch.softmax(x[0].float() / 1.0, -1)  # the stock FP32 q (sample_draft_proposal's probs)
    args = args_for(4, 20, temps=temps_b)
    pts = -(-per_row // (4 * G))
    tok_g, qx_g, lz_g = outs_for(G, W, 4)  # point j writes [W, 4]; rank 0's row is read
    emu(x, 1, args)  # compile + warm
    torch.cuda.synchronize()
    gph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gph):
        for j in range(G):
            emu(x, 1, args, out=(tok_g[j], qx_g[j], lz_g[j]))
    blk_tok, blk_qx = [], []
    for c in range(pts):
        gph.replay()
        blk_tok.append(tok_g[:, 0].clone())
        blk_qx.append(qx_g[:, 0].clone())
    torch.cuda.synchronize()
    toks = torch.cat(blk_tok).view(-1)[:per_row]
    qxs = torch.cat(blk_qx).view(-1)[:per_row]
    cnt = torch.bincount(toks, minlength=V)
    st, dof, pv = binned_chi2(cnt, p64, toks.numel())
    kl = (cnt.double() / toks.numel() * (torch.log((cnt.double() / toks.numel()).clamp_min(1e-300)) - torch.log(p64.clamp_min(1e-300)))).sum().item()
    qe = ((qxs.double() - q32[toks].double()).abs() / q32[toks].double()).max().item()
    qerr_max = max(qerr_max, qe)
    # stock control: sample_draft_proposal on the same row (torch exponential RNG), same draw count
    xs = x[:1].float().expand(1024, V).contiguous()
    tks = torch.full((1024,), 20, dtype=torch.int32, device=dev)
    tt = torch.ones(1024, 1, dtype=torch.float32, device=dev)
    scount = torch.zeros(V, dtype=torch.int64, device=dev)
    sdraws = 0
    while sdraws < per_row:
        probs, tp, ti = sample_draft_proposal(xs, tt, tks)
        scount += torch.bincount(ti.view(-1), minlength=V)
        qerr_stock_max = max(qerr_stock_max, ((tp.view(-1).double() - q32[ti.view(-1)].double()).abs()
                                              / q32[ti.view(-1)].double()).max().item())
        sdraws += 1024
    sst, sdof, spv = binned_chi2(scount, p64, sdraws)
    # two-sample: SDS vs stock on the same bins
    both = (cnt + scount)
    order = torch.argsort(both, descending=True)
    nb = int(((both[order]) >= 10).sum().item())
    o1 = torch.cat([cnt[order][:nb], cnt[order][nb:].sum().view(1)]).double()
    o2 = torch.cat([scount[order][:nb], scount[order][nb:].sum().view(1)]).double()
    n1, n2 = o1.sum(), o2.sum()
    e1 = (o1 + o2) * n1 / (n1 + n2)
    e2 = (o1 + o2) * n2 / (n1 + n2)
    mm = (o1 + o2) > 0
    t2 = ((((o1 - e1) ** 2) / e1)[mm].sum() + (((o2 - e2) ** 2) / e2)[mm].sum()).item()
    t2p = float(chi2d.sf(t2, int(mm.sum().item()) - 1))
    row = {"row": i, "pmax": p64.max().item(), "H_nats": -(p64 * torch.log(p64.clamp_min(1e-300))).sum().item(),
           "n": toks.numel(), "sds_chi2": st, "dof": dof, "sds_p": pv, "sds_kl": kl, "stock_p": spv,
           "stock_n": sdraws, "two_sample_p": t2p, "sds_qerr_max": qe}
    b_rows.append(row)
    log("BAR_B_ROW", json.dumps(row))
# rows 1 at the widest split count (the C1 draft point form): 2^18 draws on the first two rows
b1_rows = []
for i in range(min(2, NR)):
    x = full[i:i + 1].contiguous()
    p64 = torch.softmax(x[0].double(), -1)
    args = args_for(1, 20)
    tok_g, qx_g, lz_g = outs_for(G, W, 1)
    emu(x, 1, args, spl=sds._MAXN)
    torch.cuda.synchronize()
    gph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gph):
        for j in range(G):
            emu(x, 1, args, out=(tok_g[j], qx_g[j], lz_g[j]), spl=sds._MAXN)
    blk = []
    for c in range((1 << 18) // G):
        gph.replay()
        blk.append(tok_g[:, 0].clone())
    torch.cuda.synchronize()
    del gph
    toks = torch.cat(blk).view(-1)
    st, dof, pv = binned_chi2(torch.bincount(toks, minlength=V), p64, toks.numel())
    b1_rows.append({"row": i, "splits": sds._MAXN, "n": toks.numel(), "chi2": st, "dof": dof, "p": pv})
    log("BAR_B_ROW1", json.dumps(b1_rows[-1]))
# the greedy semantic in rs mode: top_k 1 rows always propose the argmax
x = full[:4] if NR >= 4 else full[:1].expand(4, V).contiguous()
gk = emu(x, 1, args_for(4, 1))
torch.cuda.synchronize()
greedy_ok = torch.equal(gk[0][0], argmax_ref(x, 1))
# seeded rows: SDS X vs the stock fast_sample seeded draw (same murmur hash; float64 vs FP32 race)
nm = ns = 0
for it in range(512):
    i = it % NR
    x = full[i:i + 1].expand(2, V).contiguous()
    seeds = torch.tensor([1000 + it, 77 + 3 * it], dtype=torch.int64, device=dev)
    pos = torch.tensor([4096 + it, 9000 + it], dtype=torch.int64, device=dev)
    step = 1 + it % 3
    got = emu(x, 1, args_for(2, 20, seeds=seeds, pos=pos, step=step))
    probs = torch.softmax(x.float(), -1)
    _, sidx = fast_sample(probs, 1, sampling_seed=seeds, positions=pos + 1, draft_step=step)
    torch.cuda.synchronize()
    nm += int((got[0][0] == sidx.view(-1)).sum().item())
    ns += 2
nd = sum(r["n"] for r in b_rows)
pooled = sum(r["sds_chi2"] for r in b_rows)
pdof = sum(r["dof"] for r in b_rows)
pooled_p = float(chi2d.sf(pooled, pdof))
b_pass = (nd >= 1_000_000 and all(r["sds_p"] > 1e-3 for r in b_rows) and pooled_p > 0.01 and qerr_max <= 1e-5
          and greedy_ok and all(r["p"] > 1e-3 for r in b1_rows))
res["bars"]["b"] = {"pass": b_pass, "draws": nd, "pooled_p": pooled_p, "min_row_p": min(r["sds_p"] for r in b_rows),
                    "min_stock_row_p": min(r["stock_p"] for r in b_rows),
                    "min_two_sample_p": min(r["two_sample_p"] for r in b_rows), "qx_rel_err_max": qerr_max,
                    "stock_qx_rel_err_max": qerr_stock_max, "greedy_rows_argmax": greedy_ok,
                    "seeded_match": f"{nm}/{ns}", "rows": b_rows, "rows1_wide": b1_rows,
                    "rule": "draws >= 1e6, every row p > 1e-3, pooled p > 0.01, q(X) rel err <= 1e-5 vs stock FP32 q"}
log("BAR_B", "PASS" if b_pass else "FAIL", f"draws {nd} pooled_p {pooled_p:.3f} min_row_p "
    f"{min(r['sds_p'] for r in b_rows):.4f} (stock {min(r['stock_p'] for r in b_rows):.4f}) qerr {qerr_max:.2e} "
    f"(stock {qerr_stock_max:.2e}) greedy {greedy_ok} seeded {nm}/{ns}")
if a.upto == "b":
    finish()

# ---- (c) cost: graph of `iters` draft points per arm, median of reps, ABAB order
def timed(rows, arm, spl):
    x = full[:rows] if NR >= rows else full[:1].expand(rows, V).contiguous()
    if arm == "rs0":
        args = None
    elif arm == "rs1k1":
        args = args_for(rows, 1)
    else:
        args = args_for(rows, 20)
    outs = outs_for(W, rows)
    emu(x, 1, args, out=outs, spl=spl)
    torch.cuda.synchronize()
    gph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gph):
        for _ in range(a.iters):
            emu(x, 1, args, out=outs, spl=spl)
    gph.replay()
    torch.cuda.synchronize()
    return gph


# arms: rs0 at the ll3 split count (the served top-1 proxy), then every arm at each split count rows * s <= 128
tim = {}
for rows in (1, 2, 4):
    cand = sorted({SPL} | {s for s in (32, 64, 128) if rows * s <= sds._MAXN})
    keys = [(arm, spl) for spl in cand for arm in ("rs0", "rs1k1", "smp")]
    gs = {k: timed(rows, *k) for k in keys}
    vals = {k: [] for k in keys}
    for rep in range(a.reps):
        for k in (keys if rep % 2 == 0 else keys[::-1]):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            gs[k].replay()
            e1.record()
            torch.cuda.synchronize()
            vals[k].append(e0.elapsed_time(e1) * 1000.0 / a.iters)
    del gs
    tim[rows] = {f"{arm}@{spl}": float(np.median(v)) for (arm, spl), v in vals.items()}
    tim[rows]["sd"] = {f"{arm}@{spl}": float(np.std(v)) for (arm, spl), v in vals.items()}
    best = min(cand, key=lambda s_: tim[rows][f"smp@{s_}"])
    tim[rows]["best_smp_splits"] = best
    tim[rows]["smp_minus_rs0"] = tim[rows][f"smp@{best}"] - tim[rows][f"rs0@{SPL}"]
    log("BAR_C_ROWS", rows, json.dumps(tim[rows]))


# context only: the stock RS draft math on one GPU over the full vocabulary (no logits all-gather), rows 1 and 4
stock_us = {}
for rows in (1, 4):
    try:
        xs = (full[:rows] if NR >= rows else full[:1].expand(rows, V)).contiguous()
        tt = torch.ones(rows, 1, dtype=torch.float32, device=dev)
        tks = torch.full((rows,), 20, dtype=torch.int32, device=dev)
        sample_draft_proposal(xs, tt, tks)
        torch.cuda.synchronize()
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            for _ in range(a.iters):
                sample_draft_proposal(xs, tt, tks)
        gph.replay()
        vals = []
        for rep in range(a.reps):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            gph.replay()
            e1.record()
            torch.cuda.synchronize()
            vals.append(e0.elapsed_time(e1) * 1000.0 / a.iters)
        stock_us[rows] = float(np.median(vals))
        del gph
    except Exception as e:
        stock_us[rows] = f"{type(e).__name__}: {str(e)[:120]}"
log("STOCK_US", json.dumps(stock_us))
d1 = tim[1]["smp_minus_rs0"]
d4 = tim[4]["smp_minus_rs0"]
c_pass = 3 * d1 <= 2.0 and d4 <= 2.0
res["bars"]["c"] = {"pass": c_pass, "us_per_point": tim, "smp_minus_rs0_rows1_us": d1, "per_step_C1_us": 3 * d1,
                    "smp_minus_rs0_rows4_us": d4, "best_splits": {r: tim[r]["best_smp_splits"] for r in tim},
                    "rule": "3 x (smp at its best split count - rs0 at the ll3 split count) at rows 1 <= 2 us/step, and the same "
                            "difference at rows 4 <= 2 us",
                    "stock_draft_math_us": stock_us,
                    "form": "4 ranks emulated on 1 GPU in one launch per point (emu, IO=1 local relaxed.sys stores); "
                            "served IO=0 multimem, one launch per rank and GPU"}
log("BAR_C", "PASS" if c_pass else "FAIL", f"rows1 smp-rs0 {d1:+.2f} us/point -> {3 * d1:+.2f} us/step; rows4 "
    f"{d4:+.2f} us")
finish()
