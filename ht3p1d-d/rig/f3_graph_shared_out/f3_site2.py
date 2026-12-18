#!/usr/bin/env python3
"""F3 site-2 unit (rig only): the ARNORM fused draft site (k31ht_draft_arnorm.ArNormPlane.run) on 4 GPUs of one node, one
process a GPU (torch.distributed.run), SGLANG_K31_GRAPH_SHARED_OUT off vs on (the module switch is flipped between arms).
Rows: every whole block of 6 in 296..768 (BAND2 296..768, cap 128 x 6); the shared buffer holds 768 rows, the plane cap is 768.
Per kernel form (lit = GRID2 literal-barrier form at 2 x SMs, what the band runs when GRID2=1; v3 = kVar 11 at grid SMs) and
arm: one CUDA graph a row count, largest first, in one shared pool with 2 eager warm-ups (as FullCudaGraphBackend), the output
taken as in models/dflash.py (GraphSharedOutput.site_output("draft_hidden", ...)); then seeded replays (half of them at
726..768 rows) with fresh inputs, every replay's out and residual read right after it and compared bit for bit with an eager
plane.run on a copy of the same inputs, plus a per-replay checksum compared ON vs OFF. Every rank replays the same sequence."""
import hashlib, json, os, random
import torch
import torch.distributed as dist

rank, lr, W = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
dev = torch.device("cuda", lr)
torch.cuda.set_device(dev)
dist.init_process_group("gloo")
cpu_group = dist.new_group(list(range(W)), backend="gloo")

from sglang.srt.model_executor import graph_shared_output as gso
from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput
from sglang.srt.speculative import k31ht_draft_arnorm as arn

MAXR, H, Q, EPS = 768, 7168, 6, 1e-6
ROWS = [r for r in range(296, MAXR + 1) if r % Q == 0]
TOP = [r for r in ROWS if r >= 726]
N_REPLAY = int(os.environ.get("F3_SITE2_REPLAYS", "600"))
G = 2 ** 30
GraphSharedOutput._process_shared = GraphSharedOutput(device=dev, max_rows=MAXR)
plane = arn.ArNormPlane(cpu_group, dev, int(os.environ["K31HT_DRAFT_ARNORM_CAP"]))
SMS = torch.cuda.get_device_properties(dev).multi_processor_count
GATE, SLEEP, _ = arn.form()
g0 = torch.Generator().manual_seed(5)
BASE = torch.randn(2, 2, H, generator=g0).to(dev, torch.bfloat16)[1]
WEIGHT = (1 + 0.1 * torch.randn(H, generator=g0)).to(dev, torch.bfloat16)
IDX = (torch.arange(MAXR * H, device=dev, dtype=torch.int64) % 65521) + 1


def inputs(r, seed):
    """partial differs a rank (unreduced projection rows); delta and residual are the same on every rank (as served)."""
    g = torch.Generator().manual_seed(seed * 100003 + r)
    gp = torch.Generator().manual_seed(seed * 100003 + r + 7919 * (rank + 1))
    partial = (0.5 * torch.randn(r, H, generator=gp)).to(dev, torch.bfloat16)
    coeff = (0.1 * torch.randn(r, 2, 2, H // 16, generator=g)).to(dev, torch.bfloat16)
    resid = torch.randn(r, H, generator=g).to(dev, torch.bfloat16)
    return [partial, coeff, resid]


def call(form, st, out):
    partial, coeff, resid = st
    r = partial.shape[0]
    if form == "lit":
        cap, lit = arn.grid_plan(r, SMS, plane.world, GATE, SLEEP)
        return plane.run(partial, coeff[:, 1], BASE, resid, WEIGHT, EPS, Q, gate=GATE, sleep=SLEEP, grid_cap=cap, lit=lit, out=out)
    return plane.run(partial, coeff[:, 1], BASE, resid, WEIGHT, EPS, Q, gate=GATE, sleep=SLEEP, grid_cap=SMS, var=11, out=out)


def site_call(form, st):  # the output as models/dflash.py takes it: a view under capture with the switch on, else None
    return call(form, st, GraphSharedOutput.site_output("draft_hidden", st[0].shape[0], H, torch.bfloat16))


def csum(t):
    v = t.reshape(-1).view(torch.int16).to(torch.int64)
    return int((v * IDX[: v.numel()]).sum().item())


def run_arm(form, on):
    gso._SITE_OUT = on
    torch.cuda.synchronize(); dist.barrier(group=cpu_group)
    a0, r0 = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    pool, stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
    stat, graphs, outs = {}, {}, {}
    for r in sorted(ROWS, reverse=True):
        stat[r] = inputs(r, 0)
        for _ in range(2):
            o = site_call(form, stat[r]); del o
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, pool=pool, stream=stream):
            outs[r] = site_call(form, stat[r])
        graphs[r] = gr
    torch.cuda.synchronize(); dist.barrier(group=cpu_group)
    a1, r1 = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    ptrs = {o.data_ptr() for o in outs.values()}
    rng = random.Random(11)
    bad, top_bad, n_top, sums = 0, 0, 0, []
    for k in range(N_REPLAY):
        r = rng.choice(TOP) if rng.random() < 0.5 else rng.choice(ROWS)
        fresh = inputs(r, 1000 + k)
        for s, f in zip(stat[r], fresh):
            s.copy_(f)
        graphs[r].replay()
        got_o, got_r = outs[r].clone(), stat[r][2].clone()
        ref_r = fresh[2].clone()
        ref_o = call(form, [fresh[0], fresh[1], ref_r], None)
        ok = torch.equal(got_o.view(torch.int16), ref_o.view(torch.int16)) and torch.equal(got_r.view(torch.int16), ref_r.view(torch.int16))
        bad += int(not ok)
        if r >= 726:
            n_top += 1
            top_bad += int(not ok)
        sums.append((r, csum(got_o), csum(got_r)))
    torch.cuda.synchronize()
    t = torch.tensor([bad, top_bad], dtype=torch.int64)
    dist.all_reduce(t, group=cpu_group)
    res = {"form": form, "on": int(on), "graphs": len(graphs), "replays": N_REPLAY, "replays_726_768": n_top,
           "bitwise_bad_all_ranks": int(t[0]), "bitwise_bad_726_768_all_ranks": int(t[1]),
           "held_alloc_gib": round((a1 - a0) / G, 4), "reserved_gib": round((r1 - r0) / G, 4), "distinct_out_ptrs": len(ptrs),
           "lit": int(arn.grid_plan(MAXR, SMS, plane.world, GATE, SLEEP)[1]) if form == "lit" else 0}
    del graphs, outs, stat
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    return res, sums


res = {"rank": rank, "world": W, "sms": SMS, "rows": len(ROWS), "rows_lo_hi": [ROWS[0], ROWS[-1]], "top_rows": TOP,
       "max_rows": MAXR, "plane_cap": plane.cap_rows, "gate": int(GATE), "sleep": int(SLEEP)}
# plant: one changed partial element on rank 0 must change every rank's output (the probe is not blind)
st = inputs(MAXR, 99)
o1 = call("lit", [st[0], st[1], st[2].clone()], None).clone()
p = st[0].clone()
if rank == 0:
    p[MAXR - 1, H - 1] += 1.0
o2 = call("lit", [p, st[1], st[2].clone()], None)
res["plant_differs"] = int(not torch.equal(o1.view(torch.int16), o2.view(torch.int16)))
# the address change alone, eager: out= a view of a (768, H) buffer vs a new tensor, every row count
buf = torch.empty(MAXR, H, device=dev, dtype=torch.bfloat16)
ev = 0
for r in ROWS:
    st = inputs(r, 7)
    a = call("lit", [st[0], st[1], st[2].clone()], buf[:r]).clone()
    b = call("lit", [st[0], st[1], st[2].clone()], None)
    ev += int(not torch.equal(a.view(torch.int16), b.view(torch.int16)))
res["eager_view_vs_new_bad"] = ev
arms, ab = [], {}
for form in ("lit", "v3"):
    for on in (False, True):
        a, s = run_arm(form, on)
        arms.append(a)
        ab[(form, on)] = s
res["arms"] = arms
res["on_vs_off_checksum_mismatch"] = {f: sum(int(x != y) for x, y in zip(ab[(f, False)], ab[(f, True)])) for f in ("lit", "v3")}
res["sums_digest"] = {f"{f}-{int(on)}": hashlib.sha256(json.dumps(s).encode()).hexdigest()[:16] for (f, on), s in ab.items()}
t = torch.tensor([res["plant_differs"] == 0, ev] + list(res["on_vs_off_checksum_mismatch"].values()), dtype=torch.int64)
dist.all_reduce(t, group=cpu_group)
res["verdict"] = "PASS" if int(t.sum()) == 0 and all(a["bitwise_bad_all_ranks"] == 0 for a in arms) else "FAIL"
print("F3_SITE2 " + json.dumps(res), flush=True)
dist.barrier(group=cpu_group)
dist.destroy_process_group()
