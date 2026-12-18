#!/usr/bin/env python3
"""F3 unit check on one GPU (rig only). Same process, same weights and inputs, SGLANG_K31_GRAPH_SHARED_OUT off vs on
(the module switch is flipped between arms). For each site it captures one CUDA graph per served row count, largest first,
in one shared graph pool (as FullCudaGraphBackend does, 2 eager warm-ups per shape), then replays the graphs in a seeded
random order with fresh inputs and compares every replay's output, read right after the replay, bit for bit with an eager
reference. Sites: the verify LM-head shard through LogitsProcessor._compute_lm_head (torch.matmul, and DV2 VHEAD pins when
they attach on this GPU) and the draft final-site epilogue (draft_site_epilogue). Prints the memory the held outputs take.
A plant (the product over two K halves) must differ from the reference, else the probe is blind."""
import os, random, sys, json
import torch

BS = [8, 16, 24, 32] + list(range(40, 121))
ROWS = [6 * b for b in BS]
MAXR = max(ROWS)
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
from sglang.srt.model_executor import graph_shared_output as gso
from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput
from sglang.srt.layers import logits_processor as lpm
from sglang.srt.speculative import k31ht_draft_ar_site as epi

GraphSharedOutput._process_shared = GraphSharedOutput(device=dev, max_rows=MAXR)
res = {"rows": len(ROWS), "max_rows": MAXR, "vhead_env": os.environ.get("SGLANG_DV2_VHEAD", "0")}
G = 2 ** 30


class Head(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)


lp = lpm.LogitsProcessor.__new__(lpm.LogitsProcessor)
for k, v in dict(use_fp32_lm_head=False, use_fp32_lm_head_output=False, rl_on_policy_target=None).items():
    object.__setattr__(lp, k, v)
g = torch.Generator(device="cpu").manual_seed(5)
W = (torch.randn(40960, 7168, generator=g) * 0.02).to(dev, torch.bfloat16)
head = Head(W)
eps, Q = 1e-6, 6
ew = (1 + 0.1 * torch.randn(7168, generator=g)).to(dev, torch.bfloat16)
ebase = torch.randn(2, 2, 7168, generator=g).to(dev, torch.bfloat16)[1]


def lm(x):
    return lp._compute_lm_head(x, head, None, verify_site=True)


def run_site(name, on, make_inputs, fn, ref_fn, n_replay=400):
    gso._SITE_OUT = on
    torch.cuda.synchronize()
    a0, r0 = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    pool = torch.cuda.graph_pool_handle()
    stat, graphs, outs = {}, {}, {}
    stream = torch.cuda.Stream()
    for r in sorted(ROWS, reverse=True):
        stat[r] = make_inputs(r, 0)
        for _ in range(2):  # eager warm-ups (the first one makes the site buffer, outside the pool)
            o = fn(stat[r]); del o
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, pool=pool, stream=stream):
            outs[r] = fn(stat[r])
        graphs[r] = gr
    torch.cuda.synchronize()
    a1, r1 = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    ptrs = {o[0].data_ptr() if isinstance(o, tuple) else o.data_ptr() for o in outs.values()}
    rng = random.Random(11)
    bad = 0
    for k in range(n_replay):
        r = rng.choice(ROWS)
        fresh = make_inputs(r, 1000 + k)
        for s, f in zip(stat[r], fresh):
            s.copy_(f)
        graphs[r].replay()
        got = outs[r] if isinstance(outs[r], tuple) else (outs[r],)
        got = tuple(t.clone() for t in got) + tuple(t.clone() for t in stat[r][3:4]) if name == "epi" else tuple(t.clone() for t in got)
        ref = ref_fn(fresh)
        if not all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(got, ref)):
            bad += 1
    torch.cuda.synchronize()
    out = {"site": name, "on": int(on), "graphs": len(graphs), "replays": n_replay, "bitwise_bad": bad,
           "held_alloc_gib": round((a1 - a0) / G, 3), "reserved_gib": round((r1 - r0) / G, 3), "distinct_out_ptrs": len(ptrs)}
    del graphs, outs, stat
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    print(json.dumps(out), flush=True)
    return out


def lm_inputs(r, seed):
    gg = torch.Generator(device="cpu").manual_seed(seed * 1000 + r)
    return [torch.randn(r, 7168, generator=gg).to(dev, torch.bfloat16)]


def lm_fn(st):
    return lm(st[0])


def lm_ref(fr):
    return (torch.matmul(fr[0], W.T),)


def epi_inputs(r, seed):
    gg = torch.Generator(device="cpu").manual_seed(seed * 1000 + r + 7)
    y = torch.randn(r, 7168, generator=gg).to(dev, torch.bfloat16)
    coeff = (0.1 * torch.randn(r, 2, 2, 448, generator=gg)).to(dev, torch.bfloat16)
    resid = torch.randn(r, 7168, generator=gg).to(dev, torch.bfloat16)
    return [y, coeff, None, resid]




def epi_fn(st):
    y, coeff, _, resid = st
    out = GraphSharedOutput.site_output("draft_hidden", y.shape[0], y.shape[1], y.dtype)
    return epi.draft_site_epilogue(y, coeff[:, 1], ebase, resid, ew, eps, Q, out=out)


def epi_ref(fr):
    y, coeff, _, resid = fr
    rc = resid.clone()
    o = epi.draft_site_epilogue(y, coeff[:, 1], ebase, rc, ew, eps, Q)
    return (o, rc)


# epilogue: residual is updated in place, so the static residual is reloaded before each replay (copy_ above) and compared after
def epi_inputs_static(r, seed):
    y, coeff, _, resid = epi_inputs(r, seed)
    return [y, coeff, torch.empty(0, device=dev), resid]


# plant check (the probe is not blind): the product over two K halves must differ from torch.matmul at the largest rows
x = lm_inputs(MAXR, 99)[0]
h = 3584
plant = (torch.matmul(x[:, :h], W[:, :h].T).float() + torch.matmul(x[:, h:], W[:, h:].T).float()).to(torch.bfloat16)
res["plant_differs"] = int(not torch.equal(plant.view(torch.int16), torch.matmul(x, W.T).view(torch.int16)))
# direct check of the address change only: matmul into a view of a (MAXR, N) buffer vs a new tensor, every row count, eager
buf = torch.empty(MAXR, 40960, device=dev, dtype=torch.bfloat16)
res["eager_view_vs_new_bad"] = sum(int(not torch.equal(torch.matmul(xx, W.T, out=buf[:r]).view(torch.int16), torch.matmul(xx, W.T).view(torch.int16)))
                                   for r in ROWS for xx in [lm_inputs(r, 7)[0]])
lm(lm_inputs(48, 1)[0])  # eager: VHEAD attaches here when on
p = head.__dict__.get("_dv2_vhead")
res["vhead_engaged_rows"] = sorted(p.plans) if p is not None else []
print(json.dumps(res), flush=True)
out = [run_site("lm_head", False, lm_inputs, lm_fn, lm_ref), run_site("lm_head", True, lm_inputs, lm_fn, lm_ref)]
out += [run_site("epi", False, epi_inputs_static, epi_fn, epi_ref), run_site("epi", True, epi_inputs_static, epi_fn, epi_ref)]
res["arms"] = out
res["verdict"] = "PASS" if res["plant_differs"] and res["eager_view_vs_new_bad"] == 0 and all(o["bitwise_bad"] == 0 for o in out) else "FAIL"
print("F3_UNIT " + json.dumps(res), flush=True)
