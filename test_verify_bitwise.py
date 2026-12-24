"""Bitwise A/B of the QSA fp8 grouped verify across trees (old: request count compile-time;
new: request count a launch argument). Run once per tree on one GB300 GPU, then compare:

  CUDA_VISIBLE_DEVICES=0 SGLANG_CUTE_AOT_CACHE_DIR= PYTHONPATH=<old>/python python3 test_verify_bitwise.py old.pt
  CUDA_VISIBLE_DEVICES=0 SGLANG_CUTE_AOT_CACHE_DIR= PYTHONPATH=<new>/python python3 test_verify_bitwise.py new.pt
  python3 test_verify_bitwise.py --compare old.pt new.pt

Served geometry (pool_union_ws_sm103._trt_verify, the L38 path): 24 q heads over 2 KV heads of
256 per rank (group 12), e4m3 K/V pool viewed [pages, kv_heads, 64, 256] with the served strides,
4 verify rows a request (MTP-3), selections = top-512 blocks of 4 tokens + 3 tail columns
(width 2051), block table 4094 pages a request (262016 tokens / 64), int32 request indices,
no output gate, pdl on, min_groups default (floor 8). Only the public entry
`fp8_sparse_gqa_verify_grouped` is called, with the same arguments in both trees.
"""

import os
import sys

os.environ["SGLANG_CUTE_AOT_CACHE_DIR"] = ""  # in-memory cache: both runs compile fresh

import torch

PAGE = 64
KV_HEADS = 2
Q_HEADS = 24
HEAD_DIM = 256
RPR = 4
BLOCK_TOPK = 512
RATIO = 4
WIDTH = BLOCK_TOPK * RATIO + RATIO - 1  # 2051
BT_WIDTH = -(-262016 // PAGE)  # 4094
POOL_PAGES = 96000  # 64 requests x up to 1500 pages
MAX_CTX = 96000
NUM_REQUESTS = [1, 2, 8, 17, 34, 48, 64]
SUBSET_GROUPS = [8, 13, 21, 40, 57, 63]  # rows < 4 x table rows on the 64-row table


def bits(x):
    """Raw bits of a bf16 tensor: equality with NaN payloads and -0 included."""
    return x.contiguous().view(torch.int16)


def compile_counter():
    import cutlass.cute as cute

    orig = cute.compile
    counts = {}

    class Wrapped:
        def __call__(self, kern, *a, **k):
            name = type(kern).__module__.rsplit(".", 1)[-1] + "." + type(kern).__name__
            counts[name] = counts.get(name, 0) + 1
            return orig(kern, *a, **k)

        def __getitem__(self, item):
            return orig[item]

    cute.compile = Wrapped()
    return counts


def build_pool(device):
    """Served layout: flat [tokens, kv_heads, dim] e4m3, viewed as the TRT kernel's planes."""
    g = torch.Generator(device=device).manual_seed(20261223)
    k_flat = torch.empty((POOL_PAGES * PAGE, KV_HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device)
    v_flat = torch.empty_like(k_flat)
    chunk = 8192 * PAGE
    for t in (k_flat, v_flat):
        for s in range(0, t.shape[0], chunk):
            e = min(t.shape[0], s + chunk)
            t[s:e] = (torch.randn((e - s, KV_HEADS, HEAD_DIM), generator=g, device=device) * 0.5).to(
                torch.float8_e4m3fn
            )
    kc = k_flat.view(POOL_PAGES, PAGE, KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    vc = v_flat.view(POOL_PAGES, PAGE, KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    return kc, vc


def build_inputs(n_req, device):
    """Seeded by n_req: q, block table, expanded selections and request indices of n_req requests."""
    g = torch.Generator(device="cpu").manual_seed(1000 + n_req)
    rows = n_req * RPR
    ctx = torch.randint(1024, MAX_CTX + 1, (n_req,), generator=g)
    perm = torch.randperm(POOL_PAGES, generator=g)
    table = torch.zeros((n_req, BT_WIDTH), dtype=torch.int32)
    sel = torch.full((rows, WIDTH), -1, dtype=torch.int32)
    off = 0
    for r in range(n_req):
        L = int(ctx[r])
        npg = -(-L // PAGE)
        table[r, :npg] = perm[off : off + npg].to(torch.int32)
        off += npg
        nb_req = (L - RPR + 1) // RATIO  # complete blocks visible to every row of the request
        cand = torch.randperm(nb_req, generator=g)[: min(nb_req, 600)]
        for t in range(RPR):
            row = r * RPR + t
            visible = L - (RPR - 1) + t
            pick = cand[torch.randperm(cand.numel(), generator=g)[: min(cand.numel(), BLOCK_TOPK)]]
            nsel = pick.numel()
            toks = (pick[:, None] * RATIO + torch.arange(RATIO)[None, :]).reshape(-1)
            sel[row, : nsel * RATIO] = toks.to(torch.int32)
            tail0 = (visible // RATIO) * RATIO
            for j in range(RATIO - 1):
                if tail0 + j < visible:
                    sel[row, BLOCK_TOPK * RATIO + j] = tail0 + j
    gq = torch.Generator(device=device).manual_seed(5000 + n_req)
    q = torch.randn((rows, Q_HEADS, HEAD_DIM), generator=gq, device=device).to(torch.bfloat16)
    ridx = torch.arange(n_req, dtype=torch.int32, device=device).repeat_interleave(RPR)
    return q, table.to(device), sel.to(device).contiguous(), ridx


def run(out_path):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    counts = compile_counter()
    from sglang.kernels.ops.trtllm_cute import qsa_paged_sparse_gqa_fp8_verify as mod

    kc, vc = build_pool(device)
    scale = HEAD_DIM**-0.5
    res, log = {}, []

    def call(tag, q, table, sel, ridx):
        before = dict(counts)
        out = mod.fp8_sparse_gqa_verify_grouped(q, kc, vc, table, sel, ridx, PAGE, scale, RPR)
        torch.cuda.synchronize()
        delta = {k: v - before.get(k, 0) for k, v in counts.items() if v != before.get(k, 0)}
        plan = mod.plan_launch(-(-q.shape[0] // RPR), KV_HEADS, WIDTH, mod._num_sms(0))
        grouped = mod.takes_grouped(q, kc, table, sel, PAGE, RPR)
        nan, nz = int(out.isnan().sum()), float((out != 0).float().mean())
        line = (
            f"{tag}: rows={q.shape[0]} table_rows={table.shape[0]} plan={plan} "
            f"takes_grouped={grouped} nan={nan} nonzero={nz:.3f} compiles+={delta}"
        )
        print(line, flush=True)
        log.append(line)
        res[tag] = out.cpu()

    inputs = {}
    for n in NUM_REQUESTS:
        inputs[n] = build_inputs(n, device)
        q, table, sel, ridx = inputs[n]
        mod.qsa_paged_sparse_gqa_fp8_verify.is_valid(q, kc, vc, table, sel, ridx, PAGE, scale, RPR)
        call(f"bs{n}", *inputs[n])
    after_first = dict(counts)
    # Graph replay order / eager steps: every bs again (descending), then fewer rows than the
    # 64-row table (an eager mixed step). Both trees should compile nothing here.
    for n in reversed(NUM_REQUESTS):
        call(f"bs{n}_again", *inputs[n])
        if not torch.equal(bits(res[f"bs{n}"]), bits(res[f"bs{n}_again"])):
            log.append(f"WARNING bs{n}: second call differs from the first (not deterministic)")
            print(log[-1], flush=True)
    q64, t64, s64, _ = inputs[64]
    for gs in SUBSET_GROUPS:
        rows = gs * RPR
        ridx = torch.arange(gs, dtype=torch.int32, device=device).repeat_interleave(RPR)
        call(f"bs64_g{gs}", q64[:rows].contiguous(), t64, s64[:rows].contiguous(), ridx)
    late = {k: v - after_first.get(k, 0) for k, v in counts.items() if v != after_first.get(k, 0)}
    summary = f"compiles total={counts} after_first_pass={late} _COMPILED_keys={len(mod._COMPILED.cache)}"
    print(summary, flush=True)
    res["_log"] = log + [summary]
    torch.save(res, out_path)
    print(f"saved {len(res) - 1} outputs to {out_path}")


def compare(a_path, b_path):
    a, b = torch.load(a_path), torch.load(b_path)
    for name, src in (("A", a), ("B", b)):
        print(f"--- {name} ({a_path if name == 'A' else b_path})")
        for line in src["_log"]:
            print("  " + line)
    keys = sorted(k for k in a if not k.startswith("_"))
    assert keys == sorted(k for k in b if not k.startswith("_")), "different output sets"
    bad = [k for k in keys if a[k].shape != b[k].shape or not torch.equal(bits(a[k]), bits(b[k]))]
    for k in bad:
        if a[k].shape != b[k].shape:
            print(f"MISMATCH {k}: shapes {tuple(a[k].shape)} vs {tuple(b[k].shape)}")
            continue
        d = (a[k].float() - b[k].float()).abs()
        print(f"MISMATCH {k}: max |diff| {d.max().item():.3e}, {int((d != 0).sum())} elements")
    print(f"{len(keys) - len(bad)}/{len(keys)} outputs bitwise equal")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    run(sys.argv[1])
