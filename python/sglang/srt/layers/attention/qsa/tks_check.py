"""QSA14 TKS exactness check, for MB_PREFLIGHT 'sglang.srt.layers.attention.qsa.tks_check:run()' (one GPU, ~1 min).

For verify-shaped rows (4 and 8 rows, ib 512, ratio 4, 93k / 200k contexts) plus adversarial rows (short rows with
-1 padding, a padding row loc 0, out-of-range requests, length below the query position, tied scores that take the
fallback, invalid req_to_token entries), checks bitwise:
  1. qsa_topk_fast.launch_ent's block ids == the served launch's (pf off and on);
  2. its token table == pool_decode_e4m3._SplitKKernel._resolve_blocks' rule applied to those ids (torch reference);
  3. the verify split-K outputs with ent == without (pool_decode_e4m3 and the served QKF fold form).
Raises on the first mismatch (ovlpre FAIL); prints one TKS_CHECK line per case."""

import torch

RATIO, IB, W, MAPW, NS, NREQ, HEADS, DIM = 4, 512, 65536, 262400, 1 << 18, 8, 6, 256
POISON = 0x7FFFFFFF


def _ref_ent(topk, mp, reqs, lens, qpos, loc, n_ent):
    rows, ib = topk.shape
    col = torch.arange(n_ent, device=topk.device, dtype=torch.int64)
    out = torch.empty(rows, n_ent, dtype=torch.int32, device=topk.device)
    for r in range(rows):
        req = min(max(int(reqs[r]), 0), mp.shape[0] - 1)
        length, q, active = int(lens[r]), int(qpos[r]), int(loc[r]) != 0
        n_blk = min(length // RATIO, ib) * RATIO
        ts = (q + 1) // RATIO * RATIO
        count = n_blk + max(min(q + 1, length) - ts, 0)
        blk = topk[r, torch.clamp(col // RATIO, max=ib - 1)].long()
        toff = col - n_blk
        tail = ts + toff
        neg = torch.full_like(col, -1)
        pos = torch.where((col < n_blk) & (blk >= 0), blk * RATIO + col % RATIO,
                          torch.where((col >= n_blk) & (toff < RATIO - 1) & (tail < q + 1), tail, neg))
        ok = (pos >= 0) & (pos < length) & (pos < mp.shape[1]) & (col < count) & active
        slot = mp[req, pos.clamp(0, mp.shape[1] - 1)].long()
        ok = ok & (slot >= 0) & (slot < NS)
        out[r] = torch.where(ok, slot, torch.where(col < count, -2, -1)).int()
    return out


def _case(rows, seed, ties, dev):
    g = torch.Generator().manual_seed(seed)
    mp = torch.randint(1, NS, (NREQ, MAPW), generator=g, dtype=torch.int32)
    bad = torch.rand(NREQ, MAPW, generator=g) < 0.01
    mp[bad] = torch.tensor([-1, NS, NS + 7, -5], dtype=torch.int32)[torch.randint(0, 4, (int(bad.sum()),), generator=g)]
    # verify rows: one request, consecutive query positions, length = last position + 1
    spec = []
    for grp in range(rows // 4):
        ctx = (93000, 200000)[grp % 2] + seed % 4
        for i in range(4):
            spec.append((grp, ctx - 4 + i, ctx, 1))
    if rows == 8 and seed % 2:  # adversarial second group
        spec[4:] = [(3, 1000, 1003, 1), (-1, 50000, 50002, 0), (99, 4 * 30000 + 2, 4 * 30000 - 3, 1),
                    (5, 4 * 20000 + 3, 4 * 20000 + 4, 1)]
    reqs = torch.tensor([s[0] for s in spec], dtype=torch.int32)
    qpos = torch.tensor([s[1] for s in spec], dtype=torch.int32)
    lens = torch.tensor([s[2] for s in spec], dtype=torch.int32)
    loc = torch.randint(1, NS, (rows,), generator=g, dtype=torch.int64) * torch.tensor([s[3] for s in spec])
    for r in range(rows):  # the new tokens' slots, as the verify batch maps them
        if 0 <= int(reqs[r]) < NREQ and int(loc[r]) != 0:
            mp[int(reqs[r]), int(qpos[r])] = int(loc[r])
    ends = ((qpos + 1) // RATIO).clamp(max=W).int()
    scores = torch.randn(rows, W, generator=g)
    if ties:
        scores = torch.randint(0, 3, (rows, W), generator=g).float()
    elif rows == 8 and seed % 2:
        scores[7] = torch.randint(0, 2, (W,), generator=g).float()
    t = lambda x: x.to(dev)  # noqa: E731
    return t(mp), t(reqs), t(qpos), t(lens), t(loc), t(ends), t(scores), g


def run(verbose=1):
    from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as tk
    from sglang.srt.layers.attention.qsa import pool_decode_e4m3 as pde
    from sglang.srt.layers.attention.qsa import pool_decode_e4m3_qkf as qkf

    dev = torch.device("cuda")
    g0 = torch.Generator(device=dev).manual_seed(7)
    kc = (torch.randn(NS, 1, DIM, generator=g0, device=dev) * 0.5).to(torch.float8_e4m3fn)
    vc = (torch.randn(NS, 1, DIM, generator=g0, device=dev) * 0.5).to(torch.float8_e4m3fn)
    for rows, seed, ties in ((4, 0, False), (4, 2, True), (8, 1, False), (8, 6, False), (8, 4, True), (8, 5, True)):
        mp, reqs, qpos, lens, loc, ends, scores, g = _case(rows, seed, ties, dev)
        n_ent = pde.ent_width(rows, 1, IB, RATIO)
        ref_ids = torch.full((rows, IB), POISON, dtype=torch.int32, device=dev)
        tk.launch(scores, ends, ref_ids, opt=2)
        for pf in (False, True):
            ids = torch.full((rows, IB), POISON, dtype=torch.int32, device=dev)
            ent = torch.full((rows, n_ent), POISON, dtype=torch.int32, device=dev)
            tk.launch_ent(scores, ends, ids, ent, mp, reqs, lens, qpos, loc, kc, vc, ratio=RATIO, pf=pf, opt=2)
            torch.cuda.synchronize()
            if not torch.equal(ids, ref_ids):
                raise AssertionError("TKS ids differ rows=%d seed=%d pf=%d: %d entries" % (
                    rows, seed, pf, int((ids != ref_ids).sum())))
            want = _ref_ent(ref_ids, mp, reqs, lens, qpos, loc, n_ent)
            if not torch.equal(ent, want):
                bad = (ent != want).nonzero()[:4].tolist()
                raise AssertionError("TKS ent differs rows=%d seed=%d pf=%d: %d entries, first %s" % (
                    rows, seed, pf, int((ent != want).sum()), bad))
        # 3. split-K outputs, block resolve vs ent (q / gate random; the QKF fold also stores the new K/V: idempotent)
        q3 = torch.randn(rows, HEADS, DIM, generator=g).to(torch.bfloat16).to(dev)
        assert pde.supports(q3, kc, rows, RATIO, IB)
        outs = [pde.sparse_decode_e4m3(q3, kc, vc, mp, reqs, ref_ids, lens, qpos, loc, 0.0625, ratio=RATIO,
                                       ent=e) for e in (None, None, ent)]
        qg = torch.randn(rows, HEADS * 2 * DIM, generator=g).to(torch.bfloat16).to(dev)
        kr = torch.randn(rows, DIM, generator=g).to(torch.bfloat16).to(dev)
        vr = torch.randn(rows, DIM, generator=g).to(torch.bfloat16).to(dev)
        wq = (1 + 0.1 * torch.randn(DIM, generator=g)).to(torch.bfloat16).to(dev)
        wk = (1 + 0.1 * torch.randn(DIM, generator=g)).to(torch.bfloat16).to(dev)
        cs = torch.randn(8192, qkf.ROT, generator=g).to(dev)
        pos = (qpos.long() % 8192).contiguous()

        def fold(e):
            qa = qkf.QkfArgs(qg, kr, vr, wq, wk, cs, pos, None, 1e-6, HEADS, 1, kc, vc, loc, None, None, None)
            return qkf.sparse_decode_e4m3_qkf(qa, kc, vc, mp, reqs, ref_ids, lens, qpos, loc, 0.0625, ratio=RATIO,
                                              ent=e)

        outs += [fold(e) for e in (None, None, ent)]
        torch.cuda.synchronize()
        bits = [o.view(torch.int16) for o in outs]
        for name, i in (("splitk", 0), ("qkf", 3)):
            if not torch.equal(bits[i], bits[i + 1]):
                raise AssertionError("TKS %s base not deterministic rows=%d seed=%d" % (name, rows, seed))
            if not torch.equal(bits[i], bits[i + 2]):
                raise AssertionError("TKS %s ent output differs rows=%d seed=%d: %d elements" % (
                    name, rows, seed, int((bits[i] != bits[i + 2]).sum())))
        if verbose:
            print("TKS_CHECK ok rows=%d seed=%d ties=%d n_ent=%d m1=%d m2=%d kk_min=%d" % (
                rows, seed, int(ties), n_ent, int((want == -1).sum()), int((want == -2).sum()),
                int((ref_ids >= 0).sum(1).min())), flush=True)
    return True


def bench(ctx=93000, sites=12, reps=24, rows=4):
    """Rig timing (CUDA graphs, PDL chain as served): per site SBI top-k -> QKF fold split-K -> merge, `sites` layers
    with their own scores and K/V pools, one request at context `ctx`, the pool slots contiguous per layer; L2 flushed
    (256 MB write) before every replay. Arms: R (served: launch + block resolve), T (launch_ent + ent_in), P (T with
    the K/V L2 prefetch). Returns {arm: [us/site per replay]} in R T P P T R order per rep."""
    from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as tk
    from sglang.srt.layers.attention.qsa import pool_decode_e4m3 as pde
    from sglang.srt.layers.attention.qsa import pool_decode_e4m3_qkf as qkf

    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(ctx + sites)
    ns = ctx + 64
    qpos = torch.arange(ctx - rows, ctx, dtype=torch.int32)
    reqs = torch.zeros(rows, dtype=torch.int32)
    lens = torch.full((rows,), ctx, dtype=torch.int32)
    mp = torch.zeros(NREQ, MAPW, dtype=torch.int32)
    mp[0, :ctx] = torch.arange(32, ctx + 32, dtype=torch.int32)
    loc = (qpos.long() + 32)
    ends = ((qpos + 1) // RATIO).int()
    mp, reqs, qpos, lens, loc, ends = (x.to(dev) for x in (mp, reqs, qpos, lens, loc, ends))
    lay = []
    gd = torch.Generator(device=dev).manual_seed(ctx)
    for _ in range(sites):
        kc = (torch.randn(ns, 1, DIM, generator=gd, device=dev) * 0.5).to(torch.float8_e4m3fn)
        vc = (torch.randn(ns, 1, DIM, generator=gd, device=dev) * 0.5).to(torch.float8_e4m3fn)
        sc = torch.randn(rows, W, generator=g).to(dev)
        qa = qkf.QkfArgs(torch.randn(rows, HEADS * 2 * DIM, generator=g).to(torch.bfloat16).to(dev),
                         torch.randn(rows, DIM, generator=g).to(torch.bfloat16).to(dev),
                         torch.randn(rows, DIM, generator=g).to(torch.bfloat16).to(dev),
                         torch.ones(DIM, dtype=torch.bfloat16, device=dev), torch.ones(DIM, dtype=torch.bfloat16, device=dev),
                         torch.randn(8192, qkf.ROT, generator=g).to(dev), (loc % 8192).contiguous(), None, 1e-6,
                         HEADS, 1, kc, vc, loc, None, None, None)
        lay.append((kc, vc, sc, qa))
    n_ent = pde.ent_width(rows, 1, IB, RATIO)

    def site(arm, kc, vc, sc, qa):
        ids = torch.empty(rows, IB, dtype=torch.int32, device=dev)
        if arm == "R":
            tk.launch(sc, ends, ids, opt=2)
            ent = None
        else:
            ent = torch.empty(rows, n_ent, dtype=torch.int32, device=dev)
            tk.launch_ent(sc, ends, ids, ent, mp, reqs, lens, qpos, loc, kc, vc, ratio=RATIO, pf=arm == "P", opt=2)
        return qkf.sparse_decode_e4m3_qkf(qa, kc, vc, mp, reqs, ids, lens, qpos, loc, 0.0625, ratio=RATIO, ent=ent)

    graphs, outs = {}, {}
    s = torch.cuda.Stream()
    for arm in "RTP":
        with torch.cuda.stream(s):
            for _ in range(2):
                outs[arm] = [site(arm, *x) for x in lay]
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s):
            outs[arm] = [site(arm, *x) for x in lay]
        graphs[arm] = gr
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    res = {a: [] for a in "RTP"}
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(reps):
        for arm in "RTPPTR":
            flush.fill_(1)
            ev[0].record()
            graphs[arm].replay()
            ev[1].record()
            torch.cuda.synchronize()
            res[arm].append(ev[0].elapsed_time(ev[1]) * 1000.0 / sites)
    same = all(torch.equal(outs["R"][i].view(torch.int16), outs[a][i].view(torch.int16))
               for a in "TP" for i in range(sites))
    return res, same
