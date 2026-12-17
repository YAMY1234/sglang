"""TSEL4 k1rig (1 GPU, M12 image, no overlay): D1 re-aim item 3 (K1 slim), Triton stage.
The other 3 ranks are simulated as in samp1/bench/s1rig.py (their epoch-tagged words written into this rank's slot).
Arms (all launch one CTA, num_warps 4, MERGE as served):
  S    served R._s1_k1_kernel (BR 8: rows 4-7 of the [8, 128] tile are FLOOR padding)
  V8   this file's copy of K1, BR 8 (control: must equal S in bits and time)
  B4   BR 4 (the tile holds only the 4 verify rows)
  NG   BR 4 + keys stay in registers (no gk store / CTA barrier / gk reload; gk is read by no one but FOLD_CHECK);
       its math tile gets another layout (lane l holds columns l + 32 j): another sum / cumsum tree, measurement only
  NGL  NG + a never-reading anchor load that keeps the served math layout ([1,2] x [1,32] x [2,2]; CPU compile 12-17)
  NGLA NGL + the accept takes target from registers (no target reload; drafts loaded before the poll)
  P1   S's tile, stops after the poll + state store (breakdown)
  P2   S's tile, stops after target + seed (no chain accept; breakdown)
Part a: bitwise of V8/B4/NG/NGA vs S (target, predict, accept_index, num, seed, state step) at W 4 and 3, 8 logit
kinds x 11 sampling configs (T 0 / 0.2-1.3, top-k 1-20, top-p 0.3-1) x REPS, chains and one tree per combo.
Part l: reduce / scan operand layouts and PTX op counts of every arm vs S.
Part t: in-graph time per K1 launch: N x (fake_peers + K1) minus N x fake_peers, arms interleaved ABBA.
Usage: python3 k1rig.py OUT.json [parts: alt]"""
import json
import os
import re
import statistics
import sys

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

sys.path.insert(0, "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/bin")
from rigserved import served  # noqa: E402

from sglang.kernels.ops.speculative.eagle import _chain_is_canonical, _chain_linear, _chain_walk
from sglang.srt.speculative import sharded_topk_race as R
from sglang.srt.speculative.sharded_topk_race import _key_val, _s1_merge

out_path = sys.argv[1]
parts = sys.argv[2] if len(sys.argv) > 2 else "alt"
dev = torch.device("cuda", 0)
torch.manual_seed(7)
res = {"gpu": torch.cuda.get_device_name(0), "triton": triton.__version__}
NR, S, KP = 4, 62080, R.KP
served("S", "SAMP1 K1 _s1_k1_kernel (MERGE, BR 8, num_warps 4, FOLD off) launched by race_target_tokens_s1, as served "
       "by M14 (topx/items/m14.env: SGLANG_SAMP1_FUSE=2 SGLANG_TAIL1_TOP20=1); rig: other ranks' words from fake peers")


class FakeGather:
    """KeyGather stand-in: this rank's slot buffer + dummy peers (s1rig)."""

    def __init__(self, max_rows=64):
        self.nranks, self.rank = NR, 0
        self.words = 2 * KP * triton.next_power_of_2(max_rows)
        self.buf = torch.zeros(2 * NR * self.words, dtype=torch.int64, device=dev)
        self.dummy = [torch.zeros_like(self.buf) for _ in range(NR - 1)]
        self.peers = torch.tensor([self.buf.data_ptr()] + [d.data_ptr() for d in self.dummy], dtype=torch.int64,
                                  device=dev)
        self.state = torch.ones(1, dtype=torch.int32, device=dev)


@triton.jit
def _fake_peers_kernel(keys_ptr, buf_ptr, state_ptr, M, WORDS: tl.constexpr, NRANKS: tl.constexpr,
                       BLOCK: tl.constexpr, FIRST: tl.constexpr = 1):
    # ranks FIRST..NRANKS-1 words (keys [NRANKS-FIRST, M]) into this rank's slot, tagged with the current epoch
    epoch = tl.load(state_ptr, volatile=True)
    slot = (epoch & 1).to(tl.int64) * (NRANKS * WORDS)
    tag = epoch.to(tl.uint32, bitcast=True).to(tl.uint64) << 32
    m = tl.arange(0, BLOCK)
    ok = m < M
    for r in tl.static_range(FIRST, NRANKS):
        src = (m // 32) * 32 + 31 - (m % 32) if r % 2 == 0 else m  # even ranks push their run reversed
        k = tl.load(keys_ptr + (r - FIRST) * M + src, mask=ok, other=0)
        lo = (tag | (k & 0xFFFFFFFF).to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True)
        hi = (tag | ((k >> 32) & 0xFFFFFFFF).to(tl.uint64, bitcast=True)).to(tl.int64, bitcast=True)
        tl.store(buf_ptr + slot + r * WORDS + 2 * m, lo, mask=ok)
        tl.store(buf_ptr + slot + r * WORDS + 2 * m + 1, hi, mask=ok)


def fake_peers(pk, others):
    M = others.shape[1]
    _fake_peers_kernel[(1,)](others, pk.buf, pk.state, M, WORDS=pk.words, NRANKS=NR,
                             BLOCK=triton.next_power_of_2(M), num_warps=4, FIRST=NR - others.shape[0])


def logits_of(kind, rows):
    x = torch.randn(NR, rows, S, device=dev) * 3
    if kind == "lowhot":
        x[0, :, :8192] += torch.linspace(6, 0, 8192, device=dev)
    elif kind == "dense":
        x[1, :, 5000:5300] += 8
    elif kind == "cluster":
        x[2, :, 1000:1200] += 6
    elif kind == "flat":
        x = torch.randn(NR, rows, S, device=dev) * 0.5
        x[:, :, 100:110] = 9.0 + torch.randn(NR, rows, 10, device=dev) * 1e-3
    elif kind == "ties_top":
        x[:, :, ::997] = 9.0
    elif kind == "neginf":
        x[3, :, :] = float("-inf")
        x[3, :, 7:12] = 2.0
    elif kind == "onehot":
        x[1, :, 33] = 40.0
    return x.to(torch.bfloat16)


def chain_inputs(rows, tree=False):
    ri = torch.arange(rows, dtype=torch.int64, device=dev)
    rnt = torch.where(ri < rows - 1, ri + 1, -1)
    rns = torch.full_like(ri, -1)
    if tree:
        # node 0 -> 1, sibling 2; node 1 -> 3 only when node 3 exists (RIGFIX1: at rows 3 the walk read past ri/rns)
        nt = [1, 3 if rows > 3 else -1, -1] + [i + 1 if i + 1 < rows else -1 for i in range(3, rows)]
        rnt = torch.tensor(nt[:rows], dtype=torch.int64, device=dev)
        rns[1] = 2
    return ri, rnt, rns


@triton.jit
def _k1v(gk_ptr, state_ptr, pv_ptr, rank, M, rows, temp_ptr, topk_ptr, topp_ptr, seed_ptr, target_ptr,
         predict, accept_index, num_correct_drafts, candidates, retrieve_index, retrieve_next_token,
         retrieve_next_sibling,
         NRANKS: tl.constexpr, WORDS: tl.constexpr, BLOCK_M: tl.constexpr, NK: tl.constexpr, K: tl.constexpr,
         W: tl.constexpr, WB: tl.constexpr, BR: tl.constexpr, FLOOR: tl.constexpr, NOGK: tl.constexpr,
         ACCREG: tl.constexpr, STOP: tl.constexpr):
    # _s1_k1_kernel (FOLD off, MERGE on) with _final_kernel's SINGLE body inlined, every float op as served
    acols = tl.arange(0, WB)
    abase = tl.program_id(0).to(tl.int64) * W
    canon = _chain_is_canonical(retrieve_index, retrieve_next_token, retrieve_next_sibling, abase, acols, W)
    if ACCREG:
        drf = tl.load(candidates + abase + acols + 1, mask=acols < W - 1, other=0)
    pv = tl.load(pv_ptr + tl.arange(0, NRANKS))
    epoch = tl.load(state_ptr, volatile=True)
    slot = (epoch & 1).to(tl.int64) * (NRANKS * WORDS)
    want = epoch
    words = tl.arange(0, BLOCK_M)
    ok = words < M
    lo_mask = tl.full([BLOCK_M], 0xFFFFFFFF, tl.int64)
    ar = tl.arange(0, NRANKS)
    mine = tl.sum(tl.where(ar == rank, pv, 0)).to(tl.uint64).to(tl.pointer_type(tl.int64))
    offs = slot + ar[:, None] * WORDS + 2 * words[None, :]
    mask = (ar[:, None] < NRANKS) & ok[None, :]
    g_lo = tl.load(mine + offs, mask=mask, other=0, volatile=True)
    g_hi = tl.load(mine + offs + 1, mask=mask, other=0, volatile=True)
    stale = ((g_lo >> 32).to(tl.int32) != want) | ((g_hi >> 32).to(tl.int32) != want)
    waiting = tl.sum((stale & mask).to(tl.int32))
    it = waiting * 0
    while (waiting > 0) & (it < 4194304):  # bounded (rig rule); a stale run shows up as a bitwise mismatch
        it += 1
        g_lo = tl.load(mine + offs, mask=mask, other=0, volatile=True)
        g_hi = tl.load(mine + offs + 1, mask=mask, other=0, volatile=True)
        stale = ((g_lo >> 32).to(tl.int32) != want) | ((g_hi >> 32).to(tl.int32) != want)
        waiting = tl.sum((stale & mask).to(tl.int32))
    keys = ((g_hi & lo_mask[None, :]) << 32) | (g_lo & lo_mask[None, :])
    if not NOGK:
        rw = words // 32
        kw = words % 32
        tl.store(gk_ptr + rw[None, :] * (NRANKS * 32) + ar[:, None] * 32 + kw[None, :], keys, mask=mask)
    nxt = epoch + 1
    nxt = tl.where(nxt == 0, 2, nxt)
    tl.store(state_ptr, nxt)
    if STOP != 1:
        if NOGK:
            # [rank, row * 32 + k] -> [row, rank * 32 + k]: the gathered layout, without the gk round trip
            k3 = tl.permute(tl.reshape(keys, [NRANKS, BLOCK_M // 32, 32]), (1, 0, 2))
            kk = tl.reshape(k3, [BLOCK_M // 32, NRANKS * 32])
            seed = tl.load(seed_ptr)
            pos = tl.arange(0, NK)
            r = tl.program_id(0) * BR + tl.arange(0, BR)
            rm = r < rows
            if NOGK == 2:
                # a load that never reads (rows >= 1) anchors the served [1, 2] x [2, 2] layout on the math tile
                anchor = tl.load(gk_ptr + r[:, None] * NK + pos[None, :], mask=rm[:, None] & (rows < 0), other=FLOOR)
                kk = tl.where(rm[:, None], kk, anchor)
            else:
                kk = tl.where(rm[:, None], kk, FLOOR)
        else:
            tl.debug_barrier()
            seed = tl.load(seed_ptr)
            pos = tl.arange(0, NK)
            r = tl.program_id(0) * BR + tl.arange(0, BR)
            rm = r < rows
            kk = tl.load(gk_ptr + r[:, None] * NK + pos[None, :], mask=rm[:, None], other=FLOOR)
        ks = _s1_merge(kk, BR, NK, 5)
        v = _key_val(ks)
        tid = 4294967295 - (ks & 4294967295)
        t = tl.load(temp_ptr + r // W, mask=rm, other=1.0)
        tk = tl.minimum(tl.load(topk_ptr + r // W, mask=rm, other=K), K)
        tp = tl.load(topp_ptr + r // W, mask=rm, other=1.0)
        valid = pos[None, :] < tk[:, None]
        sx = tl.where(valid, v / tl.maximum(t, 1e-20)[:, None], float("-inf"))
        mx = tl.max(sx, axis=1)
        e = tl.where(valid, tl.exp(sx - mx[:, None]), 0.0)
        p = e / tl.sum(e, axis=1)[:, None]
        cdf = tl.cumsum(p, axis=1)
        keep = valid & ((cdf - p) <= tp[:, None])
        u = tl.rand(seed, (r[:, None] * NK + pos[None, :]).to(tl.int32))
        gs = tl.where(keep, sx - tl.log(-libdevice.log1p(-tl.maximum(u, 1e-10))), float("-inf"))
        gs = tl.where((t > 0.0)[:, None], gs, tl.where(pos[None, :] == 0, 0.0, float("-inf")))
        gm = tl.max(gs, axis=1)
        pick = tl.min(tl.where(gs == gm[:, None], pos[None, :], NK), axis=1)
        tgt = tl.sum(tl.where(pos[None, :] == pick[:, None], tid, 0), axis=1)
        tl.store(target_ptr + r, tgt, mask=rm)
        tl.store(seed_ptr, seed + 1)
        tl.debug_barrier()
        if STOP != 2:
            in_row = acols < W
            if ACCREG:
                # BR == WB: row r's target is column r of the accept; _chain_linear's values from registers
                if canon:
                    tg = tl.where(in_row, tgt, 0)
                    hit = (acols < W - 1) & (drf.to(tl.int64) == tg)
                    num = tl.min(tl.where(hit, W - 1, acols), axis=0).to(tl.int64)
                    acc = tl.where(acols <= num, abase + acols, -1)
                    pred = tl.where(acols <= num, tg, 0)
                else:
                    first, acc, pred, num = _chain_walk(retrieve_index, retrieve_next_token, retrieve_next_sibling,
                                                        candidates, target_ptr, abase, acols, W, WB)
            else:
                if canon:
                    first, acc, pred, num = _chain_linear(candidates, target_ptr, abase, acols, W)
                else:
                    first, acc, pred, num = _chain_walk(retrieve_index, retrieve_next_token, retrieve_next_sibling,
                                                        candidates, target_ptr, abase, acols, W, WB)
            tl.store(accept_index + acols, acc.to(tl.int32), mask=in_row)
            tl.store(predict + acols, pred.to(tl.int32), mask=in_row)
            tl.store(num_correct_drafts, num.to(tl.int32))


ARMS = {  # name: (BR, NOGK, ACCREG, STOP); None = served
    "S": None, "V8": (8, 0, False, 0), "B4": (4, 0, False, 0), "NG": (4, 1, False, 0), "NGL": (4, 2, False, 0),
    "NGLA": (4, 2, True, 0), "P1": (8, 0, False, 1), "P2": (8, 0, False, 2),
}
EXACT_ARMS = ("V8", "B4", "NG", "NGL", "NGLA")
LAST = {}


def k1_bufs(W):
    return (torch.empty((W, NR * KP), dtype=torch.int64, device=dev), torch.empty(W, dtype=torch.int64, device=dev),
            torch.empty(W, dtype=torch.int32, device=dev), torch.empty((1, W), dtype=torch.int32, device=dev),
            torch.empty(1, dtype=torch.int32, device=dev))


def k1(arm, st, pk, x, temps, topks, topps, W, cand, others, ch, bufs, push=True):
    """one round: fake peers + (push=True: this rank's select pushing its words) + K1 arm"""
    fake_peers(pk, others)  # others [3, M]: ranks 1-3; [4, M] (timing): all 4 ranks, rank 0 included
    if push:
        R.tail1_top20(x[0], 0, st, push=pk)
    gk, tgt, p, a, n = bufs
    ri, rnt, rns = ch
    bm = triton.next_power_of_2(W * KP)
    cfg = ARMS[arm]
    if cfg is None:
        LAST[arm] = R._s1_k1_kernel[(1,)](
            gk, pk.state, pk.peers, 0, W * KP, W, temps, topks, topps, st["seed"], tgt, st["fticket"], tgt, p, a, n,
            cand, ri, rnt, rns, NRANKS=NR, WORDS=pk.words, BLOCK_M=bm, G=NR, NK=128, K=20, W=W,
            WB=triton.next_power_of_2(W), BR=8, FLOOR=R.FLOOR, AMAX=False, LINEAR=R._LINEAR_ACCEPT, MERGE=True,
            num_warps=4)
    else:
        br, nogk, accreg, stop = cfg
        assert not nogk or br == bm // 32, (arm, br, bm)
        assert not accreg or br == triton.next_power_of_2(W), (arm, br, W)
        LAST[arm] = _k1v[(1,)](
            gk, pk.state, pk.peers, 0, W * KP, W, temps, topks, topps, st["seed"], tgt, p, a, n, cand, ri, rnt, rns,
            NRANKS=NR, WORDS=pk.words, BLOCK_M=bm, NK=128, K=20, W=W, WB=triton.next_power_of_2(W), BR=br,
            FLOOR=R.FLOOR, NOGK=nogk, ACCREG=accreg, STOP=stop, num_warps=4)
    return tgt, p, a, n


def red_layouts(ttgir):
    """resolved operand encodings of every tt.reduce / tt.scan in program order (s1rig), encoding only"""
    alias = dict(re.findall(r"^(#[\w.]+) = (#.*)$", ttgir, re.M))
    out = []
    for m in re.finditer(r'"tt\.(reduce|scan)"\(([^)]*)\).*?\}\) : \((tensor<[^>]*>)', ttgir, re.S):
        t = m.group(3)
        enc = re.search(r", (#[\w.]+)>$", t)
        out.append((m.group(1), alias.get(enc.group(1), enc.group(1)) if enc else ""))
    return out


OPS = ("bar.sync", "ld.global", "st.global", "shfl.sync.bfly", "shfl.sync.up", "ld.shared", "st.shared", "div.full",
       "ex2.approx", "fma.rn", "mul.hi.u32", "redux.sync", "add.f32", "sub.f32")


def op_counts(ptx):
    body = [ln for ln in ptx.splitlines() if ln.strip() and not ln.strip().startswith(("//", ".loc"))]
    return {o: sum(o in ln for ln in body) for o in OPS} | {"lines": len(body)}


st = R.new_state(dev, 64)
pk = FakeGather()

# ---- A: bitwise vs S ----
if "a" in parts:
    REPS = int(os.environ.get("K1_REPS", "3"))
    kinds = ("randn", "lowhot", "dense", "cluster", "flat", "ties_top", "neginf", "onehot")
    samp = [(1.0, 20, 0.95), (0.6, 20, 0.95), (1.0, 5, 0.95), (1.0, 20, 0.5), (1.0, 20, 1.0), (1.3, 20, 0.8),
            (0.2, 20, 0.95), (1.0, 1, 0.95), (1.0, 12, 0.3), (0.9, 20, 0.99), (0.0, 20, 1.0)]
    bad = {a_: 0 for a_ in EXACT_ARMS}
    det = {a_: [] for a_ in EXACT_ARMS}
    n_cases = 0
    for W in (4, 3):
        bufs = k1_bufs(W)
        for kind in kinds:
            x = logits_of(kind, W)
            others = torch.stack([R.tail1_top20(x[r], r * S, st) for r in range(1, NR)]).reshape(NR - 1, -1)
            for (T, k, tp) in samp:
                for rep in range(REPS):
                    ch = chain_inputs(W, rep == REPS - 1)
                    temps = torch.full((1, 1), T, device=dev)
                    topks = torch.full((1,), k, dtype=torch.int32, device=dev)
                    topps = torch.full((1,), tp, device=dev)
                    s0 = st["seed"].clone()
                    cand = torch.randint(0, 248320, (1, W), dtype=torch.int32, device=dev)
                    t0 = k1("S", st, pk, x, temps, topks, topps, W, cand, others, ch, bufs)[0].clone()
                    acc = int(torch.randint(0, W, (1,)))
                    if rep == REPS - 1:
                        cand[0, 1 + (acc & 1)] = t0[0].to(torch.int32)
                        if acc > 1 and W > 3:
                            cand[0, 3] = t0[1].to(torch.int32)
                    else:
                        cand[0, 1:acc + 1] = t0[:acc].to(torch.int32)
                    st["seed"].copy_(s0)
                    e0 = int(pk.state)
                    ref = [o.clone() for o in k1("S", st, pk, x, temps, topks, topps, W, cand, others, ch, bufs)]
                    s_ref, de_ref = st["seed"].clone(), int(pk.state) - e0
                    for a_ in EXACT_ARMS:
                        st["seed"].copy_(s0)
                        e1 = int(pk.state)
                        for o in bufs[1:]:
                            o.fill_(-7)
                        got = k1(a_, st, pk, x, temps, topks, topps, W, cand, others, ch, bufs)
                        ok = (all(torch.equal(u, v) for u, v in zip(got, ref)) and torch.equal(st["seed"], s_ref)
                              and int(pk.state) - e1 == de_ref)
                        if not ok:
                            bad[a_] += 1
                            if len(det[a_]) < 6:
                                det[a_].append([W, kind, T, k, tp, rep, ref[0].tolist(), got[0].tolist(),
                                                ref[3].tolist(), got[3].tolist()])
                    n_cases += 1
    torch.cuda.synchronize()
    res["exact"] = {"cases": n_cases, "bad": bad, "detail": det}
    print("K1RIG_A cases", n_cases, " ".join(f"{a_}={bad[a_]}" for a_ in EXACT_ARMS), flush=True)

# ---- L: layouts + PTX op counts ----
W = 4
x = logits_of("lowhot", W)
temps = torch.ones((1, 1), device=dev)
topks = torch.full((1,), 20, dtype=torch.int32, device=dev)
topps = torch.full((1,), 0.95, device=dev)
cand = torch.randint(0, 248320, (1, W), dtype=torch.int32, device=dev)
others = torch.stack([R.tail1_top20(x[r], r * S, st) for r in range(1, NR)]).reshape(NR - 1, -1)
others4 = torch.stack([R.tail1_top20(x[r], r * S, st) for r in range(NR)]).reshape(NR, -1)
ch = chain_inputs(W)
if "l" in parts:
    bufs = k1_bufs(W)
    for a_ in ARMS:
        k1(a_, st, pk, x, temps, topks, topps, W, cand, others, ch, bufs)
    torch.cuda.synchronize()
    lay = {a_: red_layouts(LAST[a_].asm["ttgir"]) for a_ in ARMS}
    ops = {a_: op_counts(LAST[a_].asm["ptx"]) for a_ in ARMS}
    regs = {a_: getattr(LAST[a_], "n_regs", None) for a_ in ARMS}
    res["layouts"] = {a_: {"n": len(lay[a_]), "same_as_S_math": lay[a_][-7:-1] == lay["S"][-7:-1]} for a_ in ARMS}
    res["layouts_S"] = lay["S"]
    res["layouts_arms"] = {a_: lay[a_] for a_ in EXACT_ARMS}
    res["ops"], res["regs"] = ops, regs
    for a_ in ARMS:
        print("K1RIG_L", a_, "reds", len(lay[a_]), "math_layouts_same", lay[a_][-7:-1] == lay["S"][-7:-1], "regs", regs[a_],
              " ".join(f"{o.split('.')[0] if o != 'shfl.sync.up' else 'up'}{'' if o.count('.') == 0 else ''}="
                       f"{ops[a_][o]}" for o in ("bar.sync", "ld.global", "shfl.sync.bfly", "shfl.sync.up",
                                                 "div.full", "ex2.approx", "lines")), flush=True)

# ---- T: in-graph time per K1 launch ----
if "t" in parts:
    N = int(os.environ.get("K1_N", "20"))
    REPS = int(os.environ.get("K1_TREPS", "30"))
    bufs = k1_bufs(W)
    tarms = ["REF"] + list(ARMS)
    graphs = {}
    for a_ in tarms:
        for _ in range(3):
            if a_ == "REF":
                fake_peers(pk, others4)
            else:
                k1(a_, st, pk, x, temps, topks, topps, W, cand, others4, ch, bufs, push=False)
        torch.cuda.synchronize()
        sg = torch.cuda.Stream()
        sg.wait_stream(torch.cuda.current_stream())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(sg), torch.cuda.graph(g, stream=sg):
            for _ in range(N):
                if a_ == "REF":
                    fake_peers(pk, others4)
                else:
                    k1(a_, st, pk, x, temps, topks, topps, W, cand, others4, ch, bufs, push=False)
        torch.cuda.current_stream().wait_stream(sg)
        graphs[a_] = g
    times = {a_: [] for a_ in tarms}
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    order = tarms + tarms[::-1]
    for rep in range(REPS):
        for a_ in (order if rep % 2 == 0 else order[::-1]):
            torch.cuda.synchronize()
            ev[0].record()
            graphs[a_].replay()
            ev[1].record()
            torch.cuda.synchronize()
            times[a_].append(ev[0].elapsed_time(ev[1]) * 1000.0 / N)
    med = {a_: statistics.median(times[a_]) for a_ in tarms}
    per = {a_: med[a_] - med["REF"] for a_ in ARMS}
    sd = {a_: statistics.pstdev(times[a_]) for a_ in tarms}
    res["time"] = {"N": N, "reps": REPS, "median_us_per_round": med, "k1_us": per, "sd_us": sd}
    print("K1RIG_T k1_us " + " ".join(f"{a_}={per[a_]:.2f}" for a_ in ARMS) + f" REF={med['REF']:.2f}"
          + " sd " + " ".join(f"{a_}={sd[a_]:.2f}" for a_ in tarms), flush=True)
    br = {"poll+entry P1": per["P1"], "merge+math P2-P1": per["P2"] - per["P1"], "accept S-P2": per["S"] - per["P2"]}
    res["breakdown"] = br
    print("K1RIG_T breakdown " + " ".join(f"{k_}={v:.2f}" for k_, v in br.items()), flush=True)

# ---- verdict ----
v = "INCOMPLETE"
if "exact" in res and "time" in res:
    per = res["time"]["k1_us"]
    # NG is measurement only: its math tile has another layout (other sum / cumsum tree), not bitwise by construction
    ok_arms = [a_ for a_ in ("NGLA", "NGL", "B4") if res["exact"]["bad"][a_] == 0]
    ctrl = res["exact"]["bad"]["V8"] == 0 and abs(per["V8"] - per["S"]) <= 0.3
    gain = max([per["S"] - per[a_] for a_ in ok_arms], default=0.0)
    best = max(ok_arms, key=lambda a_: per["S"] - per[a_]) if ok_arms else "-"
    if not ctrl:
        v = "FAIL-CONTROL"
    elif gain >= 2.0:
        v = "SHIP-TRITON"
    elif gain >= 0.8:
        v = "PARTIAL"
    else:
        v = "CUTE-ONLY"
    res["verdict"] = {"v": v, "best": best, "gain_us": gain, "control_ok": ctrl}
    print(f"K1RIG verdict {v} best={best} gain={gain:.2f}us control={int(ctrl)}", flush=True)
json.dump(res, open(out_path, "w"), indent=1, default=str)
print("K1RIG done", out_path, flush=True)
