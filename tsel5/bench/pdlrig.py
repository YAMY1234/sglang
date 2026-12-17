"""TSEL5 pdlrig (1 GPU, M12 image fff414d + overlay tsel4k1-265912e1 = FS + K1 slim): STRAT6 design 4 collapse, rung 1.
The target-accept chain after the verify lm_head as served by M16 (_t1_bucket -> tsel3_fs push -> SAMP1 K1), on the
critical rank: the other 3 ranks' words have already arrived (fake peers run before the lm_head), so every launch gap
and K1 entry on this rank is exposed, as on the last rank to finish its select in-server.
Arms (all bitwise by construction: no float op changes, only launch attributes and where K1 sits):
  R   served M16: _t1_bucket -> FS (push) -> _s1_k1_kernel (BR 8)
  K   R with K1 slim NGLA (_s1_k1_slim_kernel BR 4, NOGK 2, ACCREG; the tsel4-k1chk rider)
  P1  K with PDL: FS' = FS launched programmatic after the bucket (launch_dependents, epoch load, griddepcontrol.wait,
      then the served phases); K1 NGLA launched programmatic after FS' with no wait (it polls epoch-tagged words)
  P2  P1 + the bucket triggers its dependents at entry (gdc_launch_dependents, same math)
  Z   R without K1: the floor any FS + K1 fusion (FSK) keeps
Part e: exactness of K / P1 / P2 vs R under CUDA graphs (one round a replay; fresh hidden, peer keys, drafts, sampling
        config, chain / tree, accept depth each replay): target, predict, accept_index, num, seed, epoch.
Part t: in-graph us per round (fake peers + WSK lm_head halves + chain), NIT rounds a graph, arms interleaved ABBA.
Verdict: PDL gain = best(P1, P2) - K: <= -1.0 PASS-PDL, (-1.0, -0.5] PARTIAL-PDL, > -0.5 KILL-PDL. FSK headroom beyond
PDL = (best P - Z) - 1.0 (FSK keeps ~1.0 us of poll + warp-per-row sample in FS's tail): < 1.0 PARK-FSK, else BUILD-FSK.
usage: python3 pdlrig.py OUT.json [parts: et]"""
import json
import os
import statistics
import sys
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass import Int32, Int64
from cutlass.cute.runtime import make_fake_stream

Y = "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis"
sys.path.insert(0, f"{Y}/bin")
from rigserved import served  # noqa: E402

from sglang.srt.layers import q38_lmhead_wsk as WSK  # noqa: E402
from sglang.srt.speculative import sharded_topk_race as R  # noqa: E402
from sglang.srt.speculative import tsel3_fs as FS  # noqa: E402
from sglang.srt.speculative.sharded_topk_race import _key  # noqa: E402

out_path = sys.argv[1]
parts = sys.argv[2] if len(sys.argv) > 2 else "et"
dev = torch.device("cuda", 0)
torch.manual_seed(5)
NR, V, KD, N0, KP, W = 4, 62080, 2560, 30976, R.KP, 4
WORDS = 2 * KP * triton.next_power_of_2(R.MAX_ROWS)
CHUNKS = triton.cdiv(V, R._T1_SPAN)
NBR = CHUNKS * (R._T1_SPAN // R._T1_BK)
assert hasattr(R, "_s1_k1_slim_kernel"), "overlay without K1 slim (tsel4k1-*)"
res = {"gpu": torch.cuda.get_device_name(0), "triton": triton.__version__, "torch": torch.__version__}
served("R", "M16 target-accept chain: _t1_bucket + tsel3_fs push (SGLANG_TSEL3_FS=1) + SAMP1 _s1_k1_kernel BR 8 "
       "(SGLANG_SAMP1_FUSE=2 SGLANG_TAIL1_TOP20=1), after the WSK lm_head halves (topx/items/m14.env + FS = M16); "
       "rig: other ranks' words from fake peers")


# ---- FS' (PDL secondary of the bucket): the served FS phases, unchanged, behind griddepcontrol ----
@cute.kernel
def _fsp_kernel(x: Int64, ld: Int32, S: Int32, start: Int32, bk: Int64, nbr: Int32, out: Int64, state: Int64,
                p0: Int64, p1: Int64, p2: Int64, p3: Int64, push: Int32, rev: Int32, rank: Int32, nr: Int32,
                words: Int32):
    lane, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    sm = cute.arch.alloc_smem(Int64, FS._END // 8, alignment=16).toint()
    epoch = FS._ld_epoch(state, push)  # written by the previous step's K1, complete before the bucket started
    cute.arch.griddepcontrol_wait()
    FS._bucket_phase(bk + Int64(row) * Int64(FS.NBP * 8), nbr, sm, lane)
    FS._column_phase(x + Int64(row) * Int64(ld) * Int64(2), S, start, sm, lane)
    FS._emit(sm, lane, row, out, epoch, push, rev, rank, nr, words, p0, p1, p2, p3)


@cute.jit
def _fsp_launch(x: Int64, ld: Int32, S: Int32, start: Int32, bk: Int64, nbr: Int32, out: Int64, state: Int64,
                p0: Int64, p1: Int64, p2: Int64, p3: Int64, push: Int32, rev: Int32, rank: Int32, nr: Int32,
                words: Int32, rows: Int32, stream: cuda.CUstream):
    _fsp_kernel(x, ld, S, start, bk, nbr, out, state, p0, p1, p2, p3, push, rev, rank, nr, words).launch(
        grid=(rows, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=True)


_FSP = {}


def fs_launch(x, bk, out, pk, pdl):
    if pdl:
        fn = _FSP.get(0)
        if fn is None:
            z, zi = Int64(0), Int32(0)
            fn = _FSP[0] = cute.compile(_fsp_launch, z, zi, zi, zi, z, zi, z, z, z, z, z, z, zi, zi, zi, zi, zi, zi,
                                        make_fake_stream())
        rows, S = x.shape
        flags = (1, int(pk.nranks > 1 and pk.rank % 2 == 0), pk.rank, pk.nranks, pk.words)
        a = [x.data_ptr(), x.stride(0), S, 0, bk.data_ptr(), NBR, out.data_ptr(), pk.state.data_ptr(),
             *pk.peer_ptrs, *flags, rows]
        fn(*a, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    else:
        FS.launch(x, 0, bk, NBR, out, pk, pk.peer_ptrs)


# ---- bucket that triggers its dependents at entry (P2); body = R._t1_bucket_kernel ----
@triton.jit
def _bucket_trig_kernel(x_ptr, stride, S, start, bk_ptr, NBP: tl.constexpr, SPAN: tl.constexpr, BK: tl.constexpr,
                        FLOOR: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    cols = c * SPAN + tl.arange(0, SPAN)
    valid = cols < S
    x = tl.load(x_ptr + row * stride + cols, mask=valid, other=float("-inf")).to(tl.float32)
    k = tl.where(valid & (x == x), _key(x, start + cols), FLOOR)
    bm = tl.max(tl.reshape(k, [SPAN // BK, BK]), axis=1)
    tl.store(bk_ptr + row * NBP + c * (SPAN // BK) + tl.arange(0, SPAN // BK), bm)


@triton.jit
def _fake_peers_kernel(keys_ptr, buf_ptr, state_ptr, M, WORDS: tl.constexpr, NRANKS: tl.constexpr,
                       BLOCK: tl.constexpr, FIRST: tl.constexpr = 1):
    # ranks FIRST..NRANKS-1 words (keys [NRANKS-FIRST, M]) into this rank's slot, tagged with the current epoch (k1rig)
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


class Arm:
    """per-arm device state: exchange slot (this rank's buffer + 3 dummy peers), epoch, sampler state, outputs"""

    def __init__(self, name):
        self.name = name
        self.buf = torch.zeros(2 * NR * WORDS, dtype=torch.int64, device=dev)
        self.dummy = [torch.zeros_like(self.buf) for _ in range(NR - 1)]
        self.pk = SimpleNamespace(peer_ptrs=tuple([self.buf.data_ptr()] + [d.data_ptr() for d in self.dummy]),
                                  state=torch.ones(1, dtype=torch.int32, device=dev), rank=0, nranks=NR, words=WORDS)
        self.pk.peers = torch.tensor(self.pk.peer_ptrs, dtype=torch.int64, device=dev)
        self.st = R.new_state(dev, R.MAX_ROWS)
        self.out = torch.empty((W, KP), dtype=torch.int64, device=dev)
        self.gk = torch.empty((W, NR * KP), dtype=torch.int64, device=dev)
        self.tgt = torch.empty(W, dtype=torch.int64, device=dev)
        self.p = torch.empty(W, dtype=torch.int32, device=dev)
        self.a = torch.empty((1, W), dtype=torch.int32, device=dev)
        self.n = torch.empty(1, dtype=torch.int32, device=dev)

    def outs(self):
        return (self.tgt, self.p, self.a, self.n, self.st["seed"], self.pk.state)


# static inputs shared by every arm (refilled between replays in part e)
w = (torch.randn(V, KD, device=dev) * 0.02).to(torch.bfloat16)
xh = (torch.randn(W, KD, device=dev) * 3).to(torch.bfloat16)
logits = torch.empty(W, V, dtype=torch.bfloat16, device=dev)
others = torch.zeros((NR - 1, W * KP), dtype=torch.int64, device=dev)
cand = torch.zeros((1, W), dtype=torch.int32, device=dev)
temps = torch.ones((1, 1), device=dev)
topks = torch.full((1,), 20, dtype=torch.int32, device=dev)
topps = torch.full((1,), 0.95, device=dev)
ri = torch.arange(W, dtype=torch.int64, device=dev)
rnt = torch.where(ri < W - 1, ri + 1, -1)
rns = torch.full_like(ri, -1)
ss0, ss1 = torch.cuda.Stream(), torch.cuda.Stream()


def lm():
    cur = torch.cuda.current_stream()
    ss0.wait_stream(cur)
    ss1.wait_stream(cur)
    with torch.cuda.stream(ss0):
        WSK._run(xh, w[:N0], logits[:, :N0])
    with torch.cuda.stream(ss1):
        WSK._run(xh, w[N0:], logits[:, N0:])
    cur.wait_stream(ss0)
    cur.wait_stream(ss1)


def k1(arm, slim, pdl):
    if slim:
        R._s1_k1_slim_kernel[(1,)](
            arm.gk, arm.pk.state, arm.pk.peers, 0, W * KP, W, temps, topks, topps, arm.st["seed"], arm.tgt, arm.p,
            arm.a, arm.n, cand, ri, rnt, rns, NRANKS=NR, WORDS=WORDS, BLOCK_M=W * KP, NK=128, K=20, W=W, WB=W, BR=4,
            FLOOR=R.FLOOR, NOGK=2, ACCREG=True, num_warps=4, launch_pdl=pdl)
    else:
        R._s1_k1_kernel[(1,)](
            arm.gk, arm.pk.state, arm.pk.peers, 0, W * KP, W, temps, topks, topps, arm.st["seed"], arm.tgt,
            arm.st["fticket"], arm.tgt, arm.p, arm.a, arm.n, cand, ri, rnt, rns, NRANKS=NR, WORDS=WORDS,
            BLOCK_M=W * KP, G=NR, NK=128, K=20, W=W, WB=W, BR=8, FLOOR=R.FLOOR, AMAX=False, LINEAR=R._LINEAR_ACCEPT,
            MERGE=True, num_warps=4)


CFG = {  # name: (bucket trigger, FS pdl, K1: None | "S" | "NGLA", K1 pdl)
    "R": (False, False, "S", False), "K": (False, False, "NGLA", False), "P1": (False, True, "NGLA", True),
    "P2": (True, True, "NGLA", True), "Z": (False, False, None, False),
}


def round_(arm):
    trig, fpdl, kf, kpdl = CFG[arm.name]
    _fake_peers_kernel[(1,)](others, arm.buf, arm.pk.state, W * KP, WORDS=WORDS, NRANKS=NR, BLOCK=W * KP,
                             num_warps=4, FIRST=1)
    lm()
    bk = _bucket_trig_kernel if trig else R._t1_bucket_kernel
    bk[(W, CHUNKS)](logits, logits.stride(0), V, 0, arm.st["t1_bk"], NBP=R._T1_NBP, SPAN=R._T1_SPAN, BK=R._T1_BK,
                    FLOOR=R.FLOOR, num_warps=R._T1_W1)
    fs_launch(logits, arm.st["t1_bk"], arm.out, arm.pk, fpdl)
    if kf is not None:
        k1(arm, kf == "NGLA", kpdl)


def capture(arm, n):
    for _ in range(2):
        round_(arm)
    torch.cuda.synchronize()
    sg = torch.cuda.Stream()
    sg.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(sg), torch.cuda.graph(g, stream=sg):
        for _ in range(n):
            round_(arm)
    torch.cuda.current_stream().wait_stream(sg)
    torch.cuda.synchronize()
    return g


def pdl_edges(g):
    """programmatic edges in the captured graph (diagnostic only; 'n/a' when this torch / cuda-python can't say)"""
    try:
        from cuda.bindings import runtime as cr

        gr = cr.cudaGraph_t(init_value=int(g.raw_cuda_graph()))
        fn = getattr(cr, "cudaGraphGetEdges_v2", None) or cr.cudaGraphGetEdges
        r = fn(gr, 0)
        n = r[-1]
        r = fn(gr, n)
        data = r[3] if len(r) > 4 else None
        return {"edges": int(n), "programmatic": None if data is None else sum(int(d.type) != 0 for d in data)}
    except Exception as e:  # noqa: BLE001
        return f"n/a ({type(e).__name__}: {str(e)[:100]})"


arms = {a_: Arm(a_) for a_ in CFG}
SAMP = [(1.0, 20, 0.95), (0.6, 20, 0.95), (1.0, 5, 0.95), (1.0, 20, 0.5), (1.0, 20, 1.0), (1.3, 20, 0.8),
        (0.2, 20, 0.95), (1.0, 1, 0.95), (1.0, 12, 0.3), (0.9, 20, 0.99), (0.0, 20, 1.0)]


def peer_keys():
    """ranks 1-3 top-20 key lists from their own random shards (the served select's keys, start r * V)"""
    ks = []
    for r in range(1, NR):
        xr = (torch.randn(W, V, device=dev) * 3).to(torch.bfloat16)
        ks.append(R.tail1_top20(xr, r * V, arms["R"].st, fs=False).reshape(-1))
    return torch.stack(ks)


# ---- e: exactness under graphs ----
if "e" in parts:
    g1 = {a_: capture(arms[a_], 1) for a_ in ("R", "K", "P1", "P2")}
    res["pdl_edges_1round"] = {a_: pdl_edges(g1[a_]) for a_ in g1}
    print("PDLRIG_EDGES", json.dumps(res["pdl_edges_1round"]), flush=True)
    NE = int(os.environ.get("PDL_NE", "160"))
    bad = {a_: 0 for a_ in ("K", "P1", "P2")}
    det = []
    for i in range(NE):
        xh.copy_((torch.randn(W, KD, device=dev) * (3 if i % 4 else 0.7)).to(torch.bfloat16))
        others.copy_(peer_keys())
        T, k, tp = SAMP[i % len(SAMP)]
        temps.fill_(T)
        topks.fill_(k)
        topps.fill_(tp)
        tree = i % 5 == 4
        rnt.copy_(torch.tensor([1, 3, -1, -1] if tree else [1, 2, 3, -1], dtype=torch.int64, device=dev))
        rns.copy_(torch.tensor([-1, 2, -1, -1] if tree else [-1, -1, -1, -1], dtype=torch.int64, device=dev))
        cand.copy_(torch.randint(0, 248320, (1, W), dtype=torch.int32, device=dev))
        r0 = arms["R"]
        s0, e0 = r0.st["seed"].clone(), r0.pk.state.clone()
        g1["R"].replay()  # probe: this replay's targets, so the drafts can be made to match to depth acc
        torch.cuda.synchronize()
        acc = i % W
        if tree:
            cand[0, 1 + (acc & 1)] = r0.tgt[0].to(torch.int32)
        else:
            cand[0, 1:acc + 1] = r0.tgt[:acc].to(torch.int32)
        r0.st["seed"].copy_(s0)
        r0.pk.state.copy_(e0)
        for a_ in ("K", "P1", "P2"):
            arms[a_].st["seed"].copy_(s0)
            arms[a_].pk.state.copy_(e0)
            for o in (arms[a_].tgt, arms[a_].p, arms[a_].a, arms[a_].n):
                o.fill_(-7)
        g1["R"].replay()
        for a_ in ("K", "P1", "P2"):
            g1[a_].replay()
        torch.cuda.synchronize()
        ref = r0.outs()
        for a_ in ("K", "P1", "P2"):
            ok = all(torch.equal(u, v) for u, v in zip(arms[a_].outs(), ref))
            if not ok:
                bad[a_] += 1
                if len(det) < 8:
                    det.append({"i": i, "arm": a_, "ref": [o.tolist() for o in ref],
                                "got": [o.tolist() for o in arms[a_].outs()]})
    res["e"] = {"n": NE, "bad": bad, "det": det}
    print(f"PDLRIG_E cases {NE} " + " ".join(f"{a_}={v}" for a_, v in bad.items()), flush=True)
    for d in det[:3]:
        print("PDLRIG_E_DET", json.dumps(d)[:400], flush=True)

# ---- t: in-graph time per round ----
if "t" in parts:
    NIT = int(os.environ.get("PDL_NIT", "20"))
    REPS = int(os.environ.get("PDL_TREPS", "40"))
    if "e" not in parts:
        others.copy_(peer_keys())
    gs = {a_: capture(arms[a_], NIT) for a_ in CFG}
    res["pdl_edges_nit"] = {a_: pdl_edges(gs[a_]) for a_ in gs}
    order = list(CFG)
    t = {a_: [] for a_ in order}
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for rep in range(REPS):
        for a_ in (order if rep % 2 == 0 else order[::-1]):
            gs[a_].replay()
            e0.record()
            gs[a_].replay()
            e1.record()
            e1.synchronize()
            t[a_].append(e0.elapsed_time(e1) * 1000.0 / NIT)
    med = {a_: statistics.median(v) for a_, v in t.items()}
    sd = {a_: statistics.pstdev(v) for a_, v in t.items()}
    pair = {a_: statistics.median([u - v for u, v in zip(t[a_], t["K"])]) for a_ in order}
    res["t"] = {"nit": NIT, "reps": REPS, "us_per_round": med, "sd": sd, "paired_minus_K": pair}
    print("PDLRIG_T us/round " + " ".join(f"{a_}={med[a_]:.2f}" for a_ in order) + " | sd "
          + " ".join(f"{a_}={sd[a_]:.2f}" for a_ in order), flush=True)
    print("PDLRIG_T paired-K " + " ".join(f"{a_}={pair[a_]:+.2f}" for a_ in order), flush=True)

# ---- verdict ----
if "e" in res and "t" in res:
    pr = res["t"]["paired_minus_K"]
    exact = {a_: res["e"]["bad"][a_] == 0 for a_ in ("P1", "P2")}
    cands = [a_ for a_ in ("P1", "P2") if exact[a_]]
    best = min(cands, key=lambda a_: pr[a_]) if cands else "-"
    gain = pr[best] if cands else 0.0
    if res["e"]["bad"]["K"]:
        v = "FAIL-CONTROL"
    elif not cands:
        v = "FAIL-EXACT"
    elif gain <= -1.0:
        v = "PASS-PDL"
    elif gain <= -0.5:
        v = "PARTIAL-PDL"
    else:
        v = "KILL-PDL"
    head = (pr[best] if cands else 0.0) - pr["Z"] - 1.0  # (best P - Z) - 1.0
    fsk = "BUILD-FSK" if head >= 1.0 else "PARK-FSK"
    res["verdict"] = {"pdl": v, "best": best, "pdl_gain_us": gain, "k1slim_in_chain_us": pr["R"],
                      "k1_incr_us": -pr["Z"], "fsk_headroom_us": head, "fsk": fsk,
                      "ms_step_x068": {"pdl": gain * 0.68 / 1000, "fsk_more": -max(head, 0) * 0.68 / 1000}}
    print(f"PDLRIG verdict {v} best={best} gain={gain:+.2f}us | R-K={pr['R']:+.2f} K-Z={-pr['Z']:+.2f} | "
          f"FSK headroom beyond PDL {head:+.2f}us -> {fsk}", flush=True)
json.dump(res, open(out_path, "w"), indent=1, default=str)
print("PDLRIG done", out_path, flush=True)
