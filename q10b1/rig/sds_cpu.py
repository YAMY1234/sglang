"""Q10B1 CPU check of the SDS kernel under TRITON_INTERPRET=1 (no GPU): 4 ranks emulated in sequence on one
buffer (IO=2 plain stores, ranks 1-3 POLL=False, rank 0 polls last). SDS_CPU_EMU=1: the 1-GPU rig's form instead,
all ranks in one grid (emu=W, axis 2), run as a write-only launch then a polling launch (pollers last), all ranks
must agree. Checks argmax rows bit for bit against
torch.argmax (both NaN modes, ties, -0.0), q(X)/logZ against float64 softmax, seeded samples against a numpy
murmur3 race and the stock fast_sample formula, and materialize_q.

usage: TRITON_INTERPRET=1 python sds_cpu.py SGLANG_PYTHON_DIR
"""

import importlib.util
import os
import sys
import types

assert os.environ.get("TRITON_INTERPRET") == "1"
SRC = sys.argv[1]

import numpy as np
import torch


def _pkg(name):
    m = types.ModuleType(name)
    m.__path__ = []
    sys.modules[name] = m
    return m


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


for p in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.sampling", "sglang.srt",
          "sglang.srt.speculative", "sglang.srt.utils"):
    _pkg(p)
common = types.ModuleType("sglang.srt.utils.common")
common.print_info_once = print
sys.modules["sglang.srt.utils.common"] = common
environ = types.ModuleType("sglang.srt.environ")


class _E:
    def get(self):
        return False


environ.envs = types.SimpleNamespace(
    SGLANG_PERFLL_VERIFY_MC_GATHER=_E(), SGLANG_PERFLL_VERIFY_KEY_SPLIT=_E(), SGLANG_PERFLL_VERIFY_LL_KEYS=_E()
)
sys.modules["sglang.srt.environ"] = environ
mh = _load("sglang.kernels.ops.sampling.murmur_hash", f"{SRC}/sglang/kernels/ops/sampling/murmur_hash.py")
sv = _load("sglang.srt.speculative.sharded_verify", f"{SRC}/sglang/srt/speculative/sharded_verify.py")
sds = _load("sglang.srt.speculative.q10_sds", f"{SRC}/sglang/srt/speculative/q10_sds.py")

W = 4
VS = 2048 + 77  # shard width (odd tail)
V = W * VS - 13  # last shard short: valid < width on rank 3
SPLITS = int(os.environ.get("SDS_CPU_SPLITS", "4"))
M32 = 0xFFFFFFFF


def np_mix(h, k):
    k = (k * 0xCC9E2D51) & M32
    k = ((k << 15) | (k >> 17)) & M32
    k = (k * 0x1B873593) & M32
    h ^= k
    h = ((h << 13) | (h >> 19)) & M32
    return (h * 5 + 0xE6546B64) & M32


def np_fmix(h):
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M32
    h ^= h >> 16
    return h


def np_hash(seed, pos, cols):
    s = (int(seed) + sds._SALT) & ((1 << 64) - 1)
    h = np.uint64(0)
    with np.errstate(over="ignore"):
        h = np_mix(np.uint64(0), np.uint64(s & M32))
        h = np_mix(h, np.uint64(s >> 32))
        h = np_mix(h, np.uint64(int(pos) & M32))
        hh = np_mix(np.full(cols.shape, h, np.uint64), cols.astype(np.uint64) & np.uint64(M32))
        hh ^= np.uint64(16)
        return np_fmix(hh)


EMU = os.environ.get("SDS_CPU_EMU", "0") == "1"


class Rig:
    def __init__(self):
        self.buf = torch.zeros(sds._SLOTS * W * sds._MAXN * sds._NW, dtype=torch.int64)
        self.epochs = [torch.zeros(1, dtype=torch.int32) for _ in range(W)]
        self.epoch_w = torch.zeros(W, dtype=torch.int32)
        self.calls = self.disagree = 0

    def call(self, full, nan_mode, args, base=(11, 22)):
        rows = full.shape[0]
        if EMU:  # the interpreter runs programs in turn: pre-write every rank's words, then poll (same tag, idempotent)
            lg = full[:, :W * VS].contiguous()
            shard = sv.VocabShard(start=0, valid=VS, vocab_size=V)
            kw = dict(rank=0, world=W, mc_addr=self.buf, uc_addr=self.buf, epoch=self.epoch_w, base=base,
                      splits=SPLITS, io=2, emu=W)
            sds.launch(lg, shard, nan_mode, args, poll=False, **kw)
            tok, qx, lz = sds.launch(lg, shard, nan_mode, args, poll=True, poller_last=True, **kw)
            self.calls += 1
            self.disagree += int(not (all(torch.equal(tok[r], tok[0]) for r in range(W))
                                      and all(torch.equal(qx[r], qx[0]) for r in range(W))
                                      and all(torch.equal(lz[r], lz[0]) for r in range(W))))
            return tok[0], qx[0], lz[0]
        out = None
        for r in [1, 2, 3, 0]:
            shard = sv.VocabShard(start=r * VS, valid=min(VS, V - r * VS), vocab_size=V)
            lg = full[:, r * VS:(r + 1) * VS].contiguous()
            if lg.shape[1] < VS:
                lg = torch.cat([lg, torch.full((rows, VS - lg.shape[1]), float("nan"), dtype=lg.dtype)], 1)
            o = sds.launch(lg, shard, nan_mode, args, rank=r, world=W, mc_addr=self.buf, uc_addr=self.buf,
                           epoch=self.epochs[r], base=base, splits=SPLITS, io=2, poll=(r == 0), poller_last=True)
            if r == 0:
                out = o
        for r in (1, 2, 3):
            self.epochs[r].add_(1)
        return out


def ref_argmax(full, nan_mode):
    x = full.float()
    if nan_mode == 1:
        x = torch.where(torch.isnan(x), torch.full_like(x, -1e30), x)
    return torch.argmax(x[:, :V], dim=-1)


fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (" " + detail if detail else ""), flush=True)
    fails += 0 if ok else 1


rig = Rig()
g = torch.Generator().manual_seed(7)
ONLY = os.environ.get("SDS_CPU_ONLY", "12345")  # sections to run
# (1) rs off: argmax rows, bit for bit, both NaN modes, ties / -0.0 / NaN / bf16 and fp32 inputs
for dt in (torch.bfloat16, torch.float32) if "1" in ONLY else ():
    for nan_mode in (1, 2):
        for case in range(4):
            rows = 1 + case % 4
            full = (torch.randn(rows, W * VS, generator=g) * 3).to(dt)
            if case == 1:  # a tie across ranks: the smaller id wins
                full[:, 5] = 50.0
                full[:, 2 * VS + 9] = 50.0
            if case == 2:  # -0.0 / +0.0 max, all else negative
                full = -full.abs() - 1
                full[:, VS + 3] = -0.0
                full[:, 3] = 0.0
            if case == 3:  # NaNs
                full[0, VS + 100] = float("nan")
                full[-1, 3 * VS + 7] = float("nan")
            tok, qx, lz = rig.call(full, nan_mode, None)
            ref = ref_argmax(full, nan_mode)
            check(f"argmax rs0 {dt} nan{nan_mode} case{case} rows{rows}", torch.equal(tok, ref), f"{tok.tolist()} {ref.tolist()}")

# (2) rs on, top_k 1: the same argmax, q(X) and logZ against float64 softmax(l / T)
for case in range(3 if "2" in ONLY else 0):
    rows = 2
    full = (torch.randn(rows, W * VS, generator=g) * 4).to(torch.bfloat16)
    temps = torch.tensor([[1.0], [0.7]], dtype=torch.float32)
    args = sds.SdsArgs(torch.ones(rows, dtype=torch.int32), temps, None, None, 1, 1)
    tok, qx, lz = rig.call(full, 1, args)
    ref = ref_argmax(full, 1)
    y = (full[:, :V].double() / temps.double())
    lz64 = torch.logsumexp(y, dim=-1)
    q64 = torch.exp(y.gather(1, ref.view(-1, 1)).view(-1) - lz64)
    check(f"argmax rs1 topk1 case{case}", torch.equal(tok, ref))
    check(f"logZ rs1 case{case}", torch.allclose(lz.double(), lz64, rtol=0, atol=2e-5), f"{lz.tolist()} {lz64.tolist()}")
    check(f"q(X) rs1 case{case}", torch.allclose(qx.double(), q64, rtol=2e-5, atol=0), f"{qx.tolist()} {q64.tolist()}")

# (3) rs on, sampled rows, seeded: X equals the numpy murmur race (same hash, float64 E) and the stock
# fast_sample float64 formula; q(X) matches
match_np = match_stock = n_draw = 0
qerr = 0.0
for it in range(24 if "3" in ONLY else 0):
    rows = 2
    full = (torch.randn(rows, W * VS, generator=g) * 2.5).to(torch.bfloat16)
    temps = torch.tensor([[1.0], [0.8]], dtype=torch.float32)
    seeds = torch.tensor([1234 + it, 99 + 7 * it], dtype=torch.int64)
    pos = torch.tensor([500 + it, 77], dtype=torch.int64)
    step = 1 + it % 3
    args = sds.SdsArgs(torch.full((rows,), 20, dtype=torch.int32), temps, seeds, pos, 1, step)
    tok, qx, lz = rig.call(full, 1, args)
    y = (full[:, :V].float() / temps).double()
    probs = torch.softmax(y, dim=-1)
    for r in range(rows):
        h = np_hash(seeds[r].item(), pos[r].item() + 1, np.arange(V) + step * V)
        e = -np.log((h.astype(np.float64) + 0.5) / 2.0**32)
        x_np = int(np.argmax(y[r].numpy() - np.log(e)))
        x_stock = int(np.argmax(probs[r].numpy() / e))
        match_np += int(tok[r].item() == x_np)
        match_stock += int(tok[r].item() == x_stock)
        n_draw += 1
        qerr = max(qerr, abs(qx[r].item() / probs[r, tok[r]].item() - 1))
if "3" in ONLY:
  check("seeded X == numpy race", match_np == n_draw, f"{match_np}/{n_draw}")
  check("seeded X == stock fast_sample formula", match_stock == n_draw, f"{match_stock}/{n_draw}")
  check("seeded q(X) rel err < 2e-5", qerr < 2e-5, f"{qerr:.2e}")

# (4) unseeded rows: a small sharp distribution, chi-square of 3000 draws (loose CPU sanity)
from scipy.stats import chisquare

full = torch.full((1, W * VS), -30.0)
ids = [3, VS + 1, 2 * VS + 2, 3 * VS + 5, 17]
w = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0])
full[0, ids] = w
args = sds.SdsArgs(torch.full((1,), 20, dtype=torch.int32), torch.ones(1, 1), None, None, 1, 1)
counts = {i: 0 for i in ids}
other = 0
N = int(os.environ.get("SDS_CPU_N", "3000")) if "4" in ONLY else 0
for it in range(N):
    tok, qx, lz = rig.call(full.to(torch.bfloat16), 1, args, base=(1000 + it, 5))
    t = tok.item()
    if t in counts:
        counts[t] += 1
    else:
        other += 1
p = torch.softmax(full[0, :V].double(), -1)
exp = np.array([p[i].item() for i in ids] + [1 - sum(p[i].item() for i in ids)]) * N
obs = np.array([counts[i] for i in ids] + [other])
stat, pv = chisquare(obs, exp) if N else (0.0, 1.0)
if N:
  check("unseeded chi-square (CPU, 3000)", pv > 1e-3, f"p={pv:.3f} obs={obs.tolist()} exp={np.round(exp, 1).tolist()}")

# (5) materialize_q
full = (torch.randn(2, V) * 3).float()
temps = torch.tensor([[1.0], [0.5]])
lz = torch.logsumexp(full.double() / temps.double(), -1).float()
q = sds.materialize_q(full, temps, lz)
q64 = torch.softmax(full.double() / temps.double(), -1)
check("materialize_q", torch.allclose(q.double(), q64, rtol=1e-5, atol=1e-12), f"max rel {((q.double() - q64).abs() / q64.clamp_min(1e-30)).max().item():.2e}")
# (5b) gather_q on a fake 4-rank group: bf16 shards, read in place through the strided slice
class _G:
    world_size = W

    def all_gather_into_tensor(self, out, inp):
        out.copy_(torch.cat([fullb[:, r * VS:(r + 1) * VS].reshape(-1) for r in range(W)]))


fullb = (torch.randn(2, W * VS) * 3).to(torch.bfloat16)
lzb = torch.logsumexp(fullb[:, :V].double() / temps.double(), -1).float()
qb = sds.gather_q(fullb[:, 2 * VS:3 * VS], sv.VocabShard(start=2 * VS, valid=VS, vocab_size=V), _G(), temps, lzb)
qb64 = torch.softmax(fullb[:, :V].double() / temps.double(), -1)
check("gather_q bf16 shards", qb.shape == (2, V) and torch.allclose(qb.double(), qb64, rtol=1e-5, atol=1e-12),
      f"max rel {((qb.double() - qb64).abs() / qb64.clamp_min(1e-30)).max().item():.2e}")
if EMU:
    check("emu: all ranks agree on (X, q(X), logZ)", rig.disagree == 0 and rig.calls > 0,
          f"{rig.calls - rig.disagree}/{rig.calls}")
    check("emu: per-rank epochs advanced together", torch.equal(rig.epoch_w, torch.full((W,), rig.calls, dtype=torch.int32)),
          str(rig.epoch_w.tolist()))
print("SDS_CPU_DONE emu=%d fails=%d" % (EMU, fails))
sys.exit(1 if fails else 0)
