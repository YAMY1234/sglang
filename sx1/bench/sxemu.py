#!/usr/bin/env python3
"""SX1 rung-1 CPU check (hck5 venv, numpy; no GPU, no torch): imports FceFront from tree SRC with cc_fce's package
stubs, then emulates the sx tile from the generated artefacts:
  - decodes the 40 UMMA smem descriptors from _SX_PTX's literal constants (start, LBO, SBO, layout, version) and the
    instruction descriptor SX_IDESC (dtype, M, N);
  - builds A smem from sx_weight's re-layout (numpy mirror of its view / permute chain) and B smem from _sx_tile's
    cp.async index map (mirror of its loop), then runs every UMMA by canonical no-swizzle K-major addressing
    ((8, m), (8, 2)) : ((16 B, SBO), (2 B, LBO));
  - takes warp q's lanes 32 q .. 32 q + 31, columns 4 q .. 4 q + 3 (the select in _sx_tile), sums the quarters in K
    order in fp32, and compares g / u / act with a float64 reference of gate_up @ x on random bf16 data.
usage: sxemu.py SRC"""
import importlib
import os
import re
import sys
import types

import numpy as np

SRC = sys.argv[1]
for name in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.moe", "sglang.kernels.ops.gemm",
             "sglang.kernels.ops.trtllm_cute"):
    m = types.ModuleType(name)
    m.__path__ = [os.path.join(SRC, *name.split("."))]
    sys.modules[name] = m


class _TorchStub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _TorchStub(f"torch.{name}")

    def __call__(self, *a, **k):
        return _TorchStub("torch.call")


for _t in ("torch", "torch.nn", "torch.nn.functional", "torch.distributed", "torch.cuda"):
    sys.modules[_t] = _TorchStub(_t)
ff = importlib.import_module("sglang.kernels.ops.moe.q38fce_front")
H, IS, D, P, KQ = ff.H, ff.IS, ff.SX_D, ff.SX_P, ff.SX_KQ
M = 4
fails = []


def chk(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


# ---- instruction descriptor
idesc = ff.SX_IDESC
dfmt, afmt, bfmt = (idesc >> 4) & 3, (idesc >> 7) & 7, (idesc >> 10) & 7
ta, tb = (idesc >> 15) & 1, (idesc >> 16) & 1
n_, m_ = ((idesc >> 17) & 63) << 3, ((idesc >> 24) & 31) << 4
chk((dfmt, afmt, bfmt, ta, tb, m_, n_) == (1, 1, 1, 0, 0, 128, 16),
    f"idesc 0x{idesc:x}: D f32 {dfmt == 1}, A/B bf16 {afmt == 1 and bfmt == 1}, K-major {ta == tb == 0}, M {m_} N {n_}")

# ---- descriptors from the PTX text
ptx = ff._SX_PTX
ca = [int(v) for v in re.findall(r"add\.s64 da, dA, (-?\d+);", ptx)]
cb = [int(v) for v in re.findall(r"add\.s64 db, dB, (-?\d+);", ptx)]
nm = len(re.findall(r"tcgen05\.mma\.cta_group::1\.kind::f16", ptx))
chk(nm == KQ // 16 == len(ca) == len(cb), f"{nm} UMMAs, {len(ca)} A / {len(cb)} B descriptors (K {KQ} / 16)")
chk("and.b64 dA, dA, 16383" in ptx and "and.b64 dB, dB, 16383" in ptx, "start addresses masked to 14 bits")
chk(ptx.count("tcgen05.commit") == 1 and ", p;" in ptx.split("tcgen05.mma")[1], "first UMMA overwrites (p), one commit")


def dec(v):
    v &= (1 << 64) - 1
    return dict(start=(v & 0x3FFF) << 4, lbo=((v >> 16) & 0x3FFF) << 4, sbo=((v >> 32) & 0x3FFF) << 4,
                ver=(v >> 46) & 3, base=(v >> 49) & 7, lay=(v >> 61) & 7)


DA, DB = [dec(v) for v in ca], [dec(v) for v in cb]
chk(all(d["lbo"] == 2048 and d["sbo"] == 128 and d["ver"] == 1 and d["lay"] == 0 for d in DA), "A: LBO 2048 SBO 128 v1 no-swizzle")
chk(all(d["lbo"] == 256 and d["sbo"] == 128 and d["ver"] == 1 and d["lay"] == 0 for d in DB), "B: LBO 256 SBO 128 v1 no-swizzle")
chk([d["start"] for d in DA] == [kb * 4096 for kb in range(len(DA))], "A start advances 4096 B per K16")
chk([d["start"] for d in DB] == [kb * 512 for kb in range(len(DB))], "B start advances 512 B per K16")

# ---- data (bf16-representable fp32), layouts
rng = np.random.default_rng(7)


def bf16(a):
    b = np.asarray(a, np.float32).view(np.uint32)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return b.view(np.float32)


W = bf16(rng.standard_normal((2 * IS, H)) * 0.02)
X = bf16(rng.standard_normal((M, H)))
# sx_weight mirror: view(2, D, P, 4, KQ).permute(1, 3, 0, 2, 4).reshape(D, 128, KQ / 8, 8).permute(0, 2, 1, 3)
src = re.search(r"def sx_weight\(wgu\):.*?return (.*?)\n\n", open(ff.__file__).read(), re.S).group(1)
chk("view(2, SX_D, SX_P, 4, SX_KQ).permute(1, 3, 0, 2, 4).reshape(SX_D, 128, SX_KQ // 8, 8)" in src
    and ".permute(0, 2, 1, 3).contiguous()" in src, "sx_weight chain is the one mirrored here")
A_all = W.reshape(2, D, P, 4, KQ).transpose(1, 3, 0, 2, 4).reshape(D, 128, KQ // 8, 8).transpose(0, 2, 1, 3).copy()
chk(A_all.size * 2 == D * ff.SX_A and ff.SX_A == 128 * KQ * 2, f"A slab {ff.SX_A} B per CTA x {D}")

# B smem from _sx_tile's cp.async loop (16 B chunks = 8 elements)
B = np.full(ff.SX_B // 2, np.nan, np.float32)
nch = 4 * KQ // 8
xflat = X.reshape(M, H)
for c in range(M * nch):
    n = c // nch
    rem = c - n * nch
    q = rem // (KQ // 8)
    kc = rem - q * (KQ // 8)
    dst = (kc * 256 + (q * 4 + n) * 16) // 2
    B[dst:dst + 8] = xflat[n, rem * 8: rem * 8 + 8]
chk(not np.isnan(B).any(), "B: every element written once by the cp.async map")

src_tile = re.search(r"def _sx_tile\(self.*?\n    @cute.jit", open(ff.__file__).read(), re.S).group(0)
chk("_cp_async16(base + L.xs + kc * 256 + (q * 4 + n) * 16, x + Int64(xrow) * (2 * n) + Int64(rem * 16))" in src_tile,
    "cp.async map is the one mirrored here")


def operand(mem, d, rows, k16):
    """rows x 16 matrix read by one descriptor (canonical no-swizzle K-major, element units)."""
    out = np.empty((rows, 16), np.float32)
    for r in range(rows):
        for k in range(16):
            byte = d["start"] + (r // 8) * d["sbo"] + (r % 8) * 16 + (k // 8) * d["lbo"] + (k % 8) * 2
            out[r, k] = mem[byte // 2]
    return out


act = np.zeros((M, IS), np.float32)
gsc = np.abs(W[:IS].astype(np.float64) @ X.T.astype(np.float64)).max(0)   # per-token scale of g / u
usc = np.abs(W[IS:].astype(np.float64) @ X.T.astype(np.float64)).max(0)
gmax = umax = 0.0
for c in range(D):
    Amem = A_all[c].reshape(-1)
    acc = np.zeros((128, 16), np.float32)
    for kb in range(len(DA)):
        a = operand(Amem, DA[kb], 128, kb)
        b = operand(B, DB[kb], 16, kb)
        acc += (a.astype(np.float64) @ b.astype(np.float64).T).astype(np.float32)
    pt = np.zeros((4, 4, 32), np.float32)   # [q][n][r] as pt[(q * 4 + n) * 32 + r]
    for q in range(4):
        for n in range(4):
            pt[q, n, :] = acc[32 * q: 32 * q + 32, 4 * q + n]
    for n in range(M):
        for p in range(P):
            g = np.float32(np.float32(np.float32(pt[0, n, p] + pt[1, n, p]) + pt[2, n, p]) + pt[3, n, p])
            u = np.float32(np.float32(np.float32(pt[0, n, P + p] + pt[1, n, P + p]) + pt[2, n, P + p]) + pt[3, n, P + p])
            j = c * P + p
            gr = float(W[j].astype(np.float64) @ X[n].astype(np.float64))
            ur = float(W[IS + j].astype(np.float64) @ X[n].astype(np.float64))
            gmax = max(gmax, abs(g - gr) / gsc[n])
            umax = max(umax, abs(u - ur) / usc[n])
            gb, ub = bf16(g), bf16(u)
            act[n, j] = bf16(gb / (1.0 + np.exp(-gb)) * ub)
chk(gmax < 1e-5 and umax < 1e-5, f"g / u vs float64 reference: max |err| / max|ref| {gmax:.2e} / {umax:.2e} (fp32 accumulate)")
ref = np.zeros((M, IS), np.float64)
for n in range(M):
    g = bf16((W[:IS].astype(np.float64) @ X[n].astype(np.float64)).astype(np.float32))
    u = bf16((W[IS:].astype(np.float64) @ X[n].astype(np.float64)).astype(np.float32))
    ref[n] = bf16(g / (1.0 + np.exp(-g)) * u)
rel = np.linalg.norm(act - ref) / np.linalg.norm(ref)
chk(rel < 3e-3, f"act [{M}, {IS}] vs reference rel L2 {rel:.2e} (pairs cover 0..{IS - 1}, rig gate 3e-3)")
chk(D * P == IS and (act != 0).all(), "every pair written by exactly one CTA")
print("SXEMU", "PASS" if not fails else f"FAIL {len(fails)}")
sys.exit(1 if fails else 0)
