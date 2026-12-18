# prefill-k PQF v0.4 (PFKG284.32, 12-03 PST; Claude Code; plain ASCII): v0.1 (PFKG284.28, md5 2f6db2e4) + lnq (below the v0.1 code,
# which is unchanged). lnq: RMSNorm(latent) of the latent MoE (routed_expert_norm, d 3584) written straight as routed_expert_up_proj's
# MXFP8 input; kernel = u_lnq v0.1's lever verbatim (u_lnq.py 06f6f6f5 = pqf2b _lnq_kernel, TREE 1 / DV 0 div.rn / RV 0
# rsqrt.approx.ftz, bt 2, nw 4, KP 4096), u_lnq PASS by MUSTREAD C-3 (1) no worse (gpool rhea 20261203-034144-prefill-k-u_lnq1-24da).
# lnq is NOT bitwise vs the served pair (u_lnq: 25 / 19 of 58.7M q bytes differ at T 16384, scale bytes 0).
# prefill-k PQF v0.1 (PFKG284.28, 12-03 PST; Claude Code; plain ASCII; K3.1 campaign, VR200 internal; RIG ONLY until its unit and
# K-BOOT smoke pass). Served target file: python/sglang/srt/layers/k31pf_pqf.py (new file; imported only when K31PF_PQF is set).
#
# K31PF_PQF (comma list of mgq, situq): a producer writes its consumer's MXFP8 input in FlashInfer's contract (Mxfp8SwizzledInput: q
# [T, K] E4M3 + 1-D UE8M0 scales pad128(T) x pad4(K / 32) in the 128x4 swizzled layout) in the same pass, replacing the served pair
# (producer, then the consumer's own flashinfer mxfp8_quantize).
#   mgq:   MLA output gate y = bf16(x * bf16(sigmoid(g))) (stock kimi_k3/mla_output_gate.cuh)  -> MLA o_proj
#   situq: SiTU-and-mul y = bf16(beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb)) (stock kimi_k3/situ_and_mul.cuh) -> shared down_proj
# Exactness (pqf1a, gpool rhea 20261203-021931-prefill-k-pqf1a-e3c1, M): y, q and scale bytes equal the stock pair at T 1000 / 4096 /
# 16384 with these math forms, found by variant search against the stock kernels on the image (a42079a8) and tree (treeBUN5b):
#   mgq:   expf = libdevice exp (precise), 1 / (1 + e) = Triton '/' (div.full.f32), bf16 round of the sigmoid, then the multiply;
#   situq: __expf (x * log2e, ex2.approx.ftz), Triton '/', tanh.approx.f32; (beta * tanh) * sigmoid, then * up_out.
# Quantize: KONF-P v0.3's reading of flashinfer's numerics (wkda k31_konfp.py ce9ffea1): sf = amax * RN(1/448); UE8M0 byte = smallest
# power of two >= sf (denormal: 1 iff sf > 2^-127), capped at 254; scale = 2^(127 - byte) (byte 0 -> 0, 254 -> 0); q = e4m3 satfinite RN
# of clamp(y * scale, +-448). Pad rows (token in [T, pad128(T))) get scale byte 0.
# No PDL, no memory-sync edge of its own (plain stream order). TEST-ONLY plants (PLANT != 0) are never set by served code.
import struct

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # older layout
    from triton.language.extra.cuda import libdevice

from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

_INV448 = 0.0022321429569274187  # fp32 RN(1/448) = 0x3B124925 (checked at import)


def _check_inv448():
    v = torch.tensor([_INV448], dtype=torch.float32).view(torch.int32).item()
    if v != 0x3B124925:
        raise RuntimeError(f"K31PF_PQF: fp32 RN(1/448) bits {v:#x} != 0x3b124925")


_check_inv448()


@triton.jit
def _ex2_ftz(x):
    r = tl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=r,r", [x.to(tl.int32, bitcast=True)], dtype=tl.int32,
                                  is_pure=True, pack=1)
    return r.to(tl.float32, bitcast=True)


@triton.jit
def _tanh_approx(x):
    r = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=r,r", [x.to(tl.int32, bitcast=True)], dtype=tl.int32,
                                  is_pure=True, pack=1)
    return r.to(tl.float32, bitcast=True)


@triton.jit
def _mx(yf, BR: tl.constexpr, G: tl.constexpr, PLANT: tl.constexpr):
    y3 = tl.reshape(yf, (BR, G, 32))
    amax = tl.max(tl.abs(y3), axis=2)
    s = amax * 0.0022321429569274187
    bits = s.to(tl.int32, bitcast=True)
    ex = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if PLANT == 3:  # TEST-ONLY: round-to-nearest scale byte
        b_norm = ex + (mant >= 0x400000).to(tl.int32)
    else:
        b_norm = ex + (mant != 0).to(tl.int32)
    b_den = (mant > 0x400000).to(tl.int32)
    byte = tl.minimum(tl.where(ex == 0, b_den, b_norm), 254)
    osc = tl.where(byte == 0, 0.0, ((254 - byte) << 23).to(tl.float32, bitcast=True))
    xq = tl.minimum(tl.maximum(y3 * osc[:, :, None], -448.0), 448.0)
    return tl.reshape(xq, (BR, G * 32)).to(tl.float8e4nv), byte


@triton.jit
def _sf_off(r, g, NKT, PLANT: tl.constexpr):
    if PLANT == 5:  # TEST-ONLY: linear scale layout
        o = r[:, None].to(tl.int64) * (NKT * 4) + g[None, :]
    else:
        o = (((r // 128)[:, None].to(tl.int64) * NKT + (g // 4)[None, :]) * 512 + (r % 32)[:, None] * 16
             + ((r % 128) // 32)[:, None] * 4 + (g % 4)[None, :])
    return o


@triton.jit
def _mgq_kernel(x_ptr, g_ptr, q_ptr, s_ptr, T, K, NKT, TP, BR: tl.constexpr, G: tl.constexpr, PLANT: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    r = pr * BR + tl.arange(0, BR)
    c = pc * (G * 32) + tl.arange(0, G * 32)
    gi = pc * G + tl.arange(0, G)
    m = (r < T)[:, None] & (c < K)[None, :]
    off = r[:, None].to(tl.int64) * K + c[None, :]
    x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + off, mask=m, other=0.0).to(tl.float32)
    if PLANT == 1:  # TEST-ONLY: fast exp instead of expf
        d = 1.0 + tl.exp(-g)
    else:
        d = 1.0 + libdevice.exp(-g)
    sg = tl.full(d.shape, 1.0, tl.float32) / d
    if PLANT == 2:  # TEST-ONLY: no bf16 round of the sigmoid
        y16 = (x * sg).to(tl.bfloat16)
    else:
        y16 = (x * sg.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    qv, byte = _mx(y16.to(tl.float32), BR, G, PLANT)
    tl.store(q_ptr + off, qv, mask=m)
    sm = (r < TP)[:, None] & (gi < NKT * 4)[None, :]
    tl.store(s_ptr + _sf_off(r, gi, NKT, PLANT), byte.to(tl.uint8), mask=sm)


@triton.jit
def _situq_kernel(in_ptr, q_ptr, s_ptr, T, D, NKT, TP, stride_row, beta, inv_beta, lb, inv_lb, HAS_LB: tl.constexpr,
                  BR: tl.constexpr, G: tl.constexpr, PLANT: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    r = pr * BR + tl.arange(0, BR)
    c = pc * (G * 32) + tl.arange(0, G * 32)
    gi = pc * G + tl.arange(0, G)
    m = (r < T)[:, None] & (c < D)[None, :]
    base = in_ptr + r[:, None].to(tl.int64) * stride_row + c[None, :]
    gt = tl.load(base, mask=m, other=0.0).to(tl.float32)
    up = tl.load(base + D, mask=m, other=0.0).to(tl.float32)
    sig = tl.full(gt.shape, 1.0, tl.float32) / (1.0 + _ex2_ftz(-gt * 1.4426950408889634))
    if PLANT == 4:  # TEST-ONLY: precise tanh
        th = libdevice.tanh(gt * inv_beta)
    else:
        th = _tanh_approx(gt * inv_beta)
    gate_out = beta * th * sig
    if HAS_LB:
        up_out = lb * _tanh_approx(up * inv_lb)
    else:
        up_out = up
    y16 = (gate_out * up_out).to(tl.bfloat16)
    off = r[:, None].to(tl.int64) * D + c[None, :]
    qv, byte = _mx(y16.to(tl.float32), BR, G, PLANT)
    tl.store(q_ptr + off, qv, mask=m)
    sm = (r < TP)[:, None] & (gi < NKT * 4)[None, :]
    tl.store(s_ptr + _sf_off(r, gi, NKT, PLANT), byte.to(tl.uint8), mask=sm)


def _alloc(T, K, device):
    nkt = (K // 32 + 3) // 4
    tp = (T + 127) // 128 * 128
    q = torch.empty((T, K), device=device, dtype=torch.float8_e4m3fn)
    sf = torch.empty((tp * nkt * 4,), device=device, dtype=torch.uint8)
    return q, sf, nkt, tp


def mgq_covered(x, gate) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and isinstance(gate, torch.Tensor)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape == gate.shape
        and x.is_contiguous()
        and gate.is_contiguous()
        and x.shape[0] > 0
        and x.shape[1] % 256 == 0
    )


def mgq_mxfp8(x, gate, *, br=8, g=16, num_warps=4, plant=0) -> Mxfp8SwizzledInput:  # tile: pqf2a best of 10 (112.6 us at 16384)
    """bf16(x * bf16(sigmoid(gate))) as Mxfp8SwizzledInput; caller checks mgq_covered()."""
    T, K = x.shape
    q, sf, nkt, tp = _alloc(T, K, x.device)
    _mgq_kernel[(triton.cdiv(tp, br), triton.cdiv(K, g * 32))](x, gate, q, sf, T, K, nkt, tp, BR=br, G=g, PLANT=plant,
                                                               num_warps=num_warps)
    return Mxfp8SwizzledInput(q, sf)


def situq_covered(gate_up) -> bool:
    return (
        isinstance(gate_up, torch.Tensor)
        and gate_up.is_cuda
        and gate_up.dtype == torch.bfloat16
        and gate_up.dim() == 2
        and gate_up.shape[0] > 0
        and gate_up.stride(1) == 1
        and gate_up.shape[1] % 512 == 0
    )


_SITU_SCALARS = {}


def _f32(v: float) -> float:
    return struct.unpack("f", struct.pack("f", v))[0]


def _situ_scalars(beta, linear_beta):
    """(beta, 1/beta, has_lb, lb, 1/lb) as the stock host passes them: fp32 values, reciprocals = fp32 1.0f / x (IEEE). Cached."""
    key = (beta, linear_beta)
    v = _SITU_SCALARS.get(key)
    if v is None:
        b = _f32(float(beta))
        has_lb = linear_beta is not None
        lb = _f32(float(linear_beta)) if has_lb else 0.0
        inv_b = float((torch.tensor(1.0, dtype=torch.float32) / torch.tensor(b, dtype=torch.float32)).item())
        inv_lb = float((torch.tensor(1.0, dtype=torch.float32) / torch.tensor(lb, dtype=torch.float32)).item()) if has_lb and lb != 0.0 else 0.0
        v = _SITU_SCALARS[key] = (b, inv_b, has_lb, lb, inv_lb)
    return v


def situq_mxfp8(gate_up, beta: float, linear_beta, *, br=8, g=8, num_warps=4, plant=0) -> Mxfp8SwizzledInput:
    """SiTU-and-mul of gate_up [T, 2D] as Mxfp8SwizzledInput [T, D]; caller checks situq_covered(). beta / linear_beta as SituAndMul
    holds them; their reciprocals are the stock host's fp32 1.0f / x."""
    T, D2 = gate_up.shape
    D = D2 // 2
    q, sf, nkt, tp = _alloc(T, D, gate_up.device)
    b, inv_b, has_lb, lb, inv_lb = _situ_scalars(beta, linear_beta)
    _situq_kernel[(triton.cdiv(tp, br), triton.cdiv(D, g * 32))](gate_up, q, sf, T, D, nkt, tp, gate_up.stride(0), b, inv_b, lb,
                                                                 inv_lb, HAS_LB=has_lb, BR=br, G=g, PLANT=plant, num_warps=num_warps)
    return Mxfp8SwizzledInput(q, sf)


# ---------------- lnq (v0.4): device helpers and kernel verbatim from u_lnq.py 06f6f6f5 (pqf2b pqf2.py 851c3a04) ----------------
@triton.jit
def _asm1(x, OPC: tl.constexpr):
    if OPC == 0:
        r = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=r,r", [x.to(tl.int32, bitcast=True)], dtype=tl.int32,
                                      is_pure=True, pack=1)
    elif OPC == 1:
        r = tl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=r,r", [x.to(tl.int32, bitcast=True)], dtype=tl.int32,
                                      is_pure=True, pack=1)
    elif OPC == 2:
        r = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=r,r", [x.to(tl.int32, bitcast=True)], dtype=tl.int32,
                                      is_pure=True, pack=1)
    else:
        r = tl.inline_asm_elementwise("rsqrt.approx.ftz.f32 $0, $1;", "=r,r", [x.to(tl.int32, bitcast=True)], dtype=tl.int32,
                                      is_pure=True, pack=1)
    return r.to(tl.float32, bitcast=True)


@triton.jit
def _asm2(a, b, OPC: tl.constexpr):
    if OPC == 0:
        r = tl.inline_asm_elementwise("div.full.ftz.f32 $0, $1, $2;", "=r,r,r",
                                      [a.to(tl.int32, bitcast=True), b.to(tl.int32, bitcast=True)], dtype=tl.int32, is_pure=True, pack=1)
    else:
        r = tl.inline_asm_elementwise("div.approx.ftz.f32 $0, $1, $2;", "=r,r,r",
                                      [a.to(tl.int32, bitcast=True), b.to(tl.int32, bitcast=True)], dtype=tl.int32, is_pure=True, pack=1)
    return r.to(tl.float32, bitcast=True)


@triton.jit
def _div(a, b, DV: tl.constexpr):
    # DV 0 div.rn (IEEE), 1 Triton '/', 2 a * rcp.approx.ftz(b), 3 div.full.ftz, 4 div.approx.ftz
    if DV == 0:
        r = libdevice.div_rn(a, b)
    elif DV == 1:
        r = a / b
    elif DV == 2:
        r = a * _asm1(b, 0)
    elif DV == 3:
        r = _asm2(a, b, 0)
    else:
        r = _asm2(a, b, 1)
    return r


@triton.jit
def _rsqrt(x, RV: tl.constexpr):
    # RV 0 rsqrt.approx.ftz, 1 libdevice rsqrt, 2 div.rn(1, sqrt.rn)
    if RV == 0:
        r = _asm1(x, 3)
    elif RV == 1:
        r = libdevice.rsqrt(x)
    else:
        r = libdevice.div_rn(tl.full(x.shape, 1.0, tl.float32), libdevice.sqrt_rn(x))
    return r


# u_lnq's _lnq_kernel; its _mx / _sf_off calls go to this module's helpers with their PLANT fixed at 0 (the same code as u_lnq's
# plant-free helpers). TEST-ONLY plants of this kernel (PLANT != 0; u_lnq numbering): 1 bf16 truncation, 2 rsqrt x (1 + 2^-10),
# 3 rsqrt x (1 + 2^-13), 4 rsqrt x (1 + 2^-7).
@triton.jit
def _lnq_kernel(x_ptr, w_ptr, q_ptr, s_ptr, y_ptr, T, K, NKT, TP, eps, KF,
                BT: tl.constexpr, KP: tl.constexpr, TREE: tl.constexpr, DV: tl.constexpr, RV: tl.constexpr,
                STORE_Y: tl.constexpr, PLANT: tl.constexpr):
    pr = tl.program_id(0)
    r = pr * BT + tl.arange(0, BT)
    c = tl.arange(0, KP)
    gi = tl.arange(0, KP // 32)
    cm = c < K
    m = (r < T)[:, None] & cm[None, :]
    off = r[:, None].to(tl.int64) * K + c[None, :]
    x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
    if TREE == 1:
        a0, a1 = tl.split(tl.reshape(x, (BT, 16, 32, 4, 2)))
        b00, b01 = tl.split(tl.reshape(a0, (BT, 16, 32, 2, 2)))
        b10, b11 = tl.split(tl.reshape(a1, (BT, 16, 32, 2, 2)))
        x0, x4 = tl.split(b00)
        x2, x6 = tl.split(b01)
        x1, x5 = tl.split(b10)
        x3, x7 = tl.split(b11)
        s = x0 * x0
        s = tl.fma(x1, x1, s)
        s = tl.fma(x2, x2, s)
        s = tl.fma(x3, x3, s)
        s = tl.fma(x4, x4, s)
        s = tl.fma(x5, x5, s)
        s = tl.fma(x6, x6, s)
        s = tl.fma(x7, x7, s)
        s = tl.sum(tl.reshape(s, (BT, 16, 2, 16)), axis=2)
        s = tl.sum(tl.reshape(s, (BT, 16, 2, 8)), axis=2)
        s = tl.sum(tl.reshape(s, (BT, 16, 2, 4)), axis=2)
        s = tl.sum(tl.reshape(s, (BT, 16, 2, 2)), axis=2)
        s = tl.sum(s, axis=2)
        s = tl.sum(tl.reshape(s, (BT, 2, 8)), axis=1)
        s = tl.sum(tl.reshape(s, (BT, 2, 4)), axis=1)
        s = tl.sum(tl.reshape(s, (BT, 2, 2)), axis=1)
        tot = tl.sum(s, axis=1)
    else:
        tot = tl.sum(x * x, axis=1)
    dd = tl.full(tot.shape, 1.0, tl.float32) * KF
    if DV == 5:
        v = tl.fma(tot, _asm1(dd, 0), eps)
    else:
        v = _div(tot, dd, DV) + eps
    rr = _rsqrt(v, RV)
    if PLANT == 2:
        rr = rr * 1.0009765625
    elif PLANT == 3:
        rr = rr * 1.0001220703125
    elif PLANT == 4:
        rr = rr * 1.0078125
    w = tl.load(w_ptr + c, mask=cm, other=0.0).to(tl.float32)
    if PLANT == 1:
        yf = (x * rr[:, None]) * w[None, :]
        y16 = (yf.to(tl.int32, bitcast=True) & -65536).to(tl.float32, bitcast=True).to(tl.bfloat16)
    else:
        y16 = ((x * rr[:, None]) * w[None, :]).to(tl.bfloat16)
    if STORE_Y:
        tl.store(y_ptr + off, y16, mask=m)
    qv, byte = _mx(y16.to(tl.float32), BT, KP // 32, 0)
    tl.store(q_ptr + off, qv, mask=m)
    sm = (r < TP)[:, None] & (gi < NKT * 4)[None, :]
    tl.store(s_ptr + _sf_off(r, gi, NKT, 0), byte.to(tl.uint8), mask=sm)


LNQ_K = 3584


def lnq_covered(x, w) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and isinstance(w, torch.Tensor)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.dim() == 2
        and w.dim() == 1
        and x.shape[1] == LNQ_K
        and w.shape[0] == LNQ_K
        and x.shape[0] > 0
        and x.is_contiguous()
        and w.is_contiguous()
    )


def lnq_mxfp8(x, w, eps, *, bt=2, num_warps=4, plant=0) -> Mxfp8SwizzledInput:  # u_lnq lever: TREE 1, DV 0, RV 0, bt 2, nw 4
    """RMSNorm(x) * w (eps) as Mxfp8SwizzledInput [T, 3584]; caller checks lnq_covered(). eps = the norm's variance_epsilon."""
    T, K = x.shape
    q, sf, nkt, tp = _alloc(T, K, x.device)
    _lnq_kernel[(triton.cdiv(tp, bt),)](x, w, q, sf, q, T, K, nkt, tp, float(eps), float(K), BT=bt, KP=4096, TREE=1, DV=0, RV=0,
                                        STORE_Y=False, PLANT=plant, num_warps=num_warps)
    return Mxfp8SwizzledInput(q, sf)
