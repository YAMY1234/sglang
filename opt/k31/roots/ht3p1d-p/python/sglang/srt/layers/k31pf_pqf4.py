# k31pf_pqf4.py v0.4 (prefill-k PFKG356.5, 12-06 PST, Claude Code): v0.3 (e5317c05) with situq_mx4 defaults br 16 / g 8 / num_warps 4 / ftz 4
# (u_sitr2: FTZ=4 exact 6 / 6 cells; u_sitr3 tile sweep at T 16384: FTZ=4 br 16 g 8 nw 4 63.7 us, exact on DENORM 1000, vs 78.7 at br 8 g 8,
# stock pair 83.2). Kernels unchanged.
# k31pf_pqf4.py v0.3 (prefill-k PFKG356.4, 12-06 PST, Claude Code): v0.2 (2565a990) + candidate faster forms of the same FTZ semantics
# (u_sitr: v0.2 FTZ=1 exact but 80.3 us vs v0.1 68.4 at T 16384): FTZ=2 libdevice.mul_rn (ftz if Triton sets nvvm-reflect ftz);
# FTZ=3 IEEE multiplies + explicit sign-preserving flush (|v| < 2^-126 -> 0) of every value a mul.ftz would see or make denormal;
# FTZ=4 mul.ftz asm with scalar operands passed straight (no z + const adds). The default stays FTZ=1 until a unit picks one.
# k31pf_pqf4.py v0.2 (prefill-k PFKG356.4, 12-06 PST, Claude Code): v0.1 (cdcb7d46) + situq FTZ form (FTZ=1, the default): every fp32
# multiply of the SiTU producer is mul.ftz.f32, as the stock kernel's -use_fast_math build (-ftz=true) does; v0.1's form stays as FTZ=0
# (TEST-ONLY: it differs from stock on denormal-range intermediates, upqf4 row 1). mgq unchanged (its one product's denormals are
# flushed by the tail's mul.ftz either way).
# k31pf_pqf4.py v0.1 (prefill-k PFKG356.3, 12-06 PST, Claude Code; plain ASCII; K3.1 campaign, VR200 internal; RIG ONLY until its unit
# u_pqf4 and a K-BOOT pass). MX4F v0.2 producers (DESIGN_MX4Q_1206.md s3): PQF v0.4's mgq / situq math (k31pf_pqf.py 9afcd42f, y16 exact vs
# the stock producers, pqf1a) with an MXFP4 tail whose math is k31_konfp4.py 8efb1adb's _mx4_tail at mx4_quantize's defaults (ROUND 1,
# DENFTZ 1, ZMODE 0, CVT 1, MULM 1, OSCM 0). Output: the consumer's MXFP4 input (E2M1 pairs uint8 [T, K/2], low nibble = even element;
# UE8M0 1-D scales pad128(T) x pad4(K/32), FlashInfer 128x4 swizzled, pad rows byte 0) in the same pass:
#   mgq_mx4:   y = bf16(x * bf16(sigmoid(g)))                                   (stock kimi_k3/mla_output_gate.cuh) -> MLA o_proj
#   situq_mx4: y = bf16(beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb))       (stock kimi_k3/situ_and_mul.cuh)    -> shared down_proj
# _e2m1x8 / _f2i are k31_konfp4.py 8efb1adb's code verbatim (copied so this file imports nothing from the tree).
# No PDL, no memory-sync code. TEST-ONLY plants (PLANT != 0; served code never sets them): 1 nibble order swapped, 2 stored scale byte + 1,
# 3 scale stored one row off, 4 mul.rn instead of mul.ftz, 5 sign dropped before the E2M1 cvt.
import struct

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # older Triton
    from triton.language.extra.cuda import libdevice

PQF4_VERSION = "v0.4"
FLT_MIN = 1.1754943508222875e-38  # 2^-126
INV6 = struct.unpack("<f", struct.pack("<I", 0x3E2AAAAB))[0]  # fp32(1 / 6), the multiplier fp4_quantize applies to the block amax


@triton.jit
def _f2i(v):
    return v.to(tl.int32, bitcast=True)


@triton.jit
def _e2m1x8(v, R: tl.constexpr, C: tl.constexpr, SWAP: tl.constexpr):
    """v [R, C] fp32 -> [R, C // 8] int32: byte k of each word holds elements 2k (low nibble) and 2k + 1 (high nibble)."""
    v5 = tl.reshape(v, (R, C // 8, 2, 2, 2))  # element e = 4 * b2 + 2 * b1 + b0 -> dims (b2, b1, b0)
    a0, a1 = tl.split(v5)  # b0 = 0 / 1
    a00, a01 = tl.split(a0)  # b1 = 0 / 1 (b0 = 0)
    a10, a11 = tl.split(a1)  # b1 = 0 / 1 (b0 = 1)
    e0, e4 = tl.split(a00)
    e2, e6 = tl.split(a01)
    e1, e5 = tl.split(a10)
    e3, e7 = tl.split(a11)
    if SWAP:  # TEST-ONLY (PLANT 1): element 2k in the high nibble
        e0, e1, e2, e3, e4, e5, e6, e7 = e1, e0, e3, e2, e5, e4, e7, e6
    return tl.inline_asm_elementwise(
        "{ .reg .b8 kb0, kb1, kb2, kb3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 kb0, $2, $1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 kb1, $4, $3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 kb2, $6, $5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 kb3, $8, $7;\n"
        "mov.b32 $0, {kb0, kb1, kb2, kb3}; }",
        "=r,r,r,r,r,r,r,r,r",
        [_f2i(e0), _f2i(e1), _f2i(e2), _f2i(e3), _f2i(e4), _f2i(e5), _f2i(e6), _f2i(e7)],
        dtype=tl.int32, is_pure=True, pack=1)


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
def _mulz(a, b):
    """mul.ftz.f32 of two same-shape fp32 tensors (denormal inputs and results -> sign-preserving zero)."""
    return tl.inline_asm_elementwise("mul.ftz.f32 $0, $1, $2;", "=r,r,r", [_f2i(a), _f2i(b)], dtype=tl.int32, is_pure=True,
                                     pack=1).to(tl.float32, bitcast=True)


@triton.jit
def _fz(v):
    """Sign-preserving flush of fp32 denormals (|v| < 2^-126 -> +-0), as .ftz does to an operand or a result."""
    return tl.where(tl.abs(v) < 1.1754943508222875e-38, v * 0.0, v)


@triton.jit
def _mx4(yf, inv6, BR: tl.constexpr, G: tl.constexpr, PLANT: tl.constexpr):
    """y [BR, G * 32] fp32 (BF16 values) -> (E2M1 words int32 [BR, G * 4], UE8M0 bytes int32 [BR, G]); _mx4_tail's math."""
    y3 = tl.reshape(yf, (BR, G, 32))
    amax = tl.max(tl.abs(y3), axis=2)
    s = amax * inv6
    bits = s.to(tl.int32, bitcast=True)
    ex = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    byte = tl.where(ex == 0, ex * 0, ex + (mant != 0).to(tl.int32))  # round up; denormal s -> 0 (DENFTZ)
    byte = tl.minimum(byte, 254)
    osc = tl.where(byte == 0, 0, (254 - byte) << 23).to(tl.float32, bitcast=True)  # 2^(127 - byte); byte 0 / 254 -> 0.0
    ob = tl.broadcast_to(osc[:, :, None], (BR, G, 32))
    if PLANT == 4:  # TEST-ONLY: no ftz
        v3 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=r,r,r", [_f2i(y3), _f2i(ob)], dtype=tl.int32, is_pure=True,
                                       pack=1).to(tl.float32, bitcast=True)
    else:
        v3 = tl.inline_asm_elementwise("mul.ftz.f32 $0, $1, $2;", "=r,r,r", [_f2i(y3), _f2i(ob)], dtype=tl.int32, is_pure=True,
                                       pack=1).to(tl.float32, bitcast=True)
    v = tl.reshape(v3, (BR, G * 32))
    if PLANT == 5:  # TEST-ONLY: sign dropped
        v = tl.abs(v)
    return _e2m1x8(v, BR, G * 32, PLANT == 1), byte


@triton.jit
def _store4(q_ptr, s_ptr, w, byte, r, cw, gi, T, K, NKT, TP, PLANT: tl.constexpr):
    kw = K // 8
    tl.store(q_ptr + r[:, None].to(tl.int64) * kw + cw[None, :], w, mask=(r < T)[:, None] & (cw < kw)[None, :])
    if PLANT == 2:  # TEST-ONLY: stored scale byte + 1
        byte = byte + 1
    rr = r
    if PLANT == 3:  # TEST-ONLY: scale stored one row off (inside its 128-row tile)
        rr = tl.where(r % 128 == 127, r - 127, r + 1)
    o = (((rr // 128)[:, None].to(tl.int64) * NKT + (gi // 4)[None, :]) * 512 + (rr % 32)[:, None] * 16
         + ((rr % 128) // 32)[:, None] * 4 + (gi % 4)[None, :])
    tl.store(s_ptr + o, byte.to(tl.uint8), mask=(r < TP)[:, None] & (gi < NKT * 4)[None, :])


@triton.jit
def _mgq4_kernel(x_ptr, g_ptr, q_ptr, s_ptr, T, K, NKT, TP, inv6, BR: tl.constexpr, G: tl.constexpr, PLANT: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    r = pr * BR + tl.arange(0, BR)
    c = pc * (G * 32) + tl.arange(0, G * 32)
    gi = pc * G + tl.arange(0, G)
    cw = pc * (G * 4) + tl.arange(0, G * 4)
    m = (r < T)[:, None] & (c < K)[None, :]
    off = r[:, None].to(tl.int64) * K + c[None, :]
    x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + off, mask=m, other=0.0).to(tl.float32)
    d = 1.0 + libdevice.exp(-g)  # PQF mgq: precise expf, div.full, bf16 round of the sigmoid, then the multiply
    sg = tl.full(d.shape, 1.0, tl.float32) / d
    y16 = (x * sg.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    w, byte = _mx4(y16.to(tl.float32), inv6, BR, G, PLANT)
    _store4(q_ptr, s_ptr, w, byte, r, cw, gi, T, K, NKT, TP, PLANT)


@triton.jit
def _situq4_kernel(in_ptr, q_ptr, s_ptr, T, D, NKT, TP, stride_row, beta, inv_beta, lb, inv_lb, inv6, HAS_LB: tl.constexpr,
                   BR: tl.constexpr, G: tl.constexpr, PLANT: tl.constexpr, FTZ: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    r = pr * BR + tl.arange(0, BR)
    c = pc * (G * 32) + tl.arange(0, G * 32)
    gi = pc * G + tl.arange(0, G)
    cw = pc * (G * 4) + tl.arange(0, G * 4)
    m = (r < T)[:, None] & (c < D)[None, :]
    base = in_ptr + r[:, None].to(tl.int64) * stride_row + c[None, :]
    gt = tl.load(base, mask=m, other=0.0).to(tl.float32)
    up = tl.load(base + D, mask=m, other=0.0).to(tl.float32)
    if FTZ == 2:  # v0.3 candidate: libdevice fmul_rn (nvvm-reflect ftz decides whether it is mul.rn.ftz)
        sig = tl.full(gt.shape, 1.0, tl.float32) / (1.0 + _ex2_ftz(-gt * 1.4426950408889634))  # ex2.approx.ftz flushes a denormal input: same as a ftz multiply here
        gate_out = libdevice.mul_rn(libdevice.mul_rn(beta, _tanh_approx(libdevice.mul_rn(gt, inv_beta))), sig)
        if HAS_LB:
            up_out = libdevice.mul_rn(lb, _tanh_approx(libdevice.mul_rn(up, inv_lb)))
        else:
            up_out = up
        y16 = libdevice.mul_rn(gate_out, up_out).to(tl.bfloat16)
    elif FTZ == 3:  # v0.3 candidate: IEEE math + explicit flushes where a mul.ftz differs (denormal operand or result)
        sig = _fz(tl.full(gt.shape, 1.0, tl.float32) / (1.0 + _ex2_ftz(-gt * 1.4426950408889634)))
        th = _fz(_tanh_approx(_fz(gt * inv_beta)))
        gate_out = _fz((beta * th) * sig)
        if HAS_LB:
            up_out = lb * _fz(_tanh_approx(_fz(up * inv_lb)))
        else:
            up_out = _fz(up)
        y16 = _fz(gate_out * up_out).to(tl.bfloat16)
    elif FTZ == 4:  # v0.3 candidate: v0.2's mul.ftz asm, scalar operands broadcast by inline_asm_elementwise
        sig = tl.full(gt.shape, 1.0, tl.float32) / (1.0 + _ex2_ftz(-gt * 1.4426950408889634))  # ex2.approx.ftz flushes a denormal input: same as a ftz multiply here
        gate_out = _mulz(_mulz(beta, _tanh_approx(_mulz(gt, inv_beta))), sig)
        if HAS_LB:
            up_out = _mulz(lb, _tanh_approx(_mulz(up, inv_lb)))
        else:
            up_out = up
        y16 = _mulz(gate_out, up_out).to(tl.bfloat16)
    elif FTZ:  # v0.2: stock's -use_fast_math arithmetic (mul.ftz everywhere; ex2.approx.ftz; div as v0.1, its result only feeds mul.ftz)
        z = tl.zeros(gt.shape, tl.float32)
        sig = tl.full(gt.shape, 1.0, tl.float32) / (1.0 + _ex2_ftz(_mulz(-gt, z + 1.4426950408889634)))
        gate_out = _mulz(_mulz(z + beta, _tanh_approx(_mulz(gt, z + inv_beta))), sig)
        if HAS_LB:
            up_out = _mulz(z + lb, _tanh_approx(_mulz(up, z + inv_lb)))
        else:
            up_out = up
        y16 = _mulz(gate_out, up_out).to(tl.bfloat16)
    else:  # v0.1 form (TEST-ONLY now): IEEE mul.rn, denormal intermediates kept
        sig = tl.full(gt.shape, 1.0, tl.float32) / (1.0 + _ex2_ftz(-gt * 1.4426950408889634))  # PQF situq forms
        gate_out = beta * _tanh_approx(gt * inv_beta) * sig
        if HAS_LB:
            up_out = lb * _tanh_approx(up * inv_lb)
        else:
            up_out = up
        y16 = (gate_out * up_out).to(tl.bfloat16)
    w, byte = _mx4(y16.to(tl.float32), inv6, BR, G, PLANT)
    _store4(q_ptr, s_ptr, w, byte, r, cw, gi, T, D, NKT, TP, PLANT)


def _alloc4(T, K, device):
    nkt = (K // 32 + 3) // 4
    tp = (T + 127) // 128 * 128
    q = torch.empty((T, K // 2), device=device, dtype=torch.uint8)
    sf = torch.empty((tp * nkt * 4,), device=device, dtype=torch.uint8)
    return q, sf, nkt, tp


def mgq4_covered(x, gate) -> bool:
    return (
        isinstance(x, torch.Tensor) and isinstance(gate, torch.Tensor) and x.is_cuda and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16 and x.dim() == 2 and x.shape == gate.shape and x.is_contiguous() and gate.is_contiguous()
        and x.shape[0] > 0 and x.shape[1] % 256 == 0
    )


def mgq_mx4(x, gate, *, br=8, g=16, num_warps=4, plant=0):
    """(q, sf) = MXFP4 of bf16(x * bf16(sigmoid(gate))); caller checks mgq4_covered()."""
    T, K = x.shape
    q, sf, nkt, tp = _alloc4(T, K, x.device)
    _mgq4_kernel[(triton.cdiv(tp, br), triton.cdiv(K, g * 32))](x, gate, q.view(torch.int32), sf, T, K, nkt, tp, INV6, BR=br, G=g,
                                                                PLANT=plant, num_warps=num_warps)
    return q, sf


def situq4_covered(gate_up) -> bool:
    return (
        isinstance(gate_up, torch.Tensor) and gate_up.is_cuda and gate_up.dtype == torch.bfloat16 and gate_up.dim() == 2
        and gate_up.shape[0] > 0 and gate_up.stride(1) == 1 and gate_up.shape[1] % 512 == 0
    )


_SITU_SCALARS = {}


def _f32(v: float) -> float:
    return struct.unpack("f", struct.pack("f", v))[0]


def _situ_scalars(beta, linear_beta):
    """(beta, 1/beta, has_lb, lb, 1/lb) as the stock host passes them (PQF v0.4 verbatim): fp32 values, reciprocals fp32 1.0f / x."""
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


def situq_mx4(gate_up, beta: float, linear_beta, *, br=16, g=8, num_warps=4, plant=0, ftz=4):
    """(q, sf) = MXFP4 of SiTU-and-mul(gate_up [T, 2D]) [T, D]; caller checks situq4_covered(). ftz=0 is TEST-ONLY (v0.1 form)."""
    T, D2 = gate_up.shape
    D = D2 // 2
    q, sf, nkt, tp = _alloc4(T, D, gate_up.device)
    b, inv_b, has_lb, lb, inv_lb = _situ_scalars(beta, linear_beta)
    _situq4_kernel[(triton.cdiv(tp, br), triton.cdiv(D, g * 32))](gate_up, q.view(torch.int32), sf, T, D, nkt, tp, gate_up.stride(0), b,
                                                                  inv_b, lb, inv_lb, INV6, HAS_LB=has_lb, BR=br, G=g, PLANT=plant,
                                                                  FTZ=int(ftz), num_warps=num_warps)
    return q, sf
