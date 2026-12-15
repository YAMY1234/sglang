# wkda WKDAR165.20 KONF-P4 v0.2 (12-02 PST, Claude Code; plain ASCII; K3.1 campaign, VR200 internal; RIG ONLY until U-KONFP4U passes).
# v0.2 = v0.1 (4d3f832c, KONF4X2 / KONF4X3) with: (a) the defaults set to the tail KONF4X2 chose (cvt 1, mulm 1, oscm 0) and inv6 defaulting
# to fp32(1/6) = 0x3e2aaaab, so callers pass no tail flags; (b) a TEST-ONLY constexpr PLANT (0 = off; served code never sets it):
# 1 eps x 10, 2 gate of the next head, 3 nibble order swapped, 4 stored scale byte + 1, 5 scale stored one row off, 6 no ftz in the
# y x outputScale multiply (mul.rn), 7 sign dropped before the cvt. Kernel code with PLANT 0 is v0.1's code.
# v0.0 (ada54a59, kept beside this file as k31_konfp4_v00.py for a control arm) = KONF-P v0.3's pass + an MXFP4 tail whose E2M1 encode was a
# 7-deep compare-select chain (168.1 us at T 16384, M). v0.1 moves the tail into one helper shared by two kernels:
#   _k31_konfp4_kernel: o_norm (KONF-P v0.3 body, unchanged) + MXFP4 tail;
#   _k31_mx4q_kernel:  quantize-only (BF16 y [R, K] in -> q, sf), the same tail, for checking the tail alone on designed blocks.
# Tail switches (constexpr): CVT 0 = v0.0 where-chain, 1 = hardware cvt.rn.satfinite.e2m1x2.f32 (inline PTX, 4 bytes per asm, the
# TRT-LLM fp32_vec_to_e2m1 form: element 2k in the low nibble); MULM 0 = Triton multiply, 1 = mul.ftz.f32, 2 = mul.rn.f32 (y * outputScale);
# OSCM 0 = outputScale built from the byte's bits (2^(127 - byte); byte 0 -> 0.0, byte 254 -> 0.0), 1 = rcp.approx.ftz.f32 of the float
# whose bits are byte << 23 (byte 0 -> 0.0 -> outputScale 0). Scale byte: unchanged from v0.0 (ROUND / DENFTZ).
# No PDL, no memory-sync code. Probe-only: served code never imports this file.
import struct

import torch
import triton
import triton.language as tl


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
    if SWAP:  # TEST-ONLY (PLANT 3): element 2k in the high nibble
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
def _mx4_tail(yf, q, q32, sf, o_r, m_r, tile, kk, h, j, inv6, NKT, BT: tl.constexpr, D: tl.constexpr, ROUND: tl.constexpr,
              DENFTZ: tl.constexpr, ZMODE: tl.constexpr, SIGNZ: tl.constexpr, NANC: tl.constexpr, HI_FIRST: tl.constexpr,
              CVT: tl.constexpr, MULM: tl.constexpr, OSCM: tl.constexpr, PLANT: tl.constexpr):
    y3 = tl.reshape(yf, (BT, D // 32, 32))
    amax = tl.max(tl.abs(y3), axis=2)
    s = amax * inv6
    bits = s.to(tl.int32, bitcast=True)
    ex = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if ROUND == 1:
        b_norm = ex + (mant != 0).to(tl.int32)
        if DENFTZ:
            b_den = ex * 0
        else:
            b_den = (mant > 0x400000).to(tl.int32)
        byte = tl.where(ex == 0, b_den, b_norm)
    else:
        byte = ex
    byte = tl.minimum(byte, 254)
    if OSCM == 0:
        osc = tl.where(byte == 0, ZMODE * 0x7F800000, (254 - byte) << 23).to(tl.float32, bitcast=True)
    else:
        sfv = (byte << 23).to(tl.float32, bitcast=True)
        r = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=r,r", [_f2i(sfv)], dtype=tl.int32, is_pure=True, pack=1)
        osc = tl.where(byte == 0, 0.0, r.to(tl.float32, bitcast=True))
    ob = tl.broadcast_to(osc[:, :, None], (BT, D // 32, 32))
    if MULM == 0 and PLANT != 6:
        v3 = y3 * ob
    elif MULM == 1 and PLANT != 6:
        v3 = tl.inline_asm_elementwise("mul.ftz.f32 $0, $1, $2;", "=r,r,r", [_f2i(y3), _f2i(ob)], dtype=tl.int32, is_pure=True,
                                       pack=1).to(tl.float32, bitcast=True)
    else:
        v3 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=r,r,r", [_f2i(y3), _f2i(ob)], dtype=tl.int32, is_pure=True,
                                       pack=1).to(tl.float32, bitcast=True)
    v = tl.reshape(v3, (BT, D))
    if PLANT == 7:  # TEST-ONLY: sign dropped
        v = tl.abs(v)
    if CVT == 0:
        a = tl.abs(v)
        code = tl.where(a <= 0.25, 0, tl.where(a < 0.75, 1, tl.where(a <= 1.25, 2, tl.where(a < 1.75, 3, tl.where(a <= 2.5, 4, tl.where(
            a < 3.5, 5, tl.where(a <= 5.0, 6, 7)))))))
        code = tl.where(a != a, NANC, code)
        sgn = (v.to(tl.int32, bitcast=True) >> 31) & 1
        if SIGNZ == 0:
            sgn = tl.where(code == 0, 0, sgn)
        nib = code | (sgn << 3)
        lo, hi = tl.split(tl.reshape(nib, (BT, D // 2, 2)))
        if HI_FIRST:
            pk = hi | (lo << 4)
        else:
            pk = lo | (hi << 4)
        o_h = tl.arange(0, D // 2)
        tl.store(q + o_r[:, None].to(tl.int64) * (D // 2) + o_h[None, :], pk.to(tl.uint8), mask=m_r[:, None])
    else:
        w = _e2m1x8(v, BT, D, PLANT == 3)
        o_w = tl.arange(0, D // 8)
        tl.store(q32 + o_r[:, None].to(tl.int64) * (D // 8) + o_w[None, :], w, mask=m_r[:, None])
    col = tl.arange(0, D // 32)
    sbase = (tile.to(tl.int64) * NKT + h) * 512 + kk * (BT * 4)
    if PLANT == 4:  # TEST-ONLY: stored scale byte + 1
        byte = byte + 1
    if PLANT == 5:  # TEST-ONLY: scale stored one row off
        jj = (j + 1) % BT
    else:
        jj = j
    tl.store(sf + sbase + jj[:, None] * 4 + col[None, :], byte.to(tl.uint8))


@triton.jit
def _k31_konfp4_kernel(x, g, w, q, q32, sf, ydbg, eps, inv6, T, stride_g_tok, stride_g_head, NKT,
                       H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, STORE_Y: tl.constexpr, ROUND: tl.constexpr,
                       DENFTZ: tl.constexpr, ZMODE: tl.constexpr, SIGNZ: tl.constexpr, NANC: tl.constexpr, HI_FIRST: tl.constexpr,
                       CVT: tl.constexpr, MULM: tl.constexpr, OSCM: tl.constexpr, PLANT: tl.constexpr):
    o_d = tl.arange(0, D)
    m_d = o_d < D
    j = tl.arange(0, BT)
    i = tl.program_id(0)
    h = tl.program_id(1)
    tile = i // (128 // BT)
    kk = i % (128 // BT)
    tok = tile * 128 + kk * (BT // 4) + j // 4 + 32 * (j % 4)
    o_r = tok * H + h
    m_r = tok < T
    xp = x + o_r[:, None].to(tl.int64) * D + o_d[None, :]
    mk = m_r[:, None] & m_d[None, :]
    b_x = tl.load(xp, mask=mk, other=0.0).to(tl.float32)
    b_xbar = tl.where(m_d[None, :], b_x, 0.0)
    if PLANT == 2:  # TEST-ONLY: gate of the next head
        hg = (h + 1) % H
    else:
        hg = h
    g_off = tok.to(tl.int64) * stride_g_tok + hg * stride_g_head
    b_g = tl.load(g + g_off[:, None] + o_d[None, :], mask=mk, other=0.0).to(tl.float32)
    sq = b_xbar * b_xbar
    p16 = tl.sum(tl.reshape(sq, (BT, 16, 8)), axis=2)
    p8 = tl.sum(tl.reshape(p16, (BT, 2, 8)), axis=1)
    p4 = tl.sum(tl.reshape(p8, (BT, 2, 4)), axis=1)
    p2 = tl.sum(tl.reshape(p4, (BT, 2, 2)), axis=1)
    b_var = tl.sum(p2, axis=1) / D
    if PLANT == 1:  # TEST-ONLY: wrong eps
        b_rstd = 1 / tl.sqrt(b_var + eps * 10.0)
    else:
        b_rstd = 1 / tl.sqrt(b_var + eps)
    b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
    b_y = b_x * b_rstd[:, None]
    b_y = b_y * b_w[None, :]
    e1 = 1 + tl.exp(-b_g)
    r = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=r,r", [e1.to(tl.int32, bitcast=True)], dtype=tl.int32,
                                  is_pure=True, pack=1)
    b_y = b_y * r.to(tl.float32, bitcast=True)
    y16 = b_y.to(tl.bfloat16)
    if STORE_Y:
        tl.store(ydbg + o_r[:, None].to(tl.int64) * D + o_d[None, :], y16, mask=m_r[:, None])
    _mx4_tail(y16.to(tl.float32), q, q32, sf, o_r, m_r, tile, kk, h, j, inv6, NKT, BT, D, ROUND, DENFTZ, ZMODE, SIGNZ, NANC,
              HI_FIRST, CVT, MULM, OSCM, PLANT)


@triton.jit
def _k31_mx4q_kernel(y, q, q32, sf, inv6, T, NKT, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, ROUND: tl.constexpr,
                     DENFTZ: tl.constexpr, ZMODE: tl.constexpr, SIGNZ: tl.constexpr, NANC: tl.constexpr, HI_FIRST: tl.constexpr,
                     CVT: tl.constexpr, MULM: tl.constexpr, OSCM: tl.constexpr, PLANT: tl.constexpr):
    o_d = tl.arange(0, D)
    j = tl.arange(0, BT)
    i = tl.program_id(0)
    h = tl.program_id(1)
    tile = i // (128 // BT)
    kk = i % (128 // BT)
    tok = tile * 128 + kk * (BT // 4) + j // 4 + 32 * (j % 4)
    o_r = tok * H + h
    m_r = tok < T
    yv = tl.load(y + o_r[:, None].to(tl.int64) * D + o_d[None, :], mask=m_r[:, None], other=0.0).to(tl.float32)
    _mx4_tail(yv, q, q32, sf, o_r, m_r, tile, kk, h, j, inv6, NKT, BT, D, ROUND, DENFTZ, ZMODE, SIGNZ, NANC, HI_FIRST, CVT, MULM,
              OSCM, PLANT)


# fp32(1 / 6): the multiplier fp4_quantize applies to the block amax (0x3e2aaaab; KONF4X META, M)
INV6 = struct.unpack("<f", struct.pack("<I", 0x3E2AAAAB))[0]


def _flags(round_up, denftz, zmode, signz, nanc, hi_first, cvt, mulm, oscm, plant):
    assert int(plant) in range(8), plant
    return dict(ROUND=int(round_up), DENFTZ=int(denftz), ZMODE=int(zmode), SIGNZ=int(signz), NANC=int(nanc), HI_FIRST=int(hi_first),
                CVT=int(cvt), MULM=int(mulm), OSCM=int(oscm), PLANT=int(plant))


def konfp4_norm_mxfp4(x, g, weight, eps, inv6=INV6, *, store_y=False, bt=32, num_warps=4, round_up=1, denftz=1, zmode=0, signz=1,
                      nanc=7, hi_first=0, cvt=1, mulm=1, oscm=0, plant=0):
    """o_norm + MXFP4 quantize in one pass (probe form). x: BF16 o [..., H, D] with D 128; g: the gate [..., T, H, D] (strided column
    slice is fine). Returns (q [T, H * D / 2] uint8, sf 1-D uint8 pad128(T) * pad4(H * D / 32), y or None)."""
    H, D = x.shape[-2], x.shape[-1]
    assert D == 128 and bt in (16, 32, 64, 128) and x.dtype == torch.bfloat16 and weight.shape == (D,)
    x2 = x.reshape(-1, D)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    R = x2.shape[0]
    T = R // H
    if g.dim() >= 3 and g.shape[-1] == D and g.shape[-2] == H and g.stride(-1) == 1 and g.stride(-2) == D and all(
            n == 1 for n in g.shape[:-3]):
        g2, s_tok, s_head = g, g.stride(-3), g.stride(-2)
    else:
        g2 = g.reshape(-1, D).contiguous()
        s_tok, s_head = H * D, D
    cols = H * D // 32
    nkt = (cols + 3) // 4
    assert nkt * 4 == cols
    tp = (T + 127) // 128 * 128
    q = torch.empty((T, H * D // 2), device=x.device, dtype=torch.uint8)
    sf = torch.empty((tp * nkt * 4,), device=x.device, dtype=torch.uint8)
    y = torch.empty((R, D), device=x.device, dtype=torch.bfloat16) if store_y else q
    _k31_konfp4_kernel[(tp // bt, H)](
        x2, g2, weight, q, q.view(torch.int32), sf, y, float(eps), float(inv6), T, s_tok, s_head, nkt,
        H=H, D=D, BT=bt, STORE_Y=store_y, num_warps=num_warps,
        **_flags(round_up, denftz, zmode, signz, nanc, hi_first, cvt, mulm, oscm, plant))
    return q, sf, (y if store_y else None)


def mx4_quantize(y2d, inv6=INV6, *, bt=32, num_warps=4, round_up=1, denftz=1, zmode=0, signz=1, nanc=7, hi_first=0, cvt=1, mulm=1, oscm=0,
                 plant=0):
    """quantize-only: y2d BF16 [T, K] (K % 128 == 0, contiguous) -> (q [T, K / 2] uint8, sf 1-D uint8, 128x4 swizzled)."""
    T, K = y2d.shape
    D = 128
    H = K // D
    assert H * D == K and y2d.dtype == torch.bfloat16 and y2d.is_contiguous()
    cols = K // 32
    nkt = (cols + 3) // 4
    assert nkt * 4 == cols
    tp = (T + 127) // 128 * 128
    q = torch.empty((T, K // 2), device=y2d.device, dtype=torch.uint8)
    sf = torch.empty((tp * nkt * 4,), device=y2d.device, dtype=torch.uint8)
    _k31_mx4q_kernel[(tp // bt, H)](y2d, q, q.view(torch.int32), sf, float(inv6), T, nkt, H=H, D=D, BT=bt, num_warps=num_warps,
                                    **_flags(round_up, denftz, zmode, signz, nanc, hi_first, cvt, mulm, oscm, plant))
    return q, sf
