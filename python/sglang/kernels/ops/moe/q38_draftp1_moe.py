"""DRAFTP1 M1: the MTP draft's routed FP8 MoE at 1-4 rows in two launches (TEP / EP, DeepSeek-FP8 128 x 128 experts).

Served chain: per_token_group_quant -> routingCustom -> FC1 bmm (10 CTAs per local expert, 327 KB each) ->
activationDeepSeek -> FC2 bmm -> finalize (or D6's fused finalize all-reduce): ~19 us from the router GEMM's end at 1 row.

K1 (grid T x 10 slots x 5 column blocks x 8): each CTA re-derives its token's top-10 from the bf16 logits (ties to the
lower index, as routingCustom), exits if its slot's expert is not local, quantizes x per 128 (per_token_group_quant's
formulas) and computes 16 first-half + 16 second-half FC1 rows over the full K with mma.sync e4m3 (fp32 per 128-K block,
then times both block scales). The last of the 8 CTAs of a 128-column block quantizes the FC1 output per 128 columns to
E4M3 (amax / 448), dequantizes, takes silu(second half) * first half and requantizes per 128 (activationDeepSeek's
formulas). The (slot 0, block 0, part 0) CTA writes the token's expert ids and bf16 softmax weights.
K2 (grid T x 80): FC2 of every local slot for 32 output rows. Finalized mode: bf16 per slot, then sum_k fma(w_k, y_k) in
slot order (finalizeKernel's formula) -> out [T, 2560] bf16. Deferred mode (D6): bf16 per slot into gemm2_out[t * 10 + k]
with expanded_idx_to_permuted_idx = t * 10 + k (-1 when not local), FlashInfer's do_finalize=False ABI.

Same E4M3 weights, activations and intermediate and the same scale formulas; only the fp32 summation order inside the
dot products differs (Q2). Both kernels wait on griddepcontrol before any read (HANG1 rule), so a short in-server head
start costs nothing. Key SGLANG_Q38_DRAFTP1_MOE (flashinfer_trtllm.py site 3)."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

H, I, E, LE, TOPK, G1 = 2560, 640, 512, 128, 10, 8
MAX_T = 6  # MTP extend at k3/k4/k5 = 4/5/6 rows; the kernels are row-generic (grids scale with T)
K2_ROWS = 32  # FC2 output rows per K2 CTA
FLT_MIN = 1.1754943508222875e-38


def _ir(x, cls, loc, ip):
    return cls(x).ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, cons, loc, ip, side=False):
    return llvm.inline_asm(ret, args, text, cons, has_side_effects=side, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def _unpack(res, ty, cls, n, loc, ip):
    return [cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n)]


@dsl_user_op
def ldg_nc16(addr, *, loc=None, ip=None):  # static weights
    r = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_ir(addr, Int64, loc, ip)],
             "ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip, side=True)
    return _unpack(r, T.i32(), Int32, 4, loc, ip)


@dsl_user_op
def ldg_cg16(addr, *, loc=None, ip=None):  # data written upstream (read after griddepcontrol.wait)
    r = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_ir(addr, Int64, loc, ip)],
             "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip, side=True)
    return _unpack(r, T.i32(), Int32, 4, loc, ip)


@dsl_user_op
def ldg_cg32(addr, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_ir(addr, Int64, loc, ip)], "ld.global.cg.b32 $0, [$1];", "=r,l", loc, ip, side=True))


@dsl_user_op
def ldg_cgf(addr, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(addr, Int64, loc, ip)], "ld.global.cg.f32 $0, [$1];", "=f,l", loc, ip,
                        side=True))


@dsl_user_op
def ldg_ncf(addr, *, loc=None, ip=None):  # static scales
    return Float32(_asm(T.f32(), [_ir(addr, Int64, loc, ip)], "ld.global.nc.f32 $0, [$1];", "=f,l", loc, ip,
                        side=True))


@dsl_user_op
def stg_f32(addr, v, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(addr, Int64, loc, ip), _ir(v, Float32, loc, ip)],
         "{ st.global.f32 [$1], $2; mov.u32 $0, 0; }", "=r,l,f", loc, ip, side=True)


@dsl_user_op
def stg_b32(addr, v, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(addr, Int64, loc, ip), _ir(v, Int32, loc, ip)],
         "{ st.global.b32 [$1], $2; mov.u32 $0, 0; }", "=r,l,r", loc, ip, side=True)


@dsl_user_op
def stg_b16(addr, v, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(addr, Int64, loc, ip), _ir(v, Int32, loc, ip)],
         "{ .reg .b16 t; cvt.u16.u32 t, $2; st.global.b16 [$1], t; mov.u32 $0, 0; }", "=r,l,r", loc, ip, side=True)


@dsl_user_op
def stg_b8(addr, v, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(addr, Int64, loc, ip), _ir(v, Int32, loc, ip)],
         "{ .reg .b16 t; cvt.u16.u32 t, $2; st.global.b8 [$1], t; mov.u32 $0, 0; }", "=r,l,r", loc, ip, side=True)


@dsl_user_op
def atom_add_acqrel(addr, v, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_ir(addr, Int64, loc, ip), _ir(v, Int32, loc, ip)],
                      "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;", "=r,l,r", loc, ip, side=True))


@dsl_user_op
def fence_acqrel(*, loc=None, ip=None):
    _asm(T.i32(), [], "{ fence.acq_rel.gpu; mov.u32 $0, 0; }", "=r", loc, ip, side=True)


@dsl_user_op
def redux_max_u32(v, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_ir(v, Int32, loc, ip)], "redux.sync.max.u32 $0, $1, 0xffffffff;", "=r,r", loc, ip,
                      side=True))


@dsl_user_op
def umax(a, b, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_ir(a, Int32, loc, ip), _ir(b, Int32, loc, ip)], "max.u32 $0, $1, $2;", "=r,r,r",
                      loc, ip))


@dsl_user_op
def mma_e4m3(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    r = _asm(llvm.StructType.get_literal([T.f32()] * 4),
             [_ir(v, Int32, loc, ip) for v in (a0, a1, a2, a3, b0, b1)]
             + [_ir(v, Float32, loc, ip) for v in (c0, c1, c2, c3)],
             "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, "
             "{$8, $9}, {$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", loc, ip)
    return _unpack(r, T.f32(), Float32, 4, loc, ip)


@dsl_user_op
def e4m3_f32(code, *, loc=None, ip=None):  # the low byte, exact
    return Float32(_asm(T.f32(), [_ir(code, Int32, loc, ip)],
                        "{ .reg .b16 p, a, b; .reg .b32 t; cvt.u16.u32 p, $1; cvt.rn.f16x2.e4m3x2 t, p; "
                        "mov.b32 {a, b}, t; cvt.f32.f16 $0, a; }", "=f,r", loc, ip))


@dsl_user_op
def f32x4_e4m3x4(f0, f1, f2, f3, *, loc=None, ip=None):  # f0 -> byte 0, satfinite RN
    return Int32(_asm(T.i32(), [_ir(v, Float32, loc, ip) for v in (f0, f1, f2, f3)],
                      "{ .reg .b16 l, h; cvt.rn.satfinite.e4m3x2.f32 l, $2, $1; "
                      "cvt.rn.satfinite.e4m3x2.f32 h, $4, $3; mov.b32 $0, {l, h}; }", "=r,f,f,f,f", loc, ip))


@dsl_user_op
def f32_e4m3(f, *, loc=None, ip=None):  # satfinite RN code in the low byte
    return Int32(_asm(T.i32(), [_ir(f, Float32, loc, ip)],
                      "{ .reg .b16 l; .reg .f32 z; mov.f32 z, 0f00000000; cvt.rn.satfinite.e4m3x2.f32 l, z, $1; "
                      "cvt.u32.u16 $0, l; }", "=r,f", loc, ip))


@dsl_user_op
def bf16x2_f32(word, *, loc=None, ip=None):  # low half -> [0]
    r = _asm(llvm.StructType.get_literal([T.f32()] * 2), [_ir(word, Int32, loc, ip)],
             "{ .reg .b32 t; shl.b32 t, $2, 16; mov.b32 $0, t; and.b32 t, $2, 0xffff0000; mov.b32 $1, t; }",
             "=f,=f,r", loc, ip)
    return _unpack(r, T.f32(), Float32, 2, loc, ip)


@dsl_user_op
def bf16_rn(f, *, loc=None, ip=None):  # round to bf16, back to f32
    return Float32(_asm(T.f32(), [_ir(f, Float32, loc, ip)],
                        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }", "=f,f", loc, ip))


@dsl_user_op
def bf16_bits(f, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_ir(f, Float32, loc, ip)],
                      "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.u32.u16 $0, h; }", "=r,f", loc, ip))


@dsl_user_op
def fdiv(a, b, fast, *, loc=None, ip=None):  # fast: nvcc --use_fast_math's division
    op = "div.full.f32" if fast else "div.rn.f32"
    return Float32(_asm(T.f32(), [_ir(a, Float32, loc, ip), _ir(b, Float32, loc, ip)], op + " $0, $1, $2;",
                        "=f,f,f", loc, ip))


@dsl_user_op
def fexp(x, fast, *, loc=None, ip=None):
    """fast: __expf (ex2.approx.ftz of x * log2 e); else libdevice expf."""
    if fast:
        return Float32(_asm(T.f32(), [_ir(x, Float32, loc, ip)],
                            "{ .reg .f32 t; mul.ftz.f32 t, $1, 0f3FB8AA3B; ex2.approx.ftz.f32 $0, t; }", "=f,f",
                            loc, ip))
    return cute.math.exp(x, fastmath=False, loc=loc, ip=ip)


@dsl_user_op
def fma_rn(a, b, c, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(v, Float32, loc, ip) for v in (a, b, c)], "fma.rn.f32 $0, $1, $2, $3;",
                        "=f,f,f,f", loc, ip))


@dsl_user_op
def fabs(x, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(x, Float32, loc, ip)], "abs.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def fmaxf(a, b, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(a, Float32, loc, ip), _ir(b, Float32, loc, ip)], "max.f32 $0, $1, $2;",
                        "=f,f,f", loc, ip))


@dsl_user_op
def bits_f32(v, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), [_ir(v, Int32, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip))


sel = cutlass.select_


def wmax(v, widths=(16, 8, 4, 2, 1)):
    for s in widths:
        v = fmaxf(v, cute.arch.shuffle_sync_bfly(v, offset=s))
    return v


def wsum(v):
    for s in (16, 8, 4, 2, 1):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=s)
    return v


def topk_keys(pL, t, lane):
    """16 keys per lane: (cub-twiddled bf16 << 16) | (0xFFFF - expert); an unsigned max picks the larger logit and, on a
    tie, the lower expert."""
    base = pL + Int64(t * (E * 2) + lane * 32)
    w = ldg_cg16(base) + ldg_cg16(base + Int64(16))
    keys = []
    for i in range(8):
        for hh in range(2):
            b = (w[i] >> (16 * hh)) & Int32(0xFFFF)
            tw = sel((b & Int32(0x8000)) != Int32(0), b ^ Int32(0xFFFF), b | Int32(0x8000))
            keys.append((tw << 16) | (Int32(0xFFFF) - (lane * 16 + (2 * i + hh))))
    return keys


def key_val(key):
    tw = (key >> 16) & Int32(0xFFFF)
    b = sel((tw & Int32(0x8000)) != Int32(0), tw & Int32(0x7FFF), tw ^ Int32(0xFFFF))
    return bits_f32(b << 16), Int32(0xFFFF) - (key & Int32(0xFFFF))


def top10(pL, t, lane):
    """The token's top-10 packed keys in rank order (every lane holds all 10)."""
    keys = topk_keys(pL, t, lane)
    tops = []
    for r in range(TOPK):
        m = keys[0]
        for i in range(1, 16):
            m = umax(m, keys[i])
        gm = redux_max_u32(m)
        tops.append(gm)
        for i in range(16):
            keys[i] = sel(keys[i] == gm, Int32(0), keys[i])
    return tops


def softmax10(tops, lane, fast):
    """routingCustom SoftmaxPostprocess over the top-10 in rank order: lane r < 10 gets (expert, bf16 weight as f32)."""
    v = Float32(0.0)
    ide = Int32(0)
    for r in range(TOPK):
        vr, ir = key_val(tops[r])
        v = sel(lane == r, vr, v)
        ide = sel(lane == r, ir, ide)
    mx = wmax(sel(lane < TOPK, v, Float32(-3.0e38)))
    ev = sel(lane < TOPK, fexp(v - mx, fast), Float32(0.0))
    s = wsum(ev)
    return ide, bf16_rn(fdiv(ev, s, fast))


def xquant(pX, t, xt, aq, sa, fast):
    """Threads xt in [0, 160): x -> e4m3 per 128 (per_token_group_quant: amax >= 1e-10, scale amax / 448,
    q = x * (448 / amax)) into aq (4 codes a word) and sa (scales)."""
    kb = xt // 8
    xo = pX + Int64(t * (H * 2) + xt * 32)
    xw = ldg_cg16(xo) + ldg_cg16(xo + Int64(16))
    xf = []
    for i in range(8):
        xf.extend(bf16x2_f32(xw[i]))
    am = fabs(xf[0])
    for i in range(1, 16):
        am = fmaxf(am, fabs(xf[i]))
    am = fmaxf(wmax(am, (4, 2, 1)), Float32(1e-10))
    qs = fdiv(Float32(448.0), am, fast)
    for i in range(4):
        aq[xt * 4 + i] = f32x4_e4m3x4(xf[4 * i] * qs, xf[4 * i + 1] * qs, xf[4 * i + 2] * qs, xf[4 * i + 3] * qs)
    sa[kb] = am * Float32(1.0 / 448.0)  # the 8 threads of a block store the same value


@dsl_user_op
def prefetch_l2(addr, *, loc=None, ip=None):
    _asm(T.i32(), [_ir(addr, Int64, loc, ip)], "{ prefetch.global.L2 [$1]; mov.u32 $0, 0; }", "=r,l", loc, ip,
         side=True)


K1_SMEM = 8192
K2_SMEM = 2048


class K1:
    def __init__(self, tokens, fast, v2=False, v3=False):
        self.T = tokens
        self.fast = fast
        self.v2 = v2  # x quant by warps 1-5 beside warp 0's top-10 (v1: after it)
        # v3: no PDL launch (no CTAs resident while the router GEMM runs) and K2 triggered at the end (no K2 CTAs
        # spinning beside the side-stream shared expert, whose down GEMM needs whole SMs)
        self.v3 = v3

    @cute.jit
    def __call__(self, pL: Int64, pX: Int64, pW: Int64, pS: Int64, pEid: Int64, pWt: Int64, pWb: Int64,
                 pIdx: Int64, pWs: Int64, pCnt: Int64, pIq: Int64, pIs: Int64, loff: Int32, stream: cuda.CUstream):
        self.kernel(pL, pX, pW, pS, pEid, pWt, pWb, pIdx, pWs, pCnt, pIq, pIs, loff).launch(
            grid=[self.T * TOPK * 5 * G1, 1, 1], block=[256, 1, 1], smem=K1_SMEM, stream=stream, use_pdl=not self.v3)

    @cute.kernel
    def kernel(self, pL: Int64, pX: Int64, pW: Int64, pS: Int64, pEid: Int64, pWt: Int64, pWb: Int64,
               pIdx: Int64, pWs: Int64, pCnt: Int64, pIq: Int64, pIs: Int64, loff: Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        g = bid % G1
        u = bid // G1
        j = u % 5
        tk = u // 5
        k = tk % TOPK
        t = tk // TOPK
        smem = cutlass.utils.SmemAllocator()
        sI = smem.allocate_tensor(Int32, cute.make_layout(4), 16)
        red = smem.allocate_tensor(Float32, cute.make_layout(128), 16)  # [half * 64 + quarter * 16 + row]
        sv = smem.allocate_tensor(Float32, cute.make_layout(256), 16)
        sm = smem.allocate_tensor(Float32, cute.make_layout(16), 16)
        aq = smem.allocate_tensor(Int32, cute.make_layout(H // 4), 16)  # quantized x, 4 codes a word
        sa = smem.allocate_tensor(Float32, cute.make_layout(H // 128), 16)
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(not self.v3):
            cute.arch.griddepcontrol_launch_dependents()
        if warp == 0:
            tops = top10(pL, t, lane)
            mine = Int32(0)
            for r in cutlass.range_constexpr(TOPK):
                mine = sel(k == r, tops[r], mine)
            _, ex = key_val(mine)
            el = ex - loff
            if lane == 0:
                sI[0] = sel((el >= 0) & (el < LE), el, Int32(-1))
            if (k == 0) & (j == 0) & (g == 0):
                ide, wv = softmax10(tops, lane, self.fast)
                if lane < TOPK:
                    le = ide - loff
                    loc_ok = (le >= 0) & (le < LE)
                    slot = t * TOPK + lane
                    stg_b32(pEid + Int64(slot * 4), sel(loc_ok, le, Int32(-1)))
                    stg_b32(pIdx + Int64(slot * 4), sel(loc_ok, slot, Int32(-1)))
                    stg_f32(pWt + Int64(slot * 4), wv)
                    stg_b16(pWb + Int64(slot * 2), bf16_bits(wv))
        if cutlass.const_expr(self.v2):
            if (tid >= 32) & (tid < 192):
                xquant(pX, t, tid - 32, aq, sa, self.fast)
        cute.arch.sync_threads()
        e = sI[0]
        if e >= 0:
            rg = warp // 4
            q = warp % 4
            g8 = lane // 4
            c = lane % 4
            r0 = rg * I + 128 * j + 16 * g + g8
            w0 = pW + (Int64(e) * (2 * I) + Int64(r0)) * H
            w1 = w0 + Int64(8 * H)
            kq0 = 640 * q
            wa = []
            for s in cutlass.range_constexpr(10):
                off = Int64(kq0 + 64 * s + 16 * c)
                wa.append(ldg_nc16(w0 + off))
                wa.append(ldg_nc16(w1 + off))
            rb = r0 // 128
            # scales issued with the weights: loaded inside the K loop they cost one round trip per K block
            wsc = [ldg_ncf(pS + (Int64(e) * 200 + Int64(rb * 20 + 5 * q + kbl)) * 4) for kbl in range(5)]
            if cutlass.const_expr(not self.v2):
                if tid < 160:
                    xquant(pX, t, tid, aq, sa, self.fast)
            cute.arch.sync_threads()
            acc0 = Float32(0.0)
            acc2 = Float32(0.0)
            for kbl in cutlass.range_constexpr(5):
                kb = 5 * q + kbl
                cc = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                for hs in cutlass.range_constexpr(2):
                    s = 2 * kbl + hs
                    bi = (kq0 + 64 * s + 16 * c) // 4
                    b = [sel(g8 == 0, aq[bi + i], Int32(0)) for i in range(4)]
                    A0 = wa[2 * s]
                    A1 = wa[2 * s + 1]
                    cc = mma_e4m3(A0[0], A1[0], A0[1], A1[1], b[0], b[1], cc[0], cc[1], cc[2], cc[3])
                    cc = mma_e4m3(A0[2], A1[2], A0[3], A1[3], b[2], b[3], cc[0], cc[1], cc[2], cc[3])
                sc = sa[kb] * wsc[kbl]
                acc0 = fma_rn(cc[0], sc, acc0)
                acc2 = fma_rn(cc[2], sc, acc2)
            if c == 0:
                red[rg * 64 + q * 16 + g8] = acc0
                red[rg * 64 + q * 16 + g8 + 8] = acc2
            cute.arch.sync_threads()
            if tid < 32:
                rr = tid // 16
                ro = tid % 16
                val = red[rr * 64 + ro] + red[rr * 64 + 16 + ro] + red[rr * 64 + 32 + ro] + red[rr * 64 + 48 + ro]
                stg_f32(pWs + Int64(((u * G1 + g) * 32 + tid) * 4), val)
            cute.arch.sync_threads()
            if tid == 0:
                fence_acqrel()
                old = atom_add_acqrel(pCnt + Int64(u * 4), Int32(1))
                sI[1] = sel(old == G1 - 1, Int32(1), Int32(0))
            cute.arch.sync_threads()
            if sI[1] == 1:
                sv[tid] = ldg_cgf(pWs + Int64(((u * G1 + tid // 32) * 32 + tid % 32) * 4))
                cute.arch.sync_threads()
                x1 = Float32(0.0)
                x2 = Float32(0.0)
                if tid < 128:
                    x1 = sv[(tid // 16) * 32 + tid % 16]
                    x2 = sv[(tid // 16) * 32 + 16 + tid % 16]
                    m1 = wmax(fabs(x1))
                    m2 = wmax(fabs(x2))
                    if lane == 0:
                        sm[warp] = m1
                        sm[4 + warp] = m2
                cute.arch.sync_threads()
                o = Float32(0.0)
                if tid < 128:
                    a1 = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]))
                    a2 = fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7]))
                    s1 = fmaxf(fdiv(a1, Float32(448.0), self.fast), Float32(FLT_MIN))
                    s2 = fmaxf(fdiv(a2, Float32(448.0), self.fast), Float32(FLT_MIN))
                    d1 = s1 * e4m3_f32(f32_e4m3(fdiv(x1, s1, self.fast)))
                    d2 = s2 * e4m3_f32(f32_e4m3(fdiv(x2, s2, self.fast)))
                    o = fdiv(d2, Float32(1.0) + fexp(-d2, self.fast), self.fast) * d1
                    m3 = wmax(fabs(o))
                    if lane == 0:
                        sm[8 + warp] = m3
                cute.arch.sync_threads()
                if tid < 128:
                    a3 = fmaxf(fmaxf(sm[8], sm[9]), fmaxf(sm[10], sm[11]))
                    so = fmaxf(fdiv(a3, Float32(448.0), self.fast), Float32(FLT_MIN))
                    slot = t * TOPK + k
                    stg_b8(pIq + Int64(slot * I + 128 * j + tid), f32_e4m3(fdiv(o, so, self.fast)))
                    if tid == 0:
                        stg_f32(pIs + Int64((slot * 5 + j) * 4), so)
                        stg_b32(pCnt + Int64(u * 4), Int32(0))
        if cutlass.const_expr(self.v3):
            cute.arch.griddepcontrol_launch_dependents()


class K2:
    def __init__(self, tokens, deferred, v2=False, fast=1, zg=1):
        self.T = tokens
        self.deferred = deferred
        self.v2 = v2  # route from the logits and L2-prefetch the FC2 rows before griddepcontrol.wait (v1: after it)
        self.fast = fast
        self.zg = zg  # deferred only: CTA group z takes local slots 4z..4z+3 (1: one CTA loops over all of them)

    @cute.jit
    def __call__(self, pL: Int64, pEid: Int64, pWt: Int64, pIq: Int64, pIs: Int64, pW: Int64, pS: Int64,
                 pOut: Int64, loff: Int32, stream: cuda.CUstream):
        self.kernel(pL, pEid, pWt, pIq, pIs, pW, pS, pOut, loff).launch(
            grid=[self.T * (H // K2_ROWS) * self.zg, 1, 1], block=[256, 1, 1], smem=K2_SMEM, stream=stream,
            use_pdl=True)

    @cute.kernel
    def kernel(self, pL: Int64, pEid: Int64, pWt: Int64, pIq: Int64, pIs: Int64, pW: Int64, pS: Int64,
               pOut: Int64, loff: Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        cb = bid % (H // K2_ROWS)
        t = (bid // (H // K2_ROWS)) % self.T
        z = bid // (H // K2_ROWS * self.T)
        smem = cutlass.utils.SmemAllocator()
        sE = smem.allocate_tensor(Int32, cute.make_layout(16), 16)
        sW = smem.allocate_tensor(Float32, cute.make_layout(16), 16)
        sV = smem.allocate_tensor(Float32, cute.make_layout(TOPK * K2_ROWS), 16)
        if cutlass.const_expr(self.v2):
            # The logits come from the router GEMM, two grids back: K1 triggers this launch only after its own
            # griddepcontrol.wait, so they are complete here. Nothing K1 writes is read before the wait below.
            if warp == 0:
                tops = top10(pL, t, lane)
                ide, wv = softmax10(tops, lane, self.fast)
                if lane < TOPK:
                    le = ide - loff
                    sE[lane] = sel((le >= 0) & (le < LE), le, Int32(-1))
                    sW[lane] = wv
            cute.arch.sync_threads()
            pr0 = cb * K2_ROWS + 16 * (warp % 2) + lane // 4
            np_ = Int32(0)
            for kk in cutlass.range_constexpr(TOPK):
                ep = sE[kk]
                if (ep >= 0) & ((np_ % 4) == warp // 2) & (lane % 4 == 0):
                    pw = pW + (Int64(ep) * H + Int64(pr0)) * I
                    for m in cutlass.range_constexpr(5):
                        prefetch_l2(pw + Int64(128 * m))
                        prefetch_l2(pw + Int64(8 * I + 128 * m))
                np_ = np_ + sel(ep >= 0, Int32(1), Int32(0))
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            if tid < TOPK:
                sE[tid] = ldg_cg32(pEid + Int64((t * TOPK + tid) * 4))
                sW[tid] = ldg_cgf(pWt + Int64((t * TOPK + tid) * 4))
            cute.arch.sync_threads()
        rg = warp % 2
        sw = warp // 2
        g8 = lane // 4
        c = lane % 4
        r0 = cb * K2_ROWS + 16 * rg + g8
        rb = r0 // 128
        n = Int32(0)
        for kk in cutlass.range_constexpr(TOPK):
            e = sE[kk]
            mine = (e >= 0) & ((n % 4) == sw) & ((n // 4) % self.zg == z)
            n = n + sel(e >= 0, Int32(1), Int32(0))
            if mine:
                w0 = pW + (Int64(e) * H + Int64(r0)) * I
                w1 = w0 + Int64(8 * I)
                slot = t * TOPK + kk
                wa = []
                bq = []
                for s in cutlass.range_constexpr(10):
                    off = Int64(64 * s + 16 * c)
                    wa.append(ldg_nc16(w0 + off))
                    wa.append(ldg_nc16(w1 + off))
                    bq.append(ldg_cg16(pIq + Int64(slot * I) + off))
                isc = [ldg_cgf(pIs + Int64((slot * 5 + kb) * 4)) for kb in range(5)]
                wsc = [ldg_ncf(pS + (Int64(e) * 100 + Int64(rb * 5 + kb)) * 4) for kb in range(5)]
                acc0 = Float32(0.0)
                acc2 = Float32(0.0)
                for kb in cutlass.range_constexpr(5):
                    cc = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    for hs in cutlass.range_constexpr(2):
                        s = 2 * kb + hs
                        b = [sel(g8 == 0, bq[s][i], Int32(0)) for i in range(4)]
                        A0 = wa[2 * s]
                        A1 = wa[2 * s + 1]
                        cc = mma_e4m3(A0[0], A1[0], A0[1], A1[1], b[0], b[1], cc[0], cc[1], cc[2], cc[3])
                        cc = mma_e4m3(A0[2], A1[2], A0[3], A1[3], b[2], b[3], cc[0], cc[1], cc[2], cc[3])
                    sc = isc[kb] * wsc[kb]
                    acc0 = fma_rn(cc[0], sc, acc0)
                    acc2 = fma_rn(cc[2], sc, acc2)
                if c == 0:
                    if cutlass.const_expr(self.deferred):
                        ob = pOut + Int64(slot * (H * 2) + r0 * 2)
                        stg_b16(ob, bf16_bits(acc0))
                        stg_b16(ob + Int64(16), bf16_bits(acc2))
                    else:
                        sV[kk * K2_ROWS + 16 * rg + g8] = bf16_rn(acc0)
                        sV[kk * K2_ROWS + 16 * rg + g8 + 8] = bf16_rn(acc2)
        if cutlass.const_expr(not self.deferred):
            cute.arch.sync_threads()
            if tid < K2_ROWS:
                d = Float32(0.0)
                for kk in cutlass.range_constexpr(TOPK):
                    d = sel(sE[kk] >= 0, fma_rn(sW[kk], sV[kk * K2_ROWS + tid], d), d)
                stg_b16(pOut + Int64(t * (H * 2) + (cb * K2_ROWS + tid) * 2), bf16_bits(d))


class DraftP1Moe:
    """Workspace + compiled kernels for one device; T <= 6 rows. The finalized call returns out [T, 2560] bf16; the
    deferred call returns (gemm2_out [T * 10, 2560] bf16, expert_weights [T, 10] bf16, idx [T * 10] int32)."""

    def __init__(self, device, fast=1):
        self.dev = torch.device(device)
        self.fast = fast
        f32, i32 = torch.float32, torch.int32
        z = lambda n, dt: torch.zeros(n, dtype=dt, device=self.dev)  # noqa: E731
        self.ws = z(MAX_T * TOPK * 5 * G1 * 32, f32)
        self.cnt = z(MAX_T * TOPK * 5, i32)
        self.iq = z(MAX_T * TOPK * I, torch.uint8)
        self.isc = z(MAX_T * TOPK * 5, f32)
        self.eid = z(MAX_T * TOPK, i32)
        self.idx = z(MAX_T * TOPK, i32)
        self.wt = z(MAX_T * TOPK, f32)
        self.wb = z(MAX_T * TOPK, torch.bfloat16)
        self.g2 = z((MAX_T * TOPK, H), torch.bfloat16)
        self.fn = {}

    def ready(self, tokens, deferred, ver=1):
        return ("k1", tokens, ver) in self.fn and ("k2", tokens, bool(deferred), ver) in self.fn

    def _compiled(self, key, make):
        if key not in self.fn:
            z = Int64(0)
            st = cuda.CUstream(torch.cuda.current_stream(self.dev).cuda_stream)
            kern, n64, n32 = make()
            self.fn[key] = cute.compile(kern, *([z] * n64 + [Int32(0)] * n32), st)
        return self.fn[key]

    def kernels(self, T_, deferred, ver):
        """ver 1: as built; 2: x quant beside the top-10, K2 routes and prefetches before its wait; 3: ver 1 with K1
        launched without PDL and triggering K2 at its end; 4: ver 3 with deferred K2 in 3 slot groups."""
        k1 = self._compiled(("k1", T_, ver), lambda: (K1(T_, self.fast, ver == 2, ver >= 3), 12, 1))
        zg = 3 if ver == 4 and deferred else 1
        k2 = self._compiled(("k2", T_, deferred, ver), lambda: (K2(T_, deferred, ver == 2, self.fast, zg), 8, 1))
        return k1, k2

    def __call__(self, logits, x, w13, s13, w2, s2, local_offset, out=None, deferred=False, ver=1):
        T_ = x.shape[0]
        deferred = bool(deferred)
        assert 1 <= T_ <= MAX_T and logits.dtype == torch.bfloat16 and x.dtype == torch.bfloat16
        assert logits.is_contiguous() and x.is_contiguous() and tuple(logits.shape) == (T_, E)
        if not torch.cuda.is_current_stream_capturing():  # every version, so a q38_ab arm can switch at capture
            for v in (1, 2, 3, 4):
                self.kernels(T_, deferred, v)
        k1, k2 = self.kernels(T_, deferred, ver)
        st = cuda.CUstream(torch.cuda.current_stream(self.dev).cuda_stream)
        P = lambda t: Int64(t.data_ptr())  # noqa: E731
        lo = Int32(local_offset)
        k1(P(logits), P(x), P(w13), P(s13), P(self.eid), P(self.wt), P(self.wb), P(self.idx), P(self.ws),
           P(self.cnt), P(self.iq), P(self.isc), lo, st)
        if deferred:
            k2(P(logits), P(self.eid), P(self.wt), P(self.iq), P(self.isc), P(w2), P(s2), P(self.g2), lo, st)
            return self.g2[: T_ * TOPK], self.wb[: T_ * TOPK].view(T_, TOPK), self.idx[: T_ * TOPK]
        if out is None:
            out = torch.empty(T_, H, dtype=torch.bfloat16, device=x.device)
        k2(P(logits), P(self.eid), P(self.wt), P(self.iq), P(self.isc), P(w2), P(s2), P(out), lo, st)
        return out


_RUNNERS = {}


def runner(device, fast=1):
    key = (torch.device(device).index, fast)
    if key not in _RUNNERS:
        _RUNNERS[key] = DraftP1Moe(device, fast)
    return _RUNNERS[key]


def q38_preflight():
    """bin/ovlpre.py hook: compile K1 / K2 at the served shapes (rows 1 and 4-6, finalized and deferred, ver 1-4)."""
    r = runner(torch.cuda.current_device())
    for t in (1, 4, 5, 6):
        for d in (False, True):
            for v in (1, 2, 3, 4):
                r.kernels(t, d, v)
