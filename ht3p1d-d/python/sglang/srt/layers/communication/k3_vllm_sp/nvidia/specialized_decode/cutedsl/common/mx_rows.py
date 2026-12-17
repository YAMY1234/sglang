# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported from wzhao18/vllm eafa84b50 vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/common/mx_rows.py (wcore WCORER153.3 Tier 0 vendoring; file otherwise unmodified)
"""MXFP8 rows written by the thread that holds 8 consecutive BF16 columns of a
row (4 adjacent lanes = one 32-wide MXFP8 block, 16 adjacent lanes = one 4-byte
word of the F8_128x4-swizzled E8M0 scales): the AttnRes kernels write the MXFP8
input of the MXFP8 projection that follows them (``attn_res.sp_fused``) instead of a
standalone quantization kernel over their BF16 output.

Numerics: ``ops.mxfp8_act`` (``act_quant_kernel`` mode 0, bitwise FlashInfer's
``mxfp8_quantize``): block amax of the BF16 values, ``e = ue8m0(amax * fp32(1/448))``
(rounded up, capped at 254), values ``* 2^(127 - e)`` to E4M3 RN satfinite.

Lamport words (``common.mailbox``): an MXFP8 row published into a Lamport box never
holds the box's sentinel. Data words: the sentinel 0x80000000 (FP8 bytes +0, +0, +0,
-0) is stored as 0 (``positive_zero32``: the -0 becomes +0, a GEMM operand sign of
zero). Scale words: their own region armed with ``SCALE_SENTINEL`` 0xFFFFFFFF (E8M0
0xFF is NaN; ue8m0 never produces it), so scale bytes are stored unchanged.

Every lane of a warp must call ``quantize8`` / ``publish`` / ``store`` together
(shuffles)."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int64, Uint32

from sglang.srt.layers.communication.k3_vllm_sp.nvidia.k31_spin_guard import (
    register_poll_helper,
    spin_start,
    spin_tick,
)

from .mailbox import SENTINEL
from .primitives import asm, bits_float, multicast_words, pack_fp8, store_words

BLOCK = 32
SCALE_SENTINEL = 0xFFFFFFFF
INV_448 = 0x3B124925  # fp32(1 / 448), round to nearest


def scale_bytes(rows: int, width: int) -> int:
    """Bytes of the F8_128x4 scales of ``rows`` x ``width`` (whole 128-row tiles)."""
    return -(-rows // 128) * 128 * (width // BLOCK)


@asm(Uint32, pure=True)
def ue8m0(value: Float32):
    """FlashInfer ``float_to_ue8m0_fast`` (``ops.mxfp8_act.float_to_ue8m0``)."""
    code = (
        "{ .reg .pred pz, pm, pe, pt, po; .reg .u32 b, e, m, u, r; "
        "setp.le.f32 pz, $1, 0f00000000; mov.b32 b, $1; shr.b32 e, b, 23; "
        "and.b32 e, e, 255; and.b32 m, b, 0x7FFFFF; setp.ne.u32 pm, m, 0; "
        "selp.u32 u, 1, 0, pm; setp.eq.u32 pe, e, 0; setp.le.u32 pt, m, 0x400000; "
        "and.pred pt, pe, pt; @pt mov.u32 u, 0; add.u32 r, e, u; "
        "setp.gt.u32 po, r, 254; selp.u32 r, 254, r, po; selp.u32 $0, 0, r, pz; }"
    )
    return code, "=r,f", (value,)


@asm(Uint32, pure=True)
def inverse_scale_bits(e: Uint32):
    """``ue8m0_to_inv_scale``: 0 for e = 0, else 2^(127 - e) (0 below 2^-126)."""
    code = (
        "{ .reg .pred p; .reg .s32 n; sub.s32 n, 254, $1; max.s32 n, n, 0; "
        "shl.b32 n, n, 23; setp.eq.u32 p, $1, 0; selp.b32 $0, 0, n, p; }"
    )
    return code, "=r,r", (e,)


@asm(Float32, pure=True)
def max_abs(a: Float32, b: Float32):
    """fmaxf(a, |b|) (a NaN operand yields the other, as fmaxf)."""
    return "{ .reg .f32 t; abs.f32 t, $2; max.f32 $0, $1, t; }", "=f,f,f", (a, b)


@asm(Float32, pure=True)
def fmax_f32(a: Float32, b: Float32):
    """fmaxf (a NaN operand yields the other)."""
    return "max.f32 $0, $1, $2;", "=f,f,f", (a, b)


@asm(Uint32, pure=True)
def shfl_down(value: Uint32, delta: cutlass.Constexpr[int]):
    code = f"shfl.sync.down.b32 $0, $1, {delta}, 0x1f, 0xffffffff;"
    return code, "=r,r", (value,)


@asm(Uint32, pure=True)
def positive_zero32(word):
    code = "{ .reg .pred p; setp.eq.u32 p,$1,0x80000000; selp.b32 $0,0,$1,p; }"
    return code, "=r,r", (Uint32(word),)


@cute.jit
def quantize8(values):
    """The 8 BF16-exact FP32 ``values`` of this lane -> (data word 0, data word 1,
    the 4-byte scale word of this lane's 128 columns (meaningful in lanes
    0 and 16 of the warp)). Warp-collective."""
    amax = Float32(0)
    for i in cutlass.range_constexpr(8):
        amax = max_abs(amax, values[i])
    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))
    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
    e = ue8m0(amax * bits_float(Uint32(INV_448)))
    inv = bits_float(inverse_scale_bits(e))
    q = cute.make_rmem_tensor(8, Float32)
    for i in cutlass.range_constexpr(8):
        q[i] = values[i] * inv
    w0 = pack_fp8((q[0], q[1], q[2], q[3]))
    w1 = pack_fp8((q[4], q[5], q[6], q[7]))
    word = e | (shfl_down(e, 4) << 8) | (shfl_down(e, 8) << 16)
    word = word | (shfl_down(e, 12) << 24)
    return positive_zero32(w0), positive_zero32(w1), word


@cute.jit
def quantize8_plain(values):
    """``quantize8`` for plain (non-Lamport) stores: (data word 0, data word 1, this
    lane's block scale) with ``ops.mxfp8_act``'s quant8_store bits (-0 bytes kept).
    Every lane of 4 adjacent ones holds the scale; lane & 3 == 0 stores it.
    Warp-collective."""
    amax = Float32(0)
    for i in cutlass.range_constexpr(8):
        amax = max_abs(amax, values[i])
    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))
    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
    e = ue8m0(amax * bits_float(Uint32(INV_448)))
    inv = bits_float(inverse_scale_bits(e))
    q = cute.make_rmem_tensor(8, Float32)
    for i in cutlass.range_constexpr(8):
        q[i] = values[i] * inv
    w0 = pack_fp8((q[0], q[1], q[2], q[3]))
    w1 = pack_fp8((q[4], q[5], q[6], q[7]))
    return w0, w1, e


def scale_offset(row, block, padded_cols: cutlass.Constexpr[int]):
    """Byte offset of scale ``block`` (32-column index) of ``row`` in the F8_128x4
    layout with ``padded_cols`` scale columns (``ops.mxfp8_act.swizzled_sf_offset``)."""
    row = Int64(row)
    block = Int64(block)
    return (
        (block & 3) + (block >> 2) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4
        + (row >> 7) * (128 * padded_cols)
    )  # fmt: skip


@cute.jit
def lane_owns_scale():
    return (cute.arch.lane_idx() & 15) == 0


@cute.jit
def publish(values, data_mc, scale_mc, row, col, width: cutlass.Constexpr[int]):
    """Multicast this lane's 8 columns of MXFP8 ``row`` (columns col..col + 7) into
    every rank's box: data at ``data_mc`` [rows, width] FP8, scales at ``scale_mc``."""
    w0, w1, word = quantize8(values)
    offset = Int64(row) * width + col
    multicast_words(data_mc + offset, (w0, w1))
    if lane_owns_scale():
        where = scale_offset(row, col // BLOCK, width // BLOCK)
        multicast_words(scale_mc + where, (word,))


@cute.jit
def store(values, data, scale, row, col, width: cutlass.Constexpr[int]):
    """``publish`` into this GPU's own buffers (plain stores, no Lamport box)."""
    w0, w1, word = quantize8(values)
    store_words(data + (Int64(row) * width + col), (w0, w1))
    if lane_owns_scale():
        store_words(scale + scale_offset(row, col // BLOCK, width // BLOCK), (word,))


@asm()
def _load2(pointer):
    code = "ld.volatile.global.v2.b32 {$0,$1}, [$2];"
    return code, "=r,=r,l,~{memory}", (pointer,), (Uint32, Uint32)


@asm()
def _load1(pointer):
    return "ld.volatile.global.b32 $0, [$1];", "=r,l,~{memory}", (pointer,), Uint32


@cute.jit
def _landed(data, scale, row, col, width: cutlass.Constexpr[int]):
    """This lane's data words and its 128 columns' scale word (every lane loads
    the aligned word of its group) all published."""
    a, b = _load2(data + (Int64(row) * width + col))
    block = (col // BLOCK) & ~3
    word = _load1(scale + scale_offset(row, block, width // BLOCK))
    ok = (a != Uint32(SENTINEL)) & (b != Uint32(SENTINEL))
    return ok & (word != Uint32(SCALE_SENTINEL))


@cute.jit
def poll(data, scale, first, stride, count: cutlass.Constexpr[int], col,
         width: cutlass.Constexpr[int]):  # fmt: skip
    """Lamport-poll this lane's columns of rows first + i stride, i < count, of the
    local MXFP8 box until all landed (data words and scale words)."""
    pending = Uint32(0)
    for i in cutlass.range_constexpr(count):
        if not _landed(data, scale, first + i * stride, col, width):
            pending = pending | Uint32(1 << i)
    sgn, sgt = spin_start()
    while pending != 0:
        again = Uint32(0)
        for i in cutlass.range_constexpr(count):
            if (pending >> i) & 1:
                if not _landed(data, scale, first + i * stride, col, width):
                    again = again | Uint32(1 << i)
        pending = again
        sgn, sgt = spin_tick(sgn, sgt, observed=pending, target=0)


@cute.jit
def rearm(data, scale, row, col, width: cutlass.Constexpr[int]):
    """Re-arm this lane's columns of MXFP8 ``row`` in the local box."""
    store_words(data + (Int64(row) * width + col), (Uint32(SENTINEL),) * 2,
                scope="sys")  # fmt: skip
    if lane_owns_scale():
        where = scale + scale_offset(row, col // BLOCK, width // BLOCK)
        store_words(where, (Uint32(SCALE_SENTINEL),), scope="sys")


# ---- F2'-W4 v0.1 (wcore WCORER329.1, 12-06; SGLANG_K31_KDA_F2W4, default off; RIG ONLY): MXFP4 rows -------------------
# The served KPK W4 token cast (sglang kernels/ops/gemm/k31_pre/w4.py mxfp4_cast = fp4g.py q4(x, 'floor')) on the 8 BF16-exact
# values this lane holds: scale byte max(ef, 2) - 2 of the block amax (= e + 127, e = floor(log2 amax) - 2 clamped at -127),
# y = |v| 2^-e exact (non-flushing mul), the E2M1 compare count (ties to the even code, saturates at 6), sign = v < 0 from the
# bits (-0.0 -> code 0), element j of the lane in nibble j (low nibble = even element). One 32-bit data word a lane at byte
# row * width / 2 + col / 2; a word equal to the Lamport SENTINEL (codes 0 x 7 and one negative code 0 in nibble 7) is
# published as 0 (``positive_zero32``, value-equal). Scale bytes are at most 253 (never SCALE_SENTINEL's 0xFF): the scale
# words, their region and their sentinel are the MXFP8 form's. Warp-collective, as quantize8.


@asm(Uint32, pure=True)
def ocp_scale_byte(amax: Float32):
    """max(biased exponent of amax, 2) - 2 (amax >= 0)."""
    code = "{ .reg .u32 b; mov.b32 b, $1; shr.b32 b, b, 23; and.b32 b, b, 255; max.u32 b, b, 2; sub.u32 $0, b, 2; }"
    return code, "=r,f", (amax,)


@asm(Float32, pure=True)
def ocp_inverse(byte: Uint32):
    """2^-e = 2^(127 - (byte - 127)), built from bits (byte <= 253: exponent field >= 1)."""
    code = "{ .reg .u32 n; sub.u32 n, 254, $1; shl.b32 n, n, 23; mov.b32 $0, n; }"
    return code, "=f,r", (byte,)


@asm(Uint32, pure=True)
def e2m1_nibble(value: Float32, inv: Float32):
    """E2M1 code of value * inv: the w4.mxfp4_cast compare count on y = |value| * inv (abs / mul without ftz), sign bit 8
    when value < 0 by its bits (sign set, magnitude nonzero)."""
    code = (
        "{ .reg .pred p, q; .reg .u32 c, t, b; .reg .f32 a, y; "
        "abs.f32 a, $1; mul.rn.f32 y, a, $2; mov.u32 c, 0; "
        "setp.gt.f32 p, y, 0f3E800000; selp.u32 t, 1, 0, p; add.u32 c, c, t; "
        "setp.ge.f32 p, y, 0f3F400000; selp.u32 t, 1, 0, p; add.u32 c, c, t; "
        "setp.gt.f32 p, y, 0f3FA00000; selp.u32 t, 1, 0, p; add.u32 c, c, t; "
        "setp.ge.f32 p, y, 0f3FE00000; selp.u32 t, 1, 0, p; add.u32 c, c, t; "
        "setp.gt.f32 p, y, 0f40200000; selp.u32 t, 1, 0, p; add.u32 c, c, t; "
        "setp.ge.f32 p, y, 0f40600000; selp.u32 t, 1, 0, p; add.u32 c, c, t; "
        "setp.gt.f32 p, y, 0f40A00000; selp.u32 t, 1, 0, p; add.u32 c, c, t; "
        "mov.b32 b, $1; and.b32 t, b, 0x80000000; setp.ne.u32 p, t, 0; and.b32 t, b, 0x7FFFFFFF; setp.ne.u32 q, t, 0; "
        "and.pred p, p, q; "
        "selp.u32 t, 8, 0, p; or.b32 $0, c, t; }"
    )
    return code, "=r,f,f", (value, inv)


@cute.jit
def quantize4(values):
    """The 8 BF16-exact FP32 ``values`` of this lane -> (data word, the 4-byte scale word of this lane's 128 columns
    (meaningful in lanes 0 and 16 of the warp)). Warp-collective."""
    amax = Float32(0)
    for i in cutlass.range_constexpr(8):
        amax = max_abs(amax, values[i])
    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))
    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
    e = ocp_scale_byte(amax)
    inv = ocp_inverse(e)
    word = Uint32(0)
    for i in cutlass.range_constexpr(8):
        word = word | (e2m1_nibble(values[i], inv) << (4 * i))
    sword = e | (shfl_down(e, 4) << 8) | (shfl_down(e, 8) << 16)
    sword = sword | (shfl_down(e, 12) << 24)
    return positive_zero32(word), sword


@cute.jit
def publish4(values, data_mc, scale_mc, row, col, width: cutlass.Constexpr[int]):
    """``publish`` in MXFP4: this lane's 8 columns as one data word at ``data_mc`` [rows, width / 2] bytes, scales as
    ``publish``'s."""
    word, sword = quantize4(values)
    multicast_words(data_mc + (Int64(row) * (width // 2) + col // 2), (word,))
    if lane_owns_scale():
        where = scale_offset(row, col // BLOCK, width // BLOCK)
        multicast_words(scale_mc + where, (sword,))


@cute.jit
def _landed4(data, scale, row, col, width: cutlass.Constexpr[int]):
    """This lane's MXFP4 data word and its 128 columns' scale word both published."""
    a = _load1(data + (Int64(row) * (width // 2) + col // 2))
    block = (col // BLOCK) & ~3
    word = _load1(scale + scale_offset(row, block, width // BLOCK))
    return (a != Uint32(SENTINEL)) & (word != Uint32(SCALE_SENTINEL))


@cute.jit
def poll4(data, scale, first, stride, count: cutlass.Constexpr[int], col,
          width: cutlass.Constexpr[int]):  # fmt: skip
    """``poll`` of the MXFP4 box (``publish4``'s words)."""
    pending = Uint32(0)
    for i in cutlass.range_constexpr(count):
        if not _landed4(data, scale, first + i * stride, col, width):
            pending = pending | Uint32(1 << i)
    sgn, sgt = spin_start()
    while pending != 0:
        again = Uint32(0)
        for i in cutlass.range_constexpr(count):
            if (pending >> i) & 1:
                if not _landed4(data, scale, first + i * stride, col, width):
                    again = again | Uint32(1 << i)
        pending = again
        sgn, sgt = spin_tick(sgn, sgt, observed=pending, target=0)


@cute.jit
def rearm4(data, scale, row, col, width: cutlass.Constexpr[int]):
    """Re-arm this lane's MXFP4 data word of ``row`` and (lanes 0 / 16) its scale word in the local box."""
    store_words(data + (Int64(row) * (width // 2) + col // 2), (Uint32(SENTINEL),), scope="sys")
    if lane_owns_scale():
        where = scale + scale_offset(row, col // BLOCK, width // BLOCK)
        store_words(where, (Uint32(SCALE_SENTINEL),), scope="sys")


# ---- FLATW4 piece 1 v0.1 (wcore WCORER330.9, 12-07; SGLANG_K31_FLATW4_PUB, default off; RIG ONLY): MXFP4 rows, plain stores --
# quantize4 without the Lamport canonicalization: the bytes of the served KPK W4 token cast (w4.mxfp4_cast) for the 8 BF16-exact
# values this lane holds, the negative code 0 in nibble 7 of an otherwise-zero word kept (no box, so no sentinel to avoid).
# store4 writes the data word and (lanes 0 / 16) the scale word into this GPU's own buffers, at the offsets publish4 uses.
# Warp-collective, as quantize4.


@cute.jit
def quantize4_plain(values):
    """``quantize4`` without ``positive_zero32``: (data word, the 4-byte scale word of this lane's 128 columns (meaningful
    in lanes 0 and 16 of the warp)). Warp-collective."""
    amax = Float32(0)
    for i in cutlass.range_constexpr(8):
        amax = max_abs(amax, values[i])
    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1))
    amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, 2))
    e = ocp_scale_byte(amax)
    inv = ocp_inverse(e)
    word = Uint32(0)
    for i in cutlass.range_constexpr(8):
        word = word | (e2m1_nibble(values[i], inv) << (4 * i))
    sword = e | (shfl_down(e, 4) << 8) | (shfl_down(e, 8) << 16)
    sword = sword | (shfl_down(e, 12) << 24)
    return word, sword


@cute.jit
def store4(values, data, scale, row, col, width: cutlass.Constexpr[int]):
    """``store`` in MXFP4: this lane's 8 columns as one data word at ``data`` [rows, width / 2] bytes (plain store), the
    scale word (lanes 0 / 16) at ``scale`` in the F8_128x4 layout (``scale_offset``)."""
    word, sword = quantize4_plain(values)
    store_words(data + (Int64(row) * (width // 2) + col // 2), (word,))
    if lane_owns_scale():
        store_words(scale + scale_offset(row, col // BLOCK, width // BLOCK), (sword,))


# spin timeouts name the caller of these shared polls
register_poll_helper(__file__, "poll")
register_poll_helper(__file__, "poll4")  # F2'-W4 v0.1
