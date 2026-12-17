# K3.1 (wexp WEXPR161.11, Claude Code): the GenPhase fused shared expert's input cast in ONE launch.
# BF16 rows -> MXFP8 E4M3 rows + E8M0 scales in the F8_128x4 (32x4x4 atom) swizzled layout, written straight
# into the kernel's capacity buffers (K3GenPhaseMoE.shared_input_buffers), so the served path needs no
# flashinfer cast + two copies. Recipe = FlashInfer mxfp8_quantize (cute-dsl; quantization_cute_dsl_utils
# float_to_ue8m0_fast / ue8m0_to_inv_scale_fast): per 32 elements t = amax * (1/448); SF byte = biased exponent
# of t, +1 when its mantissa is nonzero (not for a subnormal t with mantissa <= 0x400000), at most 254, and 0
# when t <= 0 (a zero block); x = e4m3_rn_satfinite(v * 2^(127 - SF)), with 2^(127 - SF) built as a float of
# exponent field max(254 - SF, 0) and 0 for SF 0 (so a zero or tiny block gives zero data).
# Swizzle as FlashInfer to_blocked: byte (r, c) of the [rows, cols] scale plane sits at
# ((r // 128) * (cols / 4) + c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4.
# Rows >= n are not written (the kernel ignores padding rows).
import torch
import triton
import triton.language as tl

VEC = 32


@triton.jit
def _k31_shared_cast_kernel(
    x_ptr,
    x_stride,
    q_ptr,
    q_stride,
    sf_ptr,
    n_rows,
    SF_COLS: tl.constexpr,
    CH: tl.constexpr,
    VEC_: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    offs = chunk * CH + tl.arange(0, CH)
    v = tl.load(x_ptr + row * x_stride + offs).to(tl.float32)
    vb = tl.reshape(v, (CH // VEC_, VEC_))
    amax = tl.max(tl.abs(vb), axis=1)
    t = amax * (1.0 / 448.0)
    bits = t.to(tl.int32, bitcast=True)
    exp_b = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    bump = ((mant != 0) & ~((exp_b == 0) & (mant <= 0x400000))).to(tl.int32)
    sf = tl.minimum(exp_b + bump, 254)
    sf = tl.where(t <= 0.0, 0, sf)
    inv = tl.where(sf == 0, 0, tl.maximum(254 - sf, 0) << 23).to(tl.float32, bitcast=True)
    q = (vb * tl.broadcast_to(inv[:, None], (CH // VEC_, VEC_))).to(tl.float8e4nv)
    tl.store(q_ptr + row * q_stride + offs, tl.reshape(q, (CH,)).to(tl.uint8, bitcast=True))
    sfb = sf.to(tl.uint8)
    c = chunk * (CH // VEC_) + tl.arange(0, CH // VEC_)
    pos = ((row // 128) * (SF_COLS // 4) + c // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + c % 4
    tl.store(sf_ptr + pos, sfb)


def cast_into(x: torch.Tensor, q_buf: torch.Tensor, sf_buf: torch.Tensor, ch: int = 512) -> None:
    """x [n, H] BF16 (unit inner stride) -> q_buf[:n] (E4M3, viewed as bytes) and the 128x4-swizzled scale
    bytes of rows < n in sf_buf (uint8, >= ceil(n / 128) * 128 * H / 32 bytes). One launch; n may be 0."""
    n, h = x.shape
    if n == 0:
        return
    if (
        x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or h % ch
        or ch % (VEC * 4)
        or q_buf.shape[1] != h
        or q_buf.shape[0] < n
        or q_buf.stride(1) != 1
        or sf_buf.dtype != torch.uint8
        or (h // VEC) % 4
        or sf_buf.numel() < -(-n // 128) * 128 * (h // VEC)
    ):
        raise ValueError(
            f"k31 shared cast: bad shapes x {tuple(x.shape)} {x.dtype} q {tuple(q_buf.shape)} sf {sf_buf.numel()}"
        )
    _k31_shared_cast_kernel[(n, h // ch)](
        x, x.stride(0), q_buf.view(torch.uint8), q_buf.stride(0), sf_buf, n,
        SF_COLS=h // VEC, CH=ch, VEC_=VEC,
    )


# wexp S4A4 (WEXPR345.4, Claude Code; apply_s4a4.py v0.2; RIG ONLY until its bundle LOO): the MXFP4 form of the cast above, for the
# fused shared expert in MXFP4 W4A4 (SGLANG_K31_WEXP_S4A4=1). Recipe = vk staging.py's MXFP4 branch (= FlashInfer
# quantize_mxfp4_block32): per 32 elements t = amax * (1/6) (0 when not finite), at least 2^-126; e = the biased exponent of t - 127,
# +1 when its mantissa is nonzero, clamped to [-126, 127]; SF byte e + 127; q = e2m1_rne_satfinite(v / 2^e) (IEEE division; NaN -> 0;
# a nibble that rounds to zero is +0), the even element in the low nibble. Scales in cast_into's F8_128x4 swizzle; rows >= n are not
# written. PLANT is a TEST MUTANT switch only (0 served): 1 swaps the nibbles, 2 drops the mantissa bump.


@triton.jit
def _k31_e2m1x2(x_hi, x_lo):
    """cvt.rn.satfinite.e2m1x2.f32 (as vk staging._e2m1x2): x_hi in the high nibble, x_lo in the low."""
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b8 tmp;
            cvt.rn.satfinite.e2m1x2.f32 tmp, $1, $2;
            cvt.u32.u8 $0, tmp;
        }
        """,
        constraints="=r,f,f",
        args=[x_hi, x_lo],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _k31_shared_cast4_kernel(
    x_ptr,
    x_stride,
    q_ptr,
    q_stride,
    sf_ptr,
    n_rows,
    SF_COLS: tl.constexpr,
    CH: tl.constexpr,
    VEC_: tl.constexpr,
    PLANT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    NB: tl.constexpr = CH // VEC_
    bcol = chunk * NB + tl.arange(0, NB)
    wj = tl.arange(0, VEC_ // 2)
    # bf16 pairs read as 32-bit words: one scale block per row of the [NB, VEC / 2] tile (as the vk stager).
    words = tl.load(
        x_ptr.to(tl.pointer_type(tl.uint32)) + row * (x_stride // 2) + bcol[:, None] * (VEC_ // 2) + wj[None, :]
    )
    lo = (words << 16).to(tl.float32, bitcast=True)
    hi = (words & 0xFFFF0000).to(tl.float32, bitcast=True)
    amax = tl.maximum(tl.max(tl.abs(lo), axis=1), tl.max(tl.abs(hi), axis=1))
    t = amax * (1.0 / 6.0)
    t = tl.where((t == t) & (t < float("inf")), t, 0.0)
    t = tl.maximum(t, 1.1754943508222875e-38)
    bits = t.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) - 127
    if PLANT != 2:
        e += ((bits & 0x7FFFFF) != 0).to(tl.int32)
    e = tl.minimum(tl.maximum(e, -126), 127)
    scale = ((e + 127) << 23).to(tl.float32, bitcast=True)[:, None]
    y_lo = tl.math.div_rn(lo, tl.broadcast_to(scale, lo.shape))
    y_hi = tl.math.div_rn(hi, tl.broadcast_to(scale, hi.shape))
    y_lo = tl.where(y_lo == y_lo, y_lo, 0.0)
    y_hi = tl.where(y_hi == y_hi, y_hi, 0.0)
    if PLANT == 1:
        packed = _k31_e2m1x2(y_lo, y_hi)
    else:
        packed = _k31_e2m1x2(y_hi, y_lo)
    zero_lo = (packed & 0x07) == 0
    zero_hi = (packed & 0x70) == 0
    packed = packed & tl.where(zero_lo, 0xF7, 0xFF).to(tl.uint8)
    packed = packed & tl.where(zero_hi, 0x7F, 0xFF).to(tl.uint8)
    tl.store(q_ptr + row * q_stride + bcol[:, None] * (VEC_ // 2) + wj[None, :], packed)
    pos = ((row // 128) * (SF_COLS // 4) + bcol // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + bcol % 4
    tl.store(sf_ptr + pos, (e + 127).to(tl.uint8))


def cast_into_mxfp4(x: torch.Tensor, q_buf: torch.Tensor, sf_buf: torch.Tensor, ch: int = 512, plant: int = 0) -> None:
    """x [n, H] BF16 (unit inner stride, even row stride) -> q_buf[:n] (E2M1 pairs [rows, H / 2], 1-byte storage) and the
    128x4-swizzled UE8M0 scale bytes of rows < n in sf_buf (uint8). One launch; n may be 0. plant: TEST MUTANT ONLY (0 served)."""
    n, h = x.shape
    if n == 0:
        return
    if (
        x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or x.stride(0) % 2
        or x.data_ptr() % 4
        or h % ch
        or ch % (VEC * 4)
        or q_buf.element_size() != 1
        or q_buf.dtype == torch.float8_e4m3fn
        or q_buf.shape[1] != h // 2
        or q_buf.shape[0] < n
        or q_buf.stride(1) != 1
        or sf_buf.dtype != torch.uint8
        or (h // VEC) % 4
        or sf_buf.numel() < -(-n // 128) * 128 * (h // VEC)
        or plant not in (0, 1, 2)
    ):
        raise ValueError(
            f"k31 shared MXFP4 cast: bad shapes x {tuple(x.shape)} {x.dtype} stride {tuple(x.stride())} q {tuple(q_buf.shape)} "
            f"{q_buf.dtype} sf {sf_buf.numel()} plant {plant}"
        )
    _k31_shared_cast4_kernel[(n, h // ch)](
        x, x.stride(0), q_buf.view(torch.uint8), q_buf.stride(0), sf_buf, n,
        SF_COLS=h // VEC, CH=ch, VEC_=VEC, PLANT=int(plant),
    )


def cast_into_served(x: torch.Tensor, q_buf: torch.Tensor, sf_buf: torch.Tensor) -> None:
    """The served shared-input cast for the buffer K3GenPhaseMoE allocated: cast_into for E4M3 (MXFP8, served default),
    cast_into_mxfp4 for FP4 storage (SGLANG_K31_WEXP_S4A4=1)."""
    if q_buf.dtype == torch.float8_e4m3fn:
        cast_into(x, q_buf, sf_buf)
    else:
        cast_into_mxfp4(x, q_buf, sf_buf)
