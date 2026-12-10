# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Verbatim MXFP4 arithmetic/query encoder extracted from record overlay; see SOURCE.md.
import torch
import triton
import triton.language as tl
MXFP4_BLOCK_SIZE = 32
_MXFP4_BLOCK = tl.constexpr(MXFP4_BLOCK_SIZE)

@triton.jit
def _fp32x2_to_fp4x2(x_lo, x_hi):
    # $1 is the high nibble, $2 the low nibble.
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
def _mxfp4_quant(x, HEAD_DIM: tl.constexpr):
    """MXFP4 of one ``HEAD_DIM`` fp32 row, same math as DeepSeek V4's
    ``_quantize_mxfp4_pair``. Returns ``(packed [HEAD_DIM // 2] uint8 with the
    even element in the low nibble, ue8m0 [HEAD_DIM // 32] uint8)``.

    cutedsl/dsa/index.py (mxfp4_scale) replays the PTX Triton emits for this
    scale: keep the two in step."""
    NUM_BLOCKS: tl.constexpr = HEAD_DIM // _MXFP4_BLOCK
    x_lo, x_hi = tl.split(tl.reshape(x, (NUM_BLOCKS, _MXFP4_BLOCK // 2, 2)))
    amax = tl.maximum(tl.max(tl.abs(x_lo), axis=1), tl.max(tl.abs(x_hi), axis=1))
    # ue8m0 block scale 2^ceil(log2(amax / 6)), floored at 6 * 2^-126.
    log2_scale = tl.math.ceil(tl.math.log2(tl.maximum(amax, 6.0 * (2**-126)) / 6.0))
    log2_scale = tl.minimum(tl.maximum(log2_scale, -127.0), 127.0)
    inv_scale = (1.0 / tl.math.exp2(log2_scale))[:, None]
    packed = _fp32x2_to_fp4x2(x_lo * inv_scale, x_hi * inv_scale)
    return tl.reshape(packed, (HEAD_DIM // 2,)), (log2_scale + 127.0).to(tl.uint8)


@triton.jit
def _mxfp4_q_quant_kernel(
    q_ptr,
    q_stride0,
    q_stride1,
    w_ptr,
    w_stride,
    q_out_ptr,
    q_out_stride0,
    q_scale_ptr,
    q_scale_stride0,
    w_out_ptr,
    w_out_stride,
    weight_scale,
    num_heads,
    HEAD_DIM: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
    EVEN_HEADS: tl.constexpr,
):
    """HEADS_PER_PROGRAM heads of one token. The MXFP4 blocks never straddle two
    heads, so the heads quantize as one row, each block exactly as alone."""
    HB: tl.constexpr = HEADS_PER_PROGRAM
    NUM_SCALES: tl.constexpr = HEAD_DIM // _MXFP4_BLOCK
    tok = tl.program_id(0).to(tl.int64)
    head0 = tl.program_id(1) * HB
    offs = tl.arange(0, HB * HEAD_DIM)
    head = head0 + offs // HEAD_DIM
    q_in = q_ptr + tok * q_stride0 + head * q_stride1 + offs % HEAD_DIM
    q = tl.load(q_in) if EVEN_HEADS else tl.load(q_in, mask=head < num_heads, other=0.0)
    # The ue8m0 block scales go to q_scale; the logits kernel applies them.
    packed, ue8m0 = _mxfp4_quant(q.to(tl.float32), HB * HEAD_DIM)
    # Packed rows of the output heads are contiguous (q_out [T, P, D / 2]).
    out = head0 * (HEAD_DIM // 2) + tl.arange(0, HB * HEAD_DIM // 2)
    scale = head0 * NUM_SCALES + tl.arange(0, HB * NUM_SCALES)
    heads = head0 + tl.arange(0, HB)
    q_out = q_out_ptr + tok * q_out_stride0 + out
    q_scale = q_scale_ptr + tok * q_scale_stride0 + scale
    w_in = w_ptr + tok * w_stride + heads
    w_out = w_out_ptr + tok * w_out_stride + heads
    if EVEN_HEADS:
        tl.store(q_out, packed)
        tl.store(q_scale, ue8m0)
        tl.store(w_out, tl.load(w_in).to(tl.float32) * weight_scale)
    else:
        tl.store(q_out, packed, mask=out < num_heads * (HEAD_DIM // 2))
        tl.store(q_scale, ue8m0, mask=scale < num_heads * NUM_SCALES)
        w = tl.load(w_in, mask=heads < num_heads)
        tl.store(w_out, w.to(tl.float32) * weight_scale, mask=heads < num_heads)


def mxfp4_q_quant(
    index_q: torch.Tensor,
    index_weights: torch.Tensor,
    weight_scale: float,
    padded_num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``index_q`` ``[T, H, D]`` to MXFP4 (one ue8m0 scale per 32
    values), the query format of the MXFP4 indexer key cache, and scale
    ``index_weights`` ``[T, H]`` by ``weight_scale``.

    Returns ``(q_packed [T, P, D // 2] uint8, q_scale [T, P] int32 packing the
    four ue8m0 bytes of each head, weights [T, P] fp32)`` where ``P =
    padded_num_heads``; heads ``[H, P)`` are zero.
    """
    num_tokens, num_heads, head_dim = index_q.shape
    assert index_q.stride(-1) == 1
    assert index_weights.shape == (num_tokens, num_heads)
    assert head_dim == 4 * MXFP4_BLOCK_SIZE
    alloc = torch.empty if padded_num_heads == num_heads else torch.zeros
    device = index_q.device
    q_packed = alloc(
        (num_tokens, padded_num_heads, head_dim // 2), dtype=torch.uint8, device=device
    )
    q_scale = alloc((num_tokens, padded_num_heads), dtype=torch.int32, device=device)
    weights = alloc((num_tokens, padded_num_heads), dtype=torch.float32, device=device)
    if num_tokens == 0:
        return q_packed, q_scale, weights
    q_scale_bytes = q_scale.view(torch.uint8)
    # One warp per program; heads per program by token count (GB300, 32 heads:
    # 2 at decode rows, 8 from 128 tokens, 16 from 1K; 16K tokens: 35 us
    # against 266 us at one head per program).
    hb = 2 if num_tokens < 128 else 8 if num_tokens < 1024 else 16
    heads_per_program = min(hb, triton.next_power_of_2(num_heads))
    grid = (num_tokens, triton.cdiv(num_heads, heads_per_program))
    _mxfp4_q_quant_kernel[grid](
        index_q,
        index_q.stride(0),
        index_q.stride(1),
        index_weights,
        index_weights.stride(0),
        q_packed,
        q_packed.stride(0),
        q_scale_bytes,
        q_scale_bytes.stride(0),
        weights,
        weights.stride(0),
        weight_scale,
        num_heads,
        HEAD_DIM=head_dim,
        HEADS_PER_PROGRAM=heads_per_program,
        EVEN_HEADS=num_heads % heads_per_program == 0,
        num_warps=1,
    )
    return q_packed, q_scale, weights
