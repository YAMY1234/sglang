# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 block-scale weight GEMM for few-row, weight-bandwidth-bound projections (SM103/107).

Computes ``out[M, N] = x[M, K] @ (W[N, K] * S)^T`` where ``W`` is FP8 E4M3 with one
power-of-two (UE8M0) scale per 128x128 block and ``x`` is BF16 with ``M <= MAX_M``. It takes
the operands of ``fp8_swap_ab_gemm(..., disable_ue8m0_cast=True)``: the UE8M0-resmoothed
weight and its DeepGEMM-packed scale. Both shapes use whole 128-row tiles.

Low-M kernel (``M <= cutover(N, K) <= LOW_M_MAX``; kernel coordinates are swapped:
the weight's N rows are the UMMA M side):

* One CTA owns a 128-row weight tile and a contiguous K slice. The ``split_k`` CTAs that
  share a weight tile form a cluster and reduce-scatter their FP32 partials through DSMEM
  (one bulk copy per peer; each rank owns every ``split_k``-th 4-token column chunk).
* The MMA is ``tcgen05.mma.kind::mxf8f6f4.block_scale`` with 1x32 UE8M0 scale vectors.
  The activation is quantized inside the kernel to MXFP8 (E4M3 + one power-of-two scale
  per 1x32 group). Because a CTA's weight tile lies inside a single 128-row scale block,
  the weight block scale only depends on the K tile and is folded into the activation
  scale (``sfb = e_act + e_w - 127``); the weight scale operand is a constant 1.0. The
  weight therefore streams as raw FP8 codes with no expanded scale tensor.
* Warp roles: warp 0 streams the weight with TMA and never waits on the previous grid
  (PDL: with enough stages a CTA prefetches most of its weight slice while the previous
  kernel finishes), warp 1 issues the MMAs, warp 2 loads BF16 activation tiles with TMA
  after ``griddepcontrol.wait``, and ``quant_warps`` warps starting at warp 4 quantize
  activation tiles (round-robin over ``quant_groups`` groups) into the swizzled UMMA B
  layout. Warps 4-7 then run the epilogue (TMEM -> registers -> DSMEM reduce-scatter ->
  BF16 store).
* Shared memory is reused across phases: the activation ring becomes the reduction mailbox
  once every peer has finished quantizing, and the weight ring stages outgoing partials.

Mid-M path (``cutover(N, K) < M <= MAX_M``):

* A small kernel quantizes the activation to MXFP8 (FP8 codes + 1x32 UE8M0 scales already
  in the UMMA scale-factor layout). The GEMM is chained to it with PDL: its weight TMA warp
  starts streaming before the quantization finishes and only the activation producer waits.
* The GEMM uses the same swap-AB split-K cluster structure with UMMA N padded to a multiple
  of 32 tokens. The activation tile arrives by TMA (FP8) plus one bulk copy of its scales;
  the weight block exponent goes into the A scale operand, refreshed once per K tile.
* The epilogue double-buffers 32-column TMEM loads, reduce-scatters partials with
  ``st.async`` into the owner's DSMEM mailbox, and writes BF16 rows through a token-major
  shared staging buffer with 16-byte stores.

partials=True bypasses DSMEM exchange and writes FP32
[split_k, M, N] directly from TMEM fragments in either epilogue.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from .tactics import (
    CTA_K, MAX_M, MMA_M, N_ALIGN, SF_VEC, TILES, LowMTactic, MidMTactic,
    _ceil_div, _mid_mailbox_bytes, _sf_blocks, candidates, low_m_max_for,
    rule_split, select, validate_mid_tactic, validate_tactic,
)

_TMA_WARP = 0
_MMA_WARP = 1
_X_WARP = 2
_QUANT_WARP0 = 4
_QUANT_BARRIER_ID = 1
_QUANT_DONE_BARRIER_ID = 2
_EPI_BARRIER_ID = 3
_TMEM_COLS = 128
_SF_TMEM_COLS = 16
#: L2 eviction hint for the streamed weight (CacheHintSm90::EVICT_FIRST).
_EVICT_FIRST = 0x12F0000000000000
#: BF16 bit pattern of ~1e-4; activation groups below this amax share its scale.
_AMAX_FLOOR_BF16 = 0x38D2

# ---------------------------------------------------------------------------
# Inline PTX helpers
# ---------------------------------------------------------------------------


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )



@dsl_user_op
def griddepcontrol_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", loc=loc, ip=ip)


def _iv(value, *, loc=None, ip=None):
    return Int32(value).ir_value(loc=loc, ip=ip)


def _fv(value, *, loc=None, ip=None):
    return cutlass.Float32(value).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _lds_v4_b32(addr, *, loc=None, ip=None):
    """Load 16 bytes from shared memory as four 32-bit words."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _lds_v4_f32(addr, *, loc=None, ip=None):
    """Load four FP32 values from shared memory."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _sts_v2_b32(addr, v0, v1, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(v0, loc=loc, ip=ip), _iv(v1, loc=loc, ip=ip)],
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_v4_b32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(x, loc=loc, ip=ip) for x in (addr, v0, v1, v2, v3)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _abs_max_bf16x32(words, *, loc=None, ip=None):
    """|x| max of 32 BF16 values (16 packed words) as two packed BF16 magnitudes.

    ``max.xorsign.abs`` returns ``max(|a|, |b|)`` with a garbage sign bit, which
    ``ue8m0_of_amax`` masks off.
    """
    body = "".join(f"max.xorsign.abs.bf16x2 m{i}, ${2 * i + 1}, ${2 * i + 2};\n" for i in range(8))
    body += (
        "max.xorsign.abs.bf16x2 m0, m0, m1;\n"
        "max.xorsign.abs.bf16x2 m2, m2, m3;\n"
        "max.xorsign.abs.bf16x2 m4, m4, m5;\n"
        "max.xorsign.abs.bf16x2 m6, m6, m7;\n"
        "max.xorsign.abs.bf16x2 m0, m0, m2;\n"
        "max.xorsign.abs.bf16x2 m4, m4, m6;\n"
        "max.xorsign.abs.bf16x2 $0, m0, m4;\n"
    )
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc=loc, ip=ip) for w in words],
            "{\n.reg .b32 m0, m1, m2, m3, m4, m5, m6, m7;\n" + body + "}",
            "=r," + ",".join(["r"] * 16),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ue8m0_of_amax(packed_amax, *, loc=None, ip=None):
    """Biased exponent of ``2^ceil(log2(amax / 448))`` from two packed BF16 magnitudes.

    For ``amax = 2^E * (1 + f)``: ``amax / 448 <= 2^(E - 8)`` iff ``1 + f <= 1.75``,
    so the exponent is ``E - 8`` plus one when the 7-bit mantissa exceeds ``0x60``.
    """
    return Int32(
        _asm(
            T.i32(),
            [_iv(packed_amax, loc=loc, ip=ip)],
            "{\n"
            ".reg .b32 lo, hi, a, e, mant;\n"
            ".reg .pred p;\n"
            "and.b32 lo, $1, 0x7fff;\n"
            "shr.u32 hi, $1, 16;\n"
            "and.b32 hi, hi, 0x7fff;\n"
            "max.u32 a, lo, hi;\n"
            f"max.u32 a, a, {_AMAX_FLOOR_BF16};\n"
            "shr.u32 e, a, 7;\n"
            "and.b32 mant, a, 0x7f;\n"
            "setp.gt.u32 p, mant, 0x60;\n"
            "sub.u32 e, e, 8;\n"
            "@p add.u32 e, e, 1;\n"
            "mov.b32 $0, e;\n"
            "}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bf16x2_inv_scale(ue8m0, *, loc=None, ip=None):
    """Packed BF16x2 ``2^(127 - ue8m0)``."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(ue8m0, loc=loc, ip=ip)],
            "{\n"
            ".reg .b32 s, t;\n"
            "sub.u32 s, 254, $1;\n"
            "shl.b32 s, s, 7;\n"
            "shl.b32 t, s, 16;\n"
            "or.b32 $0, s, t;\n"
            "}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def quant_bf16x8_to_e4m3(w0, w1, w2, w3, inv_scale, *, loc=None, ip=None):
    """Scale eight BF16 values by the packed BF16x2 ``inv_scale`` and round to E4M3.

    The scale is a power of two, so the BF16 multiply is exact and the only rounding
    is the satfinite round-to-nearest conversion to E4M3.
    """
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_iv(x, loc=loc, ip=ip) for x in (w0, w1, w2, w3, inv_scale)],
        "{\n"
        ".reg .b32 p0, p1, p2, p3;\n"
        ".reg .b16 h0, h1, h2, h3;\n"
        "mul.rn.bf16x2 p0, $2, $6;\n"
        "mul.rn.bf16x2 p1, $3, $6;\n"
        "mul.rn.bf16x2 p2, $4, $6;\n"
        "mul.rn.bf16x2 p3, $5, $6;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h0, p0;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h1, p1;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h2, p2;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h3, p3;\n"
        "mov.b32 $0, {h0, h1};\n"
        "mov.b32 $1, {h2, h3};\n"
        "}",
        "=r,=r,r,r,r,r,r",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _sts_scale(addr, act_exp, w_exp, *, loc=None, ip=None):
    """Store the combined UE8M0 scale ``act_exp + w_exp - 127`` (clamped) as one byte."""
    _asm(
        None,
        [_iv(x, loc=loc, ip=ip) for x in (addr, act_exp, w_exp)],
        "{\n"
        ".reg .s32 v;\n"
        "add.s32 v, $1, $2;\n"
        "sub.s32 v, v, 127;\n"
        "max.s32 v, v, 0;\n"
        "min.s32 v, v, 254;\n"
        "st.shared.u8 [$0], v;\n"
        "}",
        "r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [
            _iv(addr, loc=loc, ip=ip),
            *(cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_copy_to_peer(dst_local, src, nbytes, mbar_local, peer, *, loc=None, ip=None):
    """Bulk-copy ``nbytes`` of local SMEM into a peer CTA's SMEM, crediting its mbarrier.

    ``dst_local`` and ``mbar_local`` are offsets in this CTA's SMEM window; they are mapped
    to the peer's window, which has the same layout.
    """
    _asm(
        None,
        [_iv(x, loc=loc, ip=ip) for x in (dst_local, src, nbytes, mbar_local, peer)],
        "{\n"
        ".reg .b32 rd, rb;\n"
        "mapa.shared::cluster.u32 rd, $0, $4;\n"
        "mapa.shared::cluster.u32 rb, $3, $4;\n"
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
        "[rd], [$1], $2, [rb];\n"
        "}",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_commit(*, loc=None, ip=None):
    _asm(None, [], "cp.async.bulk.commit_group;", "", loc=loc, ip=ip)


@dsl_user_op
def _bulk_wait_read(*, loc=None, ip=None):
    """Wait until committed bulk copies have finished reading their SMEM sources."""
    _asm(None, [], "cp.async.bulk.wait_group.read 0;", "", loc=loc, ip=ip)


@dsl_user_op
def _mbarrier_arrive_remote(local_mbar, peer, *, loc=None, ip=None):
    """Relaxed arrive on the mbarrier at the same SMEM offset in a peer CTA.

    Only used to signal that reads of the local activation ring are done; those loads
    have already returned (their values were consumed), so no release fence is needed.
    """
    _asm(
        None,
        [_iv(local_mbar, loc=loc, ip=ip), _iv(peer, loc=loc, ip=ip)],
        "{\n"
        ".reg .b32 rb;\n"
        "mapa.shared::cluster.u32 rb, $0, $1;\n"
        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [rb];\n"
        "}",
        "r,r",
        loc=loc,
        ip=ip,
    )


def _s2t_partition_sf(sSF: cute.Tensor, tSF: cute.Tensor):
    """S2T (SMEM -> TMEM) copy of a scale-factor operand, partitioned for one thread."""
    tCsSF_compact = cute.filter_zeros(sSF)
    tCtSF_compact = cute.filter_zeros(tSF)
    copy_atom = cute.make_copy_atom(
        tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), cutlass.Float8E8M0FNU
    )
    tiled_copy = tcgen05.make_s2t_copy(copy_atom, tCtSF_compact)
    thr_copy = tiled_copy.get_slice(0)
    tCsSF_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy, thr_copy.partition_S(tCsSF_compact))
    tCtSF_s2t = thr_copy.partition_D(tCtSF_compact)
    return tiled_copy, tCsSF_s2t, tCtSF_s2t


def mxfp8_quantize_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch reference of the MXFP8 quantization above: ``(xq, xs)`` of a BF16 ``[M, K]``
    activation, E4M3 ``xq [M, K]`` and row-major UE8M0 exponents ``xs [M, K / 32]``."""
    m, k = x.shape
    g = x.view(m, k // SF_VEC, SF_VEC)
    bits = g.abs().view(torch.int16).to(torch.int32) & 0x7FFF
    amax = bits.amax(dim=-1).clamp_min(_AMAX_FLOOR_BF16)
    e = (amax >> 7) - 8 + ((amax & 0x7F) > 0x60).to(torch.int32)
    inv = torch.pow(2.0, (127 - e).float()).to(torch.bfloat16)
    scaled = (g * inv.unsqueeze(-1)).float()
    xq = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(m, k)
    return xq, e.to(torch.uint8)


class Fp8BlockScaleLowMGemmKernel:
    """Swap-AB MXFP8 GEMM with in-kernel activation quantization."""

    def __init__(
        self,
        n: int,
        k: int,
        tactic: LowMTactic,
        use_pdl: bool,
        partials: bool,
    ):
        validate_tactic(n, k, tactic)
        self.partials = partials
        self.n = n
        self.k = k
        self.mma_n = tactic.mma_n
        self.split_k = tactic.split_k
        self.kt_total = k // CTA_K
        self.kt_max = _ceil_div(self.kt_total, self.split_k)
        self.a_stages = min(tactic.a_stages, self.kt_max)
        self.x_stages = min(tactic.x_stages, self.kt_max)
        self.b_stages = min(tactic.b_stages, self.kt_max)
        self.n_tiles = _ceil_div(n, MMA_M)
        self.use_pdl = use_pdl
        self.chunks_cap = _ceil_div(self.mma_n // 4, self.split_k)
        mailbox_bytes = (self.split_k - 1) * self.chunks_cap * MMA_M * 16
        self.xm_bytes = max(self.x_stages * self.mma_n * CTA_K * 2, 0 if partials else mailbox_bytes)
        self.staging_bytes = 0
        if self.split_k > 1 and not partials:
            self.staging_bytes = self.split_k * self.chunks_cap * MMA_M * 16
        self.mma_tiler = (MMA_M, self.mma_n, CTA_K)
        self.a_stage_bytes = MMA_M * CTA_K
        self.b_stage_bytes = self.mma_n * CTA_K
        self.x_stage_bytes = self.mma_n * CTA_K * 2
        self.sf_stage_bytes = 512
        self.quant_warps = tactic.quant_warps
        self.quant_groups = tactic.quant_groups
        self.warps_per_group = tactic.quant_warps // tactic.quant_groups
        self.quant_threads = 32 * tactic.quant_warps
        self.threads = 32 * _QUANT_WARP0 + self.quant_threads

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ):
        n, k = self.n, self.k
        mW = cute.make_tensor(w_ptr, cute.make_layout((n, k, 1), stride=(k, 1, n * k)))
        mX = cute.make_tensor(x_ptr, cute.make_layout((m, k), stride=(k, 1)))
        # DeepGEMM packed UE8M0 weight scale: int32 [N, ceil(K/512)], MN-major; byte
        # (kb % 4) of word (n, kb // 4) holds the exponent of block (n // 128, kb).
        mWS = cute.make_tensor(
            ws_ptr,
            cute.make_layout(
                (_ceil_div(n, MMA_M), (4, _ceil_div(k // CTA_K, 4))),
                stride=(MMA_M * 4, (1, 4 * n)),
            ),
        )
        rows = m * self.split_k if self.partials else m
        mOut = cute.make_tensor(out_ptr, cute.make_layout((rows, n), stride=(n, 1)))

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (MMA_M, self.mma_n),
        )
        a_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.a_stages
        )
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.b_stages
        )
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, SF_VEC, 1)
        sfb_layout = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, SF_VEC, self.b_stages
        )
        x_layout = cute.make_layout(
            (self.mma_n, CTA_K, self.x_stages), stride=(CTA_K, 1, self.mma_n * CTA_K)
        )

        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mW,
            cute.slice_(a_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_x, tma_tensor_x = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mX,
            cute.slice_(x_layout, (None, None, 0)),
            (self.mma_n, CTA_K),
        )

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            a_empty: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            x_full: cute.struct.MemRange[cutlass.Int64, self.x_stages]
            x_empty: cute.struct.MemRange[cutlass.Int64, self.x_stages]
            b_full: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            b_empty: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            acc_full: cutlass.Int64
            tmem_ready: cutlass.Int64
            tmem_free: cutlass.Int64
            mbox_full: cutlass.Int64
            peers_quantized: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            w_exp: cute.struct.MemRange[cutlass.Int32, self.kt_max]
            # Weight ring; reused to stage outgoing split-K partials after the mainloop.
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, max(cute.cosize(a_layout.outer), self.staging_bytes)
                ],
                1024,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(b_layout.outer)], 1024
            ]
            # Activation ring; reused as the split-K reduction mailbox after quantization.
            sXM: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.xm_bytes], 128]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_x,
            tma_tensor_x,
            mWS,
            mOut,
            m,
            a_layout,
            b_layout,
            sfa_layout,
            sfb_layout,
            x_layout,
        ).launch(
            grid=(self.n_tiles * self.split_k, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.split_k, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_x: cute.CopyAtom,
        mXt: cute.Tensor,
        mWS: cute.Tensor,
        mOut: cute.Tensor,
        m: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        x_layout: cute.Layout,
    ):
        S = self.split_k
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        rank = Int32(0)
        if cutlass.const_expr(S > 1):
            rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_tile = bidx // S

        kt_base = self.kt_total // S
        kt_rem = self.kt_total % S
        kt_count = Int32(kt_base)
        kt_start = rank * kt_base
        if cutlass.const_expr(kt_rem > 0):
            if rank < kt_rem:
                kt_count = kt_count + 1
                kt_start = kt_start + rank
            else:
                kt_start = kt_start + kt_rem

        storage = utils.SmemAllocator().allocate(self.shared_storage)
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        x_full = storage.x_full.data_ptr()
        x_empty = storage.x_empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        b_empty = storage.b_empty.data_ptr()
        acc_full = storage.acc_full
        tmem_ready = storage.tmem_ready
        tmem_free = storage.tmem_free
        mbox_full = storage.mbox_full
        peers_quantized = storage.peers_quantized
        tmem_holding_buf = storage.tmem_holding_buf

        if warp_idx == _TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_x)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.a_stages):
                    cute.arch.mbarrier_init(a_full + i, 1)
                    cute.arch.mbarrier_init(a_empty + i, 1)
                for i in cutlass.range_constexpr(self.x_stages):
                    cute.arch.mbarrier_init(x_full + i, 1)
                    cute.arch.mbarrier_init(x_empty + i, self.warps_per_group)
                for i in cutlass.range_constexpr(self.b_stages):
                    cute.arch.mbarrier_init(b_full + i, self.warps_per_group)
                    cute.arch.mbarrier_init(b_empty + i, 1)
                cute.arch.mbarrier_init(acc_full, 1)
                cute.arch.mbarrier_init(tmem_ready, 1)
                cute.arch.mbarrier_init(tmem_free, 4)
                cute.arch.mbarrier_init(mbox_full, 1)
                cute.arch.mbarrier_init(peers_quantized, max(S - 1, 1))
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(S > 1 and not self.partials):
            cute.arch.cluster_arrive_relaxed()

        if warp_idx == _TMA_WARP:
            # Weight producer: never waits on the previous grid.
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_launch_dependents()
            sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            gA = cute.local_tile(
                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            for kt in cutlass.range(kt_count, unroll=1):
                stage = kt % self.a_stages
                if kt >= self.a_stages:
                    cute.arch.mbarrier_wait(a_empty + stage, ((kt // self.a_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(a_full + stage, self.a_stage_bytes)
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, n_tile, kt_start + kt, 0)],
                    tAsA[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                    cache_policy=Int64(_EVICT_FIRST),
                )
        elif warp_idx == _X_WARP:
            # Activation producer: the only TMA that depends on the previous grid.
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_wait()
            sX = cute.make_tensor(
                cute.recast_ptr(storage.sXM.data_ptr(), dtype=cutlass.BFloat16), x_layout
            )
            gX = cute.local_tile(mXt, (self.mma_n, CTA_K), (0, None))
            tXsX, tXgX = cpasync.tma_partition(
                tma_atom_x,
                0,
                cute.make_layout(1),
                cute.group_modes(sX, 0, 2),
                cute.group_modes(gX, 0, 2),
            )
            stage_tx = self.x_stage_bytes
            for kt in cutlass.range(kt_count, unroll=1):
                stage = kt % self.x_stages
                if kt >= self.x_stages:
                    cute.arch.mbarrier_wait(x_empty + stage, ((kt // self.x_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(x_full + stage, stage_tx)
                cute.copy(
                    tma_atom_x,
                    tXgX[(None, kt_start + kt)],
                    tXsX[(None, stage)],
                    tma_bar_ptr=x_full + stage,
                )
        elif warp_idx == _MMA_WARP:
            self.mma_warp(
                tiled_mma,
                storage,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
                a_full,
                a_empty,
                b_full,
                b_empty,
                acc_full,
                tmem_ready,
                tmem_free,
                tmem_holding_buf,
                kt_count,
            )
        elif warp_idx >= _QUANT_WARP0:
            q = tidx - _QUANT_WARP0 * 32
            self.quantize_activations(
                storage,
                mWS,
                q,
                n_tile,
                kt_start,
                kt_count,
                x_full,
                x_empty,
                b_full,
                b_empty,
            )
            if cutlass.const_expr(S > 1 and not self.partials):
                # The activation ring becomes the split-K mailbox: tell every peer once
                # all quantization warps are done reading it.
                cute.arch.barrier(
                    barrier_id=_QUANT_DONE_BARRIER_ID, number_of_threads=self.quant_threads
                )
                if warp_idx < _QUANT_WARP0 + 4:
                    # Peers' mbarriers are initialized once the start-up cluster barrier
                    # completes (``barrier.cluster.wait`` is warp-aligned).
                    cute.arch.cluster_wait()
                    if q == 0:
                        for p in cutlass.range_constexpr(1, S):
                            _mbarrier_arrive_remote(peers_quantized.toint(), (rank + p) % S)
            if warp_idx < _QUANT_WARP0 + 4:
                self.epilogue(
                    tiled_mma,
                    storage,
                    mOut,
                    m,
                    q,
                    n_tile,
                    rank,
                    acc_full,
                    tmem_ready,
                    tmem_free,
                    mbox_full,
                    peers_quantized,
                    tmem_holding_buf,
                )

    @cute.jit
    def mma_warp(
        self,
        tiled_mma: cute.TiledMma,
        storage,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        a_full,
        a_empty,
        b_full,
        b_empty,
        acc_full,
        tmem_ready,
        tmem_free,
        tmem_holding_buf,
        kt_count: Int32,
    ):
        cute.arch.alloc_tmem(_TMEM_COLS, tmem_holding_buf)
        cute.arch.relinquish_tmem_alloc_permit()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(tmem_ready)

        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.mma_n, dtype=cutlass.Float8E8M0FNU)
        tCtSFA = cute.make_tensor(
            sfa_tmem_ptr,
            blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, SF_VEC, cute.slice_(sfa_layout, (None, None, None, 0))
            ),
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + self.mma_n + _SF_TMEM_COLS, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, SF_VEC, cute.slice_(sfb_layout, (None, None, None, 0))
            ),
        )
        s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = _s2t_partition_sf(
            storage.sSFA.get_tensor(sfa_layout), tCtSFA
        )
        s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = _s2t_partition_sf(
            storage.sSFB.get_tensor(sfb_layout), tCtSFB
        )

        # The weight scale is folded into SFB, so SFA is a constant 1.0 (UE8M0 127).
        lane = cute.arch.lane_idx()
        one4 = Int32(0x7F7F7F7F)
        _sts_v4_b32(storage.sSFA.data_ptr().toint() + lane * 16, one4, one4, one4, one4)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        cute.copy(s2t_sfa, tCsSFA_s2t[(None, None, None, None, 0)], tCtSFA_s2t)

        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        num_kphases = cute.size(tCrA, mode=[2])

        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        for kt in cutlass.range(kt_count, unroll=1):
            a_stage = kt % self.a_stages
            b_stage = kt % self.b_stages
            cute.arch.mbarrier_wait(a_full + a_stage, (kt // self.a_stages) & 1)
            cute.arch.mbarrier_wait(b_full + b_stage, (kt // self.b_stages) & 1)
            cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, b_stage)], tCtSFB_s2t)
            for kp in cutlass.range_constexpr(num_kphases):
                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                cute.gemm(
                    tiled_mma,
                    tCtAcc,
                    tCrA[(None, None, kp, a_stage)],
                    tCrB[(None, None, kp, b_stage)],
                    tCtAcc,
                )
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(a_empty + a_stage)
                tcgen05.commit(b_empty + b_stage)
        with cute.arch.elect_one():
            tcgen05.commit(acc_full)

        cute.arch.mbarrier_wait(tmem_free, 0)
        cute.arch.dealloc_tmem(acc_tmem_ptr, _TMEM_COLS)

    @cute.jit
    def quantize_activations(
        self,
        storage,
        mWS: cute.Tensor,
        q: Int32,
        n_tile: Int32,
        kt_start: Int32,
        kt_count: Int32,
        x_full,
        x_empty,
        b_full,
        b_empty,
    ):
        """Quantize BF16 activation tiles into the swizzled MXFP8 UMMA B layout.

        K tiles are dealt round-robin to ``quant_groups`` groups of warps, so several tiles
        are in flight at once; ring slot ``kt % stages`` is then always served by the same
        group. Within a tile, one work item is one (row, 32-element K group): four 16-byte
        loads, one UE8M0 scale, 32 E4M3 bytes, split evenly over the group's lanes.
        """
        nthr = self.quant_threads
        w_exp = storage.w_exp.get_tensor(cute.make_layout(self.kt_max))
        for kt in cutlass.range(q, kt_count, nthr, unroll=1):
            w_exp[kt] = Int32(mWS[n_tile, kt_start + kt])
        cute.arch.barrier(barrier_id=_QUANT_BARRIER_ID, number_of_threads=nthr)

        x_base = storage.sXM.data_ptr().toint()
        b_base = storage.sB.data_ptr().toint()
        sf_base = storage.sSFB.data_ptr().toint()
        group_threads = 32 * self.warps_per_group
        gq = q % group_threads
        for kt in cutlass.range(q // group_threads, kt_count, self.quant_groups, unroll=1):
            x_stage = kt % self.x_stages
            b_stage = kt % self.b_stages
            cute.arch.mbarrier_wait(x_full + x_stage, (kt // self.x_stages) & 1)
            if kt >= self.b_stages:
                cute.arch.mbarrier_wait(b_empty + b_stage, ((kt // self.b_stages) & 1) ^ 1)
            e_w = w_exp[kt]
            xs = x_base + x_stage * self.x_stage_bytes
            bs = b_base + b_stage * self.b_stage_bytes
            ss = sf_base + b_stage * self.sf_stage_bytes
            for j in cutlass.range_constexpr(self.mma_n * 4 // group_threads):
                item = gq + group_threads * j
                r = item >> 2
                g = item & 3
                # Rotate the 16-byte chunk order so a quarter-warp hits 8 distinct banks.
                rot = item >> 1
                xrow = xs + r * (CTA_K * 2) + g * 64
                ws = []
                for v in cutlass.range_constexpr(4):
                    ws.append(_lds_v4_b32(xrow + ((v + rot) & 3) * 16))
                amax = _abs_max_bf16x32([w for quad in ws for w in quad])
                e_a = ue8m0_of_amax(amax)
                inv = bf16x2_inv_scale(e_a)
                brow = bs + r * CTA_K
                swz = r & 7
                for v in cutlass.range_constexpr(4):
                    sub = (v + rot) & 3
                    p0, p1 = quant_bf16x8_to_e4m3(*ws[v], inv)
                    unit = g * 2 + (sub >> 1)
                    _sts_v2_b32(brow + ((unit ^ swz) << 4) + (sub & 1) * 8, p0, p1)
                _sts_scale(ss + (r & 31) * 16 + (r >> 5) * 4 + g, e_a, e_w)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(x_empty + x_stage)
                cute.arch.mbarrier_arrive(b_full + b_stage)

    @cute.jit
    def epilogue(
        self,
        tiled_mma: cute.TiledMma,
        storage,
        mOut: cute.Tensor,
        m: Int32,
        q: Int32,
        n_tile: Int32,
        rank: Int32,
        acc_full,
        tmem_ready,
        tmem_free,
        mbox_full,
        peers_quantized,
        tmem_holding_buf,
    ):
        S = self.split_k
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
        cute.arch.mbarrier_wait(tmem_ready, 0)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        tAcc = tCtAcc[((None, None), 0, 0)]
        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(self.mma_n)), cutlass.Float32
        )
        tiled_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc)
        thr_t2r = tiled_t2r.get_slice(q)
        tTR_tAcc = thr_t2r.partition_S(tAcc)
        tTR_cAcc = thr_t2r.partition_D(cute.make_identity_tensor((MMA_M, self.mma_n)))
        rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, cutlass.Float32)

        cute.arch.mbarrier_wait(acc_full, 0)
        cute.copy(tiled_t2r, tTR_tAcc, rAcc)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(tmem_free)

        n_base = n_tile * MMA_M
        nchunks = cute.size(rAcc) // 4
        if cutlass.const_expr(self.partials):
            for i in cutlass.range_constexpr(nchunks * 4):
                row, col = tTR_cAcc[i]
                if col < m:
                    mOut[rank * m + col, n_base + row] = rAcc[i]
        elif cutlass.const_expr(S == 1):
            for i in cutlass.range_constexpr(nchunks * 4):
                row, col = tTR_cAcc[i]
                if col < m:
                    mOut[col, n_base + row] = rAcc[i].to(cutlass.BFloat16)
        else:
            # Reduce-scatter over 4-column chunks: chunk c is owned by rank c % S. Every
            # thread holds one accumulator row. Partials for each owner are staged in the
            # (now dead) weight ring as [chunk][row] and pushed with one bulk DSMEM copy per
            # owner into its mailbox (its dead activation ring), laid out [peer][chunk][row].
            mbox_base = storage.sXM.data_ptr().toint()
            stage_base = storage.sA.data_ptr().toint()
            mbar_addr = mbox_full.toint()
            slot_bytes = self.chunks_cap * MMA_M * 16
            my_chunks = Int32(0)
            for c in cutlass.range_constexpr(nchunks):
                _, col0 = tTR_cAcc[4 * c]
                if col0 < m:
                    if rank == c % S:
                        my_chunks = my_chunks + 1
                    else:
                        _sts_v4_f32(
                            stage_base + (c % S) * slot_bytes + ((c // S) * MMA_M + q) * 16,
                            rAcc[4 * c],
                            rAcc[4 * c + 1],
                            rAcc[4 * c + 2],
                            rAcc[4 * c + 3],
                        )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=_EPI_BARRIER_ID, number_of_threads=MMA_M)
            if q == 0:
                cute.arch.mbarrier_wait(peers_quantized, 0)
                for o in cutlass.range_constexpr(S):
                    if rank != o:
                        sent = Int32(0)
                        for c in cutlass.range_constexpr(o, nchunks, S):
                            _, col0 = tTR_cAcc[4 * c]
                            if col0 < m:
                                sent = sent + 1
                        if sent > 0:
                            slot = rank
                            if rank > o:
                                slot = rank - 1
                            _bulk_copy_to_peer(
                                mbox_base + slot * slot_bytes,
                                stage_base + o * slot_bytes,
                                sent * (MMA_M * 16),
                                mbar_addr,
                                o,
                            )
                _bulk_commit()
            if my_chunks > 0:
                if q == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbox_full, my_chunks * ((S - 1) * MMA_M * 16)
                    )
                cute.arch.mbarrier_wait(mbox_full, 0)
                for c in cutlass.range_constexpr(nchunks):
                    _, col0 = tTR_cAcc[4 * c]
                    if col0 < m:
                        if rank == c % S:
                            for p in cutlass.range_constexpr(S - 1):
                                v0, v1, v2, v3 = _lds_v4_f32(
                                    mbox_base + p * slot_bytes + ((c // S) * MMA_M + q) * 16
                                )
                                rAcc[4 * c] = rAcc[4 * c] + v0
                                rAcc[4 * c + 1] = rAcc[4 * c + 1] + v1
                                rAcc[4 * c + 2] = rAcc[4 * c + 2] + v2
                                rAcc[4 * c + 3] = rAcc[4 * c + 3] + v3
                            for j in cutlass.range_constexpr(4):
                                row, col = tTR_cAcc[4 * c + j]
                                if col < m:
                                    mOut[col, n_base + row] = rAcc[4 * c + j].to(cutlass.BFloat16)
            if q == 0:
                # The staging buffer must stay valid until the copies have read it.
                _bulk_wait_read()


# ---------------------------------------------------------------------------
# Mid-M path (M up to 256): standalone MXFP8 activation quantization + GEMM with a
# TMA-loaded FP8 activation operand.
# ---------------------------------------------------------------------------

@dsl_user_op
def _ldg_v4_b32(addr, *, loc=None, ip=None):
    """Load 16 bytes from global memory as four 32-bit words."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _stg_v4_b32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_u8(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_load_g2s(dst_smem, src_gmem, nbytes, mbar, *, loc=None, ip=None):
    """Bulk-copy ``nbytes`` from global memory into local SMEM, crediting ``mbar``."""
    _asm(
        None,
        [
            _iv(dst_smem, loc=loc, ip=ip),
            Int64(src_gmem).ir_value(loc=loc, ip=ip),
            _iv(nbytes, loc=loc, ip=ip),
            _iv(mbar, loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_async_v4_f32(local_addr, v0, v1, v2, v3, local_mbar, peer, *, loc=None, ip=None):
    """Store four FP32 values into a peer CTA's SMEM, crediting its mbarrier."""
    _asm(
        None,
        [
            _iv(local_addr, loc=loc, ip=ip),
            *(cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)),
            _iv(local_mbar, loc=loc, ip=ip),
            _iv(peer, loc=loc, ip=ip),
        ],
        "{\n"
        ".reg .b32 ra, rb;\n"
        "mapa.shared::cluster.u32 ra, $0, $6;\n"
        "mapa.shared::cluster.u32 rb, $5, $6;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [ra], {$1, $2, $3, $4}, [rb];\n"
        "}",
        "r,f,f,f,f,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_u16(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.shared.u16 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32_to_bf16_bits(value, *, loc=None, ip=None):
    """Round-to-nearest-even FP32 -> BF16, returned in the low 16 bits of an Int32."""
    return Int32(
        _asm(
            T.i32(),
            [cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 h;\ncvt.rn.bf16.f32 h, $1;\ncvt.u32.u16 $0, h;\n}",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _min_s32(a, b, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "min.s32 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


class MxFp8QuantKernel:
    """``x`` BF16 ``[M, K]`` -> E4M3 ``[M, K]`` + UE8M0 1x32 scales for the mid-M GEMM.

    One work item is one (row, 32-element group), quantized exactly like the low-M
    kernel's in-kernel path; each thread issues the loads of its items before
    converting any. CTAs are small so they fit next to a resident GEMM CTA (which
    launches early via PDL and streams its weights meanwhile).
    Scales are written in the tcgen05 scale-factor atom layout ``[K/128][sf_blocks][512 B]``
    with atom byte ``(r % 32) * 16 + (r // 32) * 4 + k32 % 4``, so the GEMM moves one
    contiguous ``sf_blocks * 512`` byte block per K tile. Rows past ``M`` (up to
    ``128 * sf_blocks``) get the neutral scale 1.0.
    """

    _THREADS = 128

    def __init__(self, k: int, sf_blocks: int, use_pdl: bool, items: int):
        self.k = k
        self.sf_blocks = sf_blocks
        self.groups = k // SF_VEC
        self.items = MMA_M * sf_blocks * self.groups
        self.items_per_thread = items
        self.ctas = _ceil_div(self.items, self._THREADS * items)
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        xq_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x_ptr, xq_ptr, xs_ptr, m).launch(
            grid=(self.ctas, 1, 1),
            block=(self._THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(self, x_ptr: cute.Pointer, xq_ptr: cute.Pointer, xs_ptr: cute.Pointer, m: Int32):
        if cutlass.const_expr(self.use_pdl):
            # The GEMM only reads this grid's results after its own griddepcontrol.wait;
            # let it launch right away so its weight stream overlaps this kernel.
            griddepcontrol_launch_dependents()
            griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        ipt = self.items_per_thread
        rX = cute.make_rmem_tensor((ipt * 16,), Int32)
        # Issue every load first; out-of-range items re-read a valid row and are not stored.
        for it in cutlass.range_constexpr(ipt):
            item = _min_s32(
                bidx * self._THREADS + tidx + it * (self.ctas * self._THREADS), self.items - 1
            )
            r = _min_s32(item // self.groups, m - 1)
            g = item - (item // self.groups) * self.groups
            src = x_ptr.toint() + Int64(r * self.k + g * SF_VEC) * 2
            for v in cutlass.range_constexpr(4):
                w0, w1, w2, w3 = _ldg_v4_b32(src + v * 16)
                rX[it * 16 + v * 4] = w0
                rX[it * 16 + v * 4 + 1] = w1
                rX[it * 16 + v * 4 + 2] = w2
                rX[it * 16 + v * 4 + 3] = w3
        for it in cutlass.range_constexpr(ipt):
            item = bidx * self._THREADS + tidx + it * (self.ctas * self._THREADS)
            if item < self.items:
                r = item // self.groups
                g = item - r * self.groups
                rr = r & (MMA_M - 1)
                sf_off = ((g >> 2) * self.sf_blocks + (r >> 7)) * 512
                sf_off = sf_off + (rr & 31) * 16 + (rr >> 5) * 4 + (g & 3)
                sf_addr = xs_ptr.toint() + Int64(sf_off)
                if r < m:
                    ws = [rX[it * 16 + i] for i in range(16)]
                    e_a = ue8m0_of_amax(_abs_max_bf16x32(ws))
                    inv = bf16x2_inv_scale(e_a)
                    packed = []
                    for v in cutlass.range_constexpr(4):
                        p0, p1 = quant_bf16x8_to_e4m3(*ws[4 * v : 4 * v + 4], inv)
                        packed.extend((p0, p1))
                    dst = xq_ptr.toint() + Int64(r * self.k + g * SF_VEC)
                    _stg_v4_b32(dst, *packed[:4])
                    _stg_v4_b32(dst + 16, *packed[4:])
                    _stg_u8(sf_addr, e_a)
                else:
                    _stg_u8(sf_addr, Int32(127))


class Fp8BlockScaleMidMGemmKernel:
    """Swap-AB MXFP8 GEMM fed by MxFp8QuantKernel. SFA holds the weight scale."""

    _B_WARP = 2
    _EPI_WARP0 = 4

    def __init__(
        self,
        n: int,
        k: int,
        tactic: MidMTactic,
        use_pdl: bool,
        partials: bool,
    ):
        validate_mid_tactic(n, k, tactic)
        self.partials = partials
        self.epi_groups = tactic.epi_groups if partials or tactic.split_k == 1 else 0
        self.flat = partials and self.epi_groups > 0
        self.threads = 32 * self._EPI_WARP0 + MMA_M * max(1, self.epi_groups)
        self.n = n
        self.k = k
        self.mma_n = tactic.mma_n
        self.split_k = tactic.split_k
        self.kt_total = k // CTA_K
        self.kt_max = _ceil_div(self.kt_total, self.split_k)
        self.a_stages = min(tactic.a_stages, self.kt_max)
        self.b_stages = min(tactic.b_stages, self.kt_max)
        self.n_tiles = _ceil_div(n, MMA_M)
        self.use_pdl = use_pdl
        self.mma_tiler = (MMA_M, self.mma_n, CTA_K)
        self.a_stage_bytes = MMA_M * CTA_K
        self.b_stage_bytes = self.mma_n * CTA_K
        self.sf_blocks = _sf_blocks(self.mma_n)
        self.sfb_stage_bytes = self.sf_blocks * 512
        self.chunks = self.mma_n // 4
        self.chunks_cap = _ceil_div(self.chunks, self.split_k)
        self.a_region_bytes = self.a_stages * self.a_stage_bytes
        if not partials:
            self.a_region_bytes = max(self.a_region_bytes, _mid_mailbox_bytes(tactic))
        self.out_stage_bytes = 0 if partials else self.mma_n * MMA_M * 2
        # Accumulator columns plus SFA / SFB columns, rounded to a power of two.
        cols = self.mma_n + 2 * _SF_TMEM_COLS
        self.tmem_cols = 1 << (cols - 1).bit_length()
        self.blk = min(32, self.mma_n)
        self.sfa_stages = self.kt_max

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        xq_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ):
        n, k = self.n, self.k
        mW = cute.make_tensor(w_ptr, cute.make_layout((n, k, 1), stride=(k, 1, n * k)))
        mXq = cute.make_tensor(xq_ptr, cute.make_layout((m, k, 1), stride=(k, 1, m * k)))
        mWS = cute.make_tensor(
            ws_ptr,
            cute.make_layout(
                (_ceil_div(n, MMA_M), (4, _ceil_div(k // CTA_K, 4))),
                stride=(MMA_M * 4, (1, 4 * n)),
            ),
        )
        rows = m * self.split_k if self.partials else m
        mOut = cute.make_tensor(out_ptr, cute.make_layout((rows, n), stride=(n, 1)))

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (MMA_M, self.mma_n),
        )
        a_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.a_stages
        )
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.b_stages
        )
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, SF_VEC, self.sfa_stages
        )
        sfb_layout = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, SF_VEC, self.b_stages
        )
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mW,
            cute.slice_(a_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mXq,
            cute.slice_(b_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            a_empty: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            b_full: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            b_empty: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            acc_full: cutlass.Int64
            tmem_ready: cutlass.Int64
            tmem_free: cutlass.Int64
            mbox_full: cutlass.Int64
            peers_done: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            # Weight ring; reused as the split-K mailbox after the mainloop.
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, self.a_region_bytes], 1024
            ]
            # Activation ring; reused to stage the BF16 output tile token-major.
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, max(cute.cosize(b_layout.outer), self.out_stage_bytes)
                ],
                1024,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            xs_ptr,
            mWS,
            mOut,
            m,
            a_layout,
            b_layout,
            sfa_layout,
            sfb_layout,
        ).launch(
            grid=(self.n_tiles * self.split_k, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(1 if self.flat else self.split_k, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        xs_ptr: cute.Pointer,
        mWS: cute.Tensor,
        mOut: cute.Tensor,
        m: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
    ):
        S = self.split_k
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        rank = Int32(0)
        n_tile = bidx // S
        if cutlass.const_expr(self.flat):
            rank = bidx % S
        elif cutlass.const_expr(S > 1):
            rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())

        kt_base = self.kt_total // S
        kt_rem = self.kt_total % S
        kt_count = Int32(kt_base)
        kt_start = rank * kt_base
        if cutlass.const_expr(kt_rem > 0):
            if rank < kt_rem:
                kt_count = kt_count + 1
                kt_start = kt_start + rank
            else:
                kt_start = kt_start + kt_rem

        storage = utils.SmemAllocator().allocate(self.shared_storage)
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        b_empty = storage.b_empty.data_ptr()

        if warp_idx == _TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.a_stages):
                    cute.arch.mbarrier_init(a_full + i, 1)
                    cute.arch.mbarrier_init(a_empty + i, 1)
                for i in cutlass.range_constexpr(self.b_stages):
                    cute.arch.mbarrier_init(b_full + i, 1)
                    cute.arch.mbarrier_init(b_empty + i, 1)
                cute.arch.mbarrier_init(storage.acc_full, 1)
                cute.arch.mbarrier_init(storage.tmem_ready, 1)
                cute.arch.mbarrier_init(storage.tmem_free, 4 * max(1, self.epi_groups))
                cute.arch.mbarrier_init(storage.mbox_full, 1)
                cute.arch.mbarrier_init(storage.peers_done, max(S - 1, 1))
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(S > 1 and not self.partials):
            cute.arch.cluster_arrive_relaxed()

        if warp_idx == _TMA_WARP:
            # Weight producer: never waits on the previous grid.
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_launch_dependents()
            sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            gA = cute.local_tile(
                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            for kt in cutlass.range(kt_count, unroll=1):
                stage = kt % self.a_stages
                if kt >= self.a_stages:
                    cute.arch.mbarrier_wait(a_empty + stage, ((kt // self.a_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(a_full + stage, self.a_stage_bytes)
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, n_tile, kt_start + kt, 0)],
                    tAsA[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                    cache_policy=Int64(_EVICT_FIRST),
                )
        elif warp_idx == self._B_WARP:
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_wait()
            sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
            gB = cute.local_tile(
                mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            tCgB = tiled_mma.get_slice(0).partition_B(gB)
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )
            sfb_base = storage.sSFB.data_ptr().toint()
            for kt in cutlass.range(kt_count, unroll=1):
                stage = kt % self.b_stages
                if kt >= self.b_stages:
                    cute.arch.mbarrier_wait(b_empty + stage, ((kt // self.b_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        b_full + stage, self.b_stage_bytes + self.sfb_stage_bytes
                    )
                    _bulk_load_g2s(
                        sfb_base + stage * self.sfb_stage_bytes,
                        xs_ptr.toint() + Int64((kt_start + kt) * self.sfb_stage_bytes),
                        self.sfb_stage_bytes,
                        (b_full + stage).toint(),
                    )
                cute.copy(
                    tma_atom_b,
                    tBgB[(None, 0, kt_start + kt, 0)],
                    tBsB[(None, stage)],
                    tma_bar_ptr=b_full + stage,
                )
        elif warp_idx == _MMA_WARP:
            self.mma_warp(
                tiled_mma,
                storage,
                mWS,
                n_tile,
                kt_start,
                kt_count,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
            )
        elif warp_idx >= self._EPI_WARP0:
            if cutlass.const_expr(self.epi_groups > 0):
                self.drain(tiled_mma, storage, mOut, m, tidx - 32 * self._EPI_WARP0, n_tile, rank)
            else:
                self.epilogue(
                    tiled_mma,
                    storage,
                    mOut,
                    m,
                    tidx - 32 * self._EPI_WARP0,
                    n_tile,
                    rank,
                )

    @cute.jit
    def mma_warp(
        self,
        tiled_mma: cute.TiledMma,
        storage,
        mWS: cute.Tensor,
        n_tile: Int32,
        kt_start: Int32,
        kt_count: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
    ):
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        b_empty = storage.b_empty.data_ptr()
        lane = cute.arch.lane_idx()

        sfa_base = storage.sSFA.data_ptr().toint()
        exps = []
        for j in cutlass.range_constexpr(_ceil_div(self.kt_max, 32)):
            e = Int32(127)
            if lane + 32 * j < kt_count:
                e = Int32(mWS[n_tile, kt_start + lane + 32 * j])
            exps.append(e)
        for kt in cutlass.range(kt_count, unroll=8 if self.epi_groups else 1):
            e = cute.arch.shuffle_sync(exps[0], kt & 31)
            for j in cutlass.range_constexpr(1, len(exps)):
                ej = cute.arch.shuffle_sync(exps[j], kt & 31)
                if (kt >> 5) == j:
                    e = ej
            word = e * Int32(0x01010101)
            _sts_v4_b32(sfa_base + kt * 512 + lane * 16, word, word, word, word)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()

        cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding_buf)
        cute.arch.relinquish_tmem_alloc_permit()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(storage.tmem_ready)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + self.mma_n, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, SF_VEC, cute.slice_(sfa_layout, (None, None, None, 0))
            ),
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + self.mma_n + _SF_TMEM_COLS, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, SF_VEC, cute.slice_(sfb_layout, (None, None, None, 0))
            ),
        )
        s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = _s2t_partition_sf(
            storage.sSFA.get_tensor(sfa_layout), tCtSFA
        )
        s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = _s2t_partition_sf(
            storage.sSFB.get_tensor(sfb_layout), tCtSFB
        )
        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        num_kphases = cute.size(tCrA, mode=[2])

        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        for kt in cutlass.range(kt_count, unroll=1):
            a_stage = kt % self.a_stages
            b_stage = kt % self.b_stages
            cute.arch.mbarrier_wait(a_full + a_stage, (kt // self.a_stages) & 1)
            cute.arch.mbarrier_wait(b_full + b_stage, (kt // self.b_stages) & 1)
            cute.copy(s2t_sfa, tCsSFA_s2t[(None, None, None, None, kt)], tCtSFA_s2t)
            cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, b_stage)], tCtSFB_s2t)
            for kp in cutlass.range_constexpr(num_kphases):
                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                cute.gemm(
                    tiled_mma,
                    tCtAcc,
                    tCrA[(None, None, kp, a_stage)],
                    tCrB[(None, None, kp, b_stage)],
                    tCtAcc,
                )
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(a_empty + a_stage)
                tcgen05.commit(b_empty + b_stage)
        with cute.arch.elect_one():
            tcgen05.commit(storage.acc_full)

        cute.arch.mbarrier_wait(storage.tmem_free, 0)
        cute.arch.dealloc_tmem(acc_tmem_ptr, self.tmem_cols)

    @cute.jit
    def drain(self, tiled_mma: cute.TiledMma, storage, mOut: cute.Tensor, m: Int32,
              tid: Int32, n_tile: Int32, rank: Int32):
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
        cute.arch.mbarrier_wait(storage.tmem_ready, 0)
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding_buf
        )
        group = cute.arch.make_warp_uniform(tid // MMA_M)
        # Warp groups read disjoint 32-token stripes with a static TMEM copy layout.
        acc_ptr = acc_ptr + group * 32
        shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc = cute.make_tensor(acc_ptr, tiled_mma.make_fragment_C(shape).layout)
        tile = acc[((None, None), 0, 0)]
        blk = 32
        layout = (MMA_M, blk)
        load = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(blk)), cutlass.Float32),
            cute.local_tile(tile, layout, (0, 0)),
        )
        lane = tid % MMA_M
        thr = load.get_slice(lane)
        reg_shape = thr.partition_D(cute.make_identity_tensor(layout)).shape
        col = n_tile * MMA_M + lane
        offset = Int32(0)
        if cutlass.const_expr(self.partials):
            offset = rank * m
        cute.arch.mbarrier_wait(storage.acc_full, 0)
        for j in cutlass.range_constexpr(_ceil_div(self.mma_n // blk, self.epi_groups)):
            stripe = j * self.epi_groups + group
            if stripe < self.mma_n // blk:
                src = thr.partition_S(cute.local_tile(tile, layout, (0, j * self.epi_groups)))
                buf = cute.make_rmem_tensor(reg_shape, cutlass.Float32)
                cute.copy(load, src, buf)
                cute.arch.fence_view_async_tmem_load()
                for v in cutlass.range_constexpr(blk):
                    token = stripe * blk + v
                    if token < m:
                        if cutlass.const_expr(self.partials):
                            mOut[offset + token, col] = buf[v]
                        else:
                            mOut[token, col] = buf[v].to(cutlass.BFloat16)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(storage.tmem_free)

    @cute.jit
    def epilogue(
        self,
        tiled_mma: cute.TiledMma,
        storage,
        mOut: cute.Tensor,
        m: Int32,
        q: Int32,
        n_tile: Int32,
        rank: Int32,
    ):
        S = self.split_k
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
        cute.arch.mbarrier_wait(storage.tmem_ready, 0)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        tAcc = tCtAcc[((None, None), 0, 0)]
        cAcc = cute.make_identity_tensor((MMA_M, self.mma_n))
        blk = self.blk
        tiled_t2r = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(blk)), cutlass.Float32),
            cute.local_tile(tAcc, (MMA_M, blk), (0, 0)),
        )
        thr_t2r = tiled_t2r.get_slice(q)
        out_base = storage.sB.data_ptr().toint()
        out_gmem = mOut.iterator.toint() + Int64(n_tile * MMA_M * 2)
        row_stride = Int64(self.n * 2)
        store_cols = 16

        cute.arch.mbarrier_wait(storage.acc_full, 0)
        if cutlass.const_expr(S > 1 and not self.partials):
            # Every CTA's rings are dead once its MMAs completed: the weight ring becomes
            # the mailbox. Tell the peers, then wait for theirs before pushing partials.
            cute.arch.cluster_wait()
            if q == 0:
                for p in cutlass.range_constexpr(1, S):
                    _mbarrier_arrive_remote(storage.peers_done.toint(), (rank + p) % S)
            cute.arch.mbarrier_wait(storage.peers_done, 0)

        mbox_base = storage.sA.data_ptr().toint()
        mbar_addr = storage.mbox_full.toint()
        slot_bytes = self.chunks_cap * MMA_M * 16
        # This rank's own partials of the chunks it reduces, indexed by c // S.
        rOwn = cute.make_rmem_tensor((self.chunks_cap * 4,), cutlass.Float32)
        nblk = self.mma_n // blk
        tTR_cAcc0 = thr_t2r.partition_D(cute.local_tile(cAcc, (MMA_M, blk), (0, 0)))
        # Double-buffered TMEM loads: block j + 1 is in flight while block j is consumed.
        rBuf = [cute.make_rmem_tensor(tTR_cAcc0.shape, cutlass.Float32) for _ in range(2)]
        cute.copy(
            tiled_t2r, thr_t2r.partition_S(cute.local_tile(tAcc, (MMA_M, blk), (0, 0))), rBuf[0]
        )
        for j in cutlass.range_constexpr(nblk):
            cute.arch.fence_view_async_tmem_load()
            rAcc = rBuf[j % 2]
            if cutlass.const_expr(j + 1 < nblk):
                cute.copy(
                    tiled_t2r,
                    thr_t2r.partition_S(cute.local_tile(tAcc, (MMA_M, blk), (0, j + 1))),
                    rBuf[(j + 1) % 2],
                )
            for c4 in cutlass.range_constexpr(blk // 4):
                c = j * (blk // 4) + c4
                if cutlass.const_expr(self.partials):
                    # Each TMEM lane owns one output feature and four consecutive tokens.
                    for v in cutlass.range_constexpr(4):
                        token = 4 * c + v
                        if token < m:
                            mOut[rank * m + token, n_tile * MMA_M + q] = rAcc[4 * c4 + v]
                elif cutlass.const_expr(S == 1):
                    if 4 * c < m:
                        for v in cutlass.range_constexpr(4):
                            _sts_u16(
                                out_base + (4 * c + v) * (MMA_M * 2) + q * 2,
                                _f32_to_bf16_bits(rAcc[4 * c4 + v]),
                            )
                else:
                    if rank == c % S:
                        for v in cutlass.range_constexpr(4):
                            rOwn[(c // S) * 4 + v] = rAcc[4 * c4 + v]
                    else:
                        if 4 * c < m:
                            slot = rank
                            if rank > c % S:
                                slot = rank - 1
                            _st_async_v4_f32(
                                mbox_base + slot * slot_bytes + ((c // S) * MMA_M + q) * 16,
                                rAcc[4 * c4],
                                rAcc[4 * c4 + 1],
                                rAcc[4 * c4 + 2],
                                rAcc[4 * c4 + 3],
                                mbar_addr,
                                c % S,
                            )
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(storage.tmem_free)

        if cutlass.const_expr(not self.partials):
            # Staged BF16 token rows (256 B) go out with 16-byte stores; 16 consecutive threads
            # cover one row, so every store is a full line.
            if cutlass.const_expr(S == 1):
                cute.arch.barrier(barrier_id=_EPI_BARRIER_ID, number_of_threads=MMA_M)
                for p in cutlass.range(q, m * store_cols, MMA_M, unroll=1):
                    t = p >> 4
                    col = (p & 15) * 16
                    w0, w1, w2, w3 = _lds_v4_b32(out_base + t * (MMA_M * 2) + col)
                    _stg_v4_b32(out_gmem + Int64(t) * row_stride + col, w0, w1, w2, w3)
            else:
                # Owned chunks c = rank + i * S; the column of element v of chunk c is 4c + v.
                active = (m + 3) >> 2
                my_chunks = Int32(0)
                if active > rank:
                    my_chunks = (active - rank + S - 1) // S
                if my_chunks > 0:
                    if q == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            storage.mbox_full, my_chunks * ((S - 1) * MMA_M * 16)
                        )
                    cute.arch.mbarrier_wait(storage.mbox_full, 0)
                    for i in cutlass.range_constexpr(self.chunks_cap):
                        if i < my_chunks:
                            acc = [rOwn[i * 4 + v] for v in range(4)]
                            for p in cutlass.range_constexpr(S - 1):
                                v0, v1, v2, v3 = _lds_v4_f32(
                                    mbox_base + p * slot_bytes + (i * MMA_M + q) * 16
                                )
                                acc[0] = acc[0] + v0
                                acc[1] = acc[1] + v1
                                acc[2] = acc[2] + v2
                                acc[3] = acc[3] + v3
                            for v in cutlass.range_constexpr(4):
                                _sts_u16(
                                    out_base + (4 * (rank + i * S) + v) * (MMA_M * 2) + q * 2,
                                    _f32_to_bf16_bits(acc[v]),
                                )
                    cute.arch.barrier(barrier_id=_EPI_BARRIER_ID, number_of_threads=MMA_M)
                    # The r-th owned row is token 4 * (rank + (r // 4) * S) + r % 4.
                    for p in cutlass.range(q, my_chunks * 4 * store_cols, MMA_M, unroll=1):
                        r = p >> 4
                        t = 4 * (rank + (r >> 2) * S) + (r & 3)
                        if t < m:
                            col = (p & 15) * 16
                            w0, w1, w2, w3 = _lds_v4_b32(out_base + t * (MMA_M * 2) + col)
                            _stg_v4_b32(out_gmem + Int64(t) * row_stride + col, w0, w1, w2, w3)


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------


def _dummy_ptr(dtype):
    return make_ptr(dtype, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)


def _gmem_ptr(dtype, tensor: torch.Tensor):
    return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def _current_stream(device: torch.device) -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


@functools.cache
def _compiled_quant(device, k: int, sf_blocks: int, use_pdl: bool, items: int):
    kernel = MxFp8QuantKernel(k, sf_blocks, use_pdl, items)
    return cute.compile(
        kernel,
        _dummy_ptr(cutlass.BFloat16),
        _dummy_ptr(cutlass.Float8E4M3FN),
        _dummy_ptr(cutlass.Uint8),
        Int32(1),
        _current_stream(device),
    )


def _check_weight(w: torch.Tensor, w_scale: torch.Tensor, k: int) -> None:
    if w.dtype != torch.float8_e4m3fn or w.dim() != 2 or not w.is_contiguous():
        raise ValueError("w must be a contiguous 2D float8_e4m3fn tensor")
    n = w.shape[0]
    if w.shape[1] != k:
        raise ValueError(f"the activation has K={k}, the weight K={w.shape[1]}")
    if n % N_ALIGN or k % CTA_K:
        raise ValueError(f"N={n} must be a multiple of {N_ALIGN} and K={k} of {CTA_K}")
    words = _ceil_div(k // CTA_K, 4)
    if (
        w_scale.dtype != torch.int32
        or tuple(w_scale.shape) != (n, words)
        or w_scale.stride(0) != 1
        or (words > 1 and w_scale.stride(1) != n)
    ):
        raise ValueError(
            f"w_scale must be DeepGEMM-packed UE8M0 int32 [{n}, {words}] with strides (1, {n})"
        )
    if w.data_ptr() % 16 or w_scale.data_ptr() % 16:
        raise ValueError("w and w_scale must be 16-byte aligned")


def check_inputs(x: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor) -> None:
    """Raise ``ValueError`` unless :func:`run_low_m_gemm` accepts these operands."""
    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
        raise ValueError("x must be a contiguous 2D bfloat16 tensor")
    if x.data_ptr() % 16:
        raise ValueError("x must be 16-byte aligned")
    _check_weight(w, w_scale, x.shape[1])


@functools.cache
def _rules(device, n, k):
    props = torch.cuda.get_device_properties(device)
    sm = 10 * props.major + props.minor
    if sm not in (103, 107):
        raise ValueError(f"GLM FP8 projections require sm_103 or sm_107, got sm_{sm}")
    clusters = utils.HardwareInfo(device).get_max_active_clusters
    low = rule_split(n, k, False, props.multi_processor_count, clusters)
    mid = rule_split(n, k, True, props.multi_processor_count, clusters)
    return sm, low, mid


def cutover(n, k):
    _, split, _ = _rules(torch.cuda.current_device(), n, k)
    return low_m_max_for(k, split)


@functools.cache
def _default(device, m, n, k, partials=False):
    return select(m, n, k, *_rules(device, n, k), partials=partials)


def sweep_tactics(m, n, k):
    return candidates(m, n, k, _default(torch.cuda.current_device(), m, n, k))


@functools.cache
def _compiled_gemm(device, n, k, tactic, use_pdl, partials):
    mid = isinstance(tactic, MidMTactic)
    cls = Fp8BlockScaleMidMGemmKernel if mid else Fp8BlockScaleLowMGemmKernel
    kernel = cls(n, k, tactic, use_pdl, partials)
    inputs = (cutlass.Float8E4M3FN, cutlass.Uint8) if mid else (cutlass.BFloat16,)
    return cute.compile(
        kernel,
        _dummy_ptr(cutlass.Float8E4M3FN),
        *(_dummy_ptr(dtype) for dtype in inputs),
        _dummy_ptr(cutlass.Uint8),
        _dummy_ptr(cutlass.Float32 if partials else cutlass.BFloat16),
        Int32(1),
        _current_stream(device),
    )


def precompile(n, k, *, partials):
    """Compile each padded tile before graph capture. Switches never change on replay."""
    device = torch.device("cuda", torch.cuda.current_device())
    for m in (8, 16, 32, *TILES):
        tactic = _default(device.index, m, n, k)
        if isinstance(tactic, MidMTactic):
            _compiled_quant(device, k, _sf_blocks(tactic.mma_n), True, tactic.quant_items)
        _compiled_gemm(device, n, k, tactic, True, False)
        if partials:
            tactic = _default(device.index, m, n, k, True)
            if isinstance(tactic, MidMTactic):
                _compiled_quant(device, k, _sf_blocks(tactic.mma_n), True, tactic.quant_items)
            _compiled_gemm(device, n, k, tactic, True, True)


def run_low_m_gemm(x, w, w_scale, *, tactic=None, partials=False, use_pdl=True, out=None):
    """One tile of BF16 rows. Return BF16 [M,N] or FP32 [split_k,M,N]."""
    check_inputs(x, w, w_scale)
    m, k = x.shape
    n = w.shape[0]
    if not 1 <= m <= MAX_M:
        raise ValueError("expected 1..256 tokens")
    device = x.device
    if not x.is_cuda or w.device != device or w_scale.device != device:
        raise ValueError("operands must be on the same CUDA device")
    if tactic is None:
        tactic = _default(device.index, m, n, k, partials)
    if m > tactic.mma_n:
        raise ValueError(f"M={m} exceeds tactic.mma_n={tactic.mma_n}")
    shape = (tactic.split_k, m, n) if partials else (m, n)
    dtype = torch.float32 if partials else torch.bfloat16
    if out is None:
        out = torch.empty(shape, device=device, dtype=dtype)
    elif (out.shape != shape or out.dtype != dtype or out.device != device
          or not out.is_contiguous() or out.data_ptr() % 16):
        raise ValueError(f"expected contiguous aligned {dtype} output {shape} on {device}")

    stream = _current_stream(device)
    gemm = _compiled_gemm(device, n, k, tactic, use_pdl, partials)
    x_ptr = _gmem_ptr(cutlass.BFloat16, x)
    if isinstance(tactic, MidMTactic):
        blocks = _sf_blocks(tactic.mma_n)
        quant = _compiled_quant(device, k, blocks, use_pdl, tactic.quant_items)
        xq = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
        xs = torch.empty(k // CTA_K * blocks * 512, dtype=torch.uint8, device=device)
        inputs = (_gmem_ptr(cutlass.Float8E4M3FN, xq), _gmem_ptr(cutlass.Uint8, xs))
        quant(x_ptr, *inputs, Int32(m), stream)
    else:
        inputs = (x_ptr,)
    gemm(
        _gmem_ptr(cutlass.Float8E4M3FN, w),
        *inputs,
        _gmem_ptr(cutlass.Uint8, w_scale),
        _gmem_ptr(cutlass.Float32 if partials else cutlass.BFloat16, out),
        Int32(m),
        stream,
    )
    return out
