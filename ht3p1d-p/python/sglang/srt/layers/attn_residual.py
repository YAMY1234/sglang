# SPDX-License-Identifier: Apache-2.0
# Kimi-K3 Attention Residual: snapshot bank + aggregation.
#
# The public API is the AttnResidual class (constructed once per forward pass).
# It owns the frozen snapshot bank [T, NB, H] and the valid-row counter, and
# dispatches each aggregation point (score rows → softmax → weighted sum →
# RMSNorm) by hardware capability:
#   fast  — warp-specialized TMA kernel: cp.async.bulk producer +
#           online-softmax consumers over a double-buffered chunk ring, out
#           norm fused, per-nvb tuned launch config, one persistent CTA per
#           SM. Taken on SM100+ except SM12x with H=7168.
#   hip   — single Triton kernel, everything in one launch; taken on ROCm
#           within its register budget.
#   fused — Triton 2-kernel pipeline with full H-parallelism; the fallback
#           everywhere the fast kernel does not apply.
# aggregate_stream_torch is the eager reference (tests and the
# H % _BLOCK_H != 0 shape fallback of aggregate_stream).

import os
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.utils import is_cuda, is_hip, is_npu

_BLOCK_H: int = 1024  # H = 7168 = 7 x 1024
_MAX_ROWS: int = 16  # next_pow2(8 + 1), K3 has <= 8 snapshots

_FAST_SUPPORTED = None
_HIP_SHAPE_GATE = None


def _supports_attn_res_tma(capability: tuple[int, int]) -> bool:
    """Return whether the device is eligible for the TMA fast path."""
    major, _ = capability
    return major >= 10 and major != 12


def _use_fast(hidden_size: int) -> bool:
    """The TMA kernel needs SM100+ except SM12x (tcgen05, cp.async.bulk)
    and its H=7168 template; everything else takes the triton pipeline."""
    global _FAST_SUPPORTED
    if not is_cuda():
        return False
    if _FAST_SUPPORTED is None:
        _FAST_SUPPORTED = _supports_attn_res_tma(torch.cuda.get_device_capability())
    return _FAST_SUPPORTED and hidden_size == 7168


def _use_hip_fused(hidden_size: int, nvb: int) -> bool:
    """This gate picks the single-kernel ROCm Triton kernel instead of the
    2-kernel pipeline."""
    if not is_hip():
        return False
    global _HIP_SHAPE_GATE
    if _HIP_SHAPE_GATE is None:
        from sglang.kernels.ops.attention.attn_res_hip import supports_attn_res_hip

        _HIP_SHAPE_GATE = supports_attn_res_hip
    return _HIP_SHAPE_GATE(hidden_size, nvb)


_ARFOLD = None  # K31PO_ARFOLD, resolved at the first pending-add aggregation


def _arfold_on() -> bool:
    """K31PO_ARFOLD (default 0): fold the pending residual add of an
    aggregation point into the TMA kernel (bitwise equal to the served add +
    aggregation, one HBM row and one launch less a point). 0 or 1 only; any
    other value raises. Engages on compute capability 10.7 with the TMA fast
    path; prints one ENGAGED / DECLINED line."""
    global _ARFOLD
    if _ARFOLD is None:
        v = os.environ.get("K31PO_ARFOLD", "0")
        if v not in ("0", "1"):
            raise RuntimeError(f"K31PO_ARFOLD must be 0 or 1, got {v!r}")
        on = v == "1"
        if on:
            cc = torch.cuda.get_device_capability()
            on = cc == (10, 7) and _use_fast(7168)
            print(
                f"K31PO_ARFOLD {'ENGAGED' if on else 'DECLINED'} "
                f"name=attn_res_fused_tma_fold cc={cc[0]}.{cc[1]}",
                flush=True,
            )
        _ARFOLD = on
    return _ARFOLD


def get_cw(
    proj: ReplicatedLinear,
    norm: RMSNorm,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Cached product norm_weight ⊙ proj_weight (both [H]) in `dtype`.

    Cached per dtype: the fast kernel consumes bf16 while the triton path
    consumes fp32, and a shared slot would hand one path the other's dtype."""
    cache = getattr(proj, "_attn_res_cw_cache", None)
    if cache is None:
        cache = {}
        proj._attn_res_cw_cache = cache
    cw = cache.get(dtype)
    if cw is None:
        cw = (norm.weight.float() * proj.weight.squeeze().float()).contiguous()
        cw = cache[dtype] = cw.to(dtype)
    return cw


def _aggregate_fast(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
    out_norm: RMSNorm,
    write_bank_row: bool = False,
) -> torch.Tensor:
    """Warp-specialized TMA kernel: online softmax over row chunks with the
    output RMSNorm fused, one persistent CTA per SM, per-nvb tuned launch
    config (GB300 benchmark winner across nvb). With write_bank_row the kernel
    also snapshots the prefix row into bank[:, nvb, :] (bit-exact, zero extra
    reads — the row streams through the score pass anyway)."""
    from sglang.kernels.ops.attention.attn_res import attn_res_fused_tma

    # The kernel applies one eps to both the score norm and the output norm.
    assert score_norm.variance_epsilon == out_norm.variance_epsilon

    cw = get_cw(score_proj, score_norm, dtype=torch.bfloat16)
    out = torch.empty_like(prefix_sum)
    attn_res_fused_tma(
        prefix_sum,
        bank,
        cw,
        out_norm.weight,
        out,
        nvb,
        score_norm.variance_epsilon,
        write_prefix=write_bank_row,
    )
    return out


@triton.jit
def _score_kernel(
    prefix_ptr,  # [T, H]
    bank_ptr,  # [T, NB_total, H]
    cw_ptr,  # [H] fp32
    scores_ptr,  # [T, MAX_ROWS] fp32
    NVB,
    eps,
    stride_pm,
    stride_bm,
    stride_bb,
    stride_sm,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One CTA per (token, row): scan H, output one scalar score."""
    pid_t = tl.program_id(0).to(tl.int64)  # pid_t * stride_bm overflows int32
    j = tl.program_id(1)
    if j > NVB:
        return
    sumsq = 0.0
    dotv = 0.0
    for h0 in tl.static_range(0, H, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        if j < NVB:
            v = tl.load(
                bank_ptr + pid_t * stride_bm + j * stride_bb + offs_h,
                mask=offs_h < H,
                other=0,
            ).to(tl.float32)
        else:
            v = tl.load(
                prefix_ptr + pid_t * stride_pm + offs_h, mask=offs_h < H, other=0
            ).to(tl.float32)
        cw = tl.load(cw_ptr + offs_h, mask=offs_h < H, other=0)
        sumsq += tl.sum(v * v)
        dotv += tl.sum(v * cw)
    rrms = 1.0 / tl.sqrt(sumsq / H + eps)
    tl.store(scores_ptr + pid_t * stride_sm + j, dotv * rrms)


@triton.jit
def _combine_kernel(
    prefix_ptr,
    bank_ptr,
    scores_ptr,  # [T, MAX_ROWS] fp32
    out_ptr,  # [T, H]
    NVB: tl.constexpr,
    stride_pm,
    stride_bm,
    stride_bb,
    stride_sm,
    stride_om,
    BLOCK_H: tl.constexpr,
    MAX_ROWS: tl.constexpr,
):
    """One CTA per (token, H-chunk): softmax(scores) → weighted sum → write chunk.

    Softmax is redundantly computed by each H-chunk CTA (≤16 elements, trivial).
    This gives full H-parallelism: 7 CTAs for H=7168/1024.
    """
    pid_t = tl.program_id(0).to(tl.int64)  # pid_t * stride_bm overflows int32
    pid_h = tl.program_id(1)
    h0 = pid_h * BLOCK_H

    # Softmax (redundant per chunk, 16 fp32 ops)
    offs_b = tl.arange(0, MAX_ROWS)
    mask_b = offs_b <= NVB
    raw = tl.load(
        scores_ptr + pid_t * stride_sm + offs_b, mask=mask_b, other=float("-inf")
    )
    m = tl.max(raw, axis=0)
    e = tl.where(mask_b, tl.exp(raw - m), 0.0)
    p = e / tl.sum(e, axis=0)

    # Weighted sum for this H chunk
    offs_h = h0 + tl.arange(0, BLOCK_H)
    acc = tl.zeros([BLOCK_H], tl.float32)
    for j in tl.static_range(0, NVB + 1):
        if j < NVB:
            v = tl.load(bank_ptr + pid_t * stride_bm + j * stride_bb + offs_h).to(
                tl.float32
            )
        else:
            v = tl.load(prefix_ptr + pid_t * stride_pm + offs_h).to(tl.float32)
        p_j = tl.sum(tl.where(offs_b == j, p, 0.0), axis=0)
        acc += p_j * v
    tl.store(
        out_ptr + pid_t * stride_om + offs_h,
        acc.to(out_ptr.dtype.element_ty),
    )


def _mix_fused(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
) -> torch.Tensor:
    """Triton score + combine pair: returns the pre-norm mixture."""
    T, H = prefix_sum.shape
    if T == 0:
        return prefix_sum
    cw = get_cw(score_proj, score_norm)
    if is_npu():
        from sgl_kernel_npu.kimi_k3.attn_residual import mix_fused

        return mix_fused(
            prefix_sum,
            bank,
            nvb,
            cw,
            score_norm.variance_epsilon,
        )
    n_h_blocks = H // _BLOCK_H

    # Step 1: score each row (2D grid, full row-parallelism)
    scores = torch.empty((T, _MAX_ROWS), dtype=torch.float32, device=prefix_sum.device)
    _score_kernel[(T, nvb + 1)](
        prefix_sum,
        bank,
        cw,
        scores,
        nvb,
        score_norm.variance_epsilon,
        prefix_sum.stride(0),
        bank.stride(0),
        bank.stride(1),
        scores.stride(0),
        H=H,
        BLOCK_H=min(triton.next_power_of_2(H), 8192),
        num_warps=8,
    )

    # Step 2: softmax + weighted sum (2D grid, full H-parallelism)
    out = torch.empty_like(prefix_sum)
    _combine_kernel[(T, n_h_blocks)](
        prefix_sum,
        bank,
        scores,
        out,
        nvb,
        prefix_sum.stride(0),
        bank.stride(0),
        bank.stride(1),
        scores.stride(0),
        out.stride(0),
        BLOCK_H=_BLOCK_H,
        MAX_ROWS=_MAX_ROWS,
        num_warps=4,
    )
    return out


def _aggregate_fused(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
    out_norm: RMSNorm,
) -> torch.Tensor:
    # Step 3: standard RMSNorm (sglang's optimized kernel)
    return out_norm(_mix_fused(prefix_sum, bank, nvb, score_proj, score_norm))


def _aggregate_hip(
    prefix_sum: torch.Tensor,
    addend: Optional[torch.Tensor],
    bank: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
    out_norm: Optional[RMSNorm],
    write_bank_row: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single ROCm Triton kernel: the bank stays in registers so scoring and
    mixing share one read, and the pending residual add, the bank snapshot and
    the output RMSNorm all fold into the same launch. out_norm None returns the
    pre-norm mixture instead. Returns (result, prefix)."""
    from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip

    cw = get_cw(score_proj, score_norm)
    prefix = prefix_sum if addend is None else torch.empty_like(prefix_sum)
    out = torch.empty_like(prefix_sum)
    attn_res_hip(
        prefix_sum,
        bank,
        cw,
        out_norm.weight if out_norm is not None else None,
        out,
        nvb,
        score_norm.variance_epsilon,
        out_norm.variance_epsilon if out_norm is not None else 0.0,
        addend=addend,
        prefix_out=prefix,
        write_prefix=write_bank_row,
    )
    return out, prefix


def aggregate_stream_torch(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
) -> torch.Tensor:
    """Eager reference for aggregate_stream (materializes [T, R, H])."""
    if nvb == 0:
        return prefix_sum
    T, H = prefix_sum.shape
    # rows = [bank[0..nvb-1], prefix_sum]  shape [T, nvb+1, H]
    rows = torch.cat([bank[:, :nvb, :], prefix_sum.unsqueeze(1)], dim=1)
    R = nvb + 1
    normed = score_norm(rows.reshape(T * R, H))
    scores = score_proj(normed)[0].reshape(T, R)
    probs = torch.softmax(scores.float(), dim=-1)
    mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1)
    return mixed.to(prefix_sum.dtype)


def aggregate_stream(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
) -> torch.Tensor:
    """Pre-norm aggregated stream value (softmax mixture, no output norm):
    the K3 analogue of the residual stream, for dspark aux capture -- the
    raw wire only carries the current block's running prefix."""
    if nvb == 0:
        return prefix_sum
    if _use_hip_fused(prefix_sum.shape[1], nvb):
        return _aggregate_hip(
            prefix_sum, None, bank, nvb, score_proj, score_norm, None
        )[0]
    if prefix_sum.shape[1] % _BLOCK_H != 0:
        return aggregate_stream_torch(prefix_sum, bank, nvb, score_proj, score_norm)
    return _mix_fused(prefix_sum, bank, nvb, score_proj, score_norm)


def _aggregate_fast_fold(
    prefix_a: torch.Tensor,
    prefix_b: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
    out_norm: RMSNorm,
    write_bank_row: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """K31PO_ARFOLD: _aggregate_fast on prefix_a + prefix_b with the add
    folded into the kernel. Returns (normed, prefix)."""
    from sglang.kernels.ops.attention.attn_res import attn_res_fused_tma_fold

    assert score_norm.variance_epsilon == out_norm.variance_epsilon
    cw = get_cw(score_proj, score_norm, dtype=torch.bfloat16)
    out = torch.empty_like(prefix_a)
    prefix = torch.empty_like(prefix_a)
    attn_res_fused_tma_fold(
        prefix_a,
        prefix_b,
        bank,
        cw,
        out_norm.weight,
        out,
        prefix,
        nvb,
        score_norm.variance_epsilon,
        write_prefix=write_bank_row,
    )
    return out, prefix


def _aggregate_fused_add(
    prefix_a: torch.Tensor,
    prefix_b: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
    out_norm: RMSNorm,
    write_bank_row: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggregation point with a pending upstream residual add: materialize
    prefix = prefix_a + prefix_b, then aggregate. Returns (normed, prefix).
    write_bank_row rides _aggregate (fast path only)."""
    if (
        prefix_a.shape[0] > 0
        and prefix_a.shape == prefix_b.shape
        and prefix_a.dtype == torch.bfloat16
        and prefix_b.dtype == torch.bfloat16
        and prefix_a.is_contiguous()
        and prefix_b.is_contiguous()
        and _use_fast(prefix_a.shape[1])
        and _arfold_on()
    ):
        return _aggregate_fast_fold(
            prefix_a,
            prefix_b,
            bank,
            nvb,
            score_proj,
            score_norm,
            out_norm,
            write_bank_row=write_bank_row,
        )
    if _use_hip_fused(prefix_a.shape[1], nvb):
        # The hip kernel reads the prefix row anyway, so the add folds into it.
        return _aggregate_hip(
            prefix_a,
            prefix_b,
            bank,
            nvb,
            score_proj,
            score_norm,
            out_norm,
            write_bank_row=write_bank_row,
        )
    prefix = prefix_a + prefix_b
    return (
        _aggregate(
            prefix,
            bank,
            nvb,
            score_proj,
            score_norm,
            out_norm,
            write_bank_row=write_bank_row,
        ),
        prefix,
    )


def _aggregate(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    score_proj: ReplicatedLinear,
    score_norm: RMSNorm,
    out_norm: RMSNorm,
    write_bank_row: bool = False,
) -> torch.Tensor:
    """Single aggregation point: score → softmax → mix → norm.

    Caller handles nvb == 0 (layer 0 attn side: just out_norm(prefix_sum)).
    write_bank_row is fast-path only (in-kernel snapshot of the prefix row
    into bank[:, nvb, :]); the triton path keeps the standalone .write() copy —
    the caller (AttnResidual.forward) owns that fallback.
    """
    if prefix_sum.shape[0] == 0:
        return prefix_sum
    if _use_fast(prefix_sum.shape[1]):
        return _aggregate_fast(
            prefix_sum,
            bank,
            nvb,
            score_proj,
            score_norm,
            out_norm,
            write_bank_row=write_bank_row,
        )
    if _use_hip_fused(prefix_sum.shape[1], nvb):
        return _aggregate_hip(
            prefix_sum,
            None,
            bank,
            nvb,
            score_proj,
            score_norm,
            out_norm,
            write_bank_row=write_bank_row,
        )[0]
    assert not write_bank_row, "fused bank write is fast-path only"
    return _aggregate_fused(prefix_sum, bank, nvb, score_proj, score_norm, out_norm)


@triton.jit
def _copy_rows_pitched_kernel(dst_ptr, src_ptr, row_elems, dst_stride, src_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < row_elems
    tl.store(dst_ptr + row * dst_stride + offs, tl.load(src_ptr + row * src_stride + offs, mask=mask), mask=mask)


def copy_rows_pitched(dst: torch.Tensor, src: torch.Tensor) -> None:
    """dst[r, :] = src[r, :] for 2D views with unit-stride rows; torch's copy_ into a pitched destination falls back to
    a scalar elementwise kernel (about 1.3 TB/s on a K3 bank)."""
    rows, row_elems = src.shape
    block = 4096
    _copy_rows_pitched_kernel[(rows, triton.cdiv(row_elems, block))](
        dst, src, row_elems, dst.stride(0), src.stride(0), BLOCK=block
    )


class AttnResidual:
    """Snapshot bank + aggregation of one K3 attention-residual stream,
    backed by the capability-dispatched kernels above.

    One instance lives for one model forward pass.
    """

    def __init__(
        self,
        hidden_states: torch.Tensor,
        block_num: int,
        block_residual: Optional[torch.Tensor] = None,
        buffer: Optional[torch.Tensor] = None,
    ) -> None:
        num_tokens, hidden_size = hidden_states.shape
        # Frozen snapshot rows [T, NB, H]; raw tensor for PP transfer and the
        # legacy kernel path. ``buffer``: a contiguous [T, NB, H] slot of the
        # stage's preallocated send pool (AttnBankPool), used in place of a new one.
        self.block_residual = (
            buffer
            if buffer is not None
            else hidden_states.new_empty((num_tokens, block_num, hidden_size))
        )
        self.num_valid_blocks = 0
        # Whether a write snapshotted only this rank's slice of the rows, which
        # leaves the bank's other rows stale on this rank.
        self.written_on_slice = False
        if block_residual is not None:  # inherited from the previous PP rank
            self.num_valid_blocks = block_residual.size(1)
            dst = self.block_residual[:, : self.num_valid_blocks, :]
            if (
                envs.SGLANG_ATTN_RES_FAST_INHERIT.get()
                and block_residual.is_cuda
                and block_residual.is_contiguous()
                and block_residual.numel() > 0
            ):
                copy_rows_pitched(
                    dst.view(num_tokens, -1), block_residual.view(num_tokens, -1)
                )
            else:
                dst.copy_(block_residual)

    def write(self, prefix_sum: torch.Tensor, rows: Optional[slice] = None) -> None:
        """Snapshot the pre-attention prefix into the next bank row.

        Under SP attention-residual carry each rank owns a disjoint token
        slice, so only that slice is written and subsequently read locally.
        """
        bank = self.block_residual if rows is None else self.block_residual[rows]
        bank[:, self.num_valid_blocks, :].copy_(prefix_sum)
        self._count_write(rows)

    def _count_write(self, rows: Optional[slice]) -> None:
        self.num_valid_blocks += 1
        self.written_on_slice |= rows is not None

    def forward(
        self,
        hidden_states: torch.Tensor,
        prefix_sum: Optional[torch.Tensor],
        score_proj: ReplicatedLinear,
        score_norm: RMSNorm,
        out_norm: RMSNorm,
        rows: Optional[slice] = None,
        write: bool = False,
        mxfp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate; with write=True also snapshot the aggregated prefix
        (the second return value) into the next bank row — fused into the
        fast kernel (the row streams through its score pass anyway), a
        standalone .write() copy on every other path. With mxfp8 (K31PF_ARMX8)
        the normed output may come back as Mxfp8SwizzledInput instead."""
        if rows is None and self.written_on_slice:
            raise RuntimeError(
                "a read of every row after a write of this rank's slice of "
                "them would aggregate stale snapshots"
            )
        nvb = self.num_valid_blocks
        # Layer 0 attention side: nothing banked yet
        if nvb == 0:
            assert prefix_sum is None
            if write:
                self.write(hidden_states, rows)
            return out_norm(hidden_states), hidden_states
        if mxfp8 and rows is None:
            read = _k31pf_armx8_forward(
                self, hidden_states, prefix_sum, score_proj, score_norm, out_norm, write
            )
            if read is not None:
                return read

        # SP-MoE: the caller holds only its token shard; align the banked
        # residual rows to it (dim-0 slice of a contiguous buffer stays
        # contiguous for the jit kernels).
        block_residual = (
            self.block_residual if rows is None else self.block_residual[rows]
        )

        fused_write = write and (
            _use_fast(hidden_states.shape[1])
            or _use_hip_fused(hidden_states.shape[1], nvb)
        )
        if prefix_sum is None:
            # hidden_states already is the whole head (PP entry or a
            # block-boundary restart).
            normed = _aggregate(
                hidden_states,
                block_residual,
                nvb,
                score_proj,
                score_norm,
                out_norm,
                write_bank_row=fused_write,
            )
            prefix = hidden_states
        else:
            # Pending add: materialize the prefix, then aggregate.
            normed, prefix = _aggregate_fused_add(
                prefix_sum,
                hidden_states,
                block_residual,
                nvb,
                score_proj,
                score_norm,
                out_norm,
                write_bank_row=fused_write,
            )
        if fused_write:
            self._count_write(rows)  # row nvb written in-kernel
        elif write:
            self.write(prefix, rows)
        return normed, prefix

    def forward_sp_all_gather(
        self,
        hidden_states: torch.Tensor,
        prefix_sum: Optional[torch.Tensor],
        score_proj: ReplicatedLinear,
        score_norm: RMSNorm,
        out_norm: RMSNorm,
        rows: slice,
        write: bool = False,
        mxfp8: bool = False,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Fuse a local aggregation point and the following row all-gather.
        With ``mxfp8`` (F2', SGLANG_K3_SP_AG_MXFP8) the gathered rows come back as
        Mxfp8SwizzledInput when the MXFP8 form takes the batch, else in BF16."""
        nvb = self.num_valid_blocks
        if nvb == 0:
            return None
        if prefix_sum is not None and prefix_sum.shape != hidden_states.shape:
            prefix_sum = prefix_sum[rows]
        prefix = hidden_states if prefix_sum is None else prefix_sum.add(hidden_states)
        bank = self.block_residual[rows]
        cw = get_cw(score_proj, score_norm, dtype=torch.bfloat16)
        assert score_norm.variance_epsilon == out_norm.variance_epsilon
        from sglang.srt.layers.communication import k3_sp_collective

        if mxfp8:
            gathered = k3_sp_collective.attn_res_all_gather_mxfp8(
                prefix,
                bank,
                cw,
                out_norm.weight,
                nvb,
                score_norm.variance_epsilon,
                write_prefix=write,
            )
            if gathered is not None:
                if write:
                    self._count_write(rows)
                return gathered, prefix
        normed = k3_sp_collective.attn_res_all_gather(
            prefix,
            bank,
            cw,
            out_norm.weight,
            nvb,
            score_norm.variance_epsilon,
            write_prefix=write,
        )
        if normed is None:
            return None
        if write:
            self._count_write(rows)
        return normed, prefix

    def forward_sp_reduce_scatter(
        self,
        hidden_states: torch.Tensor,
        prefix_sum: Optional[torch.Tensor],
        score_proj: ReplicatedLinear,
        score_norm: RMSNorm,
        out_norm: RMSNorm,
        rows: slice,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Fuse o_proj RS, the pending local prefix add, and aggregation."""
        nvb = self.num_valid_blocks
        if nvb == 0:
            return None
        local_tokens = rows.stop - rows.start
        residual = prefix_sum
        if residual is not None and residual.shape[0] != local_tokens:
            residual = residual[rows]
        bank = self.block_residual[rows]
        cw = get_cw(score_proj, score_norm, dtype=torch.bfloat16)
        assert score_norm.variance_epsilon == out_norm.variance_epsilon
        from sglang.srt.layers.communication import k3_sp_collective

        return k3_sp_collective.reduce_scatter_attn_res(
            hidden_states,
            residual,
            bank,
            cw,
            out_norm.weight,
            nvb,
            score_norm.variance_epsilon,
        )


# K31PF>>> ATTNRES_AUX (prefill-k AR-AUX v0.3, PFKG284.25 12-03 PST (v0.2 PFKG162.1, v0.1 PFKG161.3, 11-27); labelled; default off;
# VR200 internal). v0.3 = the v0.2 block ported to treeBUN4's attn_residual.py 5b140405 (aggregate_stream(prefix_sum, bank, nvb,
# score_proj, score_norm) has no out= argument; the module has no _k31pf_log, so the block logs through its own _k31pf_aux_log).
# K31PF_ATTNRES_AUX=1: aggregate_stream (the dspark aux mixture; served form = Triton _score + _combine, two passes over the prefix
# + nvb bank rows) runs on the TMA aggregation kernel of fused_tma.cuh built with -DK31PF_SRC_ATTNRES_AUX=1 (a renamed K31PfAux*
# instance), which writes the pre-norm mixture bf16(acc / run_sum) to the destination (form L: mixture only, one TMA pass).
# Bounded class, not bitwise: the score dot uses the bf16 cw (served Triton: fp32 cw) and the TMA online-softmax fold order.
# K31PF_ATTNRES_AUX=L32 (form L32): the same kernel reads the fp32 cw (get_cw fp32, the served Triton's values) at staging, so only
# the fold order / exp form differ from served; mixture only (out + fp32 cw is refused). Gates: C-3 unit (araux2 on v2p10: L32
# NO-WORSE 22/22; araux3 on these bytes) + D-3 draft KL where C-3 says so.
# K31PF_ATTNRES_AUX_CHECK=N: the first N engaged eager calls also run the served mixture and log max / mean |diff| (INFO).
# Log lines: 'K31PF_ATTNRES_AUX <event> ... pid=<pid>' (pid last, so a path-proof regex on the event reads the pid after it);
# 'run engaged=1' at engaged calls 1, 10, 100, 1000, 10000 of a process (per-call class).
# _k31pf_aux_run(..., out=, out_norm=) also writes the normed output: the entry for form F, which v0.3 does not wire.
_K31PF_AUX_TAG = "K31PF_ATTNRES_AUX"
_k31pf_aux_state = {"calls": 0, "checked": 0, "check": 0, "declined": set(), "mods": {}, "orig": [], "form": "L"}
_K31PF_AUX_FORMS = {"1": "L", "L32": "L32"}


def _k31pf_aux_log(msg):
    print(f"{_K31PF_AUX_TAG} {msg} pid={os.getpid()}", flush=True)


def _k31pf_aux_decline(reason):
    if reason not in _k31pf_aux_state["declined"]:
        _k31pf_aux_state["declined"].add(reason)
        _k31pf_aux_log(f"decline reason={reason}")
    return None


def _k31pf_aux_module(chunk_rows, occupancy, consumer_regs):
    key = (chunk_rows, occupancy, consumer_regs)
    mods = _k31pf_aux_state["mods"]
    m = mods.get(key)
    if m is False:  # a failed build is not retried per call
        raise RuntimeError("k31pf_attn_res_aux build failed earlier")
    if m is None:
        mods[key] = False
        from sglang.kernels.jit.utils import load_jit, make_cpp_args, override_jit_cuda_arch
        from sglang.kernels.ops.attention.attn_res import _DIM, _MAX_BANK_ROWS

        major, minor = torch.cuda.get_device_capability()
        args = make_cpp_args(_DIM, _MAX_BANK_ROWS, chunk_rows, occupancy, consumer_regs)
        with override_jit_cuda_arch(major, minor, suffix="a"):
            m = load_jit(
                "k31pf_attn_res_aux_" + "_".join(str(a) for a in key),
                *args,
                cuda_files=["kimi_k3/attn_res/fused_tma.cuh"],
                cuda_wrappers=[("run_aux", f"K31PfAuxAttnResFusedTmaKernel<{args}>::run_aux")],
                extra_cuda_cflags=["-O3", "--use_fast_math", "-DK31PF_SRC_ATTNRES_AUX=1"],
            )
        mods[key] = m
        _k31pf_aux_log(f"module built key={key} cc={major}.{minor}")
    return m


def _k31pf_aux_run(prefix_sum, bank, nvb, score_proj, score_norm, mix_dst, out=None, out_norm=None, write_bank_row=False,
                   cw32=False):
    """TMA aggregation writing the pre-norm mixture into mix_dst ([T, H] bf16, unit column stride, row stride a multiple
    of 8 elements, 16-B aligned); with out / out_norm also the normed output (and the bank row with write_bank_row).
    cw32 (form L32): the staging reads the fp32 cw; mixture only.
    Returns True when the kernel ran, None when declined (the caller runs the served path)."""
    try:
        if not torch.cuda.is_available() or not prefix_sum.is_cuda:
            return _k31pf_aux_decline("device")
        if not _use_fast(prefix_sum.shape[1]):
            return _k31pf_aux_decline("not_fast_path")
        T, H = prefix_sum.shape
        if T == 0:
            return _k31pf_aux_decline("empty")
        if bank.dim() != 3 or bank.shape[0] != T or bank.shape[2] != H:
            return _k31pf_aux_decline("shape")
        if not (isinstance(nvb, int) and 1 <= nvb <= 8 and nvb <= bank.shape[1] and (not write_bank_row or nvb < bank.shape[1])):
            return _k31pf_aux_decline("nvb")
        if not all(t.dtype == torch.bfloat16 for t in (prefix_sum, bank, mix_dst)):
            return _k31pf_aux_decline("dtype")
        if not (prefix_sum.is_contiguous() and bank.is_contiguous()):
            return _k31pf_aux_decline("layout")
        if (mix_dst.dim() != 2 or tuple(mix_dst.shape) != (T, H) or mix_dst.stride(1) != 1 or mix_dst.stride(0) < H
                or mix_dst.stride(0) % 8 != 0 or mix_dst.data_ptr() % 16 != 0):  # fmt: skip
            return _k31pf_aux_decline("mix_layout")
        if prefix_sum.device != bank.device or prefix_sum.device != mix_dst.device:
            return _k31pf_aux_decline("device_mix")
        if cw32 and out is not None:
            return _k31pf_aux_decline("l32_out")
        if out is not None:
            if out_norm is None or out_norm.weight.dtype != torch.bfloat16:
                return _k31pf_aux_decline("out_norm")
            if out.dtype != torch.bfloat16 or not out.is_contiguous() or tuple(out.shape) != (T, H) or out.device != prefix_sum.device:
                return _k31pf_aux_decline("out_layout")
            if score_norm.variance_epsilon != out_norm.variance_epsilon:
                return _k31pf_aux_decline("eps")
        from sglang.kernels.ops.attention.attn_res import _tuning

        m = _k31pf_aux_module(*_tuning(nvb, T))
    except Exception as e:  # noqa: BLE001  (build / import failure: the served path runs)
        return _k31pf_aux_decline("setup_error:" + type(e).__name__ + ":" + str(e)[:160])
    cw = get_cw(score_proj, score_norm, dtype=torch.bfloat16)
    cw32_ptr = 0
    if cw32:
        c32 = get_cw(score_proj, score_norm, dtype=torch.float32)
        if c32.data_ptr() % 16 != 0 or not c32.is_contiguous():
            return _k31pf_aux_decline("l32_cw_layout")
        cw32_ptr = c32.data_ptr()
    ow = out_norm.weight if out is not None else cw  # form L / L32: ow is staged but never applied
    m.run_aux(prefix_sum, bank, cw, ow, 0 if out is None else out.data_ptr(), mix_dst.data_ptr(), mix_dst.stride(0),
              nvb, score_norm.variance_epsilon, bool(write_bank_row), cw32_ptr)  # fmt: skip
    st = _k31pf_aux_state
    st["calls"] += 1
    if st["calls"] in (1, 10, 100, 1000, 10000):
        _k31pf_aux_log(f"run engaged=1 form={'L32' if cw32 else ('F' if out is not None else 'L')} rows={T} nvb={nvb} "
                       f"out={int(out is not None)} stride={mix_dst.stride(0)} calls={st['calls']}")  # fmt: skip
    return True


def _k31pf_aux_install(mod, form="L"):
    """Wrap mod.aggregate_stream (kimi_k3 binds it by name at import, after this module's install ran). ``form`` L or L32
    (read by the wrapper at each call)."""
    if form not in ("L", "L32"):
        raise ValueError(f"{_K31PF_AUX_TAG}: form {form!r} (want L or L32)")
    _k31pf_aux_state["form"] = form
    if getattr(mod.aggregate_stream, "_k31pf_aux", False):
        return
    st = _k31pf_aux_state
    st["check"] = int(os.environ.get(_K31PF_AUX_TAG + "_CHECK", "0") or 0)
    orig = mod.aggregate_stream
    st["orig"].append(orig)

    def aggregate_stream(prefix_sum, bank, nvb, score_proj, score_norm):
        if nvb == 0 or prefix_sum.shape[0] == 0 or not _use_fast(prefix_sum.shape[1]):
            return orig(prefix_sum, bank, nvb, score_proj, score_norm)
        dst = torch.empty_like(prefix_sum)
        if _k31pf_aux_run(prefix_sum, bank, nvb, score_proj, score_norm, dst, cw32=st["form"] == "L32") is None:
            return orig(prefix_sum, bank, nvb, score_proj, score_norm)
        if st["checked"] < st["check"] and not torch.cuda.is_current_stream_capturing():
            st["checked"] += 1
            ref = orig(prefix_sum, bank, nvb, score_proj, score_norm)
            d = (dst.float() - ref.float()).abs()
            rms = ref.float().pow(2).mean().sqrt()
            _k31pf_aux_log(f"check call={st['calls']} rows={prefix_sum.shape[0]} nvb={nvb} max_abs={d.max().item():.3e} "
                           f"mean_abs={d.mean().item():.3e} ref_rms={rms.item():.3e} "
                           f"nonfinite={int((~torch.isfinite(dst)).sum().item())} (INFO; bounded class)")  # fmt: skip
        return dst

    aggregate_stream.__doc__ = orig.__doc__
    aggregate_stream._k31pf_aux = True
    mod.aggregate_stream = aggregate_stream
    _k31pf_aux_log(f"installed v0.3 form={st['form']} check={st['check']} cuh=kimi_k3/attn_res/fused_tma.cuh+K31PF_SRC_ATTNRES_AUX")


def _k31pf_aux_maybe_install():
    import sys

    raw = os.environ.get(_K31PF_AUX_TAG, "0").strip()
    if raw in ("", "0"):
        return
    if raw not in _K31PF_AUX_FORMS:
        raise ValueError(f"{_K31PF_AUX_TAG}={raw!r}: want 0, 1 (form L) or L32")
    _k31pf_aux_install(sys.modules[__name__], _K31PF_AUX_FORMS[raw])


_k31pf_aux_maybe_install()
# K31PF<<<


# K31PF>>> A3FOLD339 v0.1 (prefill-k PFKG336.12, 12-05 PST, Claude Code; port of A3FOLD v2.3 (prefill-k PFKG134 / PFKG138, 11-25 / 11-26)
# to ptree_339; default off; bitwise class; RIG ONLY until a bundle arm reads; VR200 internal; plain ASCII).
# K31PF_A3FOLD=1: the latent MoE tail's add3 (kimi_k3 _add3: p = bf16(bf16(a + b) + c); a = the routed up-proj output, b = the shared
# experts' output, c = prefix_sum, the written residual) is folded into the next aggregation that reads p as its head: the next layer's
# attention-side read AttnResidual.forward(p, None, rows, write). The MoE tail (kimi_k3 _k31pf_a3_tail) returns p unwritten and registers
# (a, b, c) here; the read runs attn_res_fused_tma_fold3 (fused_tma.cuh run_fold3 from apply_a3f.py v0.1; unit a3fu1 EXACT 96 / 96),
# which forms p in the kernel, writes it to p (and to bank row nvb on a write layer) and aggregates it: one row pass and one launch less.
# Every other first use of p materializes it first with the stock add3 kernel (same operand order, so the same bytes): the other
# AttnResidual entry points (write, forward_sp_all_gather, forward_sp_reduce_scatter), every residual_batch function a layer stack calls,
# an FFN exit that does not hand p on untouched, a row-transport exit, an attention prepare that did not consume it (or that captures the
# producer rows), an attention finish.
# Declines (logged once each) keep the stock tail: no addend, CUDA graph capture or a breakable / piecewise graph scope, attention CP,
# shapes / dtypes / layouts the kernel does not take, add3 not covered, a fold3 build failure.
# K31PF_A3FOLD_CHECK=N (smoke / check arm only; syncs): the first N consumed calls of each process also run add3 + the original
# aggregation into scratch and compare out, prefix and bank bitwise ('check ... PASS|FAIL').
# K31PF_A3FOLD_POISON=1 (smokes only, never timed): p is NaN-filled at defer, so a reader the hooks miss reads NaN.
# With CHECK or POISON set, a probe counts non-finite values of the stack output at residual_batch.to_pp / final_norm ('probe ...').
_K31PF_A3_TAG = "K31PF_A3FOLD"
_k31pf_a3_state = {
    "on": False, "check": 0, "poison": False, "probe": False, "pending": None, "deferred": 0, "consumed": 0, "checked": 0,
    "check_fail": 0, "flushed": {}, "declined": set(), "hooked": False, "fold3": None, "probe_n": 0, "probe_nonfinite": 0,
    "exit_why": {},
}  # fmt: skip


def _k31pf_a3_log(msg):
    """One K31PF_A3FOLD line with this process's pid and torch.distributed rank (-1 before init): per-rank path proof."""
    try:
        import torch.distributed as dist

        rk = dist.get_rank() if dist.is_available() and dist.is_initialized() else -1
    except Exception:  # noqa: BLE001
        rk = -1
    print(f"{_K31PF_A3_TAG} pid={os.getpid()} rank={rk} {msg}", flush=True)


def _k31pf_a3_decline(reason):
    st = _k31pf_a3_state
    if reason not in st["declined"]:
        st["declined"].add(reason)
        _k31pf_a3_log(f"decline reason={reason}")
    return None


def _k31pf_a3_matches(pend, t):
    return (
        isinstance(t, torch.Tensor)
        and t.data_ptr() == pend["ptr"]
        and tuple(t.shape) == pend["shape"]
        and tuple(t.stride()) == pend["stride"]
        and t.dtype == torch.bfloat16
        and t.device == pend["device"]
    )


def _k31pf_a3_release(pend):
    pend["a"] = pend["b"] = pend["c"] = None


def _k31pf_a3_flush(reason):
    """Materialize a deferred p with the stock add3 kernel (the MoE tail's own form) before any other use of it."""
    st = _k31pf_a3_state
    pend = st["pending"]
    if pend is None:
        return
    st["pending"] = None
    from sglang.kernels.ops.elementwise import add3 as _k31_add3

    _k31_add3.add3(pend["a"], pend["b"], pend["c"], out=pend["p"])  # prefetch_bc off: correct for any producer distance
    _k31pf_a3_release(pend)
    n = st["flushed"].get(reason, 0) + 1
    st["flushed"][reason] = n
    if n in (1, 10, 100, 1000, 10000):
        _k31pf_a3_log(f"flush reason={reason} n={n} deferred={st['deferred']} consumed={st['consumed']}")


def _k31pf_a3_graph_ctx():
    """The name of a graph scope the deferral must not span, else None (a breakable CUDA graph replays only its segment graphs, never
    the Python between them; likewise a torch.compile piecewise graph)."""
    try:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import is_in_breakable_cuda_graph
    except ImportError:
        is_in_breakable_cuda_graph = None
    if is_in_breakable_cuda_graph is not None and is_in_breakable_cuda_graph():
        return "bcg"
    try:
        from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import is_in_tc_piecewise_cuda_graph
    except ImportError:
        is_in_tc_piecewise_cuda_graph = None
    if is_in_tc_piecewise_cuda_graph is not None and is_in_tc_piecewise_cuda_graph():
        return "tc_piecewise"
    return None


def _k31pf_a3_cp_size():
    """Attention-CP group size (1 = no CP); None when unreadable (the deferral then declines)."""
    try:
        from sglang.srt.runtime_context import get_parallel

        return int(get_parallel().attn_cp_size)
    except Exception:  # noqa: BLE001
        return None


def _k31pf_a3_rows_ok(rows):
    return rows is None or (isinstance(rows, slice) and rows.step in (None, 1))


def _k31pf_a3_defer(a, b, c):
    """The latent MoE tail's add3, deferred: returns p (unwritten until its reader) or None = the caller runs its stock tail."""
    st = _k31pf_a3_state
    if not st["on"]:
        return None
    try:
        if b is None or c is None:
            return _k31pf_a3_decline("no_addend")
        if not all(isinstance(t, torch.Tensor) and t.is_cuda for t in (a, b, c)):
            return _k31pf_a3_decline("device")
        if torch.cuda.is_current_stream_capturing():
            return _k31pf_a3_decline("capture")
        g = _k31pf_a3_graph_ctx()
        if g is not None:
            return _k31pf_a3_decline(g)
        cp = _k31pf_a3_cp_size()
        if cp != 1:
            return _k31pf_a3_decline("cp" if cp is not None else "cp_unknown")
        if a.dim() != 2 or tuple(b.shape) != tuple(a.shape) or tuple(c.shape) != tuple(a.shape):
            return _k31pf_a3_decline("shape")
        T, H = a.shape
        if T == 0:
            return _k31pf_a3_decline("empty")
        if not _use_fast(H):
            return _k31pf_a3_decline("not_fast_path")
        if not all(t.dtype == torch.bfloat16 for t in (a, b, c)):
            return _k31pf_a3_decline("dtype")
        if not (a.is_contiguous() and b.is_contiguous() and c.is_contiguous()):
            return _k31pf_a3_decline("layout")
        if not (a.device == b.device == c.device):
            return _k31pf_a3_decline("device_mix")
        from sglang.kernels.ops.elementwise import add3 as _k31_add3

        if not _k31_add3.covered(a, b, c):
            return _k31pf_a3_decline("add3_not_covered")
        if st["fold3"] is None:
            from sglang.kernels.ops.attention.attn_res import attn_res_fused_tma_fold3

            st["fold3"] = attn_res_fused_tma_fold3
        _k31pf_a3_hooks()
    except Exception as e:  # noqa: BLE001  (setup failure: the stock tail runs)
        return _k31pf_a3_decline("setup_error:" + type(e).__name__ + ":" + str(e)[:160])
    if st["pending"] is not None:
        _k31pf_a3_flush("stale_pending")
    p = torch.empty_like(a)
    if st["poison"]:
        p.view(torch.int16).fill_(0x7FC1)  # NaN bits: a reader the hooks miss propagates NaN
    st["pending"] = {
        "p": p, "a": a, "b": b, "c": c,
        "ptr": p.data_ptr(), "shape": tuple(p.shape), "stride": tuple(p.stride()), "device": p.device,
    }  # fmt: skip
    st["deferred"] += 1
    if st["deferred"] in (1, 10, 100, 1000, 10000):
        _k31pf_a3_log(f"defer rows={T} deferred={st['deferred']} consumed={st['consumed']} flushed={sum(st['flushed'].values())}")
    return p


def _k31pf_a3_consume(res, pend, hidden_states, score_proj, score_norm, out_norm, write, rows=None, mxfp8=False):
    """AttnResidual.forward(p, None, rows, write) for a deferred p: (normed, hidden_states), or None = the caller flushes and runs the
    original. Returns the caller's own hidden_states object as the head, as the original forward does (the stream checks identity).
    With mxfp8 (K31PF_ARMX8) the fold3 may write normed as Mxfp8SwizzledInput."""
    st = _k31pf_a3_state
    try:
        if rows is None and res.written_on_slice:
            return _k31pf_a3_decline("written_on_slice")  # the original raises here; the flush + original keeps that
        nvb = res.num_valid_blocks
        if not (isinstance(nvb, int) and 1 <= nvb <= 8):
            return _k31pf_a3_decline("nvb")
        p = pend["p"]
        T, H = p.shape
        bank = res.block_residual if rows is None else res.block_residual[rows]
        if bank.dim() != 3 or bank.shape[0] != T or bank.shape[2] != H or bank.dtype != torch.bfloat16 or not bank.is_contiguous():
            return _k31pf_a3_decline("bank")
        if nvb > bank.shape[1] or (write and nvb >= bank.shape[1]):
            return _k31pf_a3_decline("bank_rows")
        if bank.device != p.device:
            return _k31pf_a3_decline("device_mix")
        if score_norm.variance_epsilon != out_norm.variance_epsilon:
            return _k31pf_a3_decline("eps")
        if out_norm.weight.dtype != torch.bfloat16:
            return _k31pf_a3_decline("dtype")
    except Exception as e:  # noqa: BLE001
        return _k31pf_a3_decline("setup_error:" + type(e).__name__ + ":" + str(e)[:160])
    if mxfp8 and rows is None:
        mx = _k31pf_armx8_run(pend["a"], pend["b"], pend["c"], res.block_residual, nvb, score_proj, score_norm, out_norm,
                              bool(write), prefix_out=pend["p"])  # fmt: skip
        if mx is not None:
            st["pending"] = None
            _k31pf_a3_release(pend)
            st["consumed"] += 1
            if write:
                res._count_write(None)
            return mx, hidden_states
    cw = get_cw(score_proj, score_norm, dtype=torch.bfloat16)
    fused_write = bool(write)  # the fast path fuses the bank write (AttnResidual.forward)
    chk = st["checked"] < st["check"] and not torch.cuda.is_current_stream_capturing()
    bank_ref = bank.clone() if chk else None
    out = torch.empty_like(p)
    st["pending"] = None
    st["fold3"](pend["a"], pend["b"], pend["c"], bank, cw, out_norm.weight, out, p, nvb, score_norm.variance_epsilon,
                write_prefix=fused_write)  # fmt: skip
    st["consumed"] += 1
    n = st["consumed"]
    if chk:
        from sglang.kernels.ops.elementwise import add3 as _k31_add3

        st["checked"] += 1
        p_ref = _k31_add3.add3(pend["a"], pend["b"], pend["c"])
        r_out = _aggregate(p_ref, bank_ref, nvb, score_proj, score_norm, out_norm, write_bank_row=fused_write)
        eq = [bool(torch.equal(out.view(torch.int16), r_out.view(torch.int16))),
              bool(torch.equal(p.view(torch.int16), p_ref.view(torch.int16))),
              bool(torch.equal(bank.view(torch.int16), bank_ref.view(torch.int16)))]  # fmt: skip
        ok = all(eq)
        st["check_fail"] += 0 if ok else 1
        _k31pf_a3_log(f"check call={n} rows={T} nvb={nvb} write={int(fused_write)} out={int(eq[0])} prefix={int(eq[1])} "
                      f"bank={int(eq[2])} {'PASS' if ok else 'FAIL'}")  # fmt: skip
        del bank_ref, p_ref, r_out
    _k31pf_a3_release(pend)
    if fused_write:
        res._count_write(rows)  # row nvb written in-kernel (on this rank's slice when rows is given)
    if n in (1, 10, 100, 1000, 10000):
        _k31pf_a3_log(f"run engaged=1 rows={T} nvb={nvb} nb={bank.shape[1]} write={int(fused_write)} consumed={n} "
                      f"deferred={st['deferred']} flushed={sum(st['flushed'].values())} sliced={int(rows is not None)}")  # fmt: skip
    return out, hidden_states


def _k31pf_a3_exit_why(ex, keep_output, replace_at_exit):
    """None when FfnExit.finish hands its input on untouched (the REPLACE_AT_EXIT update, no sum owed, the keep_output move, no output
    transform, no DP return, no MoE finalize handoff, no declared sum, no row transport: exit.py _complete_now / _record_output read no
    data then); else the first clause that fails."""
    import functools

    c = getattr(ex, "_complete", None)
    if not isinstance(c, functools.partial):
        return "complete_not_partial"
    fn = getattr(c.func, "__func__", c.func)
    if getattr(fn, "__name__", "") != "_complete_now":
        return "complete_" + str(getattr(fn, "__name__", "?"))[:40]
    kw = c.keywords
    steps = kw.get("steps")
    if kw.get("owes_sum") is not False:
        return "owes_sum"
    if kw.get("dp_step") is not None:
        return "dp_step"
    if kw.get("output_move") is not keep_output:
        return "output_move_" + str(getattr(kw.get("output_move"), "__name__", type(kw.get("output_move")).__name__))[:40]
    if steps is None or getattr(steps, "returns_over_dp", True):
        return "returns_over_dp"
    if getattr(getattr(steps, "output", None), "transform", 1) is not None:
        return "transform"
    if getattr(steps, "writes_at_handoff", False):
        return "writes_at_handoff"
    upd = kw.get("update", None)
    if upd is not None and upd is not replace_at_exit:
        return "complete_update"
    if getattr(ex, "_update", None) is not replace_at_exit:
        return "update"
    if getattr(ex, "defer_moe_finalize", True):
        return "defer_moe_finalize"
    if getattr(ex, "_declared_sum", 1) is not None:
        return "declared_sum"
    stream = getattr(ex, "_stream", None)
    if stream is None or getattr(stream, "transport", 1) is not None:
        return "transport"
    return None


def _k31pf_a3_flush_first(fn, reason):
    import functools

    @functools.wraps(fn)
    def w(*args, **kw):
        if _k31pf_a3_state["pending"] is not None:
            _k31pf_a3_flush(reason)
        return fn(*args, **kw)

    w._k31pf_a3 = True
    return w


def _k31pf_a3_probe_wrap(fn, where):
    """CHECK / POISON smokes: count non-finite values of the stack output (control: the CHECK arm; a POISON arm with more points at a
    reader the hooks missed)."""
    import functools

    @functools.wraps(fn)
    def w(*args, **kw):
        r = fn(*args, **kw)
        st = _k31pf_a3_state
        try:
            t = r
            if not isinstance(t, torch.Tensor):
                tensors = getattr(r, "tensors", None)
                t = tensors.get("hidden_states") if isinstance(tensors, dict) else (r[0] if isinstance(r, tuple) else None)
            if isinstance(t, torch.Tensor) and t.is_floating_point() and not torch.cuda.is_current_stream_capturing():
                nf = int((~torch.isfinite(t)).sum().item())
                st["probe_n"] += 1
                st["probe_nonfinite"] += nf
                if st["probe_n"] <= 64 or nf:
                    _k31pf_a3_log(f"probe where={where} n={st['probe_n']} rows={t.shape[0] if t.dim() else 0} nonfinite={nf} "
                                  f"total_nonfinite={st['probe_nonfinite']} poison={int(st['poison'])}")  # fmt: skip
        except Exception as e:  # noqa: BLE001
            _k31pf_a3_log("probe error " + type(e).__name__ + ":" + str(e)[:120])
        return r

    w._k31pf_a3_probe = True
    return w


def _k31pf_a3_hooks():
    """Installed at the first deferral (the layer-boundary modules import this one)."""
    st = _k31pf_a3_state
    if st["hooked"]:
        return
    from sglang.srt.layers.layer_boundary import exit as _lb_exit
    from sglang.srt.layers.layer_boundary import ops as _lb_ops
    from sglang.srt.layers.layer_boundary import stage as _lb_stage
    from sglang.srt.layers.layer_boundary.residual import add_norm as _lb_an
    from sglang.srt.layers.layer_boundary.residual import batch as _lb_batch

    # Every residual_batch entry a layer stack calls (kimi_k3 calls them through the module); stream_of is read by prepare itself and
    # is not wrapped (stage.py binds it at import).
    names = ("start", "clear", "export_replay_handoff", "import_replay_handoff", "written_residual", "complete_output", "take_output",
             "final_norm", "read_output", "to_pp", "snapshot", "add_to_output", "fold", "set_written")  # fmt: skip
    for name in names:
        f = getattr(_lb_batch, name, None)
        if f is not None and not getattr(f, "_k31pf_a3", False):
            setattr(_lb_batch, name, _k31pf_a3_flush_first(f, "batch." + name))
    if st["probe"]:
        for name in ("to_pp", "final_norm"):
            f = getattr(_lb_batch, name, None)
            if f is not None and not getattr(f, "_k31pf_a3_probe", False):
                setattr(_lb_batch, name, _k31pf_a3_probe_wrap(f, name))
    keep, replace = _lb_ops.keep_output, _lb_an.REPLACE_AT_EXIT
    ffn_exit = _lb_exit.FfnExit
    if not getattr(ffn_exit.finish, "_k31pf_a3", False):
        o_fin = ffn_exit.finish

        def finish(self, hidden_states):
            pend = _k31pf_a3_state["pending"]
            if pend is not None:
                why = "no_match" if not _k31pf_a3_matches(pend, hidden_states) else _k31pf_a3_exit_why(self, keep, replace)
                if why is not None:
                    ew = _k31pf_a3_state["exit_why"]
                    ew[why] = ew.get(why, 0) + 1
                    if ew[why] in (1, 100):
                        _k31pf_a3_log(f"ffn_exit flush why={why} n={ew[why]}")
                    _k31pf_a3_flush("ffn_exit")
            return o_fin(self, hidden_states)

        finish._k31pf_a3 = True
        ffn_exit.finish = finish
    try:
        from sglang.srt.layers.layer_boundary import row_transport as _lb_rt

        tx = getattr(_lb_rt, "TransportExit", None)
        if tx is not None and not getattr(tx.finish, "_k31pf_a3", False):
            tx.finish = _k31pf_a3_flush_first(tx.finish, "transport_exit")
    except ImportError:
        pass
    sb = _lb_stage.StageBoundary
    kind_attn = _lb_stage.StageKind.ATTENTION
    if not getattr(sb.prepare, "_k31pf_a3", False):
        o_prep = sb.prepare

        def prepare(self, hidden_states, forward_batch, *, cache=None, **call):
            pend = _k31pf_a3_state["pending"]
            if pend is not None:
                if self.kind is not kind_attn or not _k31pf_a3_matches(pend, hidden_states):
                    _k31pf_a3_flush("prepare_other")
                    pend = None
                elif call.get("capture") is not None:  # a capture callback on the producer rows reads p
                    _k31pf_a3_flush("prepare_capture")
                    pend = None
            r = o_prep(self, hidden_states, forward_batch, cache=cache, **call)
            if pend is not None and _k31pf_a3_state["pending"] is pend:
                _k31pf_a3_flush("attn_prepare_unconsumed")  # the read did not take it (a reader before it saw p unwritten: POISON shows it)
            return r

        prepare._k31pf_a3 = True
        sb.prepare = prepare
    if not getattr(sb.finish, "_k31pf_a3", False):
        o_sfin = sb.finish

        def sfinish(self, hidden_states, forward_batch, *, update_context=None):
            if _k31pf_a3_state["pending"] is not None and self.kind is kind_attn:
                _k31pf_a3_flush("attn_finish")
            return o_sfin(self, hidden_states, forward_batch, update_context=update_context)

        sfinish._k31pf_a3 = True
        sb.finish = sfinish
    st["hooked"] = True
    _k31pf_a3_log(f"hooks installed batch={len(names)} ffn_exit=1 transport_exit=1 stage_prepare=1 stage_finish=1 probe={int(st['probe'])}")


def _k31pf_a3_install(cls):
    """Wrap AttnResidual.forward (consume) and its other entry points (flush first)."""
    if getattr(cls, "_k31pf_a3_orig_forward", None) is not None:
        return
    st = _k31pf_a3_state
    st["check"] = int(os.environ.get(_K31PF_A3_TAG + "_CHECK", "0") or 0)
    st["poison"] = os.environ.get(_K31PF_A3_TAG + "_POISON", "0") not in ("", "0")
    st["probe"] = st["check"] > 0 or st["poison"]
    orig = cls.forward
    cls._k31pf_a3_orig_forward = orig

    def forward(self, hidden_states, prefix_sum, score_proj, score_norm, out_norm, rows=None, write=False, mxfp8=False):
        pend = _k31pf_a3_state["pending"]
        if pend is not None:
            if prefix_sum is None and _k31pf_a3_rows_ok(rows) and _k31pf_a3_matches(pend, hidden_states):
                r = _k31pf_a3_consume(self, pend, hidden_states, score_proj, score_norm, out_norm, write, rows, mxfp8=mxfp8)
                if r is not None:
                    return r
                _k31pf_a3_flush("consume_declined")
            else:
                _k31pf_a3_flush("forward_other")
        return orig(self, hidden_states, prefix_sum, score_proj, score_norm, out_norm, rows=rows, write=write, mxfp8=mxfp8)

    forward.__doc__ = orig.__doc__
    forward.__qualname__ = orig.__qualname__
    forward._k31pf_a3 = True
    cls.forward = forward
    for name in ("write", "forward_sp_all_gather", "forward_sp_reduce_scatter"):
        setattr(cls, name, _k31pf_a3_flush_first(getattr(cls, name), "attn_residual." + name))
    st["on"] = True
    _k31pf_a3_log(f"installed v0.1 check={st['check']} poison={int(st['poison'])} probe={int(st['probe'])} kernel=attn_res_fused_tma_fold3")


def _k31pf_a3_maybe_install():
    v = os.environ.get(_K31PF_A3_TAG, "0")
    if v not in ("0", "1"):
        raise RuntimeError(f"{_K31PF_A3_TAG} must be 0 or 1, got {v!r}")
    if v == "1":
        _k31pf_a3_install(AttnResidual)


_k31pf_a3_maybe_install()
# K31PF<<< A3FOLD339


# K31PF>>> ARMX8 v0.1 (gfwd8-1227; default off; P only; bitwise class).
# K31PF_ARMX8=1: a KDA layer's attention-side read (AttnBankState.reads_mxfp8, set where MXQ1's predicate holds) runs the
# aggregation kernel with F2''s MXFP8 epilogue stored to this GPU (fused_tma.cuh built with -DK31PF_SRC_ARMX8=1, run_mx) and
# hands the in-proj linears Mxfp8SwizzledInput: the BF16 normed write and MXQ1's quantise kernel do not run. Same bytes as
# flashinfer mxfp8_quantize(cute-dsl, alignment 32) on the BF16 output (F2' unit). Plain, ARFOLD fold and A3FOLD fold3 forms.
# Declines (logged once each; the BF16 read runs): capture or a graph scope, attention CP or TP, rows on a slice, a pending
# add without ARFOLD, shapes / dtypes / layouts the kernel does not take, a build failure.
# K31PF_ARMX8_CHECK=N (smoke only; syncs): the first N engaged calls also run the stock kernel + flashinfer quantise into
# scratch and compare data, scales, prefix and the bank row bytewise ('check ... PASS|FAIL').
_K31PF_ARMX8_TAG = "K31PF_ARMX8"
_k31pf_armx8_state = {"on": None, "check": 0, "checked": 0, "check_fail": 0, "calls": 0, "declined": set(), "mods": {}}


def _k31pf_armx8_log(msg):
    print(f"{_K31PF_ARMX8_TAG} {msg} pid={os.getpid()}", flush=True)


def k31pf_armx8_on() -> bool:
    st = _k31pf_armx8_state
    if st["on"] is None:
        v = os.environ.get(_K31PF_ARMX8_TAG, "0").strip()
        if v not in ("", "0", "1"):
            raise RuntimeError(f"{_K31PF_ARMX8_TAG} must be 0 or 1, got {v!r}")
        st["on"] = v == "1"
        st["check"] = int(os.environ.get(_K31PF_ARMX8_TAG + "_CHECK", "0") or 0)
        if st["on"]:
            _k31pf_armx8_log(f"on v0.1 check={st['check']}")
    return st["on"]


def _k31pf_armx8_decline(reason):
    st = _k31pf_armx8_state
    if reason not in st["declined"]:
        st["declined"].add(reason)
        _k31pf_armx8_log(f"decline reason={reason}")
    return None


def _k31pf_armx8_module(chunk_rows, occupancy, consumer_regs):
    key = (chunk_rows, occupancy, consumer_regs)
    mods = _k31pf_armx8_state["mods"]
    m = mods.get(key)
    if m is False:  # a failed build is not retried per call
        raise RuntimeError("k31pf_armx8 build failed earlier")
    if m is None:
        mods[key] = False
        from sglang.kernels.jit.utils import load_jit, make_cpp_args, override_jit_cuda_arch
        from sglang.kernels.ops.attention.attn_res import _DIM, _MAX_BANK_ROWS

        major, minor = torch.cuda.get_device_capability()
        args = make_cpp_args(_DIM, _MAX_BANK_ROWS, chunk_rows, occupancy, consumer_regs)
        with override_jit_cuda_arch(major, minor, suffix="a"):
            m = load_jit(
                "k31pf_armx8_attn_res_" + "_".join(str(a) for a in key),
                *args,
                cuda_files=["kimi_k3/attn_res/fused_tma.cuh"],
                cuda_wrappers=[("run_mx", f"K31PfArmx8AttnResFusedTmaKernel<{args}>::run_mx")],
                extra_cuda_cflags=["-O3", "--use_fast_math", "-DK31PF_SRC_ARMX8=1"],
            )
        mods[key] = m
        _k31pf_armx8_log(f"module built key={key} cc={major}.{minor}")
    return m


def _k31pf_armx8_scope():
    """None when an eager read may hand MXFP8 on, else the decline reason."""
    if torch.cuda.is_current_stream_capturing():
        return "capture"
    g = _k31pf_a3_graph_ctx()
    if g is not None:
        return g
    cp = _k31pf_a3_cp_size()
    if cp != 1:
        return "cp" if cp is not None else "cp_unknown"
    try:
        from sglang.srt.runtime_context import get_parallel

        if int(get_parallel().attn_tp_size) != 1:
            return "attn_tp"
    except Exception:  # noqa: BLE001
        return "attn_tp_unknown"
    return None


def _k31pf_armx8_run(a, b, c, bank, nvb, score_proj, score_norm, out_norm, write, prefix_out=None):
    """The attention read's aggregation of prefix a (+ b (+ c)), normed output as Mxfp8SwizzledInput; with b, the folded prefix
    goes to prefix_out; with write, the prefix also goes to bank row nvb. None = declined (nothing written; the caller runs BF16)."""
    st = _k31pf_armx8_state
    try:
        if not k31pf_armx8_on():
            return None
        why = _k31pf_armx8_scope()
        if why is not None:
            return _k31pf_armx8_decline(why)
        if a.dim() != 2 or a.shape[0] == 0 or not a.is_cuda:
            return _k31pf_armx8_decline("shape")
        T, H = a.shape
        if not _use_fast(H):
            return _k31pf_armx8_decline("not_fast_path")
        addends = [t for t in (b, c) if t is not None]
        if c is not None and b is None or (prefix_out is None) != (b is None):
            return _k31pf_armx8_decline("fold_args")
        same = [a, *addends] + ([prefix_out] if prefix_out is not None else [])
        if not all(t.dtype == torch.bfloat16 and t.is_contiguous() and tuple(t.shape) == (T, H) and t.device == a.device
                   for t in same):  # fmt: skip
            return _k31pf_armx8_decline("layout")
        if prefix_out is not None and prefix_out.data_ptr() in {t.data_ptr() for t in (a, *addends)}:
            return _k31pf_armx8_decline("alias")
        if not (isinstance(nvb, int) and 1 <= nvb <= 8):
            return _k31pf_armx8_decline("nvb")
        if (bank.dim() != 3 or bank.shape[0] != T or bank.shape[2] != H or bank.dtype != torch.bfloat16
                or not bank.is_contiguous() or nvb > bank.shape[1] or (write and nvb >= bank.shape[1])):  # fmt: skip
            return _k31pf_armx8_decline("bank")
        if score_norm.variance_epsilon != out_norm.variance_epsilon or out_norm.weight.dtype != torch.bfloat16:
            return _k31pf_armx8_decline("norm")
        from sglang.kernels.ops.attention.attn_res import _tuning

        m = _k31pf_armx8_module(*_tuning(nvb, T))
    except Exception as e:  # noqa: BLE001  (build / import failure: the BF16 read runs)
        return _k31pf_armx8_decline("setup_error:" + type(e).__name__ + ":" + str(e)[:160])
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

    cw = get_cw(score_proj, score_norm, dtype=torch.bfloat16)
    q = torch.empty((T, H), dtype=torch.uint8, device=a.device)
    sf = torch.empty(((T + 127) // 128) * 128 * (H // 32), dtype=torch.uint8, device=a.device)
    if T % 128:
        sf[(T // 128) * 128 * (H // 32) :].zero_()  # the kernel leaves the last tile's padding rows unwritten
    m.run_mx(a, bank, cw, out_norm.weight, q, sf, 0 if b is None else b.data_ptr(), 0 if c is None else c.data_ptr(),
             0 if prefix_out is None else prefix_out.data_ptr(), nvb, score_norm.variance_epsilon, bool(write))  # fmt: skip
    st["calls"] += 1
    n = st["calls"]
    if st["checked"] < st["check"]:
        st["checked"] += 1
        _k31pf_armx8_check(n, a, b, c, bank, nvb, cw, out_norm, score_norm.variance_epsilon, write, prefix_out, q, sf)
    if n in (1, 10, 100, 1000, 10000):
        _k31pf_armx8_log(f"run engaged=1 rows={T} nvb={nvb} fold={len(addends)} write={int(bool(write))} calls={n}")
    return Mxfp8SwizzledInput(q.view(torch.float8_e4m3fn), sf)


def _k31pf_armx8_check(n, a, b, c, bank, nvb, cw, out_norm, eps, write, prefix_out, q, sf):
    """K31PF_ARMX8_CHECK: the stock kernel (no bank write; it reads rows < nvb only) + flashinfer quantise into scratch."""
    from sglang.kernels.ops.attention import attn_res as _ar
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    st = _k31pf_armx8_state
    T, H = a.shape
    out = torch.empty_like(a)
    if b is None:
        _ar.attn_res_fused_tma(a, bank, cw, out_norm.weight, out, nvb, eps, write_prefix=False)
        pre = a
    elif c is None:
        pre = torch.empty_like(a)
        _ar.attn_res_fused_tma_fold(a, b, bank, cw, out_norm.weight, out, pre, nvb, eps, write_prefix=False)
    else:
        pre = torch.empty_like(a)
        _ar.attn_res_fused_tma_fold3(a, b, c, bank, cw, out_norm.weight, out, pre, nvb, eps, write_prefix=False)
    rq, rs = flashinfer_mxfp8_quantize(out, is_sf_swizzled_layout=True, alignment=32)
    rs = rs.view(torch.uint8).reshape(-1)
    valid = (T // 128) * 128 * (H // 32)  # whole 128-row tiles; the last partial tile is compared on its own below
    eq = {
        "data": bool(torch.equal(q, rq.view(torch.uint8))),
        "sf_tiles": rs.numel() == sf.numel() and bool(torch.equal(sf[:valid], rs[:valid])),
        "sf_all": rs.numel() == sf.numel() and bool(torch.equal(sf, rs)),
        "prefix": prefix_out is None or bool(torch.equal(prefix_out.view(torch.int16), pre.view(torch.int16))),
        "bank_row": not write or bool(torch.equal(bank[:, nvb].view(torch.int16), pre.view(torch.int16))),
    }
    if T % 128:  # rows of the last tile that exist
        idx = torch.arange((T // 128) * 128, T, device=a.device)
        kb = torch.arange(H // 32, device=a.device)
        off = (idx[:, None] >> 7) * (128 * (H // 32)) + (kb[None, :] >> 2) * 512 + (idx[:, None] & 31) * 16 \
            + ((idx[:, None] & 127) >> 5) * 4 + (kb[None, :] & 3)  # fmt: skip
        eq["sf_tiles"] = eq["sf_tiles"] and rs.numel() == sf.numel() and bool(torch.equal(sf[off], rs[off]))
    ok = eq["data"] and eq["sf_tiles"] and eq["prefix"] and eq["bank_row"]
    st["check_fail"] += 0 if ok else 1
    _k31pf_armx8_log(f"check call={n} rows={T} nvb={nvb} fold={int(b is not None) + int(c is not None)} write={int(bool(write))} "
                     + " ".join(f"{k}={int(v)}" for k, v in eq.items()) + f" sf_shape={tuple(rs.shape)} {'PASS' if ok else 'FAIL'}")


def _k31pf_armx8_forward(res, hidden_states, prefix_sum, score_proj, score_norm, out_norm, write):
    """AttnResidual.forward(..., mxfp8=True) on every row: (Mxfp8SwizzledInput, prefix) or None (the BF16 read runs)."""
    nvb = res.num_valid_blocks
    why = _k31pf_armx8_scope()
    if why is not None:
        return _k31pf_armx8_decline(why)
    if prefix_sum is None:
        mx = _k31pf_armx8_run(hidden_states, None, None, res.block_residual, nvb, score_proj, score_norm, out_norm, write)
        prefix = hidden_states
    else:
        if not _arfold_on():
            return _k31pf_armx8_decline("pending_add_without_arfold")
        prefix = torch.empty_like(prefix_sum)
        mx = _k31pf_armx8_run(prefix_sum, hidden_states, None, res.block_residual, nvb, score_proj, score_norm, out_norm, write,
                              prefix_out=prefix)  # fmt: skip
    if mx is None:
        return None
    if write:
        res._count_write(None)
    return mx, prefix
# K31PF<<< ARMX8
