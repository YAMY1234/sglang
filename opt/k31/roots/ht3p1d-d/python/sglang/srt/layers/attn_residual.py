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
    ) -> None:
        num_tokens, hidden_size = hidden_states.shape
        # Frozen snapshot rows [T, NB, H]; raw tensor for PP transfer and the
        # legacy kernel path.
        self.block_residual = hidden_states.new_empty(
            (num_tokens, block_num, hidden_size)
        )
        self.num_valid_blocks = 0
        # Whether a write snapshotted only this rank's slice of the rows, which
        # leaves the bank's other rows stale on this rank.
        self.written_on_slice = False
        # VPORT (SGLANG_K3_SP_VLLM_BOUNDARY): reduce ordinal of this forward (parity = ordinal % 2, baked per
        # layer at capture, the same sequence on every rank and replay) and the parity of a gather the port took
        # whose reduce has not run yet (that reduce re-arms its box).
        self._vsp_ordinal = 0
        self._vsp_pending: Optional[tuple] = None  # (parity, gather was MXFP8)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate; with write=True also snapshot the aggregated prefix
        (the second return value) into the next bank row — fused into the
        fast kernel (the row streams through its score pass anyway), a
        standalone .write() copy on every other path."""
        hidden_states, prefix_sum = _vsp_materialize(hidden_states), _vsp_materialize(prefix_sum)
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
        layer_boundary: bool = False,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Fuse a local aggregation point and the following row all-gather.
        With ``mxfp8`` (F2', SGLANG_K3_SP_AG_MXFP8) the gathered rows come back as
        Mxfp8SwizzledInput when the MXFP8 form takes the batch, else in BF16."""
        if self._vsp_pending is not None and not layer_boundary:
            raise RuntimeError(
                "K3 vLLM SP boundary: a terminal read before the reduce of a gather the port took"
            )
        nvb = self.num_valid_blocks
        if nvb == 0:
            return None
        prefix_sum = _vsp_materialize(prefix_sum)
        if prefix_sum is not None and prefix_sum.shape != hidden_states.shape:
            prefix_sum = prefix_sum[rows]
        f2mla = None
        if callable(mxfp8):  # wcore F2-MLA v0.1: an MLA layer's ask; only the vLLM port publishes its MXFP8 rows, else BF16
            f2mla, mxfp8 = mxfp8, False
        if (
            layer_boundary
            and envs.SGLANG_K3_SP_VLLM_BOUNDARY.get()
            and (not mxfp8 or envs.SGLANG_K3_SP_VLLM_BOUNDARY_MX.get())
        ):
            read = self._vllm_gather(
                hidden_states, prefix_sum, score_proj, score_norm, out_norm, rows, write,
                mx=f2mla if f2mla is not None else mxfp8,
            )
            if read is not None:
                return read
        if mxfp8 == 4:  # F2'-W4 v0.1: the port did not take the MXFP4 read; the BF16 gather below (the served W4 path)
            _f2w4_log("DECLINE", f"the vLLM port did not take a gather of {hidden_states.shape[0]} rows a rank: BF16 gather")
        hidden_states = _vsp_materialize(hidden_states)  # VPORT 2c: the port did not take this read
        prefix = hidden_states if prefix_sum is None else prefix_sum.add(hidden_states)
        bank = self.block_residual[rows]
        cw = get_cw(score_proj, score_norm, dtype=torch.bfloat16)
        assert score_norm.variance_epsilon == out_norm.variance_epsilon
        from sglang.srt.layers.communication import k3_sp_collective

        if mxfp8 and mxfp8 != 4:  # F2'-W4 v0.1: never the fused_tma MXFP8 form for an MXFP4 read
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
        if envs.SGLANG_K3_SP_VLLM_BOUNDARY.get():
            read = self._vllm_reduce(
                hidden_states, prefix_sum, score_proj, score_norm, out_norm, rows
            )
            if read is not None:
                return read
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

    # VPORT: vLLM's fused SP layer boundaries (layers/communication/k3_vllm_boundary.py). Both take a batch on
    # the same shape rule, so a gather the port took always has its reduce (which re-arms the gather's box).
    def _vllm_gather(self, hidden_states, prefix_sum, score_proj, score_norm, out_norm, rows, write, mx=False):
        from sglang.srt.layers.communication import k3_vllm_boundary as vb

        if self._vsp_pending is not None:
            raise RuntimeError("K3 vLLM SP boundary: two gathers without a reduce between them")
        sppf = getattr(mx, "sppf_target", None)  # SPPF v0.1 (wcore WCORER333.9): kimi_k3's SppfMode4 names its in-proj
        n = hidden_states.shape[0]
        if not (vb.takes(n * vb.tp()) and _vsp_row(hidden_states)):
            return None
        nvb = self.num_valid_blocks
        split = vb.pending_split(hidden_states) if prefix_sum is None else None
        if split is not None:
            # VPORT 2c: hidden_states is the previous MoE's placeholder stream; its delta waits as FP32 latent-up
            # partials + the shared output (SplitDelta), folded in this kernel onto the MoE's input stream.
            delta, base = split
            if not _vsp_row(base) or base.shape != hidden_states.shape:
                return None
            prefix = _vsp_owned(base)
        elif prefix_sum is None:
            # The stream head is hidden_states itself (no pending add); the kernel keeps it as the prefix.
            delta, prefix = None, hidden_states
        else:
            if not _vsp_row(prefix_sum) or prefix_sum.shape != hidden_states.shape:
                return None
            # The kernel updates the prefix in place: never inside a larger tensor's storage.
            delta, prefix = hidden_states, _vsp_owned(prefix_sum)
        if mx == 4:  # F2'-W4 v0.1: MXFP4 rows only where the KPK W4 GEMM has a band, else the BF16 gather
            from sglang.kernels.ops.gemm.k31_pre.w4 import W4_MAX_ROWS

            mx = 4 if n * vb.tp() <= W4_MAX_ROWS else False
        if callable(mx):  # wcore F2-MLA v0.1: MXFP8 rows only where the MLA layer's fold takes them in this forward, else BF16
            rows_g = n * vb.tp()
            mx = bool(envs.SGLANG_K3_SP_VLLM_BOUNDARY_MX.get() and mx(rows_g))
            _f2mla_log(f"{rows_g} {int(mx)}", f"MLA layers' vLLM SP gather at {rows_g} global rows: {'MXFP8' if mx else 'BF16'}")
        parity = self._vsp_ordinal % 2
        pf = sppf() if (sppf is not None and mx) else None  # SPPF v0.1: the in-proj's W4 (None before its KPK merge); SPPF v0.2a (wcore WCORER334.1): or the MLA fold's W4 when this forward's gather is MXFP8
        gathered = vb.gather(
            delta,
            prefix,
            self.block_residual[rows],
            nvb,
            nvb if write else -1,
            (score_norm.weight, score_proj.weight, out_norm.weight),
            (score_norm.variance_epsilon, out_norm.variance_epsilon),
            parity,
            mx=mx,
            pf=pf,  # SPPF v0.1
        )
        if gathered is None:
            return None
        if split is not None:
            vb.clear_split(hidden_states)  # VPORT 2c: formed by this gather
        # v2: (parity, layout): the reduce re-arms the layout this gather wrote (BF16 rows, or MXFP8 rows + scales)
        self._vsp_pending = (parity, 4 if mx == 4 else bool(mx))  # F2'-W4 v0.1: 4 = MXFP4 rows (rearm4)
        if mx == 4:
            _f2w4_log(f"PATH gather mx4 {n * vb.tp()}", f"vLLM SP gather in MXFP4, global rows {n * vb.tp()}")
        if write:
            self._count_write(rows)  # row nvb written in-kernel
        return gathered, prefix

    def _vllm_reduce(self, hidden_states, prefix_sum, score_proj, score_norm, out_norm, rows):
        from sglang.srt.layers.communication import k3_vllm_boundary as vb

        pending, self._vsp_pending = self._vsp_pending, None
        nvb = self.num_valid_blocks
        local = rows.stop - rows.start
        residual = prefix_sum
        if residual is not None and residual.shape[0] != local:
            residual = residual[rows]
        takes = (
            nvb > 0
            and _vsp_row(hidden_states)
            and hidden_states.shape[0] == local * vb.tp()
            and vb.takes(hidden_states.shape[0])
            and (residual is None or (_vsp_row(residual) and residual.shape[0] == local))
        )
        if not takes:
            if pending is not None:
                raise RuntimeError(
                    "K3 vLLM SP boundary: the port took this layer's gather but cannot take its reduce"
                )
            return None
        parity = self._vsp_ordinal % 2
        if pending is not None and pending[0] != parity:
            raise RuntimeError("K3 vLLM SP boundary: parity out of step")
        gather_mx = pending is not None and pending[1]
        # A block-write layer's attention read left the residual empty: the attention sum is the new prefix.
        block_write = residual is None
        if block_write:
            prefix = hidden_states.new_empty((local, hidden_states.shape[1]))
        else:
            prefix = _vsp_owned(residual)
        out = hidden_states.new_empty((local, hidden_states.shape[1]))
        sppf = getattr(score_proj, "_k31_sppf_front", None)  # SPPF v0.2b (wcore WCORER334.2): kimi_k3 names this layer's MoE front (word on)
        pf = sppf(local) if sppf is not None else None
        vb.reduce(
            hidden_states,
            prefix,
            self.block_residual[rows],
            out,
            nvb - int(block_write),
            block_write,
            (score_norm.weight, score_proj.weight, out_norm.weight),
            (score_norm.variance_epsilon, out_norm.variance_epsilon),
            parity,
            gather_mx=gather_mx,
            mx4=envs.SGLANG_K31_FLATW4_PUB.get(),  # FLATW4 piece 1 v0.1 (default off)
            **({"pf": pf} if pf is not None else {}),  # SPPF v0.2b (wcore WCORER334.2) (word off: the pre-SPPF call)
        )
        self._vsp_ordinal += 1
        return out, prefix


_F2W4_SEEN: set = set()


def _f2w4_log(tag: str, msg: str) -> None:
    """F2'-W4 v0.1: one log line a tag a process."""
    if tag not in _F2W4_SEEN:
        _F2W4_SEEN.add(tag)
        import logging

        logging.getLogger(__name__).warning("K31_KDA_F2W4 v0.1 %s: %s", tag, msg)


def _vsp_materialize(t):
    """VPORT 2c: a placeholder stream whose SplitDelta is still pending is formed here, with stock's arithmetic, for
    every reader but the port gather (k3_vllm_boundary.materialize); any other tensor passes through."""
    if t is None or not (
        envs.SGLANG_K3_SP_VLLM_SPLIT_DELTA.get() or envs.SGLANG_K3_SP_VLLM_BADD_DELTA.get()
    ):
        return t
    from sglang.srt.layers.communication import k3_vllm_boundary as vb

    return vb.materialize(t)


def _vsp_row(t: torch.Tensor) -> bool:
    return t.dtype == torch.bfloat16 and t.ndim == 2 and t.is_contiguous() and t.shape[1] == 7168


def _vsp_owned(t: torch.Tensor) -> torch.Tensor:
    """t when it spans its whole storage (an in-place update touches nothing else), else a copy."""
    whole = t.storage_offset() == 0 and t.untyped_storage().nbytes() == t.numel() * t.element_size()
    return t if whole else t.clone()


_F2MLA_SEEN: set = set()


def _f2mla_log(tag: str, msg: str) -> None:
    """wcore F2-MLA v0.1: one log line a tag a process."""
    if tag not in _F2MLA_SEEN:
        _F2MLA_SEEN.add(tag)
        import logging

        logging.getLogger(__name__).warning("K31_MLA_F2 v0.1 PATH %s: %s", tag, msg)
