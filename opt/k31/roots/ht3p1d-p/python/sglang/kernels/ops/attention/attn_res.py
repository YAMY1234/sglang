"""CUDA JIT wrapper for the Kimi-K3 SM100 attention-residual kernel."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    load_jit,
    make_cpp_args,
    override_jit_cuda_arch,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_DIM: int = 7168  # K3 hidden size, template parameter of the TMA kernel
_MAX_BANK_ROWS: int = 8  # K3 has <= 8 snapshots, upper bound of the nvb dispatch tables


def _make_name(*args):
    return "kimi_k3_attn_res_" + "_".join(str(a) for a in args)


@cache_once
def _jit_fused_tma_module(
    chunk_rows: int, occupancy: int, consumer_regs: int
) -> Module:
    """Compile and cache the warp-specialized TMA aggregation kernel (per-row
    bulk copies into chunk slots; chunk_rows / occupancy / consumer_regs are
    tuning knobs). The smem ring is frozen at 2 chunk slots and PDL is always
    on: the kernel targets SM100+ except SM12x."""
    major, minor = torch.cuda.get_device_capability()
    if major < 10 or major == 12:
        raise RuntimeError(
            "attn_res_fused_tma requires SM100+ excluding SM12x; "
            f"SM{major}{minor} is unsupported"
        )
    args = make_cpp_args(
        _DIM,
        _MAX_BANK_ROWS,
        chunk_rows,
        occupancy,
        consumer_regs,
    )
    with override_jit_cuda_arch(major, minor, suffix="a"):
        return load_jit(
            _make_name("fused_tma"),
            *args,
            cuda_files=["kimi_k3/attn_res/fused_tma.cuh"],
            cuda_wrappers=[
                ("run", f"AttnResFusedTmaKernel<{args}>::run"),
                ("run_pull_rs", f"AttnResFusedTmaKernel<{args}>::run_pull_rs"),
                ("run_direct_ag", f"AttnResFusedTmaKernel<{args}>::run_direct_ag"),
                # F2' (SGLANG_K3_SP_AG_MXFP8): fused direct AG with the MXFP8 epilogue.
                ("run_direct_ag_mx", f"AttnResFusedTmaKernel<{args}>::run_direct_ag_mx"),
                ("run_fold", f"AttnResFusedTmaKernel<{args}>::run_fold"),
                # K31PF A3FOLD: the fold with a second pending addend.
                ("run_fold3", f"AttnResFusedTmaKernel<{args}>::run_fold3"),
            ],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
        )


# Benchmarked-best (chunk_rows, occupancy, consumer_regs) per nvb
# (GB200/GB300-class, H=7168). nvb=1 is latency-bound per token, so 2 CTAs/SM
# (occupancy=2, which excludes setmaxnreg: 4*Nc + 2*Np > 512) wins large T by
# ~17%; nvb=4/8 fill 5-row chunks exactly ((nvb+1) % 5 == 0 or covers it in
# 1-2 chunks); everything else is fastest on the balanced 4-row chunk. All
# entries use the setmaxnreg producer/consumer split. consumer_regs sits on
# the 200..232 performance plateau (below 200 the consumer loop starves); we
# take 200, not the 232 budget cap, so each SMSP keeps 2K registers free for
# PDL-overlapped neighbor kernels instead of allocating them idle.
_TMA_BEST_CONFIG: dict[int, tuple[int, int, int]] = {
    1: (2, 2, 0),
    2: (4, 1, 200),
    3: (4, 1, 200),
    4: (5, 1, 200),
    5: (3, 1, 200),
    6: (4, 1, 200),
    7: (4, 1, 200),
    8: (5, 1, 200),
}

# K31PO_ARREGS (default 0 = off; P only): consumer_regs of the nvb 6 entry.
# 216 or 232 runs the (4, 1, 200) entry's kernel with a larger consumer
# register budget (same plateau, same bytes); it gives up the registers the
# 200 default keeps free for PDL-overlapped neighbours. Read once, at the
# first nvb 6 lookup.
_ARREGS: int | None = None


def _arregs() -> int:
    global _ARREGS
    if _ARREGS is None:
        v = os.environ.get("K31PO_ARREGS", "").strip()
        if v not in ("", "0", "216", "232"):
            raise ValueError(f"K31PO_ARREGS: {v!r} is not 0, 216 or 232")
        _ARREGS = int(v or "0")
        if _ARREGS:
            print(f"K31PO_ARREGS ENGAGED nvb=6 config=(4, 1, {_ARREGS})", flush=True)
    return _ARREGS


def _tuning(nvb: int, num_tokens: int) -> tuple[int, int, int]:
    """(chunk_rows, occupancy, consumer_regs) for this aggregation point.

    Shared by attn_res_fused_tma and its collective variants in
    communication.attn_res_collective: they run the same kernel template and
    differ only in the collective fused onto it."""
    if not 1 <= nvb <= _MAX_BANK_ROWS:
        raise ValueError(f"attn_res: nvb must be in [1, {_MAX_BANK_ROWS}], got {nvb}")
    best = _TMA_BEST_CONFIG[nvb]
    if best[1] > 1 and num_tokens < 128:
        # occupancy=2 only pays off once there are enough tokens to fill both
        # CTAs per SM; below that its tighter register budget just costs ~10%.
        best = (4, 1, 200)
    if nvb == 6 and best == (4, 1, 200) and _arregs():
        best = (4, 1, _ARREGS)
    return best


def attn_res_fused_tma(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    write_prefix: bool = False,
) -> None:
    """Warp-specialized TMA aggregation (score -> online softmax -> weighted
    combine -> fused output RMSNorm), one persistent CTA per SM: a producer
    warp (group) fetches rows with one bulk copy each into chunk slots of
    `chunk_rows` rows (one barrier pair per chunk, double-buffered ring of 2
    slots); the 8 consumer warps score and fold one chunk per rendezvous,
    with cw / ow staged in TMEM.

    Restrictions: H == 7168, nvb in [1, 8], SM100a+. The launch config comes
    from _TMA_BEST_CONFIG via _tuning() (each combination compiles its own
    module).

    Parameters
    ----------
    prefix_sum : [T, H] bf16
    bank       : [T, NB, H] bf16 (rows 0..nvb-1 are aggregated)
    cw         : [H] bf16 — precomputed score_norm_weight * proj_weight
    ow         : [H] bf16 — output RMSNorm weight
    out        : [T, H] bf16 output buffer
    nvb        : number of valid bank rows (1..8)
    eps        : RMSNorm epsilon (shared by score and output norms)
    write_prefix : also snapshot the prefix row into bank[:, nvb, :]
                 (bit-exact copy, fused into the score pass which already
                 has the row in registers); requires NB > nvb
    """
    _jit_fused_tma_module(*_tuning(nvb, prefix_sum.shape[0])).run(
        prefix_sum, bank, cw, ow, out, nvb, eps, write_prefix
    )


def attn_res_fused_tma_fold(
    prefix_a: torch.Tensor,
    prefix_b: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    prefix_out: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    write_prefix: bool = False,
) -> None:
    """attn_res_fused_tma with the aggregation point's pending residual add
    folded in (K31PO_ARFOLD): prefix = prefix_a + prefix_b in BF16 (the bytes
    of torch's add) is scored, mixed, normed into `out`, written to
    `prefix_out` and, with write_prefix, snapshotted into bank[:, nvb, :].
    Bitwise equal to `p = prefix_a + prefix_b; attn_res_fused_tma(p, ...)`
    with one HBM row less and no add kernel. Same launch config as
    attn_res_fused_tma; prefix_a / prefix_b / out / prefix_out are [T, H]
    contiguous bf16, prefix_out aliases none of them."""
    _jit_fused_tma_module(*_tuning(nvb, prefix_a.shape[0])).run_fold(
        prefix_a, prefix_b, bank, cw, ow, out, prefix_out, nvb, eps, write_prefix
    )


def attn_res_fused_tma_fold3(
    prefix_a: torch.Tensor,
    prefix_b: torch.Tensor,
    prefix_c: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    ow: torch.Tensor,
    out: torch.Tensor,
    prefix_out: torch.Tensor,
    nvb: int,
    eps: float,
    *,
    write_prefix: bool = False,
) -> None:
    """K31PF A3FOLD: attn_res_fused_tma_fold with a second pending addend.
    prefix = bf16(bf16(prefix_a + prefix_b) + prefix_c), the bytes of the
    served add3(a, b, c), is scored, mixed, normed into `out`, written to
    `prefix_out` and, with write_prefix, snapshotted into bank[:, nvb, :].
    Same launch config as attn_res_fused_tma; all [T, H] contiguous bf16,
    prefix_out aliases none of the others."""
    _jit_fused_tma_module(*_tuning(nvb, prefix_a.shape[0])).run_fold3(
        prefix_a, prefix_b, prefix_c, bank, cw, ow, out, prefix_out, nvb, eps, write_prefix
    )
